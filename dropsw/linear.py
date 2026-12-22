"""
Drop-in Strassen-Winograd matrix multiplication for MLX (`nn.Linear` & `steel` GEMM).

Key systems optimizations:
  1. Transpose-aware weight layout (`W` kept in native `nn.Linear` `(N, K)` layout, zero transpose copy):
     `_FUSED_WT_*` reads `W` coalesced along `K` (128-bit) and outputs `(T2, T3, T4, T1)` of shape
     `(N/2, K/2)`, using `steel`'s native `NT` (`A @ W.T`) path zero-copy.
  2. Zero-copy strided 2D sub-matrix offsets `(row_off, col_off, ld)` inside `_FUSED_A` and `_FUSED_WT`:
     eliminates the 6 hidden contiguous buffer copies MLX performs on strided slices at `depth=2`.
  3. 6th-leaf `addmm` epilogue fusion: fuses `U2_M5 = U2 + S1 @ T1.T` directly into the 6th `steel` leaf
     (`mx.addmm(U2, S1, T1.T)`), and computes `C11 = (U3 - U2) + U2_M5` inside `_PACK_C`, eliminating
     1 standalone elementwise add kernel at `k=1` and 8 standalone kernels at `k=2`.
  4. 128-bit vectorized `uint4` bit-packed RNE BF16 Metal kernels (full 128-bit memory bandwidth across
     M1-M4 Apple Silicon GPUs).
  5. Generalized `<bos>` and massive-activation outlier handling:
     - Contiguous `<bos>` head + tile-remainder peeling fused into `_PACK_C_STITCH` with zero concat copy.
     - Automatic skip of head peeling when KV-cache prefix reuse or chunked prefill (`cache.offset > 0`)
       places sequence position > 0 at row 0.
     - Multi-prompt batch awareness: preserves `<bos>` self-pairing on aligned power-of-two batches
       (e.g., `B = 4 x 2048`), or peels all per-prompt start offsets when unaligned.
     - Arbitrary row-index list peeling (`peel_rows`) and optional dynamic SIMD `row_absmax` threshold
       peeling (`outlier_threshold`) via `_PACK_C_STITCH_MAP` for ragged continuous batching and
       delimiter/non-row-0 massive activations.
  6. Shared-activation `fused_A` helper for sibling projections (`gate_proj` + `up_proj`) and optional
     fused `SwiGLU -> FusedA` / `RMSNorm -> FusedA` kernels (`M >= 4096`) at 0% permanent weight RAM.
  7. Shader-free pure-Python MLX (`@mx.compile` + `mx.addmm`) reference path (`pure_sw_linear_k1`).
"""

from __future__ import annotations

import inspect
from typing import Optional, Sequence

import mlx.core as mx
import mlx.nn as nn


# ===========================================================================
# 1. Metal kernel headers & helpers (128-bit vectorized FP32 / FP16 / BF16)
# ===========================================================================

_COMMON_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

struct half8_t { half4 lo; half4 hi; };

inline void unpack_bf16_u4(uint4 v, thread float4& lo_out, thread float4& hi_out) {
    lo_out = float4(
        as_type<float>(v.x << 16),
        as_type<float>(v.x & 0xFFFF0000u),
        as_type<float>(v.y << 16),
        as_type<float>(v.y & 0xFFFF0000u)
    );
    hi_out = float4(
        as_type<float>(v.z << 16),
        as_type<float>(v.z & 0xFFFF0000u),
        as_type<float>(v.w << 16),
        as_type<float>(v.w & 0xFFFF0000u)
    );
}

inline uint pack_bf16_pair_rne(float a, float b) {
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    ua += 0x7FFFu + ((ua >> 16) & 1u);
    ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

inline uint4 pack_bf16_u4(float4 lo_in, float4 hi_in) {
    return uint4(
        pack_bf16_pair_rne(lo_in.x, lo_in.y),
        pack_bf16_pair_rne(lo_in.z, lo_in.w),
        pack_bf16_pair_rne(hi_in.x, hi_in.y),
        pack_bf16_pair_rne(hi_in.z, hi_in.w)
    );
}
"""


# ---------------------------------------------------------------------------
# 1A. Strided-offset FUSED_A (zero-copy at both depth=1 and depth=2)
#     Winograd input combinations:
#       S1 = A10 + A11, S2 = S1 - A00, S3 = A00 - A10, S4 = A01 - S2
#     params = [hm, hkV, ldAV, rowOff, colOffV]
# ---------------------------------------------------------------------------

_FUSED_A_F32 = mx.fast.metal_kernel(
    name="sw_fused_A_f32",
    input_names=["A", "params"],
    output_names=["S2", "S4", "S1", "S3"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm      = params[0];
        uint hk4     = params[1];
        uint ldA4    = params[2];
        uint rowOff  = params[3];
        uint colOff4 = params[4];
        if (gx >= hk4 || gy >= hm) return;
        const device float4* A4 = reinterpret_cast<const device float4*>(A);
        device float4* o_S2 = reinterpret_cast<device float4*>(S2);
        device float4* o_S4 = reinterpret_cast<device float4*>(S4);
        device float4* o_S1 = reinterpret_cast<device float4*>(S1);
        device float4* o_S3 = reinterpret_cast<device float4*>(S3);
        uint r0 = (rowOff + gy) * ldA4 + colOff4 + gx;
        uint r1 = (rowOff + gy + hm) * ldA4 + colOff4 + gx;
        float4 a00 = A4[r0], a01 = A4[r0 + hk4], a10 = A4[r1], a11 = A4[r1 + hk4];
        float4 s1 = a10 + a11;
        float4 s2 = s1 - a00;
        float4 s4 = a01 - s2;
        float4 s3 = a00 - a10;
        uint o = gy * hk4 + gx;
        o_S2[o] = s2; o_S4[o] = s4; o_S1[o] = s1; o_S3[o] = s3;
    """,
)

_FUSED_A_F16 = mx.fast.metal_kernel(
    name="sw_fused_A_f16",
    input_names=["A", "params"],
    output_names=["S2", "S4", "S1", "S3"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm      = params[0];
        uint hk8     = params[1];
        uint ldA8    = params[2];
        uint rowOff  = params[3];
        uint colOff8 = params[4];
        if (gx >= hk8 || gy >= hm) return;
        const device half8_t* A8 = reinterpret_cast<const device half8_t*>(A);
        device half8_t* o_S2 = reinterpret_cast<device half8_t*>(S2);
        device half8_t* o_S4 = reinterpret_cast<device half8_t*>(S4);
        device half8_t* o_S1 = reinterpret_cast<device half8_t*>(S1);
        device half8_t* o_S3 = reinterpret_cast<device half8_t*>(S3);
        uint r0 = (rowOff + gy) * ldA8 + colOff8 + gx;
        uint r1 = (rowOff + gy + hm) * ldA8 + colOff8 + gx;
        half8_t a00 = A8[r0], a01 = A8[r0 + hk8], a10 = A8[r1], a11 = A8[r1 + hk8];
        float4 a00l = float4(a00.lo), a00h = float4(a00.hi);
        float4 a01l = float4(a01.lo), a01h = float4(a01.hi);
        float4 a10l = float4(a10.lo), a10h = float4(a10.hi);
        float4 a11l = float4(a11.lo), a11h = float4(a11.hi);
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint o = gy * hk8 + gx;
        o_S2[o] = {half4(s2l), half4(s2h)}; o_S4[o] = {half4(s4l), half4(s4h)};
        o_S1[o] = {half4(s1l), half4(s1h)}; o_S3[o] = {half4(s3l), half4(s3h)};
    """,
)

_FUSED_A_BF16 = mx.fast.metal_kernel(
    name="sw_fused_A_bf16_u4",
    input_names=["A", "params"],
    output_names=["S2", "S4", "S1", "S3"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm      = params[0];
        uint hk8     = params[1];
        uint ldA8    = params[2];
        uint rowOff  = params[3];
        uint colOff8 = params[4];
        if (gx >= hk8 || gy >= hm) return;
        const device uint4* A8 = reinterpret_cast<const device uint4*>(A);
        device uint4* o_S2 = reinterpret_cast<device uint4*>(S2);
        device uint4* o_S4 = reinterpret_cast<device uint4*>(S4);
        device uint4* o_S1 = reinterpret_cast<device uint4*>(S1);
        device uint4* o_S3 = reinterpret_cast<device uint4*>(S3);
        uint r0 = (rowOff + gy) * ldA8 + colOff8 + gx;
        uint r1 = (rowOff + gy + hm) * ldA8 + colOff8 + gx;
        float4 a00l, a00h, a01l, a01h, a10l, a10h, a11l, a11h;
        unpack_bf16_u4(A8[r0],       a00l, a00h);
        unpack_bf16_u4(A8[r0 + hk8], a01l, a01h);
        unpack_bf16_u4(A8[r1],       a10l, a10h);
        unpack_bf16_u4(A8[r1 + hk8], a11l, a11h);
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint o = gy * hk8 + gx;
        o_S2[o] = pack_bf16_u4(s2l, s2h);
        o_S4[o] = pack_bf16_u4(s4l, s4h);
        o_S1[o] = pack_bf16_u4(s1l, s1h);
        o_S3[o] = pack_bf16_u4(s3l, s3h);
    """,
)


# ---------------------------------------------------------------------------
# 1B. Transpose-aware Strided-offset FUSED_WT for W of shape (N, K) (NT layout)
#     Winograd weight combinations (with B = W.T, so B01 = W10.T, B10 = W01.T):
#       T1 = W10 - W00, T2 = W11 - T1, T3 = W11 - W10, T4 = T2 - W01
# ---------------------------------------------------------------------------

_FUSED_WT_F32 = mx.fast.metal_kernel(
    name="sw_fused_WT_f32",
    input_names=["W", "params"],
    output_names=["T2", "T3", "T4", "T1"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hn      = params[0];
        uint hk4     = params[1];
        uint ldW4    = params[2];
        uint rowOff  = params[3];
        uint colOff4 = params[4];
        if (gx >= hk4 || gy >= hn) return;
        const device float4* W4 = reinterpret_cast<const device float4*>(W);
        device float4* o_T2 = reinterpret_cast<device float4*>(T2);
        device float4* o_T3 = reinterpret_cast<device float4*>(T3);
        device float4* o_T4 = reinterpret_cast<device float4*>(T4);
        device float4* o_T1 = reinterpret_cast<device float4*>(T1);
        uint r0 = (rowOff + gy) * ldW4 + colOff4 + gx;
        uint r1 = (rowOff + gy + hn) * ldW4 + colOff4 + gx;
        float4 w00 = W4[r0], w01 = W4[r0 + hk4], w10 = W4[r1], w11 = W4[r1 + hk4];
        float4 t1 = w10 - w00;
        float4 t2 = w11 - t1;
        float4 t3 = w11 - w10;
        float4 t4 = t2 - w01;
        uint o = gy * hk4 + gx;
        o_T2[o] = t2; o_T3[o] = t3; o_T4[o] = t4; o_T1[o] = t1;
    """,
)

_FUSED_WT_F16 = mx.fast.metal_kernel(
    name="sw_fused_WT_f16",
    input_names=["W", "params"],
    output_names=["T2", "T3", "T4", "T1"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hn      = params[0];
        uint hk8     = params[1];
        uint ldW8    = params[2];
        uint rowOff  = params[3];
        uint colOff8 = params[4];
        if (gx >= hk8 || gy >= hn) return;
        const device half8_t* W8 = reinterpret_cast<const device half8_t*>(W);
        device half8_t* o_T2 = reinterpret_cast<device half8_t*>(T2);
        device half8_t* o_T3 = reinterpret_cast<device half8_t*>(T3);
        device half8_t* o_T4 = reinterpret_cast<device half8_t*>(T4);
        device half8_t* o_T1 = reinterpret_cast<device half8_t*>(T1);
        uint r0 = (rowOff + gy) * ldW8 + colOff8 + gx;
        uint r1 = (rowOff + gy + hn) * ldW8 + colOff8 + gx;
        half8_t w00 = W8[r0], w01 = W8[r0 + hk8], w10 = W8[r1], w11 = W8[r1 + hk8];
        float4 w00l = float4(w00.lo), w00h = float4(w00.hi);
        float4 w01l = float4(w01.lo), w01h = float4(w01.hi);
        float4 w10l = float4(w10.lo), w10h = float4(w10.hi);
        float4 w11l = float4(w11.lo), w11h = float4(w11.hi);
        float4 t1l = w10l - w00l, t1h = w10h - w00h;
        float4 t2l = w11l - t1l,  t2h = w11h - t1h;
        float4 t3l = w11l - w10l, t3h = w11h - w10h;
        float4 t4l = t2l - w01l,  t4h = t2h - w01h;
        uint o = gy * hk8 + gx;
        o_T2[o] = {half4(t2l), half4(t2h)}; o_T3[o] = {half4(t3l), half4(t3h)};
        o_T4[o] = {half4(t4l), half4(t4h)}; o_T1[o] = {half4(t1l), half4(t1h)};
    """,
)

_FUSED_WT_BF16 = mx.fast.metal_kernel(
    name="sw_fused_WT_bf16_u4",
    input_names=["W", "params"],
    output_names=["T2", "T3", "T4", "T1"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hn      = params[0];
        uint hk8     = params[1];
        uint ldW8    = params[2];
        uint rowOff  = params[3];
        uint colOff8 = params[4];
        if (gx >= hk8 || gy >= hn) return;
        const device uint4* W8 = reinterpret_cast<const device uint4*>(W);
        device uint4* o_T2 = reinterpret_cast<device uint4*>(T2);
        device uint4* o_T3 = reinterpret_cast<device uint4*>(T3);
        device uint4* o_T4 = reinterpret_cast<device uint4*>(T4);
        device uint4* o_T1 = reinterpret_cast<device uint4*>(T1);
        uint r0 = (rowOff + gy) * ldW8 + colOff8 + gx;
        uint r1 = (rowOff + gy + hn) * ldW8 + colOff8 + gx;
        float4 w00l, w00h, w01l, w01h, w10l, w10h, w11l, w11h;
        unpack_bf16_u4(W8[r0],       w00l, w00h);
        unpack_bf16_u4(W8[r0 + hk8], w01l, w01h);
        unpack_bf16_u4(W8[r1],       w10l, w10h);
        unpack_bf16_u4(W8[r1 + hk8], w11l, w11h);
        float4 t1l = w10l - w00l, t1h = w10h - w00h;
        float4 t2l = w11l - t1l,  t2h = w11h - t1h;
        float4 t3l = w11l - w10l, t3h = w11h - w10h;
        float4 t4l = t2l - w01l,  t4h = t2h - w01h;
        uint o = gy * hk8 + gx;
        o_T2[o] = pack_bf16_u4(t2l, t2h);
        o_T3[o] = pack_bf16_u4(t3l, t3h);
        o_T4[o] = pack_bf16_u4(t4l, t4h);
        o_T1[o] = pack_bf16_u4(t1l, t1h);
    """,
)


# ---------------------------------------------------------------------------
# 1C. Fast 128-bit SIMD-reduced row_absmax + single-pass fused_A_scaled
# ---------------------------------------------------------------------------

_ROW_ABSMAX_F16 = mx.fast.metal_kernel(
    name="sw_row_absmax_f16",
    input_names=["A", "params"],  # params = [M, K8, ldA8, rowOff, pow2_mode]
    output_names=["sc", "inv_sc"],
    header=_COMMON_HEADER,
    source=r"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint tg_size = threads_per_threadgroup.x;
        uint M = params[0], K8 = params[1], ldA8 = params[2], rowOff = params[3], pow2 = params[4];
        if (row >= M) return;
        const device half8_t* A8 = reinterpret_cast<const device half8_t*>(A) + (rowOff + row) * ldA8;
        half4 mlo = half4(0.0h), mhi = half4(0.0h);
        for (uint i = tid; i < K8; i += tg_size) {
            half8_t v = A8[i];
            mlo = max(mlo, abs(v.lo));
            mhi = max(mhi, abs(v.hi));
        }
        half4 m4 = max(mlo, mhi);
        float rmax = float(max(max(m4.x, m4.y), max(m4.z, m4.w)));
        rmax = simd_max(rmax);
        threadgroup float smem[32];
        uint simd_id = tid >> 5, lane_id = tid & 31;
        if (lane_id == 0) smem[simd_id] = rmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_simd = (tg_size + 31) >> 5;
        if (simd_id == 0) {
            float v = (lane_id < n_simd) ? smem[lane_id] : 0.0f;
            v = simd_max(v);
            if (lane_id == 0) {
                float s = max(v, 1e-4f);
                if (pow2 != 0) {
                    uint eb = (as_type<uint>(s) + 0x007FFFFFu) & 0x7F800000u;
                    sc[row] = as_type<float>(eb);
                    inv_sc[row] = as_type<float>(0x7F000000u - eb);
                } else {
                    sc[row] = s;
                    inv_sc[row] = 1.0f / s;
                }
            }
        }
    """,
)

_ROW_ABSMAX_BF16 = mx.fast.metal_kernel(
    name="sw_row_absmax_bf16_u4",
    input_names=["A", "params"],
    output_names=["sc", "inv_sc"],
    header=_COMMON_HEADER,
    source=r"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint tg_size = threads_per_threadgroup.x;
        uint M = params[0], K8 = params[1], ldA8 = params[2], rowOff = params[3], pow2 = params[4];
        if (row >= M) return;
        const device uint4* A8 = reinterpret_cast<const device uint4*>(A) + (rowOff + row) * ldA8;
        ushort m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        for (uint i = tid; i < K8; i += tg_size) {
            uint4 v = A8[i] & uint4(0x7FFF7FFFu);
            m0 = max(m0, max(ushort(v.x & 0xFFFFu), ushort(v.x >> 16)));
            m1 = max(m1, max(ushort(v.y & 0xFFFFu), ushort(v.y >> 16)));
            m2 = max(m2, max(ushort(v.z & 0xFFFFu), ushort(v.z >> 16)));
            m3 = max(m3, max(ushort(v.w & 0xFFFFu), ushort(v.w >> 16)));
        }
        ushort mu = max(max(m0, m1), max(m2, m3));
        float rmax = as_type<float>(uint(mu) << 16);
        rmax = simd_max(rmax);
        threadgroup float smem[32];
        uint simd_id = tid >> 5, lane_id = tid & 31;
        if (lane_id == 0) smem[simd_id] = rmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_simd = (tg_size + 31) >> 5;
        if (simd_id == 0) {
            float v = (lane_id < n_simd) ? smem[lane_id] : 0.0f;
            v = simd_max(v);
            if (lane_id == 0) {
                float s = max(v, 1e-6f);
                if (pow2 != 0) {
                    uint eb = (as_type<uint>(s) + 0x007FFFFFu) & 0x7F800000u;
                    sc[row] = as_type<float>(eb);
                    inv_sc[row] = as_type<float>(0x7F000000u - eb);
                } else {
                    sc[row] = s;
                    inv_sc[row] = 1.0f / s;
                }
            }
        }
    """,
)

_ROW_ABSMAX_F32 = mx.fast.metal_kernel(
    name="sw_row_absmax_f32",
    input_names=["A", "params"],
    output_names=["sc", "inv_sc"],
    header=_COMMON_HEADER,
    source=r"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint tg_size = threads_per_threadgroup.x;
        uint M = params[0], K4 = params[1], ldA4 = params[2], rowOff = params[3], pow2 = params[4];
        if (row >= M) return;
        const device float4* A4 = reinterpret_cast<const device float4*>(A) + (rowOff + row) * ldA4;
        float4 m4 = float4(0.0f);
        for (uint i = tid; i < K4; i += tg_size) {
            m4 = max(m4, abs(A4[i]));
        }
        float rmax = max(max(m4.x, m4.y), max(m4.z, m4.w));
        rmax = simd_max(rmax);
        threadgroup float smem[32];
        uint simd_id = tid >> 5, lane_id = tid & 31;
        if (lane_id == 0) smem[simd_id] = rmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_simd = (tg_size + 31) >> 5;
        if (simd_id == 0) {
            float v = (lane_id < n_simd) ? smem[lane_id] : 0.0f;
            v = simd_max(v);
            if (lane_id == 0) {
                float s = max(v, 1e-6f);
                if (pow2 != 0) {
                    uint eb = (as_type<uint>(s) + 0x007FFFFFu) & 0x7F800000u;
                    sc[row] = as_type<float>(eb);
                    inv_sc[row] = as_type<float>(0x7F000000u - eb);
                } else {
                    sc[row] = s;
                    inv_sc[row] = 1.0f / s;
                }
            }
        }
    """,
)

_FUSED_A_SCALED_F16 = mx.fast.metal_kernel(
    name="sw_fused_A_scaled_f16",
    input_names=["A", "inv_sc", "params"],
    output_names=["S2", "S4", "S1", "S3", "A00s", "A01s", "A11s"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hk8 = params[1], ldA8 = params[2], rowOff = params[3];
        if (gx >= hk8 || gy >= hm) return;
        const device half8_t* A8 = reinterpret_cast<const device half8_t*>(A);
        device half8_t* o_S2 = reinterpret_cast<device half8_t*>(S2);
        device half8_t* o_S4 = reinterpret_cast<device half8_t*>(S4);
        device half8_t* o_S1 = reinterpret_cast<device half8_t*>(S1);
        device half8_t* o_S3 = reinterpret_cast<device half8_t*>(S3);
        device half8_t* o_00 = reinterpret_cast<device half8_t*>(A00s);
        device half8_t* o_01 = reinterpret_cast<device half8_t*>(A01s);
        device half8_t* o_11 = reinterpret_cast<device half8_t*>(A11s);
        float is0 = inv_sc[gy], is1 = inv_sc[gy + hm];
        uint r0 = (rowOff + gy) * ldA8 + gx;
        uint r1 = (rowOff + gy + hm) * ldA8 + gx;
        half8_t r00 = A8[r0], r01 = A8[r0 + hk8], r10 = A8[r1], r11 = A8[r1 + hk8];
        float4 a00l = float4(r00.lo) * is0, a00h = float4(r00.hi) * is0;
        float4 a01l = float4(r01.lo) * is0, a01h = float4(r01.hi) * is0;
        float4 a10l = float4(r10.lo) * is1, a10h = float4(r10.hi) * is1;
        float4 a11l = float4(r11.lo) * is1, a11h = float4(r11.hi) * is1;
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint o = gy * hk8 + gx;
        o_S2[o] = {half4(s2l),  half4(s2h)};
        o_S4[o] = {half4(s4l),  half4(s4h)};
        o_S1[o] = {half4(s1l),  half4(s1h)};
        o_S3[o] = {half4(s3l),  half4(s3h)};
        o_00[o] = {half4(a00l), half4(a00h)};
        o_01[o] = {half4(a01l), half4(a01h)};
        o_11[o] = {half4(a11l), half4(a11h)};
    """,
)

_FUSED_A_SCALED_BF16 = mx.fast.metal_kernel(
    name="sw_fused_A_scaled_bf16_u4",
    input_names=["A", "inv_sc", "params"],
    output_names=["S2", "S4", "S1", "S3", "A00s", "A01s", "A11s"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hk8 = params[1], ldA8 = params[2], rowOff = params[3];
        if (gx >= hk8 || gy >= hm) return;
        const device uint4* A8 = reinterpret_cast<const device uint4*>(A);
        device uint4* o_S2 = reinterpret_cast<device uint4*>(S2);
        device uint4* o_S4 = reinterpret_cast<device uint4*>(S4);
        device uint4* o_S1 = reinterpret_cast<device uint4*>(S1);
        device uint4* o_S3 = reinterpret_cast<device uint4*>(S3);
        device uint4* o_00 = reinterpret_cast<device uint4*>(A00s);
        device uint4* o_01 = reinterpret_cast<device uint4*>(A01s);
        device uint4* o_11 = reinterpret_cast<device uint4*>(A11s);
        float is0 = inv_sc[gy], is1 = inv_sc[gy + hm];
        uint r0 = (rowOff + gy) * ldA8 + gx;
        uint r1 = (rowOff + gy + hm) * ldA8 + gx;
        float4 a00l, a00h, a01l, a01h, a10l, a10h, a11l, a11h;
        unpack_bf16_u4(A8[r0],       a00l, a00h);
        unpack_bf16_u4(A8[r0 + hk8], a01l, a01h);
        unpack_bf16_u4(A8[r1],       a10l, a10h);
        unpack_bf16_u4(A8[r1 + hk8], a11l, a11h);
        a00l *= is0; a00h *= is0;
        a01l *= is0; a01h *= is0;
        a10l *= is1; a10h *= is1;
        a11l *= is1; a11h *= is1;
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint o = gy * hk8 + gx;
        o_S2[o] = pack_bf16_u4(s2l,  s2h);
        o_S4[o] = pack_bf16_u4(s4l,  s4h);
        o_S1[o] = pack_bf16_u4(s1l,  s1h);
        o_S3[o] = pack_bf16_u4(s3l,  s3h);
        o_00[o] = pack_bf16_u4(a00l, a00h);
        o_01[o] = pack_bf16_u4(a01l, a01h);
        o_11[o] = pack_bf16_u4(a11l, a11h);
    """,
)

_FUSED_A_SCALED_F32 = mx.fast.metal_kernel(
    name="sw_fused_A_scaled_f32",
    input_names=["A", "inv_sc", "params"],
    output_names=["S2", "S4", "S1", "S3", "A00s", "A01s", "A11s"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hk4 = params[1], ldA4 = params[2], rowOff = params[3];
        if (gx >= hk4 || gy >= hm) return;
        const device float4* A4 = reinterpret_cast<const device float4*>(A);
        device float4* o_S2 = reinterpret_cast<device float4*>(S2);
        device float4* o_S4 = reinterpret_cast<device float4*>(S4);
        device float4* o_S1 = reinterpret_cast<device float4*>(S1);
        device float4* o_S3 = reinterpret_cast<device float4*>(S3);
        device float4* o_00 = reinterpret_cast<device float4*>(A00s);
        device float4* o_01 = reinterpret_cast<device float4*>(A01s);
        device float4* o_11 = reinterpret_cast<device float4*>(A11s);
        float is0 = inv_sc[gy], is1 = inv_sc[gy + hm];
        uint r0 = (rowOff + gy) * ldA4 + gx;
        uint r1 = (rowOff + gy + hm) * ldA4 + gx;
        float4 a00 = A4[r0] * is0, a01 = A4[r0 + hk4] * is0;
        float4 a10 = A4[r1] * is1, a11 = A4[r1 + hk4] * is1;
        float4 s1 = a10 + a11;
        float4 s2 = s1 - a00;
        float4 s4 = a01 - s2;
        float4 s3 = a00 - a10;
        uint o = gy * hk4 + gx;
        o_S2[o] = s2; o_S4[o] = s4; o_S1[o] = s1; o_S3[o] = s3;
        o_00[o] = a00; o_01[o] = a01; o_11[o] = a11;
    """,
)


# ---------------------------------------------------------------------------
# 1D. PACK_C with 6th-leaf addmm fusion: C11 = (U3 - U2) + U2M5
#     Eliminates standalone `U2_M5 = U2 + M5` kernel at every recursion node.
# ---------------------------------------------------------------------------

_PACK_C_F32 = mx.fast.metal_kernel(
    name="sw_pack_C_f32",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn4 = params[1];
        if (gx >= hn4 || gy >= hm) return;
        const device float4* p00 = reinterpret_cast<const device float4*>(C00);
        const device float4* p01 = reinterpret_cast<const device float4*>(C01);
        const device float4* p10 = reinterpret_cast<const device float4*>(C10);
        const device float4* pU3 = reinterpret_cast<const device float4*>(U3);
        const device float4* pUM = reinterpret_cast<const device float4*>(U2M5);
        const device float4* pU2 = reinterpret_cast<const device float4*>(U2);
        device float4* out4 = reinterpret_cast<device float4*>(C);
        uint i = gy * hn4 + gx;
        uint ld4 = 2 * hn4;
        uint r0 = gy * ld4 + gx;
        uint r1 = (gy + hm) * ld4 + gx;
        out4[r0]       = p00[i];
        out4[r0 + hn4] = p01[i];
        out4[r1]       = p10[i];
        out4[r1 + hn4] = (pU3[i] - pU2[i]) + pUM[i];
    """,
)

_PACK_C_UNSCALE_F32 = mx.fast.metal_kernel(
    name="sw_pack_C_unscale_f32",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "sc", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn4 = params[1];
        if (gx >= hn4 || gy >= hm) return;
        const device float4* p00 = reinterpret_cast<const device float4*>(C00);
        const device float4* p01 = reinterpret_cast<const device float4*>(C01);
        const device float4* p10 = reinterpret_cast<const device float4*>(C10);
        const device float4* pU3 = reinterpret_cast<const device float4*>(U3);
        const device float4* pUM = reinterpret_cast<const device float4*>(U2M5);
        const device float4* pU2 = reinterpret_cast<const device float4*>(U2);
        device float4* out4 = reinterpret_cast<device float4*>(C);
        float s0 = sc[gy], s1 = sc[gy + hm];
        uint i = gy * hn4 + gx;
        uint ld4 = 2 * hn4;
        uint r0 = gy * ld4 + gx;
        uint r1 = (gy + hm) * ld4 + gx;
        out4[r0]       = p00[i] * s0;
        out4[r0 + hn4] = p01[i] * s0;
        out4[r1]       = p10[i] * s1;
        out4[r1 + hn4] = ((pU3[i] - pU2[i]) + pUM[i]) * s1;
    """,
)

_PACK_C_ACC_F32 = mx.fast.metal_kernel(
    name="sw_pack_C_acc_f32",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Acc", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn4 = params[1];
        float s = (params[2] != 0) ? -1.0f : 1.0f;
        if (gx >= hn4 || gy >= hm) return;
        const device float4* p00 = reinterpret_cast<const device float4*>(C00);
        const device float4* p01 = reinterpret_cast<const device float4*>(C01);
        const device float4* p10 = reinterpret_cast<const device float4*>(C10);
        const device float4* pU3 = reinterpret_cast<const device float4*>(U3);
        const device float4* pUM = reinterpret_cast<const device float4*>(U2M5);
        const device float4* pU2 = reinterpret_cast<const device float4*>(U2);
        const device float4* pAc = reinterpret_cast<const device float4*>(Acc);
        device float4* out4 = reinterpret_cast<device float4*>(C);
        uint i = gy * hn4 + gx;
        uint ld4 = 2 * hn4;
        uint r0 = gy * ld4 + gx;
        uint r1 = (gy + hm) * ld4 + gx;
        out4[r0]       = pAc[r0]       + s * p00[i];
        out4[r0 + hn4] = pAc[r0 + hn4] + s * p01[i];
        out4[r1]       = pAc[r1]       + s * p10[i];
        out4[r1 + hn4] = pAc[r1 + hn4] + s * ((pU3[i] - pU2[i]) + pUM[i]);
    """,
)

_PACK_C_F16 = mx.fast.metal_kernel(
    name="sw_pack_C_f16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn8 = params[1];
        if (gx >= hn8 || gy >= hm) return;
        const device half8_t* p00 = reinterpret_cast<const device half8_t*>(C00);
        const device half8_t* p01 = reinterpret_cast<const device half8_t*>(C01);
        const device half8_t* p10 = reinterpret_cast<const device half8_t*>(C10);
        const device half8_t* pU3 = reinterpret_cast<const device half8_t*>(U3);
        const device half8_t* pUM = reinterpret_cast<const device half8_t*>(U2M5);
        const device half8_t* pU2 = reinterpret_cast<const device half8_t*>(U2);
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        uint i = gy * hn8 + gx;
        uint ld8 = 2 * hn8;
        uint r0 = gy * ld8 + gx;
        uint r1 = (gy + hm) * ld8 + gx;
        half8_t u3 = pU3[i], um = pUM[i], u2 = pU2[i];
        out8[r0]       = p00[i];
        out8[r0 + hn8] = p01[i];
        out8[r1]       = p10[i];
        out8[r1 + hn8] = {half4((float4(u3.lo) - float4(u2.lo)) + float4(um.lo)),
                          half4((float4(u3.hi) - float4(u2.hi)) + float4(um.hi))};
    """,
)

_PACK_C_UNSCALE_F16 = mx.fast.metal_kernel(
    name="sw_pack_C_unscale_f16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "sc", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn8 = params[1];
        if (gx >= hn8 || gy >= hm) return;
        const device half8_t* p00 = reinterpret_cast<const device half8_t*>(C00);
        const device half8_t* p01 = reinterpret_cast<const device half8_t*>(C01);
        const device half8_t* p10 = reinterpret_cast<const device half8_t*>(C10);
        const device half8_t* pU3 = reinterpret_cast<const device half8_t*>(U3);
        const device half8_t* pUM = reinterpret_cast<const device half8_t*>(U2M5);
        const device half8_t* pU2 = reinterpret_cast<const device half8_t*>(U2);
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        float s0 = sc[gy], s1 = sc[gy + hm];
        uint i = gy * hn8 + gx;
        uint ld8 = 2 * hn8;
        uint r0 = gy * ld8 + gx;
        uint r1 = (gy + hm) * ld8 + gx;
        half8_t v00 = p00[i], v01 = p01[i], v10 = p10[i];
        half8_t u3 = pU3[i], um = pUM[i], u2 = pU2[i];
        out8[r0]       = {half4(float4(v00.lo) * s0), half4(float4(v00.hi) * s0)};
        out8[r0 + hn8] = {half4(float4(v01.lo) * s0), half4(float4(v01.hi) * s0)};
        out8[r1]       = {half4(float4(v10.lo) * s1), half4(float4(v10.hi) * s1)};
        out8[r1 + hn8] = {half4(((float4(u3.lo) - float4(u2.lo)) + float4(um.lo)) * s1),
                          half4(((float4(u3.hi) - float4(u2.hi)) + float4(um.hi)) * s1)};
    """,
)

_PACK_C_ACC_F16 = mx.fast.metal_kernel(
    name="sw_pack_C_acc_f16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Acc", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn8 = params[1];
        float s = (params[2] != 0) ? -1.0f : 1.0f;
        if (gx >= hn8 || gy >= hm) return;
        const device half8_t* p00 = reinterpret_cast<const device half8_t*>(C00);
        const device half8_t* p01 = reinterpret_cast<const device half8_t*>(C01);
        const device half8_t* p10 = reinterpret_cast<const device half8_t*>(C10);
        const device half8_t* pU3 = reinterpret_cast<const device half8_t*>(U3);
        const device half8_t* pUM = reinterpret_cast<const device half8_t*>(U2M5);
        const device half8_t* pU2 = reinterpret_cast<const device half8_t*>(U2);
        const device half8_t* pAc = reinterpret_cast<const device half8_t*>(Acc);
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        uint i = gy * hn8 + gx;
        uint ld8 = 2 * hn8;
        uint r0 = gy * ld8 + gx;
        uint r1 = (gy + hm) * ld8 + gx;
        half8_t a00 = pAc[r0], a01 = pAc[r0 + hn8], a10 = pAc[r1], a11 = pAc[r1 + hn8];
        half8_t v00 = p00[i], v01 = p01[i], v10 = p10[i], u3 = pU3[i], um = pUM[i], u2 = pU2[i];
        out8[r0]       = {half4(float4(a00.lo) + s * float4(v00.lo)), half4(float4(a00.hi) + s * float4(v00.hi))};
        out8[r0 + hn8] = {half4(float4(a01.lo) + s * float4(v01.lo)), half4(float4(a01.hi) + s * float4(v01.hi))};
        out8[r1]       = {half4(float4(a10.lo) + s * float4(v10.lo)), half4(float4(a10.hi) + s * float4(v10.hi))};
        out8[r1 + hn8] = {half4(float4(a11.lo) + s * ((float4(u3.lo) - float4(u2.lo)) + float4(um.lo))),
                          half4(float4(a11.hi) + s * ((float4(u3.hi) - float4(u2.hi)) + float4(um.hi)))};
    """,
)

_PACK_C_BF16 = mx.fast.metal_kernel(
    name="sw_pack_C_bf16_u4",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn8 = params[1];
        if (gx >= hn8 || gy >= hm) return;
        const device uint4* p00 = reinterpret_cast<const device uint4*>(C00);
        const device uint4* p01 = reinterpret_cast<const device uint4*>(C01);
        const device uint4* p10 = reinterpret_cast<const device uint4*>(C10);
        const device uint4* pU3 = reinterpret_cast<const device uint4*>(U3);
        const device uint4* pUM = reinterpret_cast<const device uint4*>(U2M5);
        const device uint4* pU2 = reinterpret_cast<const device uint4*>(U2);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        uint i = gy * hn8 + gx;
        uint ld8 = 2 * hn8;
        uint r0 = gy * ld8 + gx;
        uint r1 = (gy + hm) * ld8 + gx;
        float4 u3l, u3h, uml, umh, u2l, u2h;
        unpack_bf16_u4(pU3[i], u3l, u3h);
        unpack_bf16_u4(pUM[i], uml, umh);
        unpack_bf16_u4(pU2[i], u2l, u2h);
        out8[r0]       = p00[i];
        out8[r0 + hn8] = p01[i];
        out8[r1]       = p10[i];
        out8[r1 + hn8] = pack_bf16_u4((u3l - u2l) + uml, (u3h - u2h) + umh);
    """,
)

_PACK_C_UNSCALE_BF16 = mx.fast.metal_kernel(
    name="sw_pack_C_unscale_bf16_u4",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "sc", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn8 = params[1];
        if (gx >= hn8 || gy >= hm) return;
        const device uint4* p00 = reinterpret_cast<const device uint4*>(C00);
        const device uint4* p01 = reinterpret_cast<const device uint4*>(C01);
        const device uint4* p10 = reinterpret_cast<const device uint4*>(C10);
        const device uint4* pU3 = reinterpret_cast<const device uint4*>(U3);
        const device uint4* pUM = reinterpret_cast<const device uint4*>(U2M5);
        const device uint4* pU2 = reinterpret_cast<const device uint4*>(U2);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        float s0 = sc[gy], s1 = sc[gy + hm];
        uint i = gy * hn8 + gx;
        uint ld8 = 2 * hn8;
        uint r0 = gy * ld8 + gx;
        uint r1 = (gy + hm) * ld8 + gx;
        float4 v00l, v00h, v01l, v01h, v10l, v10h, u3l, u3h, uml, umh, u2l, u2h;
        unpack_bf16_u4(p00[i], v00l, v00h);
        unpack_bf16_u4(p01[i], v01l, v01h);
        unpack_bf16_u4(p10[i], v10l, v10h);
        unpack_bf16_u4(pU3[i], u3l,  u3h);
        unpack_bf16_u4(pUM[i], uml,  umh);
        unpack_bf16_u4(pU2[i], u2l,  u2h);
        out8[r0]       = pack_bf16_u4(v00l * s0, v00h * s0);
        out8[r0 + hn8] = pack_bf16_u4(v01l * s0, v01h * s0);
        out8[r1]       = pack_bf16_u4(v10l * s1, v10h * s1);
        out8[r1 + hn8] = pack_bf16_u4(((u3l - u2l) + uml) * s1, ((u3h - u2h) + umh) * s1);
    """,
)

_PACK_C_ACC_BF16 = mx.fast.metal_kernel(
    name="sw_pack_C_acc_bf16_u4",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Acc", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn8 = params[1];
        float s = (params[2] != 0) ? -1.0f : 1.0f;
        if (gx >= hn8 || gy >= hm) return;
        const device uint4* p00 = reinterpret_cast<const device uint4*>(C00);
        const device uint4* p01 = reinterpret_cast<const device uint4*>(C01);
        const device uint4* p10 = reinterpret_cast<const device uint4*>(C10);
        const device uint4* pU3 = reinterpret_cast<const device uint4*>(U3);
        const device uint4* pUM = reinterpret_cast<const device uint4*>(U2M5);
        const device uint4* pU2 = reinterpret_cast<const device uint4*>(U2);
        const device uint4* pAc = reinterpret_cast<const device uint4*>(Acc);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        uint i = gy * hn8 + gx;
        uint ld8 = 2 * hn8;
        uint r0 = gy * ld8 + gx;
        uint r1 = (gy + hm) * ld8 + gx;
        float4 a00l, a00h, a01l, a01h, a10l, a10h, a11l, a11h;
        float4 v00l, v00h, v01l, v01h, v10l, v10h, u3l, u3h, uml, umh, u2l, u2h;
        unpack_bf16_u4(pAc[r0],       a00l, a00h);
        unpack_bf16_u4(pAc[r0 + hn8], a01l, a01h);
        unpack_bf16_u4(pAc[r1],       a10l, a10h);
        unpack_bf16_u4(pAc[r1 + hn8], a11l, a11h);
        unpack_bf16_u4(p00[i], v00l, v00h);
        unpack_bf16_u4(p01[i], v01l, v01h);
        unpack_bf16_u4(p10[i], v10l, v10h);
        unpack_bf16_u4(pU3[i], u3l,  u3h);
        unpack_bf16_u4(pUM[i], uml,  umh);
        unpack_bf16_u4(pU2[i], u2l,  u2h);
        out8[r0]       = pack_bf16_u4(a00l + s * v00l, a00h + s * v00h);
        out8[r0 + hn8] = pack_bf16_u4(a01l + s * v01l, a01h + s * v01h);
        out8[r1]       = pack_bf16_u4(a10l + s * v10l, a10h + s * v10h);
        out8[r1 + hn8] = pack_bf16_u4(a11l + s * ((u3l - u2l) + uml), a11h + s * ((u3h - u2h) + umh));
    """,
)


# ---------------------------------------------------------------------------
# 1D-ii. Contiguous head/tail PACK_C_STITCH & arbitrary-index PACK_C_STITCH_MAP
# ---------------------------------------------------------------------------

_PACK_C_STITCH_F32 = mx.fast.metal_kernel(
    name="sw_pack_C_stitch_f32",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Cht", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint M = params[0], hm = params[1], hn4 = params[2], peel_head = params[3], tail_start = params[4];
        uint ld4 = 2 * hn4;
        if (gx >= ld4 || gy >= M) return;
        device float4* out4 = reinterpret_cast<device float4*>(C);
        const device float4* pHt = reinterpret_cast<const device float4*>(Cht);
        if (gy < peel_head) {
            out4[gy * ld4 + gx] = pHt[gy * ld4 + gx];
            return;
        }
        if (gy >= tail_start) {
            uint ht_r = peel_head + (gy - tail_start);
            out4[gy * ld4 + gx] = pHt[ht_r * ld4 + gx];
            return;
        }
        uint mr = gy - peel_head;
        bool bot = (mr >= hm);
        uint ry = bot ? (mr - hm) : mr;
        bool right = (gx >= hn4);
        uint rx = right ? (gx - hn4) : gx;
        uint idx = ry * hn4 + rx;
        if (!bot && !right) {
            out4[gy * ld4 + gx] = reinterpret_cast<const device float4*>(C00)[idx];
        } else if (!bot && right) {
            out4[gy * ld4 + gx] = reinterpret_cast<const device float4*>(C01)[idx];
        } else if (bot && !right) {
            out4[gy * ld4 + gx] = reinterpret_cast<const device float4*>(C10)[idx];
        } else {
            float4 u3 = reinterpret_cast<const device float4*>(U3)[idx];
            float4 um = reinterpret_cast<const device float4*>(U2M5)[idx];
            float4 u2 = reinterpret_cast<const device float4*>(U2)[idx];
            out4[gy * ld4 + gx] = (u3 - u2) + um;
        }
    """,
)

_PACK_C_STITCH_F16 = mx.fast.metal_kernel(
    name="sw_pack_C_stitch_f16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Cht", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint M = params[0], hm = params[1], hn8 = params[2], peel_head = params[3], tail_start = params[4];
        uint ld8 = 2 * hn8;
        if (gx >= ld8 || gy >= M) return;
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        const device half8_t* pHt = reinterpret_cast<const device half8_t*>(Cht);
        if (gy < peel_head) {
            out8[gy * ld8 + gx] = pHt[gy * ld8 + gx];
            return;
        }
        if (gy >= tail_start) {
            uint ht_r = peel_head + (gy - tail_start);
            out8[gy * ld8 + gx] = pHt[ht_r * ld8 + gx];
            return;
        }
        uint mr = gy - peel_head;
        bool bot = (mr >= hm);
        uint ry = bot ? (mr - hm) : mr;
        bool right = (gx >= hn8);
        uint rx = right ? (gx - hn8) : gx;
        uint idx = ry * hn8 + rx;
        if (!bot && !right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device half8_t*>(C00)[idx];
        } else if (!bot && right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device half8_t*>(C01)[idx];
        } else if (bot && !right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device half8_t*>(C10)[idx];
        } else {
            half8_t u3 = reinterpret_cast<const device half8_t*>(U3)[idx];
            half8_t um = reinterpret_cast<const device half8_t*>(U2M5)[idx];
            half8_t u2 = reinterpret_cast<const device half8_t*>(U2)[idx];
            out8[gy * ld8 + gx] = {half4((float4(u3.lo) - float4(u2.lo)) + float4(um.lo)),
                                   half4((float4(u3.hi) - float4(u2.hi)) + float4(um.hi))};
        }
    """,
)

_PACK_C_STITCH_BF16 = mx.fast.metal_kernel(
    name="sw_pack_C_stitch_bf16_u4",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Cht", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint M = params[0], hm = params[1], hn8 = params[2], peel_head = params[3], tail_start = params[4];
        uint ld8 = 2 * hn8;
        if (gx >= ld8 || gy >= M) return;
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        const device uint4* pHt = reinterpret_cast<const device uint4*>(Cht);
        if (gy < peel_head) {
            out8[gy * ld8 + gx] = pHt[gy * ld8 + gx];
            return;
        }
        if (gy >= tail_start) {
            uint ht_r = peel_head + (gy - tail_start);
            out8[gy * ld8 + gx] = pHt[ht_r * ld8 + gx];
            return;
        }
        uint mr = gy - peel_head;
        bool bot = (mr >= hm);
        uint ry = bot ? (mr - hm) : mr;
        bool right = (gx >= hn8);
        uint rx = right ? (gx - hn8) : gx;
        uint idx = ry * hn8 + rx;
        if (!bot && !right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device uint4*>(C00)[idx];
        } else if (!bot && right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device uint4*>(C01)[idx];
        } else if (bot && !right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device uint4*>(C10)[idx];
        } else {
            float4 u3l, u3h, uml, umh, u2l, u2h;
            unpack_bf16_u4(reinterpret_cast<const device uint4*>(U3)[idx],   u3l, u3h);
            unpack_bf16_u4(reinterpret_cast<const device uint4*>(U2M5)[idx], uml, umh);
            unpack_bf16_u4(reinterpret_cast<const device uint4*>(U2)[idx],   u2l, u2h);
            out8[gy * ld8 + gx] = pack_bf16_u4((u3l - u2l) + uml, (u3h - u2h) + umh);
        }
    """,
)

# Arbitrary row-map stitch kernels: row_map[gy] < 0 -> Cht[~row_map[gy]], else mr = row_map[gy]
_PACK_C_STITCH_MAP_F32 = mx.fast.metal_kernel(
    name="sw_pack_C_stitch_map_f32",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Cht", "row_map", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint M = params[0], hm = params[1], hn4 = params[2];
        uint ld4 = 2 * hn4;
        if (gx >= ld4 || gy >= M) return;
        device float4* out4 = reinterpret_cast<device float4*>(C);
        int m = row_map[gy];
        if (m < 0) {
            uint ht_r = uint(~m);
            out4[gy * ld4 + gx] = reinterpret_cast<const device float4*>(Cht)[ht_r * ld4 + gx];
            return;
        }
        uint mr = uint(m);
        bool bot = (mr >= hm);
        uint ry = bot ? (mr - hm) : mr;
        bool right = (gx >= hn4);
        uint rx = right ? (gx - hn4) : gx;
        uint idx = ry * hn4 + rx;
        if (!bot && !right) {
            out4[gy * ld4 + gx] = reinterpret_cast<const device float4*>(C00)[idx];
        } else if (!bot && right) {
            out4[gy * ld4 + gx] = reinterpret_cast<const device float4*>(C01)[idx];
        } else if (bot && !right) {
            out4[gy * ld4 + gx] = reinterpret_cast<const device float4*>(C10)[idx];
        } else {
            float4 u3 = reinterpret_cast<const device float4*>(U3)[idx];
            float4 um = reinterpret_cast<const device float4*>(U2M5)[idx];
            float4 u2 = reinterpret_cast<const device float4*>(U2)[idx];
            out4[gy * ld4 + gx] = (u3 - u2) + um;
        }
    """,
)

_PACK_C_STITCH_MAP_F16 = mx.fast.metal_kernel(
    name="sw_pack_C_stitch_map_f16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Cht", "row_map", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint M = params[0], hm = params[1], hn8 = params[2];
        uint ld8 = 2 * hn8;
        if (gx >= ld8 || gy >= M) return;
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        int m = row_map[gy];
        if (m < 0) {
            uint ht_r = uint(~m);
            out8[gy * ld8 + gx] = reinterpret_cast<const device half8_t*>(Cht)[ht_r * ld8 + gx];
            return;
        }
        uint mr = uint(m);
        bool bot = (mr >= hm);
        uint ry = bot ? (mr - hm) : mr;
        bool right = (gx >= hn8);
        uint rx = right ? (gx - hn8) : gx;
        uint idx = ry * hn8 + rx;
        if (!bot && !right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device half8_t*>(C00)[idx];
        } else if (!bot && right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device half8_t*>(C01)[idx];
        } else if (bot && !right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device half8_t*>(C10)[idx];
        } else {
            half8_t u3 = reinterpret_cast<const device half8_t*>(U3)[idx];
            half8_t um = reinterpret_cast<const device half8_t*>(U2M5)[idx];
            half8_t u2 = reinterpret_cast<const device half8_t*>(U2)[idx];
            out8[gy * ld8 + gx] = {half4((float4(u3.lo) - float4(u2.lo)) + float4(um.lo)),
                                   half4((float4(u3.hi) - float4(u2.hi)) + float4(um.hi))};
        }
    """,
)

_PACK_C_STITCH_MAP_BF16 = mx.fast.metal_kernel(
    name="sw_pack_C_stitch_map_bf16_u4",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Cht", "row_map", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint M = params[0], hm = params[1], hn8 = params[2];
        uint ld8 = 2 * hn8;
        if (gx >= ld8 || gy >= M) return;
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        int m = row_map[gy];
        if (m < 0) {
            uint ht_r = uint(~m);
            out8[gy * ld8 + gx] = reinterpret_cast<const device uint4*>(Cht)[ht_r * ld8 + gx];
            return;
        }
        uint mr = uint(m);
        bool bot = (mr >= hm);
        uint ry = bot ? (mr - hm) : mr;
        bool right = (gx >= hn8);
        uint rx = right ? (gx - hn8) : gx;
        uint idx = ry * hn8 + rx;
        if (!bot && !right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device uint4*>(C00)[idx];
        } else if (!bot && right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device uint4*>(C01)[idx];
        } else if (bot && !right) {
            out8[gy * ld8 + gx] = reinterpret_cast<const device uint4*>(C10)[idx];
        } else {
            float4 u3l, u3h, uml, umh, u2l, u2h;
            unpack_bf16_u4(reinterpret_cast<const device uint4*>(U3)[idx],   u3l, u3h);
            unpack_bf16_u4(reinterpret_cast<const device uint4*>(U2M5)[idx], uml, umh);
            unpack_bf16_u4(reinterpret_cast<const device uint4*>(U2)[idx],   u2l, u2h);
            out8[gy * ld8 + gx] = pack_bf16_u4((u3l - u2l) + uml, (u3h - u2h) + umh);
        }
    """,
)


# ---------------------------------------------------------------------------
# 1F. Prologue Fusion Kernels (M >= 4096):
#     (a) FUSED_SWIGLU_A: reads (gate, up) once, computes silu(g)*u in FP32
#         registers, emits (S2, S4, S1, S3, A00, A01, A11) skipping unused A10.
#     (b) FUSED_RMSNORM_A7: single-pass register-resident RMSNorm -> 7-tuple
#         (S2, S4, S1, S3, A00, A01, A11) for post_attention_layernorm -> gate/up.
#     (c) FUSED_RMSNORM_AXN: single-pass register-resident RMSNorm -> (xn, S2,
#         S4, S1, S3) for input_layernorm -> q_proj (+ k_proj/v_proj via xn).
# ---------------------------------------------------------------------------

_FUSED_SWIGLU_A_F16 = mx.fast.metal_kernel(
    name="sw_fused_swiglu_A_f16",
    input_names=["G", "U", "params"],  # [hm, hk8, ld8, rowOff]
    output_names=["S2", "S4", "S1", "S3", "A00s", "A01s", "A11s"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hk8 = params[1], ld8 = params[2], rowOff = params[3];
        if (gx >= hk8 || gy >= hm) return;
        const device half8_t* G8 = reinterpret_cast<const device half8_t*>(G);
        const device half8_t* U8 = reinterpret_cast<const device half8_t*>(U);
        device half8_t* o_S2 = reinterpret_cast<device half8_t*>(S2);
        device half8_t* o_S4 = reinterpret_cast<device half8_t*>(S4);
        device half8_t* o_S1 = reinterpret_cast<device half8_t*>(S1);
        device half8_t* o_S3 = reinterpret_cast<device half8_t*>(S3);
        device half8_t* o_00 = reinterpret_cast<device half8_t*>(A00s);
        device half8_t* o_01 = reinterpret_cast<device half8_t*>(A01s);
        device half8_t* o_11 = reinterpret_cast<device half8_t*>(A11s);
        uint r0 = (rowOff + gy) * ld8 + gx;
        uint r1 = (rowOff + gy + hm) * ld8 + gx;
        half8_t g00 = G8[r0], g01 = G8[r0 + hk8], g10 = G8[r1], g11 = G8[r1 + hk8];
        half8_t u00 = U8[r0], u01 = U8[r0 + hk8], u10 = U8[r1], u11 = U8[r1 + hk8];
        float4 g00l = float4(g00.lo), g00h = float4(g00.hi);
        float4 g01l = float4(g01.lo), g01h = float4(g01.hi);
        float4 g10l = float4(g10.lo), g10h = float4(g10.hi);
        float4 g11l = float4(g11.lo), g11h = float4(g11.hi);
        float4 a00l = (g00l / (1.0f + exp(-g00l))) * float4(u00.lo);
        float4 a00h = (g00h / (1.0f + exp(-g00h))) * float4(u00.hi);
        float4 a01l = (g01l / (1.0f + exp(-g01l))) * float4(u01.lo);
        float4 a01h = (g01h / (1.0f + exp(-g01h))) * float4(u01.hi);
        float4 a10l = (g10l / (1.0f + exp(-g10l))) * float4(u10.lo);
        float4 a10h = (g10h / (1.0f + exp(-g10h))) * float4(u10.hi);
        float4 a11l = (g11l / (1.0f + exp(-g11l))) * float4(u11.lo);
        float4 a11h = (g11h / (1.0f + exp(-g11h))) * float4(u11.hi);
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint o = gy * hk8 + gx;
        o_S2[o] = {half4(s2l),  half4(s2h)};
        o_S4[o] = {half4(s4l),  half4(s4h)};
        o_S1[o] = {half4(s1l),  half4(s1h)};
        o_S3[o] = {half4(s3l),  half4(s3h)};
        o_00[o] = {half4(a00l), half4(a00h)};
        o_01[o] = {half4(a01l), half4(a01h)};
        o_11[o] = {half4(a11l), half4(a11h)};
    """,
)

_FUSED_SWIGLU_A_BF16 = mx.fast.metal_kernel(
    name="sw_fused_swiglu_A_bf16_u4",
    input_names=["G", "U", "params"],
    output_names=["S2", "S4", "S1", "S3", "A00s", "A01s", "A11s"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hk8 = params[1], ld8 = params[2], rowOff = params[3];
        if (gx >= hk8 || gy >= hm) return;
        const device uint4* G8 = reinterpret_cast<const device uint4*>(G);
        const device uint4* U8 = reinterpret_cast<const device uint4*>(U);
        device uint4* o_S2 = reinterpret_cast<device uint4*>(S2);
        device uint4* o_S4 = reinterpret_cast<device uint4*>(S4);
        device uint4* o_S1 = reinterpret_cast<device uint4*>(S1);
        device uint4* o_S3 = reinterpret_cast<device uint4*>(S3);
        device uint4* o_00 = reinterpret_cast<device uint4*>(A00s);
        device uint4* o_01 = reinterpret_cast<device uint4*>(A01s);
        device uint4* o_11 = reinterpret_cast<device uint4*>(A11s);
        uint r0 = (rowOff + gy) * ld8 + gx;
        uint r1 = (rowOff + gy + hm) * ld8 + gx;
        float4 g00l, g00h, g01l, g01h, g10l, g10h, g11l, g11h;
        float4 u00l, u00h, u01l, u01h, u10l, u10h, u11l, u11h;
        unpack_bf16_u4(G8[r0],       g00l, g00h); unpack_bf16_u4(U8[r0],       u00l, u00h);
        unpack_bf16_u4(G8[r0 + hk8], g01l, g01h); unpack_bf16_u4(U8[r0 + hk8], u01l, u01h);
        unpack_bf16_u4(G8[r1],       g10l, g10h); unpack_bf16_u4(U8[r1],       u10l, u10h);
        unpack_bf16_u4(G8[r1 + hk8], g11l, g11h); unpack_bf16_u4(U8[r1 + hk8], u11l, u11h);
        float4 a00l = (g00l / (1.0f + exp(-g00l))) * u00l;
        float4 a00h = (g00h / (1.0f + exp(-g00h))) * u00h;
        float4 a01l = (g01l / (1.0f + exp(-g01l))) * u01l;
        float4 a01h = (g01h / (1.0f + exp(-g01h))) * u01h;
        float4 a10l = (g10l / (1.0f + exp(-g10l))) * u10l;
        float4 a10h = (g10h / (1.0f + exp(-g10h))) * u10h;
        float4 a11l = (g11l / (1.0f + exp(-g11l))) * u11l;
        float4 a11h = (g11h / (1.0f + exp(-g11h))) * u11h;
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint o = gy * hk8 + gx;
        o_S2[o] = pack_bf16_u4(s2l,  s2h);
        o_S4[o] = pack_bf16_u4(s4l,  s4h);
        o_S1[o] = pack_bf16_u4(s1l,  s1h);
        o_S3[o] = pack_bf16_u4(s3l,  s3h);
        o_00[o] = pack_bf16_u4(a00l, a00h);
        o_01[o] = pack_bf16_u4(a01l, a01h);
        o_11[o] = pack_bf16_u4(a11l, a11h);
    """,
)

_FUSED_RMSNORM_A7_F16 = mx.fast.metal_kernel(
    name="sw_fused_rmsnorm_A7_f16",
    input_names=["H", "Wn", "params"],  # [hm, hk8, ld8, rowOff, eps_bits]
    output_names=["S2", "S4", "S1", "S3", "A00s", "A01s", "A11s"],
    header=_COMMON_HEADER,
    source=r"""
        uint gy  = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint tg  = threads_per_threadgroup.x;
        uint hm = params[0], hk8 = params[1], ld8 = params[2], rowOff = params[3];
        float eps = as_type<float>(params[4]);
        if (gy >= hm) return;
        const device half8_t* H8 = reinterpret_cast<const device half8_t*>(H);
        const device half8_t* W8 = reinterpret_cast<const device half8_t*>(Wn);
        uint r0 = (rowOff + gy) * ld8;
        uint r1 = (rowOff + gy + hm) * ld8;
        float4 h00l = 0, h00h = 0, h01l = 0, h01h = 0, h10l = 0, h10h = 0, h11l = 0, h11h = 0;
        float sq0 = 0.0f, sq1 = 0.0f;
        if (tid < hk8) {
            half8_t x00 = H8[r0 + tid], x01 = H8[r0 + hk8 + tid];
            half8_t x10 = H8[r1 + tid], x11 = H8[r1 + hk8 + tid];
            h00l = float4(x00.lo); h00h = float4(x00.hi);
            h01l = float4(x01.lo); h01h = float4(x01.hi);
            h10l = float4(x10.lo); h10h = float4(x10.hi);
            h11l = float4(x11.lo); h11h = float4(x11.hi);
            sq0 = dot(h00l, h00l) + dot(h00h, h00h) + dot(h01l, h01l) + dot(h01h, h01h);
            sq1 = dot(h10l, h10l) + dot(h10h, h10h) + dot(h11l, h11l) + dot(h11h, h11h);
        }
        sq0 = simd_sum(sq0);
        sq1 = simd_sum(sq1);
        threadgroup float sm0[32], sm1[32];
        uint sid = tid >> 5, lid = tid & 31;
        if (lid == 0) { sm0[sid] = sq0; sm1[sid] = sq1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_simd = (tg + 31) >> 5;
        if (sid == 0) {
            float v0 = (lid < n_simd) ? sm0[lid] : 0.0f;
            float v1 = (lid < n_simd) ? sm1[lid] : 0.0f;
            v0 = simd_sum(v0); v1 = simd_sum(v1);
            if (lid == 0) {
                float invK = 1.0f / float(hk8 * 16u);
                sm0[0] = rsqrt(v0 * invK + eps);
                sm1[0] = rsqrt(v1 * invK + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= hk8) return;
        float inv0 = sm0[0], inv1 = sm1[0];
        half8_t w0 = W8[tid], w1 = W8[hk8 + tid];
        float4 w0l = float4(w0.lo), w0h = float4(w0.hi), w1l = float4(w1.lo), w1h = float4(w1.hi);
        float4 a00l = h00l * inv0 * w0l, a00h = h00h * inv0 * w0h;
        float4 a01l = h01l * inv0 * w1l, a01h = h01h * inv0 * w1h;
        float4 a10l = h10l * inv1 * w0l, a10h = h10h * inv1 * w0h;
        float4 a11l = h11l * inv1 * w1l, a11h = h11h * inv1 * w1h;
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint o = gy * hk8 + tid;
        reinterpret_cast<device half8_t*>(S2)[o]   = {half4(s2l),  half4(s2h)};
        reinterpret_cast<device half8_t*>(S4)[o]   = {half4(s4l),  half4(s4h)};
        reinterpret_cast<device half8_t*>(S1)[o]   = {half4(s1l),  half4(s1h)};
        reinterpret_cast<device half8_t*>(S3)[o]   = {half4(s3l),  half4(s3h)};
        reinterpret_cast<device half8_t*>(A00s)[o] = {half4(a00l), half4(a00h)};
        reinterpret_cast<device half8_t*>(A01s)[o] = {half4(a01l), half4(a01h)};
        reinterpret_cast<device half8_t*>(A11s)[o] = {half4(a11l), half4(a11h)};
    """,
)

_FUSED_RMSNORM_A7_BF16 = mx.fast.metal_kernel(
    name="sw_fused_rmsnorm_A7_bf16_u4",
    input_names=["H", "Wn", "params"],
    output_names=["S2", "S4", "S1", "S3", "A00s", "A01s", "A11s"],
    header=_COMMON_HEADER,
    source=r"""
        uint gy  = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint tg  = threads_per_threadgroup.x;
        uint hm = params[0], hk8 = params[1], ld8 = params[2], rowOff = params[3];
        float eps = as_type<float>(params[4]);
        if (gy >= hm) return;
        const device uint4* H8 = reinterpret_cast<const device uint4*>(H);
        const device uint4* W8 = reinterpret_cast<const device uint4*>(Wn);
        uint r0 = (rowOff + gy) * ld8;
        uint r1 = (rowOff + gy + hm) * ld8;
        float4 h00l = 0, h00h = 0, h01l = 0, h01h = 0, h10l = 0, h10h = 0, h11l = 0, h11h = 0;
        float sq0 = 0.0f, sq1 = 0.0f;
        if (tid < hk8) {
            unpack_bf16_u4(H8[r0 + tid],       h00l, h00h);
            unpack_bf16_u4(H8[r0 + hk8 + tid], h01l, h01h);
            unpack_bf16_u4(H8[r1 + tid],       h10l, h10h);
            unpack_bf16_u4(H8[r1 + hk8 + tid], h11l, h11h);
            sq0 = dot(h00l, h00l) + dot(h00h, h00h) + dot(h01l, h01l) + dot(h01h, h01h);
            sq1 = dot(h10l, h10l) + dot(h10h, h10h) + dot(h11l, h11l) + dot(h11h, h11h);
        }
        sq0 = simd_sum(sq0);
        sq1 = simd_sum(sq1);
        threadgroup float sm0[32], sm1[32];
        uint sid = tid >> 5, lid = tid & 31;
        if (lid == 0) { sm0[sid] = sq0; sm1[sid] = sq1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_simd = (tg + 31) >> 5;
        if (sid == 0) {
            float v0 = (lid < n_simd) ? sm0[lid] : 0.0f;
            float v1 = (lid < n_simd) ? sm1[lid] : 0.0f;
            v0 = simd_sum(v0); v1 = simd_sum(v1);
            if (lid == 0) {
                float invK = 1.0f / float(hk8 * 16u);
                sm0[0] = rsqrt(v0 * invK + eps);
                sm1[0] = rsqrt(v1 * invK + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= hk8) return;
        float inv0 = sm0[0], inv1 = sm1[0];
        float4 w0l, w0h, w1l, w1h;
        unpack_bf16_u4(W8[tid],       w0l, w0h);
        unpack_bf16_u4(W8[hk8 + tid], w1l, w1h);
        float4 a00l = h00l * inv0 * w0l, a00h = h00h * inv0 * w0h;
        float4 a01l = h01l * inv0 * w1l, a01h = h01h * inv0 * w1h;
        float4 a10l = h10l * inv1 * w0l, a10h = h10h * inv1 * w0h;
        float4 a11l = h11l * inv1 * w1l, a11h = h11h * inv1 * w1h;
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint o = gy * hk8 + tid;
        reinterpret_cast<device uint4*>(S2)[o]   = pack_bf16_u4(s2l,  s2h);
        reinterpret_cast<device uint4*>(S4)[o]   = pack_bf16_u4(s4l,  s4h);
        reinterpret_cast<device uint4*>(S1)[o]   = pack_bf16_u4(s1l,  s1h);
        reinterpret_cast<device uint4*>(S3)[o]   = pack_bf16_u4(s3l,  s3h);
        reinterpret_cast<device uint4*>(A00s)[o] = pack_bf16_u4(a00l, a00h);
        reinterpret_cast<device uint4*>(A01s)[o] = pack_bf16_u4(a01l, a01h);
        reinterpret_cast<device uint4*>(A11s)[o] = pack_bf16_u4(a11l, a11h);
    """,
)

_FUSED_RMSNORM_AXN_F16 = mx.fast.metal_kernel(
    name="sw_fused_rmsnorm_AXN_f16",
    input_names=["H", "Wn", "params"],  # [hm, hk8, ld8, rowOff, eps_bits]
    output_names=["xn", "S2", "S4", "S1", "S3"],
    header=_COMMON_HEADER,
    source=r"""
        uint gy  = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint tg  = threads_per_threadgroup.x;
        uint hm = params[0], hk8 = params[1], ld8 = params[2], rowOff = params[3];
        float eps = as_type<float>(params[4]);
        if (gy >= hm) return;
        const device half8_t* H8 = reinterpret_cast<const device half8_t*>(H);
        const device half8_t* W8 = reinterpret_cast<const device half8_t*>(Wn);
        uint r0 = (rowOff + gy) * ld8;
        uint r1 = (rowOff + gy + hm) * ld8;
        float4 h00l = 0, h00h = 0, h01l = 0, h01h = 0, h10l = 0, h10h = 0, h11l = 0, h11h = 0;
        float sq0 = 0.0f, sq1 = 0.0f;
        if (tid < hk8) {
            half8_t x00 = H8[r0 + tid], x01 = H8[r0 + hk8 + tid];
            half8_t x10 = H8[r1 + tid], x11 = H8[r1 + hk8 + tid];
            h00l = float4(x00.lo); h00h = float4(x00.hi);
            h01l = float4(x01.lo); h01h = float4(x01.hi);
            h10l = float4(x10.lo); h10h = float4(x10.hi);
            h11l = float4(x11.lo); h11h = float4(x11.hi);
            sq0 = dot(h00l, h00l) + dot(h00h, h00h) + dot(h01l, h01l) + dot(h01h, h01h);
            sq1 = dot(h10l, h10l) + dot(h10h, h10h) + dot(h11l, h11l) + dot(h11h, h11h);
        }
        sq0 = simd_sum(sq0);
        sq1 = simd_sum(sq1);
        threadgroup float sm0[32], sm1[32];
        uint sid = tid >> 5, lid = tid & 31;
        if (lid == 0) { sm0[sid] = sq0; sm1[sid] = sq1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_simd = (tg + 31) >> 5;
        if (sid == 0) {
            float v0 = (lid < n_simd) ? sm0[lid] : 0.0f;
            float v1 = (lid < n_simd) ? sm1[lid] : 0.0f;
            v0 = simd_sum(v0); v1 = simd_sum(v1);
            if (lid == 0) {
                float invK = 1.0f / float(hk8 * 16u);
                sm0[0] = rsqrt(v0 * invK + eps);
                sm1[0] = rsqrt(v1 * invK + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= hk8) return;
        float inv0 = sm0[0], inv1 = sm1[0];
        half8_t w0 = W8[tid], w1 = W8[hk8 + tid];
        float4 w0l = float4(w0.lo), w0h = float4(w0.hi), w1l = float4(w1.lo), w1h = float4(w1.hi);
        float4 a00l = h00l * inv0 * w0l, a00h = h00h * inv0 * w0h;
        float4 a01l = h01l * inv0 * w1l, a01h = h01h * inv0 * w1h;
        float4 a10l = h10l * inv1 * w0l, a10h = h10h * inv1 * w0h;
        float4 a11l = h11l * inv1 * w1l, a11h = h11h * inv1 * w1h;
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint xn_r0 = gy * ld8, xn_r1 = (gy + hm) * ld8;
        device half8_t* o_xn = reinterpret_cast<device half8_t*>(xn);
        o_xn[xn_r0 + tid]       = {half4(a00l), half4(a00h)};
        o_xn[xn_r0 + hk8 + tid] = {half4(a01l), half4(a01h)};
        o_xn[xn_r1 + tid]       = {half4(a10l), half4(a10h)};
        o_xn[xn_r1 + hk8 + tid] = {half4(a11l), half4(a11h)};
        uint o = gy * hk8 + tid;
        reinterpret_cast<device half8_t*>(S2)[o] = {half4(s2l), half4(s2h)};
        reinterpret_cast<device half8_t*>(S4)[o] = {half4(s4l), half4(s4h)};
        reinterpret_cast<device half8_t*>(S1)[o] = {half4(s1l), half4(s1h)};
        reinterpret_cast<device half8_t*>(S3)[o] = {half4(s3l), half4(s3h)};
    """,
)

_FUSED_RMSNORM_AXN_BF16 = mx.fast.metal_kernel(
    name="sw_fused_rmsnorm_AXN_bf16_u4",
    input_names=["H", "Wn", "params"],
    output_names=["xn", "S2", "S4", "S1", "S3"],
    header=_COMMON_HEADER,
    source=r"""
        uint gy  = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint tg  = threads_per_threadgroup.x;
        uint hm = params[0], hk8 = params[1], ld8 = params[2], rowOff = params[3];
        float eps = as_type<float>(params[4]);
        if (gy >= hm) return;
        const device uint4* H8 = reinterpret_cast<const device uint4*>(H);
        const device uint4* W8 = reinterpret_cast<const device uint4*>(Wn);
        uint r0 = (rowOff + gy) * ld8;
        uint r1 = (rowOff + gy + hm) * ld8;
        float4 h00l = 0, h00h = 0, h01l = 0, h01h = 0, h10l = 0, h10h = 0, h11l = 0, h11h = 0;
        float sq0 = 0.0f, sq1 = 0.0f;
        if (tid < hk8) {
            unpack_bf16_u4(H8[r0 + tid],       h00l, h00h);
            unpack_bf16_u4(H8[r0 + hk8 + tid], h01l, h01h);
            unpack_bf16_u4(H8[r1 + tid],       h10l, h10h);
            unpack_bf16_u4(H8[r1 + hk8 + tid], h11l, h11h);
            sq0 = dot(h00l, h00l) + dot(h00h, h00h) + dot(h01l, h01l) + dot(h01h, h01h);
            sq1 = dot(h10l, h10l) + dot(h10h, h10h) + dot(h11l, h11l) + dot(h11h, h11h);
        }
        sq0 = simd_sum(sq0);
        sq1 = simd_sum(sq1);
        threadgroup float sm0[32], sm1[32];
        uint sid = tid >> 5, lid = tid & 31;
        if (lid == 0) { sm0[sid] = sq0; sm1[sid] = sq1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_simd = (tg + 31) >> 5;
        if (sid == 0) {
            float v0 = (lid < n_simd) ? sm0[lid] : 0.0f;
            float v1 = (lid < n_simd) ? sm1[lid] : 0.0f;
            v0 = simd_sum(v0); v1 = simd_sum(v1);
            if (lid == 0) {
                float invK = 1.0f / float(hk8 * 16u);
                sm0[0] = rsqrt(v0 * invK + eps);
                sm1[0] = rsqrt(v1 * invK + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= hk8) return;
        float inv0 = sm0[0], inv1 = sm1[0];
        float4 w0l, w0h, w1l, w1h;
        unpack_bf16_u4(W8[tid],       w0l, w0h);
        unpack_bf16_u4(W8[hk8 + tid], w1l, w1h);
        float4 a00l = h00l * inv0 * w0l, a00h = h00h * inv0 * w0h;
        float4 a01l = h01l * inv0 * w1l, a01h = h01h * inv0 * w1h;
        float4 a10l = h10l * inv1 * w0l, a10h = h10h * inv1 * w0h;
        float4 a11l = h11l * inv1 * w1l, a11h = h11h * inv1 * w1h;
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint xn_r0 = gy * ld8, xn_r1 = (gy + hm) * ld8;
        device uint4* o_xn = reinterpret_cast<device uint4*>(xn);
        o_xn[xn_r0 + tid]       = pack_bf16_u4(a00l, a00h);
        o_xn[xn_r0 + hk8 + tid] = pack_bf16_u4(a01l, a01h);
        o_xn[xn_r1 + tid]       = pack_bf16_u4(a10l, a10h);
        o_xn[xn_r1 + hk8 + tid] = pack_bf16_u4(a11l, a11h);
        uint o = gy * hk8 + tid;
        reinterpret_cast<device uint4*>(S2)[o] = pack_bf16_u4(s2l, s2h);
        reinterpret_cast<device uint4*>(S4)[o] = pack_bf16_u4(s4l, s4h);
        reinterpret_cast<device uint4*>(S1)[o] = pack_bf16_u4(s1l, s1h);
        reinterpret_cast<device uint4*>(S3)[o] = pack_bf16_u4(s3l, s3h);
    """,
)


def _call_fused_swiglu_A(G, U, row_off: int, mainM: int, K: int, dtype):
    hm, hk = mainM // 2, K // 2
    hk8, ld8 = hk // 8, K // 8
    kS = _FUSED_SWIGLU_A_F16 if dtype == mx.float16 else _FUSED_SWIGLU_A_BF16
    params = mx.array([hm, hk8, ld8, row_off], dtype=mx.uint32)
    return kS(
        inputs=[G, U, params],
        grid=(hk8, hm, 1),
        threadgroup=(min(32, hk8), min(8, hm), 1),
        output_shapes=[(hm, hk)] * 7,
        output_dtypes=[dtype] * 7,
    )


def _float_to_u32(val: float) -> int:
    import struct
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _call_fused_rmsnorm_A7(H, Wn, eps: float, row_off: int, mainM: int, K: int, dtype):
    hm, hk = mainM // 2, K // 2
    hk8, ld8 = hk // 8, K // 8
    assert hk8 <= 1024
    tg = 256 if hk8 <= 256 else (512 if hk8 <= 512 else 1024)
    kR = _FUSED_RMSNORM_A7_F16 if dtype == mx.float16 else _FUSED_RMSNORM_A7_BF16
    params = mx.array([hm, hk8, ld8, row_off, _float_to_u32(eps)], dtype=mx.uint32)
    return kR(
        inputs=[H, Wn, params],
        grid=(tg, hm, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(hm, hk)] * 7,
        output_dtypes=[dtype] * 7,
    )


def _call_fused_rmsnorm_AXN(H, Wn, eps: float, row_off: int, mainM: int, K: int, dtype):
    hm, hk = mainM // 2, K // 2
    hk8, ld8 = hk // 8, K // 8
    assert hk8 <= 1024
    tg = 256 if hk8 <= 256 else (512 if hk8 <= 512 else 1024)
    kR = _FUSED_RMSNORM_AXN_F16 if dtype == mx.float16 else _FUSED_RMSNORM_AXN_BF16
    params = mx.array([hm, hk8, ld8, row_off, _float_to_u32(eps)], dtype=mx.uint32)
    return kR(
        inputs=[H, Wn, params],
        grid=(tg, hm, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(mainM, K), (hm, hk), (hm, hk), (hm, hk), (hm, hk)],
        output_dtypes=[dtype] * 5,
    )


def _get_stitch_kernel(dtype):
    if dtype == mx.float16:
        return _PACK_C_STITCH_F16, _PACK_C_STITCH_MAP_F16, 8
    elif dtype == mx.bfloat16:
        return _PACK_C_STITCH_BF16, _PACK_C_STITCH_MAP_BF16, 8
    elif dtype == mx.float32:
        return _PACK_C_STITCH_F32, _PACK_C_STITCH_MAP_F32, 4
    raise ValueError(f"Unsupported dtype: {dtype}")


def _call_pack_C_stitch(C00, C01, C10, U3, U2M5, U2, Cht, M, peel_head, tail_start, dtype):
    hm, hn = C00.shape
    kSt, _, vec = _get_stitch_kernel(dtype)
    hnV = hn // vec
    N_V = 2 * hnV
    params = mx.array([M, hm, hnV, peel_head, tail_start], dtype=mx.uint32)
    return kSt(
        inputs=[C00, C01, C10, U3, U2M5, U2, Cht, params],
        grid=(N_V, M, 1),
        threadgroup=(min(32, N_V), min(8, M), 1),
        output_shapes=[(M, 2 * hn)],
        output_dtypes=[dtype],
    )[0]


def _call_pack_C_stitch_map(C00, C01, C10, U3, U2M5, U2, Cht, row_map, M, dtype):
    hm, hn = C00.shape
    _, kStMap, vec = _get_stitch_kernel(dtype)
    hnV = hn // vec
    N_V = 2 * hnV
    params = mx.array([M, hm, hnV], dtype=mx.uint32)
    return kStMap(
        inputs=[C00, C01, C10, U3, U2M5, U2, Cht, row_map, params],
        grid=(N_V, M, 1),
        threadgroup=(min(32, N_V), min(8, M), 1),
        output_shapes=[(M, 2 * hn)],
        output_dtypes=[dtype],
    )[0]


# ---------------------------------------------------------------------------
# 1E. Kernel dispatch helpers
# ---------------------------------------------------------------------------

def _get_kernels(dtype):
    if dtype == mx.float16:
        return (
            _FUSED_A_F16, _FUSED_WT_F16, _PACK_C_F16, _PACK_C_ACC_F16,
            _ROW_ABSMAX_F16, _FUSED_A_SCALED_F16, _PACK_C_UNSCALE_F16, 8,
        )
    elif dtype == mx.bfloat16:
        return (
            _FUSED_A_BF16, _FUSED_WT_BF16, _PACK_C_BF16, _PACK_C_ACC_BF16,
            _ROW_ABSMAX_BF16, _FUSED_A_SCALED_BF16, _PACK_C_UNSCALE_BF16, 8,
        )
    elif dtype == mx.float32:
        return (
            _FUSED_A_F32, _FUSED_WT_F32, _PACK_C_F32, _PACK_C_ACC_F32,
            _ROW_ABSMAX_F32, _FUSED_A_SCALED_F32, _PACK_C_UNSCALE_F32, 4,
        )
    raise ValueError(f"Unsupported dtype: {dtype}")


def _call_fused_A_strided(A_base, row_off, col_off, M, K, ldA, dtype):
    hm, hk = M // 2, K // 2
    kA, _, _, _, _, _, _, vec = _get_kernels(dtype)
    hkV = hk // vec
    ldV = ldA // vec
    colV = col_off // vec
    params = mx.array([hm, hkV, ldV, row_off, colV], dtype=mx.uint32)
    return kA(
        inputs=[A_base, params],
        grid=(hkV, hm, 1),
        threadgroup=(min(16, hkV), min(16, hm), 1),
        output_shapes=[(hm, hk)] * 4,
        output_dtypes=[dtype] * 4,
    )


def _call_fused_WT_strided(W_base, row_off, col_off, N, K, ldW, dtype):
    hn, hk = N // 2, K // 2
    _, kW, _, _, _, _, _, vec = _get_kernels(dtype)
    hkV = hk // vec
    ldV = ldW // vec
    colV = col_off // vec
    params = mx.array([hn, hkV, ldV, row_off, colV], dtype=mx.uint32)
    return kW(
        inputs=[W_base, params],
        grid=(hkV, hn, 1),
        threadgroup=(min(16, hkV), min(16, hn), 1),
        output_shapes=[(hn, hk)] * 4,
        output_dtypes=[dtype] * 4,
    )


def _call_row_absmax(A_base, row_off, M, K, ldA, dtype, pow2: bool = True):
    _, _, _, _, kMax, _, _, vec = _get_kernels(dtype)
    KV = K // vec
    ldV = ldA // vec
    tg = 256 if KV >= 256 else (128 if KV >= 128 else 64)
    params = mx.array([M, KV, ldV, row_off, 1 if pow2 else 0], dtype=mx.uint32)
    return kMax(
        inputs=[A_base, params],
        grid=(M * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(M,), (M,)],
        output_dtypes=[mx.float32, mx.float32],
    )


def _call_fused_A_scaled(A_base, inv_sc, row_off, M, K, ldA, dtype):
    hm, hk = M // 2, K // 2
    _, _, _, _, _, kAs, _, vec = _get_kernels(dtype)
    hkV = hk // vec
    ldV = ldA // vec
    params = mx.array([hm, hkV, ldV, row_off], dtype=mx.uint32)
    return kAs(
        inputs=[A_base, inv_sc, params],
        grid=(hkV, hm, 1),
        threadgroup=(min(16, hkV), min(16, hm), 1),
        output_shapes=[(hm, hk)] * 7,
        output_dtypes=[dtype] * 7,
    )


def _call_pack_C(C00, C01, C10, U3, U2M5, U2, dtype, acc=None, alpha=1.0, sc=None):
    hm, hn = C00.shape
    _, _, kP, kPa, _, _, kPu, vec = _get_kernels(dtype)
    hnV = hn // vec
    if sc is not None:
        assert acc is None
        params = mx.array([hm, hnV], dtype=mx.uint32)
        return kPu(
            inputs=[C00, C01, C10, U3, U2M5, U2, sc, params],
            grid=(hnV, hm, 1),
            threadgroup=(min(16, hnV), min(16, hm), 1),
            output_shapes=[(2 * hm, 2 * hn)],
            output_dtypes=[dtype],
        )[0]
    if acc is None:
        params = mx.array([hm, hnV], dtype=mx.uint32)
        return kP(
            inputs=[C00, C01, C10, U3, U2M5, U2, params],
            grid=(hnV, hm, 1),
            threadgroup=(min(16, hnV), min(16, hm), 1),
            output_shapes=[(2 * hm, 2 * hn)],
            output_dtypes=[dtype],
        )[0]
    params = mx.array([hm, hnV, 1 if alpha < 0 else 0], dtype=mx.uint32)
    return kPa(
        inputs=[C00, C01, C10, U3, U2M5, U2, acc, params],
        grid=(hnV, hm, 1),
        threadgroup=(min(16, hnV), min(16, hm), 1),
        output_shapes=[(2 * hm, 2 * hn)],
        output_dtypes=[dtype],
    )[0]


def _build_arbitrary_peel_plan(
    A: Optional[mx.array],
    M: int,
    K: int,
    dtype,
    alignM: int,
    peel_head: int,
    peel_rows: Optional[Sequence[int]],
    outlier_threshold: Optional[float],
):
    """
    Build a row-peeling plan when arbitrary `peel_rows` or dynamic SIMD `outlier_threshold`
    is requested.

    Returns:
      - `("contiguous", h)` if peeled rows reduce to a contiguous prefix `[0..h-1]`
      - `("fallback", 0)` if fewer than `alignM` rows remain
      - `("map", keep_idx_arr, ht_idx_arr, row_map_arr, mainM)` for scattered row peeling
    """
    peeled: set[int] = set(range(max(0, min(peel_head, M))))
    if peel_rows is not None:
        for r in peel_rows:
            ri = int(r)
            if 0 <= ri < M:
                peeled.add(ri)

    if outlier_threshold is not None and outlier_threshold > 0.0 and A is not None:
        sc, _ = _call_row_absmax(A, 0, M, K, K, dtype, pow2=False)
        mx.eval(sc)
        sc_vals = sc.tolist()
        med = sorted(sc_vals)[M // 2]
        thr = float(outlier_threshold) * max(float(med), 1e-6)
        for idx, val in enumerate(sc_vals):
            if val > thr:
                peeled.add(idx)

    if not peeled:
        return ("contiguous", 0)
    if peeled == set(range(len(peeled))):
        return ("contiguous", len(peeled))

    availM = M - len(peeled)
    mainM = (availM // alignM) * alignM
    if mainM <= 0:
        return ("fallback", 0)

    keep_idx: list[int] = []
    ht_idx: list[int] = []
    for r in range(M):
        if r not in peeled and len(keep_idx) < mainM:
            keep_idx.append(r)
        else:
            ht_idx.append(r)

    row_map_py = [0] * M
    for pos, r in enumerate(keep_idx):
        row_map_py[r] = pos
    for pos, r in enumerate(ht_idx):
        row_map_py[r] = ~pos

    return (
        "map",
        mx.array(keep_idx, dtype=mx.uint32),
        mx.array(ht_idx, dtype=mx.uint32),
        mx.array(row_map_py, dtype=mx.int32),
        mainM,
    )


# ===========================================================================
# 2. Recursive Transpose-Aware Strassen-Winograd on MLX `steel` (NT layout)
#    Computes A_sub @ W_sub.T, zero-copy at depth=1 and depth=2, with 6th-leaf fusion.
# ===========================================================================

def _sw_nt_rec(
    A_base, a_r, a_c, M, K, ldA,
    W_base, w_r, w_c, N, ldW,
    depth: int,
    dtype,
    acc=None,
    alpha: float = 1.0,
    preA=None,
    preWT=None,
    row_sc=None,
    stitch_info=None,      # Optional (Cht, total_M, peel_head, tail_start)
    map_stitch_info=None,  # Optional (Cht, row_map, total_M)
):
    if depth == 0:
        A_v = A_base[a_r:a_r + M, a_c:a_c + K]
        W_v = W_base[w_r:w_r + N, w_c:w_c + K].T
        if acc is None:
            out = mx.matmul(A_v, W_v)
            return -out if alpha < 0 else out
        return mx.addmm(acc, A_v, W_v, alpha=alpha, beta=1.0)

    hm, hk, hn = M // 2, K // 2, N // 2

    if preA is not None:
        if len(preA) == 7:
            S2, S4, S1, S3, A00s, A01s, A11s = preA
            use_scaled_quads = True
        else:
            S2, S4, S1, S3 = preA
            use_scaled_quads = False
    else:
        S2, S4, S1, S3 = _call_fused_A_strided(A_base, a_r, a_c, M, K, ldA, dtype)
        use_scaled_quads = False

    if preWT is not None:
        if len(preWT) == 7:
            T2, T3, T4, T1, W00s, W01s, W11s = preWT
            use_pre_wquads = True
        else:
            T2, T3, T4, T1 = preWT
            use_pre_wquads = False
    else:
        T2, T3, T4, T1 = _call_fused_WT_strided(W_base, w_r, w_c, N, K, ldW, dtype)
        use_pre_wquads = False

    if use_scaled_quads:
        A00_b, a00_r, a00_c, a00_ld = A00s, 0, 0, hk
        A01_b, a01_r, a01_c, a01_ld = A01s, 0, 0, hk
        A11_b, a11_r, a11_c, a11_ld = A11s, 0, 0, hk
    else:
        A00_b, a00_r, a00_c, a00_ld = A_base, a_r,      a_c,      ldA
        A01_b, a01_r, a01_c, a01_ld = A_base, a_r,      a_c + hk, ldA
        A11_b, a11_r, a11_c, a11_ld = A_base, a_r + hm, a_c + hk, ldA

    if use_pre_wquads:
        W00_b, w00_r, w00_c, w00_ld = W00s, 0, 0, hk
        W01_b, w01_r, w01_c, w01_ld = W01s, 0, 0, hk
        W11_b, w11_r, w11_c, w11_ld = W11s, 0, 0, hk
    else:
        W00_b, w00_r, w00_c, w00_ld = W_base, w_r,      w_c,      ldW
        W01_b, w01_r, w01_c, w01_ld = W_base, w_r,      w_c + hk, ldW
        W11_b, w11_r, w11_c, w11_ld = W_base, w_r + hn, w_c + hk, ldW

    d1 = depth - 1
    M1   = _sw_nt_rec(A00_b, a00_r, a00_c, hm, hk, a00_ld, W00_b, w00_r, w00_c, hn, w00_ld, d1, dtype)
    C00  = _sw_nt_rec(A01_b, a01_r, a01_c, hm, hk, a01_ld, W01_b, w01_r, w01_c, hn, w01_ld, d1, dtype, acc=M1,   alpha=+1.0)
    U2   = _sw_nt_rec(S2,    0,     0,     hm, hk, hk,     T2,    0,     0,     hn, hk,     d1, dtype, acc=M1,   alpha=+1.0)
    U3   = _sw_nt_rec(S3,    0,     0,     hm, hk, hk,     T3,    0,     0,     hn, hk,     d1, dtype, acc=U2,   alpha=+1.0)
    C10  = _sw_nt_rec(A11_b, a11_r, a11_c, hm, hk, a11_ld, T4,    0,     0,     hn, hk,     d1, dtype, acc=U3,   alpha=-1.0)
    # 6th-leaf addmm fusion: U2M5 = U2 + S1 @ T1.T (eliminates standalone U2 + M5 kernel)
    U2M5 = _sw_nt_rec(S1,    0,     0,     hm, hk, hk,     T1,    0,     0,     hn, hk,     d1, dtype, acc=U2,   alpha=+1.0)
    C01  = _sw_nt_rec(S4,    0,     0,     hm, hk, hk,     W11_b, w11_r, w11_c, hn, w11_ld, d1, dtype, acc=U2M5, alpha=+1.0)

    if map_stitch_info is not None:
        Cht, row_map, total_M = map_stitch_info
        return _call_pack_C_stitch_map(C00, C01, C10, U3, U2M5, U2, Cht, row_map, total_M, dtype)
    if stitch_info is not None:
        Cht, total_M, p_head, t_start = stitch_info
        return _call_pack_C_stitch(C00, C01, C10, U3, U2M5, U2, Cht, total_M, p_head, t_start, dtype)
    return _call_pack_C(C00, C01, C10, U3, U2M5, U2, dtype, acc=acc, alpha=alpha, sc=row_sc)


# ===========================================================================
# 3. Shader-Free Pure-Python MLX (`@mx.compile` + `mx.addmm`) Reference Path
# ===========================================================================

@mx.compile
def _sw_A_sums(A):
    hm, hk = A.shape[0] // 2, A.shape[1] // 2
    A00, A01 = A[:hm, :hk], A[:hm, hk:]
    A10, A11 = A[hm:, :hk], A[hm:, hk:]
    S1 = A10 + A11
    S2 = S1 - A00
    S3 = A00 - A10
    S4 = A01 - S2
    return S1, S2, S3, S4


@mx.compile
def _sw_WT_sums(W):
    hn, hk = W.shape[0] // 2, W.shape[1] // 2
    W00, W01 = W[:hn, :hk], W[:hn, hk:]
    W10, W11 = W[hn:, :hk], W[hn:, hk:]
    T1 = W10 - W00
    T2 = W11 - T1
    T3 = W11 - W10
    T4 = T2 - W01
    return T1, T2, T3, T4


@mx.compile
def _sw_c11(U3, U2M5, U2):
    return (U3 - U2) + U2M5


def pure_sw_linear_k1(A, W, peel_head: int = 0, preA=None):
    """Shader-free MLX Strassen-Winograd k=1 for A @ W.T (0% permanent weight RAM)."""
    M, K = A.shape
    N = W.shape[0]
    mainM = ((M - peel_head) // 128) * 128
    if mainM <= 0 or min(K, N) < 2048 or (K % 2 != 0) or (N % 2 != 0):
        return mx.matmul(A, W.T)
    t0 = peel_head + mainM

    Am = A[peel_head:t0, :] if (peel_head > 0 or t0 < M) else A
    hm, hk, hn = mainM // 2, K // 2, N // 2
    if preA is not None:
        S1, S2, S3, S4 = preA
    else:
        S1, S2, S3, S4 = _sw_A_sums(Am)
    T1, T2, T3, T4 = _sw_WT_sums(W)

    A00, A01, A11 = Am[:hm, :hk], Am[:hm, hk:], Am[hm:, hk:]
    W00, W01, W11 = W[:hn, :hk], W[:hn, hk:], W[hn:, hk:]
    M1   = mx.matmul(A00, W00.T)
    C00  = mx.addmm(M1, A01, W01.T)
    U2   = mx.addmm(M1, S2, T2.T)
    U3   = mx.addmm(U2, S3, T3.T)
    C10  = mx.addmm(U3, A11, T4.T, alpha=-1.0, beta=1.0)
    U2M5 = mx.addmm(U2, S1, T1.T)
    C01  = mx.addmm(U2M5, S4, W11.T)
    C11  = _sw_c11(U3, U2M5, U2)
    Cm = mx.concatenate(
        [mx.concatenate([C00, C01], axis=1),
         mx.concatenate([C10, C11], axis=1)], axis=0)

    if peel_head == 0 and t0 == M:
        return Cm
    if t0 == M:
        Ch = mx.matmul(A[:peel_head, :], W.T)
        return mx.concatenate([Ch, Cm], axis=0)
    if peel_head == 0:
        Ct = mx.matmul(A[t0:, :], W.T)
        return mx.concatenate([Cm, Ct], axis=0)
    A_ht = mx.concatenate([A[:peel_head, :], A[t0:, :]], axis=0)
    C_ht = mx.matmul(A_ht, W.T)
    return mx.concatenate([C_ht[:peel_head, :], Cm, C_ht[peel_head:, :]], axis=0)


sw_pure_mlx_nt_k1 = pure_sw_linear_k1


# ===========================================================================
# 4. Top-level drop-in sw_linear_matmul(A, W) dispatcher
# ===========================================================================

def _default_dense_depth(M: int, K: int, N: int, dtype, bf16_transient_fp16: bool = True) -> int:
    if M < 1500 or min(K, N) < 2048:
        return 0
    if dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return 0
    if dtype == mx.float32 and (M < 3840 or min(K, N) < 4096):
        return 0
    vec = 4 if dtype == mx.float32 else 8
    if (K % (2 * vec) != 0) or (N % (2 * vec) != 0):
        return 0
    if (
        (dtype == mx.float16 or (dtype == mx.bfloat16 and bf16_transient_fp16))
        and M >= 1920
        and min(K, N) >= 4096
        and (K % (4 * vec) == 0)
        and (N % (4 * vec) == 0)
    ):
        return 2
    return 1


def _is_flat_preA(preA) -> bool:
    return preA is not None and isinstance(preA, (list, tuple)) and len(preA) == 7 and preA[0].ndim == 3


def sw_linear_matmul(
    A: Optional[mx.array],
    W: mx.array,
    depth: Optional[int] = None,
    backend: str = "metal",
    row_scale: bool = False,
    pow2_scale: bool = True,
    peel_head: int = 0,
    peel_rows: Optional[Sequence[int]] = None,
    outlier_threshold: Optional[float] = None,
    preA=None,
    preWT=None,
    A_ht: Optional[mx.array] = None,
    M_override: Optional[int] = None,
    flat_k2: bool = True,
    bf16_transient_fp16: bool = True,
    bf16_fp16_guard: bool = True,
    zero_sync_bf16_guard: bool = True,
    zero_mask_peel: bool = True,
    out_dtype=None,
    return_leaves: bool = False,
    m1_nn_fallback: bool = True,
    coexec_cpu_batches: int = 0,
    coexec_threads: Optional[int] = None,
) -> mx.array:
    """
    Compute `A @ W.T` using Strassen-Winograd (`Flat 7xBatch7` at k=2 with zero-row masking/padding
    and transient FP16 for BF16, or recursive 6th-leaf-fused SW at k=1 / FP32 / row-scaled).
    """
    is_flat_pA = _is_flat_preA(preA)
    if A is not None:
        M, K = A.shape
        dtype = A.dtype if out_dtype is None else out_dtype
    else:
        assert preA is not None and len(preA) == 7 and M_override is not None
        M = M_override
        K = preA[0].shape[2] * 4 if is_flat_pA else preA[0].shape[1] * 2
        dtype = out_dtype if out_dtype is not None else preA[0].dtype
    N = W.shape[0]

    def _native_fallback():
        assert A is not None
        if m1_nn_fallback and dtype == mx.float16 and K >= 8192 and M >= 512:
            from .calibration import has_m1_nt_cliff
            if has_m1_nt_cliff():
                return mx.matmul(A, mx.contiguous(W.T))
        return mx.matmul(A, W.T)

    if W.dtype != dtype or dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return _native_fallback()

    if backend == "pure" and peel_rows is None and outlier_threshold is None:
        assert A is not None
        if depth is not None and depth <= 0:
            return _native_fallback()
        if depth is None and M < 1536:
            return _native_fallback()
        return pure_sw_linear_k1(A, W, peel_head=peel_head, preA=preA)

    if depth is None:
        depth = _default_dense_depth(M, K, N, dtype, bf16_transient_fp16=bf16_transient_fp16)
    if depth <= 0:
        return _native_fallback()

    vec = 4 if dtype == mx.float32 else 8
    while depth > 0 and ((K % ((1 << depth) * vec) != 0) or (N % ((1 << depth) * vec) != 0)):
        depth -= 1
    if depth <= 0:
        return _native_fallback()

    # Fast A0+A1+A3 Flat 7xBatch7 k=2 path (dense FP16 & transient-FP16 BF16)
    if (
        depth == 2
        and flat_k2
        and backend == "metal"
        and not row_scale
        and peel_rows is None
        and (outlier_threshold is None or outlier_threshold <= 0.0)
        and (dtype == mx.float16 or (dtype == mx.bfloat16 and bf16_transient_fp16))
        and (preA is None or is_flat_pA)
        and (preWT is None or _is_flat_preA(preWT))
        and (zero_mask_peel or (peel_head == 0 and M % 256 == 0))
    ):
        from .flat_k2 import check_bf16_fp16_safe, sw_flat_k2_dense
        use_zs_guard = (
            dtype == mx.bfloat16
            and bf16_fp16_guard
            and zero_sync_bf16_guard
            and A is not None
            and not is_flat_pA
            and not return_leaves
        )
        safe = True
        if dtype == mx.bfloat16 and bf16_fp16_guard and not use_zs_guard and A is not None and not is_flat_pA:
            safe = check_bf16_fp16_safe(A, mask_head=peel_head)
        if safe:
            return sw_flat_k2_dense(
                A, W,
                mask_head=peel_head,
                preA7=preA if is_flat_pA else None,
                preW7=preWT if _is_flat_preA(preWT) else None,
                A_head=A_ht,
                M_override=M,
                out_dtype=dtype,
                return_leaves=return_leaves,
                zero_sync_bf16_guard=use_zs_guard,
                coexec_cpu_batches=coexec_cpu_batches,
                coexec_threads=coexec_threads,
            )
        # Overflow guard triggered on BF16 -> safely fall back to BF16 k=1
        depth = 1

    alignM = 64 << depth

    # Generalized arbitrary-index / dynamic SIMD outlier peeling path
    if (peel_rows is not None or (outlier_threshold is not None and outlier_threshold > 0.0)) and A is not None:
        plan = _build_arbitrary_peel_plan(A, M, K, dtype, alignM, peel_head, peel_rows, outlier_threshold)
        if plan[0] == "fallback":
            return mx.matmul(A, W.T)
        if plan[0] == "map":
            _, keep_idx_arr, ht_idx_arr, row_map_arr, mainM = plan
            A_main = mx.take(A, keep_idx_arr, axis=0)
            A_ht_map = mx.take(A, ht_idx_arr, axis=0)
            C_ht = mx.matmul(A_ht_map, W.T)
            return _sw_nt_rec(
                A_main, 0, 0, mainM, K, K,
                W, 0, 0, N, K,
                depth, dtype, preA=None, preWT=preWT, row_sc=None,
                map_stitch_info=(C_ht, row_map_arr, M),
            )
        peel_head = plan[1]

    availM = M - peel_head
    mainM = (availM // alignM) * alignM
    if mainM <= 0:
        assert A is not None
        return mx.matmul(A, W.T)

    tail_start = peel_head + mainM
    tailM = M - tail_start

    if row_scale:
        if preA is not None and isinstance(preA, tuple) and len(preA) == 2:
            sc, scaled_preA = preA
        else:
            sc, inv_sc = _call_row_absmax(A, peel_head, mainM, K, K, dtype, pow2=pow2_scale)
            scaled_preA = _call_fused_A_scaled(A, inv_sc, peel_head, mainM, K, K, dtype)
        C_main = _sw_nt_rec(
            A, peel_head, 0, mainM, K, K,
            W, 0, 0, N, K,
            depth, dtype, preA=scaled_preA, preWT=preWT, row_sc=sc,
        )
        if peel_head == 0 and tailM == 0:
            return C_main
        elif peel_head > 0 and tailM == 0:
            return mx.concatenate([mx.matmul(A[:peel_head, :], W.T), C_main], axis=0)
        elif peel_head == 0 and tailM > 0:
            return mx.concatenate([C_main, mx.matmul(A[tail_start:, :], W.T)], axis=0)
        else:
            A_ht_loc = mx.concatenate([A[:peel_head, :], A[tail_start:, :]], axis=0)
            C_ht = mx.matmul(A_ht_loc, W.T)
            return mx.concatenate([C_ht[:peel_head, :], C_main, C_ht[peel_head:, :]], axis=0)

    # Zero-concat fused _PACK_C_STITCH whenever head or tail rows are peeled
    if peel_head == 0 and tailM == 0:
        return _sw_nt_rec(
            A, 0, 0, mainM, K, K,
            W, 0, 0, N, K,
            depth, dtype, preA=preA, preWT=preWT, row_sc=None,
        )

    if A_ht is not None:
        C_ht = mx.matmul(A_ht, W.T)
    elif peel_head > 0 and tailM == 0:
        C_ht = mx.matmul(A[:peel_head, :], W.T)
    elif peel_head == 0 and tailM > 0:
        C_ht = mx.matmul(A[tail_start:, :], W.T)
    else:
        A_ht_loc = mx.concatenate([A[:peel_head, :], A[tail_start:, :]], axis=0)
        C_ht = mx.matmul(A_ht_loc, W.T)

    return _sw_nt_rec(
        A, peel_head, 0, mainM, K, K,
        W, 0, 0, N, K,
        depth, dtype, preA=preA, preWT=preWT, row_sc=None,
        stitch_info=(C_ht, M, peel_head, tail_start),
    )


def precompute_A(A: mx.array, depth: int, row_scale: bool, peel_head: int, backend: str = "metal", pow2_scale: bool = True):
    """Precompute `fused_A` once for sibling projections sharing the same input `A`."""
    M, K = A.shape
    dtype = A.dtype
    if backend == "pure":
        alignM = 128
        mainM = ((M - peel_head) // alignM) * alignM
        if mainM <= 0:
            return None
        return _sw_A_sums(A[peel_head:peel_head + mainM, :])
    alignM = 64 << depth
    mainM = ((M - peel_head) // alignM) * alignM
    if mainM <= 0:
        return None
    if row_scale:
        sc, inv_sc = _call_row_absmax(A, peel_head, mainM, K, K, dtype, pow2=pow2_scale)
        scaled_preA = _call_fused_A_scaled(A, inv_sc, peel_head, mainM, K, K, dtype)
        return (sc, scaled_preA)
    return _call_fused_A_strided(A, peel_head, 0, mainM, K, K, dtype)


# ===========================================================================
# 5. Drop-in nn.Linear wrapper (`SWLinear`) + Dispatch Policy (`SWConfig`)
# ===========================================================================

class SWConfig:
    """Global dispatch policy for drop-in `SWLinear` and `SWQuantizedLinear`."""

    def __init__(
        self,
        enabled: bool = True,
        backend: str = "metal",        # "metal" | "pure"
        max_depth_fp16: int = 2,
        max_depth_bf16: int = 1,       # Pure-BF16 cap; BF16 uses k=2 via transient FP16 when enabled
        max_depth_fp32: int = 1,
        min_M: int = 1500,             # 1500 (not 1536) so mlx-lm S=1536 (1535 prefill tokens) triggers
        min_M_quantized: int = 760,    # Quantized (Q4/Q8) crossover threshold (covers S=768 -> 767 tokens)
        min_K: int = 2048,
        min_N: int = 2048,
        min_M_k2: int = 1920,          # Covers mlx-lm S=2048 (2047 prefill tokens) with Flat 7xBatch7 + A3
        min_KN_k2: int = 4096,
        flat_k2: bool = True,          # A0: one-pass Flat 7xBatch7 <4,4,4;49> transforms at k=2
        bf16_transient_fp16: bool = True,   # A1: run BF16 k=2 in transient FP16 (faster + ~2.5x lower error)
        bf16_fp16_guard: str = "down_only", # "none" | "down_only" | "non_norm" | "all" (absmax overflow check)
        zero_sync_bf16_guard: bool = True,  # P2: zero-sync in-kernel pow2 row-group shift (eliminates mx.eval stall)
        zero_mask_peel: bool = True,        # A3: zero-row masking & padding in Flat k=2 instead of 256-row peel
        mega_fuse_swiglu: bool = True,      # I3: PackC(gate)+PackC(up)->SwiGLU->FlatA(down) mega-fusion (auto-gated on M3/M4+)
        m1_nn_fallback: bool = True,        # P3: runtime-probed copyT+NN fallback on large-K depth==0 shapes
        banded_swa: bool = True,            # P2: exact banded evaluation of 2D boolean-masked sliding-window attention
        banded_swa_block: int = 256,        # Query block size for banded sliding-window attention
        shared_attn_A: bool = True,         # P2: share FlatA across sibling q_proj + gate_proj in gated GQA
        coexec_leaf_split: bool = True,     # P1: Disjoint Flat-k=2 Leaf-Split (GPU 5/7 + CPU AMX/SME 2/7)
        coexec_cpu_batches: int = 2,        # Number of inner batches (out of 7) assigned to CPU AMX/SME
        coexec_min_flops: float = 2.0e11,   # Minimum cubic FLOPs (2*M*K*N) to engage Disjoint Leaf-Split
        coexec_threads: Optional[int] = None,  # CPU P-core thread count (None = auto via sysctl)
        row_scale_mode: str = "none",  # "none" | "all" | "non_norm" | "down_only"
        pow2_scale: bool = True,       # Exact exponent-only power-of-2 row scaling (0 mantissa loss)
        peel_head: int = 1,            # 0 or 1 (<bos> row peeling; 1 prevents <bos> contamination)
        peel_head_mode: str = "down_only",  # "all" | "non_norm" | "down_only"
        peel_rows: Optional[Sequence[int]] = None,      # Explicit sequence-start row indices for ragged batches
        skip_peel_on_cache_offset: bool = True,         # Skip head peel when KV cache offset > 0 (prefix/chunked prefill)
        outlier_threshold: Optional[float] = None,      # Optional dynamic SIMD row_absmax threshold (e.g. 32.0 * median)
        outlier_mode: str = "down_only",                # "all" | "non_norm" | "down_only"
        shared_A: bool = True,         # Share _FUSED_A / FlatA between gate_proj & up_proj (0% weight RAM)
        fuse_swiglu_A: bool = True,    # I4: Fuse SiLU(gate)*up directly into down_proj _FUSED_A (M >= 4096, k=1/rec)
        fuse_rmsnorm_A: bool = True,   # I4: Fuse RMSNorm directly into q_proj & gate/up Shared-A (M >= 4096, k=1/rec)
        apply_to_lm_head: bool = False,
    ):
        self.enabled = enabled
        self.backend = backend
        self.max_depth_fp16 = max_depth_fp16
        self.max_depth_bf16 = max_depth_bf16
        self.max_depth_fp32 = max_depth_fp32
        self.min_M = min_M
        self.min_M_quantized = min_M_quantized
        self.min_K = min_K
        self.min_N = min_N
        self.min_M_k2 = min_M_k2
        self.min_KN_k2 = min_KN_k2
        self.flat_k2 = flat_k2
        self.bf16_transient_fp16 = bf16_transient_fp16
        self.bf16_fp16_guard = bf16_fp16_guard
        self.zero_sync_bf16_guard = zero_sync_bf16_guard
        self.zero_mask_peel = zero_mask_peel
        self.mega_fuse_swiglu = mega_fuse_swiglu
        self.m1_nn_fallback = m1_nn_fallback
        self.banded_swa = banded_swa
        self.banded_swa_block = banded_swa_block
        self.shared_attn_A = shared_attn_A
        self.coexec_leaf_split = coexec_leaf_split
        self.coexec_cpu_batches = coexec_cpu_batches
        self.coexec_min_flops = coexec_min_flops
        self.coexec_threads = coexec_threads
        self.row_scale_mode = row_scale_mode
        self.pow2_scale = pow2_scale
        self.peel_head = peel_head
        self.peel_head_mode = peel_head_mode
        self.peel_rows = list(peel_rows) if peel_rows is not None else None
        self.skip_peel_on_cache_offset = skip_peel_on_cache_offset
        self.outlier_threshold = outlier_threshold
        self.outlier_mode = outlier_mode
        self.shared_A = shared_A
        self.fuse_swiglu_A = fuse_swiglu_A
        self.fuse_rmsnorm_A = fuse_rmsnorm_A
        self.apply_to_lm_head = apply_to_lm_head
        self._cache_offset_positive: bool = False

    def effective_max_depth(self, dtype) -> int:
        if dtype == mx.float16:
            return self.max_depth_fp16
        if dtype == mx.bfloat16:
            if self.flat_k2 and self.bf16_transient_fp16 and self.backend == "metal":
                return max(self.max_depth_bf16, self.max_depth_fp16)
            return self.max_depth_bf16
        if dtype == mx.float32:
            return self.max_depth_fp32
        return 0

    def should_check_bf16_guard(self, layer_name: str) -> bool:
        g = self.bf16_fp16_guard
        if not g or g == "none":
            return False
        if g is True or g == "all":
            return True
        return self._matches_mode(str(g), layer_name)

    def resolve_coexec_cpu_batches(self, M: int, K: int, N: int) -> int:
        if not self.coexec_leaf_split or self.coexec_cpu_batches <= 0:
            return 0
        if (2.0 * M * K * N) < self.coexec_min_flops:
            return 0
        b = min(6, max(1, int(self.coexec_cpu_batches)))
        if M < 3072:
            from .calibration import gpu_generation
            if 0 < gpu_generation() <= 14:
                b = min(b, 1)
        return b

    def pick_depth(self, M: int, K: int, N: int, dtype) -> int:
        if not self.enabled:
            return 0
        if M < self.min_M or K < self.min_K or N < self.min_N:
            return 0
        max_d = self.effective_max_depth(dtype)
        if self.backend == "pure":
            max_d = min(max_d, 1)
        if max_d <= 0:
            return 0

        vec = 4 if dtype == mx.float32 else 8
        if (K % (2 * vec) != 0) or (N % (2 * vec) != 0):
            return 0
        d = 1
        if (
            max_d >= 2
            and M >= self.min_M_k2
            and min(K, N) >= self.min_KN_k2
            and (K % (4 * vec) == 0)
            and (N % (4 * vec) == 0)
        ):
            d = 2
        return d

    @staticmethod
    def _matches_mode(mode: str, layer_name: str) -> bool:
        if mode == "all":
            return True
        if mode == "non_norm":
            return ("o_proj" in layer_name) or ("down_proj" in layer_name)
        if mode == "down_only":
            return "down_proj" in layer_name
        return False

    def should_row_scale(self, layer_name: str) -> bool:
        if self.row_scale_mode == "none":
            return False
        return self._matches_mode(self.row_scale_mode, layer_name)

    def get_peel_head(self, layer_name: str) -> int:
        if self.peel_head <= 0:
            return 0
        if self.skip_peel_on_cache_offset and self._cache_offset_positive:
            return 0
        return self.peel_head if self._matches_mode(self.peel_head_mode, layer_name) else 0

    def get_outlier_threshold(self, layer_name: str) -> Optional[float]:
        if self.outlier_threshold is None or self.outlier_threshold <= 0.0:
            return None
        return self.outlier_threshold if self._matches_mode(self.outlier_mode, layer_name) else None

    def resolve_peel(
        self,
        layer_name: str,
        orig_shape: Optional[Sequence[int]],
        depth: int,
    ) -> tuple[int, Optional[list[int]]]:
        """
        Resolve `(peel_head, peel_rows)` for a forward call, accounting for:
          1. `cache.offset > 0` (prefix caching / chunked prefill continuation chunks)
          2. Explicit ragged sequence-start offsets (`cfg.peel_rows`)
          3. Equal-length multi-prompt batching (`B > 1`):
             - If `(M % alignM == 0)` and `((M >> depth) % L == 0)` (e.g. `B = 4 x 2048`),
               the `B` `<bos>` rows pair exclusively with one another -> `(0, None)`.
             - Otherwise, peel all `B` sequence-start rows `[b * L for b in range(B)]`.
        """
        if self.peel_rows is not None and self._matches_mode(self.peel_head_mode, layer_name):
            if self.skip_peel_on_cache_offset and self._cache_offset_positive:
                return 0, None
            return 0, list(self.peel_rows)

        ph = self.get_peel_head(layer_name)
        if ph <= 0:
            return 0, None

        if orig_shape is not None and len(orig_shape) >= 3:
            L = int(orig_shape[-2])
            M = 1
            for d_sz in orig_shape[:-1]:
                M *= int(d_sz)
            B = M // L if L > 0 else 1
            if B > 1 and L > 0:
                alignM = 64 << depth
                leafM = M >> depth
                if ph == 1 and (M % alignM == 0) and (leafM % L == 0):
                    return 0, None
                rows = [b * L + r for b in range(B) for r in range(min(ph, L))]
                return 0, rows

        return ph, None


class SWLinear(nn.Linear):
    """Drop-in replacement for `mlx.nn.Linear` with 0% permanent weight RAM overhead."""

    def __init__(self, linear: Optional[nn.Linear], cfg: SWConfig, name: str = "", weight: Optional[mx.array] = None):
        nn.Module.__init__(self)
        if linear is not None:
            self.weight = linear.weight
            if "bias" in linear:
                self.bias = linear.bias
        else:
            assert weight is not None
            self.weight = weight
        self._cfg = cfg
        self._name = name

    def __call__(
        self,
        x: Optional[mx.array],
        preA=None,
        A_ht: Optional[mx.array] = None,
        orig_shape=None,
        out_dtype=None,
        return_leaves: bool = False,
    ):
        if x is not None:
            orig_shape = x.shape
            K = orig_shape[-1]
            M = x.size // K
            if preA is None and not return_leaves and (not self._cfg.enabled or M < self._cfg.min_M):
                return super().__call__(x)
            dtype = x.dtype if out_dtype is None else out_dtype
        else:
            assert orig_shape is not None and preA is not None
            K = orig_shape[-1]
            M = 1
            for d_sz in orig_shape[:-1]:
                M *= d_sz
            dtype = out_dtype if out_dtype is not None else preA[0].dtype
        W = self.weight
        N = W.shape[0]

        if (not self._cfg.apply_to_lm_head) and ("lm_head" in self._name):
            depth = 0
        else:
            depth = self._cfg.pick_depth(M, K, N, dtype)

        if depth == 0 or W.dtype != dtype:
            assert not return_leaves
            if self._cfg.m1_nn_fallback and dtype == mx.float16 and K >= 8192 and M >= 512 and "bias" not in self:
                from .calibration import has_m1_nt_cliff
                if has_m1_nt_cliff():
                    return mx.matmul(x, mx.contiguous(W.T))
            return super().__call__(x)

        A = x.reshape(M, K) if x is not None else None
        rscale = self._cfg.should_row_scale(self._name)
        peel_head, peel_rows = self._cfg.resolve_peel(self._name, orig_shape, depth)
        outlier_thr = self._cfg.get_outlier_threshold(self._name)
        out = sw_linear_matmul(
            A, W,
            depth=depth,
            backend=self._cfg.backend,
            row_scale=rscale,
            pow2_scale=self._cfg.pow2_scale,
            peel_head=peel_head,
            peel_rows=peel_rows,
            outlier_threshold=outlier_thr,
            preA=preA,
            A_ht=A_ht,
            M_override=M,
            flat_k2=self._cfg.flat_k2,
            bf16_transient_fp16=self._cfg.bf16_transient_fp16,
            bf16_fp16_guard=self._cfg.should_check_bf16_guard(self._name),
            zero_sync_bf16_guard=self._cfg.zero_sync_bf16_guard,
            zero_mask_peel=self._cfg.zero_mask_peel,
            out_dtype=dtype,
            return_leaves=return_leaves,
            m1_nn_fallback=self._cfg.m1_nn_fallback,
            coexec_cpu_batches=self._cfg.resolve_coexec_cpu_batches(M, K, N),
            coexec_threads=self._cfg.coexec_threads,
        )
        if return_leaves:
            return out
        if "bias" in self:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], N)


def _slice_ht_2d(T2d: mx.array, peel_head: int, tail_start: int, M: int) -> Optional[mx.array]:
    tailM = M - tail_start
    if peel_head == 0 and tailM == 0:
        return None
    if peel_head > 0 and tailM == 0:
        return T2d[:peel_head, :]
    if peel_head == 0 and tailM > 0:
        return T2d[tail_start:, :]
    return mx.concatenate([T2d[:peel_head, :], T2d[tail_start:, :]], axis=0)


def sw_down_from_gate_up(down_proj: SWLinear, g: mx.array, u: mx.array) -> mx.array:
    """Fused `SiLU(g) * u -> down_proj._FUSED_A` (avoids writing and reading `(M, d_ff)` intermediate)."""
    from mlx_lm.models.activations import swiglu
    cfg = down_proj._cfg
    orig_shape = g.shape
    K = orig_shape[-1]
    M = g.size // K
    W = down_proj.weight
    N = W.shape[0]
    dtype = g.dtype
    depth = cfg.pick_depth(M, K, N, dtype)
    peel_head, peel_rows = cfg.resolve_peel(down_proj._name, orig_shape, depth) if depth > 0 else (0, None)
    outlier_thr = cfg.get_outlier_threshold(down_proj._name)
    if (
        depth == 0
        or cfg.backend != "metal"
        or cfg.should_row_scale(down_proj._name)
        or peel_rows is not None
        or outlier_thr is not None
        or W.dtype != dtype
        or dtype not in (mx.float16, mx.bfloat16)
    ):
        return down_proj(swiglu(g, u))

    alignM = 64 << depth
    mainM = ((M - peel_head) // alignM) * alignM
    if mainM <= 0:
        return down_proj(swiglu(g, u))
    tail_start = peel_head + mainM
    G2d = g.reshape(M, K)
    U2d = u.reshape(M, K)
    preA7 = _call_fused_swiglu_A(G2d, U2d, peel_head, mainM, K, dtype)
    g_ht = _slice_ht_2d(G2d, peel_head, tail_start, M)
    A_ht = swiglu(g_ht, _slice_ht_2d(U2d, peel_head, tail_start, M)) if g_ht is not None else None
    return down_proj(None, preA=preA7, A_ht=A_ht, orig_shape=orig_shape)


def _detect_positive_cache_offset(cache) -> bool:
    """Return True when KV-cache `offset > 0` before a forward chunk executes."""
    if cache is None:
        return False
    if isinstance(cache, (list, tuple)):
        for c in cache:
            if c is not None and hasattr(c, "offset"):
                off = c.offset
                if isinstance(off, int):
                    return off > 0
                if isinstance(off, mx.array):
                    try:
                        return bool(mx.all(off > 0).item())
                    except Exception:
                        pass
                try:
                    return int(off) > 0
                except Exception:
                    pass
        return False
    if hasattr(cache, "offset"):
        off = cache.offset
        if isinstance(off, int):
            return off > 0
        if isinstance(off, mx.array):
            try:
                return bool(mx.all(off > 0).item())
            except Exception:
                return False
        try:
            return int(off) > 0
        except Exception:
            return False
    return False


def _get_text_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and isinstance(model.model, nn.Module):
        return model.model
    if (
        hasattr(model, "language_model")
        and hasattr(model.language_model, "model")
        and isinstance(model.language_model.model, nn.Module)
    ):
        return model.language_model.model
    return model


def _install_cache_offset_hook(model: nn.Module, cfg: SWConfig) -> None:
    """Hook the inner backbone forward call so `cfg._cache_offset_positive` tracks `cache.offset > 0`."""
    target = _get_text_backbone(model)
    if getattr(target, "_sw_cache_hooked", False):
        target._sw_hook_cfg = cfg
        return

    orig_cls_call = target.__class__.__call__

    def _sw_backbone_call(self, *args, **kwargs):
        hook_cfg = getattr(self, "_sw_hook_cfg", None)
        if hook_cfg is None or not hook_cfg.enabled or not hook_cfg.skip_peel_on_cache_offset:
            return orig_cls_call(self, *args, **kwargs)
        inp = args[0] if args else kwargs.get("inputs", kwargs.get("inputs_embeds"))
        if isinstance(inp, mx.array) and inp.ndim >= 2:
            seq_len = int(inp.shape[0] * inp.shape[1]) if inp.ndim >= 2 else int(inp.size)
            if seq_len < min(hook_cfg.min_M, hook_cfg.min_M_quantized):
                return orig_cls_call(self, *args, **kwargs)
        cache = kwargs.get("cache", args[1] if len(args) > 1 else None)
        prev = hook_cfg._cache_offset_positive
        hook_cfg._cache_offset_positive = _detect_positive_cache_offset(cache)
        try:
            return orig_cls_call(self, *args, **kwargs)
        finally:
            hook_cfg._cache_offset_positive = prev

    target._sw_hook_cfg = cfg
    target._sw_cache_hooked = True
    target.__class__ = type(
        f"SWCacheAware{target.__class__.__name__}",
        (target.__class__,),
        {"__call__": _sw_backbone_call},
    )


def _is_standard_swiglu_mlp(mlp: nn.Module) -> bool:
    """Verify `mlp` is a standard 3-projection SwiGLU block (`down_proj(silu(gate_proj(x)) * up_proj(x))`)."""
    if not all(hasattr(mlp, a) for a in ("gate_proj", "up_proj", "down_proj")):
        return False
    if set(mlp.children().keys()) != {"gate_proj", "up_proj", "down_proj"}:
        return False
    try:
        src = inspect.getsource(mlp.__class__.__call__)
        return ("swiglu" in src) or ("silu" in src and "gate_proj" in src and "up_proj" in src)
    except (OSError, TypeError):
        return mlp.__class__.__name__ == "MLP"


def patch_model_sw(model: nn.Module, cfg: Optional[SWConfig] = None, shared_A: Optional[bool] = None) -> int:
    """In-place drop-in replacement of all `nn.Linear` modules in `model` with `SWLinear`."""
    if cfg is None:
        cfg = SWConfig()
    if shared_A is not None:
        cfg.shared_A = shared_A
    count = 0

    def _replace(module, prefix=""):
        nonlocal count
        for k, v in list(module.children().items()):
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, nn.Linear) and not isinstance(v, SWLinear):
                if (not cfg.apply_to_lm_head) and ("lm_head" in full):
                    continue
                setattr(module, k, SWLinear(v, cfg, name=full))
                count += 1
            elif isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, nn.Module):
                        _replace(item, f"{full}.{idx}")
            elif isinstance(v, nn.Module):
                _replace(v, full)

    _replace(model)
    _install_cache_offset_hook(model, cfg)

    backbone = _get_text_backbone(model)
    if hasattr(backbone, "layers"):
        try:
            from mlx_lm.models.activations import swiglu
            from mlx_lm.models.base import scaled_dot_product_attention
        except ImportError:
            swiglu = None
            scaled_dot_product_attention = None

        for layer in backbone.layers:
            mlp = getattr(layer, "mlp", None)
            attn = getattr(layer, "self_attn", None)

            # 1. Patch SwiGLU MLP for Shared-A + optional fused_swiglu_A (toggled live via cfg)
            if (
                swiglu is not None
                and mlp is not None
                and not hasattr(mlp, "_sw_call")
                and _is_standard_swiglu_mlp(mlp)
                and isinstance(mlp.gate_proj, SWLinear)
                and isinstance(mlp.up_proj, SWLinear)
                and isinstance(mlp.down_proj, SWLinear)
            ):
                def _make_mlp_call(mlp_mod, layer_cfg):
                    def _call(x, preA=None, A_ht=None, orig_shape=None):
                        if preA is not None:
                            g = mlp_mod.gate_proj(None, preA=preA, A_ht=A_ht, orig_shape=orig_shape)
                            u = mlp_mod.up_proj(None, preA=preA, A_ht=A_ht, orig_shape=orig_shape)
                        elif layer_cfg.shared_A and layer_cfg.enabled:
                            K = x.shape[-1]
                            M = x.size // K
                            W_g = mlp_mod.gate_proj.weight
                            N = W_g.shape[0]
                            dt = x.dtype
                            depth = layer_cfg.pick_depth(M, K, N, dt)
                            ph, prows = layer_cfg.resolve_peel("gate_proj", x.shape, depth) if depth > 0 else (0, None)
                            othr = layer_cfg.get_outlier_threshold("gate_proj")
                            rscale = layer_cfg.should_row_scale("gate_proj")

                            # A0+A1+A3+I3: Flat 7xBatch7 k=2 Shared-A + optional k=2 PackC->SwiGLU->FlatA mega-fusion
                            use_flat = (
                                depth == 2
                                and layer_cfg.flat_k2
                                and layer_cfg.backend == "metal"
                                and not rscale
                                and prows is None
                                and othr is None
                                and dt == W_g.dtype
                                and (dt == mx.float16 or (dt == mx.bfloat16 and layer_cfg.bf16_transient_fp16))
                                and (layer_cfg.zero_mask_peel or (ph == 0 and M % 256 == 0))
                            )
                            if use_flat:
                                from .calibration import supports_mega_fuse_k2
                                from .flat_k2 import mega_fuse_swiglu_flat_k2, precompute_flat_A
                                A = x.reshape(M, K)
                                pA7 = precompute_flat_A(A, mask_head=ph)

                                # Check if I3 k=2 mega-fusion can fuse gate/up PackC + SwiGLU + down FlatA
                                W_d = mlp_mod.down_proj.weight
                                d_down = layer_cfg.pick_depth(M, N, W_d.shape[0], dt)
                                d_ph, d_prows = layer_cfg.resolve_peel(mlp_mod.down_proj._name, (*x.shape[:-1], N), d_down) if d_down > 0 else (0, None)
                                d_othr = layer_cfg.get_outlier_threshold(mlp_mod.down_proj._name)
                                can_mega = (
                                    layer_cfg.mega_fuse_swiglu
                                    and supports_mega_fuse_k2()
                                    and d_down == 2
                                    and ph == 0
                                    and d_prows is None
                                    and d_othr is None
                                    and not layer_cfg.should_row_scale(mlp_mod.down_proj._name)
                                    and "bias" not in mlp_mod.gate_proj
                                    and "bias" not in mlp_mod.up_proj
                                    and W_d.dtype == dt
                                )
                                if can_mega:
                                    g_leaves = mlp_mod.gate_proj(x, preA=pA7, out_dtype=dt, return_leaves=True)
                                    u_leaves = mlp_mod.up_proj(x, preA=pA7, out_dtype=dt, return_leaves=True)
                                    down_A7, A_head = mega_fuse_swiglu_flat_k2(
                                        g_leaves, u_leaves, M, N, mask_head=d_ph, head_dtype=dt,
                                    )
                                    return mlp_mod.down_proj(
                                        None,
                                        preA=down_A7,
                                        A_ht=A_head,
                                        orig_shape=(*x.shape[:-1], N),
                                        out_dtype=dt,
                                    )

                                g = mlp_mod.gate_proj(x, preA=pA7)
                                u = mlp_mod.up_proj(x, preA=pA7)
                                return mlp_mod.down_proj(swiglu(g, u))
                            elif depth > 0 and dt == W_g.dtype and prows is None and othr is None:
                                A = x.reshape(M, K)
                                pA = precompute_A(
                                    A, depth, rscale, ph,
                                    backend=layer_cfg.backend, pow2_scale=layer_cfg.pow2_scale,
                                )
                                g = mlp_mod.gate_proj(x, preA=pA)
                                u = mlp_mod.up_proj(x, preA=pA)
                            else:
                                g, u = mlp_mod.gate_proj(x), mlp_mod.up_proj(x)
                        else:
                            g, u = mlp_mod.gate_proj(x), mlp_mod.up_proj(x)

                        M_gu = g.size // g.shape[-1]
                        if (
                            layer_cfg.fuse_swiglu_A
                            and layer_cfg.enabled
                            and M_gu >= 4096
                            and not (layer_cfg.flat_k2 and layer_cfg.pick_depth(M_gu, g.shape[-1], mlp_mod.down_proj.weight.shape[0], g.dtype) == 2)
                        ):
                            return sw_down_from_gate_up(mlp_mod.down_proj, g, u)
                        return mlp_mod.down_proj(swiglu(g, u))
                    return _call

                mlp._sw_call = _make_mlp_call(mlp, cfg)
                mlp.__class__ = type(
                    "SWSharedMLP",
                    (mlp.__class__,),
                    {"__call__": lambda self, x, preA=None, A_ht=None, orig_shape=None: self._sw_call(x, preA=preA, A_ht=A_ht, orig_shape=orig_shape)},
                )

            # 2. Optionally patch standard Llama-style Attention + TransformerBlock for fused_rmsnorm_A
            if (
                cfg.fuse_rmsnorm_A
                and scaled_dot_product_attention is not None
                and attn is not None
                and not hasattr(layer, "_sw_block_call")
                and not hasattr(attn, "q_norm")
                and not hasattr(attn, "k_norm")
                and not hasattr(layer, "pre_feedforward_layernorm")
                and not hasattr(layer, "post_feedforward_layernorm")
                and all(hasattr(attn, a) for a in ("q_proj", "k_proj", "v_proj", "o_proj", "n_heads", "n_kv_heads", "rope", "scale"))
                and isinstance(attn.q_proj, SWLinear)
                and hasattr(layer, "input_layernorm")
                and hasattr(layer, "post_attention_layernorm")
                and hasattr(mlp, "_sw_call")
            ):
                def _make_attn_call(attn_mod):
                    def _call(x, mask=None, cache=None, q_preA=None):
                        B, L, D = x.shape
                        queries = attn_mod.q_proj(x, preA=q_preA) if q_preA is not None else attn_mod.q_proj(x)
                        keys, values = attn_mod.k_proj(x), attn_mod.v_proj(x)
                        queries = queries.reshape(B, L, attn_mod.n_heads, -1).transpose(0, 2, 1, 3)
                        keys = keys.reshape(B, L, attn_mod.n_kv_heads, -1).transpose(0, 2, 1, 3)
                        values = values.reshape(B, L, attn_mod.n_kv_heads, -1).transpose(0, 2, 1, 3)
                        if cache is not None:
                            queries = attn_mod.rope(queries, offset=cache.offset)
                            keys = attn_mod.rope(keys, offset=cache.offset)
                            keys, values = cache.update_and_fetch(keys, values)
                        else:
                            queries = attn_mod.rope(queries)
                            keys = attn_mod.rope(keys)
                        output = scaled_dot_product_attention(
                            queries, keys, values, cache=cache, scale=attn_mod.scale, mask=mask
                        )
                        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
                        return attn_mod.o_proj(output)
                    return _call

                attn._sw_call = _make_attn_call(attn)
                attn.__class__ = type(
                    "SWFusedPreAAttn",
                    (attn.__class__,),
                    {"__call__": lambda self, x, mask=None, cache=None, q_preA=None: self._sw_call(x, mask=mask, cache=cache, q_preA=q_preA)},
                )

                def _make_block_call(blk, layer_cfg):
                    def _call(x, mask=None, cache=None):
                        orig_shape = x.shape
                        K = orig_shape[-1]
                        M = x.size // K
                        if (
                            layer_cfg.fuse_rmsnorm_A
                            and layer_cfg.enabled
                            and layer_cfg.backend == "metal"
                            and M >= 4096
                            and x.dtype in (mx.float16, mx.bfloat16)
                        ):
                            dt = x.dtype
                            q_depth = layer_cfg.pick_depth(M, K, blk.self_attn.q_proj.weight.shape[0], dt)
                            q_ph, q_prows = layer_cfg.resolve_peel(blk.self_attn.q_proj._name, orig_shape, q_depth) if q_depth > 0 else (0, None)
                            q_rs = layer_cfg.should_row_scale(blk.self_attn.q_proj._name)
                            q_align = 64 << q_depth if q_depth > 0 else 1
                            if (
                                q_depth > 0
                                and not (layer_cfg.flat_k2 and q_depth == 2)
                                and q_ph == 0
                                and q_prows is None
                                and (not q_rs)
                                and (M % q_align == 0)
                                and (K // 16 <= 1024)
                                and (dt == mx.float16)
                            ):
                                ln1 = blk.input_layernorm
                                xn2d, S2, S4, S1, S3 = _call_fused_rmsnorm_AXN(
                                    x.reshape(M, K), ln1.weight, ln1.eps, 0, M, K, dt
                                )
                                r = blk.self_attn(xn2d.reshape(orig_shape), mask, cache, q_preA=(S2, S4, S1, S3))
                            else:
                                r = blk.self_attn(blk.input_layernorm(x), mask, cache)
                            h = x + r

                            g_depth = layer_cfg.pick_depth(M, K, blk.mlp.gate_proj.weight.shape[0], dt)
                            g_ph, g_prows = layer_cfg.resolve_peel(blk.mlp.gate_proj._name, orig_shape, g_depth) if g_depth > 0 else (0, None)
                            g_rs = layer_cfg.should_row_scale(blk.mlp.gate_proj._name)
                            g_align = 64 << g_depth if g_depth > 0 else 1
                            g_mainM = ((M - g_ph) // g_align) * g_align if g_depth > 0 else 0
                            if (
                                g_depth > 0
                                and not (layer_cfg.flat_k2 and g_depth == 2)
                                and g_prows is None
                                and (not g_rs)
                                and g_mainM > 0
                                and (K // 16 <= 1024)
                            ):
                                ln2 = blk.post_attention_layernorm
                                H2d = h.reshape(M, K)
                                preA7 = _call_fused_rmsnorm_A7(H2d, ln2.weight, ln2.eps, g_ph, g_mainM, K, dt)
                                h_ht = _slice_ht_2d(H2d, g_ph, g_ph + g_mainM, M)
                                A_ht = mx.fast.rms_norm(h_ht, ln2.weight, ln2.eps) if h_ht is not None else None
                                r2 = blk.mlp(None, preA=preA7, A_ht=A_ht, orig_shape=orig_shape)
                            else:
                                r2 = blk.mlp(blk.post_attention_layernorm(h))
                            return h + r2

                        r = blk.self_attn(blk.input_layernorm(x), mask, cache)
                        h = x + r
                        r2 = blk.mlp(blk.post_attention_layernorm(h))
                        return h + r2
                    return _call

                layer._sw_block_call = _make_block_call(layer, cfg)
                layer.__class__ = type(
                    "SWFusedBlock",
                    (layer.__class__,),
                    {"__call__": lambda self, x, mask=None, cache=None: self._sw_block_call(x, mask=mask, cache=cache)},
                )

    return count


def fuse_model_qkv_gate_up(model: nn.Module, cfg: SWConfig) -> None:
    """
    Inference-engine weight concatenation helper (0% extra permanent weight RAM):
      - Fuses `(q_proj, k_proj, v_proj)` into `W_qkv`
      - Fuses `(gate_proj, up_proj)` into `W_gate_up`
    Note: Unfused `SWLinear` + `shared_A=True` is generally preferred because mixing
    heterogeneous Q/K/V weight scales across Strassen's column split increases logit KL.
    """
    from mlx_lm.models.activations import swiglu
    from mlx_lm.models.base import scaled_dot_product_attention

    for layer in model.model.layers:
        attn = layer.self_attn
        W_qkv = mx.concatenate([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], axis=0)
        mx.eval(W_qkv)
        nq = attn.q_proj.weight.shape[0]
        nk = attn.k_proj.weight.shape[0]
        attn.qkv_proj = SWLinear(None, cfg, name="self_attn.qkv_proj", weight=W_qkv)
        attn._qkv_splits = (nq, nq + nk)
        del attn.q_proj
        del attn.k_proj
        del attn.v_proj
        if not isinstance(attn.o_proj, SWLinear):
            attn.o_proj = SWLinear(attn.o_proj, cfg, name="self_attn.o_proj")
        else:
            attn.o_proj._cfg = cfg

        def _attn_call(self, x, mask=None, cache=None):
            B, L, D = x.shape
            qkv = self.qkv_proj(x)
            s1, s2 = self._qkv_splits
            queries = qkv[..., :s1]
            keys = qkv[..., s1:s2]
            values = qkv[..., s2:]
            queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
            keys = keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            if cache is not None:
                queries = self.rope(queries, offset=cache.offset)
                keys = self.rope(keys, offset=cache.offset)
                keys, values = cache.update_and_fetch(keys, values)
            else:
                queries = self.rope(queries)
                keys = self.rope(keys)
            output = scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=self.scale, mask=mask
            )
            output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return self.o_proj(output)

        attn.__class__ = type("SWFusedAttention", (attn.__class__,), {"__call__": _attn_call})

        mlp = layer.mlp
        W_gu = mx.concatenate([mlp.gate_proj.weight, mlp.up_proj.weight], axis=0)
        mx.eval(W_gu)
        ng = mlp.gate_proj.weight.shape[0]
        mlp.gate_up_proj = SWLinear(None, cfg, name="mlp.gate_up_proj", weight=W_gu)
        mlp._gu_split = ng
        del mlp.gate_proj
        del mlp.up_proj
        if not isinstance(mlp.down_proj, SWLinear):
            mlp.down_proj = SWLinear(mlp.down_proj, cfg, name="mlp.down_proj")
        else:
            mlp.down_proj._cfg = cfg

        def _mlp_call(self, x):
            gu = self.gate_up_proj(x)
            s = self._gu_split
            return self.down_proj(swiglu(gu[..., :s], gu[..., s:]))

        mlp.__class__ = type("SWFusedMLP", (mlp.__class__,), {"__call__": _mlp_call})
