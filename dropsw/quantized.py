"""
Drop-in Strassen-Winograd for Quantized MLX (`nn.QuantizedLinear`).

Fuses 4-bit / 8-bit affine dequantization directly with the Strassen-Winograd weight
transform (`dequant_fused_WT`) in FP32 registers, keeping 0% permanent FP16/BF16
weight RAM while outperforming `mx.quantized_matmul` for prompts with `M >= 768`.
Automatically falls back to `mx.quantized_matmul` for decode (`M = 1`), short prompts,
narrow projections, or unsupported quantization modes.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from .linear import (
    SWConfig,
    _COMMON_HEADER,
    _build_arbitrary_peel_plan,
    _call_fused_swiglu_A,
    _install_cache_offset_hook,
    _is_flat_preA,
    _is_standard_swiglu_mlp,
    _slice_ht_2d,
    _sw_nt_rec,
    precompute_A,
)


_DEQUANT_HEADER = _COMMON_HEADER + r"""
inline void unpack_q4_f32(uint u, float s, float b, thread float4& lo, thread float4& hi) {
    lo = float4(
        float(u & 0xFu),
        float((u >> 4) & 0xFu),
        float((u >> 8) & 0xFu),
        float((u >> 12) & 0xFu)
    ) * s + b;
    hi = float4(
        float((u >> 16) & 0xFu),
        float((u >> 20) & 0xFu),
        float((u >> 24) & 0xFu),
        float((u >> 28) & 0xFu)
    ) * s + b;
}

inline void unpack_q8_f32(uint2 u, float s, float b, thread float4& lo, thread float4& hi) {
    lo = float4(
        float(u.x & 0xFFu),
        float((u.x >> 8) & 0xFFu),
        float((u.x >> 16) & 0xFFu),
        float((u.x >> 24) & 0xFFu)
    ) * s + b;
    hi = float4(
        float(u.y & 0xFFu),
        float((u.y >> 8) & 0xFFu),
        float((u.y >> 16) & 0xFFu),
        float((u.y >> 24) & 0xFFu)
    ) * s + b;
}

inline float load_bf16_scalar(const device ushort* p, uint idx) {
    return as_type<float>(uint(p[idx]) << 16);
}
"""

_DEQUANT_FUSED_WT_Q4_F16 = mx.fast.metal_kernel(
    name="sw_deq_fused_WT_q4_f16",
    input_names=["wq", "sc", "bi", "params"],  # [hn, hk8, n_gh, g_shift]
    output_names=["T2", "T3", "T4", "T1", "W00", "W01", "W11"],
    header=_DEQUANT_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hn = params[0], hk8 = params[1], n_gh = params[2], g_shift = params[3];
        if (gx >= hk8 || gy >= hn) return;
        uint ldW = 2 * hk8;
        uint ldG = 2 * n_gh;
        uint g0 = gx >> g_shift;
        uint g1 = g0 + n_gh;
        const device half* sc_h = reinterpret_cast<const device half*>(sc);
        const device half* bi_h = reinterpret_cast<const device half*>(bi);
        uint gr0 = gy * ldG, gr1 = (gy + hn) * ldG;
        float s00 = float(sc_h[gr0 + g0]), b00 = float(bi_h[gr0 + g0]);
        float s01 = float(sc_h[gr0 + g1]), b01 = float(bi_h[gr0 + g1]);
        float s10 = float(sc_h[gr1 + g0]), b10 = float(bi_h[gr1 + g0]);
        float s11 = float(sc_h[gr1 + g1]), b11 = float(bi_h[gr1 + g1]);
        uint r0 = gy * ldW + gx, r1 = (gy + hn) * ldW + gx;
        float4 w00l, w00h, w01l, w01h, w10l, w10h, w11l, w11h;
        unpack_q4_f32(wq[r0],       s00, b00, w00l, w00h);
        unpack_q4_f32(wq[r0 + hk8], s01, b01, w01l, w01h);
        unpack_q4_f32(wq[r1],       s10, b10, w10l, w10h);
        unpack_q4_f32(wq[r1 + hk8], s11, b11, w11l, w11h);
        float4 t1l = w10l - w00l, t1h = w10h - w00h;
        float4 t2l = w11l - t1l,  t2h = w11h - t1h;
        float4 t3l = w11l - w10l, t3h = w11h - w10h;
        float4 t4l = t2l - w01l,  t4h = t2h - w01h;
        uint o = gy * hk8 + gx;
        reinterpret_cast<device half8_t*>(T2)[o]  = {half4(t2l),  half4(t2h)};
        reinterpret_cast<device half8_t*>(T3)[o]  = {half4(t3l),  half4(t3h)};
        reinterpret_cast<device half8_t*>(T4)[o]  = {half4(t4l),  half4(t4h)};
        reinterpret_cast<device half8_t*>(T1)[o]  = {half4(t1l),  half4(t1h)};
        reinterpret_cast<device half8_t*>(W00)[o] = {half4(w00l), half4(w00h)};
        reinterpret_cast<device half8_t*>(W01)[o] = {half4(w01l), half4(w01h)};
        reinterpret_cast<device half8_t*>(W11)[o] = {half4(w11l), half4(w11h)};
    """,
)

_DEQUANT_FUSED_WT_Q8_F16 = mx.fast.metal_kernel(
    name="sw_deq_fused_WT_q8_f16",
    input_names=["wq", "sc", "bi", "params"],
    output_names=["T2", "T3", "T4", "T1", "W00", "W01", "W11"],
    header=_DEQUANT_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hn = params[0], hk8 = params[1], n_gh = params[2], g_shift = params[3];
        if (gx >= hk8 || gy >= hn) return;
        uint ldW = 2 * hk8;
        uint ldG = 2 * n_gh;
        uint g0 = gx >> g_shift;
        uint g1 = g0 + n_gh;
        const device uint2* wq2 = reinterpret_cast<const device uint2*>(wq);
        const device half* sc_h = reinterpret_cast<const device half*>(sc);
        const device half* bi_h = reinterpret_cast<const device half*>(bi);
        uint gr0 = gy * ldG, gr1 = (gy + hn) * ldG;
        float s00 = float(sc_h[gr0 + g0]), b00 = float(bi_h[gr0 + g0]);
        float s01 = float(sc_h[gr0 + g1]), b01 = float(bi_h[gr0 + g1]);
        float s10 = float(sc_h[gr1 + g0]), b10 = float(bi_h[gr1 + g0]);
        float s11 = float(sc_h[gr1 + g1]), b11 = float(bi_h[gr1 + g1]);
        uint r0 = gy * ldW + gx, r1 = (gy + hn) * ldW + gx;
        float4 w00l, w00h, w01l, w01h, w10l, w10h, w11l, w11h;
        unpack_q8_f32(wq2[r0],       s00, b00, w00l, w00h);
        unpack_q8_f32(wq2[r0 + hk8], s01, b01, w01l, w01h);
        unpack_q8_f32(wq2[r1],       s10, b10, w10l, w10h);
        unpack_q8_f32(wq2[r1 + hk8], s11, b11, w11l, w11h);
        float4 t1l = w10l - w00l, t1h = w10h - w00h;
        float4 t2l = w11l - t1l,  t2h = w11h - t1h;
        float4 t3l = w11l - w10l, t3h = w11h - w10h;
        float4 t4l = t2l - w01l,  t4h = t2h - w01h;
        uint o = gy * hk8 + gx;
        reinterpret_cast<device half8_t*>(T2)[o]  = {half4(t2l),  half4(t2h)};
        reinterpret_cast<device half8_t*>(T3)[o]  = {half4(t3l),  half4(t3h)};
        reinterpret_cast<device half8_t*>(T4)[o]  = {half4(t4l),  half4(t4h)};
        reinterpret_cast<device half8_t*>(T1)[o]  = {half4(t1l),  half4(t1h)};
        reinterpret_cast<device half8_t*>(W00)[o] = {half4(w00l), half4(w00h)};
        reinterpret_cast<device half8_t*>(W01)[o] = {half4(w01l), half4(w01h)};
        reinterpret_cast<device half8_t*>(W11)[o] = {half4(w11l), half4(w11h)};
    """,
)

_DEQUANT_FUSED_WT_Q4_BF16 = mx.fast.metal_kernel(
    name="sw_deq_fused_WT_q4_bf16_u4",
    input_names=["wq", "sc", "bi", "params"],
    output_names=["T2", "T3", "T4", "T1", "W00", "W01", "W11"],
    header=_DEQUANT_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hn = params[0], hk8 = params[1], n_gh = params[2], g_shift = params[3];
        if (gx >= hk8 || gy >= hn) return;
        uint ldW = 2 * hk8;
        uint ldG = 2 * n_gh;
        uint g0 = gx >> g_shift;
        uint g1 = g0 + n_gh;
        const device ushort* sc_u = reinterpret_cast<const device ushort*>(sc);
        const device ushort* bi_u = reinterpret_cast<const device ushort*>(bi);
        uint gr0 = gy * ldG, gr1 = (gy + hn) * ldG;
        float s00 = load_bf16_scalar(sc_u, gr0 + g0), b00 = load_bf16_scalar(bi_u, gr0 + g0);
        float s01 = load_bf16_scalar(sc_u, gr0 + g1), b01 = load_bf16_scalar(bi_u, gr0 + g1);
        float s10 = load_bf16_scalar(sc_u, gr1 + g0), b10 = load_bf16_scalar(bi_u, gr1 + g0);
        float s11 = load_bf16_scalar(sc_u, gr1 + g1), b11 = load_bf16_scalar(bi_u, gr1 + g1);
        uint r0 = gy * ldW + gx, r1 = (gy + hn) * ldW + gx;
        float4 w00l, w00h, w01l, w01h, w10l, w10h, w11l, w11h;
        unpack_q4_f32(wq[r0],       s00, b00, w00l, w00h);
        unpack_q4_f32(wq[r0 + hk8], s01, b01, w01l, w01h);
        unpack_q4_f32(wq[r1],       s10, b10, w10l, w10h);
        unpack_q4_f32(wq[r1 + hk8], s11, b11, w11l, w11h);
        float4 t1l = w10l - w00l, t1h = w10h - w00h;
        float4 t2l = w11l - t1l,  t2h = w11h - t1h;
        float4 t3l = w11l - w10l, t3h = w11h - w10h;
        float4 t4l = t2l - w01l,  t4h = t2h - w01h;
        uint o = gy * hk8 + gx;
        reinterpret_cast<device uint4*>(T2)[o]  = pack_bf16_u4(t2l,  t2h);
        reinterpret_cast<device uint4*>(T3)[o]  = pack_bf16_u4(t3l,  t3h);
        reinterpret_cast<device uint4*>(T4)[o]  = pack_bf16_u4(t4l,  t4h);
        reinterpret_cast<device uint4*>(T1)[o]  = pack_bf16_u4(t1l,  t1h);
        reinterpret_cast<device uint4*>(W00)[o] = pack_bf16_u4(w00l, w00h);
        reinterpret_cast<device uint4*>(W01)[o] = pack_bf16_u4(w01l, w01h);
        reinterpret_cast<device uint4*>(W11)[o] = pack_bf16_u4(w11l, w11h);
    """,
)

_DEQUANT_FUSED_WT_Q8_BF16 = mx.fast.metal_kernel(
    name="sw_deq_fused_WT_q8_bf16_u4",
    input_names=["wq", "sc", "bi", "params"],
    output_names=["T2", "T3", "T4", "T1", "W00", "W01", "W11"],
    header=_DEQUANT_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hn = params[0], hk8 = params[1], n_gh = params[2], g_shift = params[3];
        if (gx >= hk8 || gy >= hn) return;
        uint ldW = 2 * hk8;
        uint ldG = 2 * n_gh;
        uint g0 = gx >> g_shift;
        uint g1 = g0 + n_gh;
        const device uint2* wq2 = reinterpret_cast<const device uint2*>(wq);
        const device ushort* sc_u = reinterpret_cast<const device ushort*>(sc);
        const device ushort* bi_u = reinterpret_cast<const device ushort*>(bi);
        uint gr0 = gy * ldG, gr1 = (gy + hn) * ldG;
        float s00 = load_bf16_scalar(sc_u, gr0 + g0), b00 = load_bf16_scalar(bi_u, gr0 + g0);
        float s01 = load_bf16_scalar(sc_u, gr0 + g1), b01 = load_bf16_scalar(bi_u, gr0 + g1);
        float s10 = load_bf16_scalar(sc_u, gr1 + g0), b10 = load_bf16_scalar(bi_u, gr1 + g0);
        float s11 = load_bf16_scalar(sc_u, gr1 + g1), b11 = load_bf16_scalar(bi_u, gr1 + g1);
        uint r0 = gy * ldW + gx, r1 = (gy + hn) * ldW + gx;
        float4 w00l, w00h, w01l, w01h, w10l, w10h, w11l, w11h;
        unpack_q8_f32(wq2[r0],       s00, b00, w00l, w00h);
        unpack_q8_f32(wq2[r0 + hk8], s01, b01, w01l, w01h);
        unpack_q8_f32(wq2[r1],       s10, b10, w10l, w10h);
        unpack_q8_f32(wq2[r1 + hk8], s11, b11, w11l, w11h);
        float4 t1l = w10l - w00l, t1h = w10h - w00h;
        float4 t2l = w11l - t1l,  t2h = w11h - t1h;
        float4 t3l = w11l - w10l, t3h = w11h - w10h;
        float4 t4l = t2l - w01l,  t4h = t2h - w01h;
        uint o = gy * hk8 + gx;
        reinterpret_cast<device uint4*>(T2)[o]  = pack_bf16_u4(t2l,  t2h);
        reinterpret_cast<device uint4*>(T3)[o]  = pack_bf16_u4(t3l,  t3h);
        reinterpret_cast<device uint4*>(T4)[o]  = pack_bf16_u4(t4l,  t4h);
        reinterpret_cast<device uint4*>(T1)[o]  = pack_bf16_u4(t1l,  t1h);
        reinterpret_cast<device uint4*>(W00)[o] = pack_bf16_u4(w00l, w00h);
        reinterpret_cast<device uint4*>(W01)[o] = pack_bf16_u4(w01l, w01h);
        reinterpret_cast<device uint4*>(W11)[o] = pack_bf16_u4(w11l, w11h);
    """,
)


def call_dequant_fused_WT(
    wq: mx.array,
    sc: mx.array,
    bi: mx.array,
    N: int,
    K: int,
    bits: int,
    dtype,
    group_size: int = 64,
):
    """Dequantize affine Q4/Q8 weights and compute the 7 Strassen-Winograd weight blocks in one pass."""
    hn, hk = N // 2, K // 2
    hk8 = hk // 8
    n_gh = hk // group_size
    g_shift = int(math.log2(group_size // 8))
    if dtype == mx.float16:
        kern = _DEQUANT_FUSED_WT_Q4_F16 if bits == 4 else _DEQUANT_FUSED_WT_Q8_F16
    elif dtype == mx.bfloat16:
        kern = _DEQUANT_FUSED_WT_Q4_BF16 if bits == 4 else _DEQUANT_FUSED_WT_Q8_BF16
    else:
        raise ValueError(f"Unsupported dtype for dequant_fused_WT: {dtype}")
    params = mx.array([hn, hk8, n_gh, g_shift], dtype=mx.uint32)
    return kern(
        inputs=[wq, sc, bi, params],
        grid=(hk8, hn, 1),
        threadgroup=(min(32, hk8), min(8, hn), 1),
        output_shapes=[(hn, hk)] * 7,
        output_dtypes=[dtype] * 7,
    )


def _default_quant_depth(
    M: int,
    K: int,
    N: int,
    dtype,
    group_size: int = 64,
    flat_k2: bool = True,
    bf16_transient_fp16: bool = True,
) -> int:
    if M < 760 or min(K, N) < 2048:
        return 0
    if (
        (dtype == mx.float16 or (dtype == mx.bfloat16 and flat_k2 and bf16_transient_fp16))
        and M >= 1920
        and min(K, N) >= 4096
        and (K % 32 == 0)
        and (N % 32 == 0)
        and (K % group_size == 0)
    ):
        return 2
    return 1


def sw_quantized_matmul(
    A: Optional[mx.array],
    wq: mx.array,
    sc: mx.array,
    bi: mx.array,
    N: int,
    K: int,
    bits: int,
    depth: Optional[int] = None,
    group_size: int = 64,
    peel_head: int = 0,
    peel_rows: Optional[Sequence[int]] = None,
    outlier_threshold: Optional[float] = None,
    preA=None,
    A_ht: Optional[mx.array] = None,
    M_override: Optional[int] = None,
    flat_k2: bool = True,
    bf16_transient_fp16: bool = True,
    bf16_fp16_guard: bool = True,
    zero_sync_bf16_guard: bool = True,
    zero_mask_peel: bool = True,
    out_dtype=None,
    return_leaves: bool = False,
    coexec_cpu_batches: int = 0,
    coexec_threads: Optional[int] = None,
):
    """
    Drop-in 0%-permanent-FP16-RAM quantized matmul via fused `dequant_fused_WT` + Strassen-Winograd
    (`Flat 7xBatch7` at k=2 with transient FP16 for BF16 and zero-row masking/padding, or k=1).
    """
    is_flat_pA = _is_flat_preA(preA)
    if A is not None:
        M = A.shape[0]
        dt = A.dtype if out_dtype is None else out_dtype
    else:
        assert preA is not None and len(preA) == 7 and M_override is not None
        M = M_override
        dt = out_dtype if out_dtype is not None else preA[0].dtype

    def _qmm_fallback():
        assert A is not None
        return mx.quantized_matmul(
            A, wq, sc, bi, transpose=True, group_size=group_size, bits=bits,
        )

    if (
        bits not in (4, 8)
        or dt not in (mx.float16, mx.bfloat16)
        or sc.dtype != dt
        or group_size < 8
        or (group_size & (group_size - 1)) != 0
        or (K % 16 != 0)
        or (N % 16 != 0)
        or ((K // 2) % group_size != 0)
    ):
        return _qmm_fallback()

    if depth is None:
        depth = _default_quant_depth(
            M, K, N, dt, group_size=group_size, flat_k2=flat_k2, bf16_transient_fp16=bf16_transient_fp16,
        )
    if depth <= 0:
        return _qmm_fallback()
    if depth >= 2 and ((K % 32 != 0) or (N % 32 != 0)):
        depth = 1

    # Fast A0+A1+A3 Flat 7xBatch7 k=2 quantized path (Q4/Q8, FP16 & transient-FP16 BF16)
    if (
        depth == 2
        and flat_k2
        and (K % group_size == 0)
        and peel_rows is None
        and (outlier_threshold is None or outlier_threshold <= 0.0)
        and (dt == mx.float16 or (dt == mx.bfloat16 and bf16_transient_fp16))
        and (preA is None or is_flat_pA)
        and (zero_mask_peel or (peel_head == 0 and M % 256 == 0))
    ):
        from .flat_k2 import check_bf16_fp16_safe, sw_flat_k2_quantized
        use_zs_guard = (
            dt == mx.bfloat16
            and bf16_fp16_guard
            and zero_sync_bf16_guard
            and A is not None
            and not is_flat_pA
            and not return_leaves
        )
        safe = True
        if dt == mx.bfloat16 and bf16_fp16_guard and not use_zs_guard and A is not None and not is_flat_pA:
            safe = check_bf16_fp16_safe(A, mask_head=peel_head)
        if safe:
            return sw_flat_k2_quantized(
                A, wq, sc, bi,
                N=N, K=K, bits=bits, group_size=group_size,
                mask_head=peel_head,
                preA7=preA if is_flat_pA else None,
                A_head=A_ht,
                M_override=M,
                out_dtype=dt,
                return_leaves=return_leaves,
                zero_sync_bf16_guard=use_zs_guard,
                coexec_cpu_batches=coexec_cpu_batches,
                coexec_threads=coexec_threads,
            )
        depth = 1

    alignM = 64 << depth

    if (peel_rows is not None or (outlier_threshold is not None and outlier_threshold > 0.0)) and A is not None:
        plan = _build_arbitrary_peel_plan(A, M, K, dt, alignM, peel_head, peel_rows, outlier_threshold)
        if plan[0] == "fallback":
            return _qmm_fallback()
        if plan[0] == "map":
            _, keep_idx_arr, ht_idx_arr, row_map_arr, mainM = plan
            preWT7 = call_dequant_fused_WT(wq, sc, bi, N, K, bits, dt, group_size=group_size)
            A_main = mx.take(A, keep_idx_arr, axis=0)
            A_ht_map = mx.take(A, ht_idx_arr, axis=0)
            C_ht = mx.quantized_matmul(
                A_ht_map, wq, sc, bi, transpose=True, group_size=group_size, bits=bits,
            )
            return _sw_nt_rec(
                A_main, 0, 0, mainM, K, K, wq, 0, 0, N, K, depth, dt,
                preWT=preWT7, map_stitch_info=(C_ht, row_map_arr, M),
            )
        peel_head = plan[1]

    availM = M - peel_head
    mainM = (availM // alignM) * alignM
    if mainM <= 0:
        return _qmm_fallback()

    preWT7 = call_dequant_fused_WT(wq, sc, bi, N, K, bits, dt, group_size=group_size)
    tail_start = peel_head + mainM
    tailM = M - tail_start

    if peel_head == 0 and tailM == 0:
        return _sw_nt_rec(A, 0, 0, mainM, K, K, wq, 0, 0, N, K, depth, dt, preA=preA, preWT=preWT7)

    if A_ht is not None:
        A_ht_loc = A_ht
    elif peel_head > 0 and tailM == 0:
        A_ht_loc = A[:peel_head, :]
    elif peel_head == 0 and tailM > 0:
        A_ht_loc = A[tail_start:, :]
    else:
        A_ht_loc = mx.concatenate([A[:peel_head, :], A[tail_start:, :]], axis=0)

    C_ht = mx.quantized_matmul(
        A_ht_loc, wq, sc, bi, transpose=True, group_size=group_size, bits=bits,
    )
    return _sw_nt_rec(
        A, peel_head, 0, mainM, K, K, wq, 0, 0, N, K, depth, dt,
        preA=preA, preWT=preWT7, stitch_info=(C_ht, M, peel_head, tail_start),
    )


class SWQuantizedLinear(nn.QuantizedLinear):
    """Drop-in replacement for `mlx.nn.QuantizedLinear` with 0% permanent FP16/BF16 weight RAM."""

    def __init__(self, qlin: nn.QuantizedLinear, cfg: SWConfig, name: str = ""):
        nn.Module.__init__(self)
        self.weight = qlin.weight
        self.scales = qlin.scales
        self.biases = qlin.biases
        self.group_size = qlin.group_size
        self.bits = qlin.bits
        self.mode = getattr(qlin, "mode", "affine")
        if "bias" in qlin:
            self.bias = qlin.bias
        self._cfg = cfg
        self._name = name

    def _fallback(self, x: mx.array) -> mx.array:
        return super().__call__(x)

    def _pick_quant_depth(self, M: int, K: int, N: int, dt) -> int:
        cfg = self._cfg
        if not cfg.enabled or cfg.backend != "metal":
            return 0
        if (not cfg.apply_to_lm_head) and ("lm_head" in self._name):
            return 0
        if M < cfg.min_M_quantized or K < cfg.min_K or N < cfg.min_N:
            return 0
        if self.bits not in (4, 8):
            return 0
        if getattr(self, "mode", "affine") != "affine" or self.biases is None:
            return 0
        if dt not in (mx.float16, mx.bfloat16) or self.scales.dtype != dt:
            return 0
        gs = self.group_size
        if gs < 8 or (gs & (gs - 1)) != 0:
            return 0
        if (K % 16 != 0) or (N % 16 != 0) or ((K // 2) % gs != 0):
            return 0
        max_d = cfg.effective_max_depth(dt)
        if max_d <= 0:
            return 0
        if (
            max_d >= 2
            and M >= cfg.min_M_k2
            and min(K, N) >= cfg.min_KN_k2
            and (K % 32 == 0)
            and (N % 32 == 0)
            and (K % gs == 0)
        ):
            return 2
        return 1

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
            if preA is None and not return_leaves and (not self._cfg.enabled or M < self._cfg.min_M_quantized):
                return super().__call__(x)
            dt = x.dtype if out_dtype is None else out_dtype
        else:
            assert orig_shape is not None and preA is not None
            K = orig_shape[-1]
            M = 1
            for d_sz in orig_shape[:-1]:
                M *= d_sz
            dt = out_dtype if out_dtype is not None else preA[0].dtype
        N = self.weight.shape[0]

        depth = self._pick_quant_depth(M, K, N, dt)
        if depth <= 0:
            assert x is not None and not return_leaves
            return self._fallback(x)

        cfg = self._cfg
        peel_head, peel_rows = cfg.resolve_peel(self._name, orig_shape, depth)
        outlier_thr = cfg.get_outlier_threshold(self._name)
        A = x.reshape(M, K) if x is not None else None
        out = sw_quantized_matmul(
            A, self.weight, self.scales, self.biases,
            N=N, K=K, bits=self.bits, depth=depth,
            group_size=self.group_size,
            peel_head=peel_head,
            peel_rows=peel_rows,
            outlier_threshold=outlier_thr,
            preA=preA,
            A_ht=A_ht,
            M_override=M,
            flat_k2=cfg.flat_k2,
            bf16_transient_fp16=cfg.bf16_transient_fp16,
            bf16_fp16_guard=cfg.should_check_bf16_guard(self._name),
            zero_sync_bf16_guard=cfg.zero_sync_bf16_guard,
            zero_mask_peel=cfg.zero_mask_peel,
            out_dtype=dt,
            return_leaves=return_leaves,
            coexec_cpu_batches=cfg.resolve_coexec_cpu_batches(M, K, N),
            coexec_threads=cfg.coexec_threads,
        )
        if return_leaves:
            return out
        if "bias" in self:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], N)


def _sw_qdown_from_gate_up(down_proj: SWQuantizedLinear, g: mx.array, u: mx.array) -> mx.array:
    """Fused `SiLU(g) * u -> down_proj._FUSED_A` for quantized `SWQuantizedLinear`."""
    from mlx_lm.models.activations import swiglu
    cfg = down_proj._cfg
    orig_shape = g.shape
    K = orig_shape[-1]
    M = g.size // K
    N = down_proj.weight.shape[0]
    dtype = g.dtype
    depth = down_proj._pick_quant_depth(M, K, N, dtype)
    peel_head, peel_rows = cfg.resolve_peel(down_proj._name, orig_shape, depth) if depth > 0 else (0, None)
    outlier_thr = cfg.get_outlier_threshold(down_proj._name)
    if (
        depth <= 0
        or cfg.should_row_scale(down_proj._name)
        or peel_rows is not None
        or outlier_thr is not None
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


def _find_layers_list(model: nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model") and hasattr(model.language_model.model, "layers"):
        return model.language_model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    return None


def patch_quantized_model_sw(model: nn.Module, cfg: Optional[SWConfig] = None) -> int:
    """In-place drop-in replacement of all `nn.QuantizedLinear` modules in `model` with `SWQuantizedLinear`."""
    if cfg is None:
        cfg = SWConfig()
    count = 0

    def _replace(module, prefix=""):
        nonlocal count
        for k, v in list(module.children().items()):
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, nn.QuantizedLinear) and not isinstance(v, SWQuantizedLinear):
                if (not cfg.apply_to_lm_head) and ("lm_head" in full):
                    continue
                setattr(module, k, SWQuantizedLinear(v, cfg, name=full))
                count += 1
            elif isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, nn.Module):
                        _replace(item, f"{full}.{idx}")
            elif isinstance(v, nn.Module):
                _replace(v, full)

    _replace(model)
    _install_cache_offset_hook(model, cfg)

    layers = _find_layers_list(model)
    if layers is not None:
        try:
            from mlx_lm.models.activations import swiglu
        except ImportError:
            swiglu = None

        if swiglu is not None:
            for layer in layers:
                mlp = getattr(layer, "mlp", None)
                if (
                    mlp is not None
                    and not hasattr(mlp, "_sw_call")
                    and _is_standard_swiglu_mlp(mlp)
                    and isinstance(mlp.gate_proj, SWQuantizedLinear)
                    and isinstance(mlp.up_proj, SWQuantizedLinear)
                    and isinstance(mlp.down_proj, SWQuantizedLinear)
                ):
                    orig_mlp_call = mlp.__class__.__call__

                    def _make_qmlp_call(mlp_mod, layer_cfg, orig_call):
                        def _call(x, *args, **kwargs):
                            if (
                                args
                                or kwargs
                                or not layer_cfg.enabled
                                or x.ndim < 2
                                or (x.size // x.shape[-1]) < layer_cfg.min_M_quantized
                            ):
                                return orig_call(mlp_mod, x, *args, **kwargs)
                            if layer_cfg.shared_A and not layer_cfg.should_row_scale("gate_proj"):
                                K = x.shape[-1]
                                M = x.size // K
                                N_g = mlp_mod.gate_proj.weight.shape[0]
                                N_u = mlp_mod.up_proj.weight.shape[0]
                                dt = x.dtype
                                d_g = mlp_mod.gate_proj._pick_quant_depth(M, K, N_g, dt)
                                d_u = mlp_mod.up_proj._pick_quant_depth(M, K, N_u, dt)
                                ph, prows = layer_cfg.resolve_peel("gate_proj", x.shape, d_g) if d_g > 0 else (0, None)
                                othr = layer_cfg.get_outlier_threshold("gate_proj")

                                use_flat = (
                                    d_g == 2
                                    and d_u == 2
                                    and layer_cfg.flat_k2
                                    and prows is None
                                    and othr is None
                                    and (dt == mx.float16 or (dt == mx.bfloat16 and layer_cfg.bf16_transient_fp16))
                                    and (layer_cfg.zero_mask_peel or (ph == 0 and M % 256 == 0))
                                )
                                if use_flat:
                                    from .calibration import supports_mega_fuse_k2
                                    from .flat_k2 import mega_fuse_swiglu_flat_k2, precompute_flat_A
                                    A = x.reshape(M, K)
                                    pA7 = precompute_flat_A(A, mask_head=ph)

                                    N_d = mlp_mod.down_proj.weight.shape[0]
                                    d_down = mlp_mod.down_proj._pick_quant_depth(M, N_g, N_d, dt)
                                    d_ph, d_prows = layer_cfg.resolve_peel(mlp_mod.down_proj._name, (*x.shape[:-1], N_g), d_down) if d_down > 0 else (0, None)
                                    d_othr = layer_cfg.get_outlier_threshold(mlp_mod.down_proj._name)
                                    can_mega = (
                                        layer_cfg.mega_fuse_swiglu
                                        and supports_mega_fuse_k2()
                                        and d_down == 2
                                        and N_g == N_u
                                        and ph == 0
                                        and d_prows is None
                                        and d_othr is None
                                        and not layer_cfg.should_row_scale(mlp_mod.down_proj._name)
                                        and "bias" not in mlp_mod.gate_proj
                                        and "bias" not in mlp_mod.up_proj
                                    )
                                    if can_mega:
                                        g_leaves = mlp_mod.gate_proj(x, preA=pA7, out_dtype=dt, return_leaves=True)
                                        u_leaves = mlp_mod.up_proj(x, preA=pA7, out_dtype=dt, return_leaves=True)
                                        down_A7, A_head = mega_fuse_swiglu_flat_k2(
                                            g_leaves, u_leaves, M, N_g, mask_head=d_ph, head_dtype=dt,
                                        )
                                        return mlp_mod.down_proj(
                                            None,
                                            preA=down_A7,
                                            A_ht=A_head,
                                            orig_shape=(*x.shape[:-1], N_g),
                                            out_dtype=dt,
                                        )

                                    g = mlp_mod.gate_proj(x, preA=pA7)
                                    u = mlp_mod.up_proj(x, preA=pA7)
                                    return mlp_mod.down_proj(swiglu(g, u))

                                if d_g > 0 and d_g == d_u and prows is None and othr is None:
                                    A = x.reshape(M, K)
                                    pA = precompute_A(A, d_g, False, ph, backend="metal")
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
                                and not (layer_cfg.flat_k2 and mlp_mod.down_proj._pick_quant_depth(M_gu, g.shape[-1], mlp_mod.down_proj.weight.shape[0], g.dtype) == 2)
                            ):
                                return _sw_qdown_from_gate_up(mlp_mod.down_proj, g, u)
                            return mlp_mod.down_proj(swiglu(g, u))
                        return _call

                    mlp._sw_call = _make_qmlp_call(mlp, cfg, orig_mlp_call)
                    mlp.__class__ = type(
                        "SWSharedQuantMLP",
                        (mlp.__class__,),
                        {"__call__": lambda self, x, *args, **kwargs: self._sw_call(x, *args, **kwargs)},
                    )

    return count
