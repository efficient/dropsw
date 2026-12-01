"""
3D Batched Strassen-Winograd and Hybrid `7 x Batch7` k=2 Schedules for MLX (`steel`).

Includes:
  1. `sw_moe_3d_zerocopy` (`sw_moe_matmul`): 3D in-place 6th-leaf-fused batched
     Strassen-Winograd for coarse 3D GEMMs `(B, M, K) @ (B, N, K).swapaxes(-1, -2)`
     (`M >= 1536`, `min(K, N) >= 2048`), falling back to native `mx.matmul` on
     fine-grained sparse MoE expert shapes (`M_exp < 1536` or narrow expert widths).
  2. `sw_hybrid_7xB7_k2_f16`: Outer in-place `k = 1` + inner `Batch7` 3D GEMM
     schedule for `k = 2` FP16 multiplies when leaf dimensions `lm <= 1024`
     underutilize GPU cores under `Serial49` while avoiding `Batch49`'s extra copies.
"""

from __future__ import annotations

import mlx.core as mx

from .linear import (
    _COMMON_HEADER,
    _call_fused_A_strided,
    _call_fused_WT_strided,
    _call_pack_C,
    _call_pack_C_stitch,
)


# ===========================================================================
# 1. 3D Zero-Copy 6th-Leaf-Fused Batched Strassen-Winograd
# ===========================================================================

_FUSED_A_3D_F16 = mx.fast.metal_kernel(
    name="sw3d_fused_A_f16",
    input_names=["A", "params"],  # [B, hm, hk8]
    output_names=["S2", "S4", "S1", "S3"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint gz = thread_position_in_grid.z;
        uint B = params[0], hm = params[1], hk8 = params[2];
        if (gx >= hk8 || gy >= hm || gz >= B) return;
        const device half8_t* A8 = reinterpret_cast<const device half8_t*>(A);
        device half8_t* o_S2 = reinterpret_cast<device half8_t*>(S2);
        device half8_t* o_S4 = reinterpret_cast<device half8_t*>(S4);
        device half8_t* o_S1 = reinterpret_cast<device half8_t*>(S1);
        device half8_t* o_S3 = reinterpret_cast<device half8_t*>(S3);
        uint ldA8 = 2 * hk8;
        uint in_base = gz * (2 * hm) * ldA8;
        uint r0 = in_base + gy * ldA8 + gx;
        uint r1 = in_base + (gy + hm) * ldA8 + gx;
        half8_t a00 = A8[r0], a01 = A8[r0 + hk8], a10 = A8[r1], a11 = A8[r1 + hk8];
        half4 s1l = a10.lo + a11.lo, s1h = a10.hi + a11.hi;
        half4 s2l = s1l - a00.lo,    s2h = s1h - a00.hi;
        half4 s4l = a01.lo - s2l,    s4h = a01.hi - s2h;
        half4 s3l = a00.lo - a10.lo, s3h = a00.hi - a10.hi;
        uint o = (gz * hm + gy) * hk8 + gx;
        o_S2[o] = {s2l, s2h}; o_S4[o] = {s4l, s4h}; o_S1[o] = {s1l, s1h}; o_S3[o] = {s3l, s3h};
    """,
)

_FUSED_WT_3D_F16 = mx.fast.metal_kernel(
    name="sw3d_fused_WT_f16",
    input_names=["W", "params"],  # [B, hn, hk8]
    output_names=["T2", "T3", "T4", "T1"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint gz = thread_position_in_grid.z;
        uint B = params[0], hn = params[1], hk8 = params[2];
        if (gx >= hk8 || gy >= hn || gz >= B) return;
        const device half8_t* W8 = reinterpret_cast<const device half8_t*>(W);
        device half8_t* o_T2 = reinterpret_cast<device half8_t*>(T2);
        device half8_t* o_T3 = reinterpret_cast<device half8_t*>(T3);
        device half8_t* o_T4 = reinterpret_cast<device half8_t*>(T4);
        device half8_t* o_T1 = reinterpret_cast<device half8_t*>(T1);
        uint ldW8 = 2 * hk8;
        uint in_base = gz * (2 * hn) * ldW8;
        uint r0 = in_base + gy * ldW8 + gx;
        uint r1 = in_base + (gy + hn) * ldW8 + gx;
        half8_t w00 = W8[r0], w01 = W8[r0 + hk8], w10 = W8[r1], w11 = W8[r1 + hk8];
        half4 t1l = w10.lo - w00.lo, t1h = w10.hi - w00.hi;
        half4 t2l = w11.lo - t1l,    t2h = w11.hi - t1h;
        half4 t3l = w11.lo - w10.lo, t3h = w11.hi - w10.hi;
        half4 t4l = t2l - w01.lo,    t4h = t2h - w01.hi;
        uint o = (gz * hn + gy) * hk8 + gx;
        o_T2[o] = {t2l, t2h}; o_T3[o] = {t3l, t3h}; o_T4[o] = {t4l, t4h}; o_T1[o] = {t1l, t1h};
    """,
)

_PACK_C_3D_F16 = mx.fast.metal_kernel(
    name="sw3d_pack_C_f16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint gz = thread_position_in_grid.z;
        uint B = params[0], hm = params[1], hn8 = params[2];
        if (gx >= hn8 || gy >= hm || gz >= B) return;
        const device half8_t* p00 = reinterpret_cast<const device half8_t*>(C00);
        const device half8_t* p01 = reinterpret_cast<const device half8_t*>(C01);
        const device half8_t* p10 = reinterpret_cast<const device half8_t*>(C10);
        const device half8_t* pU3 = reinterpret_cast<const device half8_t*>(U3);
        const device half8_t* pUM = reinterpret_cast<const device half8_t*>(U2M5);
        const device half8_t* pU2 = reinterpret_cast<const device half8_t*>(U2);
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        uint i = (gz * hm + gy) * hn8 + gx;
        uint ld8 = 2 * hn8;
        uint om = gz * (2 * hm) * ld8;
        uint r0 = om + gy * ld8 + gx;
        uint r1 = om + (gy + hm) * ld8 + gx;
        half8_t u3 = pU3[i], um = pUM[i], u2 = pU2[i];
        out8[r0]       = p00[i];
        out8[r0 + hn8] = p01[i];
        out8[r1]       = p10[i];
        out8[r1 + hn8] = {half4((float4(u3.lo) - float4(u2.lo)) + float4(um.lo)),
                          half4((float4(u3.hi) - float4(u2.hi)) + float4(um.hi))};
    """,
)

_FUSED_A_3D_BF16 = mx.fast.metal_kernel(
    name="sw3d_fused_A_bf16_u4",
    input_names=["A", "params"],
    output_names=["S2", "S4", "S1", "S3"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint gz = thread_position_in_grid.z;
        uint B = params[0], hm = params[1], hk8 = params[2];
        if (gx >= hk8 || gy >= hm || gz >= B) return;
        const device uint4* A8 = reinterpret_cast<const device uint4*>(A);
        device uint4* o_S2 = reinterpret_cast<device uint4*>(S2);
        device uint4* o_S4 = reinterpret_cast<device uint4*>(S4);
        device uint4* o_S1 = reinterpret_cast<device uint4*>(S1);
        device uint4* o_S3 = reinterpret_cast<device uint4*>(S3);
        uint ldA8 = 2 * hk8;
        uint in_base = gz * (2 * hm) * ldA8;
        uint r0 = in_base + gy * ldA8 + gx;
        uint r1 = in_base + (gy + hm) * ldA8 + gx;
        float4 a00l, a00h, a01l, a01h, a10l, a10h, a11l, a11h;
        unpack_bf16_u4(A8[r0],       a00l, a00h);
        unpack_bf16_u4(A8[r0 + hk8], a01l, a01h);
        unpack_bf16_u4(A8[r1],       a10l, a10h);
        unpack_bf16_u4(A8[r1 + hk8], a11l, a11h);
        float4 s1l = a10l + a11l, s1h = a10h + a11h;
        float4 s2l = s1l - a00l,  s2h = s1h - a00h;
        float4 s4l = a01l - s2l,  s4h = a01h - s2h;
        float4 s3l = a00l - a10l, s3h = a00h - a10h;
        uint o = (gz * hm + gy) * hk8 + gx;
        o_S2[o] = pack_bf16_u4(s2l, s2h);
        o_S4[o] = pack_bf16_u4(s4l, s4h);
        o_S1[o] = pack_bf16_u4(s1l, s1h);
        o_S3[o] = pack_bf16_u4(s3l, s3h);
    """,
)

_FUSED_WT_3D_BF16 = mx.fast.metal_kernel(
    name="sw3d_fused_WT_bf16_u4",
    input_names=["W", "params"],
    output_names=["T2", "T3", "T4", "T1"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint gz = thread_position_in_grid.z;
        uint B = params[0], hn = params[1], hk8 = params[2];
        if (gx >= hk8 || gy >= hn || gz >= B) return;
        const device uint4* W8 = reinterpret_cast<const device uint4*>(W);
        device uint4* o_T2 = reinterpret_cast<device uint4*>(T2);
        device uint4* o_T3 = reinterpret_cast<device uint4*>(T3);
        device uint4* o_T4 = reinterpret_cast<device uint4*>(T4);
        device uint4* o_T1 = reinterpret_cast<device uint4*>(T1);
        uint ldW8 = 2 * hk8;
        uint in_base = gz * (2 * hn) * ldW8;
        uint r0 = in_base + gy * ldW8 + gx;
        uint r1 = in_base + (gy + hn) * ldW8 + gx;
        float4 w00l, w00h, w01l, w01h, w10l, w10h, w11l, w11h;
        unpack_bf16_u4(W8[r0],       w00l, w00h);
        unpack_bf16_u4(W8[r0 + hk8], w01l, w01h);
        unpack_bf16_u4(W8[r1],       w10l, w10h);
        unpack_bf16_u4(W8[r1 + hk8], w11l, w11h);
        float4 t1l = w10l - w00l, t1h = w10h - w00h;
        float4 t2l = w11l - t1l,  t2h = w11h - t1h;
        float4 t3l = w11l - w10l, t3h = w11h - w10h;
        float4 t4l = t2l - w01l,  t4h = t2h - w01h;
        uint o = (gz * hn + gy) * hk8 + gx;
        o_T2[o] = pack_bf16_u4(t2l, t2h);
        o_T3[o] = pack_bf16_u4(t3l, t3h);
        o_T4[o] = pack_bf16_u4(t4l, t4h);
        o_T1[o] = pack_bf16_u4(t1l, t1h);
    """,
)

_PACK_C_3D_BF16 = mx.fast.metal_kernel(
    name="sw3d_pack_C_bf16_u4",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint gz = thread_position_in_grid.z;
        uint B = params[0], hm = params[1], hn8 = params[2];
        if (gx >= hn8 || gy >= hm || gz >= B) return;
        const device uint4* p00 = reinterpret_cast<const device uint4*>(C00);
        const device uint4* p01 = reinterpret_cast<const device uint4*>(C01);
        const device uint4* p10 = reinterpret_cast<const device uint4*>(C10);
        const device uint4* pU3 = reinterpret_cast<const device uint4*>(U3);
        const device uint4* pUM = reinterpret_cast<const device uint4*>(U2M5);
        const device uint4* pU2 = reinterpret_cast<const device uint4*>(U2);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        uint i = (gz * hm + gy) * hn8 + gx;
        uint ld8 = 2 * hn8;
        uint om = gz * (2 * hm) * ld8;
        uint r0 = om + gy * ld8 + gx;
        uint r1 = om + (gy + hm) * ld8 + gx;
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

_FUSED_A_3D_F32 = mx.fast.metal_kernel(
    name="sw3d_fused_A_f32",
    input_names=["A", "params"],
    output_names=["S2", "S4", "S1", "S3"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint gz = thread_position_in_grid.z;
        uint B = params[0], hm = params[1], hk4 = params[2];
        if (gx >= hk4 || gy >= hm || gz >= B) return;
        const device float4* A4 = reinterpret_cast<const device float4*>(A);
        device float4* o_S2 = reinterpret_cast<device float4*>(S2);
        device float4* o_S4 = reinterpret_cast<device float4*>(S4);
        device float4* o_S1 = reinterpret_cast<device float4*>(S1);
        device float4* o_S3 = reinterpret_cast<device float4*>(S3);
        uint ldA4 = 2 * hk4;
        uint in_base = gz * (2 * hm) * ldA4;
        uint r0 = in_base + gy * ldA4 + gx;
        uint r1 = in_base + (gy + hm) * ldA4 + gx;
        float4 a00 = A4[r0], a01 = A4[r0 + hk4], a10 = A4[r1], a11 = A4[r1 + hk4];
        float4 s1 = a10 + a11, s2 = s1 - a00, s4 = a01 - s2, s3 = a00 - a10;
        uint o = (gz * hm + gy) * hk4 + gx;
        o_S2[o] = s2; o_S4[o] = s4; o_S1[o] = s1; o_S3[o] = s3;
    """,
)

_FUSED_WT_3D_F32 = mx.fast.metal_kernel(
    name="sw3d_fused_WT_f32",
    input_names=["W", "params"],
    output_names=["T2", "T3", "T4", "T1"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint gz = thread_position_in_grid.z;
        uint B = params[0], hn = params[1], hk4 = params[2];
        if (gx >= hk4 || gy >= hn || gz >= B) return;
        const device float4* W4 = reinterpret_cast<const device float4*>(W);
        device float4* o_T2 = reinterpret_cast<device float4*>(T2);
        device float4* o_T3 = reinterpret_cast<device float4*>(T3);
        device float4* o_T4 = reinterpret_cast<device float4*>(T4);
        device float4* o_T1 = reinterpret_cast<device float4*>(T1);
        uint ldW4 = 2 * hk4;
        uint in_base = gz * (2 * hn) * ldW4;
        uint r0 = in_base + gy * ldW4 + gx;
        uint r1 = in_base + (gy + hn) * ldW4 + gx;
        float4 w00 = W4[r0], w01 = W4[r0 + hk4], w10 = W4[r1], w11 = W4[r1 + hk4];
        float4 t1 = w10 - w00, t2 = w11 - t1, t3 = w11 - w10, t4 = t2 - w01;
        uint o = (gz * hn + gy) * hk4 + gx;
        o_T2[o] = t2; o_T3[o] = t3; o_T4[o] = t4; o_T1[o] = t1;
    """,
)

_PACK_C_3D_F32 = mx.fast.metal_kernel(
    name="sw3d_pack_C_f32",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint gz = thread_position_in_grid.z;
        uint B = params[0], hm = params[1], hn4 = params[2];
        if (gx >= hn4 || gy >= hm || gz >= B) return;
        const device float4* p00 = reinterpret_cast<const device float4*>(C00);
        const device float4* p01 = reinterpret_cast<const device float4*>(C01);
        const device float4* p10 = reinterpret_cast<const device float4*>(C10);
        const device float4* pU3 = reinterpret_cast<const device float4*>(U3);
        const device float4* pUM = reinterpret_cast<const device float4*>(U2M5);
        const device float4* pU2 = reinterpret_cast<const device float4*>(U2);
        device float4* out4 = reinterpret_cast<device float4*>(C);
        uint i = (gz * hm + gy) * hn4 + gx;
        uint ld4 = 2 * hn4;
        uint om = gz * (2 * hm) * ld4;
        uint r0 = om + gy * ld4 + gx;
        uint r1 = om + (gy + hm) * ld4 + gx;
        out4[r0]       = p00[i];
        out4[r0 + hn4] = p01[i];
        out4[r1]       = p10[i];
        out4[r1 + hn4] = (pU3[i] - pU2[i]) + pUM[i];
    """,
)


def sw_moe_3d_zerocopy(
    A: mx.array,
    W: mx.array,
    min_M: int = 1536,
    min_KN: int = 2048,
) -> mx.array:
    """
    3D Zero-Copy 6th-Leaf-Fused Batched Strassen-Winograd:
      `A: (B, M, K)`, `W: (B, N, K)` -> `C: (B, M, N) = A @ W.swapaxes(-1, -2)`

    Falls back to native `mx.matmul` when `M < min_M` (`1536` by default),
    `min(K, N) < min_KN` (`2048` by default, filtering out fine-grained sparse
    MoE experts), or when dimensions are not vector-aligned.
    """
    B, M, K = A.shape
    N = W.shape[1]
    dtype = A.dtype
    if dtype == mx.float16:
        kA, kW, kC, vec = _FUSED_A_3D_F16, _FUSED_WT_3D_F16, _PACK_C_3D_F16, 8
    elif dtype == mx.bfloat16:
        kA, kW, kC, vec = _FUSED_A_3D_BF16, _FUSED_WT_3D_BF16, _PACK_C_3D_BF16, 8
    elif dtype == mx.float32:
        kA, kW, kC, vec = _FUSED_A_3D_F32, _FUSED_WT_3D_F32, _PACK_C_3D_F32, 4
        min_KN = max(min_KN, 4096) if min_KN == 2048 else min_KN
    else:
        return mx.matmul(A, W.swapaxes(-1, -2))

    if (
        M < min_M
        or min(K, N) < min_KN
        or (M % 2 != 0)
        or (K % (2 * vec) != 0)
        or (N % (2 * vec) != 0)
        or (W.dtype != dtype)
    ):
        return mx.matmul(A, W.swapaxes(-1, -2))

    hm, hk, hn = M // 2, K // 2, N // 2
    hkV, hnV = hk // vec, hn // vec
    pA = mx.array([B, hm, hkV], dtype=mx.uint32)
    pW = mx.array([B, hn, hkV], dtype=mx.uint32)
    pC = mx.array([B, hm, hnV], dtype=mx.uint32)

    S2, S4, S1, S3 = kA(
        inputs=[A, pA],
        grid=(hkV, hm, B),
        threadgroup=(min(16, hkV), min(16, hm), 1),
        output_shapes=[(B, hm, hk)] * 4,
        output_dtypes=[dtype] * 4,
    )
    T2, T3, T4, T1 = kW(
        inputs=[W, pW],
        grid=(hkV, hn, B),
        threadgroup=(min(16, hkV), min(16, hn), 1),
        output_shapes=[(B, hn, hk)] * 4,
        output_dtypes=[dtype] * 4,
    )

    A00, A01, A11 = A[:, :hm, :hk], A[:, :hm, hk:], A[:, hm:, hk:]
    W00t = W[:, :hn, :hk].swapaxes(-1, -2)
    W01t = W[:, :hn, hk:].swapaxes(-1, -2)
    W11t = W[:, hn:, hk:].swapaxes(-1, -2)

    M1   = mx.matmul(A00, W00t)
    C00  = mx.addmm(M1, A01, W01t)
    U2   = mx.addmm(M1, S2, T2.swapaxes(-1, -2))
    U3   = mx.addmm(U2, S3, T3.swapaxes(-1, -2))
    C10  = mx.addmm(U3, A11, T4.swapaxes(-1, -2), alpha=-1.0, beta=1.0)
    U2M5 = mx.addmm(U2, S1, T1.swapaxes(-1, -2))
    C01  = mx.addmm(U2M5, S4, W11t)

    return kC(
        inputs=[C00, C01, C10, U3, U2M5, U2, pC],
        grid=(hnV, hm, B),
        threadgroup=(min(16, hnV), min(16, hm), 1),
        output_shapes=[(B, M, N)],
        output_dtypes=[dtype],
    )[0]


sw_moe_matmul = sw_moe_3d_zerocopy


# ===========================================================================
# 2. Hybrid `7 x Batch7` k=2 Schedule on MLX `steel` (FP16)
# ===========================================================================

_PACK7_A_STRIDED_F16 = mx.fast.metal_kernel(
    name="swh_pack7_A_strided_f16",
    input_names=["A", "params"],  # [hm, hk8, ldA8, rowOff, colOff8]
    output_names=["A7"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hk8 = params[1], ldA8 = params[2], rowOff = params[3], colOff8 = params[4];
        if (gx >= hk8 || gy >= hm) return;
        const device half8_t* A8 = reinterpret_cast<const device half8_t*>(A);
        device half8_t* out = reinterpret_cast<device half8_t*>(A7);
        uint r0 = (rowOff + gy) * ldA8 + colOff8 + gx;
        uint r1 = (rowOff + gy + hm) * ldA8 + colOff8 + gx;
        half8_t a00 = A8[r0], a01 = A8[r0 + hk8], a10 = A8[r1], a11 = A8[r1 + hk8];
        half4 s1l = a10.lo + a11.lo, s1h = a10.hi + a11.hi;
        half4 s2l = s1l - a00.lo,    s2h = s1h - a00.hi;
        half4 s4l = a01.lo - s2l,    s4h = a01.hi - s2h;
        half4 s3l = a00.lo - a10.lo, s3h = a00.hi - a10.hi;
        uint blk = hm * hk8;
        uint o = gy * hk8 + gx;
        out[o]           = a00;
        out[o + blk]     = a01;
        out[o + 2 * blk] = {s4l, s4h};
        out[o + 3 * blk] = a11;
        out[o + 4 * blk] = {s1l, s1h};
        out[o + 5 * blk] = {s2l, s2h};
        out[o + 6 * blk] = {s3l, s3h};
    """,
)

_PACK7_WT_STRIDED_F16 = mx.fast.metal_kernel(
    name="swh_pack7_WT_strided_f16",
    input_names=["W", "params"],  # [hn, hk8, ldW8, rowOff, colOff8]
    output_names=["W7"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hn = params[0], hk8 = params[1], ldW8 = params[2], rowOff = params[3], colOff8 = params[4];
        if (gx >= hk8 || gy >= hn) return;
        const device half8_t* W8 = reinterpret_cast<const device half8_t*>(W);
        device half8_t* out = reinterpret_cast<device half8_t*>(W7);
        uint r0 = (rowOff + gy) * ldW8 + colOff8 + gx;
        uint r1 = (rowOff + gy + hn) * ldW8 + colOff8 + gx;
        half8_t w00 = W8[r0], w01 = W8[r0 + hk8], w10 = W8[r1], w11 = W8[r1 + hk8];
        half4 t1l = w10.lo - w00.lo, t1h = w10.hi - w00.hi;
        half4 t2l = w11.lo - t1l,    t2h = w11.hi - t1h;
        half4 t3l = w11.lo - w10.lo, t3h = w11.hi - w10.hi;
        half4 t4l = t2l - w01.lo,    t4h = t2h - w01.hi;
        uint blk = hn * hk8;
        uint o = gy * hk8 + gx;
        out[o]           = w00;
        out[o + blk]     = w01;
        out[o + 2 * blk] = w11;
        out[o + 3 * blk] = {t4l, t4h};
        out[o + 4 * blk] = {t1l, t1h};
        out[o + 5 * blk] = {t2l, t2h};
        out[o + 6 * blk] = {t3l, t3h};
    """,
)

_RECON7_F16 = mx.fast.metal_kernel(
    name="swh_recon7_f16",
    input_names=["M7", "params"],  # [hm, hn8]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn8 = params[1];
        if (gx >= hn8 || gy >= hm) return;
        const device half8_t* M = reinterpret_cast<const device half8_t*>(M7);
        device half8_t* out = reinterpret_cast<device half8_t*>(C);
        uint blk = hm * hn8;
        uint i = gy * hn8 + gx;
        half8_t m1 = M[i], m2 = M[i + blk], m3 = M[i + 2 * blk], m4 = M[i + 3 * blk];
        half8_t m5 = M[i + 4 * blk], m6 = M[i + 5 * blk], m7 = M[i + 6 * blk];
        float4 m1l = float4(m1.lo), m1h = float4(m1.hi), m5l = float4(m5.lo), m5h = float4(m5.hi);
        float4 u2l = m1l + float4(m6.lo), u2h = m1h + float4(m6.hi);
        float4 u3l = u2l + float4(m7.lo), u3h = u2h + float4(m7.hi);
        uint ld8 = 2 * hn8;
        uint r0 = gy * ld8 + gx, r1 = (gy + hm) * ld8 + gx;
        out[r0]       = {half4(m1l + float4(m2.lo)),         half4(m1h + float4(m2.hi))};
        out[r0 + hn8] = {half4((u2l + m5l) + float4(m3.lo)), half4((u2h + m5h) + float4(m3.hi))};
        out[r1]       = {half4(u3l - float4(m4.lo)),         half4(u3h - float4(m4.hi))};
        out[r1 + hn8] = {half4(u3l + m5l),                   half4(u3h + m5h)};
    """,
)

_RECON7_ACC_F16 = mx.fast.metal_kernel(
    name="swh_recon7_acc_f16",
    input_names=["M7", "Acc", "params"],  # [hm, hn8, neg_flag]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint hm = params[0], hn8 = params[1];
        float s = (params[2] != 0) ? -1.0f : 1.0f;
        if (gx >= hn8 || gy >= hm) return;
        const device half8_t* M = reinterpret_cast<const device half8_t*>(M7);
        const device half8_t* A = reinterpret_cast<const device half8_t*>(Acc);
        device half8_t* out = reinterpret_cast<device half8_t*>(C);
        uint blk = hm * hn8;
        uint i = gy * hn8 + gx;
        half8_t m1 = M[i], m2 = M[i + blk], m3 = M[i + 2 * blk], m4 = M[i + 3 * blk];
        half8_t m5 = M[i + 4 * blk], m6 = M[i + 5 * blk], m7 = M[i + 6 * blk];
        float4 m1l = float4(m1.lo), m1h = float4(m1.hi), m5l = float4(m5.lo), m5h = float4(m5.hi);
        float4 u2l = m1l + float4(m6.lo), u2h = m1h + float4(m6.hi);
        float4 u3l = u2l + float4(m7.lo), u3h = u2h + float4(m7.hi);
        uint ld8 = 2 * hn8;
        uint r0 = gy * ld8 + gx, r1 = (gy + hm) * ld8 + gx;
        half8_t a00 = A[r0], a01 = A[r0 + hn8], a10 = A[r1], a11 = A[r1 + hn8];
        out[r0]       = {half4(float4(a00.lo) + s * (m1l + float4(m2.lo))),         half4(float4(a00.hi) + s * (m1h + float4(m2.hi)))};
        out[r0 + hn8] = {half4(float4(a01.lo) + s * ((u2l + m5l) + float4(m3.lo))), half4(float4(a01.hi) + s * ((u2h + m5h) + float4(m3.hi)) )};
        out[r1]       = {half4(float4(a10.lo) + s * (u3l - float4(m4.lo))),         half4(float4(a10.hi) + s * (u3h - float4(m4.hi)))};
        out[r1 + hn8] = {half4(float4(a11.lo) + s * (u3l + m5l)),                   half4(float4(a11.hi) + s * (u3h + m5h))};
    """,
)


def _batch7_sub_f16(A_base, a_r, a_c, M, K, ldA, W_base, w_r, w_c, N, ldW, acc=None, alpha=1.0):
    hm, hk, hn = M // 2, K // 2, N // 2
    hk8, hn8 = hk // 8, hn // 8
    pA = mx.array([hm, hk8, ldA // 8, a_r, a_c // 8], dtype=mx.uint32)
    pW = mx.array([hn, hk8, ldW // 8, w_r, w_c // 8], dtype=mx.uint32)
    A7 = _PACK7_A_STRIDED_F16(
        inputs=[A_base, pA], grid=(hk8, hm, 1), threadgroup=(min(16, hk8), min(16, hm), 1),
        output_shapes=[(7, hm, hk)], output_dtypes=[mx.float16],
    )[0]
    W7 = _PACK7_WT_STRIDED_F16(
        inputs=[W_base, pW], grid=(hk8, hn, 1), threadgroup=(min(16, hk8), min(16, hn), 1),
        output_shapes=[(7, hn, hk)], output_dtypes=[mx.float16],
    )[0]
    M7 = mx.matmul(A7, W7.swapaxes(-1, -2))
    if acc is None:
        pR = mx.array([hm, hn8], dtype=mx.uint32)
        return _RECON7_F16(
            inputs=[M7, pR], grid=(hn8, hm, 1), threadgroup=(min(16, hn8), min(16, hm), 1),
            output_shapes=[(M, N)], output_dtypes=[mx.float16],
        )[0]
    pR = mx.array([hm, hn8, 1 if alpha < 0 else 0], dtype=mx.uint32)
    return _RECON7_ACC_F16(
        inputs=[M7, acc, pR], grid=(hn8, hm, 1), threadgroup=(min(16, hn8), min(16, hm), 1),
        output_shapes=[(M, N)], output_dtypes=[mx.float16],
    )[0]


def sw_hybrid_7xB7_k2_f16(A: mx.array, W: mx.array, peel_head: int = 0) -> mx.array:
    """
    Hybrid `7 x Batch7` `k = 2` Strassen-Winograd for FP16 `A @ W.T`:
    outer in-place `k = 1` + inner `Batch7` 3D `steel` GEMM (7 batched launches,
    7x smaller SLC working set than `Batch49`).
    """
    M, K = A.shape
    N = W.shape[0]
    if A.dtype != mx.float16 or W.dtype != mx.float16 or (K % 32 != 0) or (N % 32 != 0):
        return mx.matmul(A, W.T)

    alignM = 256
    availM = M - peel_head
    mainM = (availM // alignM) * alignM
    if mainM <= 0:
        return mx.matmul(A, W.T)
    tail_start = peel_head + mainM
    tailM = M - tail_start

    hm, hk, hn = mainM // 2, K // 2, N // 2
    S2, S4, S1, S3 = _call_fused_A_strided(A, peel_head, 0, mainM, K, K, mx.float16)
    T2, T3, T4, T1 = _call_fused_WT_strided(W, 0, 0, N, K, K, mx.float16)

    M1   = _batch7_sub_f16(A,  peel_head,      0,  hm, hk, K,  W,  0,  0,  hn, K)
    C00  = _batch7_sub_f16(A,  peel_head,      hk, hm, hk, K,  W,  0,  hk, hn, K,  acc=M1,   alpha=+1.0)
    U2   = _batch7_sub_f16(S2, 0,              0,  hm, hk, hk, T2, 0,  0,  hn, hk, acc=M1,   alpha=+1.0)
    U3   = _batch7_sub_f16(S3, 0,              0,  hm, hk, hk, T3, 0,  0,  hn, hk, acc=U2,   alpha=+1.0)
    C10  = _batch7_sub_f16(A,  peel_head + hm, hk, hm, hk, K,  T4, 0,  0,  hn, hk, acc=U3,   alpha=-1.0)
    U2M5 = _batch7_sub_f16(S1, 0,              0,  hm, hk, hk, T1, 0,  0,  hn, hk, acc=U2,   alpha=+1.0)
    C01  = _batch7_sub_f16(S4, 0,              0,  hm, hk, hk, W,  hn, hk, hn, K,  acc=U2M5, alpha=+1.0)

    if peel_head == 0 and tailM == 0:
        return _call_pack_C(C00, C01, C10, U3, U2M5, U2, mx.float16)

    if peel_head > 0 and tailM == 0:
        C_ht = mx.matmul(A[:peel_head, :], W.T)
    elif peel_head == 0 and tailM > 0:
        C_ht = mx.matmul(A[tail_start:, :], W.T)
    else:
        A_ht = mx.concatenate([A[:peel_head, :], A[tail_start:, :]], axis=0)
        C_ht = mx.matmul(A_ht, W.T)
    return _call_pack_C_stitch(C00, C01, C10, U3, U2M5, U2, C_ht, M, peel_head, tail_start, mx.float16)
