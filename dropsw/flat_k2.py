"""
Flat one-pass k=2 <4,4,4;49> Strassen-Winograd (`Flat 7xBatch7`) kernels and dispatch (A0 + A1 + A3 + I3).

Key properties:
  1. A0 (Flat one-pass k=2): Single-pass unrolled `half4` loopJ transforms read A and W once
     (avoiding recursive level-1 sum round-trips), run 7 batched 3D `steel` GEMMs with 6-of-7
     `addmm` fusion (7 launches instead of 49), and reconstruct C in one pass (`3.625 MN` traffic
     vs `8.4 MN` recursive).
  2. A1 (Transient FP16 for BF16): Reads BF16 activations/weights (or BF16 quantized scales/biases),
     executes k=2 leaves in FP16 with FP32-register sums, and rounds once back to BF16 in PackC.
     Delivers k=2 speedups and ~2.2-2.7x lower error than BF16 k=1, with an absmax overflow guard.
  3. A3 (Zero-row masking & zero-padding): Masks `<bos>` outlier rows (`mask_head`) and pads ragged
     `M` to a multiple of 256 inside `FlatA` at zero extra traffic, computing only `mask_head` rows
     natively and stitching them in `FlatPackC`.
  4. I3 (`PackC -> SwiGLU -> FusedA` mega-fusion): Fuses gate/up output reconstruction, SiLU*up,
     zero-row masking, `<bos>` row extraction, and down_proj's input transform into one kernel,
     eliminating the `(M, d_ff)` intermediate writes and reads (`k=1` on all Apple GPUs; `k=2` on
     Apple9+ / M3+ where register pressure stays within peak bandwidth).
"""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx

from .linear import _COMMON_HEADER


_FLAT_BF16_HEADER = _COMMON_HEADER + r"""
inline float4 unpack_bf16_u2(uint2 v) {
    return float4(
        as_type<float>(v.x << 16),
        as_type<float>(v.x & 0xFFFF0000u),
        as_type<float>(v.y << 16),
        as_type<float>(v.y & 0xFFFF0000u)
    );
}
"""

_FLAT_DEQUANT_HEADER = _COMMON_HEADER + r"""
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


# ===========================================================================
# 1. Flat k=2 Input Transforms: A (FP16 & BF16->FP16, exact & masked/padded)
# ===========================================================================

_FLAT_A_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_A_h4_f16",
    input_names=["A", "params"],  # [qm, qk4, ldA4, rowOff]
    output_names=["B_A00", "B_A01", "B_S2", "B_S3", "B_A11", "B_S1", "B_S4"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qk4 = params[1], ldA4 = params[2], rowOff = params[3];
        if (gx >= qk4 || gy >= qm) return;
        const device half4* A4 = reinterpret_cast<const device half4*>(A);
        device half4* o0 = reinterpret_cast<device half4*>(B_A00);
        device half4* o1 = reinterpret_cast<device half4*>(B_A01);
        device half4* o2 = reinterpret_cast<device half4*>(B_S2);
        device half4* o3 = reinterpret_cast<device half4*>(B_S3);
        device half4* o4 = reinterpret_cast<device half4*>(B_A11);
        device half4* o5 = reinterpret_cast<device half4*>(B_S1);
        device half4* o6 = reinterpret_cast<device half4*>(B_S4);
        uint r0 = (rowOff + gy)          * ldA4 + gx;
        uint r1 = (rowOff + gy + qm)     * ldA4 + gx;
        uint r2 = (rowOff + gy + 2 * qm) * ldA4 + gx;
        uint r3 = (rowOff + gy + 3 * qm) * ldA4 + gx;
        half4 x00 = A4[r0], x01 = A4[r0 + qk4], x02 = A4[r0 + 2*qk4], x03 = A4[r0 + 3*qk4];
        half4 x10 = A4[r1], x11 = A4[r1 + qk4], x12 = A4[r1 + 2*qk4], x13 = A4[r1 + 3*qk4];
        half4 x20 = A4[r2], x21 = A4[r2 + qk4], x22 = A4[r2 + 2*qk4], x23 = A4[r2 + 3*qk4];
        half4 x30 = A4[r3], x31 = A4[r3 + qk4], x32 = A4[r3 + 2*qk4], x33 = A4[r3 + 3*qk4];
        uint blk = qm * qk4, base_o = gy * qk4 + gx;
        #define EMIT_FA(DST, Q00, Q01, Q10, Q11) { \
            float4 s1 = (Q10) + (Q11), s2 = s1 - (Q00), s3 = (Q00) - (Q10), s4 = (Q01) - s2; \
            (DST)[0 * blk + base_o] = half4(Q00); (DST)[1 * blk + base_o] = half4(Q01); \
            (DST)[2 * blk + base_o] = half4(s2);  (DST)[3 * blk + base_o] = half4(s3);  \
            (DST)[4 * blk + base_o] = half4(Q11); (DST)[5 * blk + base_o] = half4(s1);  \
            (DST)[6 * blk + base_o] = half4(s4);  \
        }
        EMIT_FA(o0, float4(x00), float4(x02), float4(x20), float4(x22));
        EMIT_FA(o1, float4(x01), float4(x03), float4(x21), float4(x23));
        EMIT_FA(o4, float4(x11), float4(x13), float4(x31), float4(x33));
        float4 i5_00 = float4(x10) + float4(x11), i5_01 = float4(x12) + float4(x13);
        float4 i5_10 = float4(x30) + float4(x31), i5_11 = float4(x32) + float4(x33);
        EMIT_FA(o5, i5_00, i5_01, i5_10, i5_11);
        float4 i2_00 = i5_00 - float4(x00), i2_01 = i5_01 - float4(x02);
        float4 i2_10 = i5_10 - float4(x20), i2_11 = i5_11 - float4(x22);
        EMIT_FA(o2, i2_00, i2_01, i2_10, i2_11);
        EMIT_FA(o6, float4(x01) - i2_00, float4(x03) - i2_01, float4(x21) - i2_10, float4(x23) - i2_11);
        EMIT_FA(o3, float4(x00) - float4(x10), float4(x02) - float4(x12), float4(x20) - float4(x30), float4(x22) - float4(x32));
    """,
)

_FLAT_A_MASK_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_A_mask_h4_f16",
    input_names=["A", "params"],  # [qm, qk4, ldA4, M_real, mask_head]
    output_names=["B_A00", "B_A01", "B_S2", "B_S3", "B_A11", "B_S1", "B_S4"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qk4 = params[1], ldA4 = params[2], M_real = params[3], mask_head = params[4];
        if (gx >= qk4 || gy >= qm) return;
        const device half4* A4 = reinterpret_cast<const device half4*>(A);
        device half4* o0 = reinterpret_cast<device half4*>(B_A00);
        device half4* o1 = reinterpret_cast<device half4*>(B_A01);
        device half4* o2 = reinterpret_cast<device half4*>(B_S2);
        device half4* o3 = reinterpret_cast<device half4*>(B_S3);
        device half4* o4 = reinterpret_cast<device half4*>(B_A11);
        device half4* o5 = reinterpret_cast<device half4*>(B_S1);
        device half4* o6 = reinterpret_cast<device half4*>(B_S4);
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        bool v0 = (y0 >= mask_head && y0 < M_real);
        bool v1 = (y1 >= mask_head && y1 < M_real);
        bool v2 = (y2 >= mask_head && y2 < M_real);
        bool v3 = (y3 >= mask_head && y3 < M_real);
        uint r0 = y0 * ldA4 + gx, r1 = y1 * ldA4 + gx, r2 = y2 * ldA4 + gx, r3 = y3 * ldA4 + gx;
        half4 z = half4(0.0h);
        half4 x00 = v0 ? A4[r0] : z, x01 = v0 ? A4[r0 + qk4] : z, x02 = v0 ? A4[r0 + 2*qk4] : z, x03 = v0 ? A4[r0 + 3*qk4] : z;
        half4 x10 = v1 ? A4[r1] : z, x11 = v1 ? A4[r1 + qk4] : z, x12 = v1 ? A4[r1 + 2*qk4] : z, x13 = v1 ? A4[r1 + 3*qk4] : z;
        half4 x20 = v2 ? A4[r2] : z, x21 = v2 ? A4[r2 + qk4] : z, x22 = v2 ? A4[r2 + 2*qk4] : z, x23 = v2 ? A4[r2 + 3*qk4] : z;
        half4 x30 = v3 ? A4[r3] : z, x31 = v3 ? A4[r3 + qk4] : z, x32 = v3 ? A4[r3 + 2*qk4] : z, x33 = v3 ? A4[r3 + 3*qk4] : z;
        uint blk = qm * qk4, base_o = gy * qk4 + gx;
        #define EMIT_FAM(DST, Q00, Q01, Q10, Q11) { \
            float4 s1 = (Q10) + (Q11), s2 = s1 - (Q00), s3 = (Q00) - (Q10), s4 = (Q01) - s2; \
            (DST)[0 * blk + base_o] = half4(Q00); (DST)[1 * blk + base_o] = half4(Q01); \
            (DST)[2 * blk + base_o] = half4(s2);  (DST)[3 * blk + base_o] = half4(s3);  \
            (DST)[4 * blk + base_o] = half4(Q11); (DST)[5 * blk + base_o] = half4(s1);  \
            (DST)[6 * blk + base_o] = half4(s4);  \
        }
        EMIT_FAM(o0, float4(x00), float4(x02), float4(x20), float4(x22));
        EMIT_FAM(o1, float4(x01), float4(x03), float4(x21), float4(x23));
        EMIT_FAM(o4, float4(x11), float4(x13), float4(x31), float4(x33));
        float4 i5_00 = float4(x10) + float4(x11), i5_01 = float4(x12) + float4(x13);
        float4 i5_10 = float4(x30) + float4(x31), i5_11 = float4(x32) + float4(x33);
        EMIT_FAM(o5, i5_00, i5_01, i5_10, i5_11);
        float4 i2_00 = i5_00 - float4(x00), i2_01 = i5_01 - float4(x02);
        float4 i2_10 = i5_10 - float4(x20), i2_11 = i5_11 - float4(x22);
        EMIT_FAM(o2, i2_00, i2_01, i2_10, i2_11);
        EMIT_FAM(o6, float4(x01) - i2_00, float4(x03) - i2_01, float4(x21) - i2_10, float4(x23) - i2_11);
        EMIT_FAM(o3, float4(x00) - float4(x10), float4(x02) - float4(x12), float4(x20) - float4(x30), float4(x22) - float4(x32));
    """,
)

_FLAT_A_BF16_TO_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_A_h4_bf16_to_f16",
    input_names=["A", "params"],  # [qm, qk4, ldA4, rowOff]
    output_names=["B_A00", "B_A01", "B_S2", "B_S3", "B_A11", "B_S1", "B_S4"],
    header=_FLAT_BF16_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qk4 = params[1], ldA4 = params[2], rowOff = params[3];
        if (gx >= qk4 || gy >= qm) return;
        const device uint2* A4 = reinterpret_cast<const device uint2*>(A);
        device half4* o0 = reinterpret_cast<device half4*>(B_A00);
        device half4* o1 = reinterpret_cast<device half4*>(B_A01);
        device half4* o2 = reinterpret_cast<device half4*>(B_S2);
        device half4* o3 = reinterpret_cast<device half4*>(B_S3);
        device half4* o4 = reinterpret_cast<device half4*>(B_A11);
        device half4* o5 = reinterpret_cast<device half4*>(B_S1);
        device half4* o6 = reinterpret_cast<device half4*>(B_S4);
        uint r0 = (rowOff + gy)          * ldA4 + gx;
        uint r1 = (rowOff + gy + qm)     * ldA4 + gx;
        uint r2 = (rowOff + gy + 2 * qm) * ldA4 + gx;
        uint r3 = (rowOff + gy + 3 * qm) * ldA4 + gx;
        uint2 x00 = A4[r0], x01 = A4[r0 + qk4], x02 = A4[r0 + 2*qk4], x03 = A4[r0 + 3*qk4];
        uint2 x10 = A4[r1], x11 = A4[r1 + qk4], x12 = A4[r1 + 2*qk4], x13 = A4[r1 + 3*qk4];
        uint2 x20 = A4[r2], x21 = A4[r2 + qk4], x22 = A4[r2 + 2*qk4], x23 = A4[r2 + 3*qk4];
        uint2 x30 = A4[r3], x31 = A4[r3 + qk4], x32 = A4[r3 + 2*qk4], x33 = A4[r3 + 3*qk4];
        uint blk = qm * qk4, base_o = gy * qk4 + gx;
        #define EMIT_FAB(DST, Q00, Q01, Q10, Q11) { \
            float4 s1 = (Q10) + (Q11), s2 = s1 - (Q00), s3 = (Q00) - (Q10), s4 = (Q01) - s2; \
            (DST)[0 * blk + base_o] = half4(Q00); (DST)[1 * blk + base_o] = half4(Q01); \
            (DST)[2 * blk + base_o] = half4(s2);  (DST)[3 * blk + base_o] = half4(s3);  \
            (DST)[4 * blk + base_o] = half4(Q11); (DST)[5 * blk + base_o] = half4(s1);  \
            (DST)[6 * blk + base_o] = half4(s4);  \
        }
        EMIT_FAB(o0, unpack_bf16_u2(x00), unpack_bf16_u2(x02), unpack_bf16_u2(x20), unpack_bf16_u2(x22));
        EMIT_FAB(o1, unpack_bf16_u2(x01), unpack_bf16_u2(x03), unpack_bf16_u2(x21), unpack_bf16_u2(x23));
        EMIT_FAB(o4, unpack_bf16_u2(x11), unpack_bf16_u2(x13), unpack_bf16_u2(x31), unpack_bf16_u2(x33));
        float4 i5_00 = unpack_bf16_u2(x10) + unpack_bf16_u2(x11), i5_01 = unpack_bf16_u2(x12) + unpack_bf16_u2(x13);
        float4 i5_10 = unpack_bf16_u2(x30) + unpack_bf16_u2(x31), i5_11 = unpack_bf16_u2(x32) + unpack_bf16_u2(x33);
        EMIT_FAB(o5, i5_00, i5_01, i5_10, i5_11);
        float4 i2_00 = i5_00 - unpack_bf16_u2(x00), i2_01 = i5_01 - unpack_bf16_u2(x02);
        float4 i2_10 = i5_10 - unpack_bf16_u2(x20), i2_11 = i5_11 - unpack_bf16_u2(x22);
        EMIT_FAB(o2, i2_00, i2_01, i2_10, i2_11);
        EMIT_FAB(o6, unpack_bf16_u2(x01) - i2_00, unpack_bf16_u2(x03) - i2_01, unpack_bf16_u2(x21) - i2_10, unpack_bf16_u2(x23) - i2_11);
        EMIT_FAB(o3, unpack_bf16_u2(x00) - unpack_bf16_u2(x10), unpack_bf16_u2(x02) - unpack_bf16_u2(x12),
                     unpack_bf16_u2(x20) - unpack_bf16_u2(x30), unpack_bf16_u2(x22) - unpack_bf16_u2(x32));
    """,
)

_FLAT_A_MASK_BF16_TO_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_A_mask_h4_bf16_to_f16",
    input_names=["A", "params"],  # [qm, qk4, ldA4, M_real, mask_head]
    output_names=["B_A00", "B_A01", "B_S2", "B_S3", "B_A11", "B_S1", "B_S4"],
    header=_FLAT_BF16_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qk4 = params[1], ldA4 = params[2], M_real = params[3], mask_head = params[4];
        if (gx >= qk4 || gy >= qm) return;
        const device uint2* A4 = reinterpret_cast<const device uint2*>(A);
        device half4* o0 = reinterpret_cast<device half4*>(B_A00);
        device half4* o1 = reinterpret_cast<device half4*>(B_A01);
        device half4* o2 = reinterpret_cast<device half4*>(B_S2);
        device half4* o3 = reinterpret_cast<device half4*>(B_S3);
        device half4* o4 = reinterpret_cast<device half4*>(B_A11);
        device half4* o5 = reinterpret_cast<device half4*>(B_S1);
        device half4* o6 = reinterpret_cast<device half4*>(B_S4);
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        bool v0 = (y0 >= mask_head && y0 < M_real);
        bool v1 = (y1 >= mask_head && y1 < M_real);
        bool v2 = (y2 >= mask_head && y2 < M_real);
        bool v3 = (y3 >= mask_head && y3 < M_real);
        uint r0 = y0 * ldA4 + gx, r1 = y1 * ldA4 + gx, r2 = y2 * ldA4 + gx, r3 = y3 * ldA4 + gx;
        uint2 z = uint2(0u);
        uint2 x00 = v0 ? A4[r0] : z, x01 = v0 ? A4[r0 + qk4] : z, x02 = v0 ? A4[r0 + 2*qk4] : z, x03 = v0 ? A4[r0 + 3*qk4] : z;
        uint2 x10 = v1 ? A4[r1] : z, x11 = v1 ? A4[r1 + qk4] : z, x12 = v1 ? A4[r1 + 2*qk4] : z, x13 = v1 ? A4[r1 + 3*qk4] : z;
        uint2 x20 = v2 ? A4[r2] : z, x21 = v2 ? A4[r2 + qk4] : z, x22 = v2 ? A4[r2 + 2*qk4] : z, x23 = v2 ? A4[r2 + 3*qk4] : z;
        uint2 x30 = v3 ? A4[r3] : z, x31 = v3 ? A4[r3 + qk4] : z, x32 = v3 ? A4[r3 + 2*qk4] : z, x33 = v3 ? A4[r3 + 3*qk4] : z;
        uint blk = qm * qk4, base_o = gy * qk4 + gx;
        #define EMIT_FAMB(DST, Q00, Q01, Q10, Q11) { \
            float4 s1 = (Q10) + (Q11), s2 = s1 - (Q00), s3 = (Q00) - (Q10), s4 = (Q01) - s2; \
            (DST)[0 * blk + base_o] = half4(Q00); (DST)[1 * blk + base_o] = half4(Q01); \
            (DST)[2 * blk + base_o] = half4(s2);  (DST)[3 * blk + base_o] = half4(s3);  \
            (DST)[4 * blk + base_o] = half4(Q11); (DST)[5 * blk + base_o] = half4(s1);  \
            (DST)[6 * blk + base_o] = half4(s4);  \
        }
        EMIT_FAMB(o0, unpack_bf16_u2(x00), unpack_bf16_u2(x02), unpack_bf16_u2(x20), unpack_bf16_u2(x22));
        EMIT_FAMB(o1, unpack_bf16_u2(x01), unpack_bf16_u2(x03), unpack_bf16_u2(x21), unpack_bf16_u2(x23));
        EMIT_FAMB(o4, unpack_bf16_u2(x11), unpack_bf16_u2(x13), unpack_bf16_u2(x31), unpack_bf16_u2(x33));
        float4 i5_00 = unpack_bf16_u2(x10) + unpack_bf16_u2(x11), i5_01 = unpack_bf16_u2(x12) + unpack_bf16_u2(x13);
        float4 i5_10 = unpack_bf16_u2(x30) + unpack_bf16_u2(x31), i5_11 = unpack_bf16_u2(x32) + unpack_bf16_u2(x33);
        EMIT_FAMB(o5, i5_00, i5_01, i5_10, i5_11);
        float4 i2_00 = i5_00 - unpack_bf16_u2(x00), i2_01 = i5_01 - unpack_bf16_u2(x02);
        float4 i2_10 = i5_10 - unpack_bf16_u2(x20), i2_11 = i5_11 - unpack_bf16_u2(x22);
        EMIT_FAMB(o2, i2_00, i2_01, i2_10, i2_11);
        EMIT_FAMB(o6, unpack_bf16_u2(x01) - i2_00, unpack_bf16_u2(x03) - i2_01, unpack_bf16_u2(x21) - i2_10, unpack_bf16_u2(x23) - i2_11);
        EMIT_FAMB(o3, unpack_bf16_u2(x00) - unpack_bf16_u2(x10), unpack_bf16_u2(x02) - unpack_bf16_u2(x12),
                      unpack_bf16_u2(x20) - unpack_bf16_u2(x30), unpack_bf16_u2(x22) - unpack_bf16_u2(x32));
    """,
)


# ===========================================================================
# 2. Flat k=2 Weight Transforms: Dense (FP16 & BF16->FP16) and Quantized (Q4 & Q8)
# ===========================================================================

_FLAT_WT_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_WT_h4_f16",
    input_names=["W", "params"],  # [qn, qk4, ldW4, rowOff]
    output_names=["B_W00", "B_W01", "B_T2", "B_T3", "B_T4", "B_T1", "B_W11"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qn = params[0], qk4 = params[1], ldW4 = params[2], rowOff = params[3];
        if (gx >= qk4 || gy >= qn) return;
        const device half4* W4 = reinterpret_cast<const device half4*>(W);
        device half4* o0 = reinterpret_cast<device half4*>(B_W00);
        device half4* o1 = reinterpret_cast<device half4*>(B_W01);
        device half4* o2 = reinterpret_cast<device half4*>(B_T2);
        device half4* o3 = reinterpret_cast<device half4*>(B_T3);
        device half4* o4 = reinterpret_cast<device half4*>(B_T4);
        device half4* o5 = reinterpret_cast<device half4*>(B_T1);
        device half4* o6 = reinterpret_cast<device half4*>(B_W11);
        uint r0 = (rowOff + gy)          * ldW4 + gx;
        uint r1 = (rowOff + gy + qn)     * ldW4 + gx;
        uint r2 = (rowOff + gy + 2 * qn) * ldW4 + gx;
        uint r3 = (rowOff + gy + 3 * qn) * ldW4 + gx;
        half4 x00 = W4[r0], x01 = W4[r0 + qk4], x02 = W4[r0 + 2*qk4], x03 = W4[r0 + 3*qk4];
        half4 x10 = W4[r1], x11 = W4[r1 + qk4], x12 = W4[r1 + 2*qk4], x13 = W4[r1 + 3*qk4];
        half4 x20 = W4[r2], x21 = W4[r2 + qk4], x22 = W4[r2 + 2*qk4], x23 = W4[r2 + 3*qk4];
        half4 x30 = W4[r3], x31 = W4[r3 + qk4], x32 = W4[r3 + 2*qk4], x33 = W4[r3 + 3*qk4];
        uint blk = qn * qk4, base_o = gy * qk4 + gx;
        #define EMIT_FW(DST, Q00, Q01, Q10, Q11) { \
            float4 t1 = (Q10) - (Q00), t2 = (Q11) - t1, t3 = (Q11) - (Q10), t4 = t2 - (Q01); \
            (DST)[0 * blk + base_o] = half4(Q00); (DST)[1 * blk + base_o] = half4(Q01); \
            (DST)[2 * blk + base_o] = half4(t2);  (DST)[3 * blk + base_o] = half4(t3);  \
            (DST)[4 * blk + base_o] = half4(t4);  (DST)[5 * blk + base_o] = half4(t1);  \
            (DST)[6 * blk + base_o] = half4(Q11); \
        }
        EMIT_FW(o0, float4(x00), float4(x02), float4(x20), float4(x22));
        EMIT_FW(o1, float4(x01), float4(x03), float4(x21), float4(x23));
        EMIT_FW(o6, float4(x11), float4(x13), float4(x31), float4(x33));
        float4 i5_00 = float4(x10) - float4(x00), i5_01 = float4(x12) - float4(x02);
        float4 i5_10 = float4(x30) - float4(x20), i5_11 = float4(x32) - float4(x22);
        EMIT_FW(o5, i5_00, i5_01, i5_10, i5_11);
        float4 i2_00 = float4(x11) - i5_00, i2_01 = float4(x13) - i5_01;
        float4 i2_10 = float4(x31) - i5_10, i2_11 = float4(x33) - i5_11;
        EMIT_FW(o2, i2_00, i2_01, i2_10, i2_11);
        EMIT_FW(o4, i2_00 - float4(x01), i2_01 - float4(x03), i2_10 - float4(x21), i2_11 - float4(x23));
        EMIT_FW(o3, float4(x11) - float4(x10), float4(x13) - float4(x12), float4(x31) - float4(x30), float4(x33) - float4(x32));
    """,
)

_FLAT_WT_BF16_TO_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_WT_h4_bf16_to_f16",
    input_names=["W", "params"],  # [qn, qk4, ldW4, rowOff]
    output_names=["B_W00", "B_W01", "B_T2", "B_T3", "B_T4", "B_T1", "B_W11"],
    header=_FLAT_BF16_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qn = params[0], qk4 = params[1], ldW4 = params[2], rowOff = params[3];
        if (gx >= qk4 || gy >= qn) return;
        const device uint2* W4 = reinterpret_cast<const device uint2*>(W);
        device half4* o0 = reinterpret_cast<device half4*>(B_W00);
        device half4* o1 = reinterpret_cast<device half4*>(B_W01);
        device half4* o2 = reinterpret_cast<device half4*>(B_T2);
        device half4* o3 = reinterpret_cast<device half4*>(B_T3);
        device half4* o4 = reinterpret_cast<device half4*>(B_T4);
        device half4* o5 = reinterpret_cast<device half4*>(B_T1);
        device half4* o6 = reinterpret_cast<device half4*>(B_W11);
        uint r0 = (rowOff + gy)          * ldW4 + gx;
        uint r1 = (rowOff + gy + qn)     * ldW4 + gx;
        uint r2 = (rowOff + gy + 2 * qn) * ldW4 + gx;
        uint r3 = (rowOff + gy + 3 * qn) * ldW4 + gx;
        uint2 x00 = W4[r0], x01 = W4[r0 + qk4], x02 = W4[r0 + 2*qk4], x03 = W4[r0 + 3*qk4];
        uint2 x10 = W4[r1], x11 = W4[r1 + qk4], x12 = W4[r1 + 2*qk4], x13 = W4[r1 + 3*qk4];
        uint2 x20 = W4[r2], x21 = W4[r2 + qk4], x22 = W4[r2 + 2*qk4], x23 = W4[r2 + 3*qk4];
        uint2 x30 = W4[r3], x31 = W4[r3 + qk4], x32 = W4[r3 + 2*qk4], x33 = W4[r3 + 3*qk4];
        uint blk = qn * qk4, base_o = gy * qk4 + gx;
        #define EMIT_FWB(DST, Q00, Q01, Q10, Q11) { \
            float4 t1 = (Q10) - (Q00), t2 = (Q11) - t1, t3 = (Q11) - (Q10), t4 = t2 - (Q01); \
            (DST)[0 * blk + base_o] = half4(Q00); (DST)[1 * blk + base_o] = half4(Q01); \
            (DST)[2 * blk + base_o] = half4(t2);  (DST)[3 * blk + base_o] = half4(t3);  \
            (DST)[4 * blk + base_o] = half4(t4);  (DST)[5 * blk + base_o] = half4(t1);  \
            (DST)[6 * blk + base_o] = half4(Q11); \
        }
        EMIT_FWB(o0, unpack_bf16_u2(x00), unpack_bf16_u2(x02), unpack_bf16_u2(x20), unpack_bf16_u2(x22));
        EMIT_FWB(o1, unpack_bf16_u2(x01), unpack_bf16_u2(x03), unpack_bf16_u2(x21), unpack_bf16_u2(x23));
        EMIT_FWB(o6, unpack_bf16_u2(x11), unpack_bf16_u2(x13), unpack_bf16_u2(x31), unpack_bf16_u2(x33));
        float4 i5_00 = unpack_bf16_u2(x10) - unpack_bf16_u2(x00), i5_01 = unpack_bf16_u2(x12) - unpack_bf16_u2(x02);
        float4 i5_10 = unpack_bf16_u2(x30) - unpack_bf16_u2(x20), i5_11 = unpack_bf16_u2(x32) - unpack_bf16_u2(x22);
        EMIT_FWB(o5, i5_00, i5_01, i5_10, i5_11);
        float4 i2_00 = unpack_bf16_u2(x11) - i5_00, i2_01 = unpack_bf16_u2(x13) - i5_01;
        float4 i2_10 = unpack_bf16_u2(x31) - i5_10, i2_11 = unpack_bf16_u2(x33) - i5_11;
        EMIT_FWB(o2, i2_00, i2_01, i2_10, i2_11);
        EMIT_FWB(o4, i2_00 - unpack_bf16_u2(x01), i2_01 - unpack_bf16_u2(x03), i2_10 - unpack_bf16_u2(x21), i2_11 - unpack_bf16_u2(x23));
        EMIT_FWB(o3, unpack_bf16_u2(x11) - unpack_bf16_u2(x10), unpack_bf16_u2(x13) - unpack_bf16_u2(x12),
                     unpack_bf16_u2(x31) - unpack_bf16_u2(x30), unpack_bf16_u2(x33) - unpack_bf16_u2(x32));
    """,
)

_DEQ_FLAT_WT_BODY = r"""
        device half8_t* o0 = reinterpret_cast<device half8_t*>(B_W00);
        device half8_t* o1 = reinterpret_cast<device half8_t*>(B_W01);
        device half8_t* o2 = reinterpret_cast<device half8_t*>(B_T2);
        device half8_t* o3 = reinterpret_cast<device half8_t*>(B_T3);
        device half8_t* o4 = reinterpret_cast<device half8_t*>(B_T4);
        device half8_t* o5 = reinterpret_cast<device half8_t*>(B_T1);
        device half8_t* o6 = reinterpret_cast<device half8_t*>(B_W11);
        uint blk = qn * qk8, base_o = gy * qk8 + gx;
        #define EMIT_DW8(DST, Q00L, Q00H, Q01L, Q01H, Q10L, Q10H, Q11L, Q11H) { \
            float4 t1l = (Q10L) - (Q00L), t1h = (Q10H) - (Q00H); \
            float4 t2l = (Q11L) - t1l,    t2h = (Q11H) - t1h; \
            float4 t3l = (Q11L) - (Q10L), t3h = (Q11H) - (Q10H); \
            float4 t4l = t2l - (Q01L),    t4h = t2h - (Q01H); \
            (DST)[0 * blk + base_o] = {half4(Q00L), half4(Q00H)}; \
            (DST)[1 * blk + base_o] = {half4(Q01L), half4(Q01H)}; \
            (DST)[2 * blk + base_o] = {half4(t2l),  half4(t2h)};  \
            (DST)[3 * blk + base_o] = {half4(t3l),  half4(t3h)};  \
            (DST)[4 * blk + base_o] = {half4(t4l),  half4(t4h)};  \
            (DST)[5 * blk + base_o] = {half4(t1l),  half4(t1h)};  \
            (DST)[6 * blk + base_o] = {half4(Q11L), half4(Q11H)}; \
        }
        EMIT_DW8(o0, float4(x[0][0].lo), float4(x[0][0].hi), float4(x[0][2].lo), float4(x[0][2].hi),
                     float4(x[2][0].lo), float4(x[2][0].hi), float4(x[2][2].lo), float4(x[2][2].hi));
        EMIT_DW8(o1, float4(x[0][1].lo), float4(x[0][1].hi), float4(x[0][3].lo), float4(x[0][3].hi),
                     float4(x[2][1].lo), float4(x[2][1].hi), float4(x[2][3].lo), float4(x[2][3].hi));
        EMIT_DW8(o6, float4(x[1][1].lo), float4(x[1][1].hi), float4(x[1][3].lo), float4(x[1][3].hi),
                     float4(x[3][1].lo), float4(x[3][1].hi), float4(x[3][3].lo), float4(x[3][3].hi));
        float4 i5_00l = float4(x[1][0].lo) - float4(x[0][0].lo), i5_00h = float4(x[1][0].hi) - float4(x[0][0].hi);
        float4 i5_01l = float4(x[1][2].lo) - float4(x[0][2].lo), i5_01h = float4(x[1][2].hi) - float4(x[0][2].hi);
        float4 i5_10l = float4(x[3][0].lo) - float4(x[2][0].lo), i5_10h = float4(x[3][0].hi) - float4(x[2][0].hi);
        float4 i5_11l = float4(x[3][2].lo) - float4(x[2][2].lo), i5_11h = float4(x[3][2].hi) - float4(x[2][2].hi);
        EMIT_DW8(o5, i5_00l, i5_00h, i5_01l, i5_01h, i5_10l, i5_10h, i5_11l, i5_11h);
        float4 i2_00l = float4(x[1][1].lo) - i5_00l, i2_00h = float4(x[1][1].hi) - i5_00h;
        float4 i2_01l = float4(x[1][3].lo) - i5_01l, i2_01h = float4(x[1][3].hi) - i5_01h;
        float4 i2_10l = float4(x[3][1].lo) - i5_10l, i2_10h = float4(x[3][1].hi) - i5_10h;
        float4 i2_11l = float4(x[3][3].lo) - i5_11l, i2_11h = float4(x[3][3].hi) - i5_11h;
        EMIT_DW8(o2, i2_00l, i2_00h, i2_01l, i2_01h, i2_10l, i2_10h, i2_11l, i2_11h);
        EMIT_DW8(o4, i2_00l - float4(x[0][1].lo), i2_00h - float4(x[0][1].hi),
                     i2_01l - float4(x[0][3].lo), i2_01h - float4(x[0][3].hi),
                     i2_10l - float4(x[2][1].lo), i2_10h - float4(x[2][1].hi),
                     i2_11l - float4(x[2][3].lo), i2_11h - float4(x[2][3].hi));
        EMIT_DW8(o3, float4(x[1][1].lo) - float4(x[1][0].lo), float4(x[1][1].hi) - float4(x[1][0].hi),
                     float4(x[1][3].lo) - float4(x[1][2].lo), float4(x[1][3].hi) - float4(x[1][2].hi),
                     float4(x[3][1].lo) - float4(x[3][0].lo), float4(x[3][1].hi) - float4(x[3][0].hi),
                     float4(x[3][3].lo) - float4(x[3][2].lo), float4(x[3][3].hi) - float4(x[3][2].hi));
"""

_DEQ_FLAT_WT_Q4_F16 = mx.fast.metal_kernel(
    name="dropsw_deq_flat_WT_q4_f16",
    input_names=["wq", "sc", "bi", "params"],  # [qn, qk8, ldG, g_shift, is_bf16]
    output_names=["B_W00", "B_W01", "B_T2", "B_T3", "B_T4", "B_T1", "B_W11"],
    header=_FLAT_DEQUANT_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qn = params[0], qk8 = params[1], ldG = params[2], g_shift = params[3], is_bf16 = params[4];
        if (gx >= qk8 || gy >= qn) return;
        uint ldW = 4 * qk8;
        const device half* sc_h = reinterpret_cast<const device half*>(sc);
        const device half* bi_h = reinterpret_cast<const device half*>(bi);
        const device ushort* sc_u = reinterpret_cast<const device ushort*>(sc);
        const device ushort* bi_u = reinterpret_cast<const device ushort*>(bi);
        half8_t x[4][4];
        for (uint rr = 0; rr < 4; ++rr) {
            uint gr = (gy + rr * qn) * ldG;
            uint rw = (gy + rr * qn) * ldW + gx;
            for (uint cc = 0; cc < 4; ++cc) {
                uint gi = gr + ((gx + cc * qk8) >> g_shift);
                float s = is_bf16 ? load_bf16_scalar(sc_u, gi) : float(sc_h[gi]);
                float b = is_bf16 ? load_bf16_scalar(bi_u, gi) : float(bi_h[gi]);
                float4 lo, hi;
                unpack_q4_f32(wq[rw + cc * qk8], s, b, lo, hi);
                x[rr][cc] = {half4(lo), half4(hi)};
            }
        }
    """ + _DEQ_FLAT_WT_BODY,
)

_DEQ_FLAT_WT_Q8_F16 = mx.fast.metal_kernel(
    name="dropsw_deq_flat_WT_q8_f16",
    input_names=["wq", "sc", "bi", "params"],  # [qn, qk8, ldG, g_shift, is_bf16]
    output_names=["B_W00", "B_W01", "B_T2", "B_T3", "B_T4", "B_T1", "B_W11"],
    header=_FLAT_DEQUANT_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qn = params[0], qk8 = params[1], ldG = params[2], g_shift = params[3], is_bf16 = params[4];
        if (gx >= qk8 || gy >= qn) return;
        uint ldW = 4 * qk8;
        const device uint2* wq2 = reinterpret_cast<const device uint2*>(wq);
        const device half* sc_h = reinterpret_cast<const device half*>(sc);
        const device half* bi_h = reinterpret_cast<const device half*>(bi);
        const device ushort* sc_u = reinterpret_cast<const device ushort*>(sc);
        const device ushort* bi_u = reinterpret_cast<const device ushort*>(bi);
        half8_t x[4][4];
        for (uint rr = 0; rr < 4; ++rr) {
            uint gr = (gy + rr * qn) * ldG;
            uint rw = (gy + rr * qn) * ldW + gx;
            for (uint cc = 0; cc < 4; ++cc) {
                uint gi = gr + ((gx + cc * qk8) >> g_shift);
                float s = is_bf16 ? load_bf16_scalar(sc_u, gi) : float(sc_h[gi]);
                float b = is_bf16 ? load_bf16_scalar(bi_u, gi) : float(bi_h[gi]);
                float4 lo, hi;
                unpack_q8_f32(wq2[rw + cc * qk8], s, b, lo, hi);
                x[rr][cc] = {half4(lo), half4(hi)};
            }
        }
    """ + _DEQ_FLAT_WT_BODY,
)


# ===========================================================================
# 3. Flat k=2 Output Reconstruction (FP16 & FP16->BF16, exact & stitched)
# ===========================================================================

_FLAT_PACK_C_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_f16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "params"],  # [qm, qn8]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* p00 = reinterpret_cast<const device half8_t*>(C00);
        const device half8_t* p01 = reinterpret_cast<const device half8_t*>(C01);
        const device half8_t* p10 = reinterpret_cast<const device half8_t*>(C10);
        const device half8_t* pU3 = reinterpret_cast<const device half8_t*>(U3);
        const device half8_t* pUM = reinterpret_cast<const device half8_t*>(U2M5);
        const device half8_t* pU2 = reinterpret_cast<const device half8_t*>(U2);
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        uint blk = qm * qn8, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint r0 = gy * ld8 + gx, r1 = (gy + qm) * ld8 + gx;
        uint r2 = (gy + 2 * qm) * ld8 + gx, r3 = (gy + 3 * qm) * ld8 + gx;
        #define RECON_F16(PTR, R_TOP, R_BOT, C_OFF) { \
            half8_t h0 = PTR[0 * blk + base_i], h1 = PTR[1 * blk + base_i]; \
            half8_t h2 = PTR[2 * blk + base_i], h3 = PTR[3 * blk + base_i]; \
            half8_t h4 = PTR[4 * blk + base_i], h5 = PTR[5 * blk + base_i]; \
            half8_t h6 = PTR[6 * blk + base_i]; \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            out8[(R_TOP) + (C_OFF)]           = {half4(p0l + float4(h1.lo)),       half4(p0h + float4(h1.hi))}; \
            out8[(R_TOP) + (C_OFF) + 2 * qn8] = {half4(u2l + p5l + float4(h6.lo)), half4(u2h + p5h + float4(h6.hi))}; \
            out8[(R_BOT) + (C_OFF)]           = {half4(u3l - float4(h4.lo)),       half4(u3h - float4(h4.hi))}; \
            out8[(R_BOT) + (C_OFF) + 2 * qn8] = {half4(u3l + p5l),                 half4(u3h + p5h)}; \
        }
        RECON_F16(p00, r0, r2, 0);
        RECON_F16(p01, r0, r2, qn8);
        RECON_F16(p10, r1, r3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_F16(G, PL, PH) { \
                uint idx = (G) * blk + base_i; \
                half8_t hu3 = pU3[idx], hum = pUM[idx], hu2 = pU2[idx]; \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_F16(0, p0l, p0h); L11_F16(1, p1l, p1h); L11_F16(2, p2l, p2h);
            L11_F16(3, p3l, p3h); L11_F16(4, p4l, p4h); L11_F16(5, p5l, p5h); L11_F16(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            out8[r1 + qn8]     = {half4(p0l + p1l),       half4(p0h + p1h)};
            out8[r1 + 3 * qn8] = {half4(u2l + p5l + p6l), half4(u2h + p5h + p6h)};
            out8[r3 + qn8]     = {half4(u3l - p4l),       half4(u3h - p4h)};
            out8[r3 + 3 * qn8] = {half4(u3l + p5l),       half4(u3h + p5h)};
        }
    """,
)

_FLAT_PACK_C_F16_TO_BF16 = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_f16_to_bf16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "params"],  # [qm, qn8]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* p00 = reinterpret_cast<const device half8_t*>(C00);
        const device half8_t* p01 = reinterpret_cast<const device half8_t*>(C01);
        const device half8_t* p10 = reinterpret_cast<const device half8_t*>(C10);
        const device half8_t* pU3 = reinterpret_cast<const device half8_t*>(U3);
        const device half8_t* pUM = reinterpret_cast<const device half8_t*>(U2M5);
        const device half8_t* pU2 = reinterpret_cast<const device half8_t*>(U2);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        uint blk = qm * qn8, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint r0 = gy * ld8 + gx, r1 = (gy + qm) * ld8 + gx;
        uint r2 = (gy + 2 * qm) * ld8 + gx, r3 = (gy + 3 * qm) * ld8 + gx;
        #define RECON_BF16(PTR, R_TOP, R_BOT, C_OFF) { \
            half8_t h0 = PTR[0 * blk + base_i], h1 = PTR[1 * blk + base_i]; \
            half8_t h2 = PTR[2 * blk + base_i], h3 = PTR[3 * blk + base_i]; \
            half8_t h4 = PTR[4 * blk + base_i], h5 = PTR[5 * blk + base_i]; \
            half8_t h6 = PTR[6 * blk + base_i]; \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            out8[(R_TOP) + (C_OFF)]           = pack_bf16_u4(p0l + float4(h1.lo),       p0h + float4(h1.hi)); \
            out8[(R_TOP) + (C_OFF) + 2 * qn8] = pack_bf16_u4(u2l + p5l + float4(h6.lo), u2h + p5h + float4(h6.hi)); \
            out8[(R_BOT) + (C_OFF)]           = pack_bf16_u4(u3l - float4(h4.lo),       u3h - float4(h4.hi)); \
            out8[(R_BOT) + (C_OFF) + 2 * qn8] = pack_bf16_u4(u3l + p5l,                 u3h + p5h); \
        }
        RECON_BF16(p00, r0, r2, 0);
        RECON_BF16(p01, r0, r2, qn8);
        RECON_BF16(p10, r1, r3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_BF16(G, PL, PH) { \
                uint idx = (G) * blk + base_i; \
                half8_t hu3 = pU3[idx], hum = pUM[idx], hu2 = pU2[idx]; \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_BF16(0, p0l, p0h); L11_BF16(1, p1l, p1h); L11_BF16(2, p2l, p2h);
            L11_BF16(3, p3l, p3h); L11_BF16(4, p4l, p4h); L11_BF16(5, p5l, p5h); L11_BF16(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            out8[r1 + qn8]     = pack_bf16_u4(p0l + p1l,       p0h + p1h);
            out8[r1 + 3 * qn8] = pack_bf16_u4(u2l + p5l + p6l, u2h + p5h + p6h);
            out8[r3 + qn8]     = pack_bf16_u4(u3l - p4l,       u3h - p4h);
            out8[r3 + 3 * qn8] = pack_bf16_u4(u3l + p5l,       u3h + p5h);
        }
    """,
)

_FLAT_PACK_C_STITCH_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_stitch_f16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Chead", "params"],  # [qm, qn8, M_real, mask_head]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1], M_real = params[2], mask_head = params[3];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* p00 = reinterpret_cast<const device half8_t*>(C00);
        const device half8_t* p01 = reinterpret_cast<const device half8_t*>(C01);
        const device half8_t* p10 = reinterpret_cast<const device half8_t*>(C10);
        const device half8_t* pU3 = reinterpret_cast<const device half8_t*>(U3);
        const device half8_t* pUM = reinterpret_cast<const device half8_t*>(U2M5);
        const device half8_t* pU2 = reinterpret_cast<const device half8_t*>(U2);
        const device half8_t* pch = reinterpret_cast<const device half8_t*>(Chead);
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        uint blk = qm * qn8, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        #define WST_F16(Y, C_OFF, VAL) { \
            if ((Y) < M_real) { \
                if ((Y) < mask_head) out8[(Y) * ld8 + gx + (C_OFF)] = pch[(Y) * ld8 + gx + (C_OFF)]; \
                else                 out8[(Y) * ld8 + gx + (C_OFF)] = (VAL); \
            } \
        }
        #define RECON_ST_F16(PTR, YT, YB, C_OFF) { \
            half8_t h0 = PTR[0 * blk + base_i], h1 = PTR[1 * blk + base_i]; \
            half8_t h2 = PTR[2 * blk + base_i], h3 = PTR[3 * blk + base_i]; \
            half8_t h4 = PTR[4 * blk + base_i], h5 = PTR[5 * blk + base_i]; \
            half8_t h6 = PTR[6 * blk + base_i]; \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            WST_F16(YT, C_OFF,           half8_t({half4(p0l + float4(h1.lo)),       half4(p0h + float4(h1.hi))})); \
            WST_F16(YT, (C_OFF) + 2*qn8, half8_t({half4(u2l + p5l + float4(h6.lo)), half4(u2h + p5h + float4(h6.hi))})); \
            WST_F16(YB, C_OFF,           half8_t({half4(u3l - float4(h4.lo)),       half4(u3h - float4(h4.hi))})); \
            WST_F16(YB, (C_OFF) + 2*qn8, half8_t({half4(u3l + p5l),                 half4(u3h + p5h)})); \
        }
        RECON_ST_F16(p00, y0, y2, 0);
        RECON_ST_F16(p01, y0, y2, qn8);
        RECON_ST_F16(p10, y1, y3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_STF(G, PL, PH) { \
                uint idx = (G) * blk + base_i; \
                half8_t hu3 = pU3[idx], hum = pUM[idx], hu2 = pU2[idx]; \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_STF(0, p0l, p0h); L11_STF(1, p1l, p1h); L11_STF(2, p2l, p2h);
            L11_STF(3, p3l, p3h); L11_STF(4, p4l, p4h); L11_STF(5, p5l, p5h); L11_STF(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            WST_F16(y1, qn8,     half8_t({half4(p0l + p1l),       half4(p0h + p1h)}));
            WST_F16(y1, 3 * qn8, half8_t({half4(u2l + p5l + p6l), half4(u2h + p5h + p6h)}));
            WST_F16(y3, qn8,     half8_t({half4(u3l - p4l),       half4(u3h - p4h)}));
            WST_F16(y3, 3 * qn8, half8_t({half4(u3l + p5l),       half4(u3h + p5h)}));
        }
    """,
)

_FLAT_PACK_C_STITCH_F16_TO_BF16 = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_stitch_f16_to_bf16",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Chead", "params"],  # [qm, qn8, M_real, mask_head]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1], M_real = params[2], mask_head = params[3];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* p00 = reinterpret_cast<const device half8_t*>(C00);
        const device half8_t* p01 = reinterpret_cast<const device half8_t*>(C01);
        const device half8_t* p10 = reinterpret_cast<const device half8_t*>(C10);
        const device half8_t* pU3 = reinterpret_cast<const device half8_t*>(U3);
        const device half8_t* pUM = reinterpret_cast<const device half8_t*>(U2M5);
        const device half8_t* pU2 = reinterpret_cast<const device half8_t*>(U2);
        const device uint4* pch = reinterpret_cast<const device uint4*>(Chead);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        uint blk = qm * qn8, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        #define WST_BF(Y, C_OFF, VAL) { \
            if ((Y) < M_real) { \
                if ((Y) < mask_head) out8[(Y) * ld8 + gx + (C_OFF)] = pch[(Y) * ld8 + gx + (C_OFF)]; \
                else                 out8[(Y) * ld8 + gx + (C_OFF)] = (VAL); \
            } \
        }
        #define RECON_ST_BF(PTR, YT, YB, C_OFF) { \
            half8_t h0 = PTR[0 * blk + base_i], h1 = PTR[1 * blk + base_i]; \
            half8_t h2 = PTR[2 * blk + base_i], h3 = PTR[3 * blk + base_i]; \
            half8_t h4 = PTR[4 * blk + base_i], h5 = PTR[5 * blk + base_i]; \
            half8_t h6 = PTR[6 * blk + base_i]; \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            WST_BF(YT, C_OFF,           pack_bf16_u4(p0l + float4(h1.lo),       p0h + float4(h1.hi))); \
            WST_BF(YT, (C_OFF) + 2*qn8, pack_bf16_u4(u2l + p5l + float4(h6.lo), u2h + p5h + float4(h6.hi))); \
            WST_BF(YB, C_OFF,           pack_bf16_u4(u3l - float4(h4.lo),       u3h - float4(h4.hi))); \
            WST_BF(YB, (C_OFF) + 2*qn8, pack_bf16_u4(u3l + p5l,                 u3h + p5h)); \
        }
        RECON_ST_BF(p00, y0, y2, 0);
        RECON_ST_BF(p01, y0, y2, qn8);
        RECON_ST_BF(p10, y1, y3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_STB(G, PL, PH) { \
                uint idx = (G) * blk + base_i; \
                half8_t hu3 = pU3[idx], hum = pUM[idx], hu2 = pU2[idx]; \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_STB(0, p0l, p0h); L11_STB(1, p1l, p1h); L11_STB(2, p2l, p2h);
            L11_STB(3, p3l, p3h); L11_STB(4, p4l, p4h); L11_STB(5, p5l, p5h); L11_STB(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            WST_BF(y1, qn8,     pack_bf16_u4(p0l + p1l,       p0h + p1h));
            WST_BF(y1, 3 * qn8, pack_bf16_u4(u2l + p5l + p6l, u2h + p5h + p6h));
            WST_BF(y3, qn8,     pack_bf16_u4(u3l - p4l,       u3h - p4h));
            WST_BF(y3, 3 * qn8, pack_bf16_u4(u3l + p5l,       u3h + p5h));
        }
    """,
)


# ===========================================================================
# 4. I3 Mega-Fusion: PackC(gate) + PackC(up) -> SwiGLU -> FlatA_k2_B7 (+ A_head)
#    Reads 12 FP16 (7, qm, qk) leaf tensors (works for both FP16 & BF16 models!),
#    emits down_proj's 7 FP16 (7, qm, qk) inputs (with mask_head & M_real masking)
#    plus unmasked A_head (max(1, mask_head), K) in model dtype!
#    Total Metal buffers: 12 inputs + 1 params + 8 outputs = 21 <= 31.
# ===========================================================================

_MEGA_K2_HEADER = _COMMON_HEADER + r"""
inline float4 silu_mul_f4(float4 g, float4 u) {
    return (g / (1.0f + exp(-g))) * u;
}
inline void recon_outer_4(
    const device half4* p, uint blk, uint base_i,
    thread float4& q00, thread float4& q01, thread float4& q10, thread float4& q11
) {
    float4 p0 = float4(p[0 * blk + base_i]);
    float4 p1 = float4(p[1 * blk + base_i]);
    float4 p2 = float4(p[2 * blk + base_i]);
    float4 p3 = float4(p[3 * blk + base_i]);
    float4 p4 = float4(p[4 * blk + base_i]);
    float4 p5 = float4(p[5 * blk + base_i]);
    float4 p6 = float4(p[6 * blk + base_i]);
    float4 u2 = p0 + p2;
    float4 u3 = u2 + p3;
    q00 = p0 + p1;
    q01 = u2 + p5 + p6;
    q10 = u3 - p4;
    q11 = u3 + p5;
}
inline void recon_outer_c11(
    const device half4* pu3, const device half4* pum, const device half4* pu2,
    uint blk, uint base_i,
    thread float4& q00, thread float4& q01, thread float4& q10, thread float4& q11
) {
    float4 p[7];
    for (uint g = 0; g < 7; ++g) {
        uint idx = g * blk + base_i;
        p[g] = (float4(pu3[idx]) - float4(pu2[idx])) + float4(pum[idx]);
    }
    float4 u2 = p[0] + p[2];
    float4 u3 = u2 + p[3];
    q00 = p[0] + p[1];
    q01 = u2 + p[5] + p[6];
    q10 = u3 - p[4];
    q11 = u3 + p[5];
}
inline uint2 pack_bf16_u2(float4 v) {
    return uint2(pack_bf16_pair_rne(v.x, v.y), pack_bf16_pair_rne(v.z, v.w));
}
"""

_MEGA_PACK_SWIGLU_FLAT_K2 = mx.fast.metal_kernel(
    name="dropsw_mega_pack_swiglu_flat_k2",
    input_names=[
        "g00", "g01", "g10", "gu3", "gum", "gu2",
        "u00", "u01", "u10", "uu3", "uum", "uu2",
        "params",  # [qm, qk4, M_real, mask_head, head_bf16]
    ],
    output_names=["B_A00", "B_A01", "B_S2", "B_S3", "B_A11", "B_S1", "B_S4", "A_head"],
    header=_MEGA_K2_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qk4 = params[1], M_real = params[2], mask_head = params[3], head_bf16 = params[4];
        if (gx >= qk4 || gy >= qm) return;
        uint blk = qm * qk4, base_i = gy * qk4 + gx;

        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        bool v0 = (y0 >= mask_head && y0 < M_real);
        bool v1 = (y1 >= mask_head && y1 < M_real);
        bool v2 = (y2 >= mask_head && y2 < M_real);
        bool v3 = (y3 >= mask_head && y3 < M_real);
        bool emit_head = (y0 < mask_head);

        float4 vg00, vg01, vg10, vg11, vu00, vu01, vu10, vu11;
        half4 x[4][4];
        half4 z = half4(0.0h);
        uint ld_h = 4 * qk4;
        device half4* ah_f16 = reinterpret_cast<device half4*>(A_head);
        device uint2* ah_bf16 = reinterpret_cast<device uint2*>(A_head);

        // Inner (0,0) -> rows y0, y2; cols 0, 2
        recon_outer_4(reinterpret_cast<const device half4*>(g00), blk, base_i, vg00, vg01, vg10, vg11);
        recon_outer_4(reinterpret_cast<const device half4*>(u00), blk, base_i, vu00, vu01, vu10, vu11);
        float4 r00 = silu_mul_f4(vg00, vu00), r02 = silu_mul_f4(vg01, vu01);
        if (emit_head) {
            if (head_bf16) { ah_bf16[y0 * ld_h + gx] = pack_bf16_u2(r00); ah_bf16[y0 * ld_h + gx + 2 * qk4] = pack_bf16_u2(r02); }
            else           { ah_f16 [y0 * ld_h + gx] = half4(r00);        ah_f16 [y0 * ld_h + gx + 2 * qk4] = half4(r02); }
        }
        x[0][0] = v0 ? half4(r00) : z;
        x[0][2] = v0 ? half4(r02) : z;
        x[2][0] = v2 ? half4(silu_mul_f4(vg10, vu10)) : z;
        x[2][2] = v2 ? half4(silu_mul_f4(vg11, vu11)) : z;

        // Inner (0,1) -> rows y0, y2; cols 1, 3
        recon_outer_4(reinterpret_cast<const device half4*>(g01), blk, base_i, vg00, vg01, vg10, vg11);
        recon_outer_4(reinterpret_cast<const device half4*>(u01), blk, base_i, vu00, vu01, vu10, vu11);
        float4 r01 = silu_mul_f4(vg00, vu00), r03 = silu_mul_f4(vg01, vu01);
        if (emit_head) {
            if (head_bf16) { ah_bf16[y0 * ld_h + gx + qk4] = pack_bf16_u2(r01); ah_bf16[y0 * ld_h + gx + 3 * qk4] = pack_bf16_u2(r03); }
            else           { ah_f16 [y0 * ld_h + gx + qk4] = half4(r01);        ah_f16 [y0 * ld_h + gx + 3 * qk4] = half4(r03); }
        }
        x[0][1] = v0 ? half4(r01) : z;
        x[0][3] = v0 ? half4(r03) : z;
        x[2][1] = v2 ? half4(silu_mul_f4(vg10, vu10)) : z;
        x[2][3] = v2 ? half4(silu_mul_f4(vg11, vu11)) : z;

        // Inner (1,0) -> rows y1, y3; cols 0, 2
        recon_outer_4(reinterpret_cast<const device half4*>(g10), blk, base_i, vg00, vg01, vg10, vg11);
        recon_outer_4(reinterpret_cast<const device half4*>(u10), blk, base_i, vu00, vu01, vu10, vu11);
        x[1][0] = v1 ? half4(silu_mul_f4(vg00, vu00)) : z;
        x[1][2] = v1 ? half4(silu_mul_f4(vg01, vu01)) : z;
        x[3][0] = v3 ? half4(silu_mul_f4(vg10, vu10)) : z;
        x[3][2] = v3 ? half4(silu_mul_f4(vg11, vu11)) : z;

        // Inner (1,1) -> rows y1, y3; cols 1, 3
        recon_outer_c11(reinterpret_cast<const device half4*>(gu3), reinterpret_cast<const device half4*>(gum), reinterpret_cast<const device half4*>(gu2), blk, base_i, vg00, vg01, vg10, vg11);
        recon_outer_c11(reinterpret_cast<const device half4*>(uu3), reinterpret_cast<const device half4*>(uum), reinterpret_cast<const device half4*>(uu2), blk, base_i, vu00, vu01, vu10, vu11);
        x[1][1] = v1 ? half4(silu_mul_f4(vg00, vu00)) : z;
        x[1][3] = v1 ? half4(silu_mul_f4(vg01, vu01)) : z;
        x[3][1] = v3 ? half4(silu_mul_f4(vg10, vu10)) : z;
        x[3][3] = v3 ? half4(silu_mul_f4(vg11, vu11)) : z;

        device half4* o0 = reinterpret_cast<device half4*>(B_A00);
        device half4* o1 = reinterpret_cast<device half4*>(B_A01);
        device half4* o2 = reinterpret_cast<device half4*>(B_S2);
        device half4* o3 = reinterpret_cast<device half4*>(B_S3);
        device half4* o4 = reinterpret_cast<device half4*>(B_A11);
        device half4* o5 = reinterpret_cast<device half4*>(B_S1);
        device half4* o6 = reinterpret_cast<device half4*>(B_S4);
        #define EMIT_MG2(DST, Q00, Q01, Q10, Q11) { \
            float4 s1 = (Q10) + (Q11), s2 = s1 - (Q00), s3 = (Q00) - (Q10), s4 = (Q01) - s2; \
            (DST)[0 * blk + base_i] = half4(Q00); (DST)[1 * blk + base_i] = half4(Q01); \
            (DST)[2 * blk + base_i] = half4(s2);  (DST)[3 * blk + base_i] = half4(s3);  \
            (DST)[4 * blk + base_i] = half4(Q11); (DST)[5 * blk + base_i] = half4(s1);  \
            (DST)[6 * blk + base_i] = half4(s4);  \
        }
        EMIT_MG2(o0, float4(x[0][0]), float4(x[0][2]), float4(x[2][0]), float4(x[2][2]));
        EMIT_MG2(o1, float4(x[0][1]), float4(x[0][3]), float4(x[2][1]), float4(x[2][3]));
        EMIT_MG2(o4, float4(x[1][1]), float4(x[1][3]), float4(x[3][1]), float4(x[3][3]));
        float4 i5_00 = float4(x[1][0]) + float4(x[1][1]), i5_01 = float4(x[1][2]) + float4(x[1][3]);
        float4 i5_10 = float4(x[3][0]) + float4(x[3][1]), i5_11 = float4(x[3][2]) + float4(x[3][3]);
        EMIT_MG2(o5, i5_00, i5_01, i5_10, i5_11);
        float4 i2_00 = i5_00 - float4(x[0][0]), i2_01 = i5_01 - float4(x[0][2]);
        float4 i2_10 = i5_10 - float4(x[2][0]), i2_11 = i5_11 - float4(x[2][2]);
        EMIT_MG2(o2, i2_00, i2_01, i2_10, i2_11);
        EMIT_MG2(o6, float4(x[0][1]) - i2_00, float4(x[0][3]) - i2_01, float4(x[2][1]) - i2_10, float4(x[2][3]) - i2_11);
        EMIT_MG2(o3, float4(x[0][0]) - float4(x[1][0]), float4(x[0][2]) - float4(x[1][2]), float4(x[2][0]) - float4(x[3][0]), float4(x[2][2]) - float4(x[3][2]));
    """,
)


# ===========================================================================
# 4B. Zero-Sync BF16 Overflow Guard (P2C) & Hetero Leaf-Split Kernels (P1)
# ===========================================================================

_ROW_GROUP_OVERFLOW_SCALE_BF16 = mx.fast.metal_kernel(
    name="dropsw_row_group_overflow_scale_bf16",
    input_names=["A", "params"],  # [qm, ldA4, M_real, mask_head]
    output_names=["row_scale"],   # float32[qm]: 1.0f on normal groups, else exact pow2 >= max/8192
    header=_FLAT_BF16_HEADER,
    source=r"""
        uint tid = thread_position_in_threadgroup.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], ldA4 = params[1], M_real = params[2], mask_head = params[3];
        if (gy >= qm) return;
        const device uint2* A4 = reinterpret_cast<const device uint2*>(A);
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        bool v0 = (y0 >= mask_head && y0 < M_real);
        bool v1 = (y1 >= mask_head && y1 < M_real);
        bool v2 = (y2 >= mask_head && y2 < M_real);
        bool v3 = (y3 >= mask_head && y3 < M_real);
        float4 mx4 = float4(0.0f);
        for (uint c = tid; c < ldA4; c += 256u) {
            if (v0) mx4 = max(mx4, abs(unpack_bf16_u2(A4[y0 * ldA4 + c])));
            if (v1) mx4 = max(mx4, abs(unpack_bf16_u2(A4[y1 * ldA4 + c])));
            if (v2) mx4 = max(mx4, abs(unpack_bf16_u2(A4[y2 * ldA4 + c])));
            if (v3) mx4 = max(mx4, abs(unpack_bf16_u2(A4[y3 * ldA4 + c])));
        }
        float lm = max(max(mx4.x, mx4.y), max(mx4.z, mx4.w));
        lm = simd_max(lm);
        threadgroup float sm[8];
        if ((tid & 31u) == 0u) sm[tid >> 5] = lm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gmax = max(max(max(sm[0], sm[1]), max(sm[2], sm[3])),
                             max(max(sm[4], sm[5]), max(sm[6], sm[7])));
            float sc = 1.0f;
            if (gmax > 16384.0f) {
                uint bits = as_type<uint>(gmax * (1.0f / 8192.0f));
                uint exp_up = (bits + 0x007FFFFFu) & 0x7F800000u;
                sc = as_type<float>(exp_up);
            }
            row_scale[gy] = sc;
        }
    """,
)

_FLAT_A_MASK_BF16_TO_F16_SCALED = mx.fast.metal_kernel(
    name="dropsw_flat_A_mask_h4_bf16_to_f16_scaled",
    input_names=["A", "row_scale", "params"],  # [qm, qk4, ldA4, M_real, mask_head]
    output_names=["B_A00", "B_A01", "B_S2", "B_S3", "B_A11", "B_S1", "B_S4"],
    header=_FLAT_BF16_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qk4 = params[1], ldA4 = params[2], M_real = params[3], mask_head = params[4];
        if (gx >= qk4 || gy >= qm) return;
        const device uint2* A4 = reinterpret_cast<const device uint2*>(A);
        device half4* o0 = reinterpret_cast<device half4*>(B_A00);
        device half4* o1 = reinterpret_cast<device half4*>(B_A01);
        device half4* o2 = reinterpret_cast<device half4*>(B_S2);
        device half4* o3 = reinterpret_cast<device half4*>(B_S3);
        device half4* o4 = reinterpret_cast<device half4*>(B_A11);
        device half4* o5 = reinterpret_cast<device half4*>(B_S1);
        device half4* o6 = reinterpret_cast<device half4*>(B_S4);
        float inv_s = 1.0f / row_scale[gy];
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        bool v0 = (y0 >= mask_head && y0 < M_real);
        bool v1 = (y1 >= mask_head && y1 < M_real);
        bool v2 = (y2 >= mask_head && y2 < M_real);
        bool v3 = (y3 >= mask_head && y3 < M_real);
        uint r0 = y0 * ldA4 + gx, r1 = y1 * ldA4 + gx, r2 = y2 * ldA4 + gx, r3 = y3 * ldA4 + gx;
        uint2 z = uint2(0u);
        uint2 x00 = v0 ? A4[r0] : z, x01 = v0 ? A4[r0 + qk4] : z, x02 = v0 ? A4[r0 + 2*qk4] : z, x03 = v0 ? A4[r0 + 3*qk4] : z;
        uint2 x10 = v1 ? A4[r1] : z, x11 = v1 ? A4[r1 + qk4] : z, x12 = v1 ? A4[r1 + 2*qk4] : z, x13 = v1 ? A4[r1 + 3*qk4] : z;
        uint2 x20 = v2 ? A4[r2] : z, x21 = v2 ? A4[r2 + qk4] : z, x22 = v2 ? A4[r2 + 2*qk4] : z, x23 = v2 ? A4[r2 + 3*qk4] : z;
        uint2 x30 = v3 ? A4[r3] : z, x31 = v3 ? A4[r3 + qk4] : z, x32 = v3 ? A4[r3 + 2*qk4] : z, x33 = v3 ? A4[r3 + 3*qk4] : z;
        uint blk = qm * qk4, base_o = gy * qk4 + gx;
        #define UBF_SC(X) (unpack_bf16_u2(X) * inv_s)
        #define EMIT_FAMS(DST, Q00, Q01, Q10, Q11) { \
            float4 s1 = (Q10) + (Q11), s2 = s1 - (Q00), s3 = (Q00) - (Q10), s4 = (Q01) - s2; \
            (DST)[0 * blk + base_o] = half4(Q00); (DST)[1 * blk + base_o] = half4(Q01); \
            (DST)[2 * blk + base_o] = half4(s2);  (DST)[3 * blk + base_o] = half4(s3);  \
            (DST)[4 * blk + base_o] = half4(Q11); (DST)[5 * blk + base_o] = half4(s1);  \
            (DST)[6 * blk + base_o] = half4(s4);  \
        }
        float4 f00 = UBF_SC(x00), f01 = UBF_SC(x01), f02 = UBF_SC(x02), f03 = UBF_SC(x03);
        float4 f10 = UBF_SC(x10), f11 = UBF_SC(x11), f12 = UBF_SC(x12), f13 = UBF_SC(x13);
        float4 f20 = UBF_SC(x20), f21 = UBF_SC(x21), f22 = UBF_SC(x22), f23 = UBF_SC(x23);
        float4 f30 = UBF_SC(x30), f31 = UBF_SC(x31), f32 = UBF_SC(x32), f33 = UBF_SC(x33);
        EMIT_FAMS(o0, f00, f02, f20, f22);
        EMIT_FAMS(o1, f01, f03, f21, f23);
        EMIT_FAMS(o4, f11, f13, f31, f33);
        float4 i5_00 = f10 + f11, i5_01 = f12 + f13, i5_10 = f30 + f31, i5_11 = f32 + f33;
        EMIT_FAMS(o5, i5_00, i5_01, i5_10, i5_11);
        float4 i2_00 = i5_00 - f00, i2_01 = i5_01 - f02, i2_10 = i5_10 - f20, i2_11 = i5_11 - f22;
        EMIT_FAMS(o2, i2_00, i2_01, i2_10, i2_11);
        EMIT_FAMS(o6, f01 - i2_00, f03 - i2_01, f21 - i2_10, f23 - i2_11);
        EMIT_FAMS(o3, f00 - f10, f02 - f12, f20 - f30, f22 - f32);
    """,
)

_FLAT_PACK_C_STITCH_F16_TO_BF16_SCALED = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_stitch_f16_to_bf16_scaled",
    input_names=["C00", "C01", "C10", "U3", "U2M5", "U2", "Chead", "row_scale", "params"],  # [qm, qn8, M_real, mask_head]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1], M_real = params[2], mask_head = params[3];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* p00 = reinterpret_cast<const device half8_t*>(C00);
        const device half8_t* p01 = reinterpret_cast<const device half8_t*>(C01);
        const device half8_t* p10 = reinterpret_cast<const device half8_t*>(C10);
        const device half8_t* pU3 = reinterpret_cast<const device half8_t*>(U3);
        const device half8_t* pUM = reinterpret_cast<const device half8_t*>(U2M5);
        const device half8_t* pU2 = reinterpret_cast<const device half8_t*>(U2);
        const device uint4* pch = reinterpret_cast<const device uint4*>(Chead);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        float sc = row_scale[gy];
        uint blk = qm * qn8, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        #define WST_BFS(Y, C_OFF, VL, VH) { \
            if ((Y) < M_real) { \
                if ((Y) < mask_head) out8[(Y) * ld8 + gx + (C_OFF)] = pch[(Y) * ld8 + gx + (C_OFF)]; \
                else                 out8[(Y) * ld8 + gx + (C_OFF)] = pack_bf16_u4((VL) * sc, (VH) * sc); \
            } \
        }
        #define RECON_ST_BFS(PTR, YT, YB, C_OFF) { \
            half8_t h0 = PTR[0 * blk + base_i], h1 = PTR[1 * blk + base_i]; \
            half8_t h2 = PTR[2 * blk + base_i], h3 = PTR[3 * blk + base_i]; \
            half8_t h4 = PTR[4 * blk + base_i], h5 = PTR[5 * blk + base_i]; \
            half8_t h6 = PTR[6 * blk + base_i]; \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            WST_BFS(YT, C_OFF,           p0l + float4(h1.lo),       p0h + float4(h1.hi)); \
            WST_BFS(YT, (C_OFF) + 2*qn8, u2l + p5l + float4(h6.lo), u2h + p5h + float4(h6.hi)); \
            WST_BFS(YB, C_OFF,           u3l - float4(h4.lo),       u3h - float4(h4.hi)); \
            WST_BFS(YB, (C_OFF) + 2*qn8, u3l + p5l,                 u3h + p5h); \
        }
        RECON_ST_BFS(p00, y0, y2, 0);
        RECON_ST_BFS(p01, y0, y2, qn8);
        RECON_ST_BFS(p10, y1, y3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_STBS(G, PL, PH) { \
                uint idx = (G) * blk + base_i; \
                half8_t hu3 = pU3[idx], hum = pUM[idx], hu2 = pU2[idx]; \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_STBS(0, p0l, p0h); L11_STBS(1, p1l, p1h); L11_STBS(2, p2l, p2h);
            L11_STBS(3, p3l, p3h); L11_STBS(4, p4l, p4h); L11_STBS(5, p5l, p5h); L11_STBS(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            WST_BFS(y1, qn8,     p0l + p1l,       p0h + p1h);
            WST_BFS(y1, 3 * qn8, u2l + p5l + p6l, u2h + p5h + p6h);
            WST_BFS(y3, qn8,     u3l - p4l,       u3h - p4h);
            WST_BFS(y3, 3 * qn8, u3l + p5l,       u3h + p5h);
        }
    """,
)

# Disjoint Flat-k=2 Leaf-Split reconstruction: 6 GPU buffers + 1 stacked CPU buffer (6, b_cpu, qm, qn)
_FLAT_PACK_C_HETERO_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_hetero_stacked_f16",
    input_names=["gC00", "gC01", "gC10", "gU3", "gU2M5", "gU2", "cpuO6", "params"],  # [qm, qn8, b_gpu, b_cpu]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1], b_gpu = params[2], b_cpu = params[3];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* gp00 = reinterpret_cast<const device half8_t*>(gC00);
        const device half8_t* gp01 = reinterpret_cast<const device half8_t*>(gC01);
        const device half8_t* gp10 = reinterpret_cast<const device half8_t*>(gC10);
        const device half8_t* gpU3 = reinterpret_cast<const device half8_t*>(gU3);
        const device half8_t* gpUM = reinterpret_cast<const device half8_t*>(gU2M5);
        const device half8_t* gpU2 = reinterpret_cast<const device half8_t*>(gU2);
        const device half8_t* cbase = reinterpret_cast<const device half8_t*>(cpuO6);
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        uint blk = qm * qn8, cplane = b_cpu * blk, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint r0 = gy * ld8 + gx, r1 = (gy + qm) * ld8 + gx;
        uint r2 = (gy + 2 * qm) * ld8 + gx, r3 = (gy + 3 * qm) * ld8 + gx;
        #define LD_H16(GP, PLANE, G) (((G) < b_gpu) ? (GP)[(G) * blk + base_i] : cbase[(PLANE) * cplane + ((G) - b_gpu) * blk + base_i])
        #define RECON_H16(GP, PLANE, R_TOP, R_BOT, C_OFF) { \
            half8_t h0 = LD_H16(GP, PLANE, 0), h1 = LD_H16(GP, PLANE, 1); \
            half8_t h2 = LD_H16(GP, PLANE, 2), h3 = LD_H16(GP, PLANE, 3); \
            half8_t h4 = LD_H16(GP, PLANE, 4), h5 = LD_H16(GP, PLANE, 5); \
            half8_t h6 = LD_H16(GP, PLANE, 6); \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            out8[(R_TOP) + (C_OFF)]           = {half4(p0l + float4(h1.lo)),       half4(p0h + float4(h1.hi))}; \
            out8[(R_TOP) + (C_OFF) + 2 * qn8] = {half4(u2l + p5l + float4(h6.lo)), half4(u2h + p5h + float4(h6.hi))}; \
            out8[(R_BOT) + (C_OFF)]           = {half4(u3l - float4(h4.lo)),       half4(u3h - float4(h4.hi))}; \
            out8[(R_BOT) + (C_OFF) + 2 * qn8] = {half4(u3l + p5l),                 half4(u3h + p5h)}; \
        }
        RECON_H16(gp00, 0u, r0, r2, 0);
        RECON_H16(gp01, 1u, r0, r2, qn8);
        RECON_H16(gp10, 2u, r1, r3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_H16(G, PL, PH) { \
                half8_t hu3 = LD_H16(gpU3, 3u, G); \
                half8_t hum = LD_H16(gpUM, 4u, G); \
                half8_t hu2 = LD_H16(gpU2, 5u, G); \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_H16(0, p0l, p0h); L11_H16(1, p1l, p1h); L11_H16(2, p2l, p2h);
            L11_H16(3, p3l, p3h); L11_H16(4, p4l, p4h); L11_H16(5, p5l, p5h); L11_H16(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            out8[r1 + qn8]     = {half4(p0l + p1l),       half4(p0h + p1h)};
            out8[r1 + 3 * qn8] = {half4(u2l + p5l + p6l), half4(u2h + p5h + p6h)};
            out8[r3 + qn8]     = {half4(u3l - p4l),       half4(u3h - p4h)};
            out8[r3 + 3 * qn8] = {half4(u3l + p5l),       half4(u3h + p5h)};
        }
    """,
)

_FLAT_PACK_C_HETERO_F16_TO_BF16 = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_hetero_stacked_f16_to_bf16",
    input_names=["gC00", "gC01", "gC10", "gU3", "gU2M5", "gU2", "cpuO6", "params"],  # [qm, qn8, b_gpu, b_cpu]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1], b_gpu = params[2], b_cpu = params[3];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* gp00 = reinterpret_cast<const device half8_t*>(gC00);
        const device half8_t* gp01 = reinterpret_cast<const device half8_t*>(gC01);
        const device half8_t* gp10 = reinterpret_cast<const device half8_t*>(gC10);
        const device half8_t* gpU3 = reinterpret_cast<const device half8_t*>(gU3);
        const device half8_t* gpUM = reinterpret_cast<const device half8_t*>(gU2M5);
        const device half8_t* gpU2 = reinterpret_cast<const device half8_t*>(gU2);
        const device half8_t* cbase = reinterpret_cast<const device half8_t*>(cpuO6);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        uint blk = qm * qn8, cplane = b_cpu * blk, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint r0 = gy * ld8 + gx, r1 = (gy + qm) * ld8 + gx;
        uint r2 = (gy + 2 * qm) * ld8 + gx, r3 = (gy + 3 * qm) * ld8 + gx;
        #define LD_HBF(GP, PLANE, G) (((G) < b_gpu) ? (GP)[(G) * blk + base_i] : cbase[(PLANE) * cplane + ((G) - b_gpu) * blk + base_i])
        #define RECON_HBF(GP, PLANE, R_TOP, R_BOT, C_OFF) { \
            half8_t h0 = LD_HBF(GP, PLANE, 0), h1 = LD_HBF(GP, PLANE, 1); \
            half8_t h2 = LD_HBF(GP, PLANE, 2), h3 = LD_HBF(GP, PLANE, 3); \
            half8_t h4 = LD_HBF(GP, PLANE, 4), h5 = LD_HBF(GP, PLANE, 5); \
            half8_t h6 = LD_HBF(GP, PLANE, 6); \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            out8[(R_TOP) + (C_OFF)]           = pack_bf16_u4(p0l + float4(h1.lo),       p0h + float4(h1.hi)); \
            out8[(R_TOP) + (C_OFF) + 2 * qn8] = pack_bf16_u4(u2l + p5l + float4(h6.lo), u2h + p5h + float4(h6.hi)); \
            out8[(R_BOT) + (C_OFF)]           = pack_bf16_u4(u3l - float4(h4.lo),       u3h - float4(h4.hi)); \
            out8[(R_BOT) + (C_OFF) + 2 * qn8] = pack_bf16_u4(u3l + p5l,                 u3h + p5h); \
        }
        RECON_HBF(gp00, 0u, r0, r2, 0);
        RECON_HBF(gp01, 1u, r0, r2, qn8);
        RECON_HBF(gp10, 2u, r1, r3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_HBF(G, PL, PH) { \
                half8_t hu3 = LD_HBF(gpU3, 3u, G); \
                half8_t hum = LD_HBF(gpUM, 4u, G); \
                half8_t hu2 = LD_HBF(gpU2, 5u, G); \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_HBF(0, p0l, p0h); L11_HBF(1, p1l, p1h); L11_HBF(2, p2l, p2h);
            L11_HBF(3, p3l, p3h); L11_HBF(4, p4l, p4h); L11_HBF(5, p5l, p5h); L11_HBF(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            out8[r1 + qn8]     = pack_bf16_u4(p0l + p1l,       p0h + p1h);
            out8[r1 + 3 * qn8] = pack_bf16_u4(u2l + p5l + p6l, u2h + p5h + p6h);
            out8[r3 + qn8]     = pack_bf16_u4(u3l - p4l,       u3h - p4h);
            out8[r3 + 3 * qn8] = pack_bf16_u4(u3l + p5l,       u3h + p5h);
        }
    """,
)

_FLAT_PACK_C_HETERO_STITCH_F16 = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_hetero_stitch_f16",
    input_names=["gC00", "gC01", "gC10", "gU3", "gU2M5", "gU2", "cpuO6", "Chead", "params"],  # [qm, qn8, M_real, mask_head, b_gpu, b_cpu]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1], M_real = params[2], mask_head = params[3], b_gpu = params[4], b_cpu = params[5];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* gp00 = reinterpret_cast<const device half8_t*>(gC00);
        const device half8_t* gp01 = reinterpret_cast<const device half8_t*>(gC01);
        const device half8_t* gp10 = reinterpret_cast<const device half8_t*>(gC10);
        const device half8_t* gpU3 = reinterpret_cast<const device half8_t*>(gU3);
        const device half8_t* gpUM = reinterpret_cast<const device half8_t*>(gU2M5);
        const device half8_t* gpU2 = reinterpret_cast<const device half8_t*>(gU2);
        const device half8_t* cbase = reinterpret_cast<const device half8_t*>(cpuO6);
        const device half8_t* pch = reinterpret_cast<const device half8_t*>(Chead);
        device half8_t* out8 = reinterpret_cast<device half8_t*>(C);
        uint blk = qm * qn8, cplane = b_cpu * blk, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        #define LD_HSF(GP, PLANE, G) (((G) < b_gpu) ? (GP)[(G) * blk + base_i] : cbase[(PLANE) * cplane + ((G) - b_gpu) * blk + base_i])
        #define WST_HSF(Y, C_OFF, VAL) { \
            if ((Y) < M_real) { \
                if ((Y) < mask_head) out8[(Y) * ld8 + gx + (C_OFF)] = pch[(Y) * ld8 + gx + (C_OFF)]; \
                else                 out8[(Y) * ld8 + gx + (C_OFF)] = (VAL); \
            } \
        }
        #define RECON_HSF(GP, PLANE, YT, YB, C_OFF) { \
            half8_t h0 = LD_HSF(GP, PLANE, 0), h1 = LD_HSF(GP, PLANE, 1); \
            half8_t h2 = LD_HSF(GP, PLANE, 2), h3 = LD_HSF(GP, PLANE, 3); \
            half8_t h4 = LD_HSF(GP, PLANE, 4), h5 = LD_HSF(GP, PLANE, 5); \
            half8_t h6 = LD_HSF(GP, PLANE, 6); \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            WST_HSF(YT, C_OFF,           half8_t({half4(p0l + float4(h1.lo)),       half4(p0h + float4(h1.hi))})); \
            WST_HSF(YT, (C_OFF) + 2*qn8, half8_t({half4(u2l + p5l + float4(h6.lo)), half4(u2h + p5h + float4(h6.hi))})); \
            WST_HSF(YB, C_OFF,           half8_t({half4(u3l - float4(h4.lo)),       half4(u3h - float4(h4.hi))})); \
            WST_HSF(YB, (C_OFF) + 2*qn8, half8_t({half4(u3l + p5l),                 half4(u3h + p5h)})); \
        }
        RECON_HSF(gp00, 0u, y0, y2, 0);
        RECON_HSF(gp01, 1u, y0, y2, qn8);
        RECON_HSF(gp10, 2u, y1, y3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_HSF(G, PL, PH) { \
                half8_t hu3 = LD_HSF(gpU3, 3u, G); \
                half8_t hum = LD_HSF(gpUM, 4u, G); \
                half8_t hu2 = LD_HSF(gpU2, 5u, G); \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_HSF(0, p0l, p0h); L11_HSF(1, p1l, p1h); L11_HSF(2, p2l, p2h);
            L11_HSF(3, p3l, p3h); L11_HSF(4, p4l, p4h); L11_HSF(5, p5l, p5h); L11_HSF(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            WST_HSF(y1, qn8,     half8_t({half4(p0l + p1l),       half4(p0h + p1h)}));
            WST_HSF(y1, 3 * qn8, half8_t({half4(u2l + p5l + p6l), half4(u2h + p5h + p6h)}));
            WST_HSF(y3, qn8,     half8_t({half4(u3l - p4l),       half4(u3h - p4h)}));
            WST_HSF(y3, 3 * qn8, half8_t({half4(u3l + p5l),       half4(u3h + p5h)}));
        }
    """,
)

_FLAT_PACK_C_HETERO_STITCH_F16_TO_BF16 = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_hetero_stitch_f16_to_bf16",
    input_names=["gC00", "gC01", "gC10", "gU3", "gU2M5", "gU2", "cpuO6", "Chead", "params"],  # [qm, qn8, M_real, mask_head, b_gpu, b_cpu]
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1], M_real = params[2], mask_head = params[3], b_gpu = params[4], b_cpu = params[5];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* gp00 = reinterpret_cast<const device half8_t*>(gC00);
        const device half8_t* gp01 = reinterpret_cast<const device half8_t*>(gC01);
        const device half8_t* gp10 = reinterpret_cast<const device half8_t*>(gC10);
        const device half8_t* gpU3 = reinterpret_cast<const device half8_t*>(gU3);
        const device half8_t* gpUM = reinterpret_cast<const device half8_t*>(gU2M5);
        const device half8_t* gpU2 = reinterpret_cast<const device half8_t*>(gU2);
        const device half8_t* cbase = reinterpret_cast<const device half8_t*>(cpuO6);
        const device uint4* pch = reinterpret_cast<const device uint4*>(Chead);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        uint blk = qm * qn8, cplane = b_cpu * blk, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        #define LD_HSB(GP, PLANE, G) (((G) < b_gpu) ? (GP)[(G) * blk + base_i] : cbase[(PLANE) * cplane + ((G) - b_gpu) * blk + base_i])
        #define WST_HSB(Y, C_OFF, VAL) { \
            if ((Y) < M_real) { \
                if ((Y) < mask_head) out8[(Y) * ld8 + gx + (C_OFF)] = pch[(Y) * ld8 + gx + (C_OFF)]; \
                else                 out8[(Y) * ld8 + gx + (C_OFF)] = (VAL); \
            } \
        }
        #define RECON_HSB(GP, PLANE, YT, YB, C_OFF) { \
            half8_t h0 = LD_HSB(GP, PLANE, 0), h1 = LD_HSB(GP, PLANE, 1); \
            half8_t h2 = LD_HSB(GP, PLANE, 2), h3 = LD_HSB(GP, PLANE, 3); \
            half8_t h4 = LD_HSB(GP, PLANE, 4), h5 = LD_HSB(GP, PLANE, 5); \
            half8_t h6 = LD_HSB(GP, PLANE, 6); \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            WST_HSB(YT, C_OFF,           pack_bf16_u4(p0l + float4(h1.lo),       p0h + float4(h1.hi))); \
            WST_HSB(YT, (C_OFF) + 2*qn8, pack_bf16_u4(u2l + p5l + float4(h6.lo), u2h + p5h + float4(h6.hi))); \
            WST_HSB(YB, C_OFF,           pack_bf16_u4(u3l - float4(h4.lo),       u3h - float4(h4.hi))); \
            WST_HSB(YB, (C_OFF) + 2*qn8, pack_bf16_u4(u3l + p5l,                 u3h + p5h)); \
        }
        RECON_HSB(gp00, 0u, y0, y2, 0);
        RECON_HSB(gp01, 1u, y0, y2, qn8);
        RECON_HSB(gp10, 2u, y1, y3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_HSB(G, PL, PH) { \
                half8_t hu3 = LD_HSB(gpU3, 3u, G); \
                half8_t hum = LD_HSB(gpUM, 4u, G); \
                half8_t hu2 = LD_HSB(gpU2, 5u, G); \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_HSB(0, p0l, p0h); L11_HSB(1, p1l, p1h); L11_HSB(2, p2l, p2h);
            L11_HSB(3, p3l, p3h); L11_HSB(4, p4l, p4h); L11_HSB(5, p5l, p5h); L11_HSB(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            WST_HSB(y1, qn8,     pack_bf16_u4(p0l + p1l,       p0h + p1h));
            WST_HSB(y1, 3 * qn8, pack_bf16_u4(u2l + p5l + p6l, u2h + p5h + p6h));
            WST_HSB(y3, qn8,     pack_bf16_u4(u3l - p4l,       u3h - p4h));
            WST_HSB(y3, 3 * qn8, pack_bf16_u4(u3l + p5l,       u3h + p5h));
        }
    """,
)

_FLAT_PACK_C_HETERO_STITCH_F16_TO_BF16_SCALED = mx.fast.metal_kernel(
    name="dropsw_flat_pack_C_hetero_stitch_f16_to_bf16_scaled",
    input_names=["gC00", "gC01", "gC10", "gU3", "gU2M5", "gU2", "cpuO6", "Chead", "row_scale", "params"],
    output_names=["C"],
    header=_COMMON_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qn8 = params[1], M_real = params[2], mask_head = params[3], b_gpu = params[4], b_cpu = params[5];
        if (gx >= qn8 || gy >= qm) return;
        const device half8_t* gp00 = reinterpret_cast<const device half8_t*>(gC00);
        const device half8_t* gp01 = reinterpret_cast<const device half8_t*>(gC01);
        const device half8_t* gp10 = reinterpret_cast<const device half8_t*>(gC10);
        const device half8_t* gpU3 = reinterpret_cast<const device half8_t*>(gU3);
        const device half8_t* gpUM = reinterpret_cast<const device half8_t*>(gU2M5);
        const device half8_t* gpU2 = reinterpret_cast<const device half8_t*>(gU2);
        const device half8_t* cbase = reinterpret_cast<const device half8_t*>(cpuO6);
        const device uint4* pch = reinterpret_cast<const device uint4*>(Chead);
        device uint4* out8 = reinterpret_cast<device uint4*>(C);
        float sc = row_scale[gy];
        uint blk = qm * qn8, cplane = b_cpu * blk, base_i = gy * qn8 + gx, ld8 = 4 * qn8;
        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        #define LD_HSBS(GP, PLANE, G) (((G) < b_gpu) ? (GP)[(G) * blk + base_i] : cbase[(PLANE) * cplane + ((G) - b_gpu) * blk + base_i])
        #define WST_HSBS(Y, C_OFF, VL, VH) { \
            if ((Y) < M_real) { \
                if ((Y) < mask_head) out8[(Y) * ld8 + gx + (C_OFF)] = pch[(Y) * ld8 + gx + (C_OFF)]; \
                else                 out8[(Y) * ld8 + gx + (C_OFF)] = pack_bf16_u4((VL) * sc, (VH) * sc); \
            } \
        }
        #define RECON_HSBS(GP, PLANE, YT, YB, C_OFF) { \
            half8_t h0 = LD_HSBS(GP, PLANE, 0), h1 = LD_HSBS(GP, PLANE, 1); \
            half8_t h2 = LD_HSBS(GP, PLANE, 2), h3 = LD_HSBS(GP, PLANE, 3); \
            half8_t h4 = LD_HSBS(GP, PLANE, 4), h5 = LD_HSBS(GP, PLANE, 5); \
            half8_t h6 = LD_HSBS(GP, PLANE, 6); \
            float4 p0l = float4(h0.lo), p0h = float4(h0.hi); \
            float4 u2l = p0l + float4(h2.lo), u2h = p0h + float4(h2.hi); \
            float4 u3l = u2l + float4(h3.lo), u3h = u2h + float4(h3.hi); \
            float4 p5l = float4(h5.lo), p5h = float4(h5.hi); \
            WST_HSBS(YT, C_OFF,           p0l + float4(h1.lo),       p0h + float4(h1.hi)); \
            WST_HSBS(YT, (C_OFF) + 2*qn8, u2l + p5l + float4(h6.lo), u2h + p5h + float4(h6.hi)); \
            WST_HSBS(YB, C_OFF,           u3l - float4(h4.lo),       u3h - float4(h4.hi)); \
            WST_HSBS(YB, (C_OFF) + 2*qn8, u3l + p5l,                 u3h + p5h); \
        }
        RECON_HSBS(gp00, 0u, y0, y2, 0);
        RECON_HSBS(gp01, 1u, y0, y2, qn8);
        RECON_HSBS(gp10, 2u, y1, y3, 0);
        {
            float4 p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h, p6l, p6h;
            #define L11_HSBS(G, PL, PH) { \
                half8_t hu3 = LD_HSBS(gpU3, 3u, G); \
                half8_t hum = LD_HSBS(gpUM, 4u, G); \
                half8_t hu2 = LD_HSBS(gpU2, 5u, G); \
                PL = (float4(hu3.lo) - float4(hu2.lo)) + float4(hum.lo); \
                PH = (float4(hu3.hi) - float4(hu2.hi)) + float4(hum.hi); \
            }
            L11_HSBS(0, p0l, p0h); L11_HSBS(1, p1l, p1h); L11_HSBS(2, p2l, p2h);
            L11_HSBS(3, p3l, p3h); L11_HSBS(4, p4l, p4h); L11_HSBS(5, p5l, p5h); L11_HSBS(6, p6l, p6h);
            float4 u2l = p0l + p2l, u2h = p0h + p2h;
            float4 u3l = u2l + p3l, u3h = u2h + p3h;
            WST_HSBS(y1, qn8,     p0l + p1l,       p0h + p1h);
            WST_HSBS(y1, 3 * qn8, u2l + p5l + p6l, u2h + p5h + p6h);
            WST_HSBS(y3, qn8,     u3l - p4l,       u3h - p4h);
            WST_HSBS(y3, 3 * qn8, u3l + p5l,       u3h + p5h);
        }
    """,
)

# 23-buffer (<= 31) Hetero I3 Mega-Fusion:
#   Inputs: 6 gate GPU + 1 gate CPU stacked (6, b_cpu, qm, qk)
#         + 6 up GPU   + 1 up CPU stacked   (6, b_cpu, qm, qk) + 1 params = 15 inputs
#   Outputs: 7 down_A7 + 1 A_head = 8 outputs. Total = 23 <= 31 Metal buffers, ZERO mx.stack copies!
_MEGA_HETERO_HEADER = _MEGA_K2_HEADER + r"""
inline void recon_outer_4_het(
    const device half4* gp, const device half4* cbase, uint plane,
    uint blk, uint cplane, uint b_gpu, uint base_i,
    thread float4& q00, thread float4& q01, thread float4& q10, thread float4& q11
) {
    float4 p[7];
    for (uint g = 0; g < 7; ++g) {
        p[g] = float4((g < b_gpu) ? gp[g * blk + base_i] : cbase[plane * cplane + (g - b_gpu) * blk + base_i]);
    }
    float4 u2 = p[0] + p[2];
    float4 u3 = u2 + p[3];
    q00 = p[0] + p[1];
    q01 = u2 + p[5] + p[6];
    q10 = u3 - p[4];
    q11 = u3 + p[5];
}
inline void recon_outer_c11_het(
    const device half4* gpu3, const device half4* gpum, const device half4* gpu2,
    const device half4* cbase,
    uint blk, uint cplane, uint b_gpu, uint base_i,
    thread float4& q00, thread float4& q01, thread float4& q10, thread float4& q11
) {
    float4 p[7];
    for (uint g = 0; g < 7; ++g) {
        half4 hu3, hum, hu2;
        if (g < b_gpu) {
            uint idx = g * blk + base_i;
            hu3 = gpu3[idx]; hum = gpum[idx]; hu2 = gpu2[idx];
        } else {
            uint cidx = (g - b_gpu) * blk + base_i;
            hu3 = cbase[3u * cplane + cidx];
            hum = cbase[4u * cplane + cidx];
            hu2 = cbase[5u * cplane + cidx];
        }
        p[g] = (float4(hu3) - float4(hu2)) + float4(hum);
    }
    float4 u2 = p[0] + p[2];
    float4 u3 = u2 + p[3];
    q00 = p[0] + p[1];
    q01 = u2 + p[5] + p[6];
    q10 = u3 - p[4];
    q11 = u3 + p[5];
}
"""

_MEGA_PACK_SWIGLU_HETERO_K2 = mx.fast.metal_kernel(
    name="dropsw_mega_pack_swiglu_hetero_k2",
    input_names=[
        "g00", "g01", "g10", "gu3", "gum", "gu2", "gcpu",
        "u00", "u01", "u10", "uu3", "uum", "uu2", "ucpu",
        "params",  # [qm, qk4, M_real, mask_head, head_bf16, b_gpu, b_cpu]
    ],
    output_names=["B_A00", "B_A01", "B_S2", "B_S3", "B_A11", "B_S1", "B_S4", "A_head"],
    header=_MEGA_HETERO_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qm = params[0], qk4 = params[1], M_real = params[2], mask_head = params[3];
        uint head_bf16 = params[4], b_gpu = params[5], b_cpu = params[6];
        if (gx >= qk4 || gy >= qm) return;
        uint blk = qm * qk4, cplane = b_cpu * blk, base_i = gy * qk4 + gx;

        uint y0 = gy, y1 = gy + qm, y2 = gy + 2 * qm, y3 = gy + 3 * qm;
        bool v0 = (y0 >= mask_head && y0 < M_real);
        bool v1 = (y1 >= mask_head && y1 < M_real);
        bool v2 = (y2 >= mask_head && y2 < M_real);
        bool v3 = (y3 >= mask_head && y3 < M_real);
        bool emit_head = (y0 < mask_head);

        const device half4* gcb = reinterpret_cast<const device half4*>(gcpu);
        const device half4* ucb = reinterpret_cast<const device half4*>(ucpu);

        float4 vg00, vg01, vg10, vg11, vu00, vu01, vu10, vu11;
        half4 x[4][4];
        half4 z = half4(0.0h);
        uint ld_h = 4 * qk4;
        device half4* ah_f16 = reinterpret_cast<device half4*>(A_head);
        device uint2* ah_bf16 = reinterpret_cast<device uint2*>(A_head);

        recon_outer_4_het(reinterpret_cast<const device half4*>(g00), gcb, 0u, blk, cplane, b_gpu, base_i, vg00, vg01, vg10, vg11);
        recon_outer_4_het(reinterpret_cast<const device half4*>(u00), ucb, 0u, blk, cplane, b_gpu, base_i, vu00, vu01, vu10, vu11);
        float4 r00 = silu_mul_f4(vg00, vu00), r02 = silu_mul_f4(vg01, vu01);
        if (emit_head) {
            if (head_bf16) { ah_bf16[y0 * ld_h + gx] = pack_bf16_u2(r00); ah_bf16[y0 * ld_h + gx + 2 * qk4] = pack_bf16_u2(r02); }
            else           { ah_f16 [y0 * ld_h + gx] = half4(r00);        ah_f16 [y0 * ld_h + gx + 2 * qk4] = half4(r02); }
        }
        x[0][0] = v0 ? half4(r00) : z;
        x[0][2] = v0 ? half4(r02) : z;
        x[2][0] = v2 ? half4(silu_mul_f4(vg10, vu10)) : z;
        x[2][2] = v2 ? half4(silu_mul_f4(vg11, vu11)) : z;

        recon_outer_4_het(reinterpret_cast<const device half4*>(g01), gcb, 1u, blk, cplane, b_gpu, base_i, vg00, vg01, vg10, vg11);
        recon_outer_4_het(reinterpret_cast<const device half4*>(u01), ucb, 1u, blk, cplane, b_gpu, base_i, vu00, vu01, vu10, vu11);
        float4 r01 = silu_mul_f4(vg00, vu00), r03 = silu_mul_f4(vg01, vu01);
        if (emit_head) {
            if (head_bf16) { ah_bf16[y0 * ld_h + gx + qk4] = pack_bf16_u2(r01); ah_bf16[y0 * ld_h + gx + 3 * qk4] = pack_bf16_u2(r03); }
            else           { ah_f16 [y0 * ld_h + gx + qk4] = half4(r01);        ah_f16 [y0 * ld_h + gx + 3 * qk4] = half4(r03); }
        }
        x[0][1] = v0 ? half4(r01) : z;
        x[0][3] = v0 ? half4(r03) : z;
        x[2][1] = v2 ? half4(silu_mul_f4(vg10, vu10)) : z;
        x[2][3] = v2 ? half4(silu_mul_f4(vg11, vu11)) : z;

        recon_outer_4_het(reinterpret_cast<const device half4*>(g10), gcb, 2u, blk, cplane, b_gpu, base_i, vg00, vg01, vg10, vg11);
        recon_outer_4_het(reinterpret_cast<const device half4*>(u10), ucb, 2u, blk, cplane, b_gpu, base_i, vu00, vu01, vu10, vu11);
        x[1][0] = v1 ? half4(silu_mul_f4(vg00, vu00)) : z;
        x[1][2] = v1 ? half4(silu_mul_f4(vg01, vu01)) : z;
        x[3][0] = v3 ? half4(silu_mul_f4(vg10, vu10)) : z;
        x[3][2] = v3 ? half4(silu_mul_f4(vg11, vu11)) : z;

        recon_outer_c11_het(reinterpret_cast<const device half4*>(gu3), reinterpret_cast<const device half4*>(gum), reinterpret_cast<const device half4*>(gu2), gcb, blk, cplane, b_gpu, base_i, vg00, vg01, vg10, vg11);
        recon_outer_c11_het(reinterpret_cast<const device half4*>(uu3), reinterpret_cast<const device half4*>(uum), reinterpret_cast<const device half4*>(uu2), ucb, blk, cplane, b_gpu, base_i, vu00, vu01, vu10, vu11);
        x[1][1] = v1 ? half4(silu_mul_f4(vg00, vu00)) : z;
        x[1][3] = v1 ? half4(silu_mul_f4(vg01, vu01)) : z;
        x[3][1] = v3 ? half4(silu_mul_f4(vg10, vu10)) : z;
        x[3][3] = v3 ? half4(silu_mul_f4(vg11, vu11)) : z;

        device half4* o0 = reinterpret_cast<device half4*>(B_A00);
        device half4* o1 = reinterpret_cast<device half4*>(B_A01);
        device half4* o2 = reinterpret_cast<device half4*>(B_S2);
        device half4* o3 = reinterpret_cast<device half4*>(B_S3);
        device half4* o4 = reinterpret_cast<device half4*>(B_A11);
        device half4* o5 = reinterpret_cast<device half4*>(B_S1);
        device half4* o6 = reinterpret_cast<device half4*>(B_S4);
        #define EMIT_MGH2(DST, Q00, Q01, Q10, Q11) { \
            float4 s1 = (Q10) + (Q11), s2 = s1 - (Q00), s3 = (Q00) - (Q10), s4 = (Q01) - s2; \
            (DST)[0 * blk + base_i] = half4(Q00); (DST)[1 * blk + base_i] = half4(Q01); \
            (DST)[2 * blk + base_i] = half4(s2);  (DST)[3 * blk + base_i] = half4(s3);  \
            (DST)[4 * blk + base_i] = half4(Q11); (DST)[5 * blk + base_i] = half4(s1);  \
            (DST)[6 * blk + base_i] = half4(s4);  \
        }
        EMIT_MGH2(o0, float4(x[0][0]), float4(x[0][2]), float4(x[2][0]), float4(x[2][2]));
        EMIT_MGH2(o1, float4(x[0][1]), float4(x[0][3]), float4(x[2][1]), float4(x[2][3]));
        EMIT_MGH2(o4, float4(x[1][1]), float4(x[1][3]), float4(x[3][1]), float4(x[3][3]));
        float4 i5_00 = float4(x[1][0]) + float4(x[1][1]), i5_01 = float4(x[1][2]) + float4(x[1][3]);
        float4 i5_10 = float4(x[3][0]) + float4(x[3][1]), i5_11 = float4(x[3][2]) + float4(x[3][3]);
        EMIT_MGH2(o5, i5_00, i5_01, i5_10, i5_11);
        float4 i2_00 = i5_00 - float4(x[0][0]), i2_01 = i5_01 - float4(x[0][2]);
        float4 i2_10 = i5_10 - float4(x[2][0]), i2_11 = i5_11 - float4(x[2][2]);
        EMIT_MGH2(o2, i2_00, i2_01, i2_10, i2_11);
        EMIT_MGH2(o6, float4(x[0][1]) - i2_00, float4(x[0][3]) - i2_01, float4(x[2][1]) - i2_10, float4(x[2][3]) - i2_11);
        EMIT_MGH2(o3, float4(x[0][0]) - float4(x[1][0]), float4(x[0][2]) - float4(x[1][2]), float4(x[2][0]) - float4(x[3][0]), float4(x[2][2]) - float4(x[3][2]));
    """,
)


# ===========================================================================
# 5. Python Dispatch Helpers
# ===========================================================================

class HeteroLeaves:
    """Container holding disjoint GPU (`b_gpu`) and CPU (`b_cpu` stacked) Flat-k=2 leaf results."""
    __slots__ = ("gO6", "cpu_O6", "b_gpu", "b_cpu")

    def __init__(self, gO6, cpu_O6: mx.array, b_gpu: int, b_cpu: int):
        self.gO6 = gO6
        self.cpu_O6 = cpu_O6
        self.b_gpu = b_gpu
        self.b_cpu = b_cpu


def _flat_leaves_7xb7(A7, W7):
    A00, A01, S2, S3, A11, S1, S4 = A7
    W00, W01, T2, T3, T4, T1, W11 = W7
    M1   = mx.matmul(A00, W00.swapaxes(-1, -2))
    C00  = mx.addmm(M1,   A01, W01.swapaxes(-1, -2))
    U2   = mx.addmm(M1,   S2,  T2.swapaxes(-1, -2))
    U3   = mx.addmm(U2,   S3,  T3.swapaxes(-1, -2))
    C10  = mx.addmm(U3,   A11, T4.swapaxes(-1, -2), alpha=-1.0, beta=1.0)
    U2M5 = mx.addmm(U2,   S1,  T1.swapaxes(-1, -2))
    C01  = mx.addmm(U2M5, S4,  W11.swapaxes(-1, -2))
    return (C00, C01, C10, U3, U2M5, U2)


def _flat_leaves_7xb7_hetero(
    A7,
    W7,
    b_cpu: int = 2,
    n_threads: Optional[int] = None,
    extra_gpu_eval=None,
) -> HeteroLeaves:
    """
    Disjoint Flat-k=2 Leaf-Split (P1): run `b_gpu = 7 - b_cpu` inner batches on GPU via
    `mx.async_eval` concurrently with `b_cpu` inner batches on CPU AMX/SME via L2-tiled BNNS.
    Zero duplicate weight DRAM reads, zero CPU Q4 dequantization, zero concat copy.
    """
    from .coexec import run_cpu_flat_leaves_stacked

    b_gpu = 7 - b_cpu
    _, qm, _ = A7[0].shape
    _, qn, _ = W7[0].shape
    cpu_O6 = mx.zeros((6, b_cpu, qm, qn), dtype=mx.float16)
    mx.eval(A7, W7, cpu_O6)

    gA = [x[:b_gpu] for x in A7]
    gW = [x[:b_gpu] for x in W7]
    gO6 = _flat_leaves_7xb7(gA, gW)
    if extra_gpu_eval is not None:
        mx.async_eval(gO6, extra_gpu_eval)
    else:
        mx.async_eval(gO6)

    run_cpu_flat_leaves_stacked(A7, W7, cpu_O6, b_gpu=b_gpu, b_cpu=b_cpu, n_threads=n_threads)
    return HeteroLeaves(gO6, cpu_O6, b_gpu, b_cpu)


def precompute_flat_A(A: mx.array, mask_head: int = 0, zero_sync_bf16_guard: bool = False):
    """
    Compute the 7 FP16 `(7, padM/4, K/4)` Flat k=2 left-operand tensors from FP16 or BF16 `A`.
    When `zero_sync_bf16_guard=True` on BF16 input, returns `(A7, row_scale)` where `row_scale`
    is a float32 `(qm,)` exact power-of-2 overflow shift (1.0f on normal rows, zero GPU->CPU sync).
    """
    M, K = A.shape
    dt = A.dtype
    padM = ((M + 255) // 256) * 256
    qm, qk = padM // 4, K // 4
    qk4 = qk // 4
    if dt == mx.bfloat16 and zero_sync_bf16_guard:
        pR = mx.array([qm, K // 4, M, mask_head], dtype=mx.uint32)
        row_scale = _ROW_GROUP_OVERFLOW_SCALE_BF16(
            inputs=[A, pR],
            grid=(256, qm, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(qm,)],
            output_dtypes=[mx.float32],
        )[0]
        pA = mx.array([qm, qk4, K // 4, M, mask_head], dtype=mx.uint32)
        A7 = _FLAT_A_MASK_BF16_TO_F16_SCALED(
            inputs=[A, row_scale, pA],
            grid=(qk4, qm, 1),
            threadgroup=(min(64, qk4), min(4, qm), 1),
            output_shapes=[(7, qm, qk)] * 7,
            output_dtypes=[mx.float16] * 7,
        )
        return A7, row_scale
    if mask_head == 0 and padM == M:
        pA = mx.array([qm, qk4, K // 4, 0], dtype=mx.uint32)
        kA = _FLAT_A_F16 if dt == mx.float16 else _FLAT_A_BF16_TO_F16
    else:
        pA = mx.array([qm, qk4, K // 4, M, mask_head], dtype=mx.uint32)
        kA = _FLAT_A_MASK_F16 if dt == mx.float16 else _FLAT_A_MASK_BF16_TO_F16
    return kA(
        inputs=[A, pA],
        grid=(qk4, qm, 1),
        threadgroup=(min(64, qk4), min(4, qm), 1),
        output_shapes=[(7, qm, qk)] * 7,
        output_dtypes=[mx.float16] * 7,
    )


def precompute_flat_WT_dense(W: mx.array):
    """Compute the 7 FP16 `(7, N/4, K/4)` Flat k=2 weight tensors from FP16 or BF16 `W (N, K)`."""
    N, K = W.shape
    qn, qk = N // 4, K // 4
    qk4 = qk // 4
    pW = mx.array([qn, qk4, K // 4, 0], dtype=mx.uint32)
    kW = _FLAT_WT_F16 if W.dtype == mx.float16 else _FLAT_WT_BF16_TO_F16
    return kW(
        inputs=[W, pW],
        grid=(qk4, qn, 1),
        threadgroup=(min(64, qk4), min(4, qn), 1),
        output_shapes=[(7, qn, qk)] * 7,
        output_dtypes=[mx.float16] * 7,
    )


def precompute_flat_WT_quantized(
    wq: mx.array,
    sc: mx.array,
    bi: mx.array,
    N: int,
    K: int,
    bits: int,
    group_size: int = 64,
):
    """Dequantize affine Q4/Q8 weights directly into 7 FP16 `(7, N/4, K/4)` Flat k=2 weight tensors."""
    qn, qk = N // 4, K // 4
    qk8 = qk // 8
    ldG = K // group_size
    g_shift = int(math.log2(group_size // 8))
    is_bf16 = 1 if sc.dtype == mx.bfloat16 else 0
    pW = mx.array([qn, qk8, ldG, g_shift, is_bf16], dtype=mx.uint32)
    kW = _DEQ_FLAT_WT_Q4_F16 if bits == 4 else _DEQ_FLAT_WT_Q8_F16
    return kW(
        inputs=[wq, sc, bi, pW],
        grid=(qk8, qn, 1),
        threadgroup=(min(32, qk8), min(8, qn), 1),
        output_shapes=[(7, qn, qk)] * 7,
        output_dtypes=[mx.float16] * 7,
    )


def pack_flat_C(
    leaves6,
    M: int,
    N: int,
    out_dtype,
    mask_head: int = 0,
    C_head: Optional[mx.array] = None,
    row_scale: Optional[mx.array] = None,
) -> mx.array:
    """Reconstruct `(M, N)` output from GPU-only or `HeteroLeaves` Flat k=2 leaf tensors."""
    padM = ((M + 255) // 256) * 256
    qm, qn8 = padM // 4, (N // 4) // 8

    if isinstance(leaves6, HeteroLeaves):
        gO6 = leaves6.gO6
        cpu_O6 = leaves6.cpu_O6
        b_gpu, b_cpu = leaves6.b_gpu, leaves6.b_cpu
        if row_scale is not None and out_dtype == mx.bfloat16:
            if C_head is None:
                C_head = mx.zeros((1, N), dtype=out_dtype)
            pC = mx.array([qm, qn8, M, mask_head, b_gpu, b_cpu], dtype=mx.uint32)
            return _FLAT_PACK_C_HETERO_STITCH_F16_TO_BF16_SCALED(
                inputs=[*gO6, cpu_O6, C_head, row_scale, pC],
                grid=(qn8, qm, 1),
                threadgroup=(min(32, qn8), min(8, qm), 1),
                output_shapes=[(M, N)],
                output_dtypes=[out_dtype],
            )[0]
        if mask_head == 0 and padM == M:
            pC = mx.array([qm, qn8, b_gpu, b_cpu], dtype=mx.uint32)
            kC = _FLAT_PACK_C_HETERO_F16 if out_dtype == mx.float16 else _FLAT_PACK_C_HETERO_F16_TO_BF16
            return kC(
                inputs=[*gO6, cpu_O6, pC],
                grid=(qn8, qm, 1),
                threadgroup=(min(32, qn8), min(8, qm), 1),
                output_shapes=[(M, N)],
                output_dtypes=[out_dtype],
            )[0]
        if C_head is None:
            C_head = mx.zeros((1, N), dtype=out_dtype)
        pC = mx.array([qm, qn8, M, mask_head, b_gpu, b_cpu], dtype=mx.uint32)
        kC = _FLAT_PACK_C_HETERO_STITCH_F16 if out_dtype == mx.float16 else _FLAT_PACK_C_HETERO_STITCH_F16_TO_BF16
        return kC(
            inputs=[*gO6, cpu_O6, C_head, pC],
            grid=(qn8, qm, 1),
            threadgroup=(min(32, qn8), min(8, qm), 1),
            output_shapes=[(M, N)],
            output_dtypes=[out_dtype],
        )[0]

    C00, C01, C10, U3, U2M5, U2 = leaves6
    if row_scale is not None and out_dtype == mx.bfloat16:
        if C_head is None:
            C_head = mx.zeros((1, N), dtype=out_dtype)
        pC = mx.array([qm, qn8, M, mask_head], dtype=mx.uint32)
        return _FLAT_PACK_C_STITCH_F16_TO_BF16_SCALED(
            inputs=[C00, C01, C10, U3, U2M5, U2, C_head, row_scale, pC],
            grid=(qn8, qm, 1),
            threadgroup=(min(32, qn8), min(8, qm), 1),
            output_shapes=[(M, N)],
            output_dtypes=[out_dtype],
        )[0]
    if mask_head == 0 and padM == M:
        pC = mx.array([qm, qn8], dtype=mx.uint32)
        kC = _FLAT_PACK_C_F16 if out_dtype == mx.float16 else _FLAT_PACK_C_F16_TO_BF16
        return kC(
            inputs=[C00, C01, C10, U3, U2M5, U2, pC],
            grid=(qn8, qm, 1),
            threadgroup=(min(32, qn8), min(8, qm), 1),
            output_shapes=[(M, N)],
            output_dtypes=[out_dtype],
        )[0]
    if C_head is None:
        C_head = mx.zeros((1, N), dtype=out_dtype)
    pC = mx.array([qm, qn8, M, mask_head], dtype=mx.uint32)
    kC = _FLAT_PACK_C_STITCH_F16 if out_dtype == mx.float16 else _FLAT_PACK_C_STITCH_F16_TO_BF16
    return kC(
        inputs=[C00, C01, C10, U3, U2M5, U2, C_head, pC],
        grid=(qn8, qm, 1),
        threadgroup=(min(32, qn8), min(8, qm), 1),
        output_shapes=[(M, N)],
        output_dtypes=[out_dtype],
    )[0]


def mega_fuse_swiglu_flat_k2(
    gate_leaves6,
    up_leaves6,
    M: int,
    K: int,
    mask_head: int,
    head_dtype,
):
    """
    I3 k=2 Mega-fusion: reconstruct gate & up from their GPU-only or `HeteroLeaves` leaf tensors,
    compute `SiLU(gate) * up`, and emit `(down_A7, A_head)` directly with zero `(M, d_ff)`
    intermediate writes. Automatically uses the 23-buffer zero-copy hetero kernel when inputs
    are `HeteroLeaves`.
    """
    padM = ((M + 255) // 256) * 256
    qm, qk = padM // 4, K // 4
    qk4 = qk // 4
    h_rows = max(1, mask_head)
    head_bf16 = 1 if head_dtype == mx.bfloat16 else 0

    if isinstance(gate_leaves6, HeteroLeaves) and isinstance(up_leaves6, HeteroLeaves):
        assert gate_leaves6.b_gpu == up_leaves6.b_gpu and gate_leaves6.b_cpu == up_leaves6.b_cpu
        params = mx.array(
            [qm, qk4, M, mask_head, head_bf16, gate_leaves6.b_gpu, gate_leaves6.b_cpu],
            dtype=mx.uint32,
        )
        outs = _MEGA_PACK_SWIGLU_HETERO_K2(
            inputs=[*gate_leaves6.gO6, gate_leaves6.cpu_O6, *up_leaves6.gO6, up_leaves6.cpu_O6, params],
            grid=(qk4, qm, 1),
            threadgroup=(min(64, qk4), min(4, qm), 1),
            output_shapes=[(7, qm, qk)] * 7 + [(h_rows, K)],
            output_dtypes=[mx.float16] * 7 + [head_dtype],
        )
        A7 = outs[:7]
        A_head = outs[7] if mask_head > 0 else None
        return A7, A_head

    params = mx.array([qm, qk4, M, mask_head, head_bf16], dtype=mx.uint32)
    outs = _MEGA_PACK_SWIGLU_FLAT_K2(
        inputs=[*gate_leaves6, *up_leaves6, params],
        grid=(qk4, qm, 1),
        threadgroup=(min(64, qk4), min(4, qm), 1),
        output_shapes=[(7, qm, qk)] * 7 + [(h_rows, K)],
        output_dtypes=[mx.float16] * 7 + [head_dtype],
    )
    A7 = outs[:7]
    A_head = outs[7] if mask_head > 0 else None
    return A7, A_head


def check_bf16_fp16_safe(A: mx.array, mask_head: int = 0, limit: float = 16384.0) -> bool:
    """
    Verify unmasked BF16 activations are well below FP16 overflow limit (`65504 / 4 = 16384`).
    Kept for backwards compatibility; the production path uses zero-sync in-kernel pow2 row-group
    overflow shifting (`zero_sync_bf16_guard=True`).
    """
    A_chk = A[mask_head:] if mask_head > 0 else A
    mx_val = mx.max(mx.abs(A_chk))
    mx.eval(mx_val)
    return float(mx_val.item()) < limit


def sw_flat_k2_dense(
    A: Optional[mx.array],
    W: mx.array,
    mask_head: int = 0,
    preA7=None,
    preW7=None,
    A_head: Optional[mx.array] = None,
    M_override: Optional[int] = None,
    out_dtype=None,
    return_leaves: bool = False,
    zero_sync_bf16_guard: bool = False,
    coexec_cpu_batches: int = 0,
    coexec_threads: Optional[int] = None,
):
    """Flat one-pass k=2 `7xBatch7` dense matmul `A @ W.T` (FP16 or transient-FP16 BF16)."""
    if A is not None:
        M, K = A.shape
        dt = A.dtype if out_dtype is None else out_dtype
    else:
        assert preA7 is not None and M_override is not None and out_dtype is not None
        M = M_override
        K = preA7[0].shape[2] * 4
        dt = out_dtype
    N = W.shape[0]

    row_scale = None
    if preA7 is not None:
        A7 = preA7
    elif dt == mx.bfloat16 and zero_sync_bf16_guard:
        A7, row_scale = precompute_flat_A(A, mask_head=mask_head, zero_sync_bf16_guard=True)
    else:
        A7 = precompute_flat_A(A, mask_head=mask_head)
    W7 = preW7 if preW7 is not None else precompute_flat_WT_dense(W)

    C_head = None
    if mask_head > 0 and not return_leaves:
        h_in = A_head if A_head is not None else A[:mask_head, :]
        C_head = mx.matmul(h_in, W.T)

    if 1 <= coexec_cpu_batches <= 6:
        from .coexec import coexec_available
        if coexec_available():
            leaves6 = _flat_leaves_7xb7_hetero(
                A7, W7, b_cpu=coexec_cpu_batches, n_threads=coexec_threads, extra_gpu_eval=C_head,
            )
        else:
            leaves6 = _flat_leaves_7xb7(A7, W7)
    else:
        leaves6 = _flat_leaves_7xb7(A7, W7)

    if return_leaves:
        return leaves6
    return pack_flat_C(leaves6, M, N, dt, mask_head=mask_head, C_head=C_head, row_scale=row_scale)


def sw_flat_k2_quantized(
    A: Optional[mx.array],
    wq: mx.array,
    sc: mx.array,
    bi: mx.array,
    N: int,
    K: int,
    bits: int,
    group_size: int = 64,
    mask_head: int = 0,
    preA7=None,
    preW7=None,
    A_head: Optional[mx.array] = None,
    M_override: Optional[int] = None,
    out_dtype=None,
    return_leaves: bool = False,
    zero_sync_bf16_guard: bool = False,
    coexec_cpu_batches: int = 0,
    coexec_threads: Optional[int] = None,
):
    """Flat one-pass k=2 `7xBatch7` quantized matmul (Q4/Q8 affine, FP16 or transient-FP16 BF16)."""
    if A is not None:
        M = A.shape[0]
        dt = A.dtype if out_dtype is None else out_dtype
    else:
        assert preA7 is not None and M_override is not None and out_dtype is not None
        M = M_override
        dt = out_dtype

    row_scale = None
    if preA7 is not None:
        A7 = preA7
    elif dt == mx.bfloat16 and zero_sync_bf16_guard:
        A7, row_scale = precompute_flat_A(A, mask_head=mask_head, zero_sync_bf16_guard=True)
    else:
        A7 = precompute_flat_A(A, mask_head=mask_head)
    W7 = preW7 if preW7 is not None else precompute_flat_WT_quantized(wq, sc, bi, N, K, bits, group_size=group_size)

    C_head = None
    if mask_head > 0 and not return_leaves:
        h_in = A_head if A_head is not None else A[:mask_head, :]
        C_head = mx.quantized_matmul(
            h_in, wq, sc, bi, transpose=True, group_size=group_size, bits=bits,
        )

    if 1 <= coexec_cpu_batches <= 6:
        from .coexec import coexec_available
        if coexec_available():
            leaves6 = _flat_leaves_7xb7_hetero(
                A7, W7, b_cpu=coexec_cpu_batches, n_threads=coexec_threads, extra_gpu_eval=C_head,
            )
        else:
            leaves6 = _flat_leaves_7xb7(A7, W7)
    else:
        leaves6 = _flat_leaves_7xb7(A7, W7)

    if return_leaves:
        return leaves6
    return pack_flat_C(leaves6, M, N, dt, mask_head=mask_head, C_head=C_head, row_scale=row_scale)
