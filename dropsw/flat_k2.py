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
    input_names=["wq", "sc", "bi", "params"],  # [qn, qk8, n_gq, g_shift, is_bf16]
    output_names=["B_W00", "B_W01", "B_T2", "B_T3", "B_T4", "B_T1", "B_W11"],
    header=_FLAT_DEQUANT_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qn = params[0], qk8 = params[1], n_gq = params[2], g_shift = params[3], is_bf16 = params[4];
        if (gx >= qk8 || gy >= qn) return;
        uint ldW = 4 * qk8, ldG = 4 * n_gq, g0 = gx >> g_shift;
        const device half* sc_h = reinterpret_cast<const device half*>(sc);
        const device half* bi_h = reinterpret_cast<const device half*>(bi);
        const device ushort* sc_u = reinterpret_cast<const device ushort*>(sc);
        const device ushort* bi_u = reinterpret_cast<const device ushort*>(bi);
        half8_t x[4][4];
        for (uint rr = 0; rr < 4; ++rr) {
            uint gr = (gy + rr * qn) * ldG;
            uint rw = (gy + rr * qn) * ldW + gx;
            for (uint cc = 0; cc < 4; ++cc) {
                uint gi = gr + g0 + cc * n_gq;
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
    input_names=["wq", "sc", "bi", "params"],  # [qn, qk8, n_gq, g_shift, is_bf16]
    output_names=["B_W00", "B_W01", "B_T2", "B_T3", "B_T4", "B_T1", "B_W11"],
    header=_FLAT_DEQUANT_HEADER,
    source=r"""
        uint gx = thread_position_in_grid.x;
        uint gy = thread_position_in_grid.y;
        uint qn = params[0], qk8 = params[1], n_gq = params[2], g_shift = params[3], is_bf16 = params[4];
        if (gx >= qk8 || gy >= qn) return;
        uint ldW = 4 * qk8, ldG = 4 * n_gq, g0 = gx >> g_shift;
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
                uint gi = gr + g0 + cc * n_gq;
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
# 5. Python Dispatch Helpers
# ===========================================================================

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


def precompute_flat_A(A: mx.array, mask_head: int = 0):
    """Compute the 7 FP16 `(7, padM/4, K/4)` Flat k=2 left-operand tensors from FP16 or BF16 `A`."""
    M, K = A.shape
    dt = A.dtype
    padM = ((M + 255) // 256) * 256
    qm, qk = padM // 4, K // 4
    qk4 = qk // 4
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
    n_gq = qk // group_size
    g_shift = int(math.log2(group_size // 8))
    is_bf16 = 1 if sc.dtype == mx.bfloat16 else 0
    pW = mx.array([qn, qk8, n_gq, g_shift, is_bf16], dtype=mx.uint32)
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
) -> mx.array:
    """Reconstruct `(M, N)` output from the 6 `(7, padM/4, N/4)` Flat k=2 leaf tensors."""
    C00, C01, C10, U3, U2M5, U2 = leaves6
    padM = ((M + 255) // 256) * 256
    qm, qn8 = padM // 4, (N // 4) // 8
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
    I3 k=2 Mega-fusion: reconstruct gate & up from their 6 `(7, qm, qk)` leaf tensors,
    compute `SiLU(gate) * up`, and emit `(down_A7, A_head)` directly with zero `(M, d_ff)`
    intermediate writes.
    """
    padM = ((M + 255) // 256) * 256
    qm, qk = padM // 4, K // 4
    qk4 = qk // 4
    h_rows = max(1, mask_head)
    head_bf16 = 1 if head_dtype == mx.bfloat16 else 0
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
    Called when `bf16_fp16_guard=True` on non-normalized inputs (e.g., `down_proj` or standalone calls).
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

    A7 = preA7 if preA7 is not None else precompute_flat_A(A, mask_head=mask_head)
    W7 = preW7 if preW7 is not None else precompute_flat_WT_dense(W)
    leaves6 = _flat_leaves_7xb7(A7, W7)
    if return_leaves:
        return leaves6

    C_head = None
    if mask_head > 0:
        h_in = A_head if A_head is not None else A[:mask_head, :]
        C_head = mx.matmul(h_in, W.T)
    return pack_flat_C(leaves6, M, N, dt, mask_head=mask_head, C_head=C_head)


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
):
    """Flat one-pass k=2 `7xBatch7` quantized matmul (Q4/Q8 affine, FP16 or transient-FP16 BF16)."""
    if A is not None:
        M = A.shape[0]
        dt = A.dtype if out_dtype is None else out_dtype
    else:
        assert preA7 is not None and M_override is not None and out_dtype is not None
        M = M_override
        dt = out_dtype

    A7 = preA7 if preA7 is not None else precompute_flat_A(A, mask_head=mask_head)
    W7 = preW7 if preW7 is not None else precompute_flat_WT_quantized(wq, sc, bi, N, K, bits, group_size=group_size)
    leaves6 = _flat_leaves_7xb7(A7, W7)
    if return_leaves:
        return leaves6

    C_head = None
    if mask_head > 0:
        h_in = A_head if A_head is not None else A[:mask_head, :]
        C_head = mx.quantized_matmul(
            h_in, wq, sc, bi, transpose=True, group_size=group_size, bits=bits,
        )
    return pack_flat_C(leaves6, M, N, dt, mask_head=mask_head, C_head=C_head)
