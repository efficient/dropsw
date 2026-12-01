"""
DropSW: Drop-in Strassen-Winograd matrix multiplication for MLX & `mlx-lm` on Apple Silicon.

Accelerates LLM prefill (FP16, BF16, FP32, and 4-bit/8-bit quantized models) with 0% permanent
weight RAM overhead and automatic fallback to native MLX kernels during decode.
"""

from __future__ import annotations

from typing import Optional

import mlx.nn as nn

from .linear import (
    SWConfig,
    SWLinear,
    fuse_model_qkv_gate_up,
    patch_model_sw,
    precompute_A,
    pure_sw_linear_k1,
    sw_down_from_gate_up,
    sw_linear_matmul,
    sw_pure_mlx_nt_k1,
)
from .moe import (
    sw_hybrid_7xB7_k2_f16,
    sw_moe_3d_zerocopy,
    sw_moe_matmul,
)
from .quantized import (
    SWQuantizedLinear,
    call_dequant_fused_WT,
    patch_quantized_model_sw,
    sw_quantized_matmul,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SWConfig",
    "SWLinear",
    "SWQuantizedLinear",
    "patch_model",
    "patch_model_sw",
    "patch_quantized_model_sw",
    "sw_linear_matmul",
    "pure_sw_linear_k1",
    "sw_pure_mlx_nt_k1",
    "sw_quantized_matmul",
    "sw_moe_matmul",
    "sw_moe_3d_zerocopy",
    "sw_hybrid_7xB7_k2_f16",
    "sw_down_from_gate_up",
    "precompute_A",
    "call_dequant_fused_WT",
    "fuse_model_qkv_gate_up",
]


def patch_model(model: nn.Module, cfg: Optional[SWConfig] = None) -> int:
    """
    In-place drop-in replacement of both `nn.Linear` and `nn.QuantizedLinear`
    modules in an MLX / `mlx-lm` model with Strassen-Winograd (`SWLinear` /
    `SWQuantizedLinear`) layers.

    Returns the total number of replaced linear layers.
    """
    if cfg is None:
        cfg = SWConfig()
    n_dense = patch_model_sw(model, cfg)
    n_quant = patch_quantized_model_sw(model, cfg)
    return n_dense + n_quant
