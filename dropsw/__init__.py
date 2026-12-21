"""
DropSW: Drop-in Strassen-Winograd matrix multiplication for MLX & `mlx-lm` on Apple Silicon.

Accelerates LLM prefill (FP16, BF16, FP32, and 4-bit/8-bit quantized models) with 0% permanent
weight RAM overhead and automatic fallback to native MLX kernels during decode.
"""

from __future__ import annotations

from typing import Optional

import mlx.nn as nn

from .attention import (
    banded_sdpa,
    make_banded_sdpa,
    patch_attention_sw,
)
from .calibration import (
    calibrate_device,
    gpu_architecture,
    gpu_generation,
    make_calibrated_config,
    pcore_count,
    probe_nt_cliff,
)
from .coexec import (
    run_cpu_flat_leaves_stacked,
    sw_coexec_matmul,
)
from .flat_k2 import (
    HeteroLeaves,
    mega_fuse_swiglu_flat_k2,
    precompute_flat_A,
    precompute_flat_WT_dense,
    precompute_flat_WT_quantized,
    sw_flat_k2_dense,
    sw_flat_k2_quantized,
)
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
from .lookup_decode import (
    NgramLookupIndex,
    can_rollback_cache,
    generate,
    lookup_generate_step,
    rollback_cache,
    stream_generate,
)
from .moe import (
    sw_hybrid_7xB7_k2_f16,
    sw_moe_3d_zerocopy,
    sw_moe_matmul,
)
from .prefill import (
    plan_prefill_chunks,
    prefill,
)
from .quantized import (
    SWQuantizedLinear,
    call_dequant_fused_WT,
    patch_quantized_model_sw,
    sw_quantized_matmul,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "SWConfig",
    "SWLinear",
    "SWQuantizedLinear",
    "patch_model",
    "patch_model_sw",
    "patch_quantized_model_sw",
    "patch_attention_sw",
    "banded_sdpa",
    "make_banded_sdpa",
    "prefill",
    "plan_prefill_chunks",
    "NgramLookupIndex",
    "can_rollback_cache",
    "rollback_cache",
    "lookup_generate_step",
    "stream_generate",
    "generate",
    "calibrate_device",
    "make_calibrated_config",
    "gpu_architecture",
    "gpu_generation",
    "pcore_count",
    "probe_nt_cliff",
    "sw_linear_matmul",
    "sw_flat_k2_dense",
    "sw_flat_k2_quantized",
    "HeteroLeaves",
    "run_cpu_flat_leaves_stacked",
    "sw_coexec_matmul",
    "pure_sw_linear_k1",
    "sw_pure_mlx_nt_k1",
    "sw_quantized_matmul",
    "sw_moe_matmul",
    "sw_moe_3d_zerocopy",
    "sw_hybrid_7xB7_k2_f16",
    "sw_down_from_gate_up",
    "mega_fuse_swiglu_flat_k2",
    "precompute_A",
    "precompute_flat_A",
    "precompute_flat_WT_dense",
    "precompute_flat_WT_quantized",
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
    patch_attention_sw(model, cfg)
    return n_dense + n_quant
