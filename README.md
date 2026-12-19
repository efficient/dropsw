# DropSW

Drop-in **Strassen–Winograd** matrix multiplication for [MLX](https://github.com/ml-explore/mlx) and [`mlx-lm`](https://github.com/ml-explore/mlx-lm) on Apple Silicon.

This is the code release corresponding to the paper [Strassen-Winograd Matrix Multiplies and Apple Silicon: Two Fast Things That Go Fast Together](https://arxiv.org/abs/2612.03052)

DropSW accelerates LLM prefill (time-to-first-token) for dense **FP16**, **BF16**, **FP32**, and **4-bit / 8-bit affine group-quantized** models (`group_size` 32 or 64) with no increase in weight RAM and only modest (1/2GB) increase in scratch buffer
size during compute, and automatically falls back to native MLX kernels during single-token decode (`M = 1`), short prompts, and fine-grained sparse MoE expert calls.

Please use with appropriate caution: This code was primarily AI generated and has only been
tested on two machines by the author. It is being released primarily to verify reseach results and
to serve as a reference for integrating into real LLM serving.

This work was supported by the Carnegie Mellon University [Parallel Data Lab](https://pdl.cmu.edu/).
If you find it valuable, please [support our research](https://www.pdl.cmu.edu/giving.shtml).

## Installation

```bash
pip install -e .
# or directly from a git checkout:
pip install .
```

Requires macOS on Apple Silicon (M1–M4 series) and `mlx >= 0.30.0` (tested on `mlx == 0.32.5`, `mlx-lm == 0.32.2`). For patching LLM models, install `mlx-lm`.

## Quick Start (`mlx-lm`)

Patch any loaded `mlx-lm` model in place with one call, and pass `prefill_step_size=4096` (or `8192`) when generating from long prompts:

```python
import mlx_lm
import dropsw

model, tokenizer = mlx_lm.load("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit")
n_patched = dropsw.patch_model(model)
print(f"Patched {n_patched} linear layers with DropSW")

# Raise prefill_step_size from mlx-lm's 2048 default to 4096 (or 8192)
# to unlock k=2 Strassen-Winograd and M >= 4096 input fusions:
response = mlx_lm.generate(
    model,
    tokenizer,
    prompt="...",
    max_tokens=128,
    prefill_step_size=4096,
)
```

> **Note on prefill chunk size:** Many local serving frontends split prompts into smaller microbatches during prefill (`512` tokens in older configurations, or `2048` tokens in `mlx-lm`'s default `prefill_step_size`). A `512`-token step stays below DropSW's crossover thresholds (`M >= 768` quantized, `M >= 1536` dense), while `2048` caps FP16 recursion at `k = 1` (`M < 3840`). Setting `prefill_step_size=4096` (or `8192`) enables full `k = 2` and input-fusion speedups on unified-memory Apple Silicon.

See [examples/quickstart_mlx_lm.py](examples/quickstart_mlx_lm.py) for a runnable CLI benchmark, and [examples/verify.py](examples/verify.py) for a self-contained accuracy, outlier-peeling, and microbenchmark suite.

## Configuration

`dropsw.patch_model(model, cfg)` accepts an `SWConfig` object. Defaults are chosen to preserve model perplexity and avoid decode regressions:

```python
from dropsw import SWConfig, patch_model

cfg = SWConfig(
    enabled=True,                     # Toggle on/off live without re-patching
    backend="metal",                  # "metal" (128-bit Metal kernels) or "pure" (zero custom shaders)
    max_depth_fp16=2,                 # Strassen-Winograd depth for FP16 (k=2 at M>=2048 via Flat 7xBatch7)
    max_depth_bf16=1,                 # Pure-BF16 cap; BF16 uses k=2 via transient FP16 when enabled
    min_M=1536,                       # Dense FP16/BF16/FP32 crossover threshold
    min_M_quantized=768,              # Q4/Q8 quantized crossover threshold
    min_M_k2=2048,                    # Flat 7xBatch7 k=2 threshold (M >= 2048, min(K, N) >= 4096)
    flat_k2=True,                     # One-pass <4,4,4;49> Flat 7xBatch7 transforms at k=2
    bf16_transient_fp16=True,         # Execute BF16 k=2 in transient FP16 (faster + lower error)
    bf16_fp16_guard="down_only",      # Absmax overflow guard ("none" | "down_only" | "non_norm" | "all")
    zero_mask_peel=True,              # Zero-row masking & padding in Flat k=2 instead of 256-row peeling
    mega_fuse_swiglu=True,            # PackC(gate)+PackC(up)->SwiGLU->FlatA(down) mega-fusion (auto-gated on M3/M4+)
    peel_head=1,                      # Mask/peel row 0 (<bos>) to native GEMM/QMM to avoid outlier contamination
    peel_head_mode="down_only",       # Apply outlier handling on down_proj layers
    skip_peel_on_cache_offset=True,   # Skip head peel when cache.offset > 0 (prefix cache / chunks 2..C)
    peel_rows=None,                   # Optional list of sequence-start row indices for ragged batching
    outlier_threshold=None,           # Optional dynamic SIMD row_absmax multiple (e.g. 32.0) for non-row-0 sinks
    shared_A=True,                    # Share FusedA / FlatA transform across sibling gate_proj & up_proj
    fuse_swiglu_A=True,               # Fuse SiLU(gate)*up -> down_proj FusedA (M >= 4096, k=1/rec)
    fuse_rmsnorm_A=True,              # Fuse RMSNorm -> FusedA on standard Llama blocks (M >= 4096, k=1/rec)
)
patch_model(model, cfg)

# Optional balanced prefill planner (avoids ragged sub-crossover tails):
cache = dropsw.prefill(model, prompt_tokens, max_chunk=4096)
```

### Standalone Matrix Multiply & Utility APIs

You can also call the operators directly without patching a model:

- `dropsw.sw_linear_matmul(A, W, depth=None, peel_head=0, peel_rows=None, outlier_threshold=None)` — computes `A @ W.T` for 2D `FP16`/`BF16`/`FP32` tensors (`depth=None` auto-selects `k` using `Flat 7×Batch7` at `k = 2`).
- `dropsw.sw_flat_k2_dense(A, W, mask_head=0)` / `dropsw.sw_flat_k2_quantized(...)` — one-pass `<4,4,4;49>` `Flat 7×Batch7` `k = 2` matmuls for FP16 and transient-FP16 BF16.
- `dropsw.pure_sw_linear_k1(A, W, peel_head=0)` — shader-free `k = 1` Strassen–Winograd reference implementation using `@mx.compile` and `mx.addmm`.
- `dropsw.sw_quantized_matmul(A, wq, scales, biases, N, K, bits, depth=None, group_size=64, peel_head=0, ...)` — fused `dequant_fused_WT` + Strassen–Winograd for 4-bit/8-bit affine quantized weights.
- `dropsw.prefill(model, tokens, cache=None, max_chunk=4096)` / `dropsw.plan_prefill_chunks(...)` — balanced chunk prefill planner compatible with `mlx_lm.generate(..., prompt_cache=cache)`.
- `dropsw.calibrate_device()` / `dropsw.make_calibrated_config()` — ~150 ms per-chip GPU throughput/bandwidth calibration.
- `dropsw.sw_coexec_matmul(A, W, cpu_frac=0.1875)` — optional zero-copy CPU-SME/AMX (`Accelerate` `BNNSMatMul`) + GPU `Flat 7×Batch7` co-execution for dense FP16/BF16 GEMMs (set `VECLIB_MAXIMUM_THREADS=1`).
- `dropsw.sw_moe_matmul(A, W, min_M=1536, min_KN=2048)` — 3D in-place 6th-leaf-fused batched matmul `(B, M, K) @ (B, N, K).swapaxes(-1, -2)` for coarse 3D batched GEMMs (auto-falls back to native `mx.matmul` on fine-grained sparse MoEs).
- `dropsw.sw_hybrid_7xB7_k2_f16(A, W, peel_head=0)` — Hybrid `7 × Batch7` `k = 2` FP16 schedule (outer in-place `k = 1` + inner 3D `Batch7` GEMMs).

## End-to-End Prefill Speedups (`mlx-lm`, Apple M4 Pro)

Measured on Apple M4 Pro (20-core GPU, 64 GB, MLX 0.32.5, `mlx-lm` 0.32.2; speedup = $t_{\text{native}} / t_{\text{DropSW}}$, higher is better; zero decode regression and `0%` permanent weight RAM overhead):

| Model & Precision | `S = 2048` | `S = 4096` | `S = 5000` (ragged) | `S = 8192` | `S = 16384` | WikiText-2 ΔPPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5 30B Q4 (BF16 act.)** | 1.15× | **1.29×** (`1.31×`*) | **1.26×** | **1.26×** (`1.30×`*) | **1.25×** | `+0.0053` |
| **Llama-3.1-8B Q4 (BF16 act.)** | **1.21×** | **1.27×** | **1.23×** | **1.27×** | — | `+0.0031` |
| **Llama-3.1-8B Dense BF16** | 1.11× | **1.13×** | **1.13×** | **1.15×** | — | `-0.0004` |
| **Llama-3.1-8B Q4 (FP16 act.)** | 1.15× | **1.25×** | — | **1.24×** | — | `-0.0004` |
| **Llama-3.1-8B Q8 (FP16 act.)** | 1.17× | **1.23×** | — | **1.25×** | — | `-0.0001` |
| **Llama-3.1-8B Dense FP16** | 1.06× | **1.10×** | — | **1.12×** | — | `+0.0002` |

*\*Muse Glimmer 1.5 speedups vs `mlx-lm` default `prefill_step_size=2048` (`1.31×` vs `step=4096`).*

## How It Works

1. **In-place transpose-aware quadrant transforms:** Keeps `nn.Linear` weights in native `(N, K)` row-major layout (`NT`), reads the three unmodified quadrants in place via 2D strided offsets (avoiding hidden slice copies at `k = 2`), and computes Winograd's four linear combinations in 128-bit vectorized Metal kernels (`half8` for FP16, bit-packed RNE `uint4` for BF16, `float4` for FP32).
2. **6th-leaf `addmm` epilogue fusion:** Folds 6 of the 7 output additions into MLX `steel` `mx.addmm` epilogues and computes `C11 = (U3 - U2) + U2M5` inside `PackC`.
3. **Fused quantized dequantization (`dequant_fused_WT`):** Reads packed Q4/Q8 weights (`group_size` 32 or 64) once, unpacks and forms Winograd's weight combinations in FP32 registers, and executes all $7^k$ leaf GEMMs at full dense `steel` speed without storing dequantized weights permanently.
4. **Generalized `<bos>` & massive-activation peeling (`PackCStitch`):** Peels row 0 (or arbitrary sequence-start / SIMD `row_absmax` outlier rows) plus tile-alignment remainder rows into a single native GEMM/QMM call, skips head peeling automatically when `cache.offset > 0` (prefix caching and continuation chunks), and preserves `<bos>` self-pairing on aligned power-of-two multi-prompt batches.

## License

MIT License — see [LICENSE](LICENSE).
