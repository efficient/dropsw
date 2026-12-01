"""
Minimal example showing how to speed up an mlx-lm model's prefill with DropSW.

Usage:
    python examples/quickstart_mlx_lm.py \
        --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
        --prompt-len 4096 \
        --prefill-step-size 4096
"""

from __future__ import annotations

import argparse
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

import dropsw


def _run_backbone(model, ids: mx.array, cache):
    if hasattr(model, "model"):
        h = model.model(ids, cache=cache)
        return model.lm_head(h[:, -1:, :]) if hasattr(model, "lm_head") else h[:, -1:, :]
    return model(ids, cache=cache)[:, -1:, :]


def time_prefill(model, prompt_ids: mx.array, step_size: int) -> float:
    cache = make_prompt_cache(model)
    total = prompt_ids.shape[1]
    t0 = time.perf_counter()
    pos = 0
    while pos < total - step_size:
        chunk = prompt_ids[:, pos : pos + step_size]
        _ = _run_backbone(model, chunk, cache=cache)
        mx.eval(*[c.state for c in cache])
        pos += step_size
    logits = _run_backbone(model, prompt_ids[:, pos:], cache=cache)
    mx.eval(logits, *[c.state for c in cache])
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="DropSW mlx-lm prefill quickstart")
    parser.add_argument("--model", type=str, required=True, help="Hugging Face repo or local path for mlx-lm")
    parser.add_argument("--prompt-len", type=int, default=4096, help="Synthetic prompt length to benchmark")
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=4096,
        help="Prefill chunk size (default 4096; mlx-lm defaults to 2048, which caps FP16 at k=1)",
    )
    parser.add_argument("--reps", type=int, default=3, help="Timed repetitions")
    args = parser.parse_args()

    print(f"Loading {args.model}...")
    model, tokenizer = load(args.model)

    cfg = dropsw.SWConfig()
    n_patched = dropsw.patch_model(model, cfg)
    print(f"Patched {n_patched} linear layers with DropSW.")

    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    prompt = mx.array([[bos] + [100] * (args.prompt_len - 1)], dtype=mx.int32)

    # Native baseline (DropSW disabled live)
    cfg.enabled = False
    _ = time_prefill(model, prompt, args.prefill_step_size)  # warmup
    t_native = sorted(time_prefill(model, prompt, args.prefill_step_size) for _ in range(args.reps))[args.reps // 2]

    # DropSW enabled
    cfg.enabled = True
    _ = time_prefill(model, prompt, args.prefill_step_size)  # warmup
    t_sw = sorted(time_prefill(model, prompt, args.prefill_step_size) for _ in range(args.reps))[args.reps // 2]

    print(f"Prompt length     : {args.prompt_len} tokens (prefill_step_size={args.prefill_step_size})")
    print(f"Native MLX        : {t_native:7.1f} ms ({args.prompt_len * 1000.0 / t_native:6.1f} tok/s)")
    print(f"DropSW            : {t_sw:7.1f} ms ({args.prompt_len * 1000.0 / t_sw:6.1f} tok/s)")
    print(f"Speedup           : {t_native / t_sw:.3f}x")


if __name__ == "__main__":
    main()
