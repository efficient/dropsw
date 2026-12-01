"""
Self-contained accuracy, outlier-peeling, and microbenchmark verification for DropSW
(no model download needed).

Usage:
    python examples/verify.py
"""

from __future__ import annotations

import math
import time

import mlx.core as mx
import mlx.nn as nn
import dropsw


def rel_err(a: mx.array, b: mx.array) -> float:
    da = a.astype(mx.float32) - b.astype(mx.float32)
    denom = mx.sqrt(mx.sum(b.astype(mx.float32) ** 2))
    return float((mx.sqrt(mx.sum(da * da)) / denom).item())


def row_rel_err(a: mx.array, b: mx.array, row: int) -> float:
    da = a[row].astype(mx.float32) - b[row].astype(mx.float32)
    denom = mx.sqrt(mx.sum(b[row].astype(mx.float32) ** 2))
    return float((mx.sqrt(mx.sum(da * da)) / denom).item())


def bench(fn, reps: int = 5):
    out = fn()
    mx.eval(out)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / reps, out


def verify_outlier_and_batch_peeling() -> None:
    print("\nVerifying generalized <bos> / massive-activation peeling...")
    M, K, N = 4096, 4096, 4096
    mx.random.seed(7)
    A = (mx.random.normal((M, K)) * 0.25).astype(mx.float16)
    W = (mx.random.normal((N, K)) / math.sqrt(K)).astype(mx.float16)

    # Inject 478x massive activations on ragged prompt-start / delimiter rows
    outlier_rows = [0, 1370, 2910]
    A_list = A * 1.0
    spike = mx.full((1, K), 478.0, dtype=mx.float16)
    parts = []
    prev = 0
    for r in outlier_rows:
        if r > prev:
            parts.append(A_list[prev:r])
        parts.append(spike)
        prev = r + 1
    if prev < M:
        parts.append(A_list[prev:])
    A_spiked = mx.concatenate(parts, axis=0)
    mx.eval(A_spiked, W)

    ref = mx.matmul(A_spiked.astype(mx.float32), W.astype(mx.float32).T).astype(mx.float16)
    out_unpeeled = dropsw.sw_linear_matmul(A_spiked, W, depth=2, peel_head=0)
    out_explicit = dropsw.sw_linear_matmul(A_spiked, W, depth=2, peel_rows=outlier_rows)
    out_dynamic = dropsw.sw_linear_matmul(A_spiked, W, depth=2, outlier_threshold=32.0)
    mx.eval(ref, out_unpeeled, out_explicit, out_dynamic)

    # Partner of row 1370 in a 4096 k=2 split (quarter=1024) includes row 1370 - 1024 = 346
    partner = 346
    err_unpeeled = row_rel_err(out_unpeeled, ref, partner)
    err_explicit = row_rel_err(out_explicit, ref, partner)
    err_dynamic = row_rel_err(out_dynamic, ref, partner)
    print(
        f"  Ragged outliers {outlier_rows} partner-row rel_err: "
        f"unpeeled={err_unpeeled:.2e} -> peel_rows={err_explicit:.2e}, outlier_threshold={err_dynamic:.2e}"
    )
    assert err_explicit < 5e-3 and err_dynamic < 5e-3, "Outlier peeling failed to protect partner row!"
    assert err_unpeeled > 10.0 * err_explicit, "Expected unpeeled outlier contamination on partner row!"

    # Verify multi-prompt batch handling & cache.offset > 0 hook via SWLinear
    cfg = dropsw.SWConfig()
    assert cfg.resolve_peel("mlp.down_proj", (4, 2048, K), depth=2) == (0, None), "4x2048 should self-pair"
    assert cfg.resolve_peel("mlp.down_proj", (3, 2048, K), depth=2) == (0, [0, 2048, 4096]), "3x2048 should peel all 3 <bos> rows"

    class DummyCache:
        def __init__(self, offset: int):
            self.offset = offset

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = nn.Linear(K, N, bias=False)

        def __call__(self, x, cache=None):
            return self.down_proj(x)

    dm = DummyModel()
    dm.set_dtype(mx.float16)
    dropsw.patch_model(dm, cfg)
    x_chunk = mx.random.normal((1, 2048, K)).astype(mx.float16)
    mx.eval(dm.parameters(), x_chunk)
    y_c0 = dm(x_chunk, cache=[DummyCache(offset=0)])
    y_c1 = dm(x_chunk, cache=[DummyCache(offset=2048)])
    mx.eval(y_c0, y_c1)
    assert y_c0.shape == (1, 2048, N) and y_c1.shape == (1, 2048, N)
    print("  Batch self-pairing (4x2048), multi-row peel (3x2048), and cache.offset>0 checks passed.")


def main() -> None:
    M, K, N = 4096, 4096, 4096
    print(f"Verifying DropSW on Apple Silicon (M={M}, K={K}, N={N})...")

    for name, dt, depth in [("FP16 (k=2)", mx.float16, 2), ("BF16 (k=1)", mx.bfloat16, 1)]:
        mx.random.seed(0)
        A = mx.random.normal((M, K)).astype(dt)
        W = (mx.random.normal((N, K)) / math.sqrt(K)).astype(dt)
        mx.eval(A, W)

        t_ref, ref = bench(lambda: mx.matmul(A, W.T))
        t_sw, out = bench(lambda: dropsw.sw_linear_matmul(A, W, depth=depth, peel_head=1))
        err = rel_err(out, ref)
        print(f"  Dense {name:<10} | native={t_ref:6.2f} ms | dropsw={t_sw:6.2f} ms ({t_ref/t_sw:.3f}x) | rel_err={err:.2e}")

    mx.random.seed(0)
    A16 = mx.random.normal((M, K)).astype(mx.float16)
    W16 = (mx.random.normal((N, K)) / math.sqrt(K)).astype(mx.float16)
    mx.eval(A16, W16)
    t_ref16, ref16 = bench(lambda: mx.matmul(A16, W16.T))
    t_pure, out_pure = bench(lambda: dropsw.pure_sw_linear_k1(A16, W16, peel_head=1))
    print(f"  pureMLX FP16 k=1 | native={t_ref16:6.2f} ms | dropsw={t_pure:6.2f} ms ({t_ref16/t_pure:.3f}x) | rel_err={rel_err(out_pure, ref16):.2e}")

    for bits in (4, 8):
        mx.random.seed(0)
        A = mx.random.normal((M, K)).astype(mx.float16)
        W = (mx.random.normal((N, K)) / math.sqrt(K)).astype(mx.float16)
        wq, sc, bi = mx.quantize(W, group_size=64, bits=bits)
        mx.eval(A, wq, sc, bi)

        t_ref, ref = bench(lambda: mx.quantized_matmul(A, wq, sc, bi, transpose=True, group_size=64, bits=bits))
        t_sw, out = bench(lambda: dropsw.sw_quantized_matmul(A, wq, sc, bi, N, K, bits=bits, depth=2, group_size=64, peel_head=1))
        err = rel_err(out, ref)
        print(f"  Q{bits} FP16 (k=2)   | qmm   ={t_ref:6.2f} ms | dropsw={t_sw:6.2f} ms ({t_ref/t_sw:.3f}x) | rel_err={err:.2e}")

    # Coarse 3D batched GEMM check + fine-grained MoE fallback check
    B, m3, k3, n3 = 4, 2048, 2048, 2048
    A3 = mx.random.normal((B, m3, k3)).astype(mx.float16)
    W3 = (mx.random.normal((B, n3, k3)) / math.sqrt(k3)).astype(mx.float16)
    mx.eval(A3, W3)
    t_ref, ref3 = bench(lambda: mx.matmul(A3, W3.swapaxes(-1, -2)))
    t_sw, out3 = bench(lambda: dropsw.sw_moe_matmul(A3, W3))
    print(f"  3D  4x2048^3 FP16| native={t_ref:6.2f} ms | dropsw={t_sw:6.2f} ms ({t_ref/t_sw:.3f}x) | rel_err={rel_err(out3, ref3):.2e}")

    # Hybrid 7xBatch7 k=2 check (MLP Down S=2048)
    Ah = mx.random.normal((2048, 14336)).astype(mx.float16)
    Wh = (mx.random.normal((4096, 14336)) / math.sqrt(14336)).astype(mx.float16)
    mx.eval(Ah, Wh)
    t_rh, refh = bench(lambda: mx.matmul(Ah, Wh.T))
    t_hh, outh = bench(lambda: dropsw.sw_hybrid_7xB7_k2_f16(Ah, Wh))
    print(f"  Hyb7xB7 2048x14K | native={t_rh:6.2f} ms | dropsw={t_hh:6.2f} ms ({t_rh/t_hh:.3f}x) | rel_err={rel_err(outh, refh):.2e}")

    verify_outlier_and_batch_peeling()


if __name__ == "__main__":
    main()
