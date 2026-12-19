"""
Optional CPU-SME/AMX + GPU Co-Execution for Dense FP16/BF16 GEMMs on Apple Silicon (R2).

Splits rows `M = M_gpu + M_cpu` across MLX GPU (`sw_flat_k2_dense` via `mx.async_eval`) and
multi-threaded Apple Accelerate `BNNSMatMul` using zero-copy `memoryview` pointers into MLX
unified memory. Lazily compiles a tiny shared library into `~/.cache/dropsw/` on first use.

Important: For maximum CPU SME/AMX throughput, set `VECLIB_MAXIMUM_THREADS=1` in the process
environment so Accelerate's internal thread pool does not oversubscribe P-cores.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Optional

import mlx.core as mx

from .flat_k2 import sw_flat_k2_dense

_BNNS_CPP_SRC = r"""
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

extern "C" {
void dropsw_bnns_gemm_nt_mt(
    int M, int N, int K,
    const void* A, int lda,
    const void* W, int ldw,
    void* C, int ldc,
    int is_bf16,
    int n_threads
) {
    BNNSDataType dt = is_bf16 ? BNNSDataTypeBFloat16 : BNNSDataTypeFloat16;
    const size_t elem_sz = 2;
    auto run_slice = [&](int r0, int mr) {
        const uint8_t* Ap = reinterpret_cast<const uint8_t*>(A) + (size_t)r0 * lda * elem_sz;
        uint8_t* Cp = reinterpret_cast<uint8_t*>(C) + (size_t)r0 * ldc * elem_sz;
        BNNSNDArrayDescriptor dA = {
            .flags = (BNNSNDArrayFlags)0,
            .layout = BNNSDataLayoutRowMajorMatrix,
            .size = {(size_t)K, (size_t)mr, 0, 0, 0, 0, 0, 0},
            .stride = {1, (size_t)lda, 0, 0, 0, 0, 0, 0},
            .data = const_cast<uint8_t*>(Ap),
            .data_type = dt,
        };
        BNNSNDArrayDescriptor dW = {
            .flags = (BNNSNDArrayFlags)0,
            .layout = BNNSDataLayoutRowMajorMatrix,
            .size = {(size_t)K, (size_t)N, 0, 0, 0, 0, 0, 0},
            .stride = {1, (size_t)ldw, 0, 0, 0, 0, 0, 0},
            .data = const_cast<void*>(W),
            .data_type = dt,
        };
        BNNSNDArrayDescriptor dC = {
            .flags = (BNNSNDArrayFlags)0,
            .layout = BNNSDataLayoutRowMajorMatrix,
            .size = {(size_t)N, (size_t)mr, 0, 0, 0, 0, 0, 0},
            .stride = {1, (size_t)ldc, 0, 0, 0, 0, 0, 0},
            .data = Cp,
            .data_type = dt,
        };
        BNNSMatMul(false, true, 1.0f, &dA, &dW, &dC, nullptr, nullptr);
    };
    if (n_threads <= 1) {
        run_slice(0, M);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    int rows_per = (M + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int r0 = t * rows_per;
        int r1 = std::min(M, r0 + rows_per);
        if (r0 >= r1) break;
        threads.emplace_back(run_slice, r0, r1 - r0);
    }
    for (auto& th : threads) th.join();
}
}
"""

_CACHED_LIB = None


def _get_bnns_lib():
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    cache_dir = Path.home() / ".cache" / "dropsw"
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(_BNNS_CPP_SRC.encode()).hexdigest()[:12]
    dylib = cache_dir / f"libdropsw_bnns_{h}.dylib"
    if not dylib.exists():
        cpp = cache_dir / f"dropsw_bnns_{h}.cpp"
        cpp.write_text(_BNNS_CPP_SRC)
        cmd = [
            "clang++", "-O3", "-mcpu=native", "-std=c++20",
            "-shared", "-fPIC", "-pthread", "-Wno-deprecated-declarations",
            str(cpp), "-framework", "Accelerate", "-o", str(dylib),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(dylib))
    lib.dropsw_bnns_gemm_nt_mt.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.dropsw_bnns_gemm_nt_mt.restype = None
    _CACHED_LIB = lib
    return lib


def _mlx_ptr(arr: mx.array):
    mv = memoryview(arr)
    raw = mv.cast("B")
    buf = (ctypes.c_ubyte * len(raw)).from_buffer(raw)
    return ctypes.addressof(buf), (mv, raw, buf)


def sw_coexec_matmul(
    A: mx.array,
    W: mx.array,
    cpu_frac: float = 0.1875,
    n_threads: Optional[int] = None,
    use_flat_k2_gpu: bool = True,
) -> mx.array:
    """
    Compute dense `A @ W.T` (FP16 or BF16) by splitting rows across GPU (DropSW Flat k=2)
    and CPU (Accelerate SME/AMX `BNNSMatMul`) concurrently over unified memory.

    Falls back to GPU-only when `M < 2048` or `min(K, N) < 2048`.
    """
    M, K = A.shape
    N = W.shape[0]
    dt = A.dtype
    if dt not in (mx.float16, mx.bfloat16) or W.dtype != dt or M < 2048 or min(K, N) < 2048:
        return mx.matmul(A, W.T)

    M_cpu = int(round(M * cpu_frac / 256)) * 256
    M_gpu = M - M_cpu
    if M_cpu <= 0 or M_gpu < 1024:
        return sw_flat_k2_dense(A, W) if (use_flat_k2_gpu and K % 32 == 0 and N % 32 == 0) else mx.matmul(A, W.T)

    if n_threads is None:
        n_threads = max(4, (os.cpu_count() or 8) - 4)

    # Ensure inputs and CPU output buffer are materialized & contiguous for zero-copy pointer access
    A_c = mx.contiguous(A)
    W_c = mx.contiguous(W)
    C_cpu = mx.zeros((M_cpu, N), dtype=dt)
    mx.eval(A_c, W_c, C_cpu)

    pA, _rA = _mlx_ptr(A_c)
    pW, _rW = _mlx_ptr(W_c)
    pC, _rC = _mlx_ptr(C_cpu)
    pA_cpu = pA + M_gpu * K * 2

    if use_flat_k2_gpu and (K % 32 == 0) and (N % 32 == 0):
        out_gpu = sw_flat_k2_dense(A_c[:M_gpu], W_c)
    else:
        out_gpu = mx.matmul(A_c[:M_gpu], W_c.T)
    mx.async_eval(out_gpu)

    lib = _get_bnns_lib()
    lib.dropsw_bnns_gemm_nt_mt(
        M_cpu, N, K, pA_cpu, K, pW, K, pC, N, 1 if dt == mx.bfloat16 else 0, n_threads,
    )
    out = mx.concatenate([out_gpu, C_cpu], axis=0)
    mx.eval(out)
    return out
