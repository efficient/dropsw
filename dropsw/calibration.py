"""
Per-chip Apple Silicon architecture detection and quick install/runtime calibration (I2).
"""

from __future__ import annotations

import ctypes
import os
import re
import time
from functools import lru_cache
from typing import Optional

import mlx.core as mx


@lru_cache(maxsize=1)
def pcore_count() -> int:
    """Return the number of Apple Silicon performance CPU cores (hw.perflevel0.physicalcpu)."""
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        val = ctypes.c_int(0)
        sz = ctypes.c_size_t(ctypes.sizeof(val))
        rc = libc.sysctlbyname(
            b"hw.perflevel0.physicalcpu",
            ctypes.byref(val),
            ctypes.byref(sz),
            None,
            0,
        )
        if rc == 0 and val.value > 0:
            return int(val.value)
    except Exception:
        pass
    return max(4, (os.cpu_count() or 8) - 2)


@lru_cache(maxsize=1)
def gpu_architecture() -> str:
    """Return MLX Metal architecture string (e.g. 'applegpu_g13s', 'applegpu_g16s')."""
    try:
        info = mx.device_info()
        return str(info.get("architecture", "")).lower()
    except Exception:
        return ""


@lru_cache(maxsize=1)
def gpu_generation() -> int:
    """
    Parse Apple GPU family generation number from architecture string:
      - 13: M1 family (Apple7)
      - 14: M2 family (Apple8)
      - 15: M3 family (Apple9)
      - 16: M4 family (Apple9+)
      - 17+: M5+
    Returns 0 if unknown.
    """
    arch = gpu_architecture()
    m = re.search(r"_g(\d+)", arch)
    return int(m.group(1)) if m else 0


def supports_mega_fuse_k2() -> bool:
    """
    The 19-buffer k=2 Flat7xB7 PackC+SwiGLU+FlatA mega-fusion saves ~5.8 ms/layer (2.24x)
    on M4 Pro (g16), but spills registers (0.83x) on M1 Pro (g13). Enable on g15+ (M3/M4+).
    """
    gen = gpu_generation()
    return gen >= 15


@lru_cache(maxsize=2)
def probe_nt_cliff(dtype=mx.float16) -> bool:
    """
    Runtime microprobe (~15 ms, cached) testing whether unsplit large-K `NT` (`A @ W.T`)
    exhibits a throughput cliff severe enough that transient `copyT + NN` (`A @ contiguous(W.T)`)
    is faster on this GPU (e.g., Apple7 / M1 at K >= 8192).
    """
    try:
        m, k, n = 1024, 12288, 4096
        a = mx.random.normal((m, k), dtype=dtype)
        w = mx.random.normal((n, k), dtype=dtype)
        mx.eval(a, w)
        # Warmup both paths
        mx.eval(mx.matmul(a, w.T))
        mx.eval(mx.matmul(a, mx.contiguous(w.T)))

        t_nt = []
        t_nn = []
        for _ in range(3):
            s = time.perf_counter()
            mx.eval(mx.matmul(a, w.T))
            t_nt.append(time.perf_counter() - s)
            s = time.perf_counter()
            mx.eval(mx.matmul(a, mx.contiguous(w.T)))
            t_nn.append(time.perf_counter() - s)
        t_nt.sort()
        t_nn.sort()
        return t_nn[1] < 0.93 * t_nt[1]
    except Exception:
        return gpu_generation() == 13


def has_m1_nt_cliff() -> bool:
    """Return True if runtime probing detects an unsplit large-K NT cliff on this GPU."""
    return probe_nt_cliff(mx.float16)


@lru_cache(maxsize=4)
def calibrate_device(dtype=mx.float16) -> dict:
    """
    Run a ~150 ms microbenchmark to measure effective FP16 GEMM throughput F (GF/s),
    effective elementwise memory bandwidth B_eff (GB/s), ridge point R = F / B_eff,
    and derived crossover recommendations.
    """
    t0 = time.perf_counter()

    a_g = mx.random.normal((2048, 2048), dtype=dtype)
    w_g = mx.random.normal((2048, 2048), dtype=dtype)
    mx.eval(a_g, w_g)
    # Warmup + median of 5 chained 4x 2048^3 GEMMs
    for _ in range(2):
        mx.eval([mx.matmul(a_g, w_g.T) for _ in range(4)])
    g_times = []
    for _ in range(5):
        s = time.perf_counter()
        mx.eval([mx.matmul(a_g, w_g.T) for _ in range(4)])
        g_times.append(time.perf_counter() - s)
    g_times.sort()
    t_gemm = g_times[len(g_times) // 2]
    f_gflops = (4.0 * 2.0 * (2048**3)) / t_gemm / 1e9

    b_arr = mx.random.normal((4096, 8192), dtype=dtype)
    mx.eval(b_arr)
    for _ in range(2):
        mx.eval(b_arr + b_arr)
    b_times = []
    for _ in range(5):
        s = time.perf_counter()
        mx.eval(b_arr + b_arr)
        b_times.append(time.perf_counter() - s)
    b_times.sort()
    t_bw = b_times[len(b_times) // 2]
    elem_bytes = 4 if dtype == mx.float32 else 2
    b_gbs = (2.0 * 4096 * 8192 * elem_bytes) / t_bw / 1e9

    ridge = f_gflops / max(b_gbs, 1.0)
    # Theoretical harmonic-mean crossover H* ~ 1.0 * 26 * b * R; clamp to safe practical bounds
    h_star = 26.0 * elem_bytes * ridge
    min_m = max(1024, min(3072, int(round(h_star / 256.0)) * 256))
    min_m_k2 = max(1536, min(4096, int(round((h_star * 1.25) / 256.0)) * 256))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    info = mx.device_info()
    return {
        "device_name": info.get("device_name", "unknown"),
        "architecture": gpu_architecture(),
        "generation": gpu_generation(),
        "F_gflops": f_gflops,
        "B_eff_gbs": b_gbs,
        "ridge_flops_per_byte": ridge,
        "recommended_min_M": min_m,
        "recommended_min_M_k2": min_m_k2,
        "supports_mega_fuse_k2": supports_mega_fuse_k2(),
        "has_m1_nt_cliff": has_m1_nt_cliff(),
        "calibration_ms": elapsed_ms,
    }


def make_calibrated_config(dtype=mx.float16, **overrides):
    """Build an `SWConfig` calibrated for the current Apple Silicon GPU."""
    from .linear import SWConfig

    cal = calibrate_device(dtype=dtype)
    kwargs = {
        "min_M": cal["recommended_min_M"],
        "min_M_k2": cal["recommended_min_M_k2"],
    }
    kwargs.update(overrides)
    return SWConfig(**kwargs)
