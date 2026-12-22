"""
Heterogeneous CPU AMX/SME + GPU Co-Execution for Apple Silicon (P1 / R2).

Implements **Disjoint Flat-k=2 Leaf-Split** (GPU `7 - b_cpu` inner batches + CPU AMX/SME `b_cpu`
inner batches via L2-tiled `Accelerate` `BNNSMatMul` over unified memory):
  - Works identically for Dense (FP16/BF16) and Quantized (Q4/Q8/MXFP4) Flat-k=2 GEMMs with
    0% permanent extra weight RAM, zero duplicate weight DRAM reads, and zero CPU dequantization.
  - Writes CPU's 6 intermediate leaf tensors directly into a single stacked `(6, b_cpu, qm, qn)`
    FP16 MLX buffer (zero concat copy, fits 23 <= 31 Metal buffers inside I3 SwiGLU mega-fusion).
  - Automatically queries Apple Silicon performance core count (`hw.perflevel0.physicalcpu`) and
    sets `VECLIB_MAXIMUM_THREADS=1` before loading Accelerate so BNNS does not oversubscribe P-cores.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Optional

import mlx.core as mx

from .calibration import pcore_count

_BNNS_CPP_SRC = r"""
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

using f16 = _Float16;

namespace {

class ThreadPool {
public:
    explicit ThreadPool(int n) : nthreads_(n), stop_(false), gen_(0), active_(0) {
        workers_.reserve(n);
        for (int t = 0; t < n; ++t) {
            workers_.emplace_back([this, t]() {
                uint64_t my_gen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_work_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                    if (stop_) return;
                    my_gen = gen_;
                    auto fn = fn_;
                    lk.unlock();
                    fn(t);
                    if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk2(mu_);
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            cv_work_.notify_all();
        }
        for (auto& w : workers_) w.join();
    }
    int size() const { return nthreads_; }
    void run(const std::function<void(int)>& fn) {
        if (nthreads_ <= 1) { fn(0); return; }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = fn;
            active_.store(nthreads_, std::memory_order_relaxed);
            ++gen_;
        }
        cv_work_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return active_.load(std::memory_order_acquire) == 0; });
    }
private:
    int nthreads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_, cv_done_;
    std::function<void(int)> fn_;
    bool stop_;
    uint64_t gen_;
    std::atomic<int> active_;
};

std::mutex g_pool_mu;
std::unique_ptr<ThreadPool> g_pool;
std::mutex g_scratch_mu;
std::vector<f16> g_p7_scratch;

ThreadPool& get_pool(int n_threads) {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    if (!g_pool || g_pool->size() != n_threads) {
        g_pool = std::make_unique<ThreadPool>(n_threads);
    }
    return *g_pool;
}

inline void bnns_gemm_nt_f16(
    int M, int N, int K,
    const f16* A, int lda,
    const f16* W, int ldw,
    f16* C, int ldc
) {
    BNNSNDArrayDescriptor dA = {
        .flags = (BNNSNDArrayFlags)0,
        .layout = BNNSDataLayoutRowMajorMatrix,
        .size = {(size_t)K, (size_t)M, 0, 0, 0, 0, 0, 0},
        .stride = {1, (size_t)lda, 0, 0, 0, 0, 0, 0},
        .data = const_cast<f16*>(A),
        .data_type = BNNSDataTypeFloat16,
    };
    BNNSNDArrayDescriptor dW = {
        .flags = (BNNSNDArrayFlags)0,
        .layout = BNNSDataLayoutRowMajorMatrix,
        .size = {(size_t)K, (size_t)N, 0, 0, 0, 0, 0, 0},
        .stride = {1, (size_t)ldw, 0, 0, 0, 0, 0, 0},
        .data = const_cast<f16*>(W),
        .data_type = BNNSDataTypeFloat16,
    };
    BNNSNDArrayDescriptor dC = {
        .flags = (BNNSNDArrayFlags)0,
        .layout = BNNSDataLayoutRowMajorMatrix,
        .size = {(size_t)N, (size_t)M, 0, 0, 0, 0, 0, 0},
        .stride = {1, (size_t)ldc, 0, 0, 0, 0, 0, 0},
        .data = C,
        .data_type = BNNSDataTypeFloat16,
    };
    BNNSMatMul(false, true, 1.0f, &dA, &dW, &dC, nullptr, nullptr);
}

} // namespace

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
    auto& pool = get_pool(n_threads);
    pool.run([&](int t) {
        int rows_per = (M + n_threads - 1) / n_threads;
        int r0 = t * rows_per;
        int r1 = std::min(M, r0 + rows_per);
        if (r0 >= r1) return;
        int mr = r1 - r0;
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
    });
}

// Compute `b_cpu` disjoint inner batches of Flat-k=2 Winograd leaves on CPU AMX/SME,
// writing the 6 outer combinations (C00, C01, C10, U3, U2M5, U2) into one contiguous
// stacked buffer `O6_stacked` of shape `(6, b_cpu, qm, qn)` FP16.
void dropsw_cpu_flat_leaves_stacked_f16(
    int b_cpu, int qm, int qn, int qk,
    const void* const A7_ptrs[7],
    const void* const W7_ptrs[7],
    void* O6_stacked,
    int n_threads
) {
    auto& pool = get_pool(n_threads);
    const size_t a_stride = (size_t)qm * qk;
    const size_t w_stride = (size_t)qn * qk;
    const size_t o_stride = (size_t)qm * qn;
    const size_t o_plane  = (size_t)b_cpu * o_stride;

    std::lock_guard<std::mutex> scratch_lk(g_scratch_mu);
    const size_t need = (size_t)b_cpu * 7 * o_stride;
    if (g_p7_scratch.size() < need) {
        g_p7_scratch.resize(need);
    }
    f16* P7 = g_p7_scratch.data();

    // L2-friendly tiling across M, N, and K (keeps BNNS out of large-K/N cache cliffs).
    // Align tile dimensions to 64 elements (128 bytes in FP16) so every tile pointer and
    // extent is AMX/SME-aligned and never triggers unaligned/odd-column BNNS faults.
    auto align_tile = [](int dim, int subs, int align) {
        if (subs <= 1 || dim <= align) return dim;
        int t = (dim + subs - 1) / subs;
        t = ((t + align - 1) / align) * align;
        return std::min(dim, t);
    };
    int eff_n_sub = (qn >= 3328) ? 3 : ((qn >= 2048) ? 2 : 1);
    int m_sub = (qm >= 1024 && eff_n_sub <= 2) ? 2 : 1;
    int k_sub = (qk >= 3328) ? 3 : ((qk >= 2048) ? 2 : 1);
    int sub_m = align_tile(qm, m_sub, 64);
    int sub_n = align_tile(qn, eff_n_sub, 64);
    int sub_k = align_tile(qk, k_sub, 64);
    m_sub = (qm + sub_m - 1) / sub_m;
    eff_n_sub = (qn + sub_n - 1) / sub_n;
    k_sub = (qk + sub_k - 1) / sub_k;
    int total_tasks = b_cpu * 7 * m_sub * eff_n_sub;
    std::atomic<int> next_t(0);

    pool.run([&](int) {
        std::vector<f16> tmp_tile;
        if (k_sub > 1) tmp_tile.resize((size_t)sub_m * sub_n);
        while (true) {
            int idx = next_t.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total_tasks) break;
            int sn = idx % eff_n_sub;
            int rem = idx / eff_n_sub;
            int sm = rem % m_sub;
            int bg = rem / m_sub;
            int b  = bg / 7;
            int g  = bg % 7;
            int r0 = sm * sub_m, mr = std::min(sub_m, qm - r0);
            int c0 = sn * sub_n, nc = std::min(sub_n, qn - c0);
            if (mr <= 0 || nc <= 0) continue;
            const f16* pA_base = (const f16*)A7_ptrs[g] + (size_t)b * a_stride + (size_t)r0 * qk;
            const f16* pW_base = (const f16*)W7_ptrs[g] + (size_t)b * w_stride + (size_t)c0 * qk;
            f16* pP = P7 + ((size_t)b * 7 + g) * o_stride + (size_t)r0 * qn + c0;
            if (k_sub == 1) {
                bnns_gemm_nt_f16(mr, nc, qk, pA_base, qk, pW_base, qk, pP, qn);
            } else {
                for (int ks = 0; ks < k_sub; ++ks) {
                    int k0 = ks * sub_k;
                    int kc = std::min(sub_k, qk - k0);
                    if (ks == 0) {
                        bnns_gemm_nt_f16(mr, nc, kc, pA_base + k0, qk, pW_base + k0, qk, pP, qn);
                    } else {
                        bnns_gemm_nt_f16(mr, nc, kc, pA_base + k0, qk, pW_base + k0, qk, tmp_tile.data(), nc);
                        for (int r = 0; r < mr; ++r) {
                            f16* dst = pP + (size_t)r * qn;
                            const f16* src = tmp_tile.data() + (size_t)r * nc;
                            int j = 0;
                            for (; j + 8 <= nc; j += 8) {
                                float16x8_t va = vld1q_f16((const float16_t*)(dst + j));
                                float16x8_t vb = vld1q_f16((const float16_t*)(src + j));
                                float32x4_t lo = vaddq_f32(vcvt_f32_f16(vget_low_f16(va)), vcvt_f32_f16(vget_low_f16(vb)));
                                float32x4_t hi = vaddq_f32(vcvt_f32_f16(vget_high_f16(va)), vcvt_f32_f16(vget_high_f16(vb)));
                                vst1q_f16((float16_t*)(dst + j), vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
                            }
                            for (; j < nc; ++j) dst[j] = (f16)((float)dst[j] + (float)src[j]);
                        }
                    }
                }
            }
        }
    });

    f16* o_base = (f16*)O6_stacked;
    std::atomic<int> rtask(0);
    int total_rows = b_cpu * qm;
    pool.run([&](int) {
        while (true) {
            int idx = rtask.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total_rows) break;
            int b = idx / qm, r = idx % qm;
            size_t row_off = (size_t)r * qn;
            const f16* p0 = P7 + ((size_t)b * 7 + 0) * o_stride + row_off;
            const f16* p1 = P7 + ((size_t)b * 7 + 1) * o_stride + row_off;
            const f16* p2 = P7 + ((size_t)b * 7 + 2) * o_stride + row_off;
            const f16* p3 = P7 + ((size_t)b * 7 + 3) * o_stride + row_off;
            const f16* p4 = P7 + ((size_t)b * 7 + 4) * o_stride + row_off;
            const f16* p5 = P7 + ((size_t)b * 7 + 5) * o_stride + row_off;
            const f16* p6 = P7 + ((size_t)b * 7 + 6) * o_stride + row_off;

            f16* oC00  = o_base + 0 * o_plane + (size_t)b * o_stride + row_off;
            f16* oC01  = o_base + 1 * o_plane + (size_t)b * o_stride + row_off;
            f16* oC10  = o_base + 2 * o_plane + (size_t)b * o_stride + row_off;
            f16* oU3   = o_base + 3 * o_plane + (size_t)b * o_stride + row_off;
            f16* oU2M5 = o_base + 4 * o_plane + (size_t)b * o_stride + row_off;
            f16* oU2   = o_base + 5 * o_plane + (size_t)b * o_stride + row_off;

            int j = 0;
            for (; j + 8 <= qn; j += 8) {
                auto ld = [&](const f16* ptr, float32x4_t& lo, float32x4_t& hi) {
                    float16x8_t v = vld1q_f16((const float16_t*)(ptr + j));
                    lo = vcvt_f32_f16(vget_low_f16(v));
                    hi = vcvt_f32_f16(vget_high_f16(v));
                };
                float32x4_t m0l, m0h, m1l, m1h, m2l, m2h, m3l, m3h, m4l, m4h, m5l, m5h, m6l, m6h;
                ld(p0, m0l, m0h); ld(p1, m1l, m1h); ld(p2, m2l, m2h); ld(p3, m3l, m3h);
                ld(p4, m4l, m4h); ld(p5, m5l, m5h); ld(p6, m6l, m6h);
                float32x4_t c00l = vaddq_f32(m0l, m1l), c00h = vaddq_f32(m0h, m1h);
                float32x4_t u2l  = vaddq_f32(m0l, m2l), u2h  = vaddq_f32(m0h, m2h);
                float32x4_t u3l  = vaddq_f32(u2l, m3l), u3h  = vaddq_f32(u2h, m3h);
                float32x4_t c10l = vsubq_f32(u3l, m4l), c10h = vsubq_f32(u3h, m4h);
                float32x4_t uml  = vaddq_f32(u2l, m5l), umh  = vaddq_f32(u2h, m5h);
                float32x4_t c01l = vaddq_f32(uml, m6l), c01h = vaddq_f32(umh, m6h);
                vst1q_f16((float16_t*)(oC00  + j), vcombine_f16(vcvt_f16_f32(c00l), vcvt_f16_f32(c00h)));
                vst1q_f16((float16_t*)(oC01  + j), vcombine_f16(vcvt_f16_f32(c01l), vcvt_f16_f32(c01h)));
                vst1q_f16((float16_t*)(oC10  + j), vcombine_f16(vcvt_f16_f32(c10l), vcvt_f16_f32(c10h)));
                vst1q_f16((float16_t*)(oU3   + j), vcombine_f16(vcvt_f16_f32(u3l),  vcvt_f16_f32(u3h)));
                vst1q_f16((float16_t*)(oU2M5 + j), vcombine_f16(vcvt_f16_f32(uml),  vcvt_f16_f32(umh)));
                vst1q_f16((float16_t*)(oU2   + j), vcombine_f16(vcvt_f16_f32(u2l),  vcvt_f16_f32(u2h)));
            }
            for (; j < qn; ++j) {
                float m0 = (float)p0[j], m1 = (float)p1[j], m2 = (float)p2[j], m3 = (float)p3[j];
                float m4 = (float)p4[j], m5 = (float)p5[j], m6 = (float)p6[j];
                float u2 = m0 + m2, u3 = u2 + m3, um = u2 + m5;
                oC00[j]  = (f16)(m0 + m1);
                oU2[j]   = (f16)u2;
                oU3[j]   = (f16)u3;
                oC10[j]  = (f16)(u3 - m4);
                oU2M5[j] = (f16)um;
                oC01[j]  = (f16)(um + m6);
            }
        }
    });
}

} // extern "C"
"""

_CACHED_LIB = None
_COEXEC_UNAVAILABLE = False


def coexec_available() -> bool:
    """Return True if the compiled Accelerate BNNS co-execution helper library is available."""
    global _COEXEC_UNAVAILABLE
    if _COEXEC_UNAVAILABLE:
        return False
    try:
        _get_bnns_lib()
        return True
    except Exception:
        _COEXEC_UNAVAILABLE = True
        return False


def _get_bnns_lib():
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    # Prevent Accelerate's internal thread pool from oversubscribing our P-core pool
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    cache_dir = Path.home() / ".cache" / "dropsw"
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(_BNNS_CPP_SRC.encode()).hexdigest()[:12]
    dylib = cache_dir / f"libdropsw_bnns_{h}.dylib"
    if not dylib.exists():
        cpp = cache_dir / f"libdropsw_bnns_{h}.cpp"
        tmp_dylib = cache_dir / f"libdropsw_bnns_{h}.{os.getpid()}.tmp.dylib"
        cpp.write_text(_BNNS_CPP_SRC)
        cmd = [
            "clang++", "-O3", "-mcpu=native", "-std=c++20",
            "-shared", "-fPIC", "-pthread", "-Wno-deprecated-declarations",
            str(cpp), "-framework", "Accelerate", "-o", str(tmp_dylib),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_dylib, dylib)
    lib = ctypes.CDLL(str(dylib))
    lib.dropsw_bnns_gemm_nt_mt.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.dropsw_bnns_gemm_nt_mt.restype = None
    lib.dropsw_cpu_flat_leaves_stacked_f16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.dropsw_cpu_flat_leaves_stacked_f16.restype = None
    _CACHED_LIB = lib
    return lib


def _mlx_ptr(arr: mx.array):
    mv = memoryview(arr)
    raw = mv.cast("B")
    buf = (ctypes.c_ubyte * len(raw)).from_buffer(raw)
    return ctypes.addressof(buf), (mv, raw, buf)


def run_cpu_flat_leaves_stacked(
    A7,
    W7,
    cpu_O6_stacked: mx.array,
    b_gpu: int,
    b_cpu: int,
    n_threads: Optional[int] = None,
) -> None:
    """
    Execute CPU's `b_cpu` disjoint Flat-k=2 inner batches `[b_gpu : b_gpu + b_cpu]` in-place into
    already-evaluated `cpu_O6_stacked` of shape `(6, b_cpu, qm, qn)` FP16.
    Caller must have evaluated `A7`, `W7`, and `cpu_O6_stacked` before calling this function.
    """
    if n_threads is None:
        n_threads = pcore_count()
    _, qm, qk = A7[0].shape
    _, qn, _ = W7[0].shape

    a_ptrs = (ctypes.c_void_p * 7)()
    w_ptrs = (ctypes.c_void_p * 7)()
    _refs = []
    a_off = b_gpu * qm * qk * 2
    w_off = b_gpu * qn * qk * 2
    for g in range(7):
        pa, ra = _mlx_ptr(A7[g])
        pw, rw = _mlx_ptr(W7[g])
        a_ptrs[g] = pa + a_off
        w_ptrs[g] = pw + w_off
        _refs.append((ra, rw))
    po, _ro = _mlx_ptr(cpu_O6_stacked)

    lib = _get_bnns_lib()
    lib.dropsw_cpu_flat_leaves_stacked_f16(
        b_cpu, qm, qn, qk, a_ptrs, w_ptrs, po, n_threads,
    )


def sw_coexec_matmul(
    A: mx.array,
    W: mx.array,
    cpu_frac: float = 0.1875,
    n_threads: Optional[int] = None,
    use_flat_k2_gpu: bool = True,
    b_cpu: int = 2,
) -> mx.array:
    """
    Compute dense `A @ W.T` (FP16 or BF16) concurrently across GPU and CPU AMX/SME over unified memory.

    When `use_flat_k2_gpu=True` and `(K, N)` are multiples of 32 (`M >= 1920`, `min(K, N) >= 4096`),
    uses Disjoint Flat-k=2 Leaf-Split (GPU `7 - b_cpu` + CPU `b_cpu` inner batches, zero duplicate
    weight DRAM reads, zero concat). Otherwise falls back to row-split `BNNSMatMul` or native GPU.
    """
    from .flat_k2 import sw_flat_k2_dense

    M, K = A.shape
    N = W.shape[0]
    dt = A.dtype
    if dt not in (mx.float16, mx.bfloat16) or W.dtype != dt or M < 1920 or min(K, N) < 2048:
        return mx.matmul(A, W.T)

    if use_flat_k2_gpu and min(K, N) >= 4096 and (K % 32 == 0) and (N % 32 == 0) and 1 <= b_cpu <= 6:
        return sw_flat_k2_dense(
            A, W, coexec_cpu_batches=b_cpu, coexec_threads=n_threads,
        )

    M_cpu = int(round(M * cpu_frac / 256)) * 256
    M_gpu = M - M_cpu
    if M_cpu <= 0 or M_gpu < 1024:
        return sw_flat_k2_dense(A, W) if (use_flat_k2_gpu and K % 32 == 0 and N % 32 == 0) else mx.matmul(A, W.T)

    if n_threads is None:
        n_threads = pcore_count()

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
