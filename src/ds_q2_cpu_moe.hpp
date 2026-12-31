#pragma once
// CPU-native Q2_G32_SYM format: 2.25 bpw effective (9 bytes per 32 weights).
// Clean-room Apache-2.0. Symmetric 4-level Lloyd-Max Gaussian codebook with
// OCP FP8 E4M3FN group scales. High-throughput AVX2+FMA fused GEMV kernel.

#include "ds_exl3_cpu_moe.hpp"
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

namespace ink {

// Symmetric 4-level Lloyd-Max Gaussian codebook (optimal for N(0,1) distribution).
// 2-bit indices: 0 -> -1.5104, 1 -> -0.4528, 2 -> +0.4528, 3 -> +1.5104
static constexpr float kQ2LloydMax[4] = { -1.5104f, -0.4528f, +0.4528f, +1.5104f };

// --- OCP FP8 E4M3FN helpers (matches qwen4_q3_cpu_avx2.hpp) ---

inline float q2_decode_fp8_e4m3fn(uint8_t b) noexcept {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t man  = b & 0x7u;
    if (exp == 0xFu && man == 0x7u) return 0.0f;
    float val = 0.0f;
    if (exp == 0u) {
        val = static_cast<float>(man) * (1.0f / 512.0f);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline uint8_t q2_encode_fp8_e4m3fn(float x) noexcept {
    if (x != x || x == 0.0f) return 0u;
    uint32_t sign = 0u;
    if (x < 0.0f) { sign = 1u; x = -x; }
    if (x >= 448.0f) return static_cast<uint8_t>((sign << 7) | 0x7Eu);
    int exp_raw = 0;
    float frac = std::frexp(x, &exp_raw);
    int biased = exp_raw - 1 + 7;
    if (biased <= 0) {
        float sub = x * 512.0f;
        uint32_t man = static_cast<uint32_t>(sub + 0.5f);
        if (man > 7u) man = 7u;
        return static_cast<uint8_t>((sign << 7) | man);
    }
    if (biased > 14) biased = 14;
    float sig = frac * 2.0f - 1.0f;
    uint32_t man = static_cast<uint32_t>(sig * 8.0f + 0.5f);
    if (man > 7u) { man = 0u; biased += 1; }
    if (biased > 14) return static_cast<uint8_t>((sign << 7) | 0x7Eu);
    return static_cast<uint8_t>((sign << 7) | (static_cast<uint32_t>(biased) << 3) | man);
}

inline const float* q2_fp8_e4m3_lut() noexcept {
    static const struct Table {
        float t[256];
        Table() noexcept {
            for (int i = 0; i < 256; ++i) t[i] = q2_decode_fp8_e4m3fn(static_cast<uint8_t>(i));
        }
    } tbl;
    return tbl.t;
}

// --- Q2_G32_SYM format ---
// Layout per group of 32 weights:
//   8 bytes: 32 x 2-bit indices packed little-endian (4 weights per byte)
//   1 byte: OCP FP8 E4M3FN group scale
// Total: 9 bytes per 32 weights = 2.25 bpw effective.
//
// Row-major packing: for an [N, K] matrix (N output rows, K input cols),
// each row has ceil(K/32) groups stored contiguously.
// Row stride = ceil(K/32) * 9 bytes.

inline size_t q2_g32_row_groups(uint32_t K) noexcept {
    return (static_cast<size_t>(K) + 31u) / 32u;
}

inline size_t q2_g32_row_bytes(uint32_t K) noexcept {
    return q2_g32_row_groups(K) * 9u;
}

inline size_t q2_g32_matrix_bytes(uint32_t N, uint32_t K) noexcept {
    return static_cast<size_t>(N) * q2_g32_row_bytes(K);
}

inline size_t q2_g32_expert_bytes(uint32_t hidden, uint32_t inter) noexcept {
    return q2_g32_matrix_bytes(inter, hidden) +  // gate: inter x hidden
           q2_g32_matrix_bytes(inter, hidden) +  // up:   inter x hidden
           q2_g32_matrix_bytes(hidden, inter);    // down: hidden x inter
}

// --- Quantizer: F32 -> Q2_G32_SYM ---

inline void quantize_f32_to_q2_g32(const float* src, uint32_t N, uint32_t K,
                                    uint8_t* dst) noexcept {
    const size_t n_groups = q2_g32_row_groups(K);
    const size_t row_bytes = n_groups * 9u;

    for (uint32_t row = 0; row < N; ++row) {
        const float* row_src = src + static_cast<size_t>(row) * K;
        uint8_t* row_dst = dst + static_cast<size_t>(row) * row_bytes;

        for (size_t g = 0; g < n_groups; ++g) {
            const uint32_t base = static_cast<uint32_t>(g * 32u);
            const uint32_t count = std::min(32u, K - base);

            float amax = 0.0f;
            for (uint32_t i = 0; i < count; ++i) {
                float a = std::abs(row_src[base + i]);
                if (a > amax) amax = a;
            }

            float scale = (amax > 0.0f) ? (amax / kQ2LloydMax[3]) : 0.0f;
            uint8_t fp8_scale = q2_encode_fp8_e4m3fn(scale);
            float decoded_scale = q2_decode_fp8_e4m3fn(fp8_scale);

            uint8_t packed[8] = {};
            if (decoded_scale > 0.0f) {
                float inv_scale = 1.0f / decoded_scale;
                for (uint32_t i = 0; i < count; ++i) {
                    float v = row_src[base + i] * inv_scale;
                    int best = 0;
                    float best_err = std::abs(v - kQ2LloydMax[0]);
                    for (int q = 1; q < 4; ++q) {
                        float err = std::abs(v - kQ2LloydMax[q]);
                        if (err < best_err) { best = q; best_err = err; }
                    }
                    uint32_t byte_idx = i / 4u;
                    uint32_t bit_pos = (i % 4u) * 2u;
                    packed[byte_idx] |= static_cast<uint8_t>(best << bit_pos);
                }
            }

            uint8_t* gp = row_dst + g * 9u;
            std::memcpy(gp, packed, 8u);
            gp[8] = fp8_scale;
        }
    }
}

// --- Scalar GEMV fallback ---

inline void q2_g32_gemv_cpu_scalar(const uint8_t* w_q2, uint32_t N, uint32_t K,
                                   const float* x, uint32_t M, float* y,
                                   uint32_t y_stride = 0) noexcept {
    if (y_stride == 0) y_stride = N;
    const size_t n_groups = q2_g32_row_groups(K);
    const size_t row_bytes = n_groups * 9u;
    const float* lut = q2_fp8_e4m3_lut();

    for (uint32_t row = 0; row < N; ++row) {
        const uint8_t* rp = w_q2 + static_cast<size_t>(row) * row_bytes;
        for (uint32_t m = 0; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * K;
            float acc = 0.0f;
            for (size_t g = 0; g < n_groups; ++g) {
                const uint8_t* gp = rp + g * 9u;
                float scale = lut[gp[8]];
                const uint32_t base = static_cast<uint32_t>(g * 32u);
                const uint32_t count = std::min(32u, K - base);
                float dot = 0.0f;
                for (uint32_t i = 0; i < count; ++i) {
                    uint32_t byte_idx = i / 4u;
                    uint32_t bit_pos = (i % 4u) * 2u;
                    uint32_t idx = (gp[byte_idx] >> bit_pos) & 3u;
                    dot += kQ2LloydMax[idx] * xm[base + i];
                }
                acc += dot * scale;
            }
            y[static_cast<size_t>(m) * y_stride + row] += acc;
        }
    }
}

// High-throughput AVX-512F Q2_G32 GEMV (target: Zen 5 Strix Halo / EPYC Genoa).
// Decodes all 32 weights of a group ONCE into 2 ZMM registers (w0, w1) scaled by FP8 scale,
// then accumulates across all M tokens with only ONE horizontal reduction per output row.
#if defined(__AVX512F__)
inline void q2_g32_gemv_cpu_avx512(const uint8_t* w_q2, uint32_t N, uint32_t K,
                                    const float* x, uint32_t M, float* y,
                                    uint32_t y_stride = 0) noexcept {
    if (y_stride == 0) y_stride = N;
    const size_t n_groups = q2_g32_row_groups(K);
    const size_t row_bytes = n_groups * 9u;
    const float* fp8_lut = q2_fp8_e4m3_lut();

    const __m512 v_lut = _mm512_setr_ps(
        kQ2LloydMax[0], kQ2LloydMax[1], kQ2LloydMax[2], kQ2LloydMax[3],
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    const __m512i v_mask2 = _mm512_set1_epi32(3);
    const __m512i v_shift16 = _mm512_setr_epi32(
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);

    const uint32_t full_groups = K / 32u;

    for (uint32_t row = 0; row < N; ++row) {
        const uint8_t* rp = w_q2 + static_cast<size_t>(row) * row_bytes;
        __m512 acc0[8];
        __m512 acc1[8];
        const uint32_t m_fast = std::min(M, 8u);
        for (uint32_t m = 0; m < m_fast; ++m) {
            acc0[m] = _mm512_setzero_ps();
            acc1[m] = _mm512_setzero_ps();
        }
        float extra_accs[8] = {};
        if (M > 8u) {
            q2_g32_gemv_cpu_scalar(rp, 1u, K, x + 8u * static_cast<size_t>(K), M - 8u,
                                   y + 8u * static_cast<size_t>(y_stride) + row, y_stride);
        }

        for (uint32_t g = 0; g < full_groups; ++g) {
            const uint8_t* gp = rp + static_cast<size_t>(g) * 9u;
            uint32_t packed_lo = 0, packed_hi = 0;
            std::memcpy(&packed_lo, gp, 4u);
            std::memcpy(&packed_hi, gp + 4u, 4u);
            const __m512 v_scale = _mm512_set1_ps(fp8_lut[gp[8]]);

            const __m512i idx0 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(packed_lo)), v_shift16), v_mask2);
            const __m512i idx1 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(packed_hi)), v_shift16), v_mask2);

            const __m512 w0 = _mm512_mul_ps(_mm512_permutexvar_ps(idx0, v_lut), v_scale);
            const __m512 w1 = _mm512_mul_ps(_mm512_permutexvar_ps(idx1, v_lut), v_scale);
            const uint32_t base = g * 32u;

            for (uint32_t m = 0; m < m_fast; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K + base;
                acc0[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xm), acc0[m]);
                acc1[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xm + 16u), acc1[m]);
            }
        }

        if (full_groups < n_groups) {
            const uint8_t* gp = rp + static_cast<size_t>(full_groups) * 9u;
            const float scale = fp8_lut[gp[8]];
            const uint32_t base = full_groups * 32u;
            const uint32_t count = K - base;
            for (uint32_t m = 0; m < m_fast; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K + base;
                float s = 0.0f;
                for (uint32_t i = 0; i < count; ++i) {
                    uint32_t idx = (gp[i >> 2] >> ((i & 3u) << 1)) & 3u;
                    s += kQ2LloydMax[idx] * xm[i];
                }
                extra_accs[m] += s * scale;
            }
        }

        for (uint32_t m = 0; m < m_fast; ++m) {
            float dot = _mm512_reduce_add_ps(_mm512_add_ps(acc0[m], acc1[m])) + extra_accs[m];
            y[static_cast<size_t>(m) * y_stride + row] += dot;
        }
    }
}
#endif

// High-throughput AVX2+FMA Q2_G32 GEMV using vpermps for 4-entry codebook lookup.
// Decodes all 32 weights of a group ONCE into 4 YMM registers, shares across M tokens,
// and performs only ONE horizontal reduction per output row (zero heap allocs).
#if defined(__AVX2__) && defined(__FMA__)
inline void q2_g32_gemv_cpu_avx2(const uint8_t* w_q2, uint32_t N, uint32_t K,
                                  const float* x, uint32_t M, float* y,
                                  uint32_t y_stride = 0) noexcept {
    if (y_stride == 0) y_stride = N;
    const size_t n_groups = q2_g32_row_groups(K);
    const size_t row_bytes = n_groups * 9u;
    const float* fp8_lut = q2_fp8_e4m3_lut();

    const __m256 v_lut = _mm256_setr_ps(
        kQ2LloydMax[0], kQ2LloydMax[1], kQ2LloydMax[2], kQ2LloydMax[3],
        0.0f, 0.0f, 0.0f, 0.0f);
    const __m256i v_mask2 = _mm256_set1_epi32(3);
    const __m256i v_shift8 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const uint32_t full_groups = K / 32u;

    for (uint32_t row = 0; row < N; ++row) {
        const uint8_t* rp = w_q2 + static_cast<size_t>(row) * row_bytes;
        __m256 acc0[8];
        __m256 acc1[8];
        const uint32_t m_fast = std::min(M, 8u);
        for (uint32_t m = 0; m < m_fast; ++m) {
            acc0[m] = _mm256_setzero_ps();
            acc1[m] = _mm256_setzero_ps();
        }
        float extra_accs[8] = {};
        if (M > 8u) {
            q2_g32_gemv_cpu_scalar(rp, 1u, K, x + 8u * static_cast<size_t>(K), M - 8u,
                                   y + 8u * static_cast<size_t>(y_stride) + row, y_stride);
        }

        for (uint32_t g = 0; g < full_groups; ++g) {
            const uint8_t* gp = rp + static_cast<size_t>(g) * 9u;
            uint32_t p0 = 0, p1 = 0;
            std::memcpy(&p0, gp, 4u);
            std::memcpy(&p1, gp + 4u, 4u);
            const __m256 v_scale = _mm256_set1_ps(fp8_lut[gp[8]]);

            const __m256i i0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(p0)), v_shift8), v_mask2);
            const __m256i i1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(p0 >> 16)), v_shift8), v_mask2);
            const __m256i i2 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(p1)), v_shift8), v_mask2);
            const __m256i i3 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(p1 >> 16)), v_shift8), v_mask2);

            const __m256 w0 = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, i0), v_scale);
            const __m256 w1 = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, i1), v_scale);
            const __m256 w2 = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, i2), v_scale);
            const __m256 w3 = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, i3), v_scale);
            const uint32_t base = g * 32u;

            for (uint32_t m = 0; m < m_fast; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K + base;
                acc0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xm), acc0[m]);
                acc1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xm + 8u), acc1[m]);
                acc0[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xm + 16u), acc0[m]);
                acc1[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xm + 24u), acc1[m]);
            }
        }

        if (full_groups < n_groups) {
            const uint8_t* gp = rp + static_cast<size_t>(full_groups) * 9u;
            const float scale = fp8_lut[gp[8]];
            const uint32_t base = full_groups * 32u;
            const uint32_t count = K - base;
            for (uint32_t m = 0; m < m_fast; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K + base;
                float s = 0.0f;
                for (uint32_t i = 0; i < count; ++i) {
                    uint32_t idx = (gp[i >> 2] >> ((i & 3u) << 1)) & 3u;
                    s += kQ2LloydMax[idx] * xm[i];
                }
                extra_accs[m] += s * scale;
            }
        }

        for (uint32_t m = 0; m < m_fast; ++m) {
            __m256 sum8 = _mm256_add_ps(acc0[m], acc1[m]);
            __m128 lo = _mm256_castps256_ps128(sum8);
            __m128 hi = _mm256_extractf128_ps(sum8, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            y[static_cast<size_t>(m) * y_stride + row] += _mm_cvtss_f32(s1) + extra_accs[m];
        }
    }
}
#endif

// Active SIMD ISA name for diagnostics
inline const char* q2_g32_active_isa_name() noexcept {
#if defined(__AVX512F__)
    return "avx512f";
#elif defined(__AVX2__) && defined(__FMA__)
    return "avx2+fma";
#else
    return "scalar";
#endif
}

// Dispatch GEMV to AVX-512, AVX2, or scalar
inline void q2_g32_gemv_dispatch(const uint8_t* w_q2, uint32_t N, uint32_t K,
                                 const float* x, uint32_t M, float* y,
                                 uint32_t y_stride = 0) noexcept {
#if defined(__AVX512F__)
    q2_g32_gemv_cpu_avx512(w_q2, N, K, x, M, y, y_stride);
#elif defined(__AVX2__) && defined(__FMA__)
    q2_g32_gemv_cpu_avx2(w_q2, N, K, x, M, y, y_stride);
#else
    q2_g32_gemv_cpu_scalar(w_q2, N, K, x, M, y, y_stride);
#endif
}

// Single submitting thread. The caller owns stripe zero. Publishing a new
// generation releases the job, and the last completion releases its results.
class DsQ2ThreadPool {
public:
    explicit DsQ2ThreadPool(int threads = 0) {
        const int hw = static_cast<int>(std::thread::hardware_concurrency());
        count_ = threads > 0 ? std::min(threads, 64) : std::clamp(hw / 2, 1, 16);
        try {
            for (int i = 1; i < count_; ++i)
                workers_.emplace_back([this, i] { worker(i); });
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~DsQ2ThreadPool() { shutdown(); }
    DsQ2ThreadPool(const DsQ2ThreadPool&) = delete;
    DsQ2ThreadPool& operator=(const DsQ2ThreadPool&) = delete;
    int num_threads() const noexcept { return count_; }

    template<class F>
    void run(const F& job) noexcept {
        if (count_ == 1) { job(0, 1); return; }
        ctx_ = &job;
        fn_ = [](const void* p, int i, int n) { (*static_cast<const F*>(p))(i, n); };
        remaining_.store(count_ - 1, std::memory_order_relaxed);
        publish();
        job(0, count_);
        for (int spin = 0; ; ++spin) {
            const auto left = remaining_.load(std::memory_order_acquire);
            if (!left) break;
            if (spin < 2000) pause();
            else remaining_.wait(left, std::memory_order_acquire);
        }
    }

private:
    static void pause() noexcept {
#if defined(__i386__) || defined(__x86_64__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    void publish() noexcept {
        generation_.fetch_add(1, std::memory_order_release);
        generation_.notify_all();
    }
    void shutdown() noexcept {
        fn_ = nullptr;
        publish();
        for (auto& w : workers_) w.join();
    }
    void worker(int i) noexcept {
        uint32_t seen = 0;
        for (;;) {
            for (int spin = 0; spin < 2000 &&
                 generation_.load(std::memory_order_relaxed) == seen; ++spin) pause();
            generation_.wait(seen, std::memory_order_acquire);
            seen = generation_.load(std::memory_order_acquire);
            if (!fn_) return;
            fn_(ctx_, i, count_);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1)
                remaining_.notify_one();
        }
    }
    int count_ = 1;
    std::vector<std::thread> workers_;
    const void* ctx_ = nullptr;
    void (*fn_)(const void*, int, int) = nullptr;
    alignas(64) std::atomic<uint32_t> generation_{0};
    alignas(64) std::atomic<uint32_t> remaining_{0};
};

inline void q2_g32_gemv_threaded(const uint8_t* w, uint32_t N, uint32_t K,
                                 const float* x, uint32_t M, float* y, DsQ2ThreadPool& pool) noexcept {
    pool.run([=](int tid, int n) {
        const uint32_t lo = uint64_t(N) * tid / n, hi = uint64_t(N) * (tid + 1) / n;
        if (lo < hi)
            q2_g32_gemv_dispatch(w + lo * q2_g32_row_bytes(K), hi - lo, K, x, M, y + lo, N);
    });
}

// Keep the original entry point for callers that select a thread count.
inline void q2_g32_gemv_threaded(const uint8_t* w, uint32_t N, uint32_t K,
                                 const float* x, uint32_t M, float* y, int threads) {
    if (threads <= 1) return q2_g32_gemv_dispatch(w, N, K, x, M, y);
    thread_local std::unique_ptr<DsQ2ThreadPool> pool;
    if (!pool || pool->num_threads() != std::min(threads, 64))
        pool = std::make_unique<DsQ2ThreadPool>(threads);
    q2_g32_gemv_threaded(w, N, K, x, M, y, *pool);
}

// --- SiLU ---

inline float q2_silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

// --- Tier-2 RAM Expert Store (Q2_G32 format) ---

struct DsQ2RamExpertBlob {
    std::vector<uint8_t> data;  // gate_q2 | up_q2 | down_q2
    uint32_t hidden = 0;
    uint32_t intermediate = 0;
    size_t gate_bytes = 0;
    size_t up_bytes = 0;
    size_t down_bytes = 0;
};

struct DsQ2RamExpertView {
    const uint8_t* gate_q2 = nullptr;
    const uint8_t* up_q2 = nullptr;
    const uint8_t* down_q2 = nullptr;
    uint32_t hidden = 0;
    uint32_t intermediate = 0;

    bool valid() const noexcept { return gate_q2 && up_q2 && down_q2; }
};

using DsQ2Expert = DsQ2RamExpertBlob;

inline DsQ2Expert make_ds_q2_expert(uint32_t hidden, uint32_t inter) {
    DsQ2Expert w;
    w.hidden = hidden;
    w.intermediate = inter;
    w.gate_bytes = w.up_bytes = q2_g32_matrix_bytes(inter, hidden);
    w.down_bytes = q2_g32_matrix_bytes(hidden, inter);
    w.data.resize(w.gate_bytes + w.up_bytes + w.down_bytes);
    return w;
}

inline DsQ2RamExpertView ds_q2_view(const DsQ2Expert& w) {
    const auto* gate = w.data.data();
    return {gate, gate + w.gate_bytes, gate + w.gate_bytes + w.up_bytes, w.hidden, w.intermediate};
}

// Fold both normalized Hadamards into the projection before packing it.
// Each worker decodes a 128x128 block, independent of the model size.
inline void transquant_exl3_to_q2_g32(const uint32_t* trellis, const uint16_t* suh,
                                      const uint16_t* svh, uint32_t N, uint32_t K,
                                      int bits_x2, uint8_t* dst, bool n_major = false,
                                      DsQ2ThreadPool* pool = nullptr) {
    if (!trellis || !suh || !svh || !dst || !N || !K || (N % 128) || (K % 128) ||
        !exl3_is_valid_bits_x2(bits_x2))
        throw std::invalid_argument("Invalid EXL3 projection for Q2 conversion");
    const size_t words = exl3_tile_words(bits_x2);
    auto convert = [=](int tid, int threads) {
        alignas(64) float block[128][128];
        float tile[16][16];
        for (uint32_t b = tid; b < (N / 128) * (K / 128); b += threads) {
            const uint32_t nb = b / (K / 128), kb = b % (K / 128);
            for (uint32_t k = 0; k < 8; ++k) {
                const size_t tk = kb * 8 + k;
                for (uint32_t n = 0; n < 8; ++n) {
                    const size_t idx = n_major ? (nb * (K / 16) + tk) * 8 + n
                                               : tk * (N / 16) + nb * 8 + n;
                    exl3_decode_tile_cpu_fast(trellis + idx * words, bits_x2, tile);
                    for (int r = 0; r < 16; ++r)
                        for (int c = 0; c < 16; ++c)
                            block[n * 16 + c][k * 16 + r] = tile[r][c];
                }
            }
            // Unnormalized column butterflies. Apply 1/sqrt(128) below.
            for (int len = 1; len < 128; len *= 2) {
                for (int i = 0; i < 128; i += 2 * len) {
                    for (int j = i; j < i + len; ++j) {
                        for (int k = 0; k < 128; ++k) {
                            const float a = block[j][k], c = block[j + len][k];
                            block[j][k] = a + c;
                            block[j + len][k] = a - c;
                        }
                    }
                }
            }
            float su[128];
            for (int k = 0; k < 128; ++k) su[k] = exl3_f16_bits_to_f32(suh[kb * 128 + k]);
            for (uint32_t n = 0; n < 128; ++n) {
                const uint32_t row = nb * 128 + n;
                const float sv = exl3_f16_bits_to_f32(svh[row]) * 0.08838834764831845f;
                exl3_fwht128_cpu(block[n], 128);
                for (int k = 0; k < 128; ++k) block[n][k] *= su[k] * sv;
                quantize_f32_to_q2_g32(block[n], 1, 128, dst + row * q2_g32_row_bytes(K) + kb * 36);
            }
        }
    };
    if (pool) pool->run(convert);
    else convert(0, 1);
}

inline DsQ2Expert convert_exl3_expert_to_q2_g32(const DsExl3RamExpertView& v,
                                                DsQ2ThreadPool* pool = nullptr,
                                                uint32_t up_bits_x2 = 0, uint32_t down_bits_x2 = 0) {
    const uint32_t D = v.hidden, I = v.intermediate;
    auto w = make_ds_q2_expert(D, I);
    auto* gate = w.data.data();
    transquant_exl3_to_q2_g32(v.gate_trellis, v.gate_suh, v.gate_svh, I, D,
                              v.bits_x2, gate, v.n_major, pool);
    transquant_exl3_to_q2_g32(v.up_trellis, v.up_suh, v.up_svh, I, D,
                              up_bits_x2 ? up_bits_x2 : v.bits_x2, gate + w.gate_bytes, v.n_major, pool);
    transquant_exl3_to_q2_g32(v.down_trellis, v.down_suh, v.down_svh, D, I,
                              down_bits_x2 ? down_bits_x2 : v.bits_x2,
                              gate + w.gate_bytes + w.up_bytes, v.n_major, pool);
    return w;
}

class DsQ2RamLruStore {
public:
    using Handle = std::shared_ptr<const DsQ2Expert>;
    explicit DsQ2RamLruStore(uint64_t budget) : budget_(budget) {}

    // Handles keep in-flight weights alive across eviction.
    Handle find(uint32_t layer, uint32_t expert) {
        std::lock_guard lock(mu_);
        auto it = map_.find((uint64_t(layer) << 32) | expert);
        if (it == map_.end()) return {};
        list_.splice(list_.begin(), list_, it->second);
        return it->second->second;
    }

    bool insert(uint32_t layer, uint32_t expert, Handle w) {
        if (!w || w->data.empty() || w->data.size() > budget_) return false;
        std::lock_guard lock(mu_);
        const uint64_t key = (uint64_t(layer) << 32) | expert;
        if (auto it = map_.find(key); it != map_.end()) {
            used_ -= it->second->second->data.size();
            list_.erase(it->second);
            map_.erase(it);
        }
        while (used_ > budget_ - w->data.size()) {
            used_ -= list_.back().second->data.size();
            map_.erase(list_.back().first);
            list_.pop_back();
        }
        list_.emplace_front(key, std::move(w));
        map_[key] = list_.begin();
        used_ += list_.front().second->data.size();
        return true;
    }

    uint64_t used_bytes() const { std::lock_guard lock(mu_); return used_; }

private:
    mutable std::mutex mu_;
    uint64_t budget_, used_ = 0;
    std::list<std::pair<uint64_t, Handle>> list_;
    std::unordered_map<uint64_t, decltype(list_)::iterator> map_;
};

#ifndef _WIN32
// Sparse fixed offsets by original ID. Changing the VRAM budget or profile
// only requires baking newly cold experts. Publish the presence map *after*
// flushing data so interrupted writes can never become cache hits.
class DsQ2NvmeStore {
    struct Header {
        char magic[8] = {'W','G','Q','2','G','3','2',0};
        uint32_t version = 1, layers, experts, hidden, inter, reserved = 0;
        uint64_t fingerprint;
    };
    static_assert(sizeof(Header) == 40);
    Header header_{};
    int fd_ = -1;
    size_t bytes_ = 0;
    std::vector<uint8_t> present_;
    std::string temp_, path_;
    bool writing_ = false;

    size_t index(uint32_t l, uint32_t e) const {
        if (l >= header_.layers || e >= header_.experts) throw std::out_of_range("Q2 expert index");
        return size_t(l) * header_.experts + e;
    }
    uint64_t offset(size_t i) const {
        return ((sizeof(Header) + present_.size() + 4095) & ~uint64_t(4095)) + i * bytes_;
    }
    static void fail(const char* op) {
        throw std::system_error(errno, std::generic_category(), op);
    }
    void transfer(void* data, size_t len, uint64_t pos, bool write) const {
        auto* p = static_cast<uint8_t*>(data);
        while (len) {
            const ssize_t n = write ? ::pwrite(fd_, p, len, pos) : ::pread(fd_, p, len, pos);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) fail(write ? "Q2 pwrite" : "Q2 pread");
            if (!n) throw std::runtime_error("Short Q2 file transfer");
            p += n;
            pos += n;
            len -= n;
        }
    }

public:
    DsQ2NvmeStore(uint64_t fingerprint, uint32_t L, uint32_t E, uint32_t D, uint32_t I) {
        if (!L || !E || !D || !I || D > (1u << 20) || I > (1u << 20))
            throw std::invalid_argument("Invalid Q2 dimensions");
        header_.fingerprint = fingerprint;
        header_.layers = L;
        header_.experts = E;
        header_.hidden = D;
        header_.inter = I;
        bytes_ = q2_g32_expert_bytes(D, I);
        if (uint64_t(L) * E > (INT64_MAX - 4096ull) / (bytes_ + 1))
            throw std::overflow_error("Q2 file too large");
        present_.resize(size_t(L) * E);
    }
    DsQ2NvmeStore(const DsQ2NvmeStore&) = delete;
    DsQ2NvmeStore& operator=(const DsQ2NvmeStore&) = delete;
    ~DsQ2NvmeStore() {
        if (fd_ >= 0) ::close(fd_);
        if (!temp_.empty()) ::unlink(temp_.c_str());
    }

    bool open_existing(const std::string& path) {
        if (fd_ >= 0) throw std::logic_error("Q2 store already open");
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            if (errno == ENOENT) return false;
            fail("Open Q2 cache");
        }
        struct stat st{};
        Header actual{};
        if (::fstat(fd_, &st)) fail("Stat Q2 cache");
        if (uint64_t(st.st_size) == offset(present_.size())) {
            transfer(&actual, sizeof(actual), 0, false);
            if (!std::memcmp(&actual, &header_, sizeof(actual))) {
                transfer(present_.data(), present_.size(), sizeof(Header), false);
                path_ = path;
                return true;
            }
        }
        ::close(fd_);
        fd_ = -1;
        return false;
    }

    void create(const std::string& path) {
        if (fd_ >= 0) throw std::logic_error("Q2 store already open");
        path_ = path;
        std::string tmp = path + ".tmp.XXXXXX";
        fd_ = ::mkstemp(tmp.data());
        if (fd_ < 0) fail("Create Q2 cache");
        temp_ = std::move(tmp);
        writing_ = true;
        if (::ftruncate(fd_, offset(present_.size()))) fail("Size Q2 cache");
        transfer(&header_, sizeof(header_), 0, true);
    }

    bool contains(uint32_t l, uint32_t e) const { return present_[index(l, e)] == 1; }

    // The writer runs only during load. Existing, published records are immutable.
    void write_expert(uint32_t l, uint32_t e, const DsQ2Expert& w) {
        const size_t i = index(l, e);
        if (w.hidden != header_.hidden || w.intermediate != header_.inter || w.data.size() != bytes_)
            throw std::invalid_argument("Mismatched Q2 expert");
        if (!writing_) {
            int fd = ::open(path_.c_str(), O_RDWR | O_CLOEXEC);
            if (fd < 0) fail("Extend Q2 cache");
            ::close(fd_);
            fd_ = fd;
            if (::flock(fd_, LOCK_EX)) fail("Lock Q2 cache");
            Header actual{};
            transfer(&actual, sizeof(actual), 0, false);
            if (std::memcmp(&actual, &header_, sizeof(actual))) throw std::runtime_error("Q2 cache changed");
            transfer(present_.data(), present_.size(), sizeof(Header), false);
            writing_ = true;
        }
        if (present_[i]) return;
        transfer(const_cast<uint8_t*>(w.data.data()), bytes_, offset(i), true);
        present_[i] = 1;
    }

    void finish() {
        if (!writing_) return;
        if (::fsync(fd_)) fail("Flush Q2 data");
        transfer(present_.data(), present_.size(), sizeof(Header), true);
        if (::fsync(fd_)) fail("Flush Q2 index");
        if (!temp_.empty()) {
            if (::rename(temp_.c_str(), path_.c_str())) fail("Publish Q2 cache");
            temp_.clear();
        } else if (::flock(fd_, LOCK_UN)) fail("Unlock Q2 cache");
        writing_ = false;
    }

    DsQ2Expert read_expert(uint32_t l, uint32_t e) const {
        if (!contains(l, e)) throw std::runtime_error("Missing Q2 expert");
        auto w = make_ds_q2_expert(header_.hidden, header_.inter);
        transfer(w.data.data(), bytes_, offset(index(l, e)), false);
        return w;
    }
};
#endif

class DsQ2RamExpertStore {
public:
    DsQ2RamExpertStore() = default;

    void set_budget(uint64_t bytes) noexcept { budget_ = bytes; }
    uint64_t budget_bytes() const noexcept { return budget_; }
    uint64_t used_bytes() const noexcept { return used_; }
    uint32_t resident_count() const noexcept { return resident_; }

    bool add(int layer, uint32_t expert_id, DsQ2RamExpertBlob&& blob) {
        uint64_t sz = blob.data.size();
        if (used_ + sz > budget_) return false;
        uint64_t key = (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(expert_id);
        auto it = store_.find(key);
        if (it != store_.end()) {
            used_ -= it->second.data.size();
            --resident_;
        }
        used_ += sz;
        ++resident_;
        store_[key] = std::move(blob);
        return true;
    }

    DsQ2RamExpertView find(int layer, uint32_t expert_id) const noexcept {
        DsQ2RamExpertView v{};
        uint64_t key = (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(expert_id);
        auto it = store_.find(key);
        if (it == store_.end()) return v;
        const auto& blob = it->second;
        v.gate_q2 = blob.data.data();
        v.up_q2 = blob.data.data() + blob.gate_bytes;
        v.down_q2 = blob.data.data() + blob.gate_bytes + blob.up_bytes;
        v.hidden = blob.hidden;
        v.intermediate = blob.intermediate;
        return v;
    }

    bool contains(int layer, uint32_t expert_id) const noexcept {
        uint64_t key = (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(expert_id);
        return store_.count(key) > 0;
    }

    void clear() { store_.clear(); used_ = 0; resident_ = 0; }

private:
    std::unordered_map<uint64_t, DsQ2RamExpertBlob> store_;
    uint64_t budget_ = 0;
    uint64_t used_ = 0;
    uint32_t resident_ = 0;
};

// --- CPU MoE Executor (Q2_G32 format, persistent thread pool) ---

class DsQ2CpuMoeExecutor {
public:
    struct ExpertTask {
        DsQ2RamExpertView view;
        float route_weight = 0.0f;
        int token_idx = 0;
    };

    struct Stats {
        uint64_t experts_executed = 0;
        uint64_t total_ns = 0;
    };

    explicit DsQ2CpuMoeExecutor(int threads = 0) : pool_(threads) {}
    int num_threads() const noexcept { return pool_.num_threads(); }
    const Stats& stats() const noexcept { return stats_; }

    // Adjacent routes for the same expert share weight decoding. Workers own
    // disjoint output columns, including when several routes target one token.
    void execute(const float* x, int T, int hidden, const ExpertTask* tasks,
                 int n_tasks, float* out, float clamp = 0.0f) {
        if (n_tasks <= 0 || T <= 0 || hidden <= 0) return;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < n_tasks; ) {
            const auto& v = tasks[i].view;
            if (!v.valid() || v.hidden != uint32_t(hidden) || !v.intermediate)
                throw std::invalid_argument("Invalid Q2 expert");
            const uint32_t D = v.hidden, I = v.intermediate;
            int M = 1;
            while (M < 8 && i + M < n_tasks && tasks[i + M].view.gate_q2 == v.gate_q2) ++M;
            if (M > 1) packed_.resize(size_t(M) * D);
            for (int m = 0; m < M; ++m) {
                int t = tasks[i + m].token_idx;
                if (t < 0 || t >= T) throw std::out_of_range("Invalid Q2 route token");
                if (M > 1) std::copy_n(x + size_t(t) * D, D, packed_.data() + size_t(m) * D);
            }
            const float* input = M == 1 ? x + size_t(tasks[i].token_idx) * D : packed_.data();
            gate_.assign(size_t(M) * I, 0.0f);
            up_.assign(size_t(M) * I, 0.0f);
            down_.assign(size_t(M) * D, 0.0f);
            pool_.run([&](int tid, int n) {
                const uint32_t lo = I * tid / n, hi = I * (tid + 1) / n;
                const size_t off = lo * q2_g32_row_bytes(D);
                q2_g32_gemv_dispatch(v.gate_q2 + off, hi - lo, D, input, M, gate_.data() + lo, I);
                q2_g32_gemv_dispatch(v.up_q2 + off, hi - lo, D, input, M, up_.data() + lo, I);
                for (int m = 0; m < M; ++m) {
                    for (uint32_t j = lo; j < hi; ++j) {
                        const size_t k = size_t(m) * I + j;
                        float g = gate_[k], u = up_[k];
                        if (clamp > 0) { g = std::min(g, clamp); u = std::clamp(u, -clamp, clamp); }
                        gate_[k] = q2_silu_f32(g) * u;
                    }
                }
            });
            pool_.run([&](int tid, int n) {
                const uint32_t lo = D * tid / n, hi = D * (tid + 1) / n;
                q2_g32_gemv_dispatch(v.down_q2 + lo * q2_g32_row_bytes(I), hi - lo, I,
                                     gate_.data(), M, down_.data() + lo, D);
                for (int m = 0; m < M; ++m) {
                    const auto& task = tasks[i + m];
                    float* dst = out + size_t(task.token_idx) * D;
                    for (uint32_t j = lo; j < hi; ++j)
                        dst[j] += down_[size_t(m) * D + j] * task.route_weight;
                }
            });
            i += M;
        }
        stats_.experts_executed += n_tasks;
        stats_.total_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
    }

private:
    DsQ2ThreadPool pool_;
    Stats stats_{};
    std::vector<float> packed_, gate_, up_, down_;
};

} // namespace ink
