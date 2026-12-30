#pragma once
// CPU-native Q2_G32_SYM format: 2.25 bpw effective (9 bytes per 32 weights).
// Clean-room Apache-2.0. Symmetric 4-level Lloyd-Max Gaussian codebook with
// OCP FP8 E4M3FN group scales. High-throughput AVX2+FMA fused GEMV kernel.

#include "exl3_math.hpp"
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

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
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

// --- Trans-quantizer: EXL3 blob -> Q2_G32_SYM (offline load-time repack) ---
// Decodes EXL3 trellis to FP32 then re-quantizes to Q2_G32.

inline void transquant_exl3_to_q2_g32(const uint32_t* trellis, const uint16_t* suh,
                                       const uint16_t* svh, uint32_t N, uint32_t K,
                                       int bits_x2, uint8_t* q2_dst) noexcept {
    std::vector<float> fp32_mat(static_cast<size_t>(N) * K, 0.0f);

#if !defined(WARPGRID_NO_CUDA) || defined(__AVX2__)
    // Use whatever GEMV path is available to decode the trellis
#endif

    // Simple scalar decode path
    const uint32_t tiles_k = K / 16u;
    const uint32_t tiles_n = N / 16u;
    const size_t tw = static_cast<size_t>(ink::exl3_tile_words(static_cast<uint32_t>(bits_x2)));

    for (uint32_t tk = 0; tk < tiles_k; ++tk) {
        for (uint32_t tn = 0; tn < tiles_n; ++tn) {
            float tile[16][16];
            ink::exl3_decode_tile_cpu(trellis + (static_cast<size_t>(tk) * tiles_n + tn) * tw,
                                     bits_x2, tile);
            for (int r = 0; r < 16; ++r) {
                float su = ink::exl3_f16_bits_to_f32(suh[tk * 16u + static_cast<uint32_t>(r)]);
                for (int c = 0; c < 16; ++c) {
                    float sv = ink::exl3_f16_bits_to_f32(svh[tn * 16u + static_cast<uint32_t>(c)]);
                    fp32_mat[static_cast<size_t>(tn * 16u + static_cast<uint32_t>(c)) * K +
                             static_cast<size_t>(tk * 16u + static_cast<uint32_t>(r))] = tile[r][c] * su * sv;
                }
            }
        }
    }
    quantize_f32_to_q2_g32(fp32_mat.data(), N, K, q2_dst);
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
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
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
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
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
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    q2_g32_gemv_cpu_avx2(w_q2, N, K, x, M, y, y_stride);
#else
    q2_g32_gemv_cpu_scalar(w_q2, N, K, x, M, y, y_stride);
#endif
}

// --- Threaded GEMV: splits rows across threads (preserves [M x N] stride for M > 1) ---

inline void q2_g32_gemv_threaded(const uint8_t* w_q2, uint32_t N, uint32_t K,
                                  const float* x, uint32_t M, float* y,
                                  int n_threads) noexcept {
    if (n_threads <= 1) {
        q2_g32_gemv_dispatch(w_q2, N, K, x, M, y, N);
        return;
    }

    const size_t row_bytes = q2_g32_row_bytes(K);
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_threads - 1));

    for (int tid = 0; tid < n_threads; ++tid) {
        uint32_t row_begin = static_cast<uint32_t>((static_cast<uint64_t>(N) * tid) / n_threads);
        uint32_t row_end = static_cast<uint32_t>((static_cast<uint64_t>(N) * (tid + 1)) / n_threads);
        if (row_begin >= row_end) continue;

        auto work = [=]() {
            q2_g32_gemv_dispatch(w_q2 + static_cast<size_t>(row_begin) * row_bytes,
                                row_end - row_begin, K, x, M,
                                y + row_begin, N);
        };

        if (tid < n_threads - 1) {
            threads.emplace_back(work);
        } else {
            work();
        }
    }
    for (auto& t : threads) t.join();
}

// Note: threaded y output layout is [M x N] with y offset by row_begin columns.
// The caller must handle output layout appropriately. For the full-matrix case
// the simpler per-row offset works because y[m*N + row] is contiguous in row.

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

    explicit DsQ2CpuMoeExecutor(int num_threads = 0) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw <= 0) hw = 4;
        if (num_threads <= 0) num_threads = std::min(16, std::max(2, hw / 2));
        num_threads_ = std::max(1, std::min(num_threads, 64));
        if (num_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(num_threads_ - 1));
            for (int tid = 1; tid < num_threads_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~DsQ2CpuMoeExecutor() {
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; ++gen_; }
        cv_.notify_all();
        for (auto& t : workers_) { if (t.joinable()) t.join(); }
    }

    DsQ2CpuMoeExecutor(const DsQ2CpuMoeExecutor&) = delete;
    DsQ2CpuMoeExecutor& operator=(const DsQ2CpuMoeExecutor&) = delete;

    int num_threads() const noexcept { return num_threads_; }
    const Stats& stats() const noexcept { return stats_; }

    void execute(const float* x_f32, int T, int hidden,
                 const ExpertTask* tasks, int n_tasks,
                 float* out_hidden) {
        if (n_tasks <= 0 || T <= 0 || hidden <= 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();

        cur_x_ = x_f32;
        cur_T_ = T;
        cur_hidden_ = hidden;
        cur_tasks_ = tasks;
        cur_n_tasks_ = n_tasks;
        cur_out_ = out_hidden;

        uint32_t max_inter = 0;
        for (int i = 0; i < n_tasks; ++i) {
            max_inter = std::max(max_inter, tasks[i].view.intermediate);
        }
        cur_max_inter_ = static_cast<int>(max_inter);
        const size_t act_need = static_cast<size_t>(n_tasks) * max_inter;
        if (act_buf_.size() < act_need) act_buf_.resize(act_need);

        run_parallel(1);
        run_parallel(2);

        auto t1 = std::chrono::high_resolution_clock::now();
        stats_.experts_executed += static_cast<uint64_t>(n_tasks);
        stats_.total_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    }

private:
    void run_phase(int phase, int tid) noexcept {
        const int n = cur_n_tasks_;
        const int begin = (n * tid) / num_threads_;
        const int end = (n * (tid + 1)) / num_threads_;

        if (phase == 1) {
            for (int t = begin; t < end; ++t) {
                const auto& task = cur_tasks_[t];
                const auto& v = task.view;
                if (!v.valid()) continue;
                const uint32_t inter = v.intermediate;
                const uint32_t K = v.hidden;
                const float* xp = cur_x_ + static_cast<size_t>(task.token_idx) * K;
                float* act = act_buf_.data() + static_cast<size_t>(t) * cur_max_inter_;

                std::vector<float> gate_out(inter, 0.0f);
                std::vector<float> up_out(inter, 0.0f);

                q2_g32_gemv_dispatch(v.gate_q2, inter, K, xp, 1, gate_out.data());
                q2_g32_gemv_dispatch(v.up_q2, inter, K, xp, 1, up_out.data());

                for (uint32_t i = 0; i < inter; ++i) {
                    act[i] = q2_silu_f32(gate_out[i]) * up_out[i];
                }
            }
        } else {
            for (int t = begin; t < end; ++t) {
                const auto& task = cur_tasks_[t];
                const auto& v = task.view;
                if (!v.valid()) continue;
                const uint32_t K = v.hidden;
                const uint32_t inter = v.intermediate;
                const float* act = act_buf_.data() + static_cast<size_t>(t) * cur_max_inter_;
                float* out = cur_out_ + static_cast<size_t>(task.token_idx) * K;

                std::vector<float> down_out(K, 0.0f);
                q2_g32_gemv_dispatch(v.down_q2, K, inter, act, 1, down_out.data());

                const float w = task.route_weight;
                for (uint32_t d = 0; d < K; ++d) {
                    out[d] += down_out[d] * w;
                }
            }
        }
    }

    void run_parallel(int phase) noexcept {
        if (num_threads_ <= 1) { run_phase(phase, 0); return; }
        cur_phase_.store(phase, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        { std::lock_guard<std::mutex> lk(mu_); }
        cv_.notify_all();
        run_phase(phase, 0);
        while (done_count_.load(std::memory_order_acquire) < num_threads_ - 1) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
        }
    }

    void worker_loop(int tid) noexcept {
        uint64_t my_gen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                for (int sp = 0; sp < 2000; ++sp) {
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen) break;
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
            }
            if (g == my_gen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return gen_.load(std::memory_order_seq_cst) != my_gen || stop_;
                });
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_) return;
            my_gen = g;
            run_phase(cur_phase_.load(std::memory_order_relaxed), tid);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> cur_phase_{0};
    std::atomic<int> done_count_{0};
    bool stop_ = false;
    Stats stats_{};

    const float* cur_x_ = nullptr;
    int cur_T_ = 0;
    int cur_hidden_ = 0;
    const ExpertTask* cur_tasks_ = nullptr;
    int cur_n_tasks_ = 0;
    int cur_max_inter_ = 0;
    float* cur_out_ = nullptr;
    std::vector<float> act_buf_;
};

} // namespace ink
