#pragma once
// Zero-dependency GGUF v2/v3 reader + GGML block (de)quantization for WarpGrid.
//
// - Memory-mapped, read-only, bounds-checked against truncated/malformed files.
// - KV metadata: all scalar types, strings and (nested-free) arrays.
// - Tensor directory with alignment handling and per-tensor byte-range validation.
// - Row dequantization + fused dot products for F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K,
//   Q6_K (AVX2/FMA fast paths on x86_64 when compiled with -mavx2 -mfma, portable scalar fallback).
// - Reference quantizers for Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K (used by tests and the INT8/INT4 KV cache).
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define WG_GGUF_AVX2 1
#else
#define WG_GGUF_AVX2 0
#endif
// AVX-VNNI (vpdpbusd, Alder/Raptor Lake+): compiled into separate target("avxvnni") kernels and picked at
// runtime, so an -mavx2 binary still runs on AVX2-only CPUs.
#if WG_GGUF_AVX2 && defined(__x86_64__) && \
    ((defined(__clang__) && __clang_major__ >= 13) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11))
#define WG_GGUF_VNNI 1
#if defined(__clang__)
#include <cpuid.h>
#endif
#else
#define WG_GGUF_VNNI 0
#endif

namespace ink {
namespace gguf {

// ---------------------------------------------------------------------------
// GGML tensor types (subset of ggml.h ids that we can size; compute support is narrower)
// ---------------------------------------------------------------------------
enum GgmlType : uint32_t {
    GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3, GGML_Q5_0 = 6, GGML_Q5_1 = 7,
    GGML_Q8_0 = 8, GGML_Q8_1 = 9, GGML_Q2_K = 10, GGML_Q3_K = 11, GGML_Q4_K = 12, GGML_Q5_K = 13,
    GGML_Q6_K = 14, GGML_Q8_K = 15, GGML_I8 = 24, GGML_I16 = 25, GGML_I32 = 26, GGML_I64 = 27,
    GGML_F64 = 28, GGML_BF16 = 30,
};

constexpr int QK_K = 256;
constexpr int QK8_0 = 32;
constexpr int QK4_0 = 32;
constexpr size_t kQ8_0Bytes = 2 + 32;
constexpr size_t kQ4_0Bytes = 2 + 16;
constexpr size_t kQ4_1Bytes = 2 + 2 + 16;     // d, m, qs[16]
constexpr size_t kQ5_0Bytes = 2 + 4 + 16;     // d, qh[4], qs[16]
constexpr size_t kQ5_1Bytes = 2 + 2 + 4 + 16; // d, m, qh[4], qs[16]
constexpr size_t kQ4_KBytes = 2 + 2 + 12 + 128;
constexpr size_t kQ5_KBytes = 2 + 2 + 12 + 32 + 128;
constexpr size_t kQ6_KBytes = 128 + 64 + 16 + 2;

struct TypeTraits { int block = 0; size_t bytes = 0; const char* name = "?"; };

inline TypeTraits type_traits(uint32_t t) {
    switch (t) {
        case GGML_F32:  return {1, 4, "F32"};
        case GGML_F16:  return {1, 2, "F16"};
        case GGML_BF16: return {1, 2, "BF16"};
        case GGML_Q4_0: return {32, kQ4_0Bytes, "Q4_0"};
        case GGML_Q4_1: return {32, kQ4_1Bytes, "Q4_1"};
        case GGML_Q5_0: return {32, kQ5_0Bytes, "Q5_0"};
        case GGML_Q5_1: return {32, kQ5_1Bytes, "Q5_1"};
        case GGML_Q8_0: return {32, kQ8_0Bytes, "Q8_0"};
        case GGML_Q8_1: return {32, 36, "Q8_1"};
        case GGML_Q2_K: return {256, 84, "Q2_K"};
        case GGML_Q3_K: return {256, 110, "Q3_K"};
        case GGML_Q4_K: return {256, kQ4_KBytes, "Q4_K"};
        case GGML_Q5_K: return {256, kQ5_KBytes, "Q5_K"};
        case GGML_Q6_K: return {256, kQ6_KBytes, "Q6_K"};
        case GGML_Q8_K: return {256, 292, "Q8_K"};
        case GGML_I8:   return {1, 1, "I8"};
        case GGML_I16:  return {1, 2, "I16"};
        case GGML_I32:  return {1, 4, "I32"};
        case GGML_I64:  return {1, 8, "I64"};
        case GGML_F64:  return {1, 8, "F64"};
        default:        return {};
    }
}

// Types the CPU engine can dequantize / dot.
inline bool type_supported_compute(uint32_t t) {
    return t == GGML_F32 || t == GGML_F16 || t == GGML_BF16 || t == GGML_Q8_0 || t == GGML_Q4_0 ||
           t == GGML_Q4_1 || t == GGML_Q5_0 || t == GGML_Q5_1 || t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K;
}

// Bytes for a row of `n` elements (n must be a multiple of the block size).
inline size_t row_bytes(uint32_t t, int64_t n) {
    TypeTraits tt = type_traits(t);
    if (tt.block == 0 || n < 0 || n % tt.block != 0) return 0;
    return (size_t)(n / tt.block) * tt.bytes;
}

// ---------------------------------------------------------------------------
// Scalar conversions
// ---------------------------------------------------------------------------
inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return (uint16_t)(sign | half);
    }
    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return (uint16_t)half;
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((x >> 16) | 0x40u);
    uint32_t lsb = (x >> 16) & 1u;
    return (uint16_t)((x + 0x7FFFu + lsb) >> 16);
}

inline uint16_t rd_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline float rd_f16(const uint8_t* p) { return fp16_to_f32(rd_u16(p)); }

// Checked double -> int64: false (and `out` untouched) for NaN, +-inf and values outside [INT64_MIN, INT64_MAX]
// (a plain cast is undefined behaviour there). Truncates toward zero like the cast.
inline bool f64_to_i64_checked(double f, int64_t& out) {
    // 2^63 is exactly representable; every double < 2^63 and >= -2^63 converts without overflow.
    constexpr double kTwo63 = 9223372036854775808.0;
    if (!std::isfinite(f) || f >= kTwo63 || f < -kTwo63) return false;
    out = (int64_t)f;
    return true;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// ---------------------------------------------------------------------------
// Block dequantization (scalar reference; also used by the AVX2 paths per sub-block)
// ---------------------------------------------------------------------------
inline void dequant_block_q8_0(const uint8_t* b, float* y) {
    float d = rd_f16(b);
    const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
    for (int j = 0; j < 32; ++j) y[j] = d * (float)qs[j];
}

inline void dequant_block_q4_0(const uint8_t* b, float* y) {
    float d = rd_f16(b);
    const uint8_t* qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        y[j] = d * (float)((int)(qs[j] & 0xF) - 8);
        y[j + 16] = d * (float)((int)(qs[j] >> 4) - 8);
    }
}

// Q4_1: y = q * d + m, q in 0..15 (low nibbles -> elements 0..15, high nibbles -> 16..31)
inline void dequant_block_q4_1(const uint8_t* b, float* y) {
    float d = rd_f16(b), m = rd_f16(b + 2);
    const uint8_t* qs = b + 4;
    for (int j = 0; j < 16; ++j) {
        y[j] = (float)(qs[j] & 0xF) * d + m;
        y[j + 16] = (float)(qs[j] >> 4) * d + m;
    }
}

// Q5_0 / Q5_1: 5-bit q = nibble | (bit e of qh) << 4 for element e; Q5_0: y = (q - 16) * d, Q5_1: y = q * d + m
inline void dequant_block_q5_0(const uint8_t* b, float* y) {
    float d = rd_f16(b);
    uint32_t qh;
    std::memcpy(&qh, b + 2, 4);
    const uint8_t* qs = b + 6;
    for (int j = 0; j < 16; ++j) {
        int q0 = (int)((qs[j] & 0xF) | (((qh >> j) & 1u) << 4));
        int q1 = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4));
        y[j] = (float)(q0 - 16) * d;
        y[j + 16] = (float)(q1 - 16) * d;
    }
}

inline void dequant_block_q5_1(const uint8_t* b, float* y) {
    float d = rd_f16(b), m = rd_f16(b + 2);
    uint32_t qh;
    std::memcpy(&qh, b + 4, 4);
    const uint8_t* qs = b + 8;
    for (int j = 0; j < 16; ++j) {
        int q0 = (int)((qs[j] & 0xF) | (((qh >> j) & 1u) << 4));
        int q1 = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4));
        y[j] = (float)q0 * d + m;
        y[j + 16] = (float)q1 * d + m;
    }
}

inline void dequant_block_q4_k(const uint8_t* b, float* y) {
    float d = rd_f16(b), dmin = rd_f16(b + 2);
    const uint8_t* scales = b + 4;
    const uint8_t* q = b + 16;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, sc, m);
        float d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

inline void dequant_block_q5_k(const uint8_t* b, float* y) {
    float d = rd_f16(b), dmin = rd_f16(b + 2);
    const uint8_t* scales = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* ql = b + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, sc, m);
        float d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t)(u1 << 2);
        u2 = (uint8_t)(u2 << 2);
    }
}

inline void dequant_block_q6_k(const uint8_t* b, float* y) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    float d = rd_f16(b + 208);
    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * (float)sc[is + 0] * (float)q1;
            y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3;
            y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// Dequantize `n` elements (multiple of block size) of a row of type `t` into y.
inline void dequant_row(uint32_t t, const void* src, float* y, int64_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    switch (t) {
        case GGML_F32: std::memcpy(y, p, (size_t)n * 4); return;
        case GGML_F16: for (int64_t i = 0; i < n; ++i) y[i] = rd_f16(p + 2 * i); return;
        case GGML_BF16: for (int64_t i = 0; i < n; ++i) y[i] = bf16_to_f32(rd_u16(p + 2 * i)); return;
        case GGML_Q8_0: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q8_0(p + i * kQ8_0Bytes, y + i * 32); return;
        case GGML_Q4_0: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q4_0(p + i * kQ4_0Bytes, y + i * 32); return;
        case GGML_Q4_1: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q4_1(p + i * kQ4_1Bytes, y + i * 32); return;
        case GGML_Q5_0: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q5_0(p + i * kQ5_0Bytes, y + i * 32); return;
        case GGML_Q5_1: for (int64_t i = 0; i < n / 32; ++i) dequant_block_q5_1(p + i * kQ5_1Bytes, y + i * 32); return;
        case GGML_Q4_K: for (int64_t i = 0; i < n / QK_K; ++i) dequant_block_q4_k(p + i * kQ4_KBytes, y + i * QK_K); return;
        case GGML_Q5_K: for (int64_t i = 0; i < n / QK_K; ++i) dequant_block_q5_k(p + i * kQ5_KBytes, y + i * QK_K); return;
        case GGML_Q6_K: for (int64_t i = 0; i < n / QK_K; ++i) dequant_block_q6_k(p + i * kQ6_KBytes, y + i * QK_K); return;
        default: throw std::runtime_error(std::string("gguf: dequant unsupported for type ") + type_traits(t).name);
    }
}

// ---------------------------------------------------------------------------
// Dot products: dot(row of type t, x f32) over n elements
// ---------------------------------------------------------------------------
#if WG_GGUF_AVX2
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
// 8 int8 -> 8 floats
inline __m256 i8x8_to_ps(const int8_t* p) {
    __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}
inline __m256 u8x8_to_ps(const uint8_t* p) {
    __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
}
// sum_{i<32} w[i]*x[i] where w is 32 int-ish values held as uint8 (0..63) or int8
inline __m256 fma_u8x32(const uint8_t* q, const float* x, __m256 acc) {
    acc = _mm256_fmadd_ps(u8x8_to_ps(q + 0), _mm256_loadu_ps(x + 0), acc);
    acc = _mm256_fmadd_ps(u8x8_to_ps(q + 8), _mm256_loadu_ps(x + 8), acc);
    acc = _mm256_fmadd_ps(u8x8_to_ps(q + 16), _mm256_loadu_ps(x + 16), acc);
    acc = _mm256_fmadd_ps(u8x8_to_ps(q + 24), _mm256_loadu_ps(x + 24), acc);
    return acc;
}
inline __m256 fma_i8x32(const int8_t* q, const float* x, __m256 acc) {
    acc = _mm256_fmadd_ps(i8x8_to_ps(q + 0), _mm256_loadu_ps(x + 0), acc);
    acc = _mm256_fmadd_ps(i8x8_to_ps(q + 8), _mm256_loadu_ps(x + 8), acc);
    acc = _mm256_fmadd_ps(i8x8_to_ps(q + 16), _mm256_loadu_ps(x + 16), acc);
    acc = _mm256_fmadd_ps(i8x8_to_ps(q + 24), _mm256_loadu_ps(x + 24), acc);
    return acc;
}
inline float sum32(const float* x) {
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(x + 8)),
                             _mm256_add_ps(_mm256_loadu_ps(x + 16), _mm256_loadu_ps(x + 24)));
    return hsum256(s);
}
// 16 packed nibble bytes -> 32 bytes in GGML order (low nibbles = elements 0..15, high = 16..31)
inline __m256i unpack_nibbles32(const uint8_t* qs) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m4), _mm_and_si128(v, m4));
}
// 32 bits (little-endian qh) -> 32 bytes, 0x10 where bit e is set (the 5th bit of element e)
inline __m256i qh_bits_to_0x10(const uint8_t* qh4) {
    uint32_t x32;
    std::memcpy(&x32, qh4, 4);
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL, 0x0101010101010101LL, 0);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int)x32), shuf);
    const __m256i bit = _mm256_set1_epi64x(0x8040201008040201LL);
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit), bit), _mm256_set1_epi8(0x10));
}
// sum_{i<32} q[i] * x[i] for 32 unsigned byte values held in a __m256i
// (same FMA order as fma_u8x32, so results are bit-identical to the byte-array path)
inline float dot_u8x32_ps(__m256i q, const float* x) {
    const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
    __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), _mm256_loadu_ps(x + 0));
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(x + 8), acc);
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), _mm256_loadu_ps(x + 16), acc);
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(x + 24), acc);
    return hsum256(acc);
}
#endif

inline float dot_f32(const float* a, const float* b, int64_t n) {
    int64_t i = 0;
    float s = 0.0f;
#if WG_GGUF_AVX2
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    s = hsum256(_mm256_add_ps(acc0, acc1));
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline float vec_dot_q8_0(const uint8_t* p, const float* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / 32; ++b, p += kQ8_0Bytes, x += 32) {
        float d = rd_f16(p);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
#if WG_GGUF_AVX2
        s += d * hsum256(fma_i8x32(qs, x, _mm256_setzero_ps()));
#else
        float a = 0.0f;
        for (int j = 0; j < 32; ++j) a += (float)qs[j] * x[j];
        s += d * a;
#endif
    }
    return s;
}

inline float vec_dot_q4_0(const uint8_t* p, const float* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / 32; ++b, p += kQ4_0Bytes, x += 32) {
        float d = rd_f16(p);
        const uint8_t* qs = p + 2;
#if WG_GGUF_AVX2
        float a = dot_u8x32_ps(unpack_nibbles32(qs), x) - 8.0f * sum32(x);
#else
        float a = 0.0f;
        for (int j = 0; j < 16; ++j) a += (float)((int)(qs[j] & 0xF) - 8) * x[j] + (float)((int)(qs[j] >> 4) - 8) * x[j + 16];
#endif
        s += d * a;
    }
    return s;
}

// Q4_1 / Q5_1: dot = d * sum(q x) + m * sum(x); Q5_0: dot = d * (sum(q x) - 16 sum(x)), q unsigned 0..31.
template <int kKind> // 0 = Q4_1, 1 = Q5_0, 2 = Q5_1
inline float vec_dot_legacy_qm(const uint8_t* p, const float* x, int64_t n) {
    constexpr size_t kBytes = kKind == 0 ? kQ4_1Bytes : kKind == 1 ? kQ5_0Bytes : kQ5_1Bytes;
    constexpr bool kHasMin = kKind != 1;
    constexpr bool kHasHigh = kKind != 0;
    constexpr int kQsOff = kKind == 0 ? 4 : kKind == 1 ? 6 : 8;
    constexpr int kQhOff = kKind == 1 ? 2 : 4;
    float s = 0.0f;
    for (int64_t b = 0; b < n / 32; ++b, p += kBytes, x += 32) {
        const float d = rd_f16(p);
        const uint8_t* qs = p + kQsOff;
#if WG_GGUF_AVX2
        __m256i q = unpack_nibbles32(qs);
        if (kHasHigh) q = _mm256_or_si256(q, qh_bits_to_0x10(p + kQhOff));
        const float a = dot_u8x32_ps(q, x);
        const float sx = sum32(x);
#else
        uint32_t qh = 0;
        if (kHasHigh) std::memcpy(&qh, p + kQhOff, 4);
        float a = 0.0f, sx = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint32_t q0 = (uint32_t)(qs[j] & 0xF) | (kHasHigh ? ((qh >> j) & 1u) << 4 : 0u);
            const uint32_t q1 = (uint32_t)(qs[j] >> 4) | (kHasHigh ? ((qh >> (j + 16)) & 1u) << 4 : 0u);
            a += (float)q0 * x[j] + (float)q1 * x[j + 16];
            sx += x[j] + x[j + 16];
        }
#endif
        if (kHasMin) s += d * a + rd_f16(p + 2) * sx;
        else s += d * (a - 16.0f * sx);
    }
    return s;
}

// Shared Q4_K/Q5_K kernel: 8 sub-blocks of 32 with 6-bit scale/min; q values 0..15 (+16 for Q5 high bit)
template <bool kQ5>
inline float vec_dot_qk_45(const uint8_t* p, const float* x, int64_t n) {
    constexpr size_t kBytes = kQ5 ? kQ5_KBytes : kQ4_KBytes;
    float s = 0.0f;
    for (int64_t b = 0; b < n / QK_K; ++b, p += kBytes, x += QK_K) {
        float d = rd_f16(p), dmin = rd_f16(p + 2);
        const uint8_t* scales = p + 4;
        const uint8_t* qh = kQ5 ? p + 16 : nullptr;
        const uint8_t* q = kQ5 ? p + 48 : p + 16;
        float acc_sc = 0.0f, acc_min = 0.0f;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j, scales, sc0, m0);
            get_scale_min_k4(2 * j + 1, scales, sc1, m1);
            const float* x0 = x + 64 * j;
            const float* x1 = x0 + 32;
            uint8_t v0[32], v1[32];
            for (int l = 0; l < 32; ++l) {
                v0[l] = (uint8_t)(q[l] & 0xF);
                v1[l] = (uint8_t)(q[l] >> 4);
                if (kQ5) {
                    if (qh[l] & (1u << (2 * j))) v0[l] = (uint8_t)(v0[l] + 16);
                    if (qh[l] & (2u << (2 * j))) v1[l] = (uint8_t)(v1[l] + 16);
                }
            }
#if WG_GGUF_AVX2
            float a0 = hsum256(fma_u8x32(v0, x0, _mm256_setzero_ps()));
            float a1 = hsum256(fma_u8x32(v1, x1, _mm256_setzero_ps()));
            float s0 = sum32(x0), s1 = sum32(x1);
#else
            float a0 = 0, a1 = 0, s0 = 0, s1 = 0;
            for (int l = 0; l < 32; ++l) { a0 += v0[l] * x0[l]; a1 += v1[l] * x1[l]; s0 += x0[l]; s1 += x1[l]; }
#endif
            acc_sc += (float)sc0 * a0 + (float)sc1 * a1;
            acc_min += (float)m0 * s0 + (float)m1 * s1;
            q += 32;
        }
        s += d * acc_sc - dmin * acc_min;
    }
    return s;
}

inline float vec_dot_q6_k(const uint8_t* p, const float* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / QK_K; ++b, p += kQ6_KBytes, x += QK_K) {
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
        float d = rd_f16(p + 208);
        float acc = 0.0f;
        for (int half = 0; half < 2; ++half) {
            int8_t v[4][32];
            for (int l = 0; l < 32; ++l) {
                v[0][l] = (int8_t)((int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                v[1][l] = (int8_t)((int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                v[2][l] = (int8_t)((int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                v[3][l] = (int8_t)((int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            for (int g = 0; g < 4; ++g) {
                const float* xg = x + 128 * half + 32 * g;
                // 16-element sub-blocks: scale index is = 2*g + (l >= 16)
#if WG_GGUF_AVX2
                __m256 a0 = _mm256_fmadd_ps(i8x8_to_ps(v[g] + 0), _mm256_loadu_ps(xg + 0),
                                            _mm256_mul_ps(i8x8_to_ps(v[g] + 8), _mm256_loadu_ps(xg + 8)));
                __m256 a1 = _mm256_fmadd_ps(i8x8_to_ps(v[g] + 16), _mm256_loadu_ps(xg + 16),
                                            _mm256_mul_ps(i8x8_to_ps(v[g] + 24), _mm256_loadu_ps(xg + 24)));
                acc += (float)sc[2 * g + 0] * hsum256(a0) + (float)sc[2 * g + 1] * hsum256(a1);
#else
                float a0 = 0, a1 = 0;
                for (int l = 0; l < 16; ++l) { a0 += v[g][l] * xg[l]; a1 += v[g][l + 16] * xg[l + 16]; }
                acc += (float)sc[2 * g + 0] * a0 + (float)sc[2 * g + 1] * a1;
#endif
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        s += d * acc;
    }
    return s;
}

inline float vec_dot_f16(const uint8_t* p, const float* x, int64_t n) {
    int64_t i = 0;
    float s = 0.0f;
#if WG_GGUF_AVX2 && defined(__F16C__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 w = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * i)));
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), acc);
    }
    s = hsum256(acc);
#endif
    for (; i < n; ++i) s += rd_f16(p + 2 * i) * x[i];
    return s;
}

inline float vec_dot_bf16(const uint8_t* p, const float* x, int64_t n) {
    int64_t i = 0;
    float s = 0.0f;
#if WG_GGUF_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * i));
        __m256 w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), acc);
    }
    s = hsum256(acc);
#endif
    for (; i < n; ++i) s += bf16_to_f32(rd_u16(p + 2 * i)) * x[i];
    return s;
}

// dot(row, x) for a row of `n` elements of type `t`.
inline float vec_dot(uint32_t t, const void* row, const float* x, int64_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(row);
    switch (t) {
        case GGML_F32: return dot_f32(reinterpret_cast<const float*>(p), x, n);
        case GGML_F16: return vec_dot_f16(p, x, n);
        case GGML_BF16: return vec_dot_bf16(p, x, n);
        case GGML_Q8_0: return vec_dot_q8_0(p, x, n);
        case GGML_Q4_0: return vec_dot_q4_0(p, x, n);
        case GGML_Q4_1: return vec_dot_legacy_qm<0>(p, x, n);
        case GGML_Q5_0: return vec_dot_legacy_qm<1>(p, x, n);
        case GGML_Q5_1: return vec_dot_legacy_qm<2>(p, x, n);
        case GGML_Q4_K: return vec_dot_qk_45<false>(p, x, n);
        case GGML_Q5_K: return vec_dot_qk_45<true>(p, x, n);
        case GGML_Q6_K: return vec_dot_q6_k(p, x, n);
        default: throw std::runtime_error(std::string("gguf: vec_dot unsupported for type ") + type_traits(t).name);
    }
}

// ---------------------------------------------------------------------------
// Integer matmul path (weights Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K).
//
// Activations are quantized ONCE per matmul input to Q8_0-style blocks (32 x int8 + fp32 scale d + fp32
// s = d * sum(q)). Each weight block is decoded once into 32 bytes and dotted against NT (1..4) activation
// rows with u8 x s8 -> s32 products: vpmaddubsw + vpmaddwd (AVX2) or a single vpdpbusd (AVX-VNNI). Signed
// weights use the sign trick (|w| x sign(y, w)). The exact per-block int32 lanes are scaled into 8 fp32
// lanes per token and reduced with ONE horizontal sum per (row, token).
//
// Invariants (tested): AVX2 and AVX-VNNI kernels are bit-identical (exact integer lanes, same fp32 op
// sequence); the NT-token tile result for each token is bit-identical to NT = 1, so prefill tiling and
// batched decode never change a token's numbers. No int16 saturation: |w| <= 128, |y| <= 127 (Q8_0 pairs
// reach 32512 < 32767), every other format is smaller.
// ---------------------------------------------------------------------------
struct Q8ActRow {
    const int8_t* q = nullptr; // [K] quantized activations
    const float* d = nullptr;  // [K / 32] block scales
    const float* s = nullptr;  // [K / 32] d * sum(q) of the block (min / offset terms)
};

inline float f16_scale(const uint8_t* p) {
#if defined(__F16C__)
    return _cvtsh_ss(rd_u16(p));
#else
    return rd_f16(p);
#endif
}

// Rare path of the activation quantizer, shared by the scalar and AVX2 paths so every ISA sees the same
// bytes: a block with any NaN / +-Inf element, or with amax so small that 127 / amax overflows. Nothing
// non-finite is ever converted to int. Non-finite block -> q = 0, s = 0, d = NaN: the NaN reaches every
// dot product that reads the block (d multiplies the block's integer sum), identically on scalar / AVX2 /
// AVX-VNNI. Tiny finite block -> round-half-even(x / amax * 127), clamped to [-127, 127].
inline void quantize_act_block_q8_special(const float* x, int8_t* q, float* d, float* s) {
    bool finite = true;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(x[j]);
        finite = finite && a <= std::numeric_limits<float>::max(); // false for NaN and Inf
        amax = std::max(amax, a);
    }
    if (!finite) {
        std::memset(q, 0, 32);
        *d = std::numeric_limits<float>::quiet_NaN();
        *s = 0.0f;
        return;
    }
    int isum = 0;
    for (int j = 0; j < 32; ++j) {
        const int v = amax > 0.0f ? std::clamp((int)std::nearbyint(x[j] / amax * 127.0f), -127, 127) : 0;
        q[j] = (int8_t)v;
        isum += v;
    }
    *d = amax / 127.0f;
    *s = *d * (float)isum;
}

// Portable path for one 32-element block (also the reference the AVX2 path must match byte for byte).
inline void quantize_act_block_q8_scalar(const float* x, int8_t* q, float* d, float* s) {
    bool finite = true;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(x[j]);
        finite = finite && a <= std::numeric_limits<float>::max();
        amax = std::max(amax, a);
    }
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (!finite || !(id <= std::numeric_limits<float>::max())) {
        quantize_act_block_q8_special(x, q, d, s);
        return;
    }
    int isum = 0;
    for (int j = 0; j < 32; ++j) {
        const int v = std::clamp((int)std::nearbyint(x[j] * id), -127, 127);
        q[j] = (int8_t)v;
        isum += v;
    }
    *d = amax / 127.0f;
    *s = *d * (float)isum;
}

// Quantize one activation row of K (multiple of 32) floats: d = amax / 127, q = round-half-even(x * 127 / amax).
// The AVX2 and scalar paths produce identical bytes / scales. Finite block with finite 127 / amax: every
// |x * id| <= 127 * (1 + 2^-23)^2, so the AVX2 conversion lands in [-127, 127] without a clamp. Anything else
// (NaN / Inf, or a subnormal-scale amax) takes quantize_act_block_q8_special on both paths.
inline void quantize_act_row_q8(const float* x, int64_t K, int8_t* q, float* d, float* s) {
    for (int64_t b = 0; b < K / 32; ++b, x += 32, q += 32) {
#if WG_GGUF_AVX2
        const __m256 sign = _mm256_set1_ps(-0.0f);
        const __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8), v2 = _mm256_loadu_ps(x + 16),
                     v3 = _mm256_loadu_ps(x + 24);
        const __m256 a0 = _mm256_andnot_ps(sign, v0), a1 = _mm256_andnot_ps(sign, v1),
                     a2 = _mm256_andnot_ps(sign, v2), a3 = _mm256_andnot_ps(sign, v3);
        // maxps drops NaN, so finiteness is checked on its own: |x| > FLT_MAX or unordered (NaN / Inf).
        const __m256 big = _mm256_set1_ps(std::numeric_limits<float>::max());
        const __m256 bad = _mm256_or_ps(
            _mm256_or_ps(_mm256_cmp_ps(a0, big, _CMP_NLE_UQ), _mm256_cmp_ps(a1, big, _CMP_NLE_UQ)),
            _mm256_or_ps(_mm256_cmp_ps(a2, big, _CMP_NLE_UQ), _mm256_cmp_ps(a3, big, _CMP_NLE_UQ)));
        __m256 mx = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        if (_mm256_movemask_ps(bad) != 0 || !(id <= std::numeric_limits<float>::max())) {
            quantize_act_block_q8_special(x, q, d + b, s + b);
            continue;
        }
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid)), i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid)), i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
        __m256i sum = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        s4 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        s4 = _mm_add_epi32(s4, _mm_srli_si128(s4, 4));
        const int isum = _mm_cvtsi128_si32(s4);
        __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), p);
        d[b] = amax / 127.0f;
        s[b] = d[b] * (float)isum;
#else
        quantize_act_block_q8_scalar(x, q, d + b, s + b);
#endif
    }
}

// T rows of K activations, quantized once and shared by every matmul that reads the same input.
class Q8ActBuffer {
public:
    void resize(int T, int64_t K) {
        T_ = T;
        K_ = K;
        q_.resize((size_t)T * (size_t)K);
        d_.resize((size_t)T * (size_t)(K / 32));
        s_.resize(d_.size());
    }
    // Quantize rows [t0, t1) of x ([T, K] row-major); resize() first.
    void quantize_rows(const float* x, int t0, int t1) {
        const size_t nb = (size_t)(K_ / 32);
        for (int t = t0; t < t1; ++t) {
            quantize_act_row_q8(x + (size_t)t * K_, K_, q_.data() + (size_t)t * K_, d_.data() + (size_t)t * nb,
                                s_.data() + (size_t)t * nb);
        }
    }
    void quantize(const float* x, int T, int64_t K) {
        resize(T, K);
        quantize_rows(x, 0, T);
    }
    Q8ActRow row(int t) const {
        const size_t nb = (size_t)(K_ / 32);
        return {q_.data() + (size_t)t * K_, d_.data() + (size_t)t * nb, s_.data() + (size_t)t * nb};
    }
    int T() const { return T_; }
    int64_t K() const { return K_; }

private:
    std::vector<int8_t> q_;
    std::vector<float> d_, s_;
    int T_ = 0;
    int64_t K_ = 0;
};

inline bool q8_dot_supported(uint32_t t) {
    return t == GGML_Q4_0 || t == GGML_Q4_1 || t == GGML_Q5_0 || t == GGML_Q5_1 || t == GGML_Q8_0 ||
           t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K;
}

// Portable reference for one (row, token): same integer sums, scalar fp32 accumulation. Never inlined so
// every caller (any tile width) runs the exact same instruction sequence.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline float q8_dot_scalar(uint32_t type, const uint8_t* row, const Q8ActRow& x, int64_t K) {
    float acc = 0.0f, mins = 0.0f;
    int w[32];
    if (type == GGML_Q4_K || type == GGML_Q5_K) {
        const bool q5 = type == GGML_Q5_K;
        const size_t bytes = q5 ? kQ5_KBytes : kQ4_KBytes;
        for (int64_t sb = 0; sb < K / QK_K; ++sb) {
            const uint8_t* p = row + (size_t)sb * bytes;
            const float d = rd_f16(p), dmin = rd_f16(p + 2);
            const uint8_t* qh = p + 16;
            const uint8_t* q = q5 ? p + 48 : p + 16;
            for (int j = 0; j < 8; ++j) {
                uint8_t sc, m;
                get_scale_min_k4(j, p + 4, sc, m);
                const uint8_t* qq = q + 32 * (j / 2);
                const int64_t b = sb * 8 + j;
                int isum = 0;
                for (int l = 0; l < 32; ++l) {
                    int v = (j & 1) ? (qq[l] >> 4) : (qq[l] & 0xF);
                    if (q5 && (qh[l] & (1u << j))) v += 16;
                    isum += v * x.q[b * 32 + l];
                }
                acc += (d * (float)sc) * x.d[b] * (float)isum;
                mins += (dmin * (float)m) * x.s[b];
            }
        }
        return acc - mins;
    }
    if (type == GGML_Q6_K) {
        for (int64_t sb = 0; sb < K / QK_K; ++sb) {
            const uint8_t* p = row + (size_t)sb * kQ6_KBytes;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
            const float d = rd_f16(p + 208);
            for (int half = 0; half < 2; ++half, ql += 64, qh += 32, sc += 8) {
                for (int g = 0; g < 4; ++g) {
                    const int64_t b = sb * 8 + half * 4 + g;
                    int sa = 0, sbb = 0;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t lo = (g & 1) ? ql[l + 32] : ql[l];
                        const int v = (int)(((g < 2) ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (2 * g)) & 3) << 4)) - 32;
                        (l < 16 ? sa : sbb) += v * x.q[b * 32 + l];
                    }
                    acc += (d * x.d[b]) * (float)(sa * sc[2 * g] + sbb * sc[2 * g + 1]);
                }
            }
        }
        return acc;
    }
    size_t bytes = 0;
    switch (type) {
        case GGML_Q4_0: bytes = kQ4_0Bytes; break;
        case GGML_Q4_1: bytes = kQ4_1Bytes; break;
        case GGML_Q5_0: bytes = kQ5_0Bytes; break;
        case GGML_Q5_1: bytes = kQ5_1Bytes; break;
        case GGML_Q8_0: bytes = kQ8_0Bytes; break;
        default: throw std::runtime_error(std::string("gguf: q8 dot unsupported for type ") + type_traits(type).name);
    }
    for (int64_t b = 0; b < K / 32; ++b) {
        const uint8_t* p = row + (size_t)b * bytes;
        const float dw = rd_f16(p);
        float mw = 0.0f;
        if (type == GGML_Q8_0) {
            for (int j = 0; j < 32; ++j) w[j] = (int8_t)p[2 + j];
        } else if (type == GGML_Q4_0 || type == GGML_Q4_1) {
            const uint8_t* qs = p + (type == GGML_Q4_0 ? 2 : 4);
            const int off = type == GGML_Q4_0 ? 8 : 0;
            for (int j = 0; j < 16; ++j) { w[j] = (qs[j] & 0xF) - off; w[j + 16] = (qs[j] >> 4) - off; }
        } else {
            const bool q51 = type == GGML_Q5_1;
            uint32_t qh;
            std::memcpy(&qh, p + (q51 ? 4 : 2), 4);
            const uint8_t* qs = p + (q51 ? 8 : 6);
            const int off = q51 ? 0 : 16;
            for (int j = 0; j < 16; ++j) {
                w[j] = (int)((qs[j] & 0xF) | (((qh >> j) & 1u) << 4)) - off;
                w[j + 16] = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - off;
            }
        }
        if (type == GGML_Q4_1 || type == GGML_Q5_1) mw = rd_f16(p + 2);
        int isum = 0;
        for (int j = 0; j < 32; ++j) isum += w[j] * x.q[b * 32 + j];
        acc += (dw * x.d[b]) * (float)isum;
        mins += mw * x.s[b];
    }
    return acc + mins;
}

// out[t] = dot(row, xs[t]) for t < NT.
using Q8DotFn = void (*)(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out);
enum class Q8Isa { Scalar = 0, Avx2 = 1, Vnni = 2 };

template <int kType, int NT>
void q8_scalar_entry(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    for (int t = 0; t < NT; ++t) out[t] = q8_dot_scalar((uint32_t)kType, row, xs[t], K);
}

#if WG_GGUF_AVX2
struct Q8DotAvx2 {
    static inline __m256i dot(__m256i u, __m256i s) {
        return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
    }
};
#if WG_GGUF_VNNI
struct Q8DotVnni {
    __attribute__((target("avx2,fma,avxvnni"))) static inline __m256i dot(__m256i u, __m256i s) {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
    }
};
#endif

// Legacy 32-element blocks. kKind: 0 = Q4_0, 1 = Q4_1, 2 = Q5_0, 3 = Q5_1, 4 = Q8_0.
template <class P, int kKind, int NT>
inline void q8_dot_legacy(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    constexpr size_t kBytes = kKind == 0 ? kQ4_0Bytes : kKind == 1 ? kQ4_1Bytes : kKind == 2 ? kQ5_0Bytes
                            : kKind == 3 ? kQ5_1Bytes : kQ8_0Bytes;
    constexpr bool kSigned = kKind == 0 || kKind == 2 || kKind == 4;
    constexpr bool kMin = kKind == 1 || kKind == 3;
    __m256 acc[NT];
    float mins[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); mins[t] = 0.0f; }
    for (int64_t b = 0; b < K / 32; ++b) {
        const uint8_t* p = row + (size_t)b * kBytes;
        const float dw = f16_scale(p);
        __m256i w;
        if constexpr (kKind == 4) w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
        else if constexpr (kKind == 0) w = _mm256_sub_epi8(unpack_nibbles32(p + 2), _mm256_set1_epi8(8));
        else if constexpr (kKind == 1) w = unpack_nibbles32(p + 4);
        else if constexpr (kKind == 2)
            w = _mm256_sub_epi8(_mm256_or_si256(unpack_nibbles32(p + 6), qh_bits_to_0x10(p + 2)), _mm256_set1_epi8(16));
        else w = _mm256_or_si256(unpack_nibbles32(p + 8), qh_bits_to_0x10(p + 4));
        __m256i u = w;
        if constexpr (kSigned) u = _mm256_sign_epi8(w, w);
        float mw = 0.0f;
        if constexpr (kMin) mw = f16_scale(p + 2);
        for (int t = 0; t < NT; ++t) {
            __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32));
            if constexpr (kSigned) y = _mm256_sign_epi8(y, w);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * xs[t].d[b]), _mm256_cvtepi32_ps(P::dot(u, y)), acc[t]);
            if constexpr (kMin) mins[t] = std::fma(mw, xs[t].s[b], mins[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum256(acc[t]) + mins[t];
}

// Q4_K / Q5_K: 8 sub-blocks of 32 (6-bit scale + min) per 256-element super-block.
template <class P, bool kQ5, int NT>
inline void q8_dot_qk45(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    constexpr size_t kBytes = kQ5 ? kQ5_KBytes : kQ4_KBytes;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc[NT];
    float mins[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); mins[t] = 0.0f; }
    for (int64_t sb = 0; sb < K / QK_K; ++sb) {
        const uint8_t* p = row + (size_t)sb * kBytes;
        const float d = f16_scale(p), dmin = f16_scale(p + 2);
        float ds[8], dm[8];
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            get_scale_min_k4(j, p + 4, sc, m);
            ds[j] = d * (float)sc;
            dm[j] = dmin * (float)m;
        }
        const uint8_t* q = kQ5 ? p + 48 : p + 16;
        __m256i hb = _mm256_setzero_si256();
        if constexpr (kQ5) hb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        for (int j = 0; j < 4; ++j) {
            const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32 * j));
            __m256i w0 = _mm256_and_si256(q32, m4), w1 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m4);
            if constexpr (kQ5) {
                const __m256i b0 = _mm256_set1_epi8((char)(1u << (2 * j))), b1 = _mm256_set1_epi8((char)(2u << (2 * j)));
                const __m256i x10 = _mm256_set1_epi8(0x10);
                w0 = _mm256_or_si256(w0, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, b0), b0), x10));
                w1 = _mm256_or_si256(w1, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, b1), b1), x10));
            }
            const int64_t b = sb * 8 + 2 * j;
            for (int t = 0; t < NT; ++t) {
                const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32));
                const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32 + 32));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds[2 * j] * xs[t].d[b]), _mm256_cvtepi32_ps(P::dot(w0, y0)), acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds[2 * j + 1] * xs[t].d[b + 1]), _mm256_cvtepi32_ps(P::dot(w1, y1)), acc[t]);
                mins[t] = std::fma(dm[2 * j], xs[t].s[b], mins[t]);
                mins[t] = std::fma(dm[2 * j + 1], xs[t].s[b + 1], mins[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum256(acc[t]) - mins[t];
}

// Q6_K: 16 sub-blocks of 16 (int8 scale) per 256-element super-block; q = 6 bits - 32.
template <class P, int NT>
inline void q8_dot_q6k(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(3), k32 = _mm256_set1_epi8(32);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int64_t sb = 0; sb < K / QK_K; ++sb) {
        const uint8_t* p = row + (size_t)sb * kQ6_KBytes;
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
        const float d = f16_scale(p + 208);
        for (int half = 0; half < 2; ++half, ql += 64, qh += 32, sc += 8) {
            const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            __m256i w[4];
            w[0] = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(h, m3), 4));
            w[1] = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m3), 4));
            w[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m3), 4));
            w[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m3), 4));
            for (int g = 0; g < 4; ++g) {
                const __m256i wg = _mm256_sub_epi8(w[g], k32);
                const __m256i u = _mm256_sign_epi8(wg, wg);
                // int32 lane i = sum of elements 4i..4i+3: lanes 0..3 -> sub-block 2g, lanes 4..7 -> 2g+1
                const int sa = sc[2 * g], sbb = sc[2 * g + 1];
                const __m256i scv = _mm256_set_epi32(sbb, sbb, sbb, sbb, sa, sa, sa, sa);
                const int64_t b = sb * 8 + half * 4 + g;
                for (int t = 0; t < NT; ++t) {
                    const __m256i y = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[t].q + b * 32)), wg);
                    const __m256i is = _mm256_mullo_epi32(P::dot(u, y), scv);
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * xs[t].d[b]), _mm256_cvtepi32_ps(is), acc[t]);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum256(acc[t]);
}

template <class P, int kType, int NT>
inline void q8_dot_kernel(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    if constexpr (kType == GGML_Q4_0) q8_dot_legacy<P, 0, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q4_1) q8_dot_legacy<P, 1, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q5_0) q8_dot_legacy<P, 2, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q5_1) q8_dot_legacy<P, 3, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q8_0) q8_dot_legacy<P, 4, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q4_K) q8_dot_qk45<P, false, NT>(row, xs, K, out);
    else if constexpr (kType == GGML_Q5_K) q8_dot_qk45<P, true, NT>(row, xs, K, out);
    else q8_dot_q6k<P, NT>(row, xs, K, out);
}

template <int kType, int NT>
__attribute__((flatten)) void q8_avx2_entry(const uint8_t* row, const Q8ActRow* xs, int64_t K, float* out) {
    q8_dot_kernel<Q8DotAvx2, kType, NT>(row, xs, K, out);
}
#if WG_GGUF_VNNI
// flatten pulls the (default-target) kernel template and the avxvnni dot into this avxvnni function.
template <int kType, int NT>
__attribute__((target("avx2,fma,avxvnni"), flatten)) void q8_vnni_entry(const uint8_t* row, const Q8ActRow* xs,
                                                                         int64_t K, float* out) {
    q8_dot_kernel<Q8DotVnni, kType, NT>(row, xs, K, out);
}
#endif
#endif // WG_GGUF_AVX2

inline bool cpu_has_avx_vnni() {
#if WG_GGUF_VNNI
#if !defined(__clang__)
    return __builtin_cpu_supports("avxvnni");
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1u);
#endif
#else
    return false;
#endif
}

// -1 = auto (best the build + CPU support); 0/1/2 force Scalar / AVX2 / AVX-VNNI (clamped to what exists).
inline int& q8_isa_override() {
    static int v = -1;
    return v;
}

inline Q8Isa q8_best_isa() {
#if WG_GGUF_AVX2
    static const bool vnni = cpu_has_avx_vnni() && !std::getenv("WARPGRID_NO_AVXVNNI");
    return vnni ? Q8Isa::Vnni : Q8Isa::Avx2;
#else
    return Q8Isa::Scalar;
#endif
}

inline Q8Isa q8_active_isa() {
    const Q8Isa best = q8_best_isa();
    const int o = q8_isa_override();
    if (o < 0) return best;
    return (Q8Isa)std::min(o, (int)best);
}

inline const char* q8_isa_name(Q8Isa isa) {
    return isa == Q8Isa::Vnni ? "AVX-VNNI" : isa == Q8Isa::Avx2 ? "AVX2" : "scalar";
}

template <int kType>
inline Q8DotFn q8_pick_nt(int nt, Q8Isa isa) {
#if WG_GGUF_VNNI
    if (isa == Q8Isa::Vnni) {
        switch (nt) {
            case 1: return &q8_vnni_entry<kType, 1>;
            case 2: return &q8_vnni_entry<kType, 2>;
            case 3: return &q8_vnni_entry<kType, 3>;
            default: return &q8_vnni_entry<kType, 4>;
        }
    }
#endif
#if WG_GGUF_AVX2
    if (isa != Q8Isa::Scalar) {
        switch (nt) {
            case 1: return &q8_avx2_entry<kType, 1>;
            case 2: return &q8_avx2_entry<kType, 2>;
            case 3: return &q8_avx2_entry<kType, 3>;
            default: return &q8_avx2_entry<kType, 4>;
        }
    }
#endif
    (void)isa;
    switch (nt) {
        case 1: return &q8_scalar_entry<kType, 1>;
        case 2: return &q8_scalar_entry<kType, 2>;
        case 3: return &q8_scalar_entry<kType, 3>;
        default: return &q8_scalar_entry<kType, 4>;
    }
}

constexpr int kQ8MaxTile = 4;

// Kernel for weight type `type` and a tile of nt (1..4) tokens; nullptr when the type has no integer path.
inline Q8DotFn q8_dot_fn(uint32_t type, int nt, Q8Isa isa) {
    switch (type) {
        case GGML_Q4_0: return q8_pick_nt<GGML_Q4_0>(nt, isa);
        case GGML_Q4_1: return q8_pick_nt<GGML_Q4_1>(nt, isa);
        case GGML_Q5_0: return q8_pick_nt<GGML_Q5_0>(nt, isa);
        case GGML_Q5_1: return q8_pick_nt<GGML_Q5_1>(nt, isa);
        case GGML_Q8_0: return q8_pick_nt<GGML_Q8_0>(nt, isa);
        case GGML_Q4_K: return q8_pick_nt<GGML_Q4_K>(nt, isa);
        case GGML_Q5_K: return q8_pick_nt<GGML_Q5_K>(nt, isa);
        case GGML_Q6_K: return q8_pick_nt<GGML_Q6_K>(nt, isa);
        default: return nullptr;
    }
}
inline Q8DotFn q8_dot_fn(uint32_t type, int nt) { return q8_dot_fn(type, nt, q8_active_isa()); }

// ---------------------------------------------------------------------------
// Reference quantizers (round-to-nearest; not imatrix-optimal, but exact block formats)
// ---------------------------------------------------------------------------
inline void quantize_row_q8_0(const float* x, uint8_t* out, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 32, out += kQ8_0Bytes) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(out, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            int v = (int)std::lround(x[j] * id);
            out[2 + j] = (uint8_t)(int8_t)std::clamp(v, -127, 127);
        }
    }
}

inline void quantize_row_q4_0(const float* x, uint8_t* out, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 32, out += kQ4_0Bytes) {
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) if (std::fabs(x[j]) > amax) { amax = std::fabs(x[j]); maxv = x[j]; }
        float d = maxv / -8.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(out, &dh, 2);
        for (int j = 0; j < 16; ++j) {
            int a = std::min(15, (int)(x[j] * id + 8.5f));
            int c = std::min(15, (int)(x[j + 16] * id + 8.5f));
            a = std::max(a, 0);
            c = std::max(c, 0);
            out[2 + j] = (uint8_t)(a | (c << 4));
        }
    }
}

// Q4_1 / Q5_1 reference (ggml quantize_row_q{4,5}_1_ref): d = (max - min) / (2^bits - 1), m = min.
// The codes are computed against the FP16-rounded (d, m) the dequantizer will actually read, so the
// reconstruction error stays <= d/2 even when |min| is large (e.g. outlier keys in the Q4_1 KV cache).
template <int kBits>
inline void quantize_row_qm_1(const float* x, uint8_t* out, int64_t n) {
    constexpr int kMaxQ = (1 << kBits) - 1;
    constexpr size_t kBytes = kBits == 4 ? kQ4_1Bytes : kQ5_1Bytes;
    for (int64_t b = 0; b < n / 32; ++b, x += 32, out += kBytes) {
        float mn = x[0], mx = x[0];
        for (int j = 1; j < 32; ++j) { mn = std::min(mn, x[j]); mx = std::max(mx, x[j]); }
        const uint16_t dh = f32_to_fp16((mx - mn) / (float)kMaxQ), mh = f32_to_fp16(mn);
        const float d = fp16_to_f32(dh);
        mn = fp16_to_f32(mh);
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        std::memcpy(out, &dh, 2);
        std::memcpy(out + 2, &mh, 2);
        uint32_t qh = 0;
        uint8_t* qs = out + (kBits == 4 ? 4 : 8);
        for (int j = 0; j < 16; ++j) {
            const int a = std::clamp((int)((x[j] - mn) * id + 0.5f), 0, kMaxQ);
            const int c = std::clamp((int)((x[j + 16] - mn) * id + 0.5f), 0, kMaxQ);
            qs[j] = (uint8_t)((a & 0xF) | ((c & 0xF) << 4));
            qh |= ((uint32_t)(a >> 4) & 1u) << j;
            qh |= ((uint32_t)(c >> 4) & 1u) << (j + 16);
        }
        if (kBits == 5) std::memcpy(out + 4, &qh, 4);
    }
}

// Q5_0 reference (ggml quantize_row_q5_0_ref): signed max-magnitude value maps to -16.
inline void quantize_row_q5_0(const float* x, uint8_t* out, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 32, out += kQ5_0Bytes) {
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) if (std::fabs(x[j]) > amax) { amax = std::fabs(x[j]); maxv = x[j]; }
        const float d = maxv / -16.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f32_to_fp16(d);
        std::memcpy(out, &dh, 2);
        uint32_t qh = 0;
        for (int j = 0; j < 16; ++j) {
            const int a = std::clamp((int)(x[j] * id + 16.5f), 0, 31);
            const int c = std::clamp((int)(x[j + 16] * id + 16.5f), 0, 31);
            out[6 + j] = (uint8_t)((a & 0xF) | ((c & 0xF) << 4));
            qh |= ((uint32_t)(a >> 4) & 1u) << j;
            qh |= ((uint32_t)(c >> 4) & 1u) << (j + 16);
        }
        std::memcpy(out + 2, &qh, 4);
    }
}

// Pack 8 (scale, min) 6-bit pairs into the 12-byte K-quant scale layout (inverse of get_scale_min_k4).
inline void pack_scale_min_k4(const uint8_t* ls, const uint8_t* lm, uint8_t* scales) {
    std::memset(scales, 0, 12);
    for (int j = 0; j < 8; ++j) {
        if (j < 4) {
            scales[j] = (uint8_t)(ls[j] & 63);
            scales[j + 4] = (uint8_t)(lm[j] & 63);
        } else {
            scales[j + 4] = (uint8_t)((ls[j] & 0xF) | ((lm[j] & 0xF) << 4));
            scales[j - 4] |= (uint8_t)((ls[j] >> 4) << 6);
            scales[j] |= (uint8_t)((lm[j] >> 4) << 6);
        }
    }
}

template <bool kQ5>
inline void quantize_row_qk_45(const float* x, uint8_t* out, int64_t n) {
    constexpr int kMaxQ = kQ5 ? 31 : 15;
    constexpr size_t kBytes = kQ5 ? kQ5_KBytes : kQ4_KBytes;
    for (int64_t b = 0; b < n / QK_K; ++b, x += QK_K, out += kBytes) {
        float sub_scale[8], sub_min[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float mn = x[32 * j], mx = x[32 * j];
            for (int l = 1; l < 32; ++l) { mn = std::min(mn, x[32 * j + l]); mx = std::max(mx, x[32 * j + l]); }
            mn = std::min(mn, 0.0f);
            sub_scale[j] = (mx - mn) / (float)kMaxQ;
            sub_min[j] = -mn;
            max_scale = std::max(max_scale, sub_scale[j]);
            max_min = std::max(max_min, sub_min[j]);
        }
        float d = max_scale / 63.0f, dmin = max_min / 63.0f;
        uint16_t dh = f32_to_fp16(d), mh = f32_to_fp16(dmin);
        d = fp16_to_f32(dh);
        dmin = fp16_to_f32(mh);
        uint8_t ls[8], lm[8];
        for (int j = 0; j < 8; ++j) {
            ls[j] = (uint8_t)std::clamp((int)std::lround(d > 0 ? sub_scale[j] / d : 0.0f), 0, 63);
            lm[j] = (uint8_t)std::clamp((int)std::lround(dmin > 0 ? sub_min[j] / dmin : 0.0f), 0, 63);
        }
        std::memcpy(out, &dh, 2);
        std::memcpy(out + 2, &mh, 2);
        pack_scale_min_k4(ls, lm, out + 4);
        uint8_t L[QK_K];
        for (int j = 0; j < 8; ++j) {
            float dj = d * ls[j], mj = dmin * lm[j];
            for (int l = 0; l < 32; ++l) {
                int v = dj > 0.0f ? (int)std::lround((x[32 * j + l] + mj) / dj) : 0;
                L[32 * j + l] = (uint8_t)std::clamp(v, 0, kMaxQ);
            }
        }
        uint8_t* qh = kQ5 ? out + 16 : nullptr;
        uint8_t* ql = kQ5 ? out + 48 : out + 16;
        if (kQ5) std::memset(qh, 0, 32);
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
                uint8_t a = L[64 * j + l], c = L[64 * j + 32 + l];
                if (kQ5) {
                    if (a & 16) qh[l] |= (uint8_t)(1u << (2 * j));
                    if (c & 16) qh[l] |= (uint8_t)(2u << (2 * j));
                }
                ql[32 * j + l] = (uint8_t)((a & 0xF) | ((c & 0xF) << 4));
            }
        }
    }
}

inline void quantize_row_q4_k(const float* x, uint8_t* out, int64_t n) { quantize_row_qk_45<false>(x, out, n); }
inline void quantize_row_q5_k(const float* x, uint8_t* out, int64_t n) { quantize_row_qk_45<true>(x, out, n); }

inline void quantize_row_q6_k(const float* x, uint8_t* out, int64_t n) {
    for (int64_t b = 0; b < n / QK_K; ++b, x += QK_K, out += kQ6_KBytes) {
        float sub[16];
        float max_abs_scale = 0.0f;
        for (int j = 0; j < 16; ++j) {
            float amax = 0.0f;
            for (int l = 0; l < 16; ++l) amax = std::max(amax, std::fabs(x[16 * j + l]));
            sub[j] = amax / 31.0f;
            max_abs_scale = std::max(max_abs_scale, sub[j]);
        }
        float d = max_abs_scale / 127.0f;
        uint16_t dh = f32_to_fp16(d);
        d = fp16_to_f32(dh);
        int8_t sc[16];
        for (int j = 0; j < 16; ++j) sc[j] = (int8_t)std::clamp((int)std::lround(d > 0 ? sub[j] / d : 0.0f), -128, 127);
        uint8_t L[QK_K];
        for (int j = 0; j < 16; ++j) {
            float dj = d * sc[j];
            for (int l = 0; l < 16; ++l) {
                int v = dj != 0.0f ? (int)std::lround(x[16 * j + l] / dj) : 0;
                L[16 * j + l] = (uint8_t)(std::clamp(v, -32, 31) + 32);
            }
        }
        uint8_t* ql = out;
        uint8_t* qh = out + 128;
        std::memset(ql, 0, 128);
        std::memset(qh, 0, 64);
        for (int h = 0; h < 2; ++h) {
            const uint8_t* Lh = L + 128 * h;
            for (int l = 0; l < 32; ++l) {
                uint8_t q1 = Lh[l], q2 = Lh[l + 32], q3 = Lh[l + 64], q4 = Lh[l + 96];
                ql[64 * h + l] = (uint8_t)((q1 & 0xF) | ((q3 & 0xF) << 4));
                ql[64 * h + l + 32] = (uint8_t)((q2 & 0xF) | ((q4 & 0xF) << 4));
                qh[32 * h + l] = (uint8_t)((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
            }
        }
        std::memcpy(out + 192, sc, 16);
        std::memcpy(out + 208, &dh, 2);
    }
}

// Quantize a row of `n` floats into type `t` (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K).
inline void quantize_row(uint32_t t, const float* x, void* dst, int64_t n) {
    uint8_t* o = static_cast<uint8_t*>(dst);
    switch (t) {
        case GGML_F32: std::memcpy(o, x, (size_t)n * 4); return;
        case GGML_F16: for (int64_t i = 0; i < n; ++i) { uint16_t h = f32_to_fp16(x[i]); std::memcpy(o + 2 * i, &h, 2); } return;
        case GGML_BF16: for (int64_t i = 0; i < n; ++i) { uint16_t h = f32_to_bf16(x[i]); std::memcpy(o + 2 * i, &h, 2); } return;
        case GGML_Q8_0: quantize_row_q8_0(x, o, n); return;
        case GGML_Q4_0: quantize_row_q4_0(x, o, n); return;
        case GGML_Q4_1: quantize_row_qm_1<4>(x, o, n); return;
        case GGML_Q5_0: quantize_row_q5_0(x, o, n); return;
        case GGML_Q5_1: quantize_row_qm_1<5>(x, o, n); return;
        case GGML_Q4_K: quantize_row_q4_k(x, o, n); return;
        case GGML_Q5_K: quantize_row_q5_k(x, o, n); return;
        case GGML_Q6_K: quantize_row_q6_k(x, o, n); return;
        default: throw std::runtime_error(std::string("gguf: quantize unsupported for type ") + type_traits(t).name);
    }
}

// ---------------------------------------------------------------------------
// GGUF container
// ---------------------------------------------------------------------------
enum GgufValueType : uint32_t {
    GGUF_UINT8 = 0, GGUF_INT8 = 1, GGUF_UINT16 = 2, GGUF_INT16 = 3, GGUF_UINT32 = 4, GGUF_INT32 = 5,
    GGUF_FLOAT32 = 6, GGUF_BOOL = 7, GGUF_STRING = 8, GGUF_ARRAY = 9, GGUF_UINT64 = 10, GGUF_INT64 = 11,
    GGUF_FLOAT64 = 12,
};

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" little-endian
constexpr uint32_t kGgufDefaultAlignment = 32;

struct GgufValue {
    uint32_t type = GGUF_UINT8;
    int64_t i = 0;         // integer & bool scalars
    double f = 0.0;        // float scalars (also mirrors i)
    std::string s;         // string scalar
    uint32_t arr_type = 0; // element type for arrays
    uint64_t arr_count = 0;
    std::vector<std::string> arr_str; // string arrays
    std::vector<double> arr_num;      // numeric/bool arrays

    bool is_int() const { return type <= GGUF_INT32 || type == GGUF_UINT64 || type == GGUF_INT64 || type == GGUF_BOOL; }
    bool is_float() const { return type == GGUF_FLOAT32 || type == GGUF_FLOAT64; }
};

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    uint32_t n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1}; // ne[0] = innermost (row length)
    uint64_t offset = 0;          // relative to data section
    size_t nbytes = 0;
    const uint8_t* data = nullptr;

    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    int64_t rows() const { return ne[1] * ne[2] * ne[3]; }
    size_t row_size() const { return gguf::row_bytes(type, ne[0]); }
};

class GgufFile {
public:
    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    ~GgufFile() { close(); }

    static bool has_gguf_magic(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint32_t m = 0;
        ssize_t n = ::pread(fd, &m, 4, 0);
        ::close(fd);
        return n == 4 && m == kGgufMagic;
    }

    void open(const std::string& path) {
        close();
        path_ = path;
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("gguf: cannot open " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd);
            throw std::runtime_error("gguf: not a regular file: " + path);
        }
        size_ = (size_t)st.st_size;
        if (size_ < 24) {
            ::close(fd);
            throw std::runtime_error("gguf: file too small (truncated header): " + path);
        }
        void* m = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) throw std::runtime_error("gguf: mmap failed: " + path);
#ifdef MADV_HUGEPAGE
        // Advisory only (fewer TLB misses on the weight stream where the kernel/FS supports file THP); the
        // mapping stays lazy (no MAP_POPULATE / prefetch), so load time is unchanged. Failure is ignored.
        (void)::madvise(m, size_, MADV_HUGEPAGE);
#endif
        base_ = static_cast<const uint8_t*>(m);
        try {
            parse();
        } catch (...) {
            close();
            throw;
        }
    }

    void close() noexcept {
        if (base_) ::munmap(const_cast<uint8_t*>(base_), size_);
        base_ = nullptr;
        size_ = 0;
        kv_.clear();
        kv_order_.clear();
        tensors_.clear();
        tensor_index_.clear();
    }

    bool is_open() const { return base_ != nullptr; }
    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    uint32_t alignment() const { return alignment_; }
    size_t file_size() const { return size_; }
    size_t data_offset() const { return data_off_; }

    // ---- metadata ----
    bool has(const std::string& key) const { return kv_.count(key) > 0; }
    const GgufValue* find(const std::string& key) const {
        auto it = kv_.find(key);
        return it == kv_.end() ? nullptr : &it->second;
    }
    const std::vector<std::string>& keys() const { return kv_order_; }
    std::string get_str(const std::string& key, const std::string& def = "") const {
        const GgufValue* v = find(key);
        return (v && v->type == GGUF_STRING) ? v->s : def;
    }
    int64_t get_int(const std::string& key, int64_t def = 0) const {
        const GgufValue* v = find(key);
        if (!v) return def;
        if (v->is_int()) return v->i;
        int64_t out = def;
        if (v->is_float() && f64_to_i64_checked(v->f, out)) return out;
        return def; // NaN / inf / out-of-range float metadata: the default, never UB
    }
    double get_f(const std::string& key, double def = 0.0) const {
        const GgufValue* v = find(key);
        if (!v) return def;
        if (v->is_float()) return v->f;
        if (v->is_int()) return (double)v->i;
        return def;
    }
    bool get_bool(const std::string& key, bool def = false) const {
        const GgufValue* v = find(key);
        return (v && v->is_int()) ? v->i != 0 : def;
    }
    const std::vector<std::string>* get_arr_str(const std::string& key) const {
        const GgufValue* v = find(key);
        return (v && v->type == GGUF_ARRAY && v->arr_type == GGUF_STRING) ? &v->arr_str : nullptr;
    }
    const std::vector<double>* get_arr_num(const std::string& key) const {
        const GgufValue* v = find(key);
        return (v && v->type == GGUF_ARRAY && v->arr_type != GGUF_STRING) ? &v->arr_num : nullptr;
    }
    // Architecture-scoped helpers: "<arch>.<suffix>"
    std::string arch() const { return get_str("general.architecture"); }
    int64_t arch_int(const std::string& suffix, int64_t def = 0) const { return get_int(arch() + "." + suffix, def); }
    double arch_f(const std::string& suffix, double def = 0.0) const { return get_f(arch() + "." + suffix, def); }

    // ---- tensors ----
    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const GgufTensor* tensor(const std::string& name) const {
        auto it = tensor_index_.find(name);
        return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
    }

private:
    std::string path_;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    size_t cur_ = 0;
    uint32_t version_ = 0;
    uint32_t alignment_ = kGgufDefaultAlignment;
    size_t data_off_ = 0;
    std::unordered_map<std::string, GgufValue> kv_;
    std::vector<std::string> kv_order_;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;

    [[noreturn]] void fail(const std::string& why) const {
        throw std::runtime_error("gguf: malformed file '" + path_ + "' at offset " + std::to_string(cur_) + ": " + why);
    }
    void need(size_t n) const {
        if (n > size_ || cur_ > size_ - n) fail("unexpected end of file (truncated)");
    }
    template <typename T> T rd() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + cur_, sizeof(T));
        cur_ += sizeof(T);
        return v;
    }
    std::string rd_str() {
        uint64_t n = rd<uint64_t>();
        if (n > (1ull << 30)) fail("string length too large");
        need((size_t)n);
        std::string s(reinterpret_cast<const char*>(base_ + cur_), (size_t)n);
        cur_ += (size_t)n;
        return s;
    }
    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: return 1;
            case GGUF_UINT16: case GGUF_INT16: return 2;
            case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: return 4;
            case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: return 8;
            default: return 0;
        }
    }
    void rd_scalar(uint32_t t, int64_t& i, double& f) {
        switch (t) {
            case GGUF_UINT8: i = rd<uint8_t>(); break;
            case GGUF_INT8: i = rd<int8_t>(); break;
            case GGUF_BOOL: i = rd<uint8_t>() ? 1 : 0; break;
            case GGUF_UINT16: i = rd<uint16_t>(); break;
            case GGUF_INT16: i = rd<int16_t>(); break;
            case GGUF_UINT32: i = rd<uint32_t>(); break;
            case GGUF_INT32: i = rd<int32_t>(); break;
            case GGUF_UINT64: { uint64_t u = rd<uint64_t>(); i = u > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)u; break; }
            case GGUF_INT64: i = rd<int64_t>(); break;
            case GGUF_FLOAT32: f = rd<float>(); i = 0; f64_to_i64_checked(f, i); return;
            case GGUF_FLOAT64: f = rd<double>(); i = 0; f64_to_i64_checked(f, i); return;
            default: fail("bad scalar type " + std::to_string(t));
        }
        f = (double)i;
    }

    void parse() {
        cur_ = 0;
        uint32_t magic = rd<uint32_t>();
        if (magic != kGgufMagic) fail("bad magic (not a GGUF file)");
        version_ = rd<uint32_t>();
        if (version_ != 2 && version_ != 3) fail("unsupported GGUF version " + std::to_string(version_));
        uint64_t n_tensors = rd<uint64_t>();
        uint64_t n_kv = rd<uint64_t>();
        // Each KV needs >= 8+1+4+1 bytes, each tensor info >= 8+1+4+8+4+8: reject absurd counts early.
        if (n_kv > size_ / 13 || n_tensors > size_ / 33) fail("implausible tensor/kv counts");

        for (uint64_t k = 0; k < n_kv; ++k) {
            std::string key = rd_str();
            if (key.empty()) fail("empty metadata key");
            GgufValue v;
            v.type = rd<uint32_t>();
            if (v.type == GGUF_STRING) {
                v.s = rd_str();
            } else if (v.type == GGUF_ARRAY) {
                v.arr_type = rd<uint32_t>();
                v.arr_count = rd<uint64_t>();
                if (v.arr_type == GGUF_ARRAY) fail("nested arrays are not supported");
                if (v.arr_type == GGUF_STRING) {
                    if (v.arr_count > (size_ - cur_) / 8) fail("string array count exceeds file size");
                    v.arr_str.reserve((size_t)v.arr_count);
                    for (uint64_t j = 0; j < v.arr_count; ++j) v.arr_str.push_back(rd_str());
                } else {
                    size_t es = scalar_size(v.arr_type);
                    if (es == 0) fail("bad array element type " + std::to_string(v.arr_type));
                    if (v.arr_count > (size_ - cur_) / es) fail("array exceeds file size");
                    v.arr_num.resize((size_t)v.arr_count);
                    for (uint64_t j = 0; j < v.arr_count; ++j) {
                        int64_t iv = 0;
                        double fv = 0.0;
                        rd_scalar(v.arr_type, iv, fv);
                        v.arr_num[(size_t)j] = fv;
                    }
                }
            } else {
                if (scalar_size(v.type) == 0) fail("bad value type " + std::to_string(v.type) + " for key " + key);
                rd_scalar(v.type, v.i, v.f);
            }
            if (kv_.count(key)) fail("duplicate metadata key " + key);
            kv_order_.push_back(key);
            kv_.emplace(std::move(key), std::move(v));
        }

        if (const GgufValue* a = find("general.alignment")) {
            if (!a->is_int() || a->i <= 0 || a->i > (1 << 20) || (a->i & (a->i - 1)) != 0) fail("bad general.alignment");
            alignment_ = (uint32_t)a->i;
        }

        tensors_.reserve((size_t)n_tensors);
        for (uint64_t t = 0; t < n_tensors; ++t) {
            GgufTensor ti;
            ti.name = rd_str();
            ti.n_dims = rd<uint32_t>();
            if (ti.n_dims == 0 || ti.n_dims > 4) fail("tensor " + ti.name + ": bad n_dims");
            for (uint32_t d = 0; d < ti.n_dims; ++d) {
                uint64_t v = rd<uint64_t>();
                if (v == 0 || v > (uint64_t)INT64_MAX / 2) fail("tensor " + ti.name + ": bad dim");
                ti.ne[d] = (int64_t)v;
            }
            ti.type = rd<uint32_t>();
            ti.offset = rd<uint64_t>();
            TypeTraits tt = type_traits(ti.type);
            if (tt.block == 0) fail("tensor " + ti.name + ": unknown ggml type " + std::to_string(ti.type));
            if (ti.ne[0] % tt.block != 0) fail("tensor " + ti.name + ": row not a multiple of block size");
            // overflow-safe element count
            uint64_t nel = 1;
            for (int d = 0; d < 4; ++d) {
                if ((uint64_t)ti.ne[d] > std::numeric_limits<uint64_t>::max() / nel) fail("tensor " + ti.name + ": size overflow");
                nel *= (uint64_t)ti.ne[d];
            }
            uint64_t nblk = nel / (uint64_t)tt.block;
            if (nblk > std::numeric_limits<uint64_t>::max() / tt.bytes) fail("tensor " + ti.name + ": byte size overflow");
            ti.nbytes = (size_t)(nblk * tt.bytes);
            if (ti.offset % alignment_ != 0) fail("tensor " + ti.name + ": misaligned offset");
            if (tensor_index_.count(ti.name)) fail("duplicate tensor " + ti.name);
            tensor_index_[ti.name] = tensors_.size();
            tensors_.push_back(std::move(ti));
        }

        size_t pad = (alignment_ - (cur_ % alignment_)) % alignment_;
        data_off_ = cur_ + pad;
        if (data_off_ > size_) fail("data section starts past end of file");
        size_t data_size = size_ - data_off_;
        for (auto& ti : tensors_) {
            if (ti.offset > data_size || ti.nbytes > data_size - ti.offset) {
                cur_ = data_off_ + (size_t)std::min<uint64_t>(ti.offset, data_size);
                fail("tensor " + ti.name + " data out of bounds (truncated file?)");
            }
            ti.data = base_ + data_off_ + ti.offset;
        }
    }
};

} // namespace gguf
} // namespace ink
