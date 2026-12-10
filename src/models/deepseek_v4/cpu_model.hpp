#pragma once
// DeepSeek-V4-Flash-0731 Precision-First C++20 Reference & Portable CPU Engine.
//
// Implements the exact forward pass of `deepseek-ai/DeepSeek-V4-Flash-0731`
// (`inference/model.py` + `inference/kernel.py`) with:
//   - Native checkpoint dtypes preserved (zero silent precision downgrades):
//       * BF16: embed, head (lm_head), norms, gate, compressor, indexer.weights_proj
//       * F32:  mHC parameters, compressor.ape, gate.bias, attn_sink
//       * F8_E4M3 + F8_E8M0 (128x128 blocks): dense attention + shared experts + indexer.wq_b
//       * MXFP4 (I8 packed E2M1 + F8_E8M0 per-32 K): 256 routed experts/layer
//       * I64:  tid2eid hash routing tables (leading num_hash_layers)
//   - Single FP32 accumulation throughout mHC, Compressor, Attention, SwiGLU, MoE, and lm_head
//   - Bounded RAM LRU + Safetensors pread streaming for routed experts (3-Tier ready)
//   - Exact prefill (start_pos == 0) + incremental decode (start_pos > 0) state machine
#include "models/deepseek_v4/config.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {
namespace dsv4_math {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); // quiet NaN
    uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding_bias) >> 16);
}

inline float round_bf16(float f) noexcept {
    return bf16_to_f32(f32_to_bf16(f));
}

// OCP float8_e8m0fnu: pure unsigned power-of-2 exponent with bias 127 (0xFF = NaN).
inline float e8m0_to_f32(uint8_t s) noexcept {
    if (s == 0xFFu) return std::numeric_limits<float>::quiet_NaN();
    if (s == 0u) return std::ldexp(1.0f, -127);
    uint32_t u = (uint32_t)s << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// OCP float8_e4m3fn (S=1, E=4, M=3, bias=7, no Inf, 0x7F/0xFF = NaN).
inline float fp8_e4m3_to_f32_compute(uint8_t b) noexcept {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t man = b & 0x7u;
    if (exp == 0xFu && man == 0x7u) return std::numeric_limits<float>::quiet_NaN();
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp((float)man / 8.0f, -6);
    } else {
        val = std::ldexp(1.0f + (float)man / 8.0f, (int)exp - 7);
    }
    return sign ? -val : val;
}

inline const float* fp8_e4m3_lut() noexcept {
    static const struct Lut {
        float t[256];
        Lut() {
            for (int i = 0; i < 256; ++i) t[i] = fp8_e4m3_to_f32_compute((uint8_t)i);
        }
    } lut;
    return lut.t;
}

inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    return fp8_e4m3_lut()[b];
}

// Round float32 to nearest OCP float8_e4m3fn value (clamped to [-448, 448]).
inline float quant_dequant_fp8_e4m3_val(float x) noexcept {
    if (std::isnan(x)) return x;
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = std::fabs(x);
    if (ax > 448.0f) ax = 448.0f;
    if (ax < std::ldexp(0.5f, -9)) return sign * 0.0f;
    if (ax < std::ldexp(1.0f, -6)) {
        // Subnormal: multiples of 2^-9
        float q = std::nearbyint(std::ldexp(ax, 9));
        return sign * std::ldexp(q, -9);
    }
    int exp = 0;
    (void)std::frexp(ax, &exp); // ax = m * 2^exp, m in [0.5, 1)
    // m = 0.5 * (1 + f), 3 mantissa bits -> multiples of 2^(exp-4)
    float scaled = std::ldexp(ax, 4 - exp);
    float q = std::nearbyint(scaled);
    float res = std::ldexp(q, exp - 4);
    if (res > 448.0f) res = 448.0f;
    return sign * res;
}

// OCP float4_e2m1fn 4-bit LUT: {+0, +0.5, +1, +1.5, +2, +3, +4, +6, -0, ...}
inline constexpr float kFp4E2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float fp4_e2m1_to_f32(uint8_t nibble) noexcept {
    return kFp4E2M1Lut[nibble & 0x0Fu];
}

inline float quant_dequant_fp4_e2m1_val(float x) noexcept {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = std::fabs(x);
    if (ax > 6.0f) ax = 6.0f;
    // Ties to even among {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    static constexpr float levels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float best = levels[0];
    float best_d = std::fabs(ax - levels[0]);
    for (int i = 1; i < 8; ++i) {
        float d = std::fabs(ax - levels[i]);
        if (d < best_d || (d == best_d && (i & 1) == 0)) {
            best_d = d;
            best = levels[i];
        }
    }
    return sign * best;
}

// Exact match to `kernel.py:fast_round_scale` = 2^ceil(log2(amax * max_inv)).
inline float fast_round_scale_pow2(float amax, float max_inv) noexcept {
    float v = amax * max_inv;
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    int exp_x = (int)((bits >> 23) & 0xFFu);
    uint32_t man = bits & ((1u << 23) - 1u);
    int p = exp_x - 127 + (man != 0u ? 1 : 0);
    if (p < -127) p = -127;
    if (p > 127) p = 127;
    if (p == -127) return std::ldexp(1.0f, -127);
    uint32_t out_bits = (uint32_t)(p + 127) << 23;
    float res = 0.0f;
    std::memcpy(&res, &out_bits, sizeof(res));
    return res;
}

// Exact match to `kernel.py:act_quant(..., inplace=True)` with UE8M0 power-of-2 scales.
inline void act_quant_fp8_inplace(float* x, int n, int block_size, bool ue8m0 = true) {
    constexpr float kFp8MaxInv = 1.0f / 448.0f;
    for (int base = 0; base < n; base += block_size) {
        int lim = std::min(n, base + block_size);
        float amax = 1e-4f;
        for (int i = base; i < lim; ++i) amax = std::max(amax, std::fabs(x[i]));
        float sc = ue8m0 ? fast_round_scale_pow2(amax, kFp8MaxInv) : (amax * kFp8MaxInv);
        float inv_sc = 1.0f / sc;
        for (int i = base; i < lim; ++i) {
            float q = quant_dequant_fp8_e4m3_val(x[i] * inv_sc);
            x[i] = round_bf16(q * sc);
        }
    }
}

// Exact match to `kernel.py:fp4_act_quant(..., inplace=True)` with UE8M0 scales.
inline void act_quant_fp4_inplace(float* x, int n, int block_size = 32) {
    constexpr float kFp4MaxInv = 1.0f / 6.0f;
    const float min_amax = 6.0f * std::ldexp(1.0f, -126);
    for (int base = 0; base < n; base += block_size) {
        int lim = std::min(n, base + block_size);
        float amax = min_amax;
        for (int i = base; i < lim; ++i) amax = std::max(amax, std::fabs(x[i]));
        float sc = fast_round_scale_pow2(amax, kFp4MaxInv);
        float inv_sc = 1.0f / sc;
        for (int i = base; i < lim; ++i) {
            float q = quant_dequant_fp4_e2m1_val(x[i] * inv_sc);
            x[i] = round_bf16(q * sc);
        }
    }
}

// Fast Walsh-Hadamard transform with scale = d^(-0.5), matching `rotate_activation`.
inline void hadamard_transform_inplace(float* x, int d) {
    if (d <= 0 || (d & (d - 1)) != 0) {
        throw std::runtime_error("hadamard_transform_inplace requires power-of-2 dimension");
    }
    for (int h = 1; h < d; h <<= 1) {
        for (int i = 0; i < d; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                float u = x[j];
                float v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
        }
    }
    float scale = 1.0f / std::sqrt((float)d);
    for (int i = 0; i < d; ++i) x[i] *= scale;
}

inline void rmsnorm_f32(const float* x, const float* w, float* out, int d, float eps) noexcept {
    double ss = 0.0;
    for (int i = 0; i < d; ++i) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / std::sqrt(ss / (double)d + (double)eps));
    if (w) {
        for (int i = 0; i < d; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < d; ++i) out[i] = x[i] * inv;
    }
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = std::exp(x);
        return e / (1.0f + e);
    }
}

inline float softplus_f32(float x) noexcept {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

inline float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

// Exact match to `kernel.py:hc_split_sinkhorn_kernel` (FP32, 20-iter Sinkhorn-Knopp).
inline void hc_split_sinkhorn(
    const float* mixes,      // [(2 + hc) * hc]
    const float* hc_scale,   // [3]
    const float* hc_base,    // [(2 + hc) * hc]
    int hc, int sinkhorn_iters, float eps,
    float* pre_out,          // [hc]
    float* post_out,         // [hc]
    float* comb_out) {       // [hc * hc] row-major [j, k]
    for (int j = 0; j < hc; ++j) {
        pre_out[j] = sigmoid_f32(mixes[j] * hc_scale[0] + hc_base[j]) + eps;
        post_out[j] = 2.0f * sigmoid_f32(mixes[j + hc] * hc_scale[1] + hc_base[j + hc]);
    }
    for (int j = 0; j < hc; ++j) {
        for (int k = 0; k < hc; ++k) {
            int idx = j * hc + k;
            comb_out[idx] = mixes[idx + 2 * hc] * hc_scale[2] + hc_base[idx + 2 * hc];
        }
    }
    // Initial row softmax + eps
    for (int j = 0; j < hc; ++j) {
        float rmax = comb_out[j * hc];
        for (int k = 1; k < hc; ++k) rmax = std::max(rmax, comb_out[j * hc + k]);
        float rsum = 0.0f;
        for (int k = 0; k < hc; ++k) {
            comb_out[j * hc + k] = std::exp(comb_out[j * hc + k] - rmax);
            rsum += comb_out[j * hc + k];
        }
        for (int k = 0; k < hc; ++k) {
            comb_out[j * hc + k] = comb_out[j * hc + k] / rsum + eps;
        }
    }
    // First column normalization
    for (int k = 0; k < hc; ++k) {
        float csum = 0.0f;
        for (int j = 0; j < hc; ++j) csum += comb_out[j * hc + k];
        float inv = 1.0f / (csum + eps);
        for (int j = 0; j < hc; ++j) comb_out[j * hc + k] *= inv;
    }
    // Remaining (sinkhorn_iters - 1) alternating row/col normalizations
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        for (int j = 0; j < hc; ++j) {
            float rsum = 0.0f;
            for (int k = 0; k < hc; ++k) rsum += comb_out[j * hc + k];
            float inv = 1.0f / (rsum + eps);
            for (int k = 0; k < hc; ++k) comb_out[j * hc + k] *= inv;
        }
        for (int k = 0; k < hc; ++k) {
            float csum = 0.0f;
            for (int j = 0; j < hc; ++j) csum += comb_out[j * hc + k];
            float inv = 1.0f / (csum + eps);
            for (int j = 0; j < hc; ++j) comb_out[j * hc + k] *= inv;
        }
    }
}

struct RopeTable {
    int dim = 0;
    int max_seq = 0;
    std::vector<float> cos_tab; // [max_seq, dim/2]
    std::vector<float> sin_tab; // [max_seq, dim/2]

    static RopeTable build(int dim_, int max_seq_, int original_seq_len, float base,
                           float factor, float beta_fast, float beta_slow) {
        RopeTable rt;
        rt.dim = dim_;
        rt.max_seq = max_seq_;
        const int half = dim_ / 2;
        std::vector<float> freqs((size_t)half, 0.0f);
        for (int i = 0; i < half; ++i) {
            freqs[(size_t)i] = 1.0f / std::pow(base, (float)(2 * i) / (float)dim_);
        }
        if (original_seq_len > 0) {
            auto find_corr = [&](float n_rot) -> float {
                return (float)dim_ * std::log((float)original_seq_len / (n_rot * 2.0f * 3.14159265358979323846f)) /
                       (2.0f * std::log(base));
            };
            int low = std::max(0, (int)std::floor(find_corr(beta_fast)));
            int high = std::min(half - 1, (int)std::ceil(find_corr(beta_slow)));
            float fmin = (float)low;
            float fmax = (float)high + (low == high ? 0.001f : 0.0f);
            for (int i = 0; i < half; ++i) {
                float ramp = std::clamp(((float)i - fmin) / (fmax - fmin), 0.0f, 1.0f);
                float smooth = 1.0f - ramp;
                freqs[(size_t)i] = (freqs[(size_t)i] / factor) * (1.0f - smooth) + freqs[(size_t)i] * smooth;
            }
        }
        rt.cos_tab.resize((size_t)max_seq_ * (size_t)half);
        rt.sin_tab.resize((size_t)max_seq_ * (size_t)half);
        for (int t = 0; t < max_seq_; ++t) {
            for (int i = 0; i < half; ++i) {
                double ang = (double)t * (double)freqs[(size_t)i];
                rt.cos_tab[(size_t)t * (size_t)half + (size_t)i] = (float)std::cos(ang);
                rt.sin_tab[(size_t)t * (size_t)half + (size_t)i] = (float)std::sin(ang);
            }
        }
        return rt;
    }

    // Interleaved pairs (matches `torch.view_as_complex(x.unflatten(-1, (-1, 2)))`).
    void apply(float* vec, int pos, bool inverse = false) const noexcept {
        const int half = dim / 2;
        const float* c = cos_tab.data() + (size_t)pos * (size_t)half;
        const float* s = sin_tab.data() + (size_t)pos * (size_t)half;
        for (int i = 0; i < half; ++i) {
            float a = vec[2 * i];
            float b = vec[2 * i + 1];
            float ci = c[i];
            float si = inverse ? -s[i] : s[i];
            vec[2 * i]     = a * ci - b * si;
            vec[2 * i + 1] = a * si + b * ci;
        }
    }
};

} // namespace dsv4_math

enum class DsV4WeightDtype : uint8_t {
    F32 = 0,
    BF16 = 1,
    F8_E4M3 = 2,
    MXFP4 = 3,
};

struct DsV4LinearWeight {
    DsV4WeightDtype dtype = DsV4WeightDtype::BF16;
    int rows = 0;
    int cols = 0;
    int fp8_blk_m = 128;
    int fp8_blk_k = 128;
    int fp4_blk_k = 32;
    std::vector<uint8_t> data;
    std::vector<uint8_t> scale; // F8_E8M0 for F8_E4M3 or MXFP4

    void matvec(const float* x, float* y, bool quant_act_fp8 = false) const {
        std::vector<float> x_q;
        const float* xp = x;
        if (quant_act_fp8 && (dtype == DsV4WeightDtype::F8_E4M3 || dtype == DsV4WeightDtype::MXFP4)) {
            x_q.assign(x, x + cols);
            dsv4_math::act_quant_fp8_inplace(x_q.data(), cols, fp8_blk_k, true);
            xp = x_q.data();
        }
        if (dtype == DsV4WeightDtype::F32) {
            const float* wp = reinterpret_cast<const float*>(data.data());
            for (int r = 0; r < rows; ++r) {
                const float* row = wp + (size_t)r * (size_t)cols;
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) acc += (double)row[c] * (double)xp[c];
                y[r] = (float)acc;
            }
        } else if (dtype == DsV4WeightDtype::BF16) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(data.data());
            for (int r = 0; r < rows; ++r) {
                const uint16_t* row = wp + (size_t)r * (size_t)cols;
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) acc += (double)dsv4_math::bf16_to_f32(row[c]) * (double)xp[c];
                y[r] = (float)acc;
            }
        } else if (dtype == DsV4WeightDtype::F8_E4M3) {
            const int sk_cols = (cols + fp8_blk_k - 1) / fp8_blk_k;
            const uint8_t* wp = data.data();
            const uint8_t* sp = scale.data();
            for (int r = 0; r < rows; ++r) {
                const uint8_t* row = wp + (size_t)r * (size_t)cols;
                const uint8_t* srow = sp + (size_t)(r / fp8_blk_m) * (size_t)sk_cols;
                double acc = 0.0;
                for (int bk = 0; bk < sk_cols; ++bk) {
                    int c0 = bk * fp8_blk_k;
                    int c1 = std::min(cols, c0 + fp8_blk_k);
                    float wsc = dsv4_math::e8m0_to_f32(srow[bk]);
                    double blk_acc = 0.0;
                    for (int c = c0; c < c1; ++c) {
                        blk_acc += (double)dsv4_math::fp8_e4m3_to_f32(row[c]) * (double)xp[c];
                    }
                    acc += blk_acc * (double)wsc;
                }
                y[r] = (float)acc;
            }
        } else if (dtype == DsV4WeightDtype::MXFP4) {
            const int half_cols = cols / 2;
            const int sk_cols = cols / fp4_blk_k;
            const uint8_t* wp = data.data();
            const uint8_t* sp = scale.data();
            for (int r = 0; r < rows; ++r) {
                const uint8_t* row = wp + (size_t)r * (size_t)half_cols;
                const uint8_t* srow = sp + (size_t)r * (size_t)sk_cols;
                double acc = 0.0;
                for (int bk = 0; bk < sk_cols; ++bk) {
                    int c0 = bk * fp4_blk_k;
                    float wsc = dsv4_math::e8m0_to_f32(srow[bk]);
                    double blk_acc = 0.0;
                    for (int j = 0; j < fp4_blk_k; j += 2) {
                        uint8_t packed = row[(c0 + j) >> 1];
                        float w0 = dsv4_math::fp4_e2m1_to_f32(packed & 0x0Fu);
                        float w1 = dsv4_math::fp4_e2m1_to_f32((packed >> 4) & 0x0Fu);
                        blk_acc += (double)w0 * (double)xp[c0 + j] + (double)w1 * (double)xp[c0 + j + 1];
                    }
                    acc += blk_acc * (double)wsc;
                }
                y[r] = (float)acc;
            }
        }
    }
};

struct DsV4ExpertWeights {
    DsV4LinearWeight w1; // [I, D]
    DsV4LinearWeight w2; // [D, I]
    DsV4LinearWeight w3; // [I, D]
};

struct DsV4Compressor {
    int dim = 0;
    int head_dim = 0;
    int rope_head_dim = 0;
    int ratio = 0;
    bool overlap = false;
    bool rotate = false;
    float norm_eps = 1e-6f;
    int fp4_block_size = 32;

    DsV4LinearWeight wkv;   // [coff * head_dim, dim]
    DsV4LinearWeight wgate; // [coff * head_dim, dim]
    std::vector<float> ape; // [ratio, coff * head_dim]
    std::vector<float> norm_w; // [head_dim]

    // Incremental decode state (FP32)
    std::vector<float> kv_state;    // [coff * ratio, coff * head_dim]
    std::vector<float> score_state; // [coff * ratio, coff * head_dim]

    void reset() {
        const int coff = overlap ? 2 : 1;
        const size_t n = (size_t)(coff * ratio) * (size_t)(coff * head_dim);
        kv_state.assign(n, 0.0f);
        score_state.assign(n, -std::numeric_limits<float>::infinity());
    }

    // Feed 1 token at `pos`, optionally writing compressed KV into `kv_cache_dst` (stride `head_dim`).
    // Returns true if a compressed block was emitted at slot `pos / ratio`.
    bool step_token(const float* x, int pos, const dsv4_math::RopeTable& rope,
                    uint16_t* kv_cache_dst, bool apply_qat = true) {
        const int coff = overlap ? 2 : 1;
        const int out_dim = coff * head_dim;
        std::vector<float> kv((size_t)out_dim);
        std::vector<float> sc((size_t)out_dim);
        wkv.matvec(x, kv.data(), false);
        wgate.matvec(x, sc.data(), false);

        const int slot_in_win = pos % ratio;
        const float* ape_row = ape.data() + (size_t)slot_in_win * (size_t)out_dim;
        for (int i = 0; i < out_dim; ++i) sc[i] += ape_row[i];

        const int dst_row = (overlap ? ratio : 0) + slot_in_win;
        std::memcpy(kv_state.data() + (size_t)dst_row * (size_t)out_dim, kv.data(), (size_t)out_dim * sizeof(float));
        std::memcpy(score_state.data() + (size_t)dst_row * (size_t)out_dim, sc.data(), (size_t)out_dim * sizeof(float));

        const bool should_compress = ((pos + 1) % ratio) == 0;
        if (!should_compress) return false;

        std::vector<float> pooled((size_t)head_dim, 0.0f);
        const int win_len = overlap ? (2 * ratio) : ratio;
        for (int d = 0; d < head_dim; ++d) {
            float smax = -std::numeric_limits<float>::infinity();
            for (int r = 0; r < win_len; ++r) {
                int col = overlap ? ((r < ratio) ? d : (head_dim + d)) : d;
                smax = std::max(smax, score_state[(size_t)r * (size_t)out_dim + (size_t)col]);
            }
            double sum_e = 0.0;
            double acc = 0.0;
            for (int r = 0; r < win_len; ++r) {
                int col = overlap ? ((r < ratio) ? d : (head_dim + d)) : d;
                float s = score_state[(size_t)r * (size_t)out_dim + (size_t)col];
                double e = std::isfinite(s) ? std::exp((double)(s - smax)) : 0.0;
                sum_e += e;
                acc += e * (double)kv_state[(size_t)r * (size_t)out_dim + (size_t)col];
            }
            pooled[(size_t)d] = (sum_e > 0.0) ? (float)(acc / sum_e) : 0.0f;
        }
        if (overlap) {
            // Shift current window into overlap prefix for next block
            std::memcpy(kv_state.data(), kv_state.data() + (size_t)ratio * (size_t)out_dim,
                        (size_t)ratio * (size_t)out_dim * sizeof(float));
            std::memcpy(score_state.data(), score_state.data() + (size_t)ratio * (size_t)out_dim,
                        (size_t)ratio * (size_t)out_dim * sizeof(float));
        }

        // Norm -> RoPE -> optional Hadamard + QAT -> store BF16
        for (int d = 0; d < head_dim; ++d) pooled[(size_t)d] = dsv4_math::round_bf16(pooled[(size_t)d]);
        dsv4_math::rmsnorm_f32(pooled.data(), norm_w.data(), pooled.data(), head_dim, norm_eps);
        for (int d = 0; d < head_dim; ++d) pooled[(size_t)d] = dsv4_math::round_bf16(pooled[(size_t)d]);

        int rope_pos = pos + 1 - ratio;
        rope.apply(pooled.data() + (head_dim - rope_head_dim), rope_pos, false);

        if (rotate) {
            dsv4_math::hadamard_transform_inplace(pooled.data(), head_dim);
            if (apply_qat) dsv4_math::act_quant_fp4_inplace(pooled.data(), head_dim, fp4_block_size);
        } else if (apply_qat) {
            int nope = head_dim - rope_head_dim;
            if (nope > 0 && (nope % 64) == 0) {
                dsv4_math::act_quant_fp8_inplace(pooled.data(), nope, 64, true);
            }
        }

        const int comp_slot = pos / ratio;
        uint16_t* dst = kv_cache_dst + (size_t)comp_slot * (size_t)head_dim;
        for (int d = 0; d < head_dim; ++d) dst[d] = dsv4_math::f32_to_bf16(pooled[(size_t)d]);
        return true;
    }
};

struct DsV4Indexer {
    int n_heads = 64;
    int head_dim = 128;
    int rope_head_dim = 64;
    int topk = 512;
    int ratio = 4;
    int fp4_block_size = 32;

    DsV4LinearWeight wq_b;         // [n_heads * head_dim, q_lora_rank]
    DsV4LinearWeight weights_proj; // [n_heads, dim]
    DsV4Compressor compressor;
    std::vector<uint16_t> kv_cache; // [max_seq / ratio, head_dim]

    void reset(int max_seq) {
        kv_cache.assign((size_t)(max_seq / ratio + 1) * (size_t)head_dim, 0u);
        compressor.reset();
    }

    // Computes compressed KV update and returns top-k compressed block indices (+ offset).
    std::vector<int32_t> step(
        const float* x, const float* qr, int pos, int offset,
        const dsv4_math::RopeTable& rope, bool quant_act_fp8, bool apply_qat) {
        std::vector<float> q((size_t)n_heads * (size_t)head_dim);
        wq_b.matvec(qr, q.data(), quant_act_fp8);
        for (int h = 0; h < n_heads; ++h) {
            float* qh = q.data() + (size_t)h * (size_t)head_dim;
            rope.apply(qh + (head_dim - rope_head_dim), pos, false);
            dsv4_math::hadamard_transform_inplace(qh, head_dim);
            if (apply_qat) dsv4_math::act_quant_fp4_inplace(qh, head_dim, fp4_block_size);
        }

        compressor.step_token(x, pos, rope, kv_cache.data(), apply_qat);

        const int n_comp = (pos + 1) / ratio;
        if (n_comp <= 0) return {};

        std::vector<float> w((size_t)n_heads);
        weights_proj.matvec(x, w.data(), false);
        const float scale = (1.0f / std::sqrt((float)head_dim)) * (1.0f / std::sqrt((float)n_heads));
        for (int h = 0; h < n_heads; ++h) w[(size_t)h] *= scale;

        std::vector<std::pair<float, int32_t>> scored((size_t)n_comp);
        for (int t = 0; t < n_comp; ++t) {
            const uint16_t* kvt = kv_cache.data() + (size_t)t * (size_t)head_dim;
            double total = 0.0;
            for (int h = 0; h < n_heads; ++h) {
                const float* qh = q.data() + (size_t)h * (size_t)head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += (double)qh[d] * (double)dsv4_math::bf16_to_f32(kvt[d]);
                }
                if (dot > 0.0) total += dot * (double)w[(size_t)h];
            }
            scored[(size_t)t] = {(float)total, (int32_t)(t + offset)};
        }

        const int k = std::min(topk, n_comp);
        std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        std::vector<int32_t> idxs((size_t)k);
        for (int i = 0; i < k; ++i) idxs[(size_t)i] = scored[(size_t)i].second;
        return idxs;
    }
};

struct DsV4Layer {
    int layer_id = 0;
    int compress_ratio = 0;
    bool is_hash = false;

    // mHC parameters (F32)
    std::vector<float> hc_attn_fn, hc_attn_base, hc_attn_scale;
    std::vector<float> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;

    // Norms (F32 weights loaded from BF16)
    std::vector<float> attn_norm_w, ffn_norm_w, q_norm_w, kv_norm_w;

    // Attention
    std::vector<float> attn_sink; // [n_heads] F32
    DsV4LinearWeight wq_a, wq_b, wkv, wo_a, wo_b;
    bool has_compressor = false;
    DsV4Compressor compressor;
    bool has_indexer = false;
    DsV4Indexer indexer;

    // KV Cache: [window_size + (compress_ratio ? max_seq / compress_ratio : 0), head_dim]
    std::vector<uint16_t> kv_cache;

    // MoE Router & Shared Expert
    DsV4LinearWeight gate_w;       // [n_routed_experts, dim]
    std::vector<float> gate_bias;  // [n_routed_experts] (when !is_hash)
    std::vector<int32_t> tid2eid;  // [vocab_size * topk] (when is_hash)
    DsV4ExpertWeights shared_expert;

    // Routed experts (either resident in RAM or streamed via SafetensorsFile)
    std::vector<DsV4ExpertWeights> resident_experts;
};

class DeepSeekV4CpuModel {
public:
    DeepSeekV4Config cfg;
    int max_seq_len = 4096;
    int max_chunk = 512;
    int max_batch_tokens = 512;
    int max_slots = 1;
    int num_snapshots = 0;
    int num_kv_blocks = 0;
    int draft_k = 0;
    int tp_size = 1;
    std::string dflash2_dir;
    size_t vram_expert_budget_bytes = 0;
    size_t ram_expert_budget_bytes = 0;
    double model_load_s = 0.0;

    bool simulate_act_fp8 = false; // Precision-First default: FP32 activations; true matches model.py FP8 act_quant
    bool apply_qat_kv = true;      // Matches QAT act_quant/fp4_act_quant on KV & Indexer

    SafetensorsFile sf;
    bool stream_experts = false;
    size_t ram_expert_limit = 0; // max cached experts when streaming (0 = keep all in RAM)

    DsV4LinearWeight embed;
    DsV4LinearWeight head;
    std::vector<float> norm_w;
    std::vector<float> hc_head_fn, hc_head_base, hc_head_scale;
    std::vector<DsV4Layer> layers;

    dsv4_math::RopeTable rope_win;
    dsv4_math::RopeTable rope_comp;

    // Streaming LRU expert cache (key = layer_id * n_routed_experts + expert_id)
    struct CachedExpert {
        uint64_t last_use = 0;
        DsV4ExpertWeights weights;
    };
    mutable uint64_t lru_clock_ = 0;
    mutable std::unordered_map<int64_t, CachedExpert> expert_lru_;
    mutable uint64_t stat_expert_hits_ = 0;
    mutable uint64_t stat_expert_misses_ = 0;

private:
    static std::vector<float> load_f32_vec(const SafetensorsFile& f, const std::string& name) {
        const auto& m = f.info(name);
        std::vector<uint8_t> raw;
        f.load_to_host(name, raw);
        if (m.dtype == "F32") {
            size_t n = m.nbytes / sizeof(float);
            std::vector<float> out(n);
            std::memcpy(out.data(), raw.data(), m.nbytes);
            return out;
        }
        if (m.dtype == "BF16") {
            size_t n = m.nbytes / sizeof(uint16_t);
            std::vector<float> out(n);
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = dsv4_math::bf16_to_f32(bp[i]);
            return out;
        }
        throw std::runtime_error("Unsupported vector dtype '" + m.dtype + "' for " + name);
    }

    DsV4LinearWeight load_linear(const std::string& w_name, const std::string& sc_name = "") const {
        const auto& m = sf.info(w_name);
        if (m.shape.size() != 2) {
            throw std::runtime_error("Expected 2D weight for " + w_name);
        }
        DsV4LinearWeight w;
        w.rows = (int)m.shape[0];
        w.fp8_blk_m = cfg.fp8_block_m;
        w.fp8_blk_k = cfg.fp8_block_k;
        w.fp4_blk_k = cfg.fp4_block_size;
        sf.load_to_host(w_name, w.data);

        if (m.dtype == "F32") {
            w.dtype = DsV4WeightDtype::F32;
            w.cols = (int)m.shape[1];
        } else if (m.dtype == "BF16") {
            w.dtype = DsV4WeightDtype::BF16;
            w.cols = (int)m.shape[1];
        } else if (m.dtype == "F8_E4M3") {
            w.dtype = DsV4WeightDtype::F8_E4M3;
            w.cols = (int)m.shape[1];
            const std::string sn = sc_name.empty() ? (w_name.substr(0, w_name.size() - 7) + ".scale") : sc_name;
            sf.load_to_host(sn, w.scale);
        } else if (m.dtype == "I8" || m.dtype == "U8") {
            w.dtype = DsV4WeightDtype::MXFP4;
            w.cols = (int)m.shape[1] * 2;
            const std::string sn = sc_name.empty() ? (w_name.substr(0, w_name.size() - 7) + ".scale") : sc_name;
            sf.load_to_host(sn, w.scale);
        } else {
            throw std::runtime_error("Unsupported linear dtype '" + m.dtype + "' for " + w_name);
        }
        return w;
    }

    DsV4ExpertWeights load_expert(int il, int eid) const {
        const std::string p = "layers." + std::to_string(il) + ".ffn.experts." + std::to_string(eid) + ".";
        DsV4ExpertWeights ex;
        ex.w1 = load_linear(p + "w1.weight", p + "w1.scale");
        ex.w2 = load_linear(p + "w2.weight", p + "w2.scale");
        ex.w3 = load_linear(p + "w3.weight", p + "w3.scale");
        return ex;
    }

    const DsV4ExpertWeights& get_expert(int il, int eid) const {
        if (!stream_experts) {
            ++stat_expert_hits_;
            return layers[(size_t)il].resident_experts[(size_t)eid];
        }
        const int64_t key = (int64_t)il * (int64_t)cfg.n_routed_experts + (int64_t)eid;
        auto it = expert_lru_.find(key);
        if (it != expert_lru_.end()) {
            it->second.last_use = ++lru_clock_;
            ++stat_expert_hits_;
            return it->second.weights;
        }
        ++stat_expert_misses_;
        if (ram_expert_limit > 0 && expert_lru_.size() >= ram_expert_limit) {
            auto victim = expert_lru_.begin();
            for (auto i = expert_lru_.begin(); i != expert_lru_.end(); ++i) {
                if (i->second.last_use < victim->second.last_use) victim = i;
            }
            expert_lru_.erase(victim);
        }
        CachedExpert ce;
        ce.last_use = ++lru_clock_;
        ce.weights = load_expert(il, eid);
        auto [ins, _] = expert_lru_.emplace(key, std::move(ce));
        return ins->second.weights;
    }

    void run_expert(const DsV4ExpertWeights& ex, const float* x, float route_weight, float* out_f32) const {
        const int I = cfg.moe_intermediate_size;
        const int D = cfg.hidden_size;
        std::vector<float> gate((size_t)I), up((size_t)I), act((size_t)I), down((size_t)D);
        ex.w1.matvec(x, gate.data(), simulate_act_fp8);
        ex.w3.matvec(x, up.data(), simulate_act_fp8);
        for (int i = 0; i < I; ++i) {
            float g = gate[(size_t)i];
            float u = up[(size_t)i];
            if (cfg.swiglu_limit > 0.0f) {
                u = std::clamp(u, -cfg.swiglu_limit, cfg.swiglu_limit);
                g = std::min(g, cfg.swiglu_limit);
            }
            float h = dsv4_math::silu_f32(g) * u * route_weight;
            act[(size_t)i] = dsv4_math::round_bf16(h);
        }
        ex.w2.matvec(act.data(), down.data(), simulate_act_fp8);
        for (int d = 0; d < D; ++d) out_f32[d] += down[(size_t)d];
    }

public:
    void load(const std::string& model_dir, int max_seq = 4096, size_t max_ram_experts = 0) {
        auto t0 = std::chrono::steady_clock::now();
        max_seq_len = max_seq;
        cfg = DeepSeekV4Config::load_file(model_dir + "/config.json");
        sf.open_dir(model_dir);

        ram_expert_limit = max_ram_experts;
        stream_experts = (max_ram_experts > 0);
        expert_lru_.clear();
        stat_expert_hits_ = 0;
        stat_expert_misses_ = 0;

        embed = load_linear("embed.weight");
        head = load_linear("head.weight");
        norm_w = load_f32_vec(sf, "norm.weight");
        hc_head_fn = load_f32_vec(sf, "hc_head_fn");
        hc_head_base = load_f32_vec(sf, "hc_head_base");
        hc_head_scale = load_f32_vec(sf, "hc_head_scale");

        rope_win = dsv4_math::RopeTable::build(
            cfg.qk_rope_head_dim, max_seq, 0, cfg.rope_theta,
            cfg.rope_factor, cfg.beta_fast, cfg.beta_slow);
        rope_comp = dsv4_math::RopeTable::build(
            cfg.qk_rope_head_dim, max_seq, cfg.original_max_position_embeddings, cfg.compress_rope_theta,
            cfg.rope_factor, cfg.beta_fast, cfg.beta_slow);

        layers.clear();
        layers.resize((size_t)cfg.num_hidden_layers);
        for (int il = 0; il < cfg.num_hidden_layers; ++il) {
            auto& L = layers[(size_t)il];
            L.layer_id = il;
            L.compress_ratio = cfg.compress_ratio_for(il);
            L.is_hash = cfg.is_hash_layer(il);
            const std::string p = "layers." + std::to_string(il) + ".";

            L.hc_attn_fn    = load_f32_vec(sf, p + "hc_attn_fn");
            L.hc_attn_base  = load_f32_vec(sf, p + "hc_attn_base");
            L.hc_attn_scale = load_f32_vec(sf, p + "hc_attn_scale");
            L.hc_ffn_fn     = load_f32_vec(sf, p + "hc_ffn_fn");
            L.hc_ffn_base   = load_f32_vec(sf, p + "hc_ffn_base");
            L.hc_ffn_scale  = load_f32_vec(sf, p + "hc_ffn_scale");

            L.attn_norm_w = load_f32_vec(sf, p + "attn_norm.weight");
            L.ffn_norm_w  = load_f32_vec(sf, p + "ffn_norm.weight");
            L.q_norm_w    = load_f32_vec(sf, p + "attn.q_norm.weight");
            L.kv_norm_w   = load_f32_vec(sf, p + "attn.kv_norm.weight");
            L.attn_sink   = load_f32_vec(sf, p + "attn.attn_sink");

            L.wq_a = load_linear(p + "attn.wq_a.weight");
            L.wq_b = load_linear(p + "attn.wq_b.weight");
            L.wkv  = load_linear(p + "attn.wkv.weight");
            L.wo_a = load_linear(p + "attn.wo_a.weight");
            L.wo_b = load_linear(p + "attn.wo_b.weight");

            if (L.compress_ratio > 0) {
                L.has_compressor = true;
                auto& C = L.compressor;
                C.dim = cfg.hidden_size;
                C.head_dim = cfg.head_dim;
                C.rope_head_dim = cfg.qk_rope_head_dim;
                C.ratio = L.compress_ratio;
                C.overlap = (L.compress_ratio == 4);
                C.rotate = false;
                C.norm_eps = cfg.rms_norm_eps;
                C.fp4_block_size = cfg.fp4_block_size;
                C.wkv    = load_linear(p + "attn.compressor.wkv.weight");
                C.wgate  = load_linear(p + "attn.compressor.wgate.weight");
                C.ape    = load_f32_vec(sf, p + "attn.compressor.ape");
                C.norm_w = load_f32_vec(sf, p + "attn.compressor.norm.weight");

                if (L.compress_ratio == 4) {
                    L.has_indexer = true;
                    auto& I = L.indexer;
                    I.n_heads = cfg.index_n_heads;
                    I.head_dim = cfg.index_head_dim;
                    I.rope_head_dim = cfg.qk_rope_head_dim;
                    I.topk = cfg.index_topk;
                    I.ratio = L.compress_ratio;
                    I.fp4_block_size = cfg.fp4_block_size;
                    I.wq_b         = load_linear(p + "attn.indexer.wq_b.weight");
                    I.weights_proj = load_linear(p + "attn.indexer.weights_proj.weight");
                    I.compressor.dim = cfg.hidden_size;
                    I.compressor.head_dim = cfg.index_head_dim;
                    I.compressor.rope_head_dim = cfg.qk_rope_head_dim;
                    I.compressor.ratio = L.compress_ratio;
                    I.compressor.overlap = true;
                    I.compressor.rotate = true;
                    I.compressor.norm_eps = cfg.rms_norm_eps;
                    I.compressor.fp4_block_size = cfg.fp4_block_size;
                    I.compressor.wkv    = load_linear(p + "attn.indexer.compressor.wkv.weight");
                    I.compressor.wgate  = load_linear(p + "attn.indexer.compressor.wgate.weight");
                    I.compressor.ape    = load_f32_vec(sf, p + "attn.indexer.compressor.ape");
                    I.compressor.norm_w = load_f32_vec(sf, p + "attn.indexer.compressor.norm.weight");
                }
            }

            L.gate_w = load_linear(p + "ffn.gate.weight");
            if (L.is_hash) {
                const auto& tm = sf.info(p + "ffn.gate.tid2eid");
                std::vector<uint8_t> raw;
                sf.load_to_host(p + "ffn.gate.tid2eid", raw);
                if (tm.dtype == "I64") {
                    size_t n = tm.nbytes / sizeof(int64_t);
                    L.tid2eid.resize(n);
                    const int64_t* p64 = reinterpret_cast<const int64_t*>(raw.data());
                    for (size_t i = 0; i < n; ++i) L.tid2eid[i] = (int32_t)p64[i];
                } else if (tm.dtype == "I32") {
                    size_t n = tm.nbytes / sizeof(int32_t);
                    L.tid2eid.resize(n);
                    std::memcpy(L.tid2eid.data(), raw.data(), tm.nbytes);
                } else {
                    throw std::runtime_error("Unsupported tid2eid dtype: " + tm.dtype);
                }
            } else {
                L.gate_bias = load_f32_vec(sf, p + "ffn.gate.bias");
            }

            L.shared_expert.w1 = load_linear(p + "ffn.shared_experts.w1.weight", p + "ffn.shared_experts.w1.scale");
            L.shared_expert.w2 = load_linear(p + "ffn.shared_experts.w2.weight", p + "ffn.shared_experts.w2.scale");
            L.shared_expert.w3 = load_linear(p + "ffn.shared_experts.w3.weight", p + "ffn.shared_experts.w3.scale");

            if (!stream_experts) {
                L.resident_experts.resize((size_t)cfg.n_routed_experts);
                for (int e = 0; e < cfg.n_routed_experts; ++e) {
                    L.resident_experts[(size_t)e] = load_expert(il, e);
                }
            }
        }
        reset_cache();
        auto t1 = std::chrono::steady_clock::now();
        model_load_s = std::chrono::duration<double>(t1 - t0).count();
    }

    void load_for_server(const std::string& model_dir, int max_seq, int max_ram_experts) {
        max_slots = 1;
        load(model_dir, max_seq, (size_t)max_ram_experts);
    }

    void reset_cache() {
        for (auto& L : layers) {
            size_t comp_slots = (L.compress_ratio > 0) ? (size_t)(max_seq_len / L.compress_ratio + 1) : 0u;
            size_t total_slots = (size_t)cfg.sliding_window + comp_slots;
            L.kv_cache.assign(total_slots * (size_t)cfg.head_dim, 0u);
            if (L.has_compressor) L.compressor.reset();
            if (L.has_indexer) L.indexer.reset(max_seq_len);
        }
    }

    void reset_cache(int /*slot_id*/) { reset_cache(); }

    // Processes one token at `pos` through all layers and returns logits [vocab_size] if `compute_logits`.
    std::vector<float> step_token(int32_t token_id, int pos, bool compute_logits = true) {
        if (pos < 0 || pos >= max_seq_len) {
            throw std::out_of_range("DeepSeekV4CpuModel::step_token: pos=" + std::to_string(pos) +
                                    " out of bounds [0, " + std::to_string(max_seq_len) + ")");
        }
        if (token_id < 0 || token_id >= cfg.vocab_size) {
            throw std::out_of_range("DeepSeekV4CpuModel::step_token: token_id out of bounds");
        }
        const int D = cfg.hidden_size;
        const int HC = cfg.hc_mult;
        const int H = cfg.num_attention_heads;
        const int HD = cfg.head_dim;
        const int RD = cfg.qk_rope_head_dim;
        const int WIN = cfg.sliding_window;
        const int OG = cfg.o_groups;
        const int OL = cfg.o_lora_rank;

        // 1. Embedding lookup & HC expansion [HC, D]
        std::vector<float> h((size_t)HC * (size_t)D, 0.0f);
        if (embed.dtype == DsV4WeightDtype::BF16) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(embed.data.data()) + (size_t)token_id * (size_t)D;
            for (int d = 0; d < D; ++d) {
                float v = dsv4_math::bf16_to_f32(row[d]);
                for (int c = 0; c < HC; ++c) h[(size_t)c * (size_t)D + (size_t)d] = v;
            }
        } else {
            const float* row = reinterpret_cast<const float*>(embed.data.data()) + (size_t)token_id * (size_t)D;
            for (int d = 0; d < D; ++d) {
                for (int c = 0; c < HC; ++c) h[(size_t)c * (size_t)D + (size_t)d] = row[d];
            }
        }

        const int mix_hc = (2 + HC) * HC;
        std::vector<float> mixes((size_t)mix_hc), pre((size_t)HC), post((size_t)HC), comb((size_t)(HC * HC));
        std::vector<float> x_sub((size_t)D), x_norm((size_t)D), sub_out((size_t)D), residual((size_t)HC * (size_t)D);

        auto run_hc_pre = [&](const std::vector<float>& st, const std::vector<float>& fn,
                              const std::vector<float>& sc, const std::vector<float>& base) {
            double ss = 0.0;
            const int hc_d = HC * D;
            for (int i = 0; i < hc_d; ++i) ss += (double)st[(size_t)i] * (double)st[(size_t)i];
            float rsqrt = (float)(1.0 / std::sqrt(ss / (double)hc_d + (double)cfg.rms_norm_eps));
            for (int m = 0; m < mix_hc; ++m) {
                const float* row = fn.data() + (size_t)m * (size_t)hc_d;
                double acc = 0.0;
                for (int i = 0; i < hc_d; ++i) acc += (double)row[i] * (double)st[(size_t)i];
                mixes[(size_t)m] = (float)acc * rsqrt;
            }
            dsv4_math::hc_split_sinkhorn(mixes.data(), sc.data(), base.data(), HC,
                                         cfg.hc_sinkhorn_iters, cfg.hc_eps,
                                         pre.data(), post.data(), comb.data());
            std::fill(x_sub.begin(), x_sub.end(), 0.0f);
            for (int c = 0; c < HC; ++c) {
                for (int d = 0; d < D; ++d) x_sub[(size_t)d] += pre[(size_t)c] * st[(size_t)c * (size_t)D + (size_t)d];
            }
            for (int d = 0; d < D; ++d) x_sub[(size_t)d] = dsv4_math::round_bf16(x_sub[(size_t)d]);
        };

        // Exact match to `model.py:692`: y[j, d] = post[j] * x[d] + sum_i comb[i, j] * residual[i, d]
        auto run_hc_post = [&](const std::vector<float>& x_in, const std::vector<float>& res, std::vector<float>& out) {
            for (int j = 0; j < HC; ++j) {
                for (int d = 0; d < D; ++d) {
                    double acc = (double)post[(size_t)j] * (double)x_in[(size_t)d];
                    for (int i = 0; i < HC; ++i) {
                        acc += (double)comb[(size_t)i * (size_t)HC + (size_t)j] *
                               (double)res[(size_t)i * (size_t)D + (size_t)d];
                    }
                    out[(size_t)j * (size_t)D + (size_t)d] = dsv4_math::round_bf16((float)acc);
                }
            }
        };

        for (int il = 0; il < cfg.num_hidden_layers; ++il) {
            auto& L = layers[(size_t)il];
            const auto& rope = (L.compress_ratio > 0) ? rope_comp : rope_win;

            // --- Attention sublayer ---
            residual = h;
            run_hc_pre(h, L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base);
            dsv4_math::rmsnorm_f32(x_sub.data(), L.attn_norm_w.data(), x_norm.data(), D, cfg.rms_norm_eps);
            for (int d = 0; d < D; ++d) x_norm[(size_t)d] = dsv4_math::round_bf16(x_norm[(size_t)d]);

            // Q path
            std::vector<float> qr((size_t)cfg.q_lora_rank);
            L.wq_a.matvec(x_norm.data(), qr.data(), simulate_act_fp8);
            dsv4_math::rmsnorm_f32(qr.data(), L.q_norm_w.data(), qr.data(), cfg.q_lora_rank, cfg.rms_norm_eps);
            for (float& v : qr) v = dsv4_math::round_bf16(v);

            std::vector<float> q((size_t)H * (size_t)HD);
            L.wq_b.matvec(qr.data(), q.data(), simulate_act_fp8);
            for (int hh = 0; hh < H; ++hh) {
                float* qh = q.data() + (size_t)hh * (size_t)HD;
                dsv4_math::rmsnorm_f32(qh, nullptr, qh, HD, cfg.rms_norm_eps);
                rope.apply(qh + (HD - RD), pos, false);
                for (int d = 0; d < HD; ++d) qh[d] = dsv4_math::round_bf16(qh[d]);
            }

            // Window KV write
            std::vector<float> kv((size_t)HD);
            L.wkv.matvec(x_norm.data(), kv.data(), simulate_act_fp8);
            dsv4_math::rmsnorm_f32(kv.data(), L.kv_norm_w.data(), kv.data(), HD, cfg.rms_norm_eps);
            rope.apply(kv.data() + (HD - RD), pos, false);
            if (apply_qat_kv && (HD - RD) > 0 && ((HD - RD) % 64) == 0) {
                dsv4_math::act_quant_fp8_inplace(kv.data(), HD - RD, 64, true);
            }
            const int win_slot = pos % WIN;
            uint16_t* kv_dst = L.kv_cache.data() + (size_t)win_slot * (size_t)HD;
            for (int d = 0; d < HD; ++d) kv_dst[d] = dsv4_math::f32_to_bf16(kv[(size_t)d]);

            // Build topk_idxs: sliding window + compressed KV
            std::vector<int32_t> topk_idxs;
            const int n_win = std::min(WIN, pos + 1);
            topk_idxs.reserve((size_t)n_win + (size_t)cfg.index_topk);
            if (pos >= WIN - 1) {
                int sp = pos % WIN;
                for (int i = sp + 1; i < WIN; ++i) topk_idxs.push_back(i);
                for (int i = 0; i <= sp; ++i) topk_idxs.push_back(i);
            } else {
                for (int i = 0; i <= pos; ++i) topk_idxs.push_back(i);
            }

            if (L.has_compressor) {
                L.compressor.step_token(x_norm.data(), pos, rope,
                                        L.kv_cache.data() + (size_t)WIN * (size_t)HD, apply_qat_kv);
                if (L.has_indexer) {
                    auto comp_idxs = L.indexer.step(x_norm.data(), qr.data(), pos, WIN, rope,
                                                    simulate_act_fp8, apply_qat_kv);
                    topk_idxs.insert(topk_idxs.end(), comp_idxs.begin(), comp_idxs.end());
                } else {
                    const int n_comp = (pos + 1) / L.compress_ratio;
                    for (int c = 0; c < n_comp; ++c) topk_idxs.push_back(WIN + c);
                }
            }

            // Sparse attention with online softmax + attn_sink (FP32)
            std::vector<float> attn_o((size_t)H * (size_t)HD, 0.0f);
            const float sm_scale = 1.0f / std::sqrt((float)HD);
            for (int hh = 0; hh < H; ++hh) {
                const float* qh = q.data() + (size_t)hh * (size_t)HD;
                float* oh = attn_o.data() + (size_t)hh * (size_t)HD;
                float smax = -std::numeric_limits<float>::infinity();
                std::vector<float> scores(topk_idxs.size());
                for (size_t ti = 0; ti < topk_idxs.size(); ++ti) {
                    int32_t kidx = topk_idxs[ti];
                    const uint16_t* krow = L.kv_cache.data() + (size_t)kidx * (size_t)HD;
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += (double)qh[d] * (double)dsv4_math::bf16_to_f32(krow[d]);
                    float sc = (float)dot * sm_scale;
                    scores[ti] = sc;
                    if (sc > smax) smax = sc;
                }
                double sum_e = 0.0;
                for (size_t ti = 0; ti < topk_idxs.size(); ++ti) {
                    double e = std::exp((double)(scores[ti] - smax));
                    sum_e += e;
                    int32_t kidx = topk_idxs[ti];
                    const uint16_t* krow = L.kv_cache.data() + (size_t)kidx * (size_t)HD;
                    for (int d = 0; d < HD; ++d) oh[d] += (float)(e * (double)dsv4_math::bf16_to_f32(krow[d]));
                }
                sum_e += std::exp((double)(L.attn_sink[(size_t)hh] - smax));
                float inv_sum = (float)(1.0 / sum_e);
                for (int d = 0; d < HD; ++d) oh[d] *= inv_sum;
                // Inverse RoPE on output tail
                rope.apply(oh + (HD - RD), pos, true);
                for (int d = 0; d < HD; ++d) oh[d] = dsv4_math::round_bf16(oh[d]);
            }

            // Grouped low-rank output projection: wo_a [OG*OL, (H/OG)*HD] -> wo_b [D, OG*OL]
            const int g_in = (H / OG) * HD;
            std::vector<float> o_mid((size_t)(OG * OL), 0.0f);
            for (int g = 0; g < OG; ++g) {
                const float* og_in = attn_o.data() + (size_t)g * (size_t)g_in;
                float* og_out = o_mid.data() + (size_t)g * (size_t)OL;
                const int r_base = g * OL;
                if (L.wo_a.dtype == DsV4WeightDtype::F8_E4M3) {
                    const int sk_cols = (g_in + cfg.fp8_block_k - 1) / cfg.fp8_block_k;
                    for (int r = 0; r < OL; ++r) {
                        int wr = r_base + r;
                        const uint8_t* wrow = L.wo_a.data.data() + (size_t)wr * (size_t)g_in;
                        const uint8_t* srow = L.wo_a.scale.data() + (size_t)(wr / cfg.fp8_block_m) * (size_t)sk_cols;
                        double acc = 0.0;
                        for (int bk = 0; bk < sk_cols; ++bk) {
                            int c0 = bk * cfg.fp8_block_k;
                            int c1 = std::min(g_in, c0 + cfg.fp8_block_k);
                            float wsc = dsv4_math::e8m0_to_f32(srow[bk]);
                            double bacc = 0.0;
                            for (int c = c0; c < c1; ++c) bacc += (double)dsv4_math::fp8_e4m3_to_f32(wrow[c]) * (double)og_in[c];
                            acc += bacc * (double)wsc;
                        }
                        og_out[r] = dsv4_math::round_bf16((float)acc);
                    }
                } else {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(L.wo_a.data.data());
                    const float* fp = reinterpret_cast<const float*>(L.wo_a.data.data());
                    for (int r = 0; r < OL; ++r) {
                        int wr = r_base + r;
                        double acc = 0.0;
                        if (L.wo_a.dtype == DsV4WeightDtype::BF16) {
                            const uint16_t* wrow = bp + (size_t)wr * (size_t)g_in;
                            for (int c = 0; c < g_in; ++c) acc += (double)dsv4_math::bf16_to_f32(wrow[c]) * (double)og_in[c];
                        } else {
                            const float* wrow = fp + (size_t)wr * (size_t)g_in;
                            for (int c = 0; c < g_in; ++c) acc += (double)wrow[c] * (double)og_in[c];
                        }
                        og_out[r] = dsv4_math::round_bf16((float)acc);
                    }
                }
            }
            L.wo_b.matvec(o_mid.data(), sub_out.data(), simulate_act_fp8);
            for (int d = 0; d < D; ++d) sub_out[(size_t)d] = dsv4_math::round_bf16(sub_out[(size_t)d]);
            run_hc_post(sub_out, residual, h);

            // --- MoE FFN sublayer ---
            residual = h;
            run_hc_pre(h, L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base);
            dsv4_math::rmsnorm_f32(x_sub.data(), L.ffn_norm_w.data(), x_norm.data(), D, cfg.rms_norm_eps);
            for (int d = 0; d < D; ++d) x_norm[(size_t)d] = dsv4_math::round_bf16(x_norm[(size_t)d]);

            // Router (FP32)
            std::vector<float> scores((size_t)cfg.n_routed_experts);
            L.gate_w.matvec(x_norm.data(), scores.data(), false);
            for (float& s : scores) {
                if (cfg.scoring_func == "sigmoid") s = dsv4_math::sigmoid_f32(s);
                else if (cfg.scoring_func == "sqrtsoftplus") s = std::sqrt(dsv4_math::softplus_f32(s));
            }
            if (cfg.scoring_func == "softmax") {
                float sm = *std::max_element(scores.begin(), scores.end());
                double sum = 0.0;
                for (float& s : scores) { s = std::exp(s - sm); sum += s; }
                for (float& s : scores) s = (float)(s / sum);
            }

            std::vector<int32_t> eids((size_t)cfg.num_experts_per_tok);
            if (L.is_hash) {
                const int32_t* row = L.tid2eid.data() + (size_t)token_id * (size_t)cfg.num_experts_per_tok;
                for (int k = 0; k < cfg.num_experts_per_tok; ++k) eids[(size_t)k] = row[k];
            } else {
                std::vector<std::pair<float, int32_t>> cand((size_t)cfg.n_routed_experts);
                for (int e = 0; e < cfg.n_routed_experts; ++e) {
                    cand[(size_t)e] = {scores[(size_t)e] + L.gate_bias[(size_t)e], e};
                }
                std::partial_sort(cand.begin(), cand.begin() + cfg.num_experts_per_tok, cand.end(),
                                  [](const auto& a, const auto& b) {
                                      if (a.first != b.first) return a.first > b.first;
                                      return a.second < b.second;
                                  });
                for (int k = 0; k < cfg.num_experts_per_tok; ++k) eids[(size_t)k] = cand[(size_t)k].second;
            }

            std::vector<float> ewts((size_t)cfg.num_experts_per_tok);
            double wsum = 0.0;
            for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
                ewts[(size_t)k] = scores[(size_t)eids[(size_t)k]];
                wsum += ewts[(size_t)k];
            }
            for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
                if (cfg.scoring_func != "softmax" && cfg.norm_topk_prob && wsum > 0.0) {
                    ewts[(size_t)k] = (float)((double)ewts[(size_t)k] / wsum);
                }
                ewts[(size_t)k] *= cfg.routed_scaling_factor;
            }

            // Deterministic expert order + single FP32 accumulator (Precision-First!)
            std::vector<int> order((size_t)cfg.num_experts_per_tok);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return eids[(size_t)a] < eids[(size_t)b]; });

            std::fill(sub_out.begin(), sub_out.end(), 0.0f);
            for (int oi : order) {
                const auto& ex = get_expert(il, eids[(size_t)oi]);
                run_expert(ex, x_norm.data(), ewts[(size_t)oi], sub_out.data());
            }
            run_expert(L.shared_expert, x_norm.data(), 1.0f, sub_out.data());
            for (int d = 0; d < D; ++d) sub_out[(size_t)d] = dsv4_math::round_bf16(sub_out[(size_t)d]);
            run_hc_post(sub_out, residual, h);
        }

        if (!compute_logits) return {};

        // Final hc_head (HC -> 1) -> RMSNorm -> BF16/FP32 lm_head
        const int hc_d = HC * D;
        double ss = 0.0;
        for (int i = 0; i < hc_d; ++i) ss += (double)h[(size_t)i] * (double)h[(size_t)i];
        float rsqrt = (float)(1.0 / std::sqrt(ss / (double)hc_d + (double)cfg.rms_norm_eps));
        std::vector<float> h_final((size_t)D, 0.0f);
        for (int c = 0; c < HC; ++c) {
            const float* row = hc_head_fn.data() + (size_t)c * (size_t)hc_d;
            double acc = 0.0;
            for (int i = 0; i < hc_d; ++i) acc += (double)row[i] * (double)h[(size_t)i];
            float p = dsv4_math::sigmoid_f32((float)acc * rsqrt * hc_head_scale[0] + hc_head_base[(size_t)c]) + cfg.hc_eps;
            for (int d = 0; d < D; ++d) h_final[(size_t)d] += p * h[(size_t)c * (size_t)D + (size_t)d];
        }
        for (int d = 0; d < D; ++d) h_final[(size_t)d] = dsv4_math::round_bf16(h_final[(size_t)d]);
        dsv4_math::rmsnorm_f32(h_final.data(), norm_w.data(), h_final.data(), D, cfg.rms_norm_eps);
        for (int d = 0; d < D; ++d) h_final[(size_t)d] = dsv4_math::round_bf16(h_final[(size_t)d]);

        std::vector<float> logits((size_t)cfg.vocab_size, 0.0f);
        head.matvec(h_final.data(), logits.data(), false);
        return logits;
    }

    std::vector<float> forward_logits(const std::vector<int32_t>& tokens, int start_pos = 0) {
        if (tokens.empty()) throw std::runtime_error("DeepSeekV4CpuModel::forward_logits requires non-empty tokens");
        std::vector<float> last_logits;
        for (size_t i = 0; i < tokens.size(); ++i) {
            bool is_last = (i + 1 == tokens.size());
            last_logits = step_token(tokens[i], start_pos + (int)i, is_last);
        }
        return last_logits;
    }

    int32_t forward_and_greedy(const std::vector<int32_t>& tokens, int start_pos = 0) {
        auto logits = forward_logits(tokens, start_pos);
        if (logits.empty()) return 0;
        auto max_it = std::max_element(logits.begin(), logits.end());
        return (int32_t)std::distance(logits.begin(), max_it);
    }

    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int /*slot_id*/ = 0) {
        if (T <= 0) return;
        if (start_pos < 0 || start_pos + T > max_seq_len) {
            throw std::out_of_range("DeepSeekV4CpuModel::forward_logits exceeds max_seq_len");
        }
        for (int i = 0; i < T; ++i) {
            bool is_last = (i + 1 == T);
            auto logits = step_token(h_tokens[i], start_pos + i, is_last);
            if (is_last) {
                h_logits = std::move(logits);
            }
        }
    }

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) {
        std::vector<float> logits;
        forward_logits(h_tokens, T, start_pos, logits, slot_id);
        if (logits.empty()) return 0;
        auto max_it = std::max_element(logits.begin(), logits.end());
        return (int32_t)std::distance(logits.begin(), max_it);
    }

    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens)
    {
        if (B > max_slots) throw std::runtime_error("DeepSeekV4CpuModel supports single-slot decode (max_slots=1)");
        for (int b = 0; b < B; ++b) {
            h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots ? h_slots[b] : 0);
        }
    }

    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>& h_logits_flat)
    {
        if (B > max_slots) throw std::runtime_error("DeepSeekV4CpuModel supports single-slot decode (max_slots=1)");
        h_logits_flat.resize((size_t)B * cfg.vocab_size);
        std::vector<float> row;
        for (int b = 0; b < B; ++b) {
            forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots ? h_slots[b] : 0);
            std::memcpy(h_logits_flat.data() + (size_t)b * cfg.vocab_size, row.data(), (size_t)cfg.vocab_size * sizeof(float));
        }
    }

    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr)
    {
        if (B > max_slots) throw std::runtime_error("DeepSeekV4CpuModel supports single-slot decode (max_slots=1)");
        std::vector<float> row;
        for (int b = 0; b < B; ++b) {
            forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots ? h_slots[b] : 0);
            int32_t bias_tok = -1;
            float bias_val = 0.0f;
            if (think_trackers && think_trackers[b]) {
                bias_tok = think_trackers[b]->end_message_id;
                bias_val = think_trackers[b]->end_message_bias();
            }
            std::vector<std::pair<int32_t, float>> dry_pen;
            const std::vector<std::pair<int32_t, float>>* dry_ptr = nullptr;
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->enabled()) {
                dry_trackers[b]->compute_penalties(nullptr, 0, dry_pen);
                if (!dry_pen.empty()) dry_ptr = &dry_pen;
            }
            int tk = top_ks ? top_ks[b] : 0;
            float mp = min_ps ? min_ps[b] : 0.0f;
            h_out_tokens[b] = sample_token(
                row, temps[b], top_ps[b], *rngs[b], 0.0f, bias_tok, bias_val, tk, mp, dry_ptr);
        }
    }

    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return false; }
    bool supports_ragged_prefill() const { return false; }
    int max_dspark_slots() const { return 0; }
    int dspark_swa_window() const { return 0; }
    int effective_batch_draft_k(int, int, bool = false) const { return 0; }
    const char* backend_name() const { return "cpu-dsv4"; }

    void fill_runtime_profile(RuntimeProfile& p) const {
        p.precision_tier = "OFFICIAL_LOSSLESS";
        p.kv_format = "BF16 (SWA-512 + Comp-4/128)";
        size_t kv_bytes = cfg.kv_cache_bytes_bf16(max_seq_len, max_slots);
        p.kv_total_mib = (double)kv_bytes / (1024.0 * 1024.0);
        p.kv_bytes_per_token = max_seq_len > 0 ? (double)kv_bytes / (double)max_seq_len : 0.0;
        p.weight_format = "FP8-E4M3/E8M0 dense + MXFP4 routed + BF16 head";
        p.model_load_s = model_load_s;
        p.hybrid_moe = stream_experts;
        p.vram_expert_slots = 0;
        p.ram_expert_slots = (int)(stream_experts ? ram_expert_limit : (cfg.num_hidden_layers * cfg.n_routed_experts));
        p.total_experts = cfg.num_hidden_layers * cfg.n_routed_experts;
        p.gpu_name = "CPU (Reference Portable)";
        p.vram_total_mib = 0.0;
    }

    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    template <typename... Args> void set_slot_block_table(Args&&...) {}
    void set_common_prefix_pages(int) {}
    template <typename... Args> void save_boundary_snapshot(Args&&...) {}
    template <typename... Args> void restore_boundary_snapshot(Args&&...) {}
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void commit_dspark_context(Args&&...) {}
    template <typename... Args> void commit_dspark_context_batch(Args&&...) {}
    template <typename... Args> void draft_tokens(Args&&...) {}
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    template <typename... Args> void forward_verify_greedy(Args&&...) {}
    template <typename... Args> void forward_batch_verify_greedy(Args&&...) {}
    template <typename... Args> SpecVerifyResult forward_verify_sampled(Args&&...) { return {}; }
    template <typename... Args> void forward_batch_verify_sampled(Args&&...) {}
    template <typename... Args> void rollback_conv_states(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
};

} // namespace ink
