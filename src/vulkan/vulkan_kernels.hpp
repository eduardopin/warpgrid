// WarpGrid portable Vulkan LLM kernels: the 7 SPIR-V compute pipelines, Q4_0 packing,
// double-precision CPU golden references and a single-token transformer-block benchmark.
#pragma once

#include "spirv_shaders.hpp"
#include "vulkan_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace warpgrid::vulkan {

using spirv::Kernel;

// ---------------------------------------------------------------------------
// Q4_0 (block of 32 weights = f32 scale + 16 bytes of nibbles = 5 u32 words)
// Element j < 16 is the low nibble of byte j, element j + 16 the high nibble;
// value = (nibble - 8) * d. Same nibble order as llama.cpp Q4_0 (f32 instead of f16 d).
// ---------------------------------------------------------------------------
constexpr uint32_t kQ4Block = spirv::kQ4_0BlockElems;
constexpr uint32_t kQ4Words = spirv::kQ4_0BlockWords;

inline size_t q4_0_words(size_t M, size_t K) { return M * (K / kQ4Block) * kQ4Words; }

inline std::vector<uint32_t> quantize_q4_0(const float* w, size_t M, size_t K) {
    if (K % kQ4Block) throw std::invalid_argument("quantize_q4_0: K must be a multiple of 32");
    const size_t nb = K / kQ4Block;
    std::vector<uint32_t> out(q4_0_words(M, K));
    for (size_t r = 0; r < M; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const float* x = w + r * K + b * kQ4Block;
            float amax = 0.0f, maxv = 0.0f;
            for (uint32_t j = 0; j < kQ4Block; ++j) {
                if (std::fabs(x[j]) > amax) {
                    amax = std::fabs(x[j]);
                    maxv = x[j];
                }
            }
            const float d = maxv / -8.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t qs[16];
            for (uint32_t j = 0; j < 16; ++j) {
                int q0 = std::min(15, static_cast<int>(x[j] * id + 8.5f));
                int q1 = std::min(15, static_cast<int>(x[j + 16] * id + 8.5f));
                q0 = std::max(0, q0);
                q1 = std::max(0, q1);
                qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
            uint32_t* blk = out.data() + (r * nb + b) * kQ4Words;
            std::memcpy(&blk[0], &d, 4);
            std::memcpy(&blk[1], qs, 16);  // little-endian: byte j -> word 1 + j/4, bits 8*(j%4)
        }
    }
    return out;
}

inline void dequantize_q4_0(const uint32_t* q, size_t M, size_t K, float* out) {
    const size_t nb = K / kQ4Block;
    for (size_t r = 0; r < M; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const uint32_t* blk = q + (r * nb + b) * kQ4Words;
            float d;
            std::memcpy(&d, &blk[0], 4);
            uint8_t qs[16];
            std::memcpy(qs, &blk[1], 16);
            float* y = out + r * K + b * kQ4Block;
            for (uint32_t j = 0; j < 16; ++j) {
                y[j] = static_cast<float>((qs[j] & 15) - 8) * d;
                y[j + 16] = static_cast<float>((qs[j] >> 4) - 8) * d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Push-constant blocks (must match scripts/gen_vulkan_spirv.py; all members 4 bytes)
// ---------------------------------------------------------------------------
struct PcRmsNorm { uint32_t n; float eps; };
struct PcN { uint32_t n; };
struct PcRope { uint32_t pos, head_dim, num_heads; };
struct PcGemv { uint32_t M, K, accumulate; };
struct PcAttn { uint32_t seq_len, n_heads, n_kv_heads, head_dim; float scale; };
static_assert(sizeof(PcRmsNorm) == 8 && sizeof(PcRope) == 12 && sizeof(PcGemv) == 12 && sizeof(PcAttn) == 20);

class VkKernels {
public:
    explicit VkKernels(VkContext& ctx) : ctx_(&ctx) {
        static_assert(static_cast<uint32_t>(Kernel::count) == 7);
        const PushSize push[] = {{Kernel::rmsnorm_f32, sizeof(PcRmsNorm)}, {Kernel::silu_mul_f32, sizeof(PcN)},
                                 {Kernel::rope_f32, sizeof(PcRope)},       {Kernel::gemv_f32, sizeof(PcGemv)},
                                 {Kernel::gemv_q4_0, sizeof(PcGemv)},      {Kernel::softmax_f32, sizeof(PcN)},
                                 {Kernel::attn_decode_f32, sizeof(PcAttn)}};
        for (const auto& p : push) {
            const auto& s = spirv::kShaders[static_cast<uint32_t>(p.k)];
            if (s.push_constant_bytes != p.bytes)
                throw std::logic_error(std::string(s.name) + ": host push-constant struct out of sync with SPIR-V");
        }
        if (ctx.info().max_wg_invocations < spirv::kLocalSize || ctx.info().max_wg_size[0] < spirv::kLocalSize)
            throw std::runtime_error("device cannot run workgroups of " + std::to_string(spirv::kLocalSize));
        for (uint32_t i = 0; i < static_cast<uint32_t>(Kernel::count); ++i) {
            const auto& s = spirv::kShaders[i];
            pipes_[i] = std::make_unique<VkComputePipeline>(ctx, s.name, s.code, s.words, s.num_bindings, s.push_constant_bytes);
        }
    }

    const VkComputePipeline& pipeline(Kernel k) const { return *pipes_[static_cast<uint32_t>(k)]; }
    VkContext& context() const { return *ctx_; }

    // y[r, :] = x[r, :] * rsqrt(mean(x[r, :]^2) + eps) * w   (rows <= maxComputeWorkGroupCount.x)
    void rmsnorm(VkBatch& b, BufView x, BufView w, BufView y, uint32_t rows, uint32_t n, float eps) const {
        PcRmsNorm pc{n, eps};
        b.dispatch(pipeline(Kernel::rmsnorm_f32), {x, w, y}, &pc, rows);
    }
    // out = silu(gate) * up
    void silu_mul(VkBatch& b, BufView gate, BufView up, BufView out, uint32_t n) const {
        PcN pc{n};
        auto g = grid_2d((n + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::silu_mul_f32), {gate, up, out}, &pc, g.first, g.second);
    }
    // NeoX RoPE in place on x[num_heads, head_dim] at position pos (pos < kRopeMaxPos).
    // inv_freq = theta^(-2i/head_dim) is computed once per (head_dim, theta) in double on the host
    // and uploaded as fp32 (hi, lo) pairs; the shader rebuilds the angle in double-float.
    void rope(VkBatch& b, BufView x, uint32_t pos, uint32_t head_dim, uint32_t num_heads, float theta) const {
        if (head_dim % 2 || head_dim == 0) throw std::invalid_argument("rope: head_dim must be even and > 0");
        if (pos >= spirv::kRopeMaxPos) throw std::invalid_argument("rope: pos >= kRopeMaxPos (2^21)");
        PcRope pc{pos, head_dim, num_heads};
        const uint64_t pairs = static_cast<uint64_t>(num_heads) * (head_dim / 2);
        auto g = grid_2d((pairs + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::rope_f32), {x, rope_freqs(head_dim, theta)}, &pc, g.first, g.second);
    }
    // y[M] (+)= W[M, K] x[K]   (K % 4 == 0)
    void gemv_f32(VkBatch& b, BufView W, BufView x, BufView y, uint32_t M, uint32_t K, bool accumulate = false) const {
        if (K % 4) throw std::invalid_argument("gemv_f32: K must be a multiple of 4");
        PcGemv pc{M, K, accumulate ? 1u : 0u};
        auto g = grid_2d(M, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::gemv_f32), {W, x, y}, &pc, g.first, g.second);
    }
    // y[M] (+)= dequant_q4_0(Wq)[M, K] x[K]   (K % 32 == 0)
    void gemv_q4_0(VkBatch& b, BufView Wq, BufView x, BufView y, uint32_t M, uint32_t K, bool accumulate = false) const {
        if (K % kQ4Block) throw std::invalid_argument("gemv_q4_0: K must be a multiple of 32");
        PcGemv pc{M, K, accumulate ? 1u : 0u};
        const uint32_t R = spirv::kQ4_0RowsPerGroup;
        auto g = grid_2d((uint64_t(M) + R - 1) / R, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::gemv_q4_0), {Wq, x, y}, &pc, g.first, g.second);
    }
    // y[r, :] = softmax(x[r, :])
    void softmax(VkBatch& b, BufView x, BufView y, uint32_t rows, uint32_t ncols) const {
        PcN pc{ncols};
        b.dispatch(pipeline(Kernel::softmax_f32), {x, y}, &pc, rows);
    }
    // O[h] = softmax(scale * Q[h] . K[:, kvh]) V[:, kvh]  with kvh = h / (n_heads / n_kv_heads)
    void attn_decode(VkBatch& b, BufView q, BufView K, BufView V, BufView O, uint32_t seq_len, uint32_t n_heads,
                     uint32_t n_kv_heads, uint32_t head_dim, float scale) const {
        if (head_dim % 4 || head_dim > spirv::kAttnMaxHeadDim)
            throw std::invalid_argument("attn_decode: head_dim must be a multiple of 4 and <= 256");
        if (n_kv_heads == 0 || n_heads % n_kv_heads) throw std::invalid_argument("attn_decode: n_heads % n_kv_heads != 0");
        if (seq_len == 0) throw std::invalid_argument("attn_decode: seq_len == 0");
        PcAttn pc{seq_len, n_heads, n_kv_heads, head_dim, scale};
        b.dispatch(pipeline(Kernel::attn_decode_f32), {q, K, V, O}, &pc, n_heads);
    }

    // fp32 (hi, lo) split of the double inv_freq table; cached, uploaded on first use.
    static std::vector<float> rope_freq_table(uint32_t head_dim, float theta) {
        std::vector<float> t(head_dim);
        for (uint32_t i = 0; i < head_dim / 2; ++i) {
            const double f = std::pow(static_cast<double>(theta), -2.0 * i / static_cast<double>(head_dim));
            t[2 * i] = static_cast<float>(f);
            t[2 * i + 1] = static_cast<float>(f - static_cast<double>(t[2 * i]));
        }
        return t;
    }
    const VkBuf& rope_freqs(uint32_t head_dim, float theta) const {
        uint32_t tbits;
        std::memcpy(&tbits, &theta, 4);
        const uint64_t key = (static_cast<uint64_t>(head_dim) << 32) | tbits;
        auto it = rope_freqs_.find(key);
        if (it == rope_freqs_.end()) {
            auto buf = std::make_unique<VkBuf>(*ctx_, head_dim * sizeof(float));
            buf->upload(rope_freq_table(head_dim, theta));
            it = rope_freqs_.emplace(key, std::move(buf)).first;
        }
        return *it->second;
    }

private:
    struct PushSize {
        Kernel k;
        uint32_t bytes;
    };
    VkContext* ctx_;
    std::array<std::unique_ptr<VkComputePipeline>, static_cast<size_t>(Kernel::count)> pipes_;
    mutable std::map<uint64_t, std::unique_ptr<VkBuf>> rope_freqs_;
};

// ---------------------------------------------------------------------------
// CPU golden references (double accumulation, FP32 inputs/outputs)
// ---------------------------------------------------------------------------
namespace ref {

inline void rmsnorm(const float* x, const float* w, float* y, size_t rows, size_t n, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (size_t i = 0; i < n; ++i) ss += static_cast<double>(x[r * n + i]) * x[r * n + i];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
        for (size_t i = 0; i < n; ++i) y[r * n + i] = static_cast<float>(x[r * n + i] * inv * w[i]);
    }
}

inline void silu_mul(const float* g, const float* u, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(g[i] / (1.0 + std::exp(-static_cast<double>(g[i]))) * u[i]);
}

// Exact golden: angle = pos * theta^(-2i/hd) entirely in double.
inline void rope(float* x, size_t pos, size_t head_dim, size_t num_heads, float theta) {
    const size_t half = head_dim / 2;
    for (size_t h = 0; h < num_heads; ++h) {
        for (size_t i = 0; i < half; ++i) {
            const double ang = static_cast<double>(pos) *
                               std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
            const double c = std::cos(ang), s = std::sin(ang);
            float* p = x + h * head_dim;
            const double x0 = p[i], x1 = p[i + half];
            p[i] = static_cast<float>(x0 * c - x1 * s);
            p[i + half] = static_cast<float>(x0 * s + x1 * c);
        }
    }
}

inline void gemv(const float* W, const float* x, float* y, size_t M, size_t K, bool accumulate = false) {
    for (size_t r = 0; r < M; ++r) {
        double acc = 0.0;
        const float* w = W + r * K;
        for (size_t k = 0; k < K; ++k) acc += static_cast<double>(w[k]) * x[k];
        y[r] = static_cast<float>(acc + (accumulate ? y[r] : 0.0));
    }
}

inline void softmax(const float* x, float* y, size_t rows, size_t n) {
    for (size_t r = 0; r < rows; ++r) {
        double mx = -1e300;
        for (size_t i = 0; i < n; ++i) mx = std::max(mx, static_cast<double>(x[r * n + i]));
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += std::exp(x[r * n + i] - mx);
        for (size_t i = 0; i < n; ++i) y[r * n + i] = static_cast<float>(std::exp(x[r * n + i] - mx) / s);
    }
}

inline void attn_decode(const float* q, const float* K, const float* V, float* O, size_t seq_len, size_t n_heads,
                        size_t n_kv, size_t D, float scale) {
    const size_t group = n_heads / n_kv;
    std::vector<double> sc(seq_len);
    for (size_t h = 0; h < n_heads; ++h) {
        const size_t kvh = h / group;
        double mx = -1e300;
        for (size_t s = 0; s < seq_len; ++s) {
            double d = 0.0;
            const float* k = K + (s * n_kv + kvh) * D;
            for (size_t i = 0; i < D; ++i) d += static_cast<double>(q[h * D + i]) * scale * k[i];
            sc[s] = d;
            mx = std::max(mx, d);
        }
        double l = 0.0;
        for (size_t s = 0; s < seq_len; ++s) {
            sc[s] = std::exp(sc[s] - mx);
            l += sc[s];
        }
        for (size_t i = 0; i < D; ++i) {
            double acc = 0.0;
            for (size_t s = 0; s < seq_len; ++s) acc += sc[s] * V[(s * n_kv + kvh) * D + i];
            O[h * D + i] = static_cast<float>(acc / l);
        }
    }
}

}  // namespace ref

// Error metric used by all parity checks: |got - ref| / max(1, |ref|)
// (absolute error for |ref| <= 1, relative error above). NaN/Inf count as +inf.
inline double max_err(const float* got, const float* want, size_t n, size_t* worst = nullptr) {
    double m = 0.0;
    size_t wi = 0;
    for (size_t i = 0; i < n; ++i) {
        double e = std::isfinite(got[i]) ? std::fabs(static_cast<double>(got[i]) - want[i]) / std::max(1.0, std::fabs(static_cast<double>(want[i])))
                                         : INFINITY;
        if (e > m || (std::isinf(e) && !std::isinf(m))) {
            m = e;
            wi = i;
        }
    }
    if (worst) *worst = wi;
    return m;
}

// Tiny deterministic PRNG (splitmix64 -> uniform floats); fast enough for ~10^8 weights.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    void fill(std::vector<float>& v, float lo, float hi) {
        for (auto& x : v) x = uniform(lo, hi);
    }
};

// ---------------------------------------------------------------------------
// Single-token decoder block benchmark
// ---------------------------------------------------------------------------
struct BlockShape {
    std::string name;
    uint32_t hidden, n_heads, n_kv_heads, head_dim, ffn, ctx;
    float eps = 1e-5f, theta = 500000.0f;

    static BlockShape llama_1b() { return {"llama-1b", 2048, 32, 8, 64, 8192, 1024}; }    // Llama-3.2-1B dims
    static BlockShape llama_8b() { return {"llama-8b", 4096, 32, 8, 128, 14336, 1024}; }  // Llama-3-8B dims
    static BlockShape tiny() { return {"tiny", 256, 8, 2, 32, 512, 64}; }

    uint64_t q_dim() const { return uint64_t(n_heads) * head_dim; }
    uint64_t kv_dim() const { return uint64_t(n_kv_heads) * head_dim; }
    uint64_t weight_elems() const {
        return q_dim() * hidden + 2 * kv_dim() * hidden + hidden * q_dim() + 3ull * ffn * hidden;
    }
    uint64_t largest_matrix_bytes() const { return uint64_t(ffn) * hidden * 4; }
};

struct BlockResult {
    bool q4 = false;
    bool verified = false;
    double max_err = 0.0;          // GPU block output vs CPU golden (dequantized weights for Q4_0)
    double ms_gpu = -1.0;          // per layer, GPU timestamps (median)
    double ms_wall = 0.0;          // per layer, host wall clock incl. submit (median)
    double bytes = 0.0;            // bytes streamed per layer (weights + KV cache + activations)
    double gbps = 0.0;             // bytes / best-available time
    uint32_t dispatches = 0;       // dispatches per layer
};

// Runs RMSNorm -> Q/K/V GEMV (K,V written straight into the KV-cache slot) -> RoPE(q,k) -> GQA decode
// attention over ctx positions -> O-proj (+residual) -> RMSNorm -> gate/up GEMV -> SiLU*up -> down GEMV
// (+residual), in FP32 or Q4_0 weights. Verifies one layer against the CPU golden reference, then times
// `layers_per_submit` layers per command buffer over `iters` submissions.
inline BlockResult bench_transformer_block(VkContext& ctx, const VkKernels& k, const BlockShape& S, bool q4, int iters,
                                           uint32_t layers_per_submit = 8, uint64_t seed = 1234) {
    const DeviceInfo& di = ctx.info();
    const uint64_t H = S.hidden, QD = S.q_dim(), KVD = S.kv_dim(), F = S.ffn;
    const uint32_t pos = S.ctx - 1;
    if ((KVD * 4 * pos) % di.min_storage_offset_align) throw std::runtime_error("KV slot offset misaligned for device");
    BlockResult res;
    res.q4 = q4;
    Rng rng(seed);

    struct Mat {
        uint64_t M, K;
        float scale;
        std::vector<float> w;
        VkBuf buf;
    };
    // Residual-branch projections are down-scaled (as in real checkpoints) to keep the stream bounded.
    Mat mats[7] = {{QD, H, 1.0f, {}, {}}, {KVD, H, 1.0f, {}, {}}, {KVD, H, 1.0f, {}, {}}, {H, QD, 0.25f, {}, {}},
                   {F, H, 1.0f, {}, {}},  {F, H, 1.0f, {}, {}},   {H, F, 0.25f, {}, {}}};
    enum { WQ, WK, WV, WO, WG, WU, WD };
    double weight_bytes = 0.0;
    for (auto& m : mats) {
        m.w.resize(m.M * m.K);
        const float a = m.scale * std::sqrt(3.0f / static_cast<float>(m.K));
        rng.fill(m.w, -a, a);
        if (q4) {
            std::vector<uint32_t> qw = quantize_q4_0(m.w.data(), m.M, m.K);
            dequantize_q4_0(qw.data(), m.M, m.K, m.w.data());  // CPU golden uses exactly the GPU's weights
            m.buf = VkBuf(ctx, qw.size() * 4);
            m.buf.upload(qw);
            weight_bytes += static_cast<double>(qw.size()) * 4;
        } else {
            m.buf = VkBuf(ctx, m.w.size() * 4);
            m.buf.upload(m.w);
            weight_bytes += static_cast<double>(m.w.size()) * 4;
        }
    }
    std::vector<float> attn_norm(H), ffn_norm(H), hidden0(H), Kc(uint64_t(S.ctx) * KVD), Vc(uint64_t(S.ctx) * KVD);
    rng.fill(attn_norm, 0.8f, 1.2f);
    rng.fill(ffn_norm, 0.8f, 1.2f);
    rng.fill(hidden0, -1.0f, 1.0f);
    rng.fill(Kc, -1.0f, 1.0f);
    rng.fill(Vc, -1.0f, 1.0f);

    VkBuf b_attn_norm(ctx, H * 4), b_ffn_norm(ctx, H * 4), b_hidden0(ctx, H * 4), b_hidden(ctx, H * 4), b_xn(ctx, H * 4),
        b_q(ctx, QD * 4), b_K(ctx, Kc.size() * 4), b_V(ctx, Vc.size() * 4), b_attn(ctx, QD * 4), b_g(ctx, F * 4),
        b_u(ctx, F * 4), b_act(ctx, F * 4);
    b_attn_norm.upload(attn_norm);
    b_ffn_norm.upload(ffn_norm);
    b_hidden0.upload(hidden0);
    b_K.upload(Kc);
    b_V.upload(Vc);
    const BufView kslot(b_K, uint64_t(pos) * KVD * 4, KVD * 4), vslot(b_V, uint64_t(pos) * KVD * 4, KVD * 4);
    const float scale = 1.0f / std::sqrt(static_cast<float>(S.head_dim));

    auto gemv = [&](VkBatch& b, const Mat& m, BufView x, BufView y, bool acc) {
        if (q4) k.gemv_q4_0(b, m.buf, x, y, m.M, m.K, acc);
        else k.gemv_f32(b, m.buf, x, y, m.M, m.K, acc);
    };
    auto record_layer = [&](VkBatch& b) {
        k.rmsnorm(b, b_hidden, b_attn_norm, b_xn, 1, H, S.eps);
        b.barrier();
        gemv(b, mats[WQ], b_xn, b_q, false);
        gemv(b, mats[WK], b_xn, kslot, false);
        gemv(b, mats[WV], b_xn, vslot, false);
        b.barrier();
        k.rope(b, b_q, pos, S.head_dim, S.n_heads, S.theta);
        k.rope(b, kslot, pos, S.head_dim, S.n_kv_heads, S.theta);
        b.barrier();
        k.attn_decode(b, b_q, b_K, b_V, b_attn, S.ctx, S.n_heads, S.n_kv_heads, S.head_dim, scale);
        b.barrier();
        gemv(b, mats[WO], b_attn, b_hidden, true);
        b.barrier();
        k.rmsnorm(b, b_hidden, b_ffn_norm, b_xn, 1, H, S.eps);
        b.barrier();
        gemv(b, mats[WG], b_xn, b_g, false);
        gemv(b, mats[WU], b_xn, b_u, false);
        b.barrier();
        k.silu_mul(b, b_g, b_u, b_act, F);
        b.barrier();
        gemv(b, mats[WD], b_act, b_hidden, true);
        b.barrier();
    };
    auto reset_hidden = [&](VkBatch& b) { b.copy(b_hidden0, b_hidden, H * 4); };

    // ---- 1 layer: GPU vs CPU golden ----
    {
        VkBatch b(ctx, 64);
        b.begin();
        reset_hidden(b);
        record_layer(b);
        res.dispatches = b.dispatches();
        b.end();
        b.submit_wait();
        std::vector<float> got = b_hidden.download_vec<float>(H);

        std::vector<float> h = hidden0, xn(H), q(QD), att(QD), g(F), u(F), act(F);
        std::vector<float> Kr = Kc, Vr = Vc;
        ref::rmsnorm(h.data(), attn_norm.data(), xn.data(), 1, H, S.eps);
        ref::gemv(mats[WQ].w.data(), xn.data(), q.data(), QD, H);
        ref::gemv(mats[WK].w.data(), xn.data(), Kr.data() + uint64_t(pos) * KVD, KVD, H);
        ref::gemv(mats[WV].w.data(), xn.data(), Vr.data() + uint64_t(pos) * KVD, KVD, H);
        ref::rope(q.data(), pos, S.head_dim, S.n_heads, S.theta);
        ref::rope(Kr.data() + uint64_t(pos) * KVD, pos, S.head_dim, S.n_kv_heads, S.theta);
        ref::attn_decode(q.data(), Kr.data(), Vr.data(), att.data(), S.ctx, S.n_heads, S.n_kv_heads, S.head_dim, scale);
        ref::gemv(mats[WO].w.data(), att.data(), h.data(), H, QD, true);
        ref::rmsnorm(h.data(), ffn_norm.data(), xn.data(), 1, H, S.eps);
        ref::gemv(mats[WG].w.data(), xn.data(), g.data(), F, H);
        ref::gemv(mats[WU].w.data(), xn.data(), u.data(), F, H);
        ref::silu_mul(g.data(), u.data(), act.data(), F);
        ref::gemv(mats[WD].w.data(), act.data(), h.data(), H, F, true);
        res.max_err = max_err(got.data(), h.data(), H);
        res.verified = true;
    }
    for (auto& m : mats) std::vector<float>().swap(m.w);  // free host weights before timing

    // ---- timing: layers_per_submit layers per command buffer ----
    VkBatch b(ctx, 32 * layers_per_submit + 8);
    b.begin();
    reset_hidden(b);
    for (uint32_t l = 0; l < layers_per_submit; ++l) record_layer(b);
    b.end();
    for (int w = 0; w < 2; ++w) b.submit_wait();
    std::vector<double> wall, gpu;
    for (int it = 0; it < std::max(1, iters); ++it) {
        wall.push_back(b.submit_wait());
        if (b.last_gpu_ms() >= 0) gpu.push_back(b.last_gpu_ms());
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    res.ms_wall = median(wall) / layers_per_submit;
    if (!gpu.empty()) res.ms_gpu = median(gpu) / layers_per_submit;
    const double kv_bytes = 2.0 * S.ctx * KVD * 4;
    const double act_bytes = 4.0 * (8 * H + 4 * QD + 4 * F + 4 * KVD);
    res.bytes = weight_bytes + kv_bytes + act_bytes;
    const double t = res.ms_gpu > 0 ? res.ms_gpu : res.ms_wall;
    res.gbps = res.bytes / (t * 1e-3) / 1e9;
    return res;
}

}  // namespace warpgrid::vulkan
