#pragma once
// DeepSeek-V4 DSpark MTP (Multi-Token Prediction) Speculative Decoding Foundation.
//
// Matches the official `deepseek-ai/DeepSeek-V4-Flash-0731` checkpoint:
//   - MTP stages stored in shards 00046..00048 (num_nextn_predict_layers = 3):
//       * mtp.0: main_proj (F8_E4M3 [D, D * L_target] + F8_E8M0 scale), main_norm (BF16 [D]),
//                standard block (attn.*, ffn.*, hc_attn_*, hc_ffn_*; no compressor/indexer).
//       * mtp.1: standard block.
//       * mtp.2 (final stage): standard block + hc_head_* (F32), norm (BF16 [D]),
//                markov_head (markov_w1, markov_w2 in BF16 [vocab_size, rank], rank=256),
//                optional confidence_head.proj.weight (BF16/F32 [1, D + rank]).
//   - Exact DSparkMarkovHead math:
//       embed = markov_w1[token_id]                [rank]
//       logits_bias[v] = dot(markov_w2[v], embed)  [vocab_size]
//   - Exact DSparkBlock::forward_head:
//       output_ids[0] = input_id
//       for i in 0 .. block_size - 1:
//           (logits_bias, markov_embed) = markov_head(output_ids[i])
//           draft_logits[i] += logits_bias
//           output_ids[i + 1] = argmax(draft_logits[i]) (greedy)
//   - Precision-First lossless verification (verify_greedy_lossless):
//       Speculative drafting NEVER alters the target distribution.
//       Accept longest prefix where draft_tokens[i] == target_argmax_per_pos[i],
//       emit target_argmax_per_pos[accepted] as bonus token.
//       Guarantees >= 1 token emitted per step and 100% bit-exact equivalence to greedy decoding.

#include "models/deepseek_v4/config.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink::dsv4_dspark {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // Round to nearest even (RNE)
    uint32_t lsb = (u >> 16) & 1;
    uint32_t bias = 0x7fff + lsb;
    u += bias;
    return (uint16_t)(u >> 16);
}

struct DSparkPlan {
    bool enabled = false;
    int num_stages = 0;             // cfg.num_nextn_predict_layers
    int block_size = 0;             // cfg.dspark_block_size
    int noise_token_id = 0;         // cfg.dspark_noise_token_id
    int markov_rank = 256;          // cfg.dspark_markov_rank
    std::vector<int> target_layer_ids; // cfg.dspark_target_layer_ids
    size_t estimated_weights_bytes = 0;

    static size_t estimate_mtp_weights_bytes(const DeepSeekV4Config& cfg) {
        const int n_stages = cfg.num_nextn_predict_layers > 0 ? cfg.num_nextn_predict_layers : 0;
        if (n_stages <= 0) return 0;

        const size_t D = (size_t)cfg.hidden_size;
        const size_t H = (size_t)cfg.num_attention_heads;
        const size_t HD = (size_t)cfg.head_dim;
        const size_t QL = (size_t)cfg.q_lora_rank;
        const size_t OL = (size_t)cfg.o_lora_rank;
        const size_t OG = (size_t)cfg.o_groups;
        const size_t I = (size_t)cfg.moe_intermediate_size;
        const size_t E = (size_t)cfg.n_routed_experts;
        const size_t HC = (size_t)cfg.hc_mult;
        const size_t mix_hc = (2u + HC) * HC;
        const size_t V = (size_t)cfg.vocab_size;
        const size_t R = (size_t)cfg.dspark_markov_rank;
        const size_t L_target = (size_t)cfg.dspark_target_layer_ids.size();

        // Routed experts per stage (MXFP4 layout)
        const DeepSeekV4ExpertLayout el = DeepSeekV4ExpertLayout::make(cfg.hidden_size, cfg.moe_intermediate_size);
        const size_t routed_per_stage = E * el.total_bytes;

        // Standard block dense parameters (attention + shared expert + gate + mHC + norms + attn_sink)
        size_t standard_dense_per_stage = 0;
        standard_dense_per_stage += QL * D;                      // wq_a (FP8)
        standard_dense_per_stage += (H * HD) * QL;               // wq_b (FP8)
        standard_dense_per_stage += HD * D;                      // wkv (FP8)
        standard_dense_per_stage += (OG * OL) * (H * HD / OG);   // wo_a (FP8)
        standard_dense_per_stage += D * (OG * OL);               // wo_b (FP8)
        standard_dense_per_stage += (size_t)cfg.n_shared_experts * (3u * I * D); // shared w1/w2/w3 (FP8)
        standard_dense_per_stage += E * D * sizeof(uint16_t);    // gate (BF16)
        standard_dense_per_stage += 2u * mix_hc * (HC * D) * sizeof(float); // mHC (F32)
        standard_dense_per_stage += (2u * D + QL + HD) * sizeof(uint16_t);  // norms (BF16)
        standard_dense_per_stage += H * sizeof(float);           // attn_sink (F32)

        size_t total = (size_t)n_stages * (standard_dense_per_stage + routed_per_stage);

        // Stage 0 specific weights:
        // mtp.0.main_proj.weight: F8_E4M3 [D, D * L_target]
        const size_t main_proj_elems = D * (D * L_target);
        total += main_proj_elems * sizeof(uint8_t);
        // mtp.0.main_proj.scale: F8_E8M0 [D / 128, (D * L_target) / 128]
        total += (main_proj_elems / (128u * 128u)) * sizeof(uint8_t);
        // mtp.0.main_norm.weight: BF16 [D]
        total += D * sizeof(uint16_t);

        // Final stage specific weights:
        // mtp.{last}.norm.weight: BF16 [D]
        total += D * sizeof(uint16_t);
        // mtp.{last}.hc_head_fn [HC, HC*D], hc_head_base [HC], hc_head_scale [1]: F32
        total += (HC * HC * D + HC + 1u) * sizeof(float);
        // mtp.{last}.markov_head.markov_w1.weight: BF16 [V, R]
        total += V * R * sizeof(uint16_t);
        // mtp.{last}.markov_head.markov_w2.weight: BF16 [V, R]
        total += V * R * sizeof(uint16_t);
        // mtp.{last}.confidence_head.proj.weight: F32 [1, D + R]
        total += (D + R) * sizeof(float);

        return total;
    }

    static DSparkPlan inspect(const DeepSeekV4Config& cfg, const SafetensorsFile* sf = nullptr) {
        DSparkPlan plan;
        plan.num_stages = cfg.num_nextn_predict_layers;
        plan.block_size = cfg.dspark_block_size;
        plan.noise_token_id = cfg.dspark_noise_token_id;
        plan.markov_rank = cfg.dspark_markov_rank;
        plan.target_layer_ids = cfg.dspark_target_layer_ids;
        plan.estimated_weights_bytes = estimate_mtp_weights_bytes(cfg);

        if (sf != nullptr && plan.num_stages > 0) {
            const int last_stage = plan.num_stages - 1;
            const std::string w1_name = "mtp." + std::to_string(last_stage) + ".markov_head.markov_w1.weight";
            const std::string w2_name = "mtp." + std::to_string(last_stage) + ".markov_head.markov_w2.weight";
            bool has_main_proj = sf->has("mtp.0.main_proj.weight");
            bool has_main_norm = sf->has("mtp.0.main_norm.weight");
            bool has_w1 = sf->has(w1_name);
            bool has_w2 = sf->has(w2_name);
            plan.enabled = has_main_proj && has_main_norm && has_w1 && has_w2;
        } else {
            plan.enabled = false;
        }
        return plan;
    }
};

struct DSparkMarkovHead {
    int vocab_size = 0;
    int rank = 0;
    std::vector<uint16_t> w1_bf16; // [vocab_size * rank]
    std::vector<uint16_t> w2_bf16; // [vocab_size * rank]

    void load(const SafetensorsFile& sf, int final_stage_id, int vocab, int markov_rank) {
        vocab_size = vocab;
        rank = markov_rank;
        const std::string prefix = "mtp." + std::to_string(final_stage_id) + ".markov_head.";
        const std::string w1_name = prefix + "markov_w1.weight";
        const std::string w2_name = prefix + "markov_w2.weight";

        if (!sf.has(w1_name)) {
            throw std::runtime_error("DSparkMarkovHead: missing tensor '" + w1_name + "'");
        }
        if (!sf.has(w2_name)) {
            throw std::runtime_error("DSparkMarkovHead: missing tensor '" + w2_name + "'");
        }

        const auto& m1 = sf.info(w1_name);
        const auto& m2 = sf.info(w2_name);

        // Strict native BF16 validation - zero silent downgrade!
        if (m1.dtype != "BF16") {
            throw std::runtime_error("DSparkMarkovHead: " + w1_name + " requires native BF16, got " + m1.dtype);
        }
        if (m2.dtype != "BF16") {
            throw std::runtime_error("DSparkMarkovHead: " + w2_name + " requires native BF16, got " + m2.dtype);
        }

        const size_t expected_elems = (size_t)vocab_size * (size_t)rank;
        const size_t expected_bytes = expected_elems * sizeof(uint16_t);

        if (m1.nbytes != expected_bytes || m2.nbytes != expected_bytes) {
            throw std::runtime_error("DSparkMarkovHead: tensor byte size mismatch for markov weights");
        }

        w1_bf16.resize(expected_elems);
        w2_bf16.resize(expected_elems);

        sf.read_into(w1_name, w1_bf16.data(), expected_bytes);
        sf.read_into(w2_name, w2_bf16.data(), expected_bytes);
    }

    void add_bias_and_embed(int32_t prev_token_id, float* logits_f32, float* out_markov_embed_f32) const {
        if (vocab_size <= 0 || rank <= 0 || w1_bf16.empty() || w2_bf16.empty()) {
            return;
        }

        // 1. Extract markov embedding for prev_token_id (or 0 if out of range)
        std::vector<float> local_embed((size_t)rank, 0.0f);
        float* emb = out_markov_embed_f32 ? out_markov_embed_f32 : local_embed.data();

        if (prev_token_id >= 0 && prev_token_id < vocab_size) {
            const size_t row_off = (size_t)prev_token_id * (size_t)rank;
            for (int r = 0; r < rank; ++r) {
                emb[r] = bf16_to_f32(w1_bf16[row_off + (size_t)r]);
            }
        } else {
            for (int r = 0; r < rank; ++r) {
                emb[r] = 0.0f;
            }
        }

        // 2. Exact FP32 dot product of markov_w2[v] with embed, adding logits_bias into logits_f32
        if (logits_f32 != nullptr) {
            for (int v = 0; v < vocab_size; ++v) {
                const size_t w2_off = (size_t)v * (size_t)rank;
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    dot += bf16_to_f32(w2_bf16[w2_off + (size_t)r]) * emb[r];
                }
                logits_f32[v] += dot;
            }
        }
    }
};

struct DSparkConfidenceHead {
    int input_dim = 0;
    std::vector<float> proj_w; // [input_dim]
    bool loaded = false;

    bool try_load(const SafetensorsFile& sf, int final_stage_id, int hidden_dim, int markov_rank) {
        const std::string name = "mtp." + std::to_string(final_stage_id) + ".confidence_head.proj.weight";
        if (!sf.has(name)) {
            loaded = false;
            return false;
        }

        const auto& m = sf.info(name);
        input_dim = hidden_dim + markov_rank;
        const size_t expected_elems = (size_t)input_dim;

        proj_w.resize(expected_elems);
        if (m.dtype == "F32") {
            if (m.nbytes != expected_elems * sizeof(float)) {
                throw std::runtime_error("DSparkConfidenceHead: size mismatch for F32 " + name);
            }
            sf.read_into(name, proj_w.data(), m.nbytes);
        } else if (m.dtype == "BF16") {
            if (m.nbytes != expected_elems * sizeof(uint16_t)) {
                throw std::runtime_error("DSparkConfidenceHead: size mismatch for BF16 " + name);
            }
            std::vector<uint16_t> raw(expected_elems);
            sf.read_into(name, raw.data(), m.nbytes);
            for (size_t i = 0; i < expected_elems; ++i) {
                proj_w[i] = bf16_to_f32(raw[i]);
            }
        } else {
            throw std::runtime_error("DSparkConfidenceHead: unsupported dtype '" + m.dtype + "' for " + name);
        }

        loaded = true;
        return true;
    }

    float score(const float* hidden_f32, int hidden_dim, const float* markov_embed_f32, int markov_rank) const {
        if (!loaded || proj_w.empty()) return 0.0f;
        float dot = 0.0f;
        if (hidden_f32 != nullptr) {
            for (int i = 0; i < hidden_dim && i < input_dim; ++i) {
                dot += hidden_f32[i] * proj_w[(size_t)i];
            }
        }
        if (markov_embed_f32 != nullptr) {
            for (int r = 0; r < markov_rank && (hidden_dim + r) < input_dim; ++r) {
                dot += markov_embed_f32[r] * proj_w[(size_t)(hidden_dim + r)];
            }
        }
        return dot;
    }
};

struct DSparkVerifyResult {
    int accepted = 0;
    int32_t bonus_token = 0;
    std::vector<int32_t> emitted_tokens; // all accepted draft tokens + bonus token
};

inline DSparkVerifyResult verify_greedy_lossless(
    const std::vector<int32_t>& draft_tokens,
    const std::vector<int32_t>& target_argmax_per_pos) {
    if (target_argmax_per_pos.size() != draft_tokens.size() + 1) {
        throw std::invalid_argument(
            "verify_greedy_lossless: target_argmax_per_pos size (" +
            std::to_string(target_argmax_per_pos.size()) +
            ") must equal draft_tokens size (" +
            std::to_string(draft_tokens.size()) + ") + 1");
    }

    DSparkVerifyResult res;
    const size_t K = draft_tokens.size();
    size_t i = 0;
    while (i < K && draft_tokens[i] == target_argmax_per_pos[i]) {
        res.emitted_tokens.push_back(draft_tokens[i]);
        ++res.accepted;
        ++i;
    }

    // Emit target argmax at first mismatch (or bonus token at slot K if all K drafts were accepted)
    res.bonus_token = target_argmax_per_pos[res.accepted];
    res.emitted_tokens.push_back(res.bonus_token);
    return res;
}

inline std::vector<int32_t> draft_block_greedy(
    int32_t seed_token_id,
    std::vector<std::vector<float>>& base_logits_per_slot,
    const DSparkMarkovHead& markov,
    std::vector<std::vector<float>>* out_markov_embeds = nullptr) {
    const size_t block_size = base_logits_per_slot.size();
    std::vector<int32_t> draft_tokens(block_size, 0);

    if (out_markov_embeds != nullptr) {
        out_markov_embeds->resize(block_size);
    }

    int32_t current_token = seed_token_id;

    for (size_t i = 0; i < block_size; ++i) {
        float* emb_ptr = nullptr;
        if (out_markov_embeds != nullptr) {
            (*out_markov_embeds)[i].resize((size_t)markov.rank);
            emb_ptr = (*out_markov_embeds)[i].data();
        }

        if (base_logits_per_slot[i].size() != (size_t)markov.vocab_size) {
            throw std::invalid_argument("draft_block_greedy: logits slot size != markov.vocab_size");
        }
        markov.add_bias_and_embed(current_token, base_logits_per_slot[i].data(), emb_ptr);

        // Greedy argmax over draft_logits[i]
        const auto& logits = base_logits_per_slot[i];
        int32_t best_token = 0;
        float best_logit = -std::numeric_limits<float>::infinity();
        for (size_t v = 0; v < logits.size(); ++v) {
            if (logits[v] > best_logit) {
                best_logit = logits[v];
                best_token = (int32_t)v;
            }
        }

        draft_tokens[i] = best_token;
        current_token = best_token;
    }

    return draft_tokens;
}

} // namespace ink::dsv4_dspark
