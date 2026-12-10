#pragma once
// DeepSeek-V4-Flash-0731 configuration, native MXFP4/FP8 layout, and 3-Tier memory planner.
//
// Matches the official `deepseek-ai/DeepSeek-V4-Flash-0731` checkpoint (`model_type = "deepseek_v4"`):
//   - 43 transformer layers + optional 3 DSpark MTP stages (`mtp.0..2`)
//   - Hyper-Connections (mHC, hc_mult=4, 20-iter Sinkhorn-Knopp)
//   - Multi-head Latent Attention with sliding window (128), learned KV Compressor (ratio 4/128),
//     sparse Indexer (Hadamard + topk=512), attn_sink, inverse RoPE, grouped low-rank wo_a
//   - MoE: 256 routed MXFP4 experts (top-6, 3 leading hash layers via tid2eid + sqrtsoftplus)
//     + 1 FP8 shared expert, swiglu_limit=10.0, single FP32 accumulator
//   - Precision-First: zero silent datatype downgrades (BF16 embed/head/norm/compressor,
//     native F8_E4M3 + F8_E8M0 dense weights, native MXFP4 I8 + F8_E8M0 routed experts).
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct DeepSeekV4ExpertLayout {
    int hidden_size = 4096;
    int moe_inter = 2048;

    // Native MXFP4 layout (matching `deepseek-ai/DeepSeek-V4-Flash-0731` safetensors):
    //   w1, w3: weight [I, D/2] I8 (packed E2M1), scale [I, D/32] F8_E8M0
    //   w2:     weight [D, I/2] I8 (packed E2M1), scale [D, I/32] F8_E8M0
    size_t off_w1 = 0, len_w1 = 0;
    size_t off_w1_sc = 0, len_w1_sc = 0;
    size_t off_w3 = 0, len_w3 = 0;
    size_t off_w3_sc = 0, len_w3_sc = 0;
    size_t off_w2 = 0, len_w2 = 0;
    size_t off_w2_sc = 0, len_w2_sc = 0;
    size_t total_bytes = 0;

    static constexpr size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }

    static DeepSeekV4ExpertLayout make(int D, int I) {
        if (D <= 0 || I <= 0 || (D % 32) != 0 || (I % 32) != 0) {
            throw std::runtime_error("DeepSeekV4ExpertLayout requires D and I positive multiples of 32");
        }
        DeepSeekV4ExpertLayout l{};
        l.hidden_size = D;
        l.moe_inter = I;
        size_t cur = 0;
        auto add = [&](size_t& off, size_t& len, size_t bytes) {
            off = cur;
            len = bytes;
            cur = align64(cur + bytes);
        };
        add(l.off_w1,    l.len_w1,    (size_t)I * ((size_t)D / 2u));
        add(l.off_w1_sc, l.len_w1_sc, (size_t)I * ((size_t)D / 32u));
        add(l.off_w3,    l.len_w3,    (size_t)I * ((size_t)D / 2u));
        add(l.off_w3_sc, l.len_w3_sc, (size_t)I * ((size_t)D / 32u));
        add(l.off_w2,    l.len_w2,    (size_t)D * ((size_t)I / 2u));
        add(l.off_w2_sc, l.len_w2_sc, (size_t)D * ((size_t)I / 32u));
        l.total_bytes = cur;
        return l;
    }
};

struct DeepSeekV4TierPlan {
    size_t vram_budget_bytes = 0;
    size_t ram_budget_bytes = 0;
    int max_seq = 0;
    int max_slots = 1;
    bool enable_dspark = false;

    size_t embed_head_bytes = 0;
    size_t dense_layer_bytes = 0;
    size_t kv_cache_bytes = 0;
    size_t activation_reserve_bytes = 0;
    size_t dspark_bytes = 0;
    size_t non_expert_bytes = 0;

    int total_experts = 0;
    size_t expert_blob_bytes = 0;
    size_t total_expert_bytes = 0;
    size_t total_model_bytes = 0;

    bool dense_in_vram = true;
    int vram_expert_slots = 0;
    int ram_expert_slots = 0;
    int nvme_spill_experts = 0;
    size_t nvme_spill_bytes = 0;

    bool fits_zero_nvme_spill() const { return nvme_spill_experts == 0; }
};

struct DeepSeekV4Config {
    // Core dimensions (defaults match `deepseek-ai/DeepSeek-V4-Flash-0731`)
    int vocab_size = 129280;
    int hidden_size = 4096;
    int num_hidden_layers = 43;
    int num_hash_layers = 3;
    int num_nextn_predict_layers = 1;
    int max_position_embeddings = 1048576;
    int bos_token_id = 0;
    int eos_token_id = 1;
    bool tie_word_embeddings = false;
    float rms_norm_eps = 1e-6f;

    // MLA + Sliding Window + Compressor + Sparse Indexer
    int num_attention_heads = 64;
    int num_key_value_heads = 1;
    int head_dim = 512;
    int qk_rope_head_dim = 64;
    int q_lora_rank = 1024;
    int o_lora_rank = 1024;
    int o_groups = 8;
    int sliding_window = 128;
    std::vector<int> compress_ratios;

    // RoPE / YaRN
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    std::string rope_scaling_type = "yarn";
    float rope_factor = 16.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    int original_max_position_embeddings = 65536;

    // Sparse Indexer (active when compress_ratio == 4)
    int index_n_heads = 64;
    int index_head_dim = 128;
    int index_topk = 512;

    // MoE
    int n_routed_experts = 256;
    int n_shared_experts = 1;
    int num_experts_per_tok = 6;
    int moe_intermediate_size = 2048;
    std::string scoring_func = "sqrtsoftplus";
    std::string topk_method = "noaux_tc";
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.5f;
    float swiglu_limit = 10.0f;

    // Hyper-Connections (mHC)
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    // Native quantization metadata
    std::string quant_method = "fp8";
    std::string quant_fmt = "e4m3";
    std::string scale_fmt = "ue8m0";
    int fp8_block_m = 128;
    int fp8_block_k = 128;
    std::string expert_dtype = "fp4";
    int fp4_block_size = 32;

    // DSpark speculative decoding (`mtp.*`)
    int dspark_block_size = 5;
    int dspark_noise_token_id = 128799;
    std::vector<int> dspark_target_layer_ids = {40, 41, 42};
    int dspark_markov_rank = 256;

    // Compatibility fields for OpenAIServer<ModelT>
    int unpadded_vocab_size = 129280;
    int sliding_window_size = 512;
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;

    int nope_head_dim() const { return head_dim - qk_rope_head_dim; }

    int compress_ratio_for(int layer_id) const {
        if (layer_id >= 0 && (size_t)layer_id < compress_ratios.size()) {
            return compress_ratios[(size_t)layer_id];
        }
        return 0;
    }

    bool is_hash_layer(int layer_id) const {
        return layer_id >= 0 && layer_id < num_hash_layers;
    }

    int dspark_num_stages() const {
        if (dspark_block_size <= 0) return 0;
        int extra = (int)compress_ratios.size() - num_hidden_layers;
        if (extra > 0) return extra;
        return std::max(0, num_nextn_predict_layers);
    }

    size_t kv_cache_bytes_bf16(int max_seq, int max_slots = 1) const {
        size_t total_elems = 0;
        for (int il = 0; il < num_hidden_layers; ++il) {
            int ratio = compress_ratio_for(il);
            size_t comp_len = (ratio > 0) ? (size_t)(max_seq / ratio) : 0u;
            size_t layer_slots = (size_t)sliding_window + comp_len;
            total_elems += layer_slots * (size_t)head_dim;
            if (ratio == 4) {
                total_elems += comp_len * (size_t)index_head_dim;
            }
        }
        return total_elems * sizeof(uint16_t) * (size_t)std::max(1, max_slots);
    }

    size_t estimate_dense_layer_bytes(int il) const {
        const size_t D = (size_t)hidden_size;
        const size_t H = (size_t)num_attention_heads;
        const size_t HD = (size_t)head_dim;
        const size_t QL = (size_t)q_lora_rank;
        const size_t OL = (size_t)o_lora_rank;
        const size_t OG = (size_t)o_groups;
        const size_t I = (size_t)moe_intermediate_size;
        const size_t E = (size_t)n_routed_experts;
        const size_t HC = (size_t)hc_mult;
        const size_t mix_hc = (2u + HC) * HC;

        // FP8 (1 byte/param + negligible 128x128 scale) attention + shared expert
        size_t b = 0;
        b += QL * D;                        // wq_a
        b += (H * HD) * QL;                 // wq_b
        b += HD * D;                        // wkv
        b += (OG * OL) * (H * HD / OG);     // wo_a
        b += D * (OG * OL);                 // wo_b
        b += (size_t)n_shared_experts * (3u * I * D); // shared_experts w1/w2/w3

        // BF16 gate + F32 mHC + norms + attn_sink
        b += E * D * sizeof(uint16_t);
        b += 2u * mix_hc * (HC * D) * sizeof(float);
        b += (2u * D + QL + HD) * sizeof(uint16_t);
        b += H * sizeof(float);
        if (is_hash_layer(il)) {
            b += (size_t)vocab_size * (size_t)num_experts_per_tok * sizeof(int64_t);
        }

        int ratio = compress_ratio_for(il);
        if (ratio > 0) {
            size_t coff = (ratio == 4) ? 2u : 1u;
            // Compressor wkv + wgate in BF16 + ape in F32
            b += 2u * (coff * HD * D) * sizeof(uint16_t);
            b += (size_t)ratio * coff * HD * sizeof(float);
            if (ratio == 4) {
                // Indexer wq_b (FP8) + weights_proj (BF16) + compressor (BF16)
                b += (size_t)index_n_heads * (size_t)index_head_dim * QL;
                b += (size_t)index_n_heads * D * sizeof(uint16_t);
                b += 2u * (2u * (size_t)index_head_dim * D) * sizeof(uint16_t);
            }
        }
        return b;
    }

    DeepSeekV4TierPlan compute_tier_plan(
        size_t vram_budget_bytes,
        size_t ram_budget_bytes,
        int max_seq = 131072,
        int max_slots = 1,
        bool enable_dspark = false) const {
        DeepSeekV4TierPlan p{};
        p.vram_budget_bytes = vram_budget_bytes;
        p.ram_budget_bytes = ram_budget_bytes;
        p.max_seq = max_seq;
        p.max_slots = std::max(1, max_slots);
        p.enable_dspark = enable_dspark;

        const DeepSeekV4ExpertLayout el = DeepSeekV4ExpertLayout::make(hidden_size, moe_intermediate_size);
        p.expert_blob_bytes = el.total_bytes;
        p.total_experts = num_hidden_layers * n_routed_experts;
        p.total_expert_bytes = (size_t)p.total_experts * p.expert_blob_bytes;

        p.embed_head_bytes = 2u * (size_t)vocab_size * (size_t)hidden_size * sizeof(uint16_t);
        p.dense_layer_bytes = 0;
        for (int il = 0; il < num_hidden_layers; ++il) {
            p.dense_layer_bytes += estimate_dense_layer_bytes(il);
        }
        p.kv_cache_bytes = kv_cache_bytes_bf16(max_seq, p.max_slots);
        p.activation_reserve_bytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB conservative workspace

        if (enable_dspark && dspark_num_stages() > 0) {
            const int n_stages = dspark_num_stages();
            p.dspark_bytes = (size_t)n_stages * (estimate_dense_layer_bytes(0) + (size_t)n_routed_experts * p.expert_blob_bytes);
        }

        p.non_expert_bytes = p.embed_head_bytes + p.dense_layer_bytes + p.kv_cache_bytes + p.activation_reserve_bytes;
        p.total_model_bytes = p.embed_head_bytes + p.dense_layer_bytes + p.total_expert_bytes + p.dspark_bytes;

        // Tier-1 VRAM allocation (keep dense + KV + head in VRAM when they fit; otherwise stream dense from RAM)
        size_t vram_rem = 0;
        if (vram_budget_bytes > p.non_expert_bytes) {
            p.dense_in_vram = true;
            vram_rem = vram_budget_bytes - p.non_expert_bytes;
        } else {
            p.dense_in_vram = false;
            size_t min_vram = p.kv_cache_bytes + p.activation_reserve_bytes;
            vram_rem = (vram_budget_bytes > min_vram) ? (vram_budget_bytes - min_vram) : 0u;
        }
        p.vram_expert_slots = (int)std::min<size_t>((size_t)p.total_experts, vram_rem / p.expert_blob_bytes);

        // Tier-2 RAM allocation
        size_t ram_reserved = p.dense_in_vram ? 0u : (p.embed_head_bytes + p.dense_layer_bytes);
        size_t ram_rem = (ram_budget_bytes > ram_reserved) ? (ram_budget_bytes - ram_reserved) : 0u;
        int remaining_experts = std::max(0, p.total_experts - p.vram_expert_slots);
        p.ram_expert_slots = (int)std::min<size_t>((size_t)remaining_experts, ram_rem / p.expert_blob_bytes);

        // Tier-3 NVMe spill
        p.nvme_spill_experts = std::max(0, remaining_experts - p.ram_expert_slots);
        p.nvme_spill_bytes = (size_t)p.nvme_spill_experts * p.expert_blob_bytes;
        return p;
    }

    static DeepSeekV4Config from_json(const json::Value& root) {
        if (!root.is_object()) {
            throw std::runtime_error("DeepSeekV4Config::from_json expects a JSON object");
        }
        const json::Value& tc = (root.contains("text_config") && root["text_config"].is_object())
                                    ? root["text_config"]
                                    : root;
        DeepSeekV4Config c;
        auto get_int = [&](const char* k, int def) -> int {
            if (tc.contains(k) && !tc[k].is_null()) return tc[k].as_int(def);
            if (root.contains(k) && !root[k].is_null()) return root[k].as_int(def);
            return def;
        };
        auto get_flt = [&](const char* k, float def) -> float {
            if (tc.contains(k) && !tc[k].is_null()) return (float)tc[k].as_double(def);
            if (root.contains(k) && !root[k].is_null()) return (float)root[k].as_double(def);
            return def;
        };
        auto get_bool = [&](const char* k, bool def) -> bool {
            if (tc.contains(k) && !tc[k].is_null()) return tc[k].as_bool(def);
            if (root.contains(k) && !root[k].is_null()) return root[k].as_bool(def);
            return def;
        };
        auto get_str = [&](const char* k, const std::string& def) -> std::string {
            if (tc.contains(k) && tc[k].is_string()) return tc[k].as_str();
            if (root.contains(k) && root[k].is_string()) return root[k].as_str();
            return def;
        };

        c.vocab_size = get_int("vocab_size", c.vocab_size);
        c.hidden_size = get_int("hidden_size", c.hidden_size);
        c.num_hidden_layers = get_int("num_hidden_layers", c.num_hidden_layers);
        c.num_hash_layers = get_int("num_hash_layers", c.num_hash_layers);
        c.num_nextn_predict_layers = get_int("num_nextn_predict_layers", c.num_nextn_predict_layers);
        c.max_position_embeddings = get_int("max_position_embeddings", c.max_position_embeddings);
        c.bos_token_id = get_int("bos_token_id", c.bos_token_id);
        c.eos_token_id = get_int("eos_token_id", c.eos_token_id);
        c.tie_word_embeddings = get_bool("tie_word_embeddings", c.tie_word_embeddings);
        c.rms_norm_eps = get_flt("rms_norm_eps", c.rms_norm_eps);

        c.num_attention_heads = get_int("num_attention_heads", c.num_attention_heads);
        c.num_key_value_heads = get_int("num_key_value_heads", c.num_key_value_heads);
        c.head_dim = get_int("head_dim", c.head_dim);
        c.qk_rope_head_dim = get_int("qk_rope_head_dim", c.qk_rope_head_dim);
        c.q_lora_rank = get_int("q_lora_rank", c.q_lora_rank);
        c.o_lora_rank = get_int("o_lora_rank", c.o_lora_rank);
        c.o_groups = get_int("o_groups", c.o_groups);
        c.sliding_window = get_int("sliding_window", c.sliding_window);

        c.compress_ratios.clear();
        const json::Value* cr = tc.contains("compress_ratios") ? &tc["compress_ratios"]
                              : (root.contains("compress_ratios") ? &root["compress_ratios"] : nullptr);
        if (cr && cr->is_array()) {
            for (const auto& v : cr->arr) c.compress_ratios.push_back(v.as_int(0));
        }

        c.rope_theta = get_flt("rope_theta", c.rope_theta);
        c.compress_rope_theta = get_flt("compress_rope_theta", c.compress_rope_theta);
        const json::Value* rs = tc.contains("rope_scaling") && tc["rope_scaling"].is_object()
                                    ? &tc["rope_scaling"]
                                    : (root.contains("rope_scaling") && root["rope_scaling"].is_object()
                                           ? &root["rope_scaling"]
                                           : nullptr);
        if (rs) {
            if (rs->contains("type") && (*rs)["type"].is_string()) c.rope_scaling_type = (*rs)["type"].as_str();
            else if (rs->contains("rope_type") && (*rs)["rope_type"].is_string()) c.rope_scaling_type = (*rs)["rope_type"].as_str();
            c.rope_factor = (float)(*rs)["factor"].as_double(c.rope_factor);
            c.beta_fast = (float)(*rs)["beta_fast"].as_double(c.beta_fast);
            c.beta_slow = (float)(*rs)["beta_slow"].as_double(c.beta_slow);
            c.original_max_position_embeddings = (*rs)["original_max_position_embeddings"].as_int(c.original_max_position_embeddings);
        }

        c.index_n_heads = get_int("index_n_heads", c.index_n_heads);
        c.index_head_dim = get_int("index_head_dim", c.index_head_dim);
        c.index_topk = get_int("index_topk", c.index_topk);

        c.n_routed_experts = get_int("n_routed_experts", c.n_routed_experts);
        c.n_shared_experts = get_int("n_shared_experts", c.n_shared_experts);
        c.num_experts_per_tok = get_int("num_experts_per_tok", c.num_experts_per_tok);
        c.moe_intermediate_size = get_int("moe_intermediate_size", c.moe_intermediate_size);
        c.scoring_func = get_str("scoring_func", c.scoring_func);
        c.topk_method = get_str("topk_method", c.topk_method);
        c.norm_topk_prob = get_bool("norm_topk_prob", c.norm_topk_prob);
        c.routed_scaling_factor = get_flt("routed_scaling_factor", c.routed_scaling_factor);
        c.swiglu_limit = get_flt("swiglu_limit", c.swiglu_limit);

        c.hc_mult = get_int("hc_mult", c.hc_mult);
        c.hc_sinkhorn_iters = get_int("hc_sinkhorn_iters", c.hc_sinkhorn_iters);
        c.hc_eps = get_flt("hc_eps", c.hc_eps);

        c.expert_dtype = get_str("expert_dtype", c.expert_dtype);
        if (root.contains("quantization_config") && root["quantization_config"].is_object()) {
            const auto& qc = root["quantization_config"];
            if (qc.contains("quant_method") && qc["quant_method"].is_string()) c.quant_method = qc["quant_method"].as_str();
            if (qc.contains("fmt") && qc["fmt"].is_string()) c.quant_fmt = qc["fmt"].as_str();
            if (qc.contains("scale_fmt") && qc["scale_fmt"].is_string()) c.scale_fmt = qc["scale_fmt"].as_str();
            if (qc.contains("weight_block_size") && qc["weight_block_size"].is_array() && qc["weight_block_size"].arr.size() >= 2) {
                c.fp8_block_m = qc["weight_block_size"].arr[0].as_int(128);
                c.fp8_block_k = qc["weight_block_size"].arr[1].as_int(128);
            }
        }

        c.dspark_block_size = get_int("dspark_block_size", c.dspark_block_size);
        c.dspark_noise_token_id = get_int("dspark_noise_token_id", c.dspark_noise_token_id);
        c.dspark_markov_rank = get_int("dspark_markov_rank", c.dspark_markov_rank);
        const json::Value* dtl = tc.contains("dspark_target_layer_ids") ? &tc["dspark_target_layer_ids"]
                               : (root.contains("dspark_target_layer_ids") ? &root["dspark_target_layer_ids"] : nullptr);
        if (dtl && dtl->is_array()) {
            c.dspark_target_layer_ids.clear();
            for (const auto& v : dtl->arr) c.dspark_target_layer_ids.push_back(v.as_int(0));
        }

        if (c.hidden_size <= 0 || c.num_hidden_layers <= 0 || c.num_attention_heads <= 0 ||
            c.head_dim <= 0 || c.o_groups <= 0 || (c.num_attention_heads % c.o_groups) != 0) {
            throw std::runtime_error("Invalid DeepSeekV4Config dimensions");
        }
        c.unpadded_vocab_size = c.vocab_size;
        c.sliding_window_size = c.sliding_window;
        return c;
    }

    static DeepSeekV4Config load_file(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open DeepSeekV4 config: " + path);
        std::ostringstream ss;
        ss << f.rdbuf();
        return from_json(json::parse(ss.str()));
    }

    static bool is_deepseek_v4_model_dir(const std::string& model_dir) {
        std::ifstream f(model_dir + "/config.json");
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        try {
            auto root = json::parse(ss.str());
            if (root.contains("model_type") && root["model_type"].is_string()) {
                const auto& mt = root["model_type"].as_str();
                if (mt == "deepseek_v4" || mt == "deepseek4") return true;
            }
            if (root.contains("architectures") && root["architectures"].is_array()) {
                for (const auto& a : root["architectures"].arr) {
                    if (a.is_string() && a.as_str().find("DeepseekV4ForCausalLM") != std::string::npos) {
                        return true;
                    }
                }
            }
        } catch (...) {}
        return false;
    }
};

} // namespace ink
