#include "models/deepseek_v4/cuda/model.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ink {
namespace {

__global__ void k_fill_neg_inf(float* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = -INFINITY;
}

} // namespace

DeepSeekV4CudaModel::DeepSeekV4CudaModel() = default;

DeepSeekV4CudaModel::~DeepSeekV4CudaModel() {
    destroy();
}

void* DeepSeekV4CudaModel::track_alloc(size_t bytes) {
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error("cudaMalloc failed: " + std::string(cudaGetErrorString(err)));
    }
    owned_allocs_.push_back(p);
    return p;
}

void DeepSeekV4CudaModel::destroy() {
    if (stream_) {
        cudaStreamSynchronize(stream_);
    }

    tier_manager_.destroy();

    for (void* p : owned_allocs_) {
        if (p) cudaFree(p);
    }
    owned_allocs_.clear();

    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }

    layers_.clear();
    h_logits_.clear();
    h_eids_.clear();
    h_ewts_.clear();
    h_topk_idxs_.clear();

    d_embed_ = nullptr;
    d_head_ = nullptr;
    d_final_norm_ = nullptr;
    d_hc_head_fn_ = nullptr;
    d_hc_head_scale_ = nullptr;
    d_hc_head_base_ = nullptr;
    d_cos_win_ = nullptr;
    d_sin_win_ = nullptr;
    d_cos_cmp_ = nullptr;
    d_sin_cmp_ = nullptr;

    d_h_ = nullptr;
    d_residual_ = nullptr;
    d_x_sub_ = nullptr;
    d_x_norm_ = nullptr;
    d_qr_ = nullptr;
    d_q_ = nullptr;
    d_kv_ = nullptr;
    d_proj_f32_ = nullptr;
    d_attn_o_ = nullptr;
    d_o_mid_ = nullptr;
    d_sub_out_ = nullptr;
    d_h_final_ = nullptr;
    d_post_ = nullptr;
    d_comb_ = nullptr;
    d_mixes_scratch_ = nullptr;
    d_idx_q_ = nullptr;
    d_idx_wproj_ = nullptr;
    d_idx_scores_ = nullptr;
    d_topk_idxs_ = nullptr;
    d_router_logits_ = nullptr;
    d_eids_ = nullptr;
    d_ewts_ = nullptr;
    d_inter_scratch_ = nullptr;
    d_accum_f32_ = nullptr;
    d_logits_ = nullptr;

    loaded_ = false;
}

void DeepSeekV4CudaModel::load(
    const std::string& model_dir,
    int max_seq,
    size_t vram_budget_bytes,
    size_t ram_budget_bytes)
{
    auto t0 = std::chrono::steady_clock::now();
    destroy();

    max_seq_len = max_seq;
    vram_expert_budget_bytes = vram_budget_bytes;
    ram_expert_budget_bytes = ram_budget_bytes;

    cfg_ = DeepSeekV4Config::load_file(model_dir + "/config.json");
    cfg = cfg_;
    sf_.open_dir(model_dir);
    max_seq_ = max_seq;

    tier_plan_ = cfg_.compute_tier_plan(vram_budget_bytes, ram_budget_bytes, max_seq);
    cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);

    // Helpers to load weights with strict Precision-First validation (zero silent precision downgrade)
    auto load_bf16 = [&](const std::string& name, size_t elems) -> __nv_bfloat16* {
        if (!sf_.has(name)) {
            throw std::runtime_error("Missing required BF16 tensor: " + name);
        }
        const auto& m = sf_.info(name);
        if (m.dtype != "BF16") {
            throw std::runtime_error("Precision-First violation: expected native BF16 for " + name + ", got " + m.dtype);
        }
        const size_t expected_bytes = elems * sizeof(__nv_bfloat16);
        if (m.nbytes != expected_bytes) {
            throw std::runtime_error("Byte size mismatch for BF16 tensor " + name);
        }
        __nv_bfloat16* d_ptr = static_cast<__nv_bfloat16*>(track_alloc(expected_bytes));
        std::vector<uint16_t> h(elems);
        sf_.read_slice(name, 0, h.data(), expected_bytes);
        cudaError_t err = cudaMemcpy(d_ptr, h.data(), expected_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy failed for " + name + ": " + cudaGetErrorString(err));
        }
        return d_ptr;
    };

    auto load_f32 = [&](const std::string& name, size_t elems) -> float* {
        if (!sf_.has(name)) {
            throw std::runtime_error("Missing required F32 tensor: " + name);
        }
        const auto& m = sf_.info(name);
        if (m.dtype != "F32") {
            throw std::runtime_error("Expected F32 dtype for " + name + ", got " + m.dtype);
        }
        const size_t expected_bytes = elems * sizeof(float);
        if (m.nbytes != expected_bytes) {
            throw std::runtime_error("Byte size mismatch for F32 tensor " + name);
        }
        float* d_ptr = static_cast<float*>(track_alloc(expected_bytes));
        std::vector<float> h(elems);
        sf_.read_slice(name, 0, h.data(), expected_bytes);
        cudaError_t err = cudaMemcpy(d_ptr, h.data(), expected_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy failed for " + name + ": " + cudaGetErrorString(err));
        }
        return d_ptr;
    };

    auto load_norm_f32 = [&](const std::string& name, size_t elems) -> float* {
        if (!sf_.has(name)) {
            throw std::runtime_error("Missing required norm tensor: " + name);
        }
        const auto& m = sf_.info(name);
        float* d_ptr = static_cast<float*>(track_alloc(elems * sizeof(float)));
        std::vector<float> f_data(elems);
        if (m.dtype == "BF16") {
            if (m.nbytes != elems * sizeof(uint16_t)) {
                throw std::runtime_error("Byte size mismatch for BF16 norm " + name);
            }
            std::vector<uint16_t> bf(elems);
            sf_.read_slice(name, 0, bf.data(), elems * sizeof(uint16_t));
            for (size_t i = 0; i < elems; ++i) f_data[i] = dsv4_math::bf16_to_f32(bf[i]);
        } else if (m.dtype == "F32") {
            if (m.nbytes != elems * sizeof(float)) {
                throw std::runtime_error("Byte size mismatch for F32 norm " + name);
            }
            sf_.read_slice(name, 0, f_data.data(), elems * sizeof(float));
        } else {
            throw std::runtime_error("Unsupported norm dtype '" + m.dtype + "' for " + name);
        }
        cudaError_t err = cudaMemcpy(d_ptr, f_data.data(), elems * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy failed for " + name + ": " + cudaGetErrorString(err));
        }
        return d_ptr;
    };

    auto load_fp8_linear = [&](const std::string& base_name, int rows, int cols,
                               uint8_t*& d_w, uint8_t*& d_sc) {
        std::string w_name = base_name + ".weight";
        std::string sc_name = base_name + ".scale";
        const auto& wm = sf_.info(w_name);
        const auto& sm = sf_.info(sc_name);
        if (wm.dtype != "F8_E4M3") {
            throw std::runtime_error("Expected F8_E4M3 for " + w_name + ", got " + wm.dtype);
        }
        if (sm.dtype != "F8_E8M0") {
            throw std::runtime_error("Expected F8_E8M0 for " + sc_name + ", got " + sm.dtype);
        }
        size_t w_bytes = (size_t)rows * (size_t)cols;
        int sm_r = (rows + cfg_.fp8_block_m - 1) / cfg_.fp8_block_m;
        int sk_c = (cols + cfg_.fp8_block_k - 1) / cfg_.fp8_block_k;
        size_t sc_bytes = (size_t)sm_r * (size_t)sk_c;
        if (wm.nbytes != w_bytes || sm.nbytes != sc_bytes) {
            throw std::runtime_error("Shape/byte size mismatch for FP8 linear " + base_name);
        }

        d_w = static_cast<uint8_t*>(track_alloc(w_bytes));
        d_sc = static_cast<uint8_t*>(track_alloc(sc_bytes));

        std::vector<uint8_t> hw(w_bytes);
        sf_.read_slice(w_name, 0, hw.data(), w_bytes);
        cudaError_t err = cudaMemcpy(d_w, hw.data(), w_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy failed for " + w_name + ": " + cudaGetErrorString(err));
        }

        std::vector<uint8_t> hsc(sc_bytes);
        sf_.read_slice(sc_name, 0, hsc.data(), sc_bytes);
        err = cudaMemcpy(d_sc, hsc.data(), sc_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy failed for " + sc_name + ": " + cudaGetErrorString(err));
        }
    };

    auto load_tid2eid = [&](const std::string& name, size_t total_elems) -> int32_t* {
        if (!sf_.has(name)) return nullptr;
        const auto& m = sf_.info(name);
        int32_t* d_ptr = static_cast<int32_t*>(track_alloc(total_elems * sizeof(int32_t)));
        std::vector<int32_t> i32(total_elems);
        if (m.dtype == "I64") {
            std::vector<int64_t> i64(total_elems);
            sf_.read_slice(name, 0, i64.data(), total_elems * sizeof(int64_t));
            for (size_t i = 0; i < total_elems; ++i) i32[i] = (int32_t)i64[i];
        } else {
            sf_.read_slice(name, 0, i32.data(), total_elems * sizeof(int32_t));
        }
        cudaMemcpy(d_ptr, i32.data(), total_elems * sizeof(int32_t), cudaMemcpyHostToDevice);
        return d_ptr;
    };

    // Precompute YaRN / RoPE tables
    auto rope_win = dsv4_math::RopeTable::build(
        cfg_.qk_rope_head_dim, max_seq, 0,
        cfg_.rope_theta, cfg_.rope_factor, cfg_.beta_fast, cfg_.beta_slow);
    auto rope_comp = dsv4_math::RopeTable::build(
        cfg_.qk_rope_head_dim, max_seq, cfg_.original_max_position_embeddings,
        cfg_.compress_rope_theta, cfg_.rope_factor, cfg_.beta_fast, cfg_.beta_slow);

    size_t win_elems = rope_win.cos_tab.size();
    d_cos_win_ = static_cast<float*>(track_alloc(win_elems * sizeof(float)));
    d_sin_win_ = static_cast<float*>(track_alloc(win_elems * sizeof(float)));
    cudaMemcpy(d_cos_win_, rope_win.cos_tab.data(), win_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin_win_, rope_win.sin_tab.data(), win_elems * sizeof(float), cudaMemcpyHostToDevice);

    size_t cmp_elems = rope_comp.cos_tab.size();
    d_cos_cmp_ = static_cast<float*>(track_alloc(cmp_elems * sizeof(float)));
    d_sin_cmp_ = static_cast<float*>(track_alloc(cmp_elems * sizeof(float)));
    cudaMemcpy(d_cos_cmp_, rope_comp.cos_tab.data(), cmp_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin_cmp_, rope_comp.sin_tab.data(), cmp_elems * sizeof(float), cudaMemcpyHostToDevice);

    // Embeddings & Head (BF16 native)
    d_embed_ = load_bf16("embed.weight", (size_t)cfg_.vocab_size * (size_t)cfg_.hidden_size);
    std::string head_name = sf_.has("head.weight") ? "head.weight" : "lm_head.weight";
    d_head_ = load_bf16(head_name, (size_t)cfg_.vocab_size * (size_t)cfg_.hidden_size);
    d_final_norm_ = load_norm_f32("norm.weight", (size_t)cfg_.hidden_size);

    // Final mHC Head (F32)
    const int HC = cfg_.hc_mult;
    const int D = cfg_.hidden_size;
    d_hc_head_fn_ = load_f32("hc_head_fn", (size_t)HC * (size_t)HC * (size_t)D);
    d_hc_head_scale_ = load_f32("hc_head_scale", 1);
    d_hc_head_base_ = load_f32("hc_head_base", (size_t)HC);

    // Hidden layers
    layers_.reserve((size_t)cfg_.num_hidden_layers);
    for (int il = 0; il < cfg_.num_hidden_layers; ++il) {
        DeepSeekV4CudaLayer L;
        L.layer_id = il;
        L.compress_ratio = cfg_.compress_ratio_for(il);
        L.is_hash = cfg_.is_hash_layer(il);
        std::string p = "layers." + std::to_string(il) + ".";

        L.d_hc_attn_fn = load_f32(p + "hc_attn_fn", (size_t)((2 + HC) * HC) * (size_t)(HC * D));
        L.d_hc_attn_scale = load_f32(p + "hc_attn_scale", 3);
        L.d_hc_attn_base = load_f32(p + "hc_attn_base", (size_t)((2 + HC) * HC));
        L.d_attn_norm_w = load_norm_f32(p + "attn_norm.weight", (size_t)D);

        L.d_q_norm_w = load_norm_f32(p + "attn.q_norm.weight", (size_t)cfg_.q_lora_rank);
        L.d_kv_norm_w = load_norm_f32(p + "attn.kv_norm.weight", (size_t)cfg_.head_dim);
        L.d_attn_sink = load_f32(p + "attn.attn_sink", (size_t)cfg_.num_attention_heads);

        load_fp8_linear(p + "attn.wq_a", cfg_.q_lora_rank, D, L.d_wq_a, L.d_wq_a_sc);
        load_fp8_linear(p + "attn.wq_b", cfg_.num_attention_heads * cfg_.head_dim, cfg_.q_lora_rank, L.d_wq_b, L.d_wq_b_sc);
        load_fp8_linear(p + "attn.wkv", cfg_.head_dim, D, L.d_wkv, L.d_wkv_sc);

        int og_in = (cfg_.num_attention_heads / cfg_.o_groups) * cfg_.head_dim;
        load_fp8_linear(p + "attn.wo_a", cfg_.o_groups * cfg_.o_lora_rank, og_in, L.d_wo_a, L.d_wo_a_sc);
        load_fp8_linear(p + "attn.wo_b", D, cfg_.o_groups * cfg_.o_lora_rank, L.d_wo_b, L.d_wo_b_sc);

        if (L.compress_ratio > 0) {
            L.has_compressor = true;
            int ratio = L.compress_ratio;
            int coff = (ratio == 4) ? 2 : 1;
            L.d_comp_wkv = load_bf16(p + "attn.compressor.wkv.weight", (size_t)(coff * cfg_.head_dim) * (size_t)D);
            L.d_comp_wgate = load_bf16(p + "attn.compressor.wgate.weight", (size_t)(coff * cfg_.head_dim) * (size_t)D);
            L.d_comp_ape = load_f32(p + "attn.compressor.ape", (size_t)ratio * (size_t)(coff * cfg_.head_dim));
            L.d_comp_norm_w = load_norm_f32(p + "attn.compressor.norm.weight", (size_t)cfg_.head_dim);

            size_t comp_state_len = (size_t)(coff * ratio) * (size_t)(coff * cfg_.head_dim);
            L.comp_state_elems = comp_state_len;
            L.d_comp_kv_state = static_cast<float*>(track_alloc(comp_state_len * sizeof(float)));
            L.d_comp_score_state = static_cast<float*>(track_alloc(comp_state_len * sizeof(float)));

            if (ratio == 4) {
                L.has_indexer = true;
                int IH = cfg_.index_n_heads;
                int ID = cfg_.index_head_dim;
                load_fp8_linear(p + "attn.indexer.wq_b", IH * ID, cfg_.q_lora_rank, L.d_idx_wq_b, L.d_idx_wq_b_sc);
                L.d_idx_weights_proj = load_bf16(p + "attn.indexer.weights_proj.weight", (size_t)IH * (size_t)D);
                L.d_idx_comp_wkv = load_bf16(p + "attn.indexer.compressor.wkv.weight", (size_t)(2 * ID) * (size_t)D);
                L.d_idx_comp_wgate = load_bf16(p + "attn.indexer.compressor.wgate.weight", (size_t)(2 * ID) * (size_t)D);
                L.d_idx_comp_ape = load_f32(p + "attn.indexer.compressor.ape", (size_t)ratio * (size_t)(2 * ID));
                L.d_idx_comp_norm_w = load_norm_f32(p + "attn.indexer.compressor.norm.weight", (size_t)ID);

                size_t idx_cache_len = (size_t)(max_seq / 4 + 1) * (size_t)ID;
                L.idx_cache_elems = idx_cache_len;
                L.d_idx_kv_cache = static_cast<__nv_bfloat16*>(track_alloc(idx_cache_len * sizeof(__nv_bfloat16)));

                size_t idx_state_len = (size_t)8 * (size_t)(2 * ID);
                L.idx_state_elems = idx_state_len;
                L.d_idx_comp_kv_state = static_cast<float*>(track_alloc(idx_state_len * sizeof(float)));
                L.d_idx_comp_score_state = static_cast<float*>(track_alloc(idx_state_len * sizeof(float)));
            }
        }

        // KV cache allocation: [sliding_window + compressed_len, head_dim]
        size_t comp_slots = (L.compress_ratio > 0) ? (size_t)(max_seq / L.compress_ratio + 1) : 0u;
        size_t total_kv_slots = (size_t)cfg_.sliding_window + comp_slots;
        L.kv_cache_elems = total_kv_slots * (size_t)cfg_.head_dim;
        L.d_kv_cache = static_cast<__nv_bfloat16*>(track_alloc(L.kv_cache_elems * sizeof(__nv_bfloat16)));

        // MoE FFN parameters
        L.d_hc_ffn_fn = load_f32(p + "hc_ffn_fn", (size_t)((2 + HC) * HC) * (size_t)(HC * D));
        L.d_hc_ffn_scale = load_f32(p + "hc_ffn_scale", 3);
        L.d_hc_ffn_base = load_f32(p + "hc_ffn_base", (size_t)((2 + HC) * HC));
        L.d_ffn_norm_w = load_norm_f32(p + "ffn_norm.weight", (size_t)D);

        L.d_gate_w = load_bf16(p + "ffn.gate.weight", (size_t)cfg_.n_routed_experts * (size_t)D);
        if (L.is_hash) {
            L.d_tid2eid = load_tid2eid(p + "ffn.gate.tid2eid", (size_t)cfg_.vocab_size * (size_t)cfg_.num_experts_per_tok);
        } else {
            L.d_gate_bias = load_f32(p + "ffn.gate.bias", (size_t)cfg_.n_routed_experts);
        }

        load_fp8_linear(p + "ffn.shared_experts.w1", cfg_.moe_intermediate_size, D, L.d_sh_w1, L.d_sh_s1);
        load_fp8_linear(p + "ffn.shared_experts.w3", cfg_.moe_intermediate_size, D, L.d_sh_w3, L.d_sh_s3);
        load_fp8_linear(p + "ffn.shared_experts.w2", D, cfg_.moe_intermediate_size, L.d_sh_w2, L.d_sh_s2);

        layers_.push_back(L);
    }

    // Allocate runtime activation buffers
    d_h_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)HC * (size_t)D * sizeof(__nv_bfloat16)));
    d_residual_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)HC * (size_t)D * sizeof(__nv_bfloat16)));
    d_x_sub_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)D * sizeof(__nv_bfloat16)));
    d_x_norm_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)D * sizeof(__nv_bfloat16)));
    d_qr_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)cfg_.q_lora_rank * sizeof(__nv_bfloat16)));
    d_q_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)cfg_.num_attention_heads * (size_t)cfg_.head_dim * sizeof(__nv_bfloat16)));
    d_kv_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)cfg_.head_dim * sizeof(__nv_bfloat16)));
    size_t max_proj_elems = std::max<size_t>((size_t)cfg_.q_lora_rank,
                            std::max<size_t>((size_t)cfg_.num_attention_heads * (size_t)cfg_.head_dim, (size_t)cfg_.head_dim));
    d_proj_f32_ = static_cast<float*>(track_alloc(max_proj_elems * sizeof(float)));
    d_attn_o_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)cfg_.num_attention_heads * (size_t)cfg_.head_dim * sizeof(__nv_bfloat16)));
    d_o_mid_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)(cfg_.o_groups * cfg_.o_lora_rank) * sizeof(__nv_bfloat16)));
    d_sub_out_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)D * sizeof(__nv_bfloat16)));
    d_h_final_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)D * sizeof(__nv_bfloat16)));

    d_post_ = static_cast<float*>(track_alloc((size_t)HC * sizeof(float)));
    d_comb_ = static_cast<float*>(track_alloc((size_t)(HC * HC) * sizeof(float)));
    size_t scratch_floats = (size_t)((2 + HC) * HC + 1 + HC + 32);
    d_mixes_scratch_ = static_cast<float*>(track_alloc(scratch_floats * sizeof(float)));

    d_idx_q_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)(cfg_.index_n_heads * cfg_.index_head_dim) * sizeof(__nv_bfloat16)));
    d_idx_wproj_ = static_cast<float*>(track_alloc((size_t)cfg_.index_n_heads * sizeof(float)));
    size_t max_comp_4 = (size_t)(max_seq / 4 + 1);
    d_idx_scores_ = static_cast<float*>(track_alloc(max_comp_4 * sizeof(float)));
    size_t max_comp_128 = (size_t)(max_seq / 128 + 1);
    size_t max_attend = (size_t)cfg_.sliding_window + std::max<size_t>((size_t)cfg_.index_topk, max_comp_128) + 32u;
    d_topk_idxs_ = static_cast<int32_t*>(track_alloc(max_attend * sizeof(int32_t)));

    d_router_logits_ = static_cast<float*>(track_alloc((size_t)cfg_.n_routed_experts * sizeof(float)));
    d_eids_ = static_cast<int32_t*>(track_alloc((size_t)cfg_.num_experts_per_tok * sizeof(int32_t)));
    d_ewts_ = static_cast<float*>(track_alloc((size_t)cfg_.num_experts_per_tok * sizeof(float)));

    d_inter_scratch_ = static_cast<__nv_bfloat16*>(track_alloc((size_t)cfg_.moe_intermediate_size * sizeof(__nv_bfloat16)));
    d_accum_f32_ = static_cast<float*>(track_alloc((size_t)D * sizeof(float)));

    d_logits_ = static_cast<float*>(track_alloc((size_t)cfg_.vocab_size * sizeof(float)));
    h_logits_.resize((size_t)cfg_.vocab_size);
    h_eids_.resize((size_t)cfg_.num_experts_per_tok);
    h_ewts_.resize((size_t)cfg_.num_experts_per_tok);
    h_topk_idxs_.reserve((size_t)cfg_.sliding_window + (size_t)cfg_.index_topk);

    // Initialize 3-Tier Expert Manager (auto-probes free VRAM & available RAM if budgets == 0)
    tier_manager_.init(sf_, cfg_, vram_budget_bytes, ram_budget_bytes);
    {
        auto st = tier_manager_.stats();
        tier_plan_.vram_expert_slots = st.vram_slots;
        tier_plan_.ram_expert_slots = st.ram_slots;
    }

    reset_cache();
    loaded_ = true;

    auto t1 = std::chrono::steady_clock::now();
    model_load_s = std::chrono::duration<double>(t1 - t0).count();
}

void DeepSeekV4CudaModel::load_for_server(const std::string& model_dir, int max_seq, int chunk, int /*n_slots*/) {
    max_slots = 1;
    max_chunk = chunk;
    max_batch_tokens = chunk;
    load(model_dir, max_seq, vram_expert_budget_bytes, ram_expert_budget_bytes);
}

void DeepSeekV4CudaModel::reset_cache() {
    for (auto& L : layers_) {
        if (L.d_kv_cache && L.kv_cache_elems > 0) {
            cudaMemsetAsync(L.d_kv_cache, 0, L.kv_cache_elems * sizeof(__nv_bfloat16), stream_);
        }
        if (L.has_compressor) {
            cudaMemsetAsync(L.d_comp_kv_state, 0, L.comp_state_elems * sizeof(float), stream_);
            int threads = 256;
            int blocks = (int)((L.comp_state_elems + threads - 1) / threads);
            k_fill_neg_inf<<<blocks, threads, 0, stream_>>>(L.d_comp_score_state, L.comp_state_elems);
        }
        if (L.has_indexer) {
            if (L.d_idx_kv_cache && L.idx_cache_elems > 0) {
                cudaMemsetAsync(L.d_idx_kv_cache, 0, L.idx_cache_elems * sizeof(__nv_bfloat16), stream_);
            }
            cudaMemsetAsync(L.d_idx_comp_kv_state, 0, L.idx_state_elems * sizeof(float), stream_);
            int threads = 256;
            int blocks = (int)((L.idx_state_elems + threads - 1) / threads);
            k_fill_neg_inf<<<blocks, threads, 0, stream_>>>(L.d_idx_comp_score_state, L.idx_state_elems);
        }
    }
    cudaStreamSynchronize(stream_);
}

std::vector<float> DeepSeekV4CudaModel::step_token(int32_t token_id, int pos, bool compute_logits) {
    if (pos < 0 || pos >= max_seq_) {
        throw std::out_of_range("DeepSeekV4CudaModel::step_token: pos=" + std::to_string(pos) +
                                " out of bounds [0, " + std::to_string(max_seq_) + ")");
    }
    if (token_id < 0 || token_id >= cfg_.vocab_size) {
        throw std::out_of_range("DeepSeekV4CudaModel::step_token: token_id out of bounds");
    }
    const int D = cfg_.hidden_size;
    const int HC = cfg_.hc_mult;
    const int H = cfg_.num_attention_heads;
    const int HD = cfg_.head_dim;
    const int RD = cfg_.qk_rope_head_dim;
    const int WIN = cfg_.sliding_window;
    const int QL = cfg_.q_lora_rank;
    const int OG = cfg_.o_groups;
    const int OL = cfg_.o_lora_rank;
    const int E = cfg_.n_routed_experts;
    const int TOPK = cfg_.num_experts_per_tok;
    const int I = cfg_.moe_intermediate_size;
    const float eps = cfg_.rms_norm_eps;
    const float hc_eps = cfg_.hc_eps;
    const int fp8_bm = cfg_.fp8_block_m;
    const int fp8_bk = cfg_.fp8_block_k;

    // 1. Embedding lookup & HC expansion [HC, D]
    dsv4_embed_hc_expand(d_embed_, token_id, d_h_, HC, D, stream_);

    // 2. Transformer layers
    for (int il = 0; il < cfg_.num_hidden_layers; ++il) {
        auto& L = layers_[(size_t)il];
        const float* d_cos = (L.compress_ratio > 0) ? d_cos_cmp_ : d_cos_win_;
        const float* d_sin = (L.compress_ratio > 0) ? d_sin_cmp_ : d_sin_win_;

        // --- Attention Sublayer ---
        cudaMemcpyAsync(d_residual_, d_h_, (size_t)HC * (size_t)D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        dsv4_hc_pre_and_sinkhorn(d_h_, L.d_hc_attn_fn, L.d_hc_attn_scale, L.d_hc_attn_base,
                                 d_x_sub_, d_post_, d_comb_, d_mixes_scratch_,
                                 HC, D, cfg_.hc_sinkhorn_iters, eps, hc_eps, stream_);
        dsv4_rmsnorm_bf16(d_x_sub_, L.d_attn_norm_w, d_x_norm_, 1, D, eps, stream_);

        // Q path (FP32 GEMV -> fused RMSNorm+RoPE -> BF16, zero extra BF16 truncation!)
        dsv4_fp8_block128_gemv_f32out(d_x_norm_, L.d_wq_a, L.d_wq_a_sc, d_proj_f32_, QL, D, fp8_bm, fp8_bk, stream_);
        dsv4_rmsnorm_f32_to_bf16(d_proj_f32_, L.d_q_norm_w, d_qr_, 1, QL, eps, stream_);
        dsv4_fp8_block128_gemv_f32out(d_qr_, L.d_wq_b, L.d_wq_b_sc, d_proj_f32_, H * HD, QL, fp8_bm, fp8_bk, stream_);
        dsv4_rmsnorm_rope_f32_to_bf16(d_proj_f32_, nullptr, d_cos, d_sin, d_q_, H, HD, RD, pos, eps, stream_);

        // KV path (FP32 GEMV -> fused RMSNorm+RoPE -> BF16)
        dsv4_fp8_block128_gemv_f32out(d_x_norm_, L.d_wkv, L.d_wkv_sc, d_proj_f32_, HD, D, fp8_bm, fp8_bk, stream_);
        dsv4_rmsnorm_rope_f32_to_bf16(d_proj_f32_, L.d_kv_norm_w, d_cos, d_sin, d_kv_, 1, HD, RD, pos, eps, stream_);

        // Write to sliding window ring buffer
        int win_slot = pos % WIN;
        cudaMemcpyAsync(L.d_kv_cache + (size_t)win_slot * (size_t)HD, d_kv_,
                        (size_t)HD * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);

        // Build topk index list: sliding window tokens + compressed KV tokens
        h_topk_idxs_.clear();
        int n_win = std::min(WIN, pos + 1);
        if (pos >= WIN - 1) {
            int sp = pos % WIN;
            for (int i = sp + 1; i < WIN; ++i) h_topk_idxs_.push_back(i);
            for (int i = 0; i <= sp; ++i) h_topk_idxs_.push_back(i);
        } else {
            for (int i = 0; i <= pos; ++i) h_topk_idxs_.push_back(i);
        }

        int n_attend = n_win;
        if (L.has_compressor) {
            dsv4_compressor_step(d_x_norm_, L.d_comp_wkv, L.d_comp_wgate, L.d_comp_ape, L.d_comp_norm_w,
                                 d_cos_cmp_, d_sin_cmp_, L.d_comp_kv_state, L.d_comp_score_state,
                                 L.d_kv_cache + (size_t)WIN * (size_t)HD, pos, L.compress_ratio,
                                 HD, RD, D, (L.compress_ratio == 4), false, eps, stream_);

            if (L.has_indexer) {
                int ID = cfg_.index_head_dim;
                int IH = cfg_.index_n_heads;
                dsv4_fp8_block128_gemv(d_qr_, L.d_idx_wq_b, L.d_idx_wq_b_sc, d_idx_q_, IH * ID, QL, fp8_bm, fp8_bk, stream_);
                dsv4_rope_inplace(d_idx_q_, d_cos_cmp_, d_sin_cmp_, IH, ID, RD, pos, false, stream_);
                dsv4_walsh_hadamard_inplace(d_idx_q_, IH, ID, stream_);

                dsv4_compressor_step(d_x_norm_, L.d_idx_comp_wkv, L.d_idx_comp_wgate, L.d_idx_comp_ape, L.d_idx_comp_norm_w,
                                     d_cos_cmp_, d_sin_cmp_, L.d_idx_comp_kv_state, L.d_idx_comp_score_state,
                                     L.d_idx_kv_cache, pos, L.compress_ratio, ID, RD, D, true, true, eps, stream_);

                int n_comp = (pos + 1) / L.compress_ratio;
                if (n_comp > 0) {
                    dsv4_bf16_gemv_f32out(d_x_norm_, L.d_idx_weights_proj, d_idx_wproj_, IH, D, stream_);
                    int k = std::min(cfg_.index_topk, n_comp);
                    dsv4_indexer_score_topk(d_idx_q_, L.d_idx_kv_cache, d_idx_wproj_,
                                            d_idx_scores_, d_topk_idxs_ + n_win,
                                            IH, ID, n_comp, k, WIN, stream_);
                    n_attend += k;
                }
            } else {
                int n_comp = (pos + 1) / L.compress_ratio;
                for (int c = 0; c < n_comp; ++c) h_topk_idxs_.push_back(WIN + c);
                n_attend = (int)h_topk_idxs_.size();
            }
        }

        // Copy sliding window indices (and linear compressor indices if !indexer) to GPU
        int h_count = L.has_indexer ? n_win : (int)h_topk_idxs_.size();
        cudaMemcpyAsync(d_topk_idxs_, h_topk_idxs_.data(), (size_t)h_count * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);

        // Sparse MLA attention with sink and inverse RoPE
        dsv4_sparse_mla_attn_sink(d_q_, L.d_kv_cache, d_topk_idxs_, L.d_attn_sink,
                                  d_cos, d_sin, d_attn_o_, H, HD, RD, n_attend, pos, stream_);

        // Grouped low-rank output projection
        int g_in = (H / OG) * HD;
        dsv4_fp8_block128_grouped_gemv(d_attn_o_, L.d_wo_a, L.d_wo_a_sc, d_o_mid_, OG, OL, g_in, fp8_bm, fp8_bk, stream_);
        dsv4_fp8_block128_gemv(d_o_mid_, L.d_wo_b, L.d_wo_b_sc, d_sub_out_, D, OG * OL, fp8_bm, fp8_bk, stream_);

        // Post-attention HC combination
        dsv4_hc_post(d_sub_out_, d_residual_, d_post_, d_comb_, d_h_, HC, D, stream_);

        // --- MoE FFN Sublayer ---
        cudaMemcpyAsync(d_residual_, d_h_, (size_t)HC * (size_t)D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        dsv4_hc_pre_and_sinkhorn(d_h_, L.d_hc_ffn_fn, L.d_hc_ffn_scale, L.d_hc_ffn_base,
                                 d_x_sub_, d_post_, d_comb_, d_mixes_scratch_,
                                 HC, D, cfg_.hc_sinkhorn_iters, eps, hc_eps, stream_);
        dsv4_rmsnorm_bf16(d_x_sub_, L.d_ffn_norm_w, d_x_norm_, 1, D, eps, stream_);

        // Router
        dsv4_bf16_gemv_f32out(d_x_norm_, L.d_gate_w, d_router_logits_, E, D, stream_);
        dsv4_router_sqrtsoftplus_topk(d_router_logits_, L.d_gate_bias, L.d_tid2eid, token_id,
                                      d_eids_, d_ewts_, E, TOPK, cfg_.routed_scaling_factor,
                                      cfg_.norm_topk_prob, stream_);

        // Copy top-k expert IDs and weights to host
        cudaMemcpyAsync(h_eids_.data(), d_eids_, (size_t)TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(h_ewts_.data(), d_ewts_, (size_t)TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);

        // Zero the single FP32 accumulator before running MoE experts
        dsv4_zero_f32(d_accum_f32_, D, stream_);

        // Execute routed experts through Tier Manager
        tier_manager_.execute_layer_experts(il, d_x_norm_, h_eids_.data(), h_ewts_.data(), TOPK,
                                            d_inter_scratch_, d_accum_f32_, stream_, false);

        // Execute shared expert directly into the same FP32 accumulator
        dsv4_fp8_shared_expert_swiglu_down_accum(d_x_norm_, L.d_sh_w1, L.d_sh_s1, L.d_sh_w3, L.d_sh_s3,
                                                L.d_sh_w2, L.d_sh_s2, D, I, fp8_bm, fp8_bk,
                                                cfg_.swiglu_limit, d_inter_scratch_, d_accum_f32_, stream_);

        // Convert single FP32 accumulator into BF16 output
        dsv4_f32_to_bf16(d_accum_f32_, d_sub_out_, D, stream_);

        // Post-MoE HC combination
        dsv4_hc_post(d_sub_out_, d_residual_, d_post_, d_comb_, d_h_, HC, D, stream_);
    }

    if (!compute_logits) return {};

    // Final mHC Head reduction [HC, D] -> [D]
    dsv4_hc_head(d_h_, d_hc_head_fn_, d_hc_head_scale_, d_hc_head_base_, d_h_final_,
                 d_mixes_scratch_, HC, D, eps, hc_eps, stream_);
    dsv4_rmsnorm_bf16(d_h_final_, d_final_norm_, d_h_final_, 1, D, eps, stream_);

    // LM Head
    dsv4_bf16_gemv_f32out(d_h_final_, d_head_, d_logits_, cfg_.vocab_size, D, stream_);
    cudaMemcpyAsync(h_logits_.data(), d_logits_, (size_t)cfg_.vocab_size * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    return h_logits_;
}

std::vector<float> DeepSeekV4CudaModel::forward_logits(const std::vector<int32_t>& tokens, int start_pos) {
    if (tokens.empty()) throw std::runtime_error("DeepSeekV4CudaModel::forward_logits requires non-empty tokens");
    if (start_pos < 0 || start_pos + (int)tokens.size() > max_seq_) {
        throw std::out_of_range("DeepSeekV4CudaModel::forward_logits exceeds max_seq");
    }
    std::vector<float> last_logits;
    for (size_t i = 0; i < tokens.size(); ++i) {
        bool is_last = (i + 1 == tokens.size());
        last_logits = step_token(tokens[i], start_pos + (int)i, is_last);
    }
    return last_logits;
}

int32_t DeepSeekV4CudaModel::forward_and_greedy(const std::vector<int32_t>& tokens, int start_pos) {
    auto logits = forward_logits(tokens, start_pos);
    if (logits.empty()) return 0;
    auto max_it = std::max_element(logits.begin(), logits.end());
    return (int32_t)std::distance(logits.begin(), max_it);
}

void DeepSeekV4CudaModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int /*slot_id*/) {
    if (T <= 0) return;
    if (start_pos < 0 || start_pos + T > max_seq_) {
        throw std::out_of_range("DeepSeekV4CudaModel::forward_logits exceeds max_seq");
    }
    for (int i = 0; i < T; ++i) {
        bool is_last = (i + 1 == T);
        auto logits = step_token(h_tokens[i], start_pos + i, is_last);
        if (is_last) {
            h_logits = std::move(logits);
        }
    }
}

int32_t DeepSeekV4CudaModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    std::vector<float> logits;
    forward_logits(h_tokens, T, start_pos, logits, slot_id);
    if (logits.empty()) return 0;
    auto max_it = std::max_element(logits.begin(), logits.end());
    return (int32_t)std::distance(logits.begin(), max_it);
}

void DeepSeekV4CudaModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens)
{
    if (B > max_slots) throw std::runtime_error("DeepSeekV4CudaModel supports single-slot decode (max_slots=1)");
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots ? h_slots[b] : 0);
    }
}

void DeepSeekV4CudaModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>& h_logits_flat)
{
    if (B > max_slots) throw std::runtime_error("DeepSeekV4CudaModel supports single-slot decode (max_slots=1)");
    h_logits_flat.resize((size_t)B * cfg_.vocab_size);
    std::vector<float> row;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots ? h_slots[b] : 0);
        std::memcpy(h_logits_flat.data() + (size_t)b * cfg_.vocab_size, row.data(), (size_t)cfg_.vocab_size * sizeof(float));
    }
}

void DeepSeekV4CudaModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps, const DryRepetitionTracker* const* dry_trackers)
{
    if (B > max_slots) throw std::runtime_error("DeepSeekV4CudaModel supports single-slot decode (max_slots=1)");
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

void DeepSeekV4CudaModel::fill_runtime_profile(RuntimeProfile& p) const {
    p.precision_tier = "OFFICIAL_LOSSLESS";
    p.kv_format = "BF16 (SWA-512 + Comp-4/128)";
    size_t kv_bytes = cfg.kv_cache_bytes_bf16(max_seq_len, max_slots);
    p.kv_total_mib = (double)kv_bytes / (1024.0 * 1024.0);
    p.kv_bytes_per_token = max_seq_len > 0 ? (double)kv_bytes / (double)max_seq_len : 0.0;
    p.weight_format = "FP8-E4M3/E8M0 dense + MXFP4 routed + BF16 head";
    p.model_load_s = model_load_s;
    p.hybrid_moe = true;
    auto st = tier_manager_.stats();
    p.vram_expert_slots = st.vram_slots > 0 ? st.vram_slots : tier_plan_.vram_expert_slots;
    p.ram_expert_slots = st.ram_slots > 0 ? st.ram_slots : tier_plan_.ram_expert_slots;
    p.total_experts = cfg.num_hidden_layers * cfg.n_routed_experts;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        p.gpu_name = prop.name;
        p.vram_total_mib = (double)prop.totalGlobalMem / (1024.0 * 1024.0);
    }
}

} // namespace ink
