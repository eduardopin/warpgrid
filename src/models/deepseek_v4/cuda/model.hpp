#pragma once
// DeepSeek-V4-Flash-0731 Precision-First CUDA Model Engine.
//
// Native datatypes strictly preserved (zero silent precision downgrades):
//   - Embeddings & LM Head: BF16 native
//   - Attention & Shared Expert dense weights: FP8 (E4M3 + E8M0) block-128
//   - Routed MoE Experts: MXFP4 (I8 packed E2M1 + F8_E8M0 scales per 32)
//   - Hyper-Connections (mHC), Norms, Attn Sink, Ape, Bias: FP32
//   - KV Cache: BF16 native (sliding window + compressed KV + indexer KV)
//   - Single FP32 accumulator across routed & shared MoE experts
#include "models/deepseek_v4/config.hpp"
#include "models/deepseek_v4/cuda/kernels.cuh"
#include "models/deepseek_v4/cuda/tier_manager.hpp"
#include "safetensors.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace ink {

struct DeepSeekV4CudaLayer {
    int layer_id = 0;
    int compress_ratio = 0;
    bool is_hash = false;
    bool has_compressor = false;
    bool has_indexer = false;

    // Hyper-Connections (mHC) parameters (F32)
    float* d_hc_attn_fn = nullptr;
    float* d_hc_attn_scale = nullptr;
    float* d_hc_attn_base = nullptr;
    float* d_hc_ffn_fn = nullptr;
    float* d_hc_ffn_scale = nullptr;
    float* d_hc_ffn_base = nullptr;

    // RMSNorm weights (F32 on GPU)
    float* d_attn_norm_w = nullptr;
    float* d_ffn_norm_w = nullptr;
    float* d_q_norm_w = nullptr;
    float* d_kv_norm_w = nullptr;

    // Attention projections (FP8 E4M3 + E8M0 scale)
    float* d_attn_sink = nullptr;
    uint8_t* d_wq_a = nullptr;
    uint8_t* d_wq_a_sc = nullptr;
    uint8_t* d_wq_b = nullptr;
    uint8_t* d_wq_b_sc = nullptr;
    uint8_t* d_wkv = nullptr;
    uint8_t* d_wkv_sc = nullptr;
    uint8_t* d_wo_a = nullptr;
    uint8_t* d_wo_a_sc = nullptr;
    uint8_t* d_wo_b = nullptr;
    uint8_t* d_wo_b_sc = nullptr;

    // Compressor
    __nv_bfloat16* d_comp_wkv = nullptr;
    __nv_bfloat16* d_comp_wgate = nullptr;
    float* d_comp_ape = nullptr;
    float* d_comp_norm_w = nullptr;
    float* d_comp_kv_state = nullptr;
    float* d_comp_score_state = nullptr;
    size_t comp_state_elems = 0;

    // Indexer
    uint8_t* d_idx_wq_b = nullptr;
    uint8_t* d_idx_wq_b_sc = nullptr;
    __nv_bfloat16* d_idx_weights_proj = nullptr;
    __nv_bfloat16* d_idx_comp_wkv = nullptr;
    __nv_bfloat16* d_idx_comp_wgate = nullptr;
    float* d_idx_comp_ape = nullptr;
    float* d_idx_comp_norm_w = nullptr;
    __nv_bfloat16* d_idx_kv_cache = nullptr;
    float* d_idx_comp_kv_state = nullptr;
    float* d_idx_comp_score_state = nullptr;
    size_t idx_cache_elems = 0;
    size_t idx_state_elems = 0;

    // KV Cache: [sliding_window + (compress_ratio ? max_seq / compress_ratio : 0), head_dim]
    __nv_bfloat16* d_kv_cache = nullptr;
    size_t kv_cache_elems = 0;

    // MoE Router & Shared Expert
    __nv_bfloat16* d_gate_w = nullptr;
    float* d_gate_bias = nullptr;
    int32_t* d_tid2eid = nullptr;

    uint8_t* d_sh_w1 = nullptr;
    uint8_t* d_sh_s1 = nullptr;
    uint8_t* d_sh_w3 = nullptr;
    uint8_t* d_sh_s3 = nullptr;
    uint8_t* d_sh_w2 = nullptr;
    uint8_t* d_sh_s2 = nullptr;
};

class DeepSeekV4CudaModel {
    DeepSeekV4Config cfg_;
    DeepSeekV4TierPlan tier_plan_;
    DeepSeekV4TierManager tier_manager_;
    SafetensorsFile sf_;

    int max_seq_ = 4096;
    cudaStream_t stream_ = nullptr;

    // Embeddings & Head (BF16 native)
    __nv_bfloat16* d_embed_ = nullptr;
    __nv_bfloat16* d_head_ = nullptr;
    float* d_final_norm_ = nullptr;

    // Final mHC Head (F32)
    float* d_hc_head_fn_ = nullptr;
    float* d_hc_head_scale_ = nullptr;
    float* d_hc_head_base_ = nullptr;

    // RoPE Tables
    float* d_cos_win_ = nullptr;
    float* d_sin_win_ = nullptr;
    float* d_cos_cmp_ = nullptr;
    float* d_sin_cmp_ = nullptr;

    // Layers
    std::vector<DeepSeekV4CudaLayer> layers_;

    // Execution activation buffers
    __nv_bfloat16* d_h_ = nullptr;         // [HC * D]
    __nv_bfloat16* d_residual_ = nullptr;  // [HC * D]
    __nv_bfloat16* d_x_sub_ = nullptr;     // [D]
    __nv_bfloat16* d_x_norm_ = nullptr;    // [D]
    __nv_bfloat16* d_qr_ = nullptr;        // [q_lora_rank]
    __nv_bfloat16* d_q_ = nullptr;         // [H * HD]
    __nv_bfloat16* d_kv_ = nullptr;        // [HD]
    __nv_bfloat16* d_attn_o_ = nullptr;    // [H * HD]
    __nv_bfloat16* d_o_mid_ = nullptr;     // [o_groups * o_lora_rank]
    __nv_bfloat16* d_sub_out_ = nullptr;   // [D]
    __nv_bfloat16* d_h_final_ = nullptr;   // [D]

    float* d_post_ = nullptr;              // [HC]
    float* d_comb_ = nullptr;              // [HC * HC]
    float* d_mixes_scratch_ = nullptr;     // [(2 + HC) * HC + 1 + HC + 32]

    // Indexer scratch
    __nv_bfloat16* d_idx_q_ = nullptr;     // [index_n_heads * index_head_dim]
    float* d_idx_wproj_ = nullptr;         // [index_n_heads]
    float* d_idx_scores_ = nullptr;        // [max_seq / 4 + 1]
    int32_t* d_topk_idxs_ = nullptr;       // [sliding_window + max(index_topk, max_seq/128 + 1) + 32]

    // Router scratch
    float* d_router_logits_ = nullptr;     // [n_routed_experts]
    int32_t* d_eids_ = nullptr;            // [num_experts_per_tok]
    float* d_ewts_ = nullptr;              // [num_experts_per_tok]

    // MoE scratch
    __nv_bfloat16* d_inter_scratch_ = nullptr; // [moe_intermediate_size]
    float* d_accum_f32_ = nullptr;             // [D] single FP32 accumulator

    // Logits
    float* d_logits_ = nullptr;            // [vocab_size]

    // Host scratch
    std::vector<float> h_logits_;
    std::vector<int32_t> h_eids_;
    std::vector<float> h_ewts_;
    std::vector<int32_t> h_topk_idxs_;

    std::vector<void*> owned_allocs_;
    bool loaded_ = false;

    void* track_alloc(size_t bytes);

public:
    DeepSeekV4CudaModel();
    ~DeepSeekV4CudaModel();

    DeepSeekV4CudaModel(const DeepSeekV4CudaModel&) = delete;
    DeepSeekV4CudaModel& operator=(const DeepSeekV4CudaModel&) = delete;

    void load(const std::string& model_dir, int max_seq = 4096, size_t vram_budget_bytes = 0, size_t ram_budget_bytes = 0);
    void reset_cache();
    std::vector<float> step_token(int32_t token_id, int pos, bool compute_logits = true);
    std::vector<float> forward_logits(const std::vector<int32_t>& tokens, int start_pos = 0);
    int32_t forward_and_greedy(const std::vector<int32_t>& tokens, int start_pos = 0);

    const DeepSeekV4Config& config() const { return cfg_; }
    const DeepSeekV4TierPlan& tier_plan() const { return tier_plan_; }
    DeepSeekV4TierStats tier_stats() const { return tier_manager_.stats(); }
    const char* precision_tier() const { return "OFFICIAL_LOSSLESS"; }

    void destroy();
};

} // namespace ink
