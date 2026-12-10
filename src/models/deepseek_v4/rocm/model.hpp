#pragma once
// DeepSeek-V4-Flash-0731 Precision-First ROCm/HIP Model Engine.
//
// Native datatypes strictly preserved (zero silent precision downgrades):
//   - Embeddings & LM Head: BF16 native (__hip_bfloat16)
//   - Attention & Shared Expert dense weights: FP8 (E4M3 + E8M0) block-128
//   - Routed MoE Experts: MXFP4 (I8 packed E2M1 + F8_E8M0 scales per 32)
//   - Hyper-Connections (mHC), Norms, Attn Sink, Ape, Bias: FP32
//   - KV Cache: BF16 native (sliding window + compressed KV + indexer KV)
//   - Single FP32 accumulator across routed & shared MoE experts
#include "models/deepseek_v4/config.hpp"
#include "models/deepseek_v4/rocm/kernels.hpp"
#include "models/deepseek_v4/rocm/tier_manager.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ink {

struct DeepSeekV4RocmLayer {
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
    __hip_bfloat16* d_comp_wkv = nullptr;
    __hip_bfloat16* d_comp_wgate = nullptr;
    float* d_comp_ape = nullptr;
    float* d_comp_norm_w = nullptr;
    float* d_comp_kv_state = nullptr;
    float* d_comp_score_state = nullptr;
    size_t comp_state_elems = 0;

    // Indexer
    uint8_t* d_idx_wq_b = nullptr;
    uint8_t* d_idx_wq_b_sc = nullptr;
    __hip_bfloat16* d_idx_weights_proj = nullptr;
    __hip_bfloat16* d_idx_comp_wkv = nullptr;
    __hip_bfloat16* d_idx_comp_wgate = nullptr;
    float* d_idx_comp_ape = nullptr;
    float* d_idx_comp_norm_w = nullptr;
    __hip_bfloat16* d_idx_kv_cache = nullptr;
    float* d_idx_comp_kv_state = nullptr;
    float* d_idx_comp_score_state = nullptr;
    size_t idx_cache_elems = 0;
    size_t idx_state_elems = 0;

    // KV Cache: [sliding_window + (compress_ratio ? max_seq / compress_ratio : 0), head_dim]
    __hip_bfloat16* d_kv_cache = nullptr;
    size_t kv_cache_elems = 0;

    // MoE Router & Shared Expert
    __hip_bfloat16* d_gate_w = nullptr;
    float* d_gate_bias = nullptr;
    int32_t* d_tid2eid = nullptr;

    uint8_t* d_sh_w1 = nullptr;
    uint8_t* d_sh_s1 = nullptr;
    uint8_t* d_sh_w3 = nullptr;
    uint8_t* d_sh_s3 = nullptr;
    uint8_t* d_sh_w2 = nullptr;
    uint8_t* d_sh_s2 = nullptr;
};

class DeepSeekV4RocmModel {
    DeepSeekV4Config cfg_;
    DeepSeekV4TierPlan tier_plan_;
    DeepSeekV4TierManager tier_manager_;
    SafetensorsFile sf_;

    int max_seq_ = 4096;
    hipStream_t stream_ = nullptr;

    // Embeddings & Head (BF16 native)
    __hip_bfloat16* d_embed_ = nullptr;
    __hip_bfloat16* d_head_ = nullptr;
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
    std::vector<DeepSeekV4RocmLayer> layers_;

    // Execution activation buffers
    __hip_bfloat16* d_h_ = nullptr;         // [HC * D]
    __hip_bfloat16* d_residual_ = nullptr;  // [HC * D]
    __hip_bfloat16* d_x_sub_ = nullptr;     // [D]
    __hip_bfloat16* d_x_norm_ = nullptr;    // [D]
    __hip_bfloat16* d_qr_ = nullptr;        // [q_lora_rank]
    __hip_bfloat16* d_q_ = nullptr;         // [H * HD]
    __hip_bfloat16* d_kv_ = nullptr;        // [HD]
    float* d_proj_f32_ = nullptr;          // FP32 scratch [max(q_lora_rank, H * HD, HD)] before RMSNorm/RoPE
    __hip_bfloat16* d_attn_o_ = nullptr;    // [H * HD]
    __hip_bfloat16* d_o_mid_ = nullptr;     // [o_groups * o_lora_rank]
    __hip_bfloat16* d_sub_out_ = nullptr;   // [D]
    __hip_bfloat16* d_h_final_ = nullptr;   // [D]

    float* d_post_ = nullptr;              // [HC]
    float* d_comb_ = nullptr;              // [HC * HC]
    float* d_mixes_scratch_ = nullptr;     // [(2 + HC) * HC + 1 + HC + 32]

    // Indexer scratch
    __hip_bfloat16* d_idx_q_ = nullptr;     // [index_n_heads * index_head_dim]
    float* d_idx_wproj_ = nullptr;         // [index_n_heads]
    float* d_idx_scores_ = nullptr;        // [max_seq / 4 + 1]
    int32_t* d_topk_idxs_ = nullptr;       // [sliding_window + max(index_topk, max_seq/128 + 1) + 32]

    // Router scratch
    float* d_router_logits_ = nullptr;     // [n_routed_experts]
    int32_t* d_eids_ = nullptr;            // [num_experts_per_tok]
    float* d_ewts_ = nullptr;              // [num_experts_per_tok]

    // MoE scratch
    __hip_bfloat16* d_inter_scratch_ = nullptr; // [moe_intermediate_size]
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

    DeepSeekV4RocmModel();
    ~DeepSeekV4RocmModel();

    DeepSeekV4RocmModel(const DeepSeekV4RocmModel&) = delete;
    DeepSeekV4RocmModel& operator=(const DeepSeekV4RocmModel&) = delete;

    void load(const std::string& model_dir, int max_seq = 4096, size_t vram_budget_bytes = 0, size_t ram_budget_bytes = 0);
    void load_for_server(const std::string& model_dir, int max_seq, int chunk, int n_slots);
    void reset_cache();
    void reset_cache(int /*slot_id*/) { reset_cache(); }
    std::vector<float> step_token(int32_t token_id, int pos, bool compute_logits = true);
    std::vector<float> forward_logits(const std::vector<int32_t>& tokens, int start_pos = 0);
    int32_t forward_and_greedy(const std::vector<int32_t>& tokens, int start_pos = 0);

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);
    void forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens);
    void forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return false; }
    bool supports_ragged_prefill() const { return false; }
    int max_dspark_slots() const { return 0; }
    int dspark_swa_window() const { return 0; }
    int effective_batch_draft_k(int, int, bool = false) const { return 0; }
    const char* backend_name() const { return "rocm-dsv4"; }
    void fill_runtime_profile(RuntimeProfile& p) const;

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

    const DeepSeekV4Config& config() const { return cfg; }
    const DeepSeekV4TierPlan& tier_plan() const { return tier_plan_; }
    DeepSeekV4TierStats tier_stats() const { return tier_manager_.stats(); }
    const char* precision_tier() const { return "OFFICIAL_LOSSLESS"; }

    void destroy();
};

} // namespace ink
