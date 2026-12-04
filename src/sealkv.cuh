#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

// SealKV INT4+BMS (arXiv:2612.02036) paged global KV cache pointers.
// Layout matches the Metal backend byte-for-byte (kSsdKvFlagGlobalInt4Bms):
//   - 64-token KV page = 4 sub-blocks of 16 tokens each
//   - k_cache / v_cache : [num_kv_blocks * 64, n_kv_heads, head_dim / 2] uint8 packed nibbles (+8 offset)
//   - k_scale / v_scale : [num_kv_blocks * 64, n_kv_heads] __half per-(token, head) scale
//   - k_mu    / v_mu    : [num_kv_blocks * 4,  n_kv_heads, head_dim / 2] uint8 packed sub-block mean (+8 offset)
//   - k_mu_sc / v_mu_sc : [num_kv_blocks * 4,  n_kv_heads] __half per-(sub-block, head) mean scale
struct SealKvPointers {
    uint8_t* k_cache = nullptr;
    uint8_t* v_cache = nullptr;
    __half* k_scale = nullptr;
    __half* v_scale = nullptr;
    uint8_t* k_mu = nullptr;
    uint8_t* v_mu = nullptr;
    __half* k_mu_scale = nullptr;
    __half* v_mu_scale = nullptr;

    bool active() const { return k_cache != nullptr; }
};

// Prep Q, R (clip + global log-scaling) and quantize K, V into SealKV INT4+BMS paged cache.
// For aligned 16-token sub-blocks (when d_pos == nullptr), seals block mean mu + INT4 residuals;
// lead/tail/single-token steps write unsealed INT4 (zeroing mu at sub-block boundaries).
void launch_attn_prep_sealkv(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, __nv_bfloat16* R,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    const SealKvPointers& kv,
    int start_pos, const int32_t* d_pos, int T,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    const int32_t* block_table, int qrgs_stride, cudaStream_t stream);

// Batched/ragged prep (each token t in [0..B-1] has d_slots[t] and d_pos[t]).
void launch_attn_prep_sealkv_batched(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, __nv_bfloat16* R,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    const SealKvPointers& kv,
    const int32_t* d_slots, const int32_t* d_pos, int B,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    const int32_t* block_tables, int max_blocks_per_seq, cudaStream_t stream);

// Batch-verify prep (B sequences x L tokens each, base pos in d_pos[b]).
void launch_attn_prep_sealkv_batch_verify(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, __nv_bfloat16* R,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    const SealKvPointers& kv,
    const int32_t* d_slots, const int32_t* d_pos, int B, int L,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    const int32_t* block_tables, int max_blocks_per_seq, cudaStream_t stream);

// Single-sequence global attention over SealKV INT4+BMS (T=1..8 split-K decode/verify; T>8 tiled prefill).
void launch_attention_sealkv(
    const __nv_bfloat16* Q, const SealKvPointers& kv,
    const __nv_bfloat16* rel_logits, const __nv_bfloat16* gate, const __nv_bfloat16* sinks,
    __nv_bfloat16* out, float* split_scratch,
    int start_pos, const int32_t* d_pos, int T,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* block_table, int qrgs_stride, cudaStream_t stream);

// Batched/ragged global attention over SealKV INT4+BMS.
void launch_attention_sealkv_batched(
    const __nv_bfloat16* Q, const SealKvPointers& kv,
    const __nv_bfloat16* rel_logits, const __nv_bfloat16* gate, const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    const int32_t* d_slots, const int32_t* d_pos, int B,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* block_tables, int max_blocks_per_seq, cudaStream_t stream);

// Batch-verify global attention over SealKV INT4+BMS (B sequences x L tokens each).
void launch_attention_sealkv_batch_verify(
    const __nv_bfloat16* Q, const SealKvPointers& kv,
    const __nv_bfloat16* rel_logits, const __nv_bfloat16* gate, const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    const int32_t* d_slots, const int32_t* d_pos, int B, int L,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* block_tables, int max_blocks_per_seq, cudaStream_t stream);

} // namespace ink
