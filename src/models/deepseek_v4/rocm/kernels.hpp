#pragma once
// DeepSeek-V4-Flash-0731 Precision-First ROCm/HIP Kernels Interface.
//
// Native datatypes preserved with zero silent precision downgrades:
//   - BF16: embeddings, norms, compressor, lm_head, activations
//   - FP8 E4M3 + F8_E8M0: block-128 dense attention & shared expert weights
//   - MXFP4 (I8 packed E2M1 + F8_E8M0 per-32 K): routed MoE experts
//   - FP32: accumulation, mHC Sinkhorn-Knopp (20 iters), Softplus, RoPE, Hadamard
#include "models/deepseek_v4/config.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {

#if defined(__HIPCC__)
// ============================================================================
// 1. Device Math Helpers (In-Register / Arithmetic, Zero Global Memory LUT)
// ============================================================================

// OCP float8_e8m0fnu: pure unsigned power-of-2 exponent with bias 127.
// 0xFF -> NaN, 0 -> 2^-127 (5.877471754111438e-39f), senão ldexpf(1.0f, s - 127).
__device__ __forceinline__ float dsv4_e8m0_to_f32(uint8_t s) {
    if (s == 0xFFu) return __uint_as_float(0x7fc00000u); // quiet NaN
    if (s == 0u) return 5.877471754111438e-39f;          // 2^-127
    return __uint_as_float((uint32_t)s << 23);
}

// OCP float8_e4m3fn: S=1, E=4, M=3, bias=7, no Inf, 0x7F/0xFF = NaN.
// Conversão branchless idêntica a dsv4_math::fp8_e4m3_to_f32_compute.
__device__ __forceinline__ float dsv4_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t man  = b & 0x7u;
    if (exp == 0xFu && man == 0x7u) return __uint_as_float(0x7fc00000u);
    float val;
    if (exp == 0u) {
        val = (float)man * 0.001953125f; // man * 2^-9
    } else {
        uint32_t f_bits = ((exp + 120u) << 23) | (man << 20);
        val = __uint_as_float(f_bits);
    }
    return sign ? -val : val;
}

// OCP float4_e2m1fn: {0, 0.5, 1, 1.5, 2, 3, 4, 6} com bit de sinal nib & 8.
__device__ __forceinline__ float dsv4_e2m1_to_f32(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag  = nib & 7u;
    uint32_t e    = mag >> 1;
    uint32_t m    = mag & 1u;
    uint32_t bits = (e == 0u) ? (m ? 0x3F000000u : 0u)
                              : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ float dsv4_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dsv4_silu_f32(float x) {
    return x * dsv4_sigmoid_f32(x);
}

__device__ __forceinline__ float dsv4_softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}
#endif // __HIPCC__

// ============================================================================
// 2. Embedding Lookup & Hyper-Connections (mHC) Expansion
// ============================================================================
void dsv4_embed_hc_expand(
    const __hip_bfloat16* d_embed,
    int32_t token_id,
    __hip_bfloat16* d_h,
    int hc_mult, int D,
    hipStream_t stream);

// ============================================================================
// 3. RMSNorm BF16 (Suporta w == nullptr para unit RMSNorm e w != nullptr)
// ============================================================================
void dsv4_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const float* w,
    __hip_bfloat16* out,
    int n_rows, int D, float eps,
    hipStream_t stream);

void dsv4_rmsnorm_f32_to_bf16(
    const float* x_f32,
    const float* w,
    __hip_bfloat16* out_bf16,
    int n_rows, int D, float eps,
    hipStream_t stream);

void dsv4_rmsnorm_rope_f32_to_bf16(
    const float* x_f32,
    const float* w,
    const float* d_cos,
    const float* d_sin,
    __hip_bfloat16* out_bf16,
    int n_rows, int D, int rope_dim, int pos, float eps,
    hipStream_t stream);

// ============================================================================
// 4. mHC Pre-Projection and 20-Iteration Sinkhorn-Knopp
// ============================================================================
void dsv4_hc_pre_and_sinkhorn(
    const __hip_bfloat16* d_h,
    const float* d_hc_fn,
    const float* d_hc_scale,
    const float* d_hc_base,
    __hip_bfloat16* d_x_sub,
    float* d_post,
    float* d_comb,
    float* d_mixes_scratch,
    int hc_mult, int D,
    int sinkhorn_iters, float norm_eps, float hc_eps,
    hipStream_t stream);

// ============================================================================
// 5. mHC Post Combination: y[j, d] = post[j]*x[d] + sum_i comb[i*hc + j]*res[i, d]
// ============================================================================
void dsv4_hc_post(
    const __hip_bfloat16* d_sub_out,
    const __hip_bfloat16* d_residual,
    const float* d_post,
    const float* d_comb,
    __hip_bfloat16* d_h_out,
    int hc_mult, int D,
    hipStream_t stream);

// ============================================================================
// 6. mHC Head Final Reduction (hc_mult -> 1)
// ============================================================================
void dsv4_hc_head(
    const __hip_bfloat16* d_h,
    const float* d_hc_fn,
    const float* d_hc_scale,
    const float* d_hc_base,
    __hip_bfloat16* d_out,
    float* d_mixes_scratch,
    int hc_mult, int D,
    float norm_eps, float hc_eps,
    hipStream_t stream);

// ============================================================================
// 7. RoPE Interleaved Inplace
// ============================================================================
void dsv4_rope_inplace(
    __hip_bfloat16* d_vecs,
    const float* d_cos,
    const float* d_sin,
    int n_vecs, int vec_dim, int rope_dim,
    int pos, bool inverse,
    hipStream_t stream);

// ============================================================================
// 8. Cooperative Fast Walsh-Hadamard Transform Inplace
// ============================================================================
void dsv4_walsh_hadamard_inplace(
    __hip_bfloat16* d_vecs,
    int n_vecs, int d,
    hipStream_t stream);

// ============================================================================
// 9. FP8 Block-128 GEMV (E4M3 weight + E8M0 scale)
// ============================================================================
void dsv4_fp8_block128_gemv(
    const __hip_bfloat16* x,
    const uint8_t* w_fp8,
    const uint8_t* sc_e8m0,
    __hip_bfloat16* y,
    int N, int K, int blk_m, int blk_k,
    hipStream_t stream);

void dsv4_fp8_block128_gemv_f32out(
    const __hip_bfloat16* x,
    const uint8_t* w_fp8,
    const uint8_t* sc_e8m0,
    float* y_f32,
    int N, int K, int blk_m, int blk_k,
    hipStream_t stream);

// ============================================================================
// 10. FP8 Block-128 Grouped GEMV (wo_a)
// ============================================================================
void dsv4_fp8_block128_grouped_gemv(
    const __hip_bfloat16* x,
    const uint8_t* w_fp8,
    const uint8_t* sc_e8m0,
    __hip_bfloat16* y,
    int o_groups, int o_lora_rank, int group_in_dim,
    int blk_m, int blk_k,
    hipStream_t stream);

// ============================================================================
// 11. BF16 GEMV with FP32 and BF16 Output
// ============================================================================
void dsv4_bf16_gemv_f32out(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w_bf16,
    float* y_f32,
    int N, int K,
    hipStream_t stream);

void dsv4_bf16_gemv_bf16out(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w_bf16,
    __hip_bfloat16* y_bf16,
    int N, int K,
    hipStream_t stream);

// ============================================================================
// 12. MXFP4 Routed Expert SwiGLU + Down Projection Accumulator
// ============================================================================
void dsv4_mxfp4_expert_swiglu_down_accum(
    const __hip_bfloat16* x,
    const uint8_t* expert_blob,
    const DeepSeekV4ExpertLayout& layout,
    float route_weight,
    float swiglu_limit,
    __hip_bfloat16* d_inter_scratch,
    float* d_accum_f32,
    hipStream_t stream);

// ============================================================================
// 13. FP8 Shared Expert SwiGLU + Down Projection Accumulator
// ============================================================================
void dsv4_fp8_shared_expert_swiglu_down_accum(
    const __hip_bfloat16* x,
    const uint8_t* w1, const uint8_t* s1,
    const uint8_t* w3, const uint8_t* s3,
    const uint8_t* w2, const uint8_t* s2,
    int D, int I, int blk_m, int blk_k,
    float swiglu_limit,
    __hip_bfloat16* d_inter_scratch,
    float* d_accum_f32,
    hipStream_t stream);

// ============================================================================
// 14. Compressor Step (Window Pooling, RMSNorm, RoPE, Optional Hadamard)
// ============================================================================
void dsv4_compressor_step(
    const __hip_bfloat16* d_x_norm,
    const __hip_bfloat16* d_wkv,
    const __hip_bfloat16* d_wgate,
    const float* d_ape,
    const float* d_norm_w,
    const float* d_cos,
    const float* d_sin,
    float* d_kv_state,
    float* d_score_state,
    __hip_bfloat16* d_kv_cache_dst,
    int pos, int ratio, int head_dim, int rope_head_dim,
    int D, bool overlap, bool rotate, float norm_eps,
    hipStream_t stream);

// ============================================================================
// 15. Indexer Scoring and Deterministic Top-k Selection
// ============================================================================
void dsv4_indexer_score_topk(
    const __hip_bfloat16* d_q,
    const __hip_bfloat16* d_kv_cache,
    const float* d_weights,
    float* d_scores_scratch,
    int32_t* d_topk_idxs_out,
    int n_heads, int head_dim, int n_comp, int topk, int kv_index_offset,
    hipStream_t stream);

// ============================================================================
// 16. Sparse MLA Attention with Sink and Inverse RoPE
// ============================================================================
void dsv4_sparse_mla_attn_sink(
    const __hip_bfloat16* d_q,
    const __hip_bfloat16* d_kv_cache,
    const int32_t* d_topk_idxs,
    const float* d_attn_sink,
    const float* d_cos,
    const float* d_sin,
    __hip_bfloat16* d_out,
    int H, int HD, int RD, int n_attend, int pos,
    hipStream_t stream);

// ============================================================================
// 17. Router SqrtSoftplus and Deterministic Top-k Dispatch
// ============================================================================
void dsv4_router_sqrtsoftplus_topk(
    const float* d_logits,
    const float* d_bias,
    const int32_t* d_tid2eid,
    int32_t token_id,
    int32_t* d_eids,
    float* d_ewts,
    int n_experts, int topk,
    float routed_scaling_factor,
    bool norm_topk_prob,
    hipStream_t stream);

// ============================================================================
// 18. Precision Conversion & Zero Utilities
// ============================================================================
void dsv4_f32_to_bf16(const float* src, __hip_bfloat16* dst, int n, hipStream_t stream);
void dsv4_zero_f32(float* dst, int n, hipStream_t stream);
void dsv4_add_vec_f32(float* dst, const float* src, int n, hipStream_t stream);

} // namespace ink
