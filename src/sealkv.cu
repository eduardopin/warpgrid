#include "sealkv.cuh"
#include <cmath>
#include <algorithm>

namespace ink {

namespace {

__device__ __forceinline__ float skv_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float skv_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int skv_quant4(float val, float sc) {
    if (sc <= 0.0f) return 8;
    int q = __float2int_rn(val / sc) + 8;
    return max(0, min(15, q));
}

// ============================================================================
// 1. Q & R preparation (exact match with attn_prep_fused_kernel global path)
// ============================================================================

__global__ void sealkv_prep_qr_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
    int start_pos, const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_pos_per_tok, // non-null for batched/ragged/verify
    int B_or_T, int L_verify,                  // L_verify == 0 for single/batched, >0 for batch-verify
    int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha,
    int qrgs_stride)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 4 + wid;
    int t = blockIdx.y;
    int total_T = (L_verify > 0) ? (B_or_T * L_verify) : B_or_T;
    if (h >= n_heads || t >= total_T) return;

    int pos;
    if (L_verify > 0) {
        int b = t / L_verify;
        int l = t % L_verify;
        pos = d_pos_per_tok[b] + l;
    } else if (d_pos_per_tok != nullptr) {
        pos = d_pos_per_tok[t];
    } else {
        pos = (d_pos ? *d_pos : start_pos) + t;
    }

    float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
    float tau = 1.0f + log_alpha * logf(ratio);

    int64_t q_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * head_dim;
    int64_t r_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * d_rel;

    __nv_bfloat16* q_ptr = Q + (int64_t)t * q_row_stride + (int64_t)h * head_dim;
    const __nv_bfloat16* qs_ptr = q_scale + (int64_t)h * head_dim;
    int d4 = lane * 4;
    uint2 q_u2 = *reinterpret_cast<const uint2*>(q_ptr + d4);
    uint2 qs_u2 = *reinterpret_cast<const uint2*>(qs_ptr + d4);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q_u2);
    const __nv_bfloat162* qsp = reinterpret_cast<const __nv_bfloat162*>(&qs_u2);
    float2 q0 = __bfloat1622float2(qp[0]);
    float2 q1 = __bfloat1622float2(qp[1]);
    float2 s0 = __bfloat1622float2(qsp[0]);
    float2 s1 = __bfloat1622float2(qsp[1]);
    q0.x *= s0.x; q0.y *= s0.y;
    q1.x *= s1.x; q1.y *= s1.y;
    float sum_sq = skv_warp_sum(q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y);
    float norm = sqrtf(__shfl_sync(0xffffffffu, sum_sq, 0));
    float scale = fminf(1.0f, qk_clip / (norm + 1e-6f)) * tau;
    uint2 qo_u2;
    __nv_bfloat162* qop = reinterpret_cast<__nv_bfloat162*>(&qo_u2);
    qop[0] = __floats2bfloat162_rn(q0.x * scale, q0.y * scale);
    qop[1] = __floats2bfloat162_rn(q1.x * scale, q1.y * scale);
    *reinterpret_cast<uint2*>(q_ptr + d4) = qo_u2;

    __nv_bfloat16* r_ptr = R + (int64_t)t * r_row_stride + (int64_t)h * d_rel;
    const __nv_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float rv = (lane < d_rel) ? (__bfloat162float(r_ptr[lane]) * __bfloat162float(rs_ptr[lane])) : 0.0f;
    float r_sq = skv_warp_sum(rv * rv);
    float r_norm = sqrtf(__shfl_sync(0xffffffffu, r_sq, 0));
    float r_sc = fminf(1.0f, rel_clip / (r_norm + 1e-6f)) * tau;
    if (lane < d_rel) {
        r_ptr[lane] = __float2bfloat16(rv * r_sc);
    }
}

// ============================================================================
// 2. SealKV INT4+BMS 16-token Sub-block Sealing Kernel (matches Metal verbatim)
// ============================================================================

__global__ void attn_prep_kv_int4_seal16_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    uint8_t* __restrict__ k_cache_int4,
    uint8_t* __restrict__ v_cache_int4,
    __half* __restrict__ k_scale_int4,
    __half* __restrict__ v_scale_int4,
    uint8_t* __restrict__ k_mu_int4,
    uint8_t* __restrict__ v_mu_int4,
    __half* __restrict__ k_mu_scale,
    __half* __restrict__ v_mu_scale,
    int start_pos, int first_sb_tok, int num_sb,
    int n_kv_heads, float qk_clip, float eps,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int sb = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_kv_heads || sb >= num_sb || tid >= 128) return;

    int t0 = first_sb_tok + sb * 16;
    int pos0 = start_pos + t0;
    int64_t phys_blk = (int64_t)block_table[pos0 >> 6];
    int sub_in_blk = (pos0 >> 4) & 3;
    int64_t phys_sb = phys_blk * 4 + (int64_t)sub_in_blk;
    int64_t phys_tok0 = phys_blk * 64 + (int64_t)(pos0 & 63);

    int wid = tid >> 5;
    int lane = tid & 31;
    __shared__ float red_k[4];
    __shared__ float red_v[4];
    __shared__ uint8_t pack_k[128];
    __shared__ uint8_t pack_v[128];

    float k16[16];
    float v16[16];
    float sum_k = 0.0f;
    float sum_v = 0.0f;

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int64_t in_off = ((int64_t)(t0 + j) * n_kv_heads + h) * 128 + tid;
        float kv = __bfloat162float(K_in[in_off]);
        float vv = __bfloat162float(V_in[in_off]);

        float ks_part = skv_warp_sum(kv * kv);
        float vs_part = skv_warp_sum(vv * vv);
        if (lane == 0) {
            red_k[wid] = ks_part;
            red_v[wid] = vs_part;
        }
        __syncthreads();
        float k_sq = red_k[0] + red_k[1] + red_k[2] + red_k[3];
        float v_sq = red_v[0] + red_v[1] + red_v[2] + red_v[3];
        __syncthreads();

        float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
        float v_rstd = rsqrtf(v_sq * (1.0f / 128.0f) + eps);
        kv *= k_sc;
        vv *= v_rstd;
        k16[j] = kv;
        v16[j] = vv;
        sum_k += kv;
        sum_v += vv;
    }

    float mu_k = sum_k * 0.0625f;
    float mu_v = sum_v * 0.0625f;

    float mk_part = skv_warp_max(fabsf(mu_k));
    float mv_part = skv_warp_max(fabsf(mu_v));
    if (lane == 0) {
        red_k[wid] = mk_part;
        red_v[wid] = mv_part;
    }
    __syncthreads();
    float amax_mk = fmaxf(fmaxf(red_k[0], red_k[1]), fmaxf(red_k[2], red_k[3]));
    float amax_mv = fmaxf(fmaxf(red_v[0], red_v[1]), fmaxf(red_v[2], red_v[3]));
    __half sc_mk_h = (amax_mk > 1e-8f) ? __float2half(amax_mk / 7.0f) : __float2half(0.0f);
    __half sc_mv_h = (amax_mv > 1e-8f) ? __float2half(amax_mv / 7.0f) : __float2half(0.0f);
    float sc_mk = __half2float(sc_mk_h);
    float sc_mv = __half2float(sc_mv_h);
    int q_mk = skv_quant4(mu_k, sc_mk);
    int q_mv = skv_quant4(mu_v, sc_mv);
    float mu_hat_k = (float)(q_mk - 8) * sc_mk;
    float mu_hat_v = (float)(q_mv - 8) * sc_mv;

    pack_k[tid] = (uint8_t)q_mk;
    pack_v[tid] = (uint8_t)q_mv;
    __syncthreads();

    int64_t mu_idx = phys_sb * n_kv_heads + h;
    if (tid == 0) {
        k_mu_scale[mu_idx] = sc_mk_h;
        v_mu_scale[mu_idx] = sc_mv_h;
    }
    if (tid < 64) {
        k_mu_int4[mu_idx * 64 + tid] = (uint8_t)(pack_k[tid * 2] | (pack_k[tid * 2 + 1] << 4));
        v_mu_int4[mu_idx * 64 + tid] = (uint8_t)(pack_v[tid * 2] | (pack_v[tid * 2 + 1] << 4));
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float ek = k16[j] - mu_hat_k;
        float ev = v16[j] - mu_hat_v;

        float ek_part = skv_warp_max(fabsf(ek));
        float ev_part = skv_warp_max(fabsf(ev));
        if (lane == 0) {
            red_k[wid] = ek_part;
            red_v[wid] = ev_part;
        }
        __syncthreads();
        float amax_ek = fmaxf(fmaxf(red_k[0], red_k[1]), fmaxf(red_k[2], red_k[3]));
        float amax_ev = fmaxf(fmaxf(red_v[0], red_v[1]), fmaxf(red_v[2], red_v[3]));
        __half sc_ek_h = (amax_ek > 1e-8f) ? __float2half(amax_ek / 7.0f) : __float2half(0.0f);
        __half sc_ev_h = (amax_ev > 1e-8f) ? __float2half(amax_ev / 7.0f) : __float2half(0.0f);
        float sc_ek = __half2float(sc_ek_h);
        float sc_ev = __half2float(sc_ev_h);
        pack_k[tid] = (uint8_t)skv_quant4(ek, sc_ek);
        pack_v[tid] = (uint8_t)skv_quant4(ev, sc_ev);
        __syncthreads();

        int64_t tok_idx = (phys_tok0 + j) * n_kv_heads + h;
        if (tid == 0) {
            k_scale_int4[tok_idx] = sc_ek_h;
            v_scale_int4[tok_idx] = sc_ev_h;
        }
        if (tid < 64) {
            k_cache_int4[tok_idx * 64 + tid] = (uint8_t)(pack_k[tid * 2] | (pack_k[tid * 2 + 1] << 4));
            v_cache_int4[tok_idx * 64 + tid] = (uint8_t)(pack_v[tid * 2] | (pack_v[tid * 2 + 1] << 4));
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. SealKV Per-Token Unsealed INT4 Kernel (single, batched, ragged, verify)
// ============================================================================

__global__ void attn_prep_kv_int4_tok_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    uint8_t* __restrict__ k_cache_int4,
    uint8_t* __restrict__ v_cache_int4,
    __half* __restrict__ k_scale_int4,
    __half* __restrict__ v_scale_int4,
    uint8_t* __restrict__ k_mu_int4,
    uint8_t* __restrict__ v_mu_int4,
    __half* __restrict__ k_mu_scale,
    __half* __restrict__ v_mu_scale,
    int start_pos, const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_pos_per_tok,
    int B_or_T, int L_verify,
    int n_kv_heads, float qk_clip, float eps,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    int total_T = (L_verify > 0) ? (B_or_T * L_verify) : B_or_T;
    if (h >= n_kv_heads || t >= total_T) return;

    int pos;
    const int32_t* bt;
    if (L_verify > 0) {
        int b = t / L_verify;
        int l = t % L_verify;
        pos = d_pos_per_tok[b] + l;
        bt = block_tables + (int64_t)d_slots[b] * max_blocks_per_seq;
    } else if (d_pos_per_tok != nullptr) {
        pos = d_pos_per_tok[t];
        bt = block_tables + (int64_t)d_slots[t] * max_blocks_per_seq;
    } else {
        pos = (d_pos ? *d_pos : start_pos) + t;
        bt = block_tables;
    }

    int64_t phys_blk = (int64_t)bt[pos >> 6];
    int64_t phys_tok = phys_blk * 64 + (int64_t)(pos & 63);
    int64_t phys_sb = phys_blk * 4 + (int64_t)((pos >> 4) & 3);
    int64_t mu_idx = phys_sb * n_kv_heads + h;

    if ((pos & 15) == 0) {
        if (lane == 0) {
            k_mu_scale[mu_idx] = __float2half(0.0f);
            v_mu_scale[mu_idx] = __float2half(0.0f);
        }
        k_mu_int4[mu_idx * 64 + lane] = 0x88u;
        k_mu_int4[mu_idx * 64 + lane + 32] = 0x88u;
        v_mu_int4[mu_idx * 64 + lane] = 0x88u;
        v_mu_int4[mu_idx * 64 + lane + 32] = 0x88u;
    }

    const __nv_bfloat16* kin = K_in + ((int64_t)t * n_kv_heads + h) * 128;
    const __nv_bfloat16* vin = V_in + ((int64_t)t * n_kv_heads + h) * 128;
    int d4 = lane * 4;
    uint2 k_u2 = *reinterpret_cast<const uint2*>(kin + d4);
    uint2 v_u2 = *reinterpret_cast<const uint2*>(vin + d4);
    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k_u2);
    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v_u2);
    float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
    float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);

    float k_sq = __shfl_sync(0xffffffffu, skv_warp_sum(k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y), 0);
    float v_sq = __shfl_sync(0xffffffffu, skv_warp_sum(v0.x * v0.x + v0.y * v0.y + v1.x * v1.x + v1.y * v1.y), 0);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq * (1.0f / 128.0f) + eps);
    k0.x *= k_sc; k0.y *= k_sc; k1.x *= k_sc; k1.y *= k_sc;
    v0.x *= v_rstd; v0.y *= v_rstd; v1.x *= v_rstd; v1.y *= v_rstd;

    float km = fmaxf(fmaxf(fabsf(k0.x), fabsf(k0.y)), fmaxf(fabsf(k1.x), fabsf(k1.y)));
    float vm = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
    float k_amax = __shfl_sync(0xffffffffu, skv_warp_max(km), 0);
    float v_amax = __shfl_sync(0xffffffffu, skv_warp_max(vm), 0);
    __half ks_h = (k_amax > 1e-8f) ? __float2half(k_amax / 7.0f) : __float2half(0.0f);
    __half vs_h = (v_amax > 1e-8f) ? __float2half(v_amax / 7.0f) : __float2half(0.0f);
    float ks = __half2float(ks_h);
    float vs = __half2float(vs_h);

    int64_t tok_idx = phys_tok * n_kv_heads + h;
    if (lane == 0) {
        k_scale_int4[tok_idx] = ks_h;
        v_scale_int4[tok_idx] = vs_h;
    }
    int qk0 = skv_quant4(k0.x, ks), qk1 = skv_quant4(k0.y, ks);
    int qk2 = skv_quant4(k1.x, ks), qk3 = skv_quant4(k1.y, ks);
    int qv0 = skv_quant4(v0.x, vs), qv1 = skv_quant4(v0.y, vs);
    int qv2 = skv_quant4(v1.x, vs), qv3 = skv_quant4(v1.y, vs);

    k_cache_int4[tok_idx * 64 + lane * 2]     = (uint8_t)(qk0 | (qk1 << 4));
    k_cache_int4[tok_idx * 64 + lane * 2 + 1] = (uint8_t)(qk2 | (qk3 << 4));
    v_cache_int4[tok_idx * 64 + lane * 2]     = (uint8_t)(qv0 | (qv1 << 4));
    v_cache_int4[tok_idx * 64 + lane * 2 + 1] = (uint8_t)(qv2 | (qv3 << 4));
}

// ============================================================================
// 4. SealKV INT4+BMS Tiled Prefill Attention (8 query tokens x 16-tok KV tile)
//    Shares dequantized KV tile across all 8 tokens x GQA heads in shared mem!
// ============================================================================

__global__ void attention_int4_bms_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_i4,
    const uint8_t* __restrict__ v_cache_i4,
    const __half* __restrict__ k_scale_i4,
    const __half* __restrict__ v_scale_i4,
    const uint8_t* __restrict__ k_mu_i4,
    const uint8_t* __restrict__ v_mu_i4,
    const __half* __restrict__ k_mu_sc,
    const __half* __restrict__ v_mu_sc,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table, int qrgs_stride)
{
    int kv_h = blockIdx.x;
    int t_base = blockIdx.y * 8;
    if (kv_h >= n_kv_heads || t_base >= T) return;
    // Graph-captured callers pass the base position on device; honour it here too
    // (T > 8 verify, or T <= 8 without split scratch, both land on this kernel).
    if (d_pos != nullptr) start_pos = *d_pos;

    int gqa = n_heads / n_kv_heads;
    if (gqa <= 0 || gqa > 4) return;

    int tid = threadIdx.x; // 256 threads = 8 warps
    int wid = tid >> 5;
    int lane = tid & 31;
    int t = t_base + wid;
    bool active = (t < T);
    int q_pos = start_pos + t;
    int k_end_max = start_pos + min(T, t_base + 8);

    int64_t q_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * 128;
    int64_t g_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * 128;
    int64_t s_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads;

    float qv[4][4];
    float acc[4][4];
    float m_val[4];
    float l_val[4];
    const __nv_bfloat16* r_ptr[4];
    const float inv_sqrt_d = rsqrtf(128.0f);

    if (active) {
        for (int g = 0; g < gqa; ++g) {
            int h = kv_h * gqa + g;
            const __nv_bfloat16* q_ptr = Q + (int64_t)t * q_row_stride + (int64_t)h * 128;
            qv[g][0] = __bfloat162float(q_ptr[lane]);
            qv[g][1] = __bfloat162float(q_ptr[lane + 32]);
            qv[g][2] = __bfloat162float(q_ptr[lane + 64]);
            qv[g][3] = __bfloat162float(q_ptr[lane + 96]);
            acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
            m_val[g] = __bfloat162float(sinks[(int64_t)t * s_row_stride + h]);
            l_val[g] = 1.0f;
            r_ptr[g] = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
        }
    }

    __shared__ __half k_tg[16][128];
    __shared__ __half v_tg[16][128];

    int r = tid >> 4;       // 0..15 (row in 16-token KV tile)
    int c0 = (tid & 15) * 8; // 0, 8, ..., 120 (8 head_dim elements = 4 packed bytes)

    for (int kp0 = 0; kp0 < k_end_max; kp0 += 16) {
        int tile_len = min(16, k_end_max - kp0);
        if (r < tile_len) {
            int kp = kp0 + r;
            int64_t phys_blk = (int64_t)block_table[kp >> 6];
            int64_t phys_tok = phys_blk * 64 + (int64_t)(kp & 63);
            int64_t phys_sb = phys_blk * 4 + (int64_t)((kp >> 4) & 3);
            int64_t tok_idx = phys_tok * n_kv_heads + kv_h;
            int64_t mu_idx = phys_sb * n_kv_heads + kv_h;
            float ks = __half2float(k_scale_i4[tok_idx]);
            float vs = __half2float(v_scale_i4[tok_idx]);
            float mks = __half2float(k_mu_sc[mu_idx]);
            float mvs = __half2float(v_mu_sc[mu_idx]);
            uint32_t pk4 = *reinterpret_cast<const uint32_t*>(k_cache_i4 + tok_idx * 64 + (c0 >> 1));
            uint32_t pv4 = *reinterpret_cast<const uint32_t*>(v_cache_i4 + tok_idx * 64 + (c0 >> 1));
            uint32_t mk4 = *reinterpret_cast<const uint32_t*>(k_mu_i4 + mu_idx * 64 + (c0 >> 1));
            uint32_t mv4 = *reinterpret_cast<const uint32_t*>(v_mu_i4 + mu_idx * 64 + (c0 >> 1));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t pk = (pk4 >> (i * 8)) & 0xFFu;
                uint32_t pv = (pv4 >> (i * 8)) & 0xFFu;
                uint32_t mk = (mk4 >> (i * 8)) & 0xFFu;
                uint32_t mv = (mv4 >> (i * 8)) & 0xFFu;
                k_tg[r][c0 + i * 2 + 0] = __float2half(fmaf((float)((int)(pk & 0xFu) - 8), ks, (float)((int)(mk & 0xFu) - 8) * mks));
                k_tg[r][c0 + i * 2 + 1] = __float2half(fmaf((float)((int)(pk >> 4) - 8),   ks, (float)((int)(mk >> 4) - 8)   * mks));
                v_tg[r][c0 + i * 2 + 0] = __float2half(fmaf((float)((int)(pv & 0xFu) - 8), vs, (float)((int)(mv & 0xFu) - 8) * mvs));
                v_tg[r][c0 + i * 2 + 1] = __float2half(fmaf((float)((int)(pv >> 4) - 8),   vs, (float)((int)(mv >> 4) - 8)   * mvs));
            }
        }
        __syncthreads();

        if (active) {
            for (int j = 0; j < tile_len; ++j) {
                int kp = kp0 + j;
                if (kp > q_pos) break;
                float k0 = __half2float(k_tg[j][lane]);
                float k1 = __half2float(k_tg[j][lane + 32]);
                float k2 = __half2float(k_tg[j][lane + 64]);
                float k3 = __half2float(k_tg[j][lane + 96]);
                float v0 = __half2float(v_tg[j][lane]);
                float v1 = __half2float(v_tg[j][lane + 32]);
                float v2 = __half2float(v_tg[j][lane + 64]);
                float v3 = __half2float(v_tg[j][lane + 96]);
                int dist = q_pos - kp;
                for (int g = 0; g < gqa; ++g) {
                    float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1, fmaf(qv[g][2], k2, qv[g][3] * k3)));
                    dot = __shfl_sync(0xffffffffu, skv_warp_sum(dot), 0) * inv_sqrt_d;
                    if (dist < rel_extent) dot += __bfloat162float(r_ptr[g][dist]);
                    float m_new = fmaxf(m_val[g], dot);
                    float alpha = expf(m_val[g] - m_new);
                    float pr = expf(dot - m_new);
                    l_val[g] = l_val[g] * alpha + pr;
                    acc[g][0] = acc[g][0] * alpha + pr * v0;
                    acc[g][1] = acc[g][1] * alpha + pr * v1;
                    acc[g][2] = acc[g][2] * alpha + pr * v2;
                    acc[g][3] = acc[g][3] * alpha + pr * v3;
                    m_val[g] = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        for (int g = 0; g < gqa; ++g) {
            int h = kv_h * gqa + g;
            float inv_l = 1.0f / l_val[g];
            const __nv_bfloat16* gp = gate + (int64_t)t * g_row_stride + (int64_t)h * 128;
            __nv_bfloat16* op = out + ((int64_t)t * n_heads + h) * 128;
            op[lane]      = __float2bfloat16(acc[g][0] * inv_l / (1.0f + expf(-__bfloat162float(gp[lane]))));
            op[lane + 32] = __float2bfloat16(acc[g][1] * inv_l / (1.0f + expf(-__bfloat162float(gp[lane + 32]))));
            op[lane + 64] = __float2bfloat16(acc[g][2] * inv_l / (1.0f + expf(-__bfloat162float(gp[lane + 64]))));
            op[lane + 96] = __float2bfloat16(acc[g][3] * inv_l / (1.0f + expf(-__bfloat162float(gp[lane + 96]))));
        }
    }
}

// ============================================================================
// 5. SealKV INT4+BMS Split-K FlashDecoding for T=1..8 (GQA-shared KV loads!)
//    Reads each INT4 KV cache entry ONCE across all `gqa` query heads!
// ============================================================================

__global__ void attention_int4_bms_splitk_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_i4,
    const uint8_t* __restrict__ v_cache_i4,
    const __half* __restrict__ k_scale_i4,
    const __half* __restrict__ v_scale_i4,
    const uint8_t* __restrict__ k_mu_i4,
    const uint8_t* __restrict__ v_mu_i4,
    const __half* __restrict__ k_mu_sc,
    const __half* __restrict__ v_mu_sc,
    const __nv_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch, // [T, n_heads, num_splits, 130] (acc[0..127], m, l)
    int start_pos, const int32_t* __restrict__ d_pos, int T, int num_splits,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table, int qrgs_stride)
{
    int kv_h = blockIdx.x;
    int sp = blockIdx.y;
    if (kv_h >= n_kv_heads || sp >= num_splits) return;
    int gqa = n_heads / n_kv_heads;
    if (gqa <= 0 || gqa > 4 || T <= 0 || T > 8) return;

    int tid = threadIdx.x; // 256 threads = 8 warps (1 warp per token t in [0..T-1])
    int wid = tid >> 5;
    int lane = tid & 31;

    int base_pos = d_pos ? *d_pos : start_pos;
    int k_end_max = base_pos + T;
    int chunk = (k_end_max + num_splits - 1) / num_splits;
    int ks_pos = sp * chunk;
    int ke_pos = min(k_end_max, ks_pos + chunk);

    if (ks_pos >= ke_pos) {
        if (wid < T) {
            for (int g = 0; g < gqa; ++g) {
                int h = kv_h * gqa + g;
                int64_t slot = ((int64_t)wid * n_heads + h) * num_splits + sp;
                float* dst = split_scratch + slot * 130;
                dst[lane] = 0.0f; dst[lane + 32] = 0.0f; dst[lane + 64] = 0.0f; dst[lane + 96] = 0.0f;
                if (lane == 0) { dst[128] = -1e30f; dst[129] = 0.0f; }
            }
        }
        return;
    }

    int64_t q_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * 128;
    float qv[4][4], acc[4][4], m_val[4], l_val[4];
    const __nv_bfloat16* r_ptr[4];
    const float inv_sqrt_d = rsqrtf(128.0f);

    if (wid < T) {
        for (int g = 0; g < gqa; ++g) {
            int h = kv_h * gqa + g;
            const __nv_bfloat16* q_ptr = Q + (int64_t)wid * q_row_stride + (int64_t)h * 128;
            qv[g][0] = __bfloat162float(q_ptr[lane]);
            qv[g][1] = __bfloat162float(q_ptr[lane + 32]);
            qv[g][2] = __bfloat162float(q_ptr[lane + 64]);
            qv[g][3] = __bfloat162float(q_ptr[lane + 96]);
            acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
            m_val[g] = -1e30f;
            l_val[g] = 0.0f;
            r_ptr[g] = rel_logits + ((int64_t)wid * n_heads + h) * rel_extent;
        }
    }

    __shared__ __half k_tg[16][128];
    __shared__ __half v_tg[16][128];

    int r = tid >> 4;
    int c0 = (tid & 15) * 8;
    int q_pos = base_pos + wid;

    for (int kp0 = ks_pos; kp0 < ke_pos; kp0 += 16) {
        int tile_len = min(16, ke_pos - kp0);
        if (r < tile_len) {
            int kp = kp0 + r;
            int64_t phys_blk = (int64_t)block_table[kp >> 6];
            int64_t phys_tok = phys_blk * 64 + (int64_t)(kp & 63);
            int64_t phys_sb = phys_blk * 4 + (int64_t)((kp >> 4) & 3);
            int64_t tok_idx = phys_tok * n_kv_heads + kv_h;
            int64_t mu_idx = phys_sb * n_kv_heads + kv_h;
            float ks = __half2float(k_scale_i4[tok_idx]);
            float vs = __half2float(v_scale_i4[tok_idx]);
            float mks = __half2float(k_mu_sc[mu_idx]);
            float mvs = __half2float(v_mu_sc[mu_idx]);
            uint32_t pk4 = *reinterpret_cast<const uint32_t*>(k_cache_i4 + tok_idx * 64 + (c0 >> 1));
            uint32_t pv4 = *reinterpret_cast<const uint32_t*>(v_cache_i4 + tok_idx * 64 + (c0 >> 1));
            uint32_t mk4 = *reinterpret_cast<const uint32_t*>(k_mu_i4 + mu_idx * 64 + (c0 >> 1));
            uint32_t mv4 = *reinterpret_cast<const uint32_t*>(v_mu_i4 + mu_idx * 64 + (c0 >> 1));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t pk = (pk4 >> (i * 8)) & 0xFFu;
                uint32_t pv = (pv4 >> (i * 8)) & 0xFFu;
                uint32_t mk = (mk4 >> (i * 8)) & 0xFFu;
                uint32_t mv = (mv4 >> (i * 8)) & 0xFFu;
                k_tg[r][c0 + i * 2 + 0] = __float2half(fmaf((float)((int)(pk & 0xFu) - 8), ks, (float)((int)(mk & 0xFu) - 8) * mks));
                k_tg[r][c0 + i * 2 + 1] = __float2half(fmaf((float)((int)(pk >> 4) - 8),   ks, (float)((int)(mk >> 4) - 8)   * mks));
                v_tg[r][c0 + i * 2 + 0] = __float2half(fmaf((float)((int)(pv & 0xFu) - 8), vs, (float)((int)(mv & 0xFu) - 8) * mvs));
                v_tg[r][c0 + i * 2 + 1] = __float2half(fmaf((float)((int)(pv >> 4) - 8),   vs, (float)((int)(mv >> 4) - 8)   * mvs));
            }
        }
        __syncthreads();

        if (wid < T) {
            for (int j = 0; j < tile_len; ++j) {
                int kp = kp0 + j;
                if (kp > q_pos) break;
                float k0 = __half2float(k_tg[j][lane]);
                float k1 = __half2float(k_tg[j][lane + 32]);
                float k2 = __half2float(k_tg[j][lane + 64]);
                float k3 = __half2float(k_tg[j][lane + 96]);
                float v0 = __half2float(v_tg[j][lane]);
                float v1 = __half2float(v_tg[j][lane + 32]);
                float v2 = __half2float(v_tg[j][lane + 64]);
                float v3 = __half2float(v_tg[j][lane + 96]);
                int dist = q_pos - kp;
                for (int g = 0; g < gqa; ++g) {
                    float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1, fmaf(qv[g][2], k2, qv[g][3] * k3)));
                    dot = __shfl_sync(0xffffffffu, skv_warp_sum(dot), 0) * inv_sqrt_d;
                    if (dist < rel_extent) dot += __bfloat162float(r_ptr[g][dist]);
                    float m_new = fmaxf(m_val[g], dot);
                    float alpha = (l_val[g] > 0.0f) ? expf(m_val[g] - m_new) : 0.0f;
                    float pr = expf(dot - m_new);
                    l_val[g] = l_val[g] * alpha + pr;
                    acc[g][0] = acc[g][0] * alpha + pr * v0;
                    acc[g][1] = acc[g][1] * alpha + pr * v1;
                    acc[g][2] = acc[g][2] * alpha + pr * v2;
                    acc[g][3] = acc[g][3] * alpha + pr * v3;
                    m_val[g] = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (wid < T) {
        for (int g = 0; g < gqa; ++g) {
            int h = kv_h * gqa + g;
            int64_t slot = ((int64_t)wid * n_heads + h) * num_splits + sp;
            float* dst = split_scratch + slot * 130;
            dst[lane] = acc[g][0];
            dst[lane + 32] = acc[g][1];
            dst[lane + 64] = acc[g][2];
            dst[lane + 96] = acc[g][3];
            if (lane == 0) {
                dst[128] = m_val[g];
                dst[129] = l_val[g];
            }
        }
    }
}

__global__ void attention_int4_bms_splitk_merge_kernel(
    const float* __restrict__ split_scratch,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int num_splits, int n_heads, int qrgs_stride)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;

    int64_t g_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads * 128;
    int64_t s_row_stride = (qrgs_stride > 0) ? (int64_t)qrgs_stride : (int64_t)n_heads;

    float m_tot = __bfloat162float(sinks[(int64_t)t * s_row_stride + h]);
    float l_tot = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    int64_t base_slot = ((int64_t)t * n_heads + h) * num_splits;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float* src = split_scratch + (base_slot + sp) * 130;
        float ls = src[129];
        if (ls <= 0.0f) continue;
        float ms = src[128];
        float m_new = fmaxf(m_tot, ms);
        float a_old = expf(m_tot - m_new);
        float a_new = expf(ms - m_new);
        l_tot = l_tot * a_old + ls * a_new;
        acc0 = acc0 * a_old + src[lane] * a_new;
        acc1 = acc1 * a_old + src[lane + 32] * a_new;
        acc2 = acc2 * a_old + src[lane + 64] * a_new;
        acc3 = acc3 * a_old + src[lane + 96] * a_new;
        m_tot = m_new;
    }

    float inv_l = 1.0f / l_tot;
    const __nv_bfloat16* gp = gate + (int64_t)t * g_row_stride + (int64_t)h * 128;
    __nv_bfloat16* op = out + ((int64_t)t * n_heads + h) * 128;
    op[lane]      = __float2bfloat16(acc0 * inv_l / (1.0f + expf(-__bfloat162float(gp[lane]))));
    op[lane + 32] = __float2bfloat16(acc1 * inv_l / (1.0f + expf(-__bfloat162float(gp[lane + 32]))));
    op[lane + 64] = __float2bfloat16(acc2 * inv_l / (1.0f + expf(-__bfloat162float(gp[lane + 64]))));
    op[lane + 96] = __float2bfloat16(acc3 * inv_l / (1.0f + expf(-__bfloat162float(gp[lane + 96]))));
}

// ============================================================================
// 6. SealKV INT4+BMS Batched / Ragged / Batch-Verify Attention Kernel
//    1 block = 128 threads (4 warps) per (head, token_row) with warp reduction.
// ============================================================================

__global__ void attention_int4_bms_batched_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_i4,
    const uint8_t* __restrict__ v_cache_i4,
    const __half* __restrict__ k_scale_i4,
    const __half* __restrict__ v_scale_i4,
    const uint8_t* __restrict__ k_mu_i4,
    const uint8_t* __restrict__ v_mu_i4,
    const __half* __restrict__ k_mu_sc,
    const __half* __restrict__ v_mu_sc,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_pos,
    int B, int L_verify, // L_verify == 0 for batched/ragged, >0 for batch-verify
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int total_T = (L_verify > 0) ? (B * L_verify) : B;
    if (h >= n_heads || t >= total_T) return;

    int kv_h = h / (n_heads / n_kv_heads);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;

    int q_pos;
    const int32_t* bt;
    if (L_verify > 0) {
        int b = t / L_verify;
        int l = t % L_verify;
        q_pos = d_pos[b] + l;
        bt = block_tables + (int64_t)d_slots[b] * max_blocks_per_seq;
    } else {
        q_pos = d_pos[t];
        bt = block_tables + (int64_t)d_slots[t] * max_blocks_per_seq;
    }

    const __nv_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * 128;
    const __nv_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    float qv0 = __bfloat162float(q_ptr[lane * 4 + 0]);
    float qv1 = __bfloat162float(q_ptr[lane * 4 + 1]);
    float qv2 = __bfloat162float(q_ptr[lane * 4 + 2]);
    float qv3 = __bfloat162float(q_ptr[lane * 4 + 3]);
    const float inv_sqrt_d = rsqrtf(128.0f);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int kp = wid; kp <= q_pos; kp += nwarps) {
        int64_t phys_blk = (int64_t)bt[kp >> 6];
        int64_t phys_tok = phys_blk * 64 + (int64_t)(kp & 63);
        int64_t phys_sb = phys_blk * 4 + (int64_t)((kp >> 4) & 3);
        int64_t tok_idx = phys_tok * n_kv_heads + kv_h;
        int64_t mu_idx = phys_sb * n_kv_heads + kv_h;

        float ks = __half2float(k_scale_i4[tok_idx]);
        float vs = __half2float(v_scale_i4[tok_idx]);
        float mks = __half2float(k_mu_sc[mu_idx]);
        float mvs = __half2float(v_mu_sc[mu_idx]);

        uint8_t pk0 = k_cache_i4[tok_idx * 64 + lane * 2 + 0];
        uint8_t pk1 = k_cache_i4[tok_idx * 64 + lane * 2 + 1];
        uint8_t mk0 = k_mu_i4[mu_idx * 64 + lane * 2 + 0];
        uint8_t mk1 = k_mu_i4[mu_idx * 64 + lane * 2 + 1];
        float k0 = fmaf((float)((int)(pk0 & 0xFu) - 8), ks, (float)((int)(mk0 & 0xFu) - 8) * mks);
        float k1 = fmaf((float)((int)(pk0 >> 4) - 8),   ks, (float)((int)(mk0 >> 4) - 8)   * mks);
        float k2 = fmaf((float)((int)(pk1 & 0xFu) - 8), ks, (float)((int)(mk1 & 0xFu) - 8) * mks);
        float k3 = fmaf((float)((int)(pk1 >> 4) - 8),   ks, (float)((int)(mk1 >> 4) - 8)   * mks);

        float dot = fmaf(qv0, k0, fmaf(qv1, k1, fmaf(qv2, k2, qv3 * k3)));
        dot = __shfl_sync(0xffffffffu, skv_warp_sum(dot), 0) * inv_sqrt_d;
        int dist = q_pos - kp;
        if (dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);

        uint8_t pv0 = v_cache_i4[tok_idx * 64 + lane * 2 + 0];
        uint8_t pv1 = v_cache_i4[tok_idx * 64 + lane * 2 + 1];
        uint8_t mv0 = v_mu_i4[mu_idx * 64 + lane * 2 + 0];
        uint8_t mv1 = v_mu_i4[mu_idx * 64 + lane * 2 + 1];
        float v0 = fmaf((float)((int)(pv0 & 0xFu) - 8), vs, (float)((int)(mv0 & 0xFu) - 8) * mvs);
        float v1 = fmaf((float)((int)(pv0 >> 4) - 8),   vs, (float)((int)(mv0 >> 4) - 8)   * mvs);
        float v2 = fmaf((float)((int)(pv1 & 0xFu) - 8), vs, (float)((int)(mv1 & 0xFu) - 8) * mvs);
        float v3 = fmaf((float)((int)(pv1 >> 4) - 8),   vs, (float)((int)(mv1 >> 4) - 8)   * mvs);

        float m_new = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float pr = expf(dot - m_new);
        l_val = l_val * alpha + pr;
        acc0 = acc0 * alpha + pr * v0;
        acc1 = acc1 * alpha + pr * v1;
        acc2 = acc2 * alpha + pr * v2;
        acc3 = acc3 * alpha + pr * v3;
        m_val = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][128];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    sm_acc[wid][lane * 4 + 0] = acc0;
    sm_acc[wid][lane * 4 + 1] = acc1;
    sm_acc[wid][lane * 4 + 2] = acc2;
    sm_acc[wid][lane * 4 + 3] = acc3;
    __syncthreads();

    if (wid == 0) {
        float m_tot = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
        float l_tot = 1.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            float lw = sm_l[w];
            if (lw <= 0.0f) continue;
            float mw = sm_m[w];
            float m_new = fmaxf(m_tot, mw);
            float a_old = expf(m_tot - m_new);
            float a_new = expf(mw - m_new);
            l_tot = l_tot * a_old + lw * a_new;
            o0 = o0 * a_old + sm_acc[w][lane * 4 + 0] * a_new;
            o1 = o1 * a_old + sm_acc[w][lane * 4 + 1] * a_new;
            o2 = o2 * a_old + sm_acc[w][lane * 4 + 2] * a_new;
            o3 = o3 * a_old + sm_acc[w][lane * 4 + 3] * a_new;
            m_tot = m_new;
        }
        float inv_l = 1.0f / l_tot;
        const __nv_bfloat16* gp = gate + ((int64_t)t * n_heads + h) * 128;
        __nv_bfloat16* op = out + ((int64_t)t * n_heads + h) * 128;
        op[lane * 4 + 0] = __float2bfloat16(o0 * inv_l / (1.0f + expf(-__bfloat162float(gp[lane * 4 + 0]))));
        op[lane * 4 + 1] = __float2bfloat16(o1 * inv_l / (1.0f + expf(-__bfloat162float(gp[lane * 4 + 1]))));
        op[lane * 4 + 2] = __float2bfloat16(o2 * inv_l / (1.0f + expf(-__bfloat162float(gp[lane * 4 + 2]))));
        op[lane * 4 + 3] = __float2bfloat16(o3 * inv_l / (1.0f + expf(-__bfloat162float(gp[lane * 4 + 3]))));
    }
}

} // namespace

void launch_attn_prep_sealkv(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, __nv_bfloat16* R,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    const SealKvPointers& kv,
    int start_pos, const int32_t* d_pos, int T,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    const int32_t* block_table, int qrgs_stride, cudaStream_t stream)
{
    if (T <= 0) return;
    sealkv_prep_qr_kernel<<<dim3((n_heads + 3) / 4, T), 128, 0, stream>>>(
        Q, R, q_scale, r_scale, start_pos, d_pos, nullptr, T, 0,
        n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha, qrgs_stride);

    if (d_pos != nullptr || T < 16) {
        attn_prep_kv_int4_tok_kernel<<<dim3(n_kv_heads, T), 32, 0, stream>>>(
            K_in, V_in, kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
            kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
            start_pos, d_pos, nullptr, nullptr, T, 0,
            n_kv_heads, qk_clip, eps, block_table, 0);
        return;
    }

    int first_aligned_pos = (start_pos + 15) & ~15;
    int end_pos = start_pos + T;
    int first_sb_tok = first_aligned_pos - start_pos;
    int num_sb = (end_pos >= first_aligned_pos) ? ((end_pos - first_aligned_pos) / 16) : 0;
    int lead_n = std::min(T, first_sb_tok);

    if (lead_n > 0) {
        attn_prep_kv_int4_tok_kernel<<<dim3(n_kv_heads, lead_n), 32, 0, stream>>>(
            K_in, V_in, kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
            kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
            start_pos, nullptr, nullptr, nullptr, lead_n, 0,
            n_kv_heads, qk_clip, eps, block_table, 0);
    }
    if (num_sb > 0) {
        attn_prep_kv_int4_seal16_kernel<<<dim3(n_kv_heads, num_sb), 128, 0, stream>>>(
            K_in, V_in, kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
            kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
            start_pos, first_sb_tok, num_sb, n_kv_heads, qk_clip, eps, block_table);
    }
    int tail_start = first_sb_tok + num_sb * 16;
    int tail_n = T - tail_start;
    if (tail_n > 0) {
        int64_t kv_dim = (int64_t)n_kv_heads * head_dim;
        attn_prep_kv_int4_tok_kernel<<<dim3(n_kv_heads, tail_n), 32, 0, stream>>>(
            K_in + (int64_t)tail_start * kv_dim, V_in + (int64_t)tail_start * kv_dim,
            kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
            kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
            start_pos + tail_start, nullptr, nullptr, nullptr, tail_n, 0,
            n_kv_heads, qk_clip, eps, block_table, 0);
    }
}

void launch_attn_prep_sealkv_batched(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, __nv_bfloat16* R,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    const SealKvPointers& kv,
    const int32_t* d_slots, const int32_t* d_pos, int B,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    const int32_t* block_tables, int max_blocks_per_seq, cudaStream_t stream)
{
    if (B <= 0) return;
    sealkv_prep_qr_kernel<<<dim3((n_heads + 3) / 4, B), 128, 0, stream>>>(
        Q, R, q_scale, r_scale, 0, nullptr, d_pos, B, 0,
        n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha, 0);
    attn_prep_kv_int4_tok_kernel<<<dim3(n_kv_heads, B), 32, 0, stream>>>(
        K_in, V_in, kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
        kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
        0, nullptr, d_slots, d_pos, B, 0,
        n_kv_heads, qk_clip, eps, block_tables, max_blocks_per_seq);
}

void launch_attn_prep_sealkv_batch_verify(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in, __nv_bfloat16* R,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_scale,
    const SealKvPointers& kv,
    const int32_t* d_slots, const int32_t* d_pos, int B, int L,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    const int32_t* block_tables, int max_blocks_per_seq, cudaStream_t stream)
{
    if (B <= 0 || L <= 0) return;
    int total_T = B * L;
    sealkv_prep_qr_kernel<<<dim3((n_heads + 3) / 4, total_T), 128, 0, stream>>>(
        Q, R, q_scale, r_scale, 0, nullptr, d_pos, B, L,
        n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha, 0);
    attn_prep_kv_int4_tok_kernel<<<dim3(n_kv_heads, total_T), 32, 0, stream>>>(
        K_in, V_in, kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
        kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
        0, nullptr, d_slots, d_pos, B, L,
        n_kv_heads, qk_clip, eps, block_tables, max_blocks_per_seq);
}

void launch_attention_sealkv(
    const __nv_bfloat16* Q, const SealKvPointers& kv,
    const __nv_bfloat16* rel_logits, const __nv_bfloat16* gate, const __nv_bfloat16* sinks,
    __nv_bfloat16* out, float* split_scratch,
    int start_pos, const int32_t* d_pos, int T,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* block_table, int qrgs_stride, cudaStream_t stream)
{
    (void)head_dim;
    if (T <= 0) return;
    if (T <= 8 && split_scratch != nullptr) {
        int num_splits = 16;
        if (!d_pos) {
            int total_k = start_pos + T;
            if (total_k <= 256) num_splits = 1;
            else num_splits = std::min(32, std::max(4, (total_k + 255) / 256));
        }
        attention_int4_bms_splitk_kernel<<<dim3(n_kv_heads, num_splits), 256, 0, stream>>>(
            Q, kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
            kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
            rel_logits, split_scratch,
            start_pos, d_pos, T, num_splits,
            n_heads, n_kv_heads, rel_extent, block_table, qrgs_stride);
        attention_int4_bms_splitk_merge_kernel<<<dim3(n_heads, T), 32, 0, stream>>>(
            split_scratch, gate, sinks, out, num_splits, n_heads, qrgs_stride);
    } else {
        attention_int4_bms_prefill_kernel<<<dim3(n_kv_heads, (T + 7) / 8), 256, 0, stream>>>(
            Q, kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
            kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
            rel_logits, gate, sinks, out,
            start_pos, d_pos, T, n_heads, n_kv_heads, rel_extent, block_table, qrgs_stride);
    }
}

void launch_attention_sealkv_batched(
    const __nv_bfloat16* Q, const SealKvPointers& kv,
    const __nv_bfloat16* rel_logits, const __nv_bfloat16* gate, const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    const int32_t* d_slots, const int32_t* d_pos, int B,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* block_tables, int max_blocks_per_seq, cudaStream_t stream)
{
    (void)head_dim;
    if (B <= 0) return;
    attention_int4_bms_batched_kernel<<<dim3(n_heads, B), 128, 0, stream>>>(
        Q, kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
        kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
        rel_logits, gate, sinks, out,
        d_slots, d_pos, B, 0, n_heads, n_kv_heads, rel_extent, block_tables, max_blocks_per_seq);
}

void launch_attention_sealkv_batch_verify(
    const __nv_bfloat16* Q, const SealKvPointers& kv,
    const __nv_bfloat16* rel_logits, const __nv_bfloat16* gate, const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    const int32_t* d_slots, const int32_t* d_pos, int B, int L,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* block_tables, int max_blocks_per_seq, cudaStream_t stream)
{
    (void)head_dim;
    if (B <= 0 || L <= 0) return;
    attention_int4_bms_batched_kernel<<<dim3(n_heads, B * L), 128, 0, stream>>>(
        Q, kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale,
        kv.k_mu, kv.v_mu, kv.k_mu_scale, kv.v_mu_scale,
        rel_logits, gate, sinks, out,
        d_slots, d_pos, B, L, n_heads, n_kv_heads, rel_extent, block_tables, max_blocks_per_seq);
}

} // namespace ink
