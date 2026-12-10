#include "models/deepseek_v4/rocm/kernels.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace ink {
namespace {

// ============================================================================
// Subgroup-32 and Block Level Reduction Primitives (FP32 Accumulation)
// Portable across AMD Wave32 (RDNA3/RDNA4) and Wave64 (CDNA2/CDNA3/CDNA4 gfx90a/gfx942/gfx950)
// ============================================================================

__device__ __forceinline__ float dsv4_sub32_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float s_part[32];
    __shared__ float total;
    int lane32 = threadIdx.x & 31;
    int sub_id = threadIdx.x >> 5;
    v = dsv4_sub32_reduce_sum(v);
    if (lane32 == 0) {
        s_part[sub_id] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int n_sub = (blockDim.x + 31) >> 5;
        float sum = 0.0f;
        for (int i = 0; i < n_sub; ++i) {
            sum += s_part[i];
        }
        total = sum;
    }
    __syncthreads();
    return total;
}

// ============================================================================
// Kernels: Embedding & Hyper-Connections (mHC)
// ============================================================================

__global__ void k_embed_hc_expand(
    const __hip_bfloat16* __restrict__ embed,
    int32_t token_id,
    __hip_bfloat16* __restrict__ h,
    int hc_mult, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    __hip_bfloat16 val = embed[(int64_t)token_id * D + d];
    #pragma unroll
    for (int c = 0; c < hc_mult; ++c) {
        h[(int64_t)c * D + d] = val;
    }
}

__global__ void k_rmsnorm_bf16(
    const __hip_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int D, float eps)
{
    int row = blockIdx.x;
    const __hip_bfloat16* xr = x + (int64_t)row * D;
    __hip_bfloat16* yr = out + (int64_t)row * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    float inv = rsqrtf(block_reduce_sum(ss) / (float)D + eps);
    if (w != nullptr) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(xr[d]) * inv * w[d];
            yr[d] = __float2bfloat16(v);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(xr[d]) * inv;
            yr[d] = __float2bfloat16(v);
        }
    }
}

__global__ void k_rmsnorm_f32_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int D, float eps)
{
    int row = blockIdx.x;
    const float* xr = x + (int64_t)row * D;
    __hip_bfloat16* yr = out + (int64_t)row * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        ss += v * v;
    }
    float inv = rsqrtf(block_reduce_sum(ss) / (float)D + eps);
    if (w != nullptr) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            yr[d] = __float2bfloat16(xr[d] * inv * w[d]);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            yr[d] = __float2bfloat16(xr[d] * inv);
        }
    }
}

__global__ void k_rmsnorm_rope_f32_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __hip_bfloat16* __restrict__ out,
    int D, int rope_dim, int pos, float eps)
{
    int row = blockIdx.x;
    const float* xr = x + (int64_t)row * D;
    __hip_bfloat16* yr = out + (int64_t)row * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        ss += v * v;
    }
    float inv = rsqrtf(block_reduce_sum(ss) / (float)D + eps);

    int nope = D - rope_dim;
    for (int d = threadIdx.x; d < nope; d += blockDim.x) {
        float v = xr[d] * inv * (w != nullptr ? w[d] : 1.0f);
        yr[d] = __float2bfloat16(v);
    }

    int half = rope_dim >> 1;
    for (int k = threadIdx.x; k < half; k += blockDim.x) {
        int i0 = nope + 2 * k;
        int i1 = i0 + 1;
        float a = xr[i0] * inv * (w != nullptr ? w[i0] : 1.0f);
        float b = xr[i1] * inv * (w != nullptr ? w[i1] : 1.0f);
        float c = cos_tab[(int64_t)pos * half + k];
        float s = sin_tab[(int64_t)pos * half + k];
        yr[i0] = __float2bfloat16(a * c - b * s);
        yr[i1] = __float2bfloat16(a * s + b * c);
    }
}

__global__ void k_hc_rsqrt(
    const __hip_bfloat16* __restrict__ h,
    float* __restrict__ rsqrt_dst,
    int total_dim, float eps)
{
    float ss = 0.0f;
    for (int i = threadIdx.x; i < total_dim; i += blockDim.x) {
        float v = __bfloat162float(h[i]);
        ss += v * v;
    }
    float r = rsqrtf(block_reduce_sum(ss) / (float)total_dim + eps);
    if (threadIdx.x == 0) {
        *rsqrt_dst = r;
    }
}

__global__ void k_hc_fn_dots(
    const __hip_bfloat16* __restrict__ h,
    const float* __restrict__ hc_fn,
    const float* __restrict__ rsqrt_src,
    float* __restrict__ mixes_out,
    int total_dim)
{
    int m = blockIdx.x;
    const float* fn_row = hc_fn + (int64_t)m * total_dim;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < total_dim; i += blockDim.x) {
        dot += fn_row[i] * __bfloat162float(h[i]);
    }
    dot = block_reduce_sum(dot);
    if (threadIdx.x == 0) {
        float rsqrt = *rsqrt_src;
        mixes_out[m] = dot * rsqrt;
    }
}

__global__ void k_hc_sinkhorn_and_pre(
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int hc, int sinkhorn_iters, float hc_eps)
{
    // Ran with 1 warp (hc is 4, mixes is 24, comb is 16)
    if (threadIdx.x == 0) {
        float sc0 = hc_scale[0];
        float sc1 = hc_scale[1];
        float sc2 = hc_scale[2];

        for (int j = 0; j < hc; ++j) {
            pre_out[j] = dsv4_sigmoid_f32(mixes[j] * sc0 + hc_base[j]) + hc_eps;
            post_out[j] = 2.0f * dsv4_sigmoid_f32(mixes[j + hc] * sc1 + hc_base[j + hc]);
        }
        for (int j = 0; j < hc; ++j) {
            for (int k = 0; k < hc; ++k) {
                int idx = j * hc + k;
                comb_out[idx] = mixes[idx + 2 * hc] * sc2 + hc_base[idx + 2 * hc];
            }
        }

        // Initial row softmax + hc_eps
        for (int j = 0; j < hc; ++j) {
            float rmax = comb_out[j * hc];
            for (int k = 1; k < hc; ++k) rmax = fmaxf(rmax, comb_out[j * hc + k]);
            float rsum = 0.0f;
            for (int k = 0; k < hc; ++k) {
                float e = expf(comb_out[j * hc + k] - rmax);
                comb_out[j * hc + k] = e;
                rsum += e;
            }
            float inv = 1.0f / rsum;
            for (int k = 0; k < hc; ++k) {
                comb_out[j * hc + k] = comb_out[j * hc + k] * inv + hc_eps;
            }
        }

        // First column normalization
        for (int k = 0; k < hc; ++k) {
            float csum = 0.0f;
            for (int j = 0; j < hc; ++j) csum += comb_out[j * hc + k];
            float inv = 1.0f / (csum + hc_eps);
            for (int j = 0; j < hc; ++j) comb_out[j * hc + k] *= inv;
        }

        // Remaining alternating row/column normalizations
        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            for (int j = 0; j < hc; ++j) {
                float rsum = 0.0f;
                for (int k = 0; k < hc; ++k) rsum += comb_out[j * hc + k];
                float inv = 1.0f / (rsum + hc_eps);
                for (int k = 0; k < hc; ++k) comb_out[j * hc + k] *= inv;
            }
            for (int k = 0; k < hc; ++k) {
                float csum = 0.0f;
                for (int j = 0; j < hc; ++j) csum += comb_out[j * hc + k];
                float inv = 1.0f / (csum + hc_eps);
                for (int j = 0; j < hc; ++j) comb_out[j * hc + k] *= inv;
            }
        }
    }
}

__global__ void k_hc_pre_reduce(
    const __hip_bfloat16* __restrict__ h,
    const float* __restrict__ pre,
    __hip_bfloat16* __restrict__ x_sub,
    int hc_mult, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int c = 0; c < hc_mult; ++c) {
        acc += pre[c] * __bfloat162float(h[(int64_t)c * D + d]);
    }
    x_sub[d] = __float2bfloat16(acc);
}

__global__ void k_hc_post(
    const __hip_bfloat16* __restrict__ sub_out,
    const __hip_bfloat16* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __hip_bfloat16* __restrict__ h_out,
    int hc_mult, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (d >= D || j >= hc_mult) return;

    float acc = post[j] * __bfloat162float(sub_out[d]);
    #pragma unroll
    for (int i = 0; i < hc_mult; ++i) {
        acc += comb[i * hc_mult + j] * __bfloat162float(residual[(int64_t)i * D + d]);
    }
    h_out[(int64_t)j * D + d] = __float2bfloat16(acc);
}

__global__ void k_hc_head_pre(
    const __hip_bfloat16* __restrict__ h,
    const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_scale,
    const float* __restrict__ hc_head_base,
    const float* __restrict__ rsqrt_src,
    float* __restrict__ p_out,
    int hc_mult, int total_dim, float hc_eps)
{
    int c = blockIdx.x;
    const float* fn_row = hc_head_fn + (int64_t)c * total_dim;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < total_dim; i += blockDim.x) {
        dot += fn_row[i] * __bfloat162float(h[i]);
    }
    dot = block_reduce_sum(dot);
    if (threadIdx.x == 0) {
        float rsqrt = *rsqrt_src;
        float p = dsv4_sigmoid_f32(dot * rsqrt * hc_head_scale[0] + hc_head_base[c]) + hc_eps;
        p_out[c] = p;
    }
}

// ============================================================================
// Kernels: RoPE and Fast Walsh-Hadamard Transform
// ============================================================================

__global__ void k_rope_inplace(
    __hip_bfloat16* __restrict__ vecs,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int n_vecs, int vec_dim, int rope_dim,
    int pos, bool inverse)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int half = rope_dim >> 1;
    int total_pairs = n_vecs * half;
    if (tid >= total_pairs) return;

    int v = tid / half;
    int k = tid % half;

    int base = v * vec_dim + (vec_dim - rope_dim);
    float a = __bfloat162float(vecs[base + 2 * k]);
    float b = __bfloat162float(vecs[base + 2 * k + 1]);

    float c = cos_tab[(int64_t)pos * half + k];
    float s = sin_tab[(int64_t)pos * half + k];
    float si = inverse ? -s : s;

    vecs[base + 2 * k]     = __float2bfloat16(a * c - b * si);
    vecs[base + 2 * k + 1] = __float2bfloat16(a * si + b * c);
}

__global__ void k_walsh_hadamard_inplace(
    __hip_bfloat16* __restrict__ vecs,
    int n_vecs, int d)
{
    int v = blockIdx.x;
    if (v >= n_vecs) return;

    extern __shared__ float s_buf[];
    __hip_bfloat16* vec = vecs + (int64_t)v * d;

    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        s_buf[i] = __bfloat162float(vec[i]);
    }
    __syncthreads();

    for (int h = 1; h < d; h <<= 1) {
        for (int i = threadIdx.x; i < (d >> 1); i += blockDim.x) {
            int block = i / h;
            int offset = i % h;
            int j = block * (2 * h) + offset;
            float u = s_buf[j];
            float val_v = s_buf[j + h];
            s_buf[j]     = u + val_v;
            s_buf[j + h] = u - val_v;
        }
        __syncthreads();
    }

    float scale = rsqrtf((float)d);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        vec[i] = __float2bfloat16(s_buf[i] * scale);
    }
}

// ============================================================================
// Kernels: FP8 Block-128 Dense GEMV and Grouped GEMV
// ============================================================================

__global__ void k_fp8_block128_gemv(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_e8m0,
    __hip_bfloat16* __restrict__ y,
    int N, int K, int blk_m, int blk_k)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    int r = warp_id;
    int sk_cols = (K + blk_k - 1) / blk_k;
    const uint8_t* wrow = w_fp8 + (int64_t)r * K;
    const uint8_t* srow = sc_e8m0 + (int64_t)(r / blk_m) * sk_cols;

    float acc = 0.0f;
    for (int bk = 0; bk < sk_cols; ++bk) {
        int c0 = bk * blk_k;
        int c1 = c0 + blk_k;
        if (c1 > K) c1 = K;

        float blk_sum = 0.0f;
        for (int c = c0 + lane; c < c1; c += 32) {
            float w_val = dsv4_fp8_e4m3_to_f32(wrow[c]);
            float x_val = __bfloat162float(x[c]);
            blk_sum += w_val * x_val;
        }
        blk_sum = dsv4_sub32_reduce_sum(blk_sum);
        if (lane == 0) {
            float wsc = dsv4_e8m0_to_f32(srow[bk]);
            acc += blk_sum * wsc;
        }
    }

    if (lane == 0) {
        y[r] = __float2bfloat16(acc);
    }
}

__global__ void k_fp8_block128_gemv_f32out(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_e8m0,
    float* __restrict__ y_f32,
    int N, int K, int blk_m, int blk_k)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    int r = warp_id;
    int sk_cols = (K + blk_k - 1) / blk_k;
    const uint8_t* wrow = w_fp8 + (int64_t)r * K;
    const uint8_t* srow = sc_e8m0 + (int64_t)(r / blk_m) * sk_cols;

    float acc = 0.0f;
    for (int bk = 0; bk < sk_cols; ++bk) {
        int c0 = bk * blk_k;
        int c1 = c0 + blk_k;
        if (c1 > K) c1 = K;

        float blk_sum = 0.0f;
        for (int c = c0 + lane; c < c1; c += 32) {
            float w_val = dsv4_fp8_e4m3_to_f32(wrow[c]);
            float x_val = __bfloat162float(x[c]);
            blk_sum += w_val * x_val;
        }
        blk_sum = dsv4_sub32_reduce_sum(blk_sum);
        if (lane == 0) {
            float wsc = dsv4_e8m0_to_f32(srow[bk]);
            acc += blk_sum * wsc;
        }
    }

    if (lane == 0) {
        y_f32[r] = acc;
    }
}

__global__ void k_fp8_block128_grouped_gemv(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_e8m0,
    __hip_bfloat16* __restrict__ y,
    int o_groups, int o_lora_rank, int group_in_dim,
    int blk_m, int blk_k)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_rows = o_groups * o_lora_rank;
    if (warp_id >= total_rows) return;

    int wr = warp_id;
    int g = wr / o_lora_rank;
    const __hip_bfloat16* x_g = x + (int64_t)g * group_in_dim;
    const uint8_t* wrow = w_fp8 + (int64_t)wr * group_in_dim;

    int sk_cols = (group_in_dim + blk_k - 1) / blk_k;
    const uint8_t* srow = sc_e8m0 + (int64_t)(wr / blk_m) * sk_cols;

    float acc = 0.0f;
    for (int bk = 0; bk < sk_cols; ++bk) {
        int c0 = bk * blk_k;
        int c1 = c0 + blk_k;
        if (c1 > group_in_dim) c1 = group_in_dim;

        float blk_sum = 0.0f;
        for (int c = c0 + lane; c < c1; c += 32) {
            float w_val = dsv4_fp8_e4m3_to_f32(wrow[c]);
            float x_val = __bfloat162float(x_g[c]);
            blk_sum += w_val * x_val;
        }
        blk_sum = dsv4_sub32_reduce_sum(blk_sum);
        if (lane == 0) {
            float wsc = dsv4_e8m0_to_f32(srow[bk]);
            acc += blk_sum * wsc;
        }
    }

    if (lane == 0) {
        y[wr] = __float2bfloat16(acc);
    }
}

// ============================================================================
// Kernels: BF16 GEMV with FP32 and BF16 Output
// ============================================================================

__global__ void k_bf16_gemv_f32out(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int N, int K)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    int r = warp_id;
    const __hip_bfloat16* wrow = w_bf16 + (int64_t)r * K;

    float acc = 0.0f;
    for (int c = lane; c < K; c += 32) {
        acc += __bfloat162float(wrow[c]) * __bfloat162float(x[c]);
    }
    acc = dsv4_sub32_reduce_sum(acc);

    if (lane == 0) {
        y_f32[r] = acc;
    }
}

__global__ void k_bf16_gemv_bf16out(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w_bf16,
    __hip_bfloat16* __restrict__ y_bf16,
    int N, int K)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    int r = warp_id;
    const __hip_bfloat16* wrow = w_bf16 + (int64_t)r * K;

    float acc = 0.0f;
    for (int c = lane; c < K; c += 32) {
        acc += __bfloat162float(wrow[c]) * __bfloat162float(x[c]);
    }
    acc = dsv4_sub32_reduce_sum(acc);

    if (lane == 0) {
        y_bf16[r] = __float2bfloat16(acc);
    }
}

// ============================================================================
// Kernels: MXFP4 and FP8 Expert SwiGLU + Down Projection Accumulator
// ============================================================================

__global__ void k_mxfp4_swiglu_inter(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_data,
    const uint8_t* __restrict__ w3_scale,
    float route_weight,
    float swiglu_limit,
    __hip_bfloat16* __restrict__ inter_out,
    int I, int D)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= I) return;

    int i = warp_id;
    int half_D = D >> 1;
    int sk_cols = D >> 5; // D / 32

    const uint8_t* row1 = w1_data + (int64_t)i * half_D;
    const uint8_t* srow1 = w1_scale + (int64_t)i * sk_cols;
    const uint8_t* row3 = w3_data + (int64_t)i * half_D;
    const uint8_t* srow3 = w3_scale + (int64_t)i * sk_cols;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    for (int bk = 0; bk < sk_cols; ++bk) {
        int c = bk * 32 + lane; // 32 lanes cover exact 32 elements in block bk
        uint8_t p1 = row1[c >> 1];
        uint8_t p3 = row3[c >> 1];
        uint32_t shift = (c & 1) ? 4u : 0u;

        float xv = __bfloat162float(x[c]);
        float b1 = dsv4_e2m1_to_f32((p1 >> shift) & 0x0Fu);
        float b3 = dsv4_e2m1_to_f32((p3 >> shift) & 0x0Fu);

        float blk_gate = dsv4_sub32_reduce_sum(b1 * xv);
        float blk_up   = dsv4_sub32_reduce_sum(b3 * xv);

        if (lane == 0) {
            float sc1 = dsv4_e8m0_to_f32(srow1[bk]);
            float sc3 = dsv4_e8m0_to_f32(srow3[bk]);
            gate_acc += blk_gate * sc1;
            up_acc   += blk_up * sc3;
        }
    }

    // Official DeepSeek-V4-Flash-0731 semantics (inference/model.py:609-611):
    // route_weight is applied in FP32 before BF16 cast prior to w2 down-projection.
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            up_acc = fmaxf(-swiglu_limit, fminf(up_acc, swiglu_limit));
            gate_acc = fminf(gate_acc, swiglu_limit);
        }
        float h = dsv4_silu_f32(gate_acc) * up_acc * route_weight;
        inter_out[i] = __float2bfloat16(h);
    }
}

__global__ void k_mxfp4_down_accum(
    const __hip_bfloat16* __restrict__ inter_scratch,
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ accum_f32,
    int D, int I)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= D) return;

    int d = warp_id;
    int half_I = I >> 1;
    int sk_cols = I >> 5; // I / 32

    const uint8_t* row2 = w2_data + (int64_t)d * half_I;
    const uint8_t* srow2 = w2_scale + (int64_t)d * sk_cols;

    float acc = 0.0f;
    for (int bk = 0; bk < sk_cols; ++bk) {
        int c = bk * 32 + lane; // 32 lanes cover exact 32 elements in block bk
        uint8_t p2 = row2[c >> 1];
        uint32_t shift = (c & 1) ? 4u : 0u;

        float xv = __bfloat162float(inter_scratch[c]);
        float b2 = dsv4_e2m1_to_f32((p2 >> shift) & 0x0Fu);

        float blk_down = dsv4_sub32_reduce_sum(b2 * xv);

        if (lane == 0) {
            float sc2 = dsv4_e8m0_to_f32(srow2[bk]);
            acc += blk_down * sc2;
        }
    }

    if (lane == 0) {
        accum_f32[d] += acc;
    }
}

__global__ void k_fp8_shared_swiglu_inter(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,
    float swiglu_limit,
    __hip_bfloat16* __restrict__ inter_out,
    int I, int D, int blk_m, int blk_k)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= I) return;

    int i = warp_id;
    int sk_cols = (D + blk_k - 1) / blk_k;
    const uint8_t* r1 = w1 + (int64_t)i * D;
    const uint8_t* r3 = w3 + (int64_t)i * D;
    const uint8_t* sc1_row = s1 + (int64_t)(i / blk_m) * sk_cols;
    const uint8_t* sc3_row = s3 + (int64_t)(i / blk_m) * sk_cols;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    for (int bk = 0; bk < sk_cols; ++bk) {
        int c0 = bk * blk_k;
        int c1 = c0 + blk_k;
        if (c1 > D) c1 = D;

        float blk_g = 0.0f;
        float blk_u = 0.0f;
        for (int c = c0 + lane; c < c1; c += 32) {
            float xv = __bfloat162float(x[c]);
            blk_g += dsv4_fp8_e4m3_to_f32(r1[c]) * xv;
            blk_u += dsv4_fp8_e4m3_to_f32(r3[c]) * xv;
        }
        blk_g = dsv4_sub32_reduce_sum(blk_g);
        blk_u = dsv4_sub32_reduce_sum(blk_u);

        if (lane == 0) {
            gate_acc += blk_g * dsv4_e8m0_to_f32(sc1_row[bk]);
            up_acc   += blk_u * dsv4_e8m0_to_f32(sc3_row[bk]);
        }
    }

    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            up_acc = fmaxf(-swiglu_limit, fminf(up_acc, swiglu_limit));
            gate_acc = fminf(gate_acc, swiglu_limit);
        }
        float h = dsv4_silu_f32(gate_acc) * up_acc;
        inter_out[i] = __float2bfloat16(h);
    }
}

__global__ void k_fp8_shared_down_accum(
    const __hip_bfloat16* __restrict__ inter_scratch,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2,
    float* __restrict__ accum_f32,
    int D, int I, int blk_m, int blk_k)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= D) return;

    int d = warp_id;
    int sk_cols = (I + blk_k - 1) / blk_k;
    const uint8_t* r2 = w2 + (int64_t)d * I;
    const uint8_t* sc2_row = s2 + (int64_t)(d / blk_m) * sk_cols;

    float acc = 0.0f;
    for (int bk = 0; bk < sk_cols; ++bk) {
        int c0 = bk * blk_k;
        int c1 = c0 + blk_k;
        if (c1 > I) c1 = I;

        float blk_d = 0.0f;
        for (int c = c0 + lane; c < c1; c += 32) {
            blk_d += dsv4_fp8_e4m3_to_f32(r2[c]) * __bfloat162float(inter_scratch[c]);
        }
        blk_d = dsv4_sub32_reduce_sum(blk_d);

        if (lane == 0) {
            acc += blk_d * dsv4_e8m0_to_f32(sc2_row[bk]);
        }
    }

    if (lane == 0) {
        accum_f32[d] += acc;
    }
}

// ============================================================================
// Kernels: Compressor Step
// ============================================================================

__global__ void k_compressor_add_ape_write_state(
    const float* __restrict__ kv,
    const float* __restrict__ sc,
    const float* __restrict__ ape_row,
    float* __restrict__ kv_state,
    float* __restrict__ score_state,
    int dst_row, int out_dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_dim) return;

    float k_val = kv[i];
    float s_val = sc[i] + ape_row[i];

    kv_state[(int64_t)dst_row * out_dim + i] = k_val;
    score_state[(int64_t)dst_row * out_dim + i] = s_val;
}

__global__ void k_compressor_pool_bf16(
    const float* __restrict__ kv_state,
    const float* __restrict__ score_state,
    __hip_bfloat16* __restrict__ pooled_bf16_out,
    int head_dim, int ratio, int out_dim, int win_len, bool overlap)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;

    float smax = -INFINITY;
    for (int r = 0; r < win_len; ++r) {
        int col = overlap ? ((r < ratio) ? d : (head_dim + d)) : d;
        float s = score_state[(int64_t)r * out_dim + col];
        smax = fmaxf(smax, s);
    }

    double sum_e = 0.0;
    double acc = 0.0;
    for (int r = 0; r < win_len; ++r) {
        int col = overlap ? ((r < ratio) ? d : (head_dim + d)) : d;
        float s = score_state[(int64_t)r * out_dim + col];
        if (isfinite(s)) {
            double e = exp((double)(s - smax));
            sum_e += e;
            acc += e * (double)kv_state[(int64_t)r * out_dim + col];
        }
    }
    float val = (sum_e > 0.0) ? (float)(acc / sum_e) : 0.0f;
    pooled_bf16_out[d] = __float2bfloat16(val);
}

__global__ void k_compressor_shift_overlap(
    float* __restrict__ kv_state,
    float* __restrict__ score_state,
    int ratio, int out_dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = ratio * out_dim;
    if (i >= total) return;

    kv_state[i] = kv_state[total + i];
    score_state[i] = score_state[total + i];
}

// ============================================================================
// Kernels: Indexer Scoring & Deterministic Top-k Selection
// ============================================================================

__global__ void k_indexer_score_tokens(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ kv_cache,
    const float* __restrict__ weights,
    float* __restrict__ scored_out,
    int n_heads, int head_dim, int n_comp)
{
    int t = blockIdx.x;
    if (t >= n_comp) return;

    const __hip_bfloat16* kv_t = kv_cache + (int64_t)t * head_dim;

    float head_scale = rsqrtf((float)head_dim) * rsqrtf((float)n_heads);
    float total = 0.0f;

    for (int h = 0; h < n_heads; ++h) {
        const __hip_bfloat16* q_h = q + (int64_t)h * head_dim;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dot += __bfloat162float(q_h[d]) * __bfloat162float(kv_t[d]);
        }
        dot = block_reduce_sum(dot);
        if (threadIdx.x == 0 && dot > 0.0f) {
            total += dot * (weights[h] * head_scale);
        }
    }

    if (threadIdx.x == 0) {
        scored_out[t] = total;
    }
}

__global__ void k_indexer_topk_deterministic(
    const float* __restrict__ scored,
    int32_t* __restrict__ topk_idxs_out,
    int n_comp, int k, int kv_index_offset)
{
    // Ran with 1 block, thread 0 selects deterministic top-k (score desc, idx asc)
    if (threadIdx.x == 0) {
        for (int ki = 0; ki < k; ++ki) {
            float best_sc = -INFINITY;
            int best_t = -1;
            for (int t = 0; t < n_comp; ++t) {
                float sc = scored[t];
                bool already = false;
                for (int prev = 0; prev < ki; ++prev) {
                    if (topk_idxs_out[prev] == t + kv_index_offset) {
                        already = true;
                        break;
                    }
                }
                if (already) continue;

                if (sc > best_sc || (sc == best_sc && (best_t == -1 || t < best_t))) {
                    best_sc = sc;
                    best_t = t;
                }
            }
            if (best_t != -1) {
                topk_idxs_out[ki] = best_t + kv_index_offset;
            } else {
                topk_idxs_out[ki] = kv_index_offset + ki;
            }
        }
    }
}

// ============================================================================
// Kernels: Sparse MLA Attention with Sink and Inverse RoPE
// ============================================================================

__global__ void k_sparse_mla_attn_sink(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __hip_bfloat16* __restrict__ out,
    int H, int HD, int RD, int n_attend, int pos)
{
    int h = blockIdx.x;
    if (h >= H) return;

    const __hip_bfloat16* q_h = q + (int64_t)h * HD;
    __hip_bfloat16* o_h = out + (int64_t)h * HD;

    extern __shared__ float smem[];
    float* s_accum = smem; // size HD

    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        s_accum[d] = 0.0f;
    }
    __syncthreads();

    float sm_scale = rsqrtf((float)HD);
    float smax = -INFINITY;

    // Pass 1: compute dot product scores and find smax
    for (int ti = 0; ti < n_attend; ++ti) {
        int32_t kidx = topk_idxs[ti];
        const __hip_bfloat16* k_row = kv_cache + (int64_t)kidx * HD;

        float dot = 0.0f;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            dot += __bfloat162float(q_h[d]) * __bfloat162float(k_row[d]);
        }
        dot = block_reduce_sum(dot);
        if (threadIdx.x == 0) {
            float sc = dot * sm_scale;
            smax = fmaxf(smax, sc);
        }
    }

    __shared__ float sh_smax;
    if (threadIdx.x == 0) {
        smax = fmaxf(smax, attn_sink[h]);
        sh_smax = smax;
    }
    __syncthreads();
    smax = sh_smax;

    // Pass 2: compute exp(sc - smax), accumulate in s_accum, sum up exponents
    float sum_e = 0.0f;
    for (int ti = 0; ti < n_attend; ++ti) {
        int32_t kidx = topk_idxs[ti];
        const __hip_bfloat16* k_row = kv_cache + (int64_t)kidx * HD;

        float dot = 0.0f;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            dot += __bfloat162float(q_h[d]) * __bfloat162float(k_row[d]);
        }
        dot = block_reduce_sum(dot);

        __shared__ float sh_weight;
        if (threadIdx.x == 0) {
            float sc = dot * sm_scale;
            float e = expf(sc - smax);
            sum_e += e;
            sh_weight = e;
        }
        __syncthreads();

        float w = sh_weight;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            s_accum[d] += w * __bfloat162float(k_row[d]);
        }
        __syncthreads();
    }

    // Add attention sink exponent to denominator
    __shared__ float sh_inv_sum;
    if (threadIdx.x == 0) {
        sum_e += expf(attn_sink[h] - smax);
        sh_inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    }
    __syncthreads();

    float inv_sum = sh_inv_sum;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        s_accum[d] *= inv_sum;
    }
    __syncthreads();

    // Pass 3: apply inverse RoPE to output tail (RD dimensions)
    int half_RD = RD >> 1;
    int tail_start = HD - RD;

    for (int k = threadIdx.x; k < half_RD; k += blockDim.x) {
        float a = s_accum[tail_start + 2 * k];
        float b = s_accum[tail_start + 2 * k + 1];

        float c = cos_tab[(int64_t)pos * half_RD + k];
        float s = sin_tab[(int64_t)pos * half_RD + k];

        // Inverse RoPE: angle is -ang -> c = cos(ang), s = -sin(ang)
        // a*c - b*(-s) = a*c + b*s
        // a*(-s) + b*c = -a*s + b*c
        s_accum[tail_start + 2 * k]     = a * c + b * s;
        s_accum[tail_start + 2 * k + 1] = -a * s + b * c;
    }
    __syncthreads();

    // Write final rounded BF16 output
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        o_h[d] = __float2bfloat16(s_accum[d]);
    }
}

// ============================================================================
// Kernels: MoE Router SqrtSoftplus & Top-k Dispatch
// ============================================================================

__global__ void k_router_sqrtsoftplus_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const int32_t* __restrict__ tid2eid,
    int32_t token_id,
    int32_t* __restrict__ eids,
    float* __restrict__ ewts,
    int n_experts, int topk,
    float routed_scaling_factor,
    bool norm_topk_prob)
{
    extern __shared__ float smem[];
    float* s_scores = smem;
    float* s_cand = smem + n_experts;

    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        float s = sqrtf(dsv4_softplus_f32(logits[e]));
        s_scores[e] = s;
        s_cand[e] = s + (bias != nullptr ? bias[e] : 0.0f);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int k_eff = (topk < n_experts) ? topk : n_experts;
        if (tid2eid != nullptr) {
            // Hash layer: deterministic topk from hash table
            const int32_t* row = tid2eid + (int64_t)token_id * topk;
            float sum = 0.0f;
            for (int k = 0; k < k_eff; ++k) {
                int32_t eid = row[k];
                if (eid < 0 || eid >= n_experts) eid = k;
                eids[k] = eid;
                float w = s_scores[eid];
                ewts[k] = w;
                sum += w;
            }
            float inv_sum = (norm_topk_prob && sum > 0.0f) ? (1.0f / sum) : 1.0f;
            for (int k = 0; k < k_eff; ++k) {
                ewts[k] = ewts[k] * inv_sum * routed_scaling_factor;
            }
        } else {
            // Standard top-k selection (cand desc, eid asc) with NaN-safe fallback
            float sum = 0.0f;
            for (int ki = 0; ki < k_eff; ++ki) {
                float best_val = -INFINITY;
                int best_eid = -1;
                for (int cand_e = 0; cand_e < n_experts; ++cand_e) {
                    bool picked = false;
                    for (int p = 0; p < ki; ++p) {
                        if (eids[p] == cand_e) {
                            picked = true;
                            break;
                        }
                    }
                    if (picked) continue;

                    float v = s_cand[cand_e];
                    if (v > best_val || (v == best_val && (best_eid == -1 || cand_e < best_eid))) {
                        best_val = v;
                        best_eid = cand_e;
                    }
                }
                if (best_eid < 0) {
                    for (int cand_e = 0; cand_e < n_experts; ++cand_e) {
                        bool picked = false;
                        for (int p = 0; p < ki; ++p) {
                            if (eids[p] == cand_e) { picked = true; break; }
                        }
                        if (!picked) { best_eid = cand_e; break; }
                    }
                    if (best_eid < 0) best_eid = 0;
                }
                eids[ki] = best_eid;
                float w = s_scores[best_eid];
                ewts[ki] = w;
                sum += w;
            }
            float inv_sum = (norm_topk_prob && sum > 0.0f) ? (1.0f / sum) : 1.0f;
            for (int k = 0; k < k_eff; ++k) {
                ewts[k] = ewts[k] * inv_sum * routed_scaling_factor;
            }
        }
    }
}

// ============================================================================
// Kernels: Utilities
// ============================================================================

__global__ void k_f32_to_bf16(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void k_zero_f32(float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

__global__ void k_add_vec_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

} // anonymous namespace

// ============================================================================
// Exported Wrappers Implementation
// ============================================================================

void dsv4_embed_hc_expand(
    const __hip_bfloat16* d_embed,
    int32_t token_id,
    __hip_bfloat16* d_h,
    int hc_mult, int D,
    hipStream_t stream)
{
    int threads = 256;
    int blocks = (D + threads - 1) / threads;
    k_embed_hc_expand<<<blocks, threads, 0, stream>>>(d_embed, token_id, d_h, hc_mult, D);
}

void dsv4_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const float* w,
    __hip_bfloat16* out,
    int n_rows, int D, float eps,
    hipStream_t stream)
{
    int threads = 256;
    k_rmsnorm_bf16<<<n_rows, threads, 0, stream>>>(x, w, out, D, eps);
}

void dsv4_rmsnorm_f32_to_bf16(
    const float* x_f32,
    const float* w,
    __hip_bfloat16* out_bf16,
    int n_rows, int D, float eps,
    hipStream_t stream)
{
    int threads = 256;
    k_rmsnorm_f32_to_bf16<<<n_rows, threads, 0, stream>>>(x_f32, w, out_bf16, D, eps);
}

void dsv4_rmsnorm_rope_f32_to_bf16(
    const float* x_f32,
    const float* w,
    const float* d_cos,
    const float* d_sin,
    __hip_bfloat16* out_bf16,
    int n_rows, int D, int rope_dim, int pos, float eps,
    hipStream_t stream)
{
    int threads = 256;
    k_rmsnorm_rope_f32_to_bf16<<<n_rows, threads, 0, stream>>>(
        x_f32, w, d_cos, d_sin, out_bf16, D, rope_dim, pos, eps);
}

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
    hipStream_t stream)
{
    int total_dim = hc_mult * D;
    int mix_hc = (2 + hc_mult) * hc_mult;

    // Scratch layout:
    // mixes_scratch[0 .. mix_hc - 1]: mixes
    // mixes_scratch[mix_hc]: rsqrt
    // mixes_scratch[mix_hc + 1 .. mix_hc + hc_mult]: pre
    float* d_rsqrt = d_mixes_scratch + mix_hc;
    float* d_pre = d_mixes_scratch + mix_hc + 1;

    // 1. Compute rsqrt over [hc_mult * D]
    k_hc_rsqrt<<<1, 256, 0, stream>>>(d_h, d_rsqrt, total_dim, norm_eps);

    // 2. Compute mixes[m] = (hc_fn[m] · d_h) * rsqrt
    k_hc_fn_dots<<<mix_hc, 256, 0, stream>>>(d_h, d_hc_fn, d_rsqrt, d_mixes_scratch, total_dim);

    // 3. Sinkhorn-Knopp iterations in FP32
    k_hc_sinkhorn_and_pre<<<1, 32, 0, stream>>>(
        d_mixes_scratch, d_hc_scale, d_hc_base, d_pre, d_post, d_comb,
        hc_mult, sinkhorn_iters, hc_eps);

    // 4. Reduce x_sub[d] = sum_c pre[c] * h[c, d]
    int threads = 256;
    int blocks = (D + threads - 1) / threads;
    k_hc_pre_reduce<<<blocks, threads, 0, stream>>>(d_h, d_pre, d_x_sub, hc_mult, D);
}

void dsv4_hc_post(
    const __hip_bfloat16* d_sub_out,
    const __hip_bfloat16* d_residual,
    const float* d_post,
    const float* d_comb,
    __hip_bfloat16* d_h_out,
    int hc_mult, int D,
    hipStream_t stream)
{
    dim3 threads(256, 1);
    dim3 blocks((D + 255) / 256, hc_mult);
    k_hc_post<<<blocks, threads, 0, stream>>>(
        d_sub_out, d_residual, d_post, d_comb, d_h_out, hc_mult, D);
}

void dsv4_hc_head(
    const __hip_bfloat16* d_h,
    const float* d_hc_fn,
    const float* d_hc_scale,
    const float* d_hc_base,
    __hip_bfloat16* d_out,
    float* d_mixes_scratch,
    int hc_mult, int D,
    float norm_eps, float hc_eps,
    hipStream_t stream)
{
    int total_dim = hc_mult * D;
    float* d_rsqrt = d_mixes_scratch;
    float* d_p = d_mixes_scratch + 1;

    k_hc_rsqrt<<<1, 256, 0, stream>>>(d_h, d_rsqrt, total_dim, norm_eps);
    k_hc_head_pre<<<hc_mult, 256, 0, stream>>>(
        d_h, d_hc_fn, d_hc_scale, d_hc_base, d_rsqrt, d_p,
        hc_mult, total_dim, hc_eps);

    int threads = 256;
    int blocks = (D + threads - 1) / threads;
    k_hc_pre_reduce<<<blocks, threads, 0, stream>>>(d_h, d_p, d_out, hc_mult, D);
}

void dsv4_rope_inplace(
    __hip_bfloat16* d_vecs,
    const float* d_cos,
    const float* d_sin,
    int n_vecs, int vec_dim, int rope_dim,
    int pos, bool inverse,
    hipStream_t stream)
{
    int half = rope_dim >> 1;
    int total_pairs = n_vecs * half;
    int threads = 256;
    int blocks = (total_pairs + threads - 1) / threads;
    k_rope_inplace<<<blocks, threads, 0, stream>>>(
        d_vecs, d_cos, d_sin, n_vecs, vec_dim, rope_dim, pos, inverse);
}

void dsv4_walsh_hadamard_inplace(
    __hip_bfloat16* d_vecs,
    int n_vecs, int d,
    hipStream_t stream)
{
    int threads = (d < 128) ? d : 128;
    size_t smem_bytes = (size_t)d * sizeof(float);
    k_walsh_hadamard_inplace<<<n_vecs, threads, smem_bytes, stream>>>(d_vecs, n_vecs, d);
}

void dsv4_fp8_block128_gemv(
    const __hip_bfloat16* x,
    const uint8_t* w_fp8,
    const uint8_t* sc_e8m0,
    __hip_bfloat16* y,
    int N, int K, int blk_m, int blk_k,
    hipStream_t stream)
{
    int threads_per_block = 128;
    int warps_per_block = threads_per_block >> 5;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    k_fp8_block128_gemv<<<blocks, threads_per_block, 0, stream>>>(
        x, w_fp8, sc_e8m0, y, N, K, blk_m, blk_k);
}

void dsv4_fp8_block128_gemv_f32out(
    const __hip_bfloat16* x,
    const uint8_t* w_fp8,
    const uint8_t* sc_e8m0,
    float* y_f32,
    int N, int K, int blk_m, int blk_k,
    hipStream_t stream)
{
    int threads_per_block = 128;
    int warps_per_block = threads_per_block >> 5;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    k_fp8_block128_gemv_f32out<<<blocks, threads_per_block, 0, stream>>>(
        x, w_fp8, sc_e8m0, y_f32, N, K, blk_m, blk_k);
}

void dsv4_fp8_block128_grouped_gemv(
    const __hip_bfloat16* x,
    const uint8_t* w_fp8,
    const uint8_t* sc_e8m0,
    __hip_bfloat16* y,
    int o_groups, int o_lora_rank, int group_in_dim,
    int blk_m, int blk_k,
    hipStream_t stream)
{
    int total_rows = o_groups * o_lora_rank;
    int threads_per_block = 128;
    int warps_per_block = threads_per_block >> 5;
    int blocks = (total_rows + warps_per_block - 1) / warps_per_block;
    k_fp8_block128_grouped_gemv<<<blocks, threads_per_block, 0, stream>>>(
        x, w_fp8, sc_e8m0, y, o_groups, o_lora_rank, group_in_dim, blk_m, blk_k);
}

void dsv4_bf16_gemv_f32out(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w_bf16,
    float* y_f32,
    int N, int K,
    hipStream_t stream)
{
    int threads_per_block = 128;
    int warps_per_block = threads_per_block >> 5;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    k_bf16_gemv_f32out<<<blocks, threads_per_block, 0, stream>>>(
        x, w_bf16, y_f32, N, K);
}

void dsv4_bf16_gemv_bf16out(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w_bf16,
    __hip_bfloat16* y_bf16,
    int N, int K,
    hipStream_t stream)
{
    int threads_per_block = 128;
    int warps_per_block = threads_per_block >> 5;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    k_bf16_gemv_bf16out<<<blocks, threads_per_block, 0, stream>>>(
        x, w_bf16, y_bf16, N, K);
}

void dsv4_mxfp4_expert_swiglu_down_accum(
    const __hip_bfloat16* x,
    const uint8_t* expert_blob,
    const DeepSeekV4ExpertLayout& layout,
    float route_weight,
    float swiglu_limit,
    __hip_bfloat16* d_inter_scratch,
    float* d_accum_f32,
    hipStream_t stream)
{
    int I = layout.moe_inter;
    int D = layout.hidden_size;

    const uint8_t* w1_data  = expert_blob + layout.off_w1;
    const uint8_t* w1_scale = expert_blob + layout.off_w1_sc;
    const uint8_t* w3_data  = expert_blob + layout.off_w3;
    const uint8_t* w3_scale = expert_blob + layout.off_w3_sc;
    const uint8_t* w2_data  = expert_blob + layout.off_w2;
    const uint8_t* w2_scale = expert_blob + layout.off_w2_sc;

    // Step 1: w1 and w3 GEMV + SwiGLU -> d_inter_scratch [I]
    int threads = 128;
    int warps = threads >> 5;
    int blocks_i = (I + warps - 1) / warps;
    k_mxfp4_swiglu_inter<<<blocks_i, threads, 0, stream>>>(
        x, w1_data, w1_scale, w3_data, w3_scale,
        route_weight, swiglu_limit, d_inter_scratch, I, D);

    // Step 2: w2 down projection -> accum_f32 [D] += down
    int blocks_d = (D + warps - 1) / warps;
    k_mxfp4_down_accum<<<blocks_d, threads, 0, stream>>>(
        d_inter_scratch, w2_data, w2_scale, d_accum_f32, D, I);
}

void dsv4_fp8_shared_expert_swiglu_down_accum(
    const __hip_bfloat16* x,
    const uint8_t* w1, const uint8_t* s1,
    const uint8_t* w3, const uint8_t* s3,
    const uint8_t* w2, const uint8_t* s2,
    int D, int I, int blk_m, int blk_k,
    float swiglu_limit,
    __hip_bfloat16* d_inter_scratch,
    float* d_accum_f32,
    hipStream_t stream)
{
    int threads = 128;
    int warps = threads >> 5;

    int blocks_i = (I + warps - 1) / warps;
    k_fp8_shared_swiglu_inter<<<blocks_i, threads, 0, stream>>>(
        x, w1, s1, w3, s3, swiglu_limit, d_inter_scratch, I, D, blk_m, blk_k);

    int blocks_d = (D + warps - 1) / warps;
    k_fp8_shared_down_accum<<<blocks_d, threads, 0, stream>>>(
        d_inter_scratch, w2, s2, d_accum_f32, D, I, blk_m, blk_k);
}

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
    hipStream_t stream)
{
    int coff = overlap ? 2 : 1;
    int out_dim = coff * head_dim;

    // Use d_kv_state scratch area or temporary space for GEMV results
    // We launch BF16 GEMV for kv and sc into the target row of kv_state/score_state
    int slot_in_win = pos % ratio;
    int dst_row = (overlap ? ratio : 0) + slot_in_win;
    float* dst_kv = d_kv_state + (int64_t)dst_row * out_dim;
    float* dst_sc = d_score_state + (int64_t)dst_row * out_dim;

    dsv4_bf16_gemv_f32out(d_x_norm, d_wkv, dst_kv, out_dim, D, stream);
    dsv4_bf16_gemv_f32out(d_x_norm, d_wgate, dst_sc, out_dim, D, stream);

    // Add APE to score_state
    const float* ape_row = d_ape + (int64_t)slot_in_win * out_dim;
    int threads = 256;
    int blocks = (out_dim + threads - 1) / threads;
    k_compressor_add_ape_write_state<<<blocks, threads, 0, stream>>>(
        dst_kv, dst_sc, ape_row, d_kv_state, d_score_state, dst_row, out_dim);

    bool should_compress = ((pos + 1) % ratio) == 0;
    if (!should_compress) return;

    // Pool directly into target BF16 slice (zero aliasing with d_score_state!)
    int comp_slot = pos / ratio;
    __hip_bfloat16* d_dst_slice = d_kv_cache_dst + (int64_t)comp_slot * head_dim;
    int win_len = overlap ? (2 * ratio) : ratio;
    int pool_blocks = (head_dim + threads - 1) / threads;

    k_compressor_pool_bf16<<<pool_blocks, threads, 0, stream>>>(
        d_kv_state, d_score_state, d_dst_slice, head_dim, ratio, out_dim, win_len, overlap);

    if (overlap) {
        int total = ratio * out_dim;
        int shift_blocks = (total + threads - 1) / threads;
        k_compressor_shift_overlap<<<shift_blocks, threads, 0, stream>>>(
            d_kv_state, d_score_state, ratio, out_dim);
    }

    // RMSNorm on d_dst_slice in-place
    dsv4_rmsnorm_bf16(d_dst_slice, d_norm_w, d_dst_slice, 1, head_dim, norm_eps, stream);

    // RoPE on output tail
    int rope_pos = pos + 1 - ratio;
    dsv4_rope_inplace(d_dst_slice, d_cos, d_sin, 1, head_dim, rope_head_dim, rope_pos, false, stream);

    // Optional Fast Walsh-Hadamard Transform
    if (rotate) {
        dsv4_walsh_hadamard_inplace(d_dst_slice, 1, head_dim, stream);
    }
}

void dsv4_indexer_score_topk(
    const __hip_bfloat16* d_q,
    const __hip_bfloat16* d_kv_cache,
    const float* d_weights,
    float* d_scores_scratch,
    int32_t* d_topk_idxs_out,
    int n_heads, int head_dim, int n_comp, int topk, int kv_index_offset,
    hipStream_t stream)
{
    if (n_comp <= 0) return;

    int k = (topk < n_comp) ? topk : n_comp;
    if (k <= 0) return;

    k_indexer_score_tokens<<<n_comp, 128, 0, stream>>>(
        d_q, d_kv_cache, d_weights, d_scores_scratch,
        n_heads, head_dim, n_comp);

    k_indexer_topk_deterministic<<<1, 1, 0, stream>>>(
        d_scores_scratch, d_topk_idxs_out, n_comp, k, kv_index_offset);
}

void dsv4_sparse_mla_attn_sink(
    const __hip_bfloat16* d_q,
    const __hip_bfloat16* d_kv_cache,
    const int32_t* d_topk_idxs,
    const float* d_attn_sink,
    const float* d_cos,
    const float* d_sin,
    __hip_bfloat16* d_out,
    int H, int HD, int RD, int n_attend, int pos,
    hipStream_t stream)
{
    int threads = 256;
    size_t smem_bytes = HD * sizeof(float);
    k_sparse_mla_attn_sink<<<H, threads, smem_bytes, stream>>>(
        d_q, d_kv_cache, d_topk_idxs, d_attn_sink, d_cos, d_sin,
        d_out, H, HD, RD, n_attend, pos);
}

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
    hipStream_t stream)
{
    size_t smem_bytes = (size_t)(2 * n_experts) * sizeof(float);
    k_router_sqrtsoftplus_topk<<<1, 256, smem_bytes, stream>>>(
        d_logits, d_bias, d_tid2eid, token_id, d_eids, d_ewts,
        n_experts, topk, routed_scaling_factor, norm_topk_prob);
}

void dsv4_f32_to_bf16(const float* src, __hip_bfloat16* dst, int n, hipStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_f32_to_bf16<<<blocks, threads, 0, stream>>>(src, dst, n);
}

void dsv4_zero_f32(float* dst, int n, hipStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_zero_f32<<<blocks, threads, 0, stream>>>(dst, n);
}

void dsv4_add_vec_f32(float* dst, const float* src, int n, hipStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_add_vec_f32<<<blocks, threads, 0, stream>>>(dst, src, n);
}

} // namespace ink
