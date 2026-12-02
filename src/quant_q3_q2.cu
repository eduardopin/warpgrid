#include "quant_q3_q2.cuh"
#include <cuda_fp8.h>
#include <cmath>

namespace ink {

namespace {

__device__ __forceinline__ float warp_reduce_sum_q(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float safe_tanh_q(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return tanhf(x);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __forceinline__ float e2m1_nib_q(uint32_t n) {
    uint32_t sign = (n & 8u) << 28;
    uint32_t mag3 = n & 7u;
    uint32_t e = mag3 >> 1;
    uint32_t m = mag3 & 1u;
    uint32_t bits = (e == 0u) ? (m ? 0x3F000000u : 0u)
                              : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(sign | bits);
}
#endif

__device__ __forceinline__ float2 e2m1x2_q(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2;
    asm("{\n\t"
        ".reg .b8 b;\n\t"
        "cvt.u8.u32 b, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n\t"
        "}"
        : "=r"(h2) : "r"(byte_val));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(e2m1_nib_q(byte_val & 0xFu), e2m1_nib_q((byte_val >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float e4m3_to_f32_q(uint8_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(h));
}

__device__ __forceinline__ float ue8m0_to_f32_q(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    return __uint_as_float(uint32_t(e) << 23);
}

__device__ __forceinline__ float4 load_bf16x4_f32(const __nv_bfloat16* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// ============================================================================
// 1. Rowwise FP8 E4M3 -> BF16 dequant (for --low-mem cuBLAS dense prefill)
// ============================================================================

__global__ void dequant_fp8_rowwise_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols)
{
    int r = blockIdx.y;
    int c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (r >= rows || c4 >= cols) return;
    float sc = w_sc[r];
    int64_t off = (int64_t)r * cols + c4;
    if (c4 + 4 <= cols) {
        uint32_t packed = *reinterpret_cast<const uint32_t*>(w_fp8 + off);
        __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(packed & 0xFFFFu), __NV_E4M3);
        __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(packed >> 16), __NV_E4M3);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        uint2 dst;
        dst.x = *reinterpret_cast<const uint32_t*>(&b0);
        dst.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(out + off) = dst;
    } else {
        for (int k = 0; c4 + k < cols; ++k) {
            out[off + k] = __float2bfloat16(e4m3_to_f32_q(w_fp8[off + k]) * sc);
        }
    }
}

// ============================================================================
// 2. Q3_G64 and Q2_G64 matrix dequant -> BF16 (for Tensor Core prefill)
// ============================================================================

__global__ void dequant_q3_matrix_kernel(
    const uint8_t* __restrict__ w_lo,
    const uint8_t* __restrict__ w_hi,
    const __half* __restrict__ w_sc,
    const __half* __restrict__ w_mn,
    int expert_idx,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols)
{
    int r = blockIdx.y;
    int q4 = blockIdx.x * blockDim.x + threadIdx.x; // 4 elements per thread
    int n_q4 = cols >> 2;
    if (r >= rows || q4 >= n_q4) return;

    int64_t row_abs = (int64_t)expert_idx * rows + r;
    int col = q4 << 2;
    int grp = col >> 6;
    float sc = __half2float(w_sc[row_abs * (cols >> 6) + grp]);
    float mn = __half2float(w_mn[row_abs * (cols >> 6) + grp]);

    uint32_t lo_b = w_lo[row_abs * n_q4 + q4];
    uint32_t hi_b = w_hi[row_abs * (cols >> 3) + (col >> 3)];
    uint32_t hb = (hi_b >> (col & 4)) & 0xFu;

    float v0 = fmaf((float)((lo_b & 3u) | ((hb & 1u) << 2)), sc, mn);
    float v1 = fmaf((float)(((lo_b >> 2) & 3u) | ((hb & 2u) << 1)), sc, mn);
    float v2 = fmaf((float)(((lo_b >> 4) & 3u) | (hb & 4u)), sc, mn);
    float v3 = fmaf((float)(((lo_b >> 6) & 3u) | ((hb & 8u) >> 1)), sc, mn);

    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    uint2 dst;
    dst.x = *reinterpret_cast<const uint32_t*>(&b0);
    dst.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(out + (int64_t)r * cols + col) = dst;
}

__global__ void dequant_q2_matrix_kernel(
    const uint8_t* __restrict__ w_u8,
    const __half* __restrict__ w_sc,
    const __half* __restrict__ w_mn,
    int expert_idx,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols)
{
    int r = blockIdx.y;
    int q4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n_q4 = cols >> 2;
    if (r >= rows || q4 >= n_q4) return;

    int64_t row_abs = (int64_t)expert_idx * rows + r;
    int col = q4 << 2;
    int grp = col >> 6;
    float sc = __half2float(w_sc[row_abs * (cols >> 6) + grp]);
    float mn = __half2float(w_mn[row_abs * (cols >> 6) + grp]);

    uint32_t lo_b = w_u8[row_abs * n_q4 + q4];
    float v0 = fmaf((float)(lo_b & 3u), sc, mn);
    float v1 = fmaf((float)((lo_b >> 2) & 3u), sc, mn);
    float v2 = fmaf((float)((lo_b >> 4) & 3u), sc, mn);
    float v3 = fmaf((float)((lo_b >> 6) & 3u), sc, mn);

    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    uint2 dst;
    dst.x = *reinterpret_cast<const uint32_t*>(&b0);
    dst.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(out + (int64_t)r * cols + col) = dst;
}

// ============================================================================
// 3. VRAM-resident Q3_G64 and Q2_G64 MoE kernels (bit-exact with Metal)
// ============================================================================

__global__ void moe_q3_w13_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w13_lo,
    const uint8_t* __restrict__ w13_hi,
    const __half* __restrict__ w13_scale,
    const __half* __restrict__ w13_min,
    float* __restrict__ act_out,
    int D, int inter, int K, float gate_cap, float up_cap)
{
    int tk = blockIdx.y;
    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_wts[tk];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + wid;
    if (j >= inter) return;

    int64_t lo_D = D >> 2;
    int64_t hi_D = D >> 3;
    int64_t g_D = D >> 6;
    int n_hg = D >> 5;
    int64_t exp_base = (int64_t)expert * (2 * inter);
    int64_t row_g = exp_base + 2 * j;
    int64_t row_u = row_g + 1;

    const uint2* wg_lo = reinterpret_cast<const uint2*>(w13_lo + row_g * lo_D);
    const uint2* wu_lo = reinterpret_cast<const uint2*>(w13_lo + row_u * lo_D);
    const uint32_t* wg_hi = reinterpret_cast<const uint32_t*>(w13_hi + row_g * hi_D);
    const uint32_t* wu_hi = reinterpret_cast<const uint32_t*>(w13_hi + row_u * hi_D);
    const __half* sg = w13_scale + row_g * g_D;
    const __half* mg = w13_min + row_g * g_D;
    const __half* su = w13_scale + row_u * g_D;
    const __half* mu = w13_min + row_u * g_D;
    const __nv_bfloat16* xr = x + (int64_t)t * D;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int hg = lane; hg < n_hg; hg += 32) {
        int grp = hg >> 1;
        float scg = __half2float(sg[grp]), mng = __half2float(mg[grp]);
        float scu = __half2float(su[grp]), mnu = __half2float(mu[grp]);
        uint2 bg = wg_lo[hg];
        uint2 bu = wu_lo[hg];
        uint32_t hg_bits = wg_hi[hg];
        uint32_t hu_bits = wu_hi[hg];
        float qg_x = 0.0f, qu_x = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pg = (h == 0) ? bg.x : bg.y;
            uint32_t pu = (h == 0) ? bu.x : bu.y;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 xv = load_bf16x4_f32(xr + (hg * 32 + h * 16 + q * 4));
                uint32_t bgb = (pg >> (q * 8)) & 0xFFu;
                uint32_t bub = (pu >> (q * 8)) & 0xFFu;
                uint32_t hgb = (hg_bits >> (h * 16 + q * 4)) & 0xFu;
                uint32_t hub = (hu_bits >> (h * 16 + q * 4)) & 0xFu;

                qg_x += (float)((bgb & 3u) | ((hgb & 1u) << 2)) * xv.x
                      + (float)(((bgb >> 2) & 3u) | ((hgb & 2u) << 1)) * xv.y
                      + (float)(((bgb >> 4) & 3u) | (hgb & 4u)) * xv.z
                      + (float)(((bgb >> 6) & 3u) | ((hgb & 8u) >> 1)) * xv.w;
                qu_x += (float)((bub & 3u) | ((hub & 1u) << 2)) * xv.x
                      + (float)(((bub >> 2) & 3u) | ((hub & 2u) << 1)) * xv.y
                      + (float)(((bub >> 4) & 3u) | (hub & 4u)) * xv.z
                      + (float)(((bub >> 6) & 3u) | ((hub & 8u) >> 1)) * xv.w;
                sx += (xv.x + xv.y + xv.z + xv.w);
            }
        }
        acc_g = fmaf(qg_x, scg, fmaf(sx, mng, acc_g));
        acc_u = fmaf(qu_x, scu, fmaf(sx, mnu, acc_u));
    }
    acc_g = warp_reduce_sum_q(acc_g);
    acc_u = warp_reduce_sum_q(acc_u);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float gc = safe_tanh_q(acc_g / gate_cap) * gate_cap;
        float uc = safe_tanh_q(acc_u / up_cap) * up_cap;
        act_out[(int64_t)tk * inter + j] = __bfloat162float(__float2bfloat16((gc * sig * uc) * gamma));
    }
}

__global__ void moe_q3_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_lo,
    const uint8_t* __restrict__ w2_hi,
    const __half* __restrict__ w2_scale,
    const __half* __restrict__ w2_min,
    __nv_bfloat16* __restrict__ out,
    int D, int inter, int K)
{
    int t = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    int64_t lo_I = inter >> 2;
    int64_t hi_I = inter >> 3;
    int64_t g_I = inter >> 6;
    int n_hg = inter >> 5;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        int64_t row_idx = (int64_t)expert * D + d;
        const uint2* w2_l = reinterpret_cast<const uint2*>(w2_lo + row_idx * lo_I);
        const uint32_t* w2_h = reinterpret_cast<const uint32_t*>(w2_hi + row_idx * hi_I);
        const __half* s2r = w2_scale + row_idx * g_I;
        const __half* m2r = w2_min + row_idx * g_I;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);

        float acc = 0.0f;
        for (int hg = lane; hg < n_hg; hg += 32) {
            int grp = hg >> 1;
            float sc = __half2float(s2r[grp]), mn = __half2float(m2r[grp]);
            uint2 bw = w2_l[hg];
            uint32_t hw = w2_h[hg];
            float qa = 0.0f, sa = 0.0f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t pw = (h == 0) ? bw.x : bw.y;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float4 av = ar4[hg * 8 + h * 4 + q];
                    uint32_t b = (pw >> (q * 8)) & 0xFFu;
                    uint32_t hb = (hw >> (h * 16 + q * 4)) & 0xFu;
                    qa += (float)((b & 3u) | ((hb & 1u) << 2)) * av.x
                        + (float)(((b >> 2) & 3u) | ((hb & 2u) << 1)) * av.y
                        + (float)(((b >> 4) & 3u) | (hb & 4u)) * av.z
                        + (float)(((b >> 6) & 3u) | ((hb & 8u) >> 1)) * av.w;
                    sa += (av.x + av.y + av.z + av.w);
                }
            }
            acc = fmaf(qa, sc, fmaf(sa, mn, acc));
        }
        acc = warp_reduce_sum_q(acc);
        if (lane == 0) total += acc;
    }
    if (lane == 0) out[(int64_t)t * D + d] = __float2bfloat16(total);
}

__global__ void moe_q2_w13_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w13_u8,
    const __half* __restrict__ w13_scale,
    const __half* __restrict__ w13_min,
    float* __restrict__ act_out,
    int D, int inter, int K, float gate_cap, float up_cap)
{
    int tk = blockIdx.y;
    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_wts[tk];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + wid;
    if (j >= inter) return;

    int64_t q_D = D >> 2;
    int64_t g_D = D >> 6;
    int n_hg = D >> 5;
    int64_t exp_base = (int64_t)expert * (2 * inter);
    int64_t row_g = exp_base + 2 * j;
    int64_t row_u = row_g + 1;

    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_u8 + row_g * q_D);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_u8 + row_u * q_D);
    const __half* sg = w13_scale + row_g * g_D;
    const __half* mg = w13_min + row_g * g_D;
    const __half* su = w13_scale + row_u * g_D;
    const __half* mu = w13_min + row_u * g_D;
    const __nv_bfloat16* xr = x + (int64_t)t * D;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int hg = lane; hg < n_hg; hg += 32) {
        int grp = hg >> 1;
        float scg = __half2float(sg[grp]), mng = __half2float(mg[grp]);
        float scu = __half2float(su[grp]), mnu = __half2float(mu[grp]);
        uint2 bg = wg2[hg];
        uint2 bu = wu2[hg];
        float qg_x = 0.0f, qu_x = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pg = (h == 0) ? bg.x : bg.y;
            uint32_t pu = (h == 0) ? bu.x : bu.y;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 xv = load_bf16x4_f32(xr + (hg * 32 + h * 16 + q * 4));
                uint32_t bgb = (pg >> (q * 8)) & 0xFFu;
                uint32_t bub = (pu >> (q * 8)) & 0xFFu;
                qg_x += (float)(bgb & 3u) * xv.x + (float)((bgb >> 2) & 3u) * xv.y
                      + (float)((bgb >> 4) & 3u) * xv.z + (float)((bgb >> 6) & 3u) * xv.w;
                qu_x += (float)(bub & 3u) * xv.x + (float)((bub >> 2) & 3u) * xv.y
                      + (float)((bub >> 4) & 3u) * xv.z + (float)((bub >> 6) & 3u) * xv.w;
                sx += (xv.x + xv.y + xv.z + xv.w);
            }
        }
        acc_g = fmaf(qg_x, scg, fmaf(sx, mng, acc_g));
        acc_u = fmaf(qu_x, scu, fmaf(sx, mnu, acc_u));
    }
    acc_g = warp_reduce_sum_q(acc_g);
    acc_u = warp_reduce_sum_q(acc_u);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float gc = safe_tanh_q(acc_g / gate_cap) * gate_cap;
        float uc = safe_tanh_q(acc_u / up_cap) * up_cap;
        act_out[(int64_t)tk * inter + j] = __bfloat162float(__float2bfloat16((gc * sig * uc) * gamma));
    }
}

__global__ void moe_q2_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const __half* __restrict__ w2_scale,
    const __half* __restrict__ w2_min,
    __nv_bfloat16* __restrict__ out,
    int D, int inter, int K)
{
    int t = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    int64_t q_I = inter >> 2;
    int64_t g_I = inter >> 6;
    int n_hg = inter >> 5;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        int64_t row_idx = (int64_t)expert * D + d;
        const uint2* w2_2 = reinterpret_cast<const uint2*>(w2_u8 + row_idx * q_I);
        const __half* s2r = w2_scale + row_idx * g_I;
        const __half* m2r = w2_min + row_idx * g_I;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);

        float acc = 0.0f;
        for (int hg = lane; hg < n_hg; hg += 32) {
            int grp = hg >> 1;
            float sc = __half2float(s2r[grp]), mn = __half2float(m2r[grp]);
            uint2 bw = w2_2[hg];
            float qa = 0.0f, sa = 0.0f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t pw = (h == 0) ? bw.x : bw.y;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float4 av = ar4[hg * 8 + h * 4 + q];
                    uint32_t b = (pw >> (q * 8)) & 0xFFu;
                    qa += (float)(b & 3u) * av.x + (float)((b >> 2) & 3u) * av.y
                        + (float)((b >> 4) & 3u) * av.z + (float)((b >> 6) & 3u) * av.w;
                    sa += (av.x + av.y + av.z + av.w);
                }
            }
            acc = fmaf(qa, sc, fmaf(sa, mn, acc));
        }
        acc = warp_reduce_sum_q(acc);
        if (lane == 0) total += acc;
    }
    if (lane == 0) out[(int64_t)t * D + d] = __float2bfloat16(total);
}

// ============================================================================
// 4. Single-expert MoE kernels (TierManager cache slots + PCIe staging)
// ============================================================================

__global__ void moe_single_q3_w13_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ gammas,
    const uint8_t* __restrict__ w13_lo,
    const uint8_t* __restrict__ w13_hi,
    const __half* __restrict__ w13_scale,
    const __half* __restrict__ w13_min,
    float* __restrict__ act_out,
    int M, int D, int inter, float gate_cap, float up_cap)
{
    int m = blockIdx.y;
    if (m >= M) return;
    int t = tok_idx[m];
    float gamma = gammas[m];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + wid;
    if (j >= inter) return;

    int64_t lo_D = D >> 2;
    int64_t hi_D = D >> 3;
    int64_t g_D = D >> 6;
    int n_hg = D >> 5;
    int64_t row_g = 2 * j;
    int64_t row_u = row_g + 1;

    const uint2* wg_lo = reinterpret_cast<const uint2*>(w13_lo + row_g * lo_D);
    const uint2* wu_lo = reinterpret_cast<const uint2*>(w13_lo + row_u * lo_D);
    const uint32_t* wg_hi = reinterpret_cast<const uint32_t*>(w13_hi + row_g * hi_D);
    const uint32_t* wu_hi = reinterpret_cast<const uint32_t*>(w13_hi + row_u * hi_D);
    const __half* sg = w13_scale + row_g * g_D;
    const __half* mg = w13_min + row_g * g_D;
    const __half* su = w13_scale + row_u * g_D;
    const __half* mu = w13_min + row_u * g_D;
    const __nv_bfloat16* xr = x + (int64_t)t * D;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int hg = lane; hg < n_hg; hg += 32) {
        int grp = hg >> 1;
        float scg = __half2float(sg[grp]), mng = __half2float(mg[grp]);
        float scu = __half2float(su[grp]), mnu = __half2float(mu[grp]);
        uint2 bg = wg_lo[hg];
        uint2 bu = wu_lo[hg];
        uint32_t hg_bits = wg_hi[hg];
        uint32_t hu_bits = wu_hi[hg];
        float qg_x = 0.0f, qu_x = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pg = (h == 0) ? bg.x : bg.y;
            uint32_t pu = (h == 0) ? bu.x : bu.y;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 xv = load_bf16x4_f32(xr + (hg * 32 + h * 16 + q * 4));
                uint32_t bgb = (pg >> (q * 8)) & 0xFFu;
                uint32_t bub = (pu >> (q * 8)) & 0xFFu;
                uint32_t hgb = (hg_bits >> (h * 16 + q * 4)) & 0xFu;
                uint32_t hub = (hu_bits >> (h * 16 + q * 4)) & 0xFu;
                qg_x += (float)((bgb & 3u) | ((hgb & 1u) << 2)) * xv.x
                      + (float)(((bgb >> 2) & 3u) | ((hgb & 2u) << 1)) * xv.y
                      + (float)(((bgb >> 4) & 3u) | (hgb & 4u)) * xv.z
                      + (float)(((bgb >> 6) & 3u) | ((hgb & 8u) >> 1)) * xv.w;
                qu_x += (float)((bub & 3u) | ((hub & 1u) << 2)) * xv.x
                      + (float)(((bub >> 2) & 3u) | ((hub & 2u) << 1)) * xv.y
                      + (float)(((bub >> 4) & 3u) | (hub & 4u)) * xv.z
                      + (float)(((bub >> 6) & 3u) | ((hub & 8u) >> 1)) * xv.w;
                sx += (xv.x + xv.y + xv.z + xv.w);
            }
        }
        acc_g = fmaf(qg_x, scg, fmaf(sx, mng, acc_g));
        acc_u = fmaf(qu_x, scu, fmaf(sx, mnu, acc_u));
    }
    acc_g = warp_reduce_sum_q(acc_g);
    acc_u = warp_reduce_sum_q(acc_u);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float gc = safe_tanh_q(acc_g / gate_cap) * gate_cap;
        float uc = safe_tanh_q(acc_u / up_cap) * up_cap;
        act_out[(int64_t)m * inter + j] = __bfloat162float(__float2bfloat16((gc * sig * uc) * gamma));
    }
}

__global__ void moe_single_q3_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ tok_idx,
    const uint8_t* __restrict__ w2_lo,
    const uint8_t* __restrict__ w2_hi,
    const __half* __restrict__ w2_scale,
    const __half* __restrict__ w2_min,
    float* __restrict__ out_fp32,
    int M, int D, int inter)
{
    int m = blockIdx.y;
    if (m >= M) return;
    int t = tok_idx[m];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    int64_t lo_I = inter >> 2;
    int64_t hi_I = inter >> 3;
    int64_t g_I = inter >> 6;
    int n_hg = inter >> 5;

    const uint2* w2_l = reinterpret_cast<const uint2*>(w2_lo + (int64_t)d * lo_I);
    const uint32_t* w2_h = reinterpret_cast<const uint32_t*>(w2_hi + (int64_t)d * hi_I);
    const __half* s2r = w2_scale + (int64_t)d * g_I;
    const __half* m2r = w2_min + (int64_t)d * g_I;
    const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)m * inter);

    float acc = 0.0f;
    for (int hg = lane; hg < n_hg; hg += 32) {
        int grp = hg >> 1;
        float sc = __half2float(s2r[grp]), mn = __half2float(m2r[grp]);
        uint2 bw = w2_l[hg];
        uint32_t hw = w2_h[hg];
        float qa = 0.0f, sa = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pw = (h == 0) ? bw.x : bw.y;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 av = ar4[hg * 8 + h * 4 + q];
                uint32_t b = (pw >> (q * 8)) & 0xFFu;
                uint32_t hb = (hw >> (h * 16 + q * 4)) & 0xFu;
                qa += (float)((b & 3u) | ((hb & 1u) << 2)) * av.x
                    + (float)(((b >> 2) & 3u) | ((hb & 2u) << 1)) * av.y
                    + (float)(((b >> 4) & 3u) | (hb & 4u)) * av.z
                    + (float)(((b >> 6) & 3u) | ((hb & 8u) >> 1)) * av.w;
                sa += (av.x + av.y + av.z + av.w);
            }
        }
        acc = fmaf(qa, sc, fmaf(sa, mn, acc));
    }
    acc = warp_reduce_sum_q(acc);
    if (lane == 0) atomicAdd(&out_fp32[(int64_t)t * D + d], acc);
}

__global__ void moe_single_q2_w13_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ gammas,
    const uint8_t* __restrict__ w13_u8,
    const __half* __restrict__ w13_scale,
    const __half* __restrict__ w13_min,
    float* __restrict__ act_out,
    int M, int D, int inter, float gate_cap, float up_cap)
{
    int m = blockIdx.y;
    if (m >= M) return;
    int t = tok_idx[m];
    float gamma = gammas[m];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + wid;
    if (j >= inter) return;

    int64_t q_D = D >> 2;
    int64_t g_D = D >> 6;
    int n_hg = D >> 5;
    int64_t row_g = 2 * j;
    int64_t row_u = row_g + 1;

    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_u8 + row_g * q_D);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_u8 + row_u * q_D);
    const __half* sg = w13_scale + row_g * g_D;
    const __half* mg = w13_min + row_g * g_D;
    const __half* su = w13_scale + row_u * g_D;
    const __half* mu = w13_min + row_u * g_D;
    const __nv_bfloat16* xr = x + (int64_t)t * D;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int hg = lane; hg < n_hg; hg += 32) {
        int grp = hg >> 1;
        float scg = __half2float(sg[grp]), mng = __half2float(mg[grp]);
        float scu = __half2float(su[grp]), mnu = __half2float(mu[grp]);
        uint2 bg = wg2[hg];
        uint2 bu = wu2[hg];
        float qg_x = 0.0f, qu_x = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pg = (h == 0) ? bg.x : bg.y;
            uint32_t pu = (h == 0) ? bu.x : bu.y;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 xv = load_bf16x4_f32(xr + (hg * 32 + h * 16 + q * 4));
                uint32_t bgb = (pg >> (q * 8)) & 0xFFu;
                uint32_t bub = (pu >> (q * 8)) & 0xFFu;
                qg_x += (float)(bgb & 3u) * xv.x + (float)((bgb >> 2) & 3u) * xv.y
                      + (float)((bgb >> 4) & 3u) * xv.z + (float)((bgb >> 6) & 3u) * xv.w;
                qu_x += (float)(bub & 3u) * xv.x + (float)((bub >> 2) & 3u) * xv.y
                      + (float)((bub >> 4) & 3u) * xv.z + (float)((bub >> 6) & 3u) * xv.w;
                sx += (xv.x + xv.y + xv.z + xv.w);
            }
        }
        acc_g = fmaf(qg_x, scg, fmaf(sx, mng, acc_g));
        acc_u = fmaf(qu_x, scu, fmaf(sx, mnu, acc_u));
    }
    acc_g = warp_reduce_sum_q(acc_g);
    acc_u = warp_reduce_sum_q(acc_u);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float gc = safe_tanh_q(acc_g / gate_cap) * gate_cap;
        float uc = safe_tanh_q(acc_u / up_cap) * up_cap;
        act_out[(int64_t)m * inter + j] = __bfloat162float(__float2bfloat16((gc * sig * uc) * gamma));
    }
}

__global__ void moe_single_q2_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ tok_idx,
    const uint8_t* __restrict__ w2_u8,
    const __half* __restrict__ w2_scale,
    const __half* __restrict__ w2_min,
    float* __restrict__ out_fp32,
    int M, int D, int inter)
{
    int m = blockIdx.y;
    if (m >= M) return;
    int t = tok_idx[m];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    int64_t q_I = inter >> 2;
    int64_t g_I = inter >> 6;
    int n_hg = inter >> 5;

    const uint2* w2_2 = reinterpret_cast<const uint2*>(w2_u8 + (int64_t)d * q_I);
    const __half* s2r = w2_scale + (int64_t)d * g_I;
    const __half* m2r = w2_min + (int64_t)d * g_I;
    const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)m * inter);

    float acc = 0.0f;
    for (int hg = lane; hg < n_hg; hg += 32) {
        int grp = hg >> 1;
        float sc = __half2float(s2r[grp]), mn = __half2float(m2r[grp]);
        uint2 bw = w2_2[hg];
        float qa = 0.0f, sa = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pw = (h == 0) ? bw.x : bw.y;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 av = ar4[hg * 8 + h * 4 + q];
                uint32_t b = (pw >> (q * 8)) & 0xFFu;
                qa += (float)(b & 3u) * av.x + (float)((b >> 2) & 3u) * av.y
                    + (float)((b >> 4) & 3u) * av.z + (float)((b >> 6) & 3u) * av.w;
                sa += (av.x + av.y + av.z + av.w);
            }
        }
        acc = fmaf(qa, sc, fmaf(sa, mn, acc));
    }
    acc = warp_reduce_sum_q(acc);
    if (lane == 0) atomicAdd(&out_fp32[(int64_t)t * D + d], acc);
}

__global__ void moe_single_nvfp4_w13_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ gammas,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    float gscale,
    float* __restrict__ act_out,
    int M, int D, int inter, float gate_cap, float up_cap)
{
    int m = blockIdx.y;
    if (m >= M) return;
    int t = tok_idx[m];
    float gamma = gammas[m];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + wid;
    if (j >= inter) return;

    int64_t half_D = D >> 1;
    int64_t sb_D = D >> 4;
    int64_t row_g = 2 * j;
    int64_t row_u = row_g + 1;

    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_u8 + row_g * half_D);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_u8 + row_u * half_D);
    const uint8_t* sg = w13_scale + row_g * sb_D;
    const uint8_t* su = w13_scale + row_u * sb_D;
    const __nv_bfloat16* xr = x + (int64_t)t * D;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int blk = lane; blk < (int)sb_D; blk += 32) {
        float scg = e4m3_to_f32_q(sg[blk]);
        float scu = e4m3_to_f32_q(su[blk]);
        uint2 bg = wg2[blk];
        uint2 bu = wu2[blk];
        float lg = 0.0f, lu = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pg = (h == 0) ? bg.x : bg.y;
            uint32_t pu = (h == 0) ? bu.x : bu.y;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float2 gf = e2m1x2_q((pg >> (b * 8)) & 0xFFu);
                float2 uf = e2m1x2_q((pu >> (b * 8)) & 0xFFu);
                int col = blk * 16 + h * 8 + b * 2;
                float x0 = __bfloat162float(xr[col]);
                float x1 = __bfloat162float(xr[col + 1]);
                lg = fmaf(gf.x, x0, fmaf(gf.y, x1, lg));
                lu = fmaf(uf.x, x0, fmaf(uf.y, x1, lu));
            }
        }
        acc_g = fmaf(lg, scg, acc_g);
        acc_u = fmaf(lu, scu, acc_u);
    }
    acc_g = warp_reduce_sum_q(acc_g) * gscale;
    acc_u = warp_reduce_sum_q(acc_u) * gscale;
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float gc = safe_tanh_q(acc_g / gate_cap) * gate_cap;
        float uc = safe_tanh_q(acc_u / up_cap) * up_cap;
        act_out[(int64_t)m * inter + j] = __bfloat162float(__float2bfloat16((gc * sig * uc) * gamma));
    }
}

__global__ void moe_single_nvfp4_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ tok_idx,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    float gscale,
    float* __restrict__ out_fp32,
    int M, int D, int inter)
{
    int m = blockIdx.y;
    if (m >= M) return;
    int t = tok_idx[m];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    int64_t half_I = inter >> 1;
    int64_t sb_I = inter >> 4;
    const uint2* w2p = reinterpret_cast<const uint2*>(w2_u8 + (int64_t)d * half_I);
    const uint8_t* s2r = w2_scale + (int64_t)d * sb_I;
    const float* ar = act_in + (int64_t)m * inter;

    float acc = 0.0f;
    for (int blk = lane; blk < (int)sb_I; blk += 32) {
        float sc = e4m3_to_f32_q(s2r[blk]);
        uint2 bw = w2p[blk];
        float loc = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pw = (h == 0) ? bw.x : bw.y;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float2 wf = e2m1x2_q((pw >> (b * 8)) & 0xFFu);
                int c = blk * 16 + h * 8 + b * 2;
                loc = fmaf(wf.x, ar[c], fmaf(wf.y, ar[c + 1], loc));
            }
        }
        acc = fmaf(loc, sc, acc);
    }
    acc = warp_reduce_sum_q(acc) * gscale;
    if (lane == 0) atomicAdd(&out_fp32[(int64_t)t * D + d], acc);
}

__global__ void moe_single_mxfp8_w13_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ gammas,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    float* __restrict__ act_out,
    int M, int D, int inter, float gate_cap, float up_cap)
{
    int m = blockIdx.y;
    if (m >= M) return;
    int t = tok_idx[m];
    float gamma = gammas[m];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + wid;
    if (j >= inter) return;

    int sb_D = D >> 5;
    int64_t row_g = 2 * j;
    int64_t row_u = row_g + 1;
    const uint8_t* wg = w13_u8 + row_g * D;
    const uint8_t* wu = w13_u8 + row_u * D;
    const uint8_t* sg = w13_scale + row_g * sb_D;
    const uint8_t* su = w13_scale + row_u * sb_D;
    const __nv_bfloat16* xr = x + (int64_t)t * D;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int blk = lane; blk < sb_D; blk += 32) {
        float scg = ue8m0_to_f32_q(sg[blk]);
        float scu = ue8m0_to_f32_q(su[blk]);
        float lg = 0.0f, lu = 0.0f;
        int base = blk * 32;
        for (int k = 0; k < 32; ++k) {
            float xv = __bfloat162float(xr[base + k]);
            lg = fmaf(e4m3_to_f32_q(wg[base + k]), xv, lg);
            lu = fmaf(e4m3_to_f32_q(wu[base + k]), xv, lu);
        }
        acc_g = fmaf(lg, scg, acc_g);
        acc_u = fmaf(lu, scu, acc_u);
    }
    acc_g = warp_reduce_sum_q(acc_g);
    acc_u = warp_reduce_sum_q(acc_u);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float gc = safe_tanh_q(acc_g / gate_cap) * gate_cap;
        float uc = safe_tanh_q(acc_u / up_cap) * up_cap;
        act_out[(int64_t)m * inter + j] = __bfloat162float(__float2bfloat16((gc * sig * uc) * gamma));
    }
}

__global__ void moe_single_mxfp8_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ tok_idx,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ out_fp32,
    int M, int D, int inter)
{
    int m = blockIdx.y;
    if (m >= M) return;
    int t = tok_idx[m];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + wid;
    if (d >= D) return;

    int sb_I = inter >> 5;
    const uint8_t* w2r = w2_u8 + (int64_t)d * inter;
    const uint8_t* s2r = w2_scale + (int64_t)d * sb_I;
    const float* ar = act_in + (int64_t)m * inter;

    float acc = 0.0f;
    for (int blk = lane; blk < sb_I; blk += 32) {
        float sc = ue8m0_to_f32_q(s2r[blk]);
        float loc = 0.0f;
        int base = blk * 32;
        for (int k = 0; k < 32; ++k) {
            loc = fmaf(e4m3_to_f32_q(w2r[base + k]), ar[base + k], loc);
        }
        acc = fmaf(loc, sc, acc);
    }
    acc = warp_reduce_sum_q(acc);
    if (lane == 0) atomicAdd(&out_fp32[(int64_t)t * D + d], acc);
}

__global__ void add_fp32_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

} // namespace

void launch_dequant_fp8_rowwise_to_bf16(
    const uint8_t* w_fp8, const float* w_sc, __nv_bfloat16* out,
    int rows, int cols, cudaStream_t stream)
{
    int n_c4 = (cols + 3) / 4;
    dim3 grid((n_c4 + 255) / 256, rows);
    dequant_fp8_rowwise_to_bf16_kernel<<<grid, 256, 0, stream>>>(w_fp8, w_sc, out, rows, cols);
}

void launch_dequant_q3_matrix(
    const uint8_t* w_lo, const uint8_t* w_hi, const __half* w_sc, const __half* w_mn,
    int expert_idx, __nv_bfloat16* out, int rows, int cols, cudaStream_t stream)
{
    int n_q4 = cols >> 2;
    dim3 grid((n_q4 + 255) / 256, rows);
    dequant_q3_matrix_kernel<<<grid, 256, 0, stream>>>(w_lo, w_hi, w_sc, w_mn, expert_idx, out, rows, cols);
}

void launch_dequant_q2_matrix(
    const uint8_t* w_u8, const __half* w_sc, const __half* w_mn,
    int expert_idx, __nv_bfloat16* out, int rows, int cols, cudaStream_t stream)
{
    int n_q4 = cols >> 2;
    dim3 grid((n_q4 + 255) / 256, rows);
    dequant_q2_matrix_kernel<<<grid, 256, 0, stream>>>(w_u8, w_sc, w_mn, expert_idx, out, rows, cols);
}

void launch_moe_q3(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_lo, const uint8_t* w13_hi, const __half* w13_scale, const __half* w13_min,
    const uint8_t* w2_lo, const uint8_t* w2_hi, const __half* w2_scale, const __half* w2_min,
    float* act_scratch, __nv_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, cudaStream_t stream)
{
    moe_q3_w13_kernel<<<dim3((inter + 3) / 4, T * K), 128, 0, stream>>>(
        x, topk_ids, topk_weights, w13_lo, w13_hi, w13_scale, w13_min,
        act_scratch, D, inter, K, gate_cap, up_cap);
    moe_q3_w2_kernel<<<dim3((D + 3) / 4, T), 128, 0, stream>>>(
        act_scratch, topk_ids, w2_lo, w2_hi, w2_scale, w2_min,
        out, D, inter, K);
}

void launch_moe_q2(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_u8, const __half* w13_scale, const __half* w13_min,
    const uint8_t* w2_u8, const __half* w2_scale, const __half* w2_min,
    float* act_scratch, __nv_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, cudaStream_t stream)
{
    moe_q2_w13_kernel<<<dim3((inter + 3) / 4, T * K), 128, 0, stream>>>(
        x, topk_ids, topk_weights, w13_u8, w13_scale, w13_min,
        act_scratch, D, inter, K, gate_cap, up_cap);
    moe_q2_w2_kernel<<<dim3((D + 3) / 4, T), 128, 0, stream>>>(
        act_scratch, topk_ids, w2_u8, w2_scale, w2_min,
        out, D, inter, K);
}

void launch_moe_single_expert_q3(
    const __nv_bfloat16* x, const int32_t* tok_idx, const float* gammas,
    const uint8_t* w13_lo, const uint8_t* w13_hi, const __half* w13_scale, const __half* w13_min,
    const uint8_t* w2_lo, const uint8_t* w2_hi, const __half* w2_scale, const __half* w2_min,
    float* act_scratch, float* out_fp32,
    int M, int D, int inter, float gate_cap, float up_cap, cudaStream_t stream)
{
    if (M <= 0) return;
    moe_single_q3_w13_kernel<<<dim3((inter + 3) / 4, M), 128, 0, stream>>>(
        x, tok_idx, gammas, w13_lo, w13_hi, w13_scale, w13_min, act_scratch, M, D, inter, gate_cap, up_cap);
    moe_single_q3_w2_kernel<<<dim3((D + 3) / 4, M), 128, 0, stream>>>(
        act_scratch, tok_idx, w2_lo, w2_hi, w2_scale, w2_min, out_fp32, M, D, inter);
}

void launch_moe_single_expert_q2(
    const __nv_bfloat16* x, const int32_t* tok_idx, const float* gammas,
    const uint8_t* w13_u8, const __half* w13_scale, const __half* w13_min,
    const uint8_t* w2_u8, const __half* w2_scale, const __half* w2_min,
    float* act_scratch, float* out_fp32,
    int M, int D, int inter, float gate_cap, float up_cap, cudaStream_t stream)
{
    if (M <= 0) return;
    moe_single_q2_w13_kernel<<<dim3((inter + 3) / 4, M), 128, 0, stream>>>(
        x, tok_idx, gammas, w13_u8, w13_scale, w13_min, act_scratch, M, D, inter, gate_cap, up_cap);
    moe_single_q2_w2_kernel<<<dim3((D + 3) / 4, M), 128, 0, stream>>>(
        act_scratch, tok_idx, w2_u8, w2_scale, w2_min, out_fp32, M, D, inter);
}

void launch_moe_single_expert_nvfp4(
    const __nv_bfloat16* x, const int32_t* tok_idx, const float* gammas,
    const uint8_t* w13_u8, const uint8_t* w13_scale, float w13_gscale,
    const uint8_t* w2_u8, const uint8_t* w2_scale, float w2_gscale,
    float* act_scratch, float* out_fp32,
    int M, int D, int inter, float gate_cap, float up_cap, cudaStream_t stream)
{
    if (M <= 0) return;
    moe_single_nvfp4_w13_kernel<<<dim3((inter + 3) / 4, M), 128, 0, stream>>>(
        x, tok_idx, gammas, w13_u8, w13_scale, w13_gscale, act_scratch, M, D, inter, gate_cap, up_cap);
    moe_single_nvfp4_w2_kernel<<<dim3((D + 3) / 4, M), 128, 0, stream>>>(
        act_scratch, tok_idx, w2_u8, w2_scale, w2_gscale, out_fp32, M, D, inter);
}

void launch_moe_single_expert_mxfp8(
    const __nv_bfloat16* x, const int32_t* tok_idx, const float* gammas,
    const uint8_t* w13_u8, const uint8_t* w13_scale,
    const uint8_t* w2_u8, const uint8_t* w2_scale,
    float* act_scratch, float* out_fp32,
    int M, int D, int inter, float gate_cap, float up_cap, cudaStream_t stream)
{
    if (M <= 0) return;
    moe_single_mxfp8_w13_kernel<<<dim3((inter + 3) / 4, M), 128, 0, stream>>>(
        x, tok_idx, gammas, w13_u8, w13_scale, act_scratch, M, D, inter, gate_cap, up_cap);
    moe_single_mxfp8_w2_kernel<<<dim3((D + 3) / 4, M), 128, 0, stream>>>(
        act_scratch, tok_idx, w2_u8, w2_scale, out_fp32, M, D, inter);
}

void launch_add_fp32_inplace(float* dst, const float* src, int n, cudaStream_t stream) {
    if (n <= 0) return;
    add_fp32_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, n);
}

} // namespace ink
