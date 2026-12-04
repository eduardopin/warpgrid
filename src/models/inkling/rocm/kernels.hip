#include "models/inkling/rocm/kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ink {

static bool has_wave64() {
    static int cached = -1;
    if (cached < 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            cached = (prop.warpSize == 64) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}

bool rocm_is_wave64() {
    return has_wave64();
}

__constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__constant__ float kE4M3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    return wg_wave_reduce_sum(v);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    return wg_wave_reduce_max(v);
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[64];
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = (blockDim.x + warpSize - 1) / warpSize;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float smem[64];
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = (blockDim.x + warpSize - 1) / warpSize;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = -3.402823466e38f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem[lane] : -3.402823466e38f;
        out = warp_reduce_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

typedef float f32x2_t __attribute__((ext_vector_type(2)));
typedef int i32x8_t __attribute__((ext_vector_type(8)));
typedef float f32x4_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint8_t f32_to_ue8m0_ceil(float amax) {
    if (!(amax > 0.0f)) return 127u;
    float need = amax * (1.0f / 448.0f);
    uint32_t u = __float_as_uint(need);
    int exp = (int)((u >> 23) & 0xFFu);
    if ((u & 0x7FFFFFu) != 0u) ++exp;
    if (exp < 1) exp = 1;
    if (exp > 253) exp = 253;
    return (uint8_t)exp;
}

__device__ __forceinline__ float ue8m0_inv_f32(uint8_t e) {
    int inv_exp = 254 - (int)e;
    if (inv_exp < 1) inv_exp = 1;
    if (inv_exp > 253) inv_exp = 253;
    return __uint_as_float((uint32_t)inv_exp << 23);
}

#if defined(__gfx950__)
__device__ __forceinline__ uint2 nvfp4_8_to_fp8x8_u2(uint32_t w4b, float scale) {
    f32x2_t v0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 0);
    f32x2_t v1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 1);
    f32x2_t v2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 2);
    f32x2_t v3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 3);
    uint32_t r0 = 0, r1 = 0;
    r0 = __builtin_amdgcn_cvt_pk_fp8_f32(v0[0] * scale, v0[1] * scale, r0, false);
    r0 = __builtin_amdgcn_cvt_pk_fp8_f32(v1[0] * scale, v1[1] * scale, r0, true);
    r1 = __builtin_amdgcn_cvt_pk_fp8_f32(v2[0] * scale, v2[1] * scale, r1, false);
    r1 = __builtin_amdgcn_cvt_pk_fp8_f32(v3[0] * scale, v3[1] * scale, r1, true);
    return make_uint2(r0, r1);
}
#endif

__device__ __forceinline__ float e2m1_to_f32_fast(uint32_t n) {
    uint32_t mag = n & 7u;
    uint32_t sign = (n & 8u) << 28;
    uint32_t bits = (mag == 0u) ? 0u
                  : (mag == 1u) ? 0x3F000000u
                  : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint32_t byte_val) {
#if defined(__gfx950__)
    f32x2_t v = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(byte_val, 1.0f, 0);
    return make_float2(v[0], v[1]);
#else
    return make_float2(e2m1_to_f32_fast(byte_val), e2m1_to_f32_fast(byte_val >> 4));
#endif
}

template <int Sel>
__device__ __forceinline__ float2 e2m1x2_from_u32(uint32_t word) {
#if defined(__gfx950__)
    f32x2_t v = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(word, 1.0f, Sel);
    return make_float2(v[0], v[1]);
#else
    uint32_t byte_val = (word >> (Sel * 8)) & 0xFFu;
    return make_float2(e2m1_to_f32_fast(byte_val), e2m1_to_f32_fast(byte_val >> 4));
#endif
}

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    uint32_t ra = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
    uint32_t rb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) & 0xFFFF0000u;
    return ra | rb;
}

__device__ __forceinline__ uint4 nvfp4_8_to_bf16x8_u4(uint32_t w4b, float bs) {
    float2 f0 = e2m1x2_from_u32<0>(w4b);
    float2 f1 = e2m1x2_from_u32<1>(w4b);
    float2 f2 = e2m1x2_from_u32<2>(w4b);
    float2 f3 = e2m1x2_from_u32<3>(w4b);
    return make_uint4(
        f32x2_to_bf16x2_u32(f0.x * bs, f0.y * bs),
        f32x2_to_bf16x2_u32(f1.x * bs, f1.y * bs),
        f32x2_to_bf16x2_u32(f2.x * bs, f2.y * bs),
        f32x2_to_bf16x2_u32(f3.x * bs, f3.y * bs));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
#if defined(__gfx950__)
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return __builtin_amdgcn_cvt_f32_fp8((uint32_t)b, 0);
#else
    uint32_t u = (uint32_t)b;
    uint32_t ab = u & 0x7Fu;
    uint32_t sign = (u & 0x80u) << 24;
    if (ab == 0x7Fu) return 0.0f;
    if (ab < 8u) {
        float sub = (float)ab * 0.001953125f;
        return __uint_as_float(__float_as_uint(sub) | sign);
    }
    uint32_t exp = (ab >> 3) + 120u;
    uint32_t mant = (ab & 7u) << 20;
    return __uint_as_float(sign | (exp << 23) | mant);
#endif
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < 0.0009765625f) return sign;
    if (ax < 0.015625f) {
        int m = (int)lrintf(ax * 512.0f);
        if (m < 0) m = 0;
        if (m > 8) m = 8;
        return (uint8_t)(sign | (uint8_t)m);
    }
    uint32_t ab = bits & 0x7FFFFFFFu;
    int exp = (int)((ab >> 23) & 0xFFu) - 127 + 7;
    uint32_t frac = ab & 0x7FFFFFu;
    uint32_t round_bit = 1u << 19;
    uint32_t sticky = frac & ((1u << 19) - 1u);
    uint32_t mant = frac >> 20;
    if ((frac & round_bit) && (sticky || (mant & 1u))) {
        ++mant;
        if (mant == 8u) {
            mant = 0u;
            ++exp;
        }
    }
    if (exp >= 15 && mant >= 7u) return (uint8_t)(sign | 0x7Eu);
    if (exp <= 0) return sign;
    return (uint8_t)(sign | ((uint8_t)exp << 3) | (uint8_t)mant);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    uint32_t bits = uint32_t(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int64_t paged_kv_pos(const int32_t* __restrict__ block_table, int pos) {
    return block_table ? ((int64_t)block_table[pos >> 6] * 64 + (pos & 63)) : (int64_t)pos;
}

__global__ void embed_norm_kernel(
    const int32_t* __restrict__ token_ids,
    const __hip_bfloat16* __restrict__ embed_w,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = token_ids[t];
    const __hip_bfloat16* src = embed_w + (int64_t)tok * D;
    __hip_bfloat16* dst = out + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]) * rstd * __bfloat162float(norm_w[d]);
        dst[d] = __float2bfloat16(v);
    }
}

void launch_embed_norm(
    const int32_t* token_ids, const __hip_bfloat16* embed_w,
    const __hip_bfloat16* norm_w, __hip_bfloat16* out,
    int T, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(embed_norm_kernel, dim3(T), dim3(256), 0, stream,
                       token_ids, embed_w, norm_w, out, T, D, eps);
}

__global__ void rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const __hip_bfloat16* src = x + (int64_t)t * D;
    __hip_bfloat16* dst = out + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]) * rstd * __bfloat162float(w[d]);
        dst[d] = __float2bfloat16(v);
    }
}

void launch_rmsnorm(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int T, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(rmsnorm_kernel, dim3(T), dim3(256), 0, stream, x, w, out, T, D, eps);
}

__global__ void add_bf16_kernel(
    const __hip_bfloat16* __restrict__ a,
    const __hip_bfloat16* __restrict__ b,
    __hip_bfloat16* __restrict__ out,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

void launch_add_bf16(
    const __hip_bfloat16* a, const __hip_bfloat16* b, __hip_bfloat16* out,
    int N, hipStream_t stream)
{
    hipLaunchKernelGGL(add_bf16_kernel, dim3((N + 255) / 256), dim3(256), 0, stream, a, b, out, N);
}

__global__ void split_qrgs_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ sinks,
    int T, int q_dim, int r_dim, int n_heads, int row_stride)
{
    int total = 2 * q_dim + r_dim + n_heads;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= total) return;
    __hip_bfloat16 v = qrgs[(int64_t)t * row_stride + col];
    if (col < q_dim) {
        Q[(int64_t)t * q_dim + col] = v;
    } else if (col < q_dim + r_dim) {
        R[(int64_t)t * r_dim + (col - q_dim)] = v;
    } else if (col < 2 * q_dim + r_dim) {
        gate[(int64_t)t * q_dim + (col - q_dim - r_dim)] = v;
    } else {
        sinks[(int64_t)t * n_heads + (col - 2 * q_dim - r_dim)] = v;
    }
}

void launch_split_qrgs(
    const __hip_bfloat16* qrgs,
    __hip_bfloat16* Q, __hip_bfloat16* R, __hip_bfloat16* gate, __hip_bfloat16* sinks,
    int T, int q_dim, int r_dim, int n_heads, hipStream_t stream, int row_stride)
{
    int total = 2 * q_dim + r_dim + n_heads;
    int stride = (row_stride > 0) ? row_stride : total;
    hipLaunchKernelGGL(split_qrgs_kernel, dim3((total + 255) / 256, T), dim3(256), 0, stream,
                       qrgs, Q, R, gate, sinks, T, q_dim, r_dim, n_heads, stride);
}

__global__ void split_kv_kernel(
    const __hip_bfloat16* __restrict__ kv,
    __hip_bfloat16* __restrict__ K,
    __hip_bfloat16* __restrict__ V,
    int T, int kv_dim)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= 2 * kv_dim) return;
    __hip_bfloat16 v = kv[(int64_t)t * (2 * kv_dim) + col];
    if (col < kv_dim) K[(int64_t)t * kv_dim + col] = v;
    else V[(int64_t)t * kv_dim + (col - kv_dim)] = v;
}

void launch_split_kv(
    const __hip_bfloat16* kv, __hip_bfloat16* K, __hip_bfloat16* V,
    int T, int kv_dim, hipStream_t stream)
{
    hipLaunchKernelGGL(split_kv_kernel, dim3((2 * kv_dim + 255) / 256, T), dim3(256), 0, stream,
                       kv, K, V, T, kv_dim);
}

__global__ void attn_res_kernel(
    const __hip_bfloat16* __restrict__ stack,
    int num_stack,
    int stack_stride,
    const __hip_bfloat16* __restrict__ last,
    const __hip_bfloat16* __restrict__ addend,
    const float* __restrict__ queries,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int T, int D, float eps)
{
    int q_idx = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    const float* q_ptr = queries + (int64_t)q_idx * D;
    int64_t row_off = (int64_t)t * D;
    int N = num_stack + 1;

    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = blockDim.x / warpSize;

    __shared__ float s_red[8][32];
    __shared__ float s_weights[16];

    bool vec4 = ((D & 3) == 0);
    int D4 = D >> 2;

    if (vec4 && N <= 16) {
        const float4* q4 = reinterpret_cast<const float4*>(q_ptr);
        const uint2* add4 = addend ? reinterpret_cast<const uint2*>(addend + row_off) : nullptr;
        for (int n = 0; n < N; ++n) {
            const uint2* src4 = reinterpret_cast<const uint2*>(
                (n < num_stack) ? (stack + (int64_t)n * stack_stride + row_off) : (last + row_off));
            bool do_add = (n == num_stack && add4 != nullptr);
            float ss = 0.0f;
            float dt = 0.0f;
            for (int i = threadIdx.x; i < D4; i += blockDim.x) {
                float4 qv = q4[i];
                uint2 sv = src4[i];
                float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                if (do_add) {
                    uint2 av = add4[i];
                    float2 a01 = bf16x2_u32_to_f32x2(av.x);
                    float2 a23 = bf16x2_u32_to_f32x2(av.y);
                    v01.x += a01.x; v01.y += a01.y;
                    v23.x += a23.x; v23.y += a23.y;
                }
                ss = fmaf(v01.x, v01.x, fmaf(v01.y, v01.y, fmaf(v23.x, v23.x, fmaf(v23.y, v23.y, ss))));
                dt = fmaf(qv.x, v01.x, fmaf(qv.y, v01.y, fmaf(qv.z, v23.x, fmaf(qv.w, v23.y, dt))));
            }
            float ss_w = warp_reduce_sum(ss);
            float dt_w = warp_reduce_sum(dt);
            if (lane == 0) {
                s_red[wid][n] = ss_w;
                s_red[wid][16 + n] = dt_w;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float logits[16];
            float inv_rms[16];
            float max_l = -3.402823466e38f;
            for (int n = 0; n < N; ++n) {
                float ss = 0.0f;
                float dt = 0.0f;
                for (int w = 0; w < nwarps; ++w) {
                    ss += s_red[w][n];
                    dt += s_red[w][16 + n];
                }
                float rstd = rsqrtf(ss / (float)D + 1e-6f);
                inv_rms[n] = rstd;
                float l = dt * rstd;
                logits[n] = l;
                if (l > max_l) max_l = l;
            }
            float sum_e = 0.0f;
            for (int n = 0; n < N; ++n) {
                float e = expf(logits[n] - max_l);
                s_weights[n] = e;
                sum_e += e;
            }
            float inv_sum = 1.0f / sum_e;
            for (int n = 0; n < N; ++n) s_weights[n] = s_weights[n] * inv_sum * inv_rms[n];
        }
        __syncthreads();
    } else {
        __shared__ float s_logits[16];
        __shared__ float s_inv_rms[16];
        for (int n = 0; n < N; ++n) {
            const __hip_bfloat16* src = (n < num_stack)
                ? (stack + (int64_t)n * stack_stride + row_off)
                : (last + row_off);
            const __hip_bfloat16* add = (n == num_stack && addend) ? (addend + row_off) : nullptr;
            float sum_sq = 0.0f;
            float dot = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float v = __bfloat162float(src[d]);
                if (add) v += __bfloat162float(add[d]);
                sum_sq = fmaf(v, v, sum_sq);
                dot = fmaf(q_ptr[d], v, dot);
            }
            sum_sq = block_reduce_sum(sum_sq);
            dot = block_reduce_sum(dot);
            if (threadIdx.x == 0) {
                float rstd = rsqrtf(sum_sq / (float)D + 1e-6f);
                s_inv_rms[n] = rstd;
                s_logits[n] = dot * rstd;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float max_l = s_logits[0];
            for (int n = 1; n < N; ++n) max_l = fmaxf(max_l, s_logits[n]);
            float sum_e = 0.0f;
            for (int n = 0; n < N; ++n) {
                float e = expf(s_logits[n] - max_l);
                s_weights[n] = e;
                sum_e += e;
            }
            float inv_sum = 1.0f / sum_e;
            for (int n = 0; n < N; ++n) s_weights[n] = s_weights[n] * inv_sum * s_inv_rms[n];
        }
        __syncthreads();
    }

    if (norm_w && out_bf16 && vec4 && D4 <= 256 * 4) {
        float4 acc_reg[4];
        int n_iter = 0;
        float out_ss = 0.0f;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int n = 0; n < N; ++n) {
                const uint2* src4 = reinterpret_cast<const uint2*>(
                    (n < num_stack) ? (stack + (int64_t)n * stack_stride + row_off) : (last + row_off));
                uint2 sv = src4[i];
                float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                if (n == num_stack && addend) {
                    uint2 av = reinterpret_cast<const uint2*>(addend + row_off)[i];
                    float2 a01 = bf16x2_u32_to_f32x2(av.x);
                    float2 a23 = bf16x2_u32_to_f32x2(av.y);
                    v01.x += a01.x; v01.y += a01.y;
                    v23.x += a23.x; v23.y += a23.y;
                }
                float wn = s_weights[n];
                acc.x = fmaf(wn, v01.x, acc.x);
                acc.y = fmaf(wn, v01.y, acc.y);
                acc.z = fmaf(wn, v23.x, acc.z);
                acc.w = fmaf(wn, v23.y, acc.w);
            }
            acc_reg[n_iter++] = acc;
            out_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_ss))));
        }
        out_ss = block_reduce_sum(out_ss);
        float rstd = rsqrtf(out_ss / (float)D + eps);
        const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w + (int64_t)q_idx * D);
        uint2* dst4 = reinterpret_cast<uint2*>(out_bf16 + ((int64_t)q_idx * T + t) * D);
        int k = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 acc = acc_reg[k++];
            uint2 nv = nw4[i];
            float2 n01 = bf16x2_u32_to_f32x2(nv.x);
            float2 n23 = bf16x2_u32_to_f32x2(nv.y);
            uint2 ov;
            ov.x = f32x2_to_bf16x2_u32(acc.x * rstd * n01.x, acc.y * rstd * n01.y);
            ov.y = f32x2_to_bf16x2_u32(acc.z * rstd * n23.x, acc.w * rstd * n23.y);
            dst4[i] = ov;
        }
    } else if (norm_w && out_bf16) {
        float out_ss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            out_ss = fmaf(acc, acc, out_ss);
        }
        out_ss = block_reduce_sum(out_ss);
        float rstd = rsqrtf(out_ss / (float)D + eps);
        const __hip_bfloat16* nw = norm_w + (int64_t)q_idx * D;
        __hip_bfloat16* dst = out_bf16 + ((int64_t)q_idx * T + t) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            dst[d] = __float2bfloat16(acc * rstd * __bfloat162float(nw[d]));
        }
    } else if (out_fp32) {
        if (vec4) {
            float4* dst4 = reinterpret_cast<float4*>(out_fp32 + ((int64_t)q_idx * T + t) * D);
            for (int i = threadIdx.x; i < D4; i += blockDim.x) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int n = 0; n < N; ++n) {
                    const uint2* src4 = reinterpret_cast<const uint2*>(
                        (n < num_stack) ? (stack + (int64_t)n * stack_stride + row_off) : (last + row_off));
                    uint2 sv = src4[i];
                    float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                    float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                    if (n == num_stack && addend) {
                        uint2 av = reinterpret_cast<const uint2*>(addend + row_off)[i];
                        float2 a01 = bf16x2_u32_to_f32x2(av.x);
                        float2 a23 = bf16x2_u32_to_f32x2(av.y);
                        v01.x += a01.x; v01.y += a01.y;
                        v23.x += a23.x; v23.y += a23.y;
                    }
                    float wn = s_weights[n];
                    acc.x = fmaf(wn, v01.x, acc.x);
                    acc.y = fmaf(wn, v01.y, acc.y);
                    acc.z = fmaf(wn, v23.x, acc.z);
                    acc.w = fmaf(wn, v23.y, acc.w);
                }
                dst4[i] = acc;
            }
        } else {
            float* dst = out_fp32 + ((int64_t)q_idx * T + t) * D;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float acc = 0.0f;
                for (int n = 0; n < N; ++n) {
                    const __hip_bfloat16* src = (n < num_stack)
                        ? (stack + (int64_t)n * stack_stride + row_off)
                        : (last + row_off);
                    float v = __bfloat162float(src[d]);
                    if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                    acc = fmaf(s_weights[n], v, acc);
                }
                dst[d] = acc;
            }
        }
    } else if (out_bf16) {
        __hip_bfloat16* dst = out_bf16 + ((int64_t)q_idx * T + t) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            dst[d] = __float2bfloat16(acc);
        }
    }
}

template <bool USE_LDS>
__global__ void attn_res_parN_wave64_kernel(
    const __hip_bfloat16* __restrict__ stack,
    int num_stack,
    int stack_stride,
    const __hip_bfloat16* __restrict__ last,
    const __hip_bfloat16* __restrict__ addend,
    const float* __restrict__ queries,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int T, int D, float eps,
    const float* __restrict__ pair_msg = nullptr,
    __hip_bfloat16* __restrict__ pair_out = nullptr)
{
    int q_idx = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    int N = num_stack + 1;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int D4 = D >> 2;
    int64_t row_off = (int64_t)t * D;

    __shared__ float s_logits[16];
    __shared__ float s_inv_rms[16];
    __shared__ float s_weights[16];
    __shared__ float s_red[16];
    __shared__ uint2 s_src[USE_LDS ? 8 : 1][USE_LDS ? 768 : 1];

    const bool use_lds = USE_LDS && (D4 <= 768 && (N + (addend ? 1 : 0)) <= 8);
    const float4* q4 = reinterpret_cast<const float4*>(queries + (int64_t)q_idx * D);
    const uint2* add4 = addend ? reinterpret_cast<const uint2*>(addend + row_off) : nullptr;

    if (wid < N) {
        const uint2* src4 = reinterpret_cast<const uint2*>(
            (wid < num_stack) ? (stack + (int64_t)wid * stack_stride + row_off) : (last + row_off));
        bool do_add = (wid == num_stack && add4 != nullptr);
        float ss = 0.0f;
        float dt = 0.0f;
        for (int i = lane; i < D4; i += 64) {
            float4 qv = q4[i];
            uint2 sv = src4[i];
            if (use_lds) s_src[wid][i] = sv;
            float2 v01 = bf16x2_u32_to_f32x2(sv.x);
            float2 v23 = bf16x2_u32_to_f32x2(sv.y);
            if (do_add) {
                uint2 av = add4[i];
                if (use_lds) s_src[N][i] = av;
                float2 a01 = bf16x2_u32_to_f32x2(av.x);
                float2 a23 = bf16x2_u32_to_f32x2(av.y);
                v01.x += a01.x; v01.y += a01.y;
                v23.x += a23.x; v23.y += a23.y;
            }
            ss = fmaf(v01.x, v01.x, fmaf(v01.y, v01.y, fmaf(v23.x, v23.x, fmaf(v23.y, v23.y, ss))));
            dt = fmaf(qv.x, v01.x, fmaf(qv.y, v01.y, fmaf(qv.z, v23.x, fmaf(qv.w, v23.y, dt))));
        }
        ss = warp_reduce_sum(ss);
        dt = warp_reduce_sum(dt);
        if (lane == 0) {
            float rstd = rsqrtf(ss / (float)D + 1e-6f);
            s_inv_rms[wid] = rstd;
            s_logits[wid] = dt * rstd;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float l = (lane < N) ? s_logits[lane] : -3.402823466e38f;
        float max_l = __shfl(warp_reduce_max(l), 0);
        float e = (lane < N) ? expf(l - max_l) : 0.0f;
        float sum_e = __shfl(warp_reduce_sum(e), 0);
        if (lane < N) s_weights[lane] = (e / sum_e) * s_inv_rms[lane];
    }
    __syncthreads();

    auto mix_at = [&](int i) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (use_lds) {
            for (int n = 0; n < N; ++n) {
                uint2 sv = s_src[n][i];
                float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                if (n == num_stack && add4) {
                    uint2 av = s_src[N][i];
                    float2 a01 = bf16x2_u32_to_f32x2(av.x);
                    float2 a23 = bf16x2_u32_to_f32x2(av.y);
                    v01.x += a01.x; v01.y += a01.y;
                    v23.x += a23.x; v23.y += a23.y;
                }
                float wn = s_weights[n];
                acc.x = fmaf(wn, v01.x, acc.x);
                acc.y = fmaf(wn, v01.y, acc.y);
                acc.z = fmaf(wn, v23.x, acc.z);
                acc.w = fmaf(wn, v23.y, acc.w);
            }
        } else {
            for (int n = 0; n < N; ++n) {
                const uint2* src4 = reinterpret_cast<const uint2*>(
                    (n < num_stack) ? (stack + (int64_t)n * stack_stride + row_off) : (last + row_off));
                uint2 sv = src4[i];
                float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                if (n == num_stack && add4) {
                    uint2 av = add4[i];
                    float2 a01 = bf16x2_u32_to_f32x2(av.x);
                    float2 a23 = bf16x2_u32_to_f32x2(av.y);
                    v01.x += a01.x; v01.y += a01.y;
                    v23.x += a23.x; v23.y += a23.y;
                }
                float wn = s_weights[n];
                acc.x = fmaf(wn, v01.x, acc.x);
                acc.y = fmaf(wn, v01.y, acc.y);
                acc.z = fmaf(wn, v23.x, acc.z);
                acc.w = fmaf(wn, v23.y, acc.w);
            }
        }
        return acc;
    };

    if (norm_w && out_bf16 && D4 <= nthreads * 8) {
        float4 acc_reg[8];
        int n_iter = 0;
        float out_ss = 0.0f;
        for (int i = tid; i < D4; i += nthreads) {
            float4 acc = mix_at(i);
            acc_reg[n_iter++] = acc;
            out_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_ss))));
        }
        out_ss = warp_reduce_sum(out_ss);
        if (lane == 0) s_red[wid] = out_ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < N; ++w) tot += s_red[w];
        float rstd = rsqrtf(tot / (float)D + eps);
        const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w + (int64_t)q_idx * D);
        uint2* dst4 = reinterpret_cast<uint2*>(out_bf16 + ((int64_t)q_idx * T + t) * D);
        int k = 0;
        for (int i = tid; i < D4; i += nthreads) {
            float4 acc = acc_reg[k++];
            uint2 nv = nw4[i];
            float2 n01 = bf16x2_u32_to_f32x2(nv.x);
            float2 n23 = bf16x2_u32_to_f32x2(nv.y);
            dst4[i] = make_uint2(
                f32x2_to_bf16x2_u32(acc.x * rstd * n01.x, acc.y * rstd * n01.y),
                f32x2_to_bf16x2_u32(acc.z * rstd * n23.x, acc.w * rstd * n23.y));
        }
    } else if (out_fp32) {
        float4* dst4 = reinterpret_cast<float4*>(out_fp32 + ((int64_t)q_idx * T + t) * D);
        if (pair_msg && pair_out && D4 <= nthreads * 8) {
            const float4* m4 = reinterpret_cast<const float4*>(pair_msg + ((int64_t)q_idx * T + t) * D);
            float4 d_reg[8], m_reg[8];
            int n_iter = 0;
            float d_ss = 0.0f, m_ss = 0.0f;
            for (int i = tid; i < D4; i += nthreads) {
                float4 acc = mix_at(i);
                dst4[i] = acc;
                float4 mv = m4[i];
                d_reg[n_iter] = acc;
                m_reg[n_iter] = mv;
                ++n_iter;
                d_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, d_ss))));
                m_ss = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, m_ss))));
            }
            d_ss = warp_reduce_sum(d_ss);
            m_ss = warp_reduce_sum(m_ss);
            if (lane == 0) {
                s_red[wid] = d_ss;
                s_logits[wid] = m_ss;
            }
            __syncthreads();
            float tot_d = 0.0f, tot_m = 0.0f;
            for (int w = 0; w < N; ++w) {
                tot_d += s_red[w];
                tot_m += s_logits[w];
            }
            float d_rstd = rsqrtf(tot_d / (float)D + 1e-6f);
            float m_rstd = rsqrtf(tot_m / (float)D + 1e-6f);
            __hip_bfloat16* po = pair_out + ((int64_t)q_idx * T + t) * (2 * D);
            uint2* op0 = reinterpret_cast<uint2*>(po);
            uint2* op1 = reinterpret_cast<uint2*>(po + D);
            int k = 0;
            for (int i = tid; i < D4; i += nthreads) {
                float4 dv = d_reg[k];
                float4 mv = m_reg[k++];
                op0[i] = make_uint2(f32x2_to_bf16x2_u32(dv.x * d_rstd, dv.y * d_rstd),
                                    f32x2_to_bf16x2_u32(dv.z * d_rstd, dv.w * d_rstd));
                op1[i] = make_uint2(f32x2_to_bf16x2_u32(mv.x * m_rstd, mv.y * m_rstd),
                                    f32x2_to_bf16x2_u32(mv.z * m_rstd, mv.w * m_rstd));
            }
        } else {
            for (int i = tid; i < D4; i += nthreads) {
                dst4[i] = mix_at(i);
            }
        }
    } else if (out_bf16) {
        uint2* dst4 = reinterpret_cast<uint2*>(out_bf16 + ((int64_t)q_idx * T + t) * D);
        for (int i = tid; i < D4; i += nthreads) {
            float4 acc = mix_at(i);
            dst4[i] = make_uint2(f32x2_to_bf16x2_u32(acc.x, acc.y), f32x2_to_bf16x2_u32(acc.z, acc.w));
        }
    }
}

void launch_attn_res(
    const __hip_bfloat16* stack, int num_stack, int stack_stride,
    const __hip_bfloat16* last, const __hip_bfloat16* addend,
    const float* queries, int num_q, const __hip_bfloat16* norm_w,
    __hip_bfloat16* out_bf16, float* out_fp32,
    int T, int D, float eps, hipStream_t stream,
    const float* pair_msg, __hip_bfloat16* pair_out)
{
    int N = num_stack + 1;
    if (has_wave64() && (D & 3) == 0 && N >= 2 && N <= 8 && D <= 4096) {
        if (T >= 64) {
            hipLaunchKernelGGL((attn_res_parN_wave64_kernel<false>), dim3(num_q, T), dim3(N * 64), 0, stream,
                               stack, num_stack, stack_stride, last, addend,
                               queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out);
        } else {
            hipLaunchKernelGGL((attn_res_parN_wave64_kernel<true>), dim3(num_q, T), dim3(N * 64), 0, stream,
                               stack, num_stack, stack_stride, last, addend,
                               queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out);
        }
        return;
    }
    hipLaunchKernelGGL(attn_res_kernel, dim3(num_q, T), dim3(256), 0, stream,
                       stack, num_stack, stack_stride, last, addend,
                       queries, norm_w, out_bf16, out_fp32, T, D, eps);
    if (pair_msg && pair_out && out_fp32) {
        for (int q = 0; q < num_q; ++q) {
            launch_pair_rms_norm(out_fp32 + (int64_t)q * T * D, pair_msg + (int64_t)q * T * D,
                                 pair_out + (int64_t)q * T * (2 * D), T, D, 1e-6f, stream);
        }
    }
}

__global__ void pair_rms_norm_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ message,
    __hip_bfloat16* __restrict__ pair_out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const float* dp = dest + (int64_t)t * D;
    const float* mp = message + (int64_t)t * D;
    __hip_bfloat16* op = pair_out + (int64_t)t * (2 * D);

    float d_ss = 0.0f, m_ss = 0.0f;
    if ((D & 3) == 0) {
        int D4 = D >> 2;
        const float4* d4 = reinterpret_cast<const float4*>(dp);
        const float4* m4 = reinterpret_cast<const float4*>(mp);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 dv = d4[i];
            float4 mv = m4[i];
            d_ss = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, fmaf(dv.z, dv.z, fmaf(dv.w, dv.w, d_ss))));
            m_ss = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, m_ss))));
        }
        d_ss = block_reduce_sum(d_ss);
        m_ss = block_reduce_sum(m_ss);
        float d_rstd = rsqrtf(d_ss / (float)D + eps);
        float m_rstd = rsqrtf(m_ss / (float)D + eps);
        uint2* op0 = reinterpret_cast<uint2*>(op);
        uint2* op1 = reinterpret_cast<uint2*>(op + D);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 dv = d4[i];
            float4 mv = m4[i];
            op0[i] = make_uint2(f32x2_to_bf16x2_u32(dv.x * d_rstd, dv.y * d_rstd),
                                f32x2_to_bf16x2_u32(dv.z * d_rstd, dv.w * d_rstd));
            op1[i] = make_uint2(f32x2_to_bf16x2_u32(mv.x * m_rstd, mv.y * m_rstd),
                                f32x2_to_bf16x2_u32(mv.z * m_rstd, mv.w * m_rstd));
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float dv = dp[d];
            float mv = mp[d];
            d_ss = fmaf(dv, dv, d_ss);
            m_ss = fmaf(mv, mv, m_ss);
        }
        d_ss = block_reduce_sum(d_ss);
        m_ss = block_reduce_sum(m_ss);
        float d_rstd = rsqrtf(d_ss / (float)D + eps);
        float m_rstd = rsqrtf(m_ss / (float)D + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            op[d] = __float2bfloat16(dp[d] * d_rstd);
            op[D + d] = __float2bfloat16(mp[d] * m_rstd);
        }
    }
}

void launch_pair_rms_norm(
    const float* dest, const float* message, __hip_bfloat16* pair_out,
    int T, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(pair_rms_norm_kernel, dim3(T), dim3(256), 0, stream,
                       dest, message, pair_out, T, D, eps);
}

__global__ void fused_ctrl_blend_rmsnorm_transposed_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain_w_T,
    const __hip_bfloat16* __restrict__ forget_w_T,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int rank, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_h[128];
    const __hip_bfloat16* hp = ctrl_h + (int64_t)t * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_h[r] = __bfloat162float(hp[r]);
    }
    __syncthreads();

    int D4 = D >> 2;
    const float4* dp4 = reinterpret_cast<const float4*>(dest + (int64_t)t * D);
    const float4* mp4 = reinterpret_cast<const float4*>(message + (int64_t)t * D);
    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* op4 = reinterpret_cast<uint2*>(out + (int64_t)t * D);

    float4 b_reg[4];
    int n_iter = 0;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float gx = 0.0f, gy = 0.0f, gz = 0.0f, gw = 0.0f;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, fw = 0.0f;
        for (int r = 0; r < rank; ++r) {
            float hr = s_h[r];
            uint2 gv = reinterpret_cast<const uint2*>(gain_w_T + (int64_t)r * D)[i];
            uint2 fv = reinterpret_cast<const uint2*>(forget_w_T + (int64_t)r * D)[i];
            float2 g01 = bf16x2_u32_to_f32x2(gv.x);
            float2 g23 = bf16x2_u32_to_f32x2(gv.y);
            float2 f01 = bf16x2_u32_to_f32x2(fv.x);
            float2 f23 = bf16x2_u32_to_f32x2(fv.y);
            gx = fmaf(hr, g01.x, gx);
            gy = fmaf(hr, g01.y, gy);
            gz = fmaf(hr, g23.x, gz);
            gw = fmaf(hr, g23.y, gw);
            fx = fmaf(hr, f01.x, fx);
            fy = fmaf(hr, f01.y, fy);
            fz = fmaf(hr, f23.x, fz);
            fw = fmaf(hr, f23.y, fw);
        }
        float4 dv = dp4[i];
        float4 mv = mp4[i];
        float4 bv;
        bv.x = (1.0f - tanhf(fx)) * dv.x + tanhf(gx) * mv.x;
        bv.y = (1.0f - tanhf(fy)) * dv.y + tanhf(gy) * mv.y;
        bv.z = (1.0f - tanhf(fz)) * dv.z + tanhf(gz) * mv.z;
        bv.w = (1.0f - tanhf(fw)) * dv.w + tanhf(gw) * mv.w;
        b_reg[n_iter++] = bv;
        ss = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, ss))));
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    int k = 0;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 bv = b_reg[k++];
        uint2 nv = nw4[i];
        float2 n01 = bf16x2_u32_to_f32x2(nv.x);
        float2 n23 = bf16x2_u32_to_f32x2(nv.y);
        op4[i] = make_uint2(
            f32x2_to_bf16x2_u32(bv.x * rstd * n01.x, bv.y * rstd * n01.y),
            f32x2_to_bf16x2_u32(bv.z * rstd * n23.x, bv.w * rstd * n23.y));
    }
}

__global__ void fused_ctrl_blend_rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain_w,
    const __hip_bfloat16* __restrict__ forget_w,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ tmp_fp32,
    int T, int D, int rank, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_h[128];
    const __hip_bfloat16* hp = ctrl_h + (int64_t)t * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_h[r] = __bfloat162float(hp[r]);
    }
    __syncthreads();

    const float* dp = dest + (int64_t)t * D;
    const float* mp = message + (int64_t)t * D;
    float* tp = tmp_fp32 + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __hip_bfloat16* gw = gain_w + (int64_t)d * rank;
        const __hip_bfloat16* fw = forget_w + (int64_t)d * rank;
        float g = 0.0f, f = 0.0f;
        for (int r = 0; r < rank; ++r) {
            float hr = s_h[r];
            g = fmaf(hr, __bfloat162float(gw[r]), g);
            f = fmaf(hr, __bfloat162float(fw[r]), f);
        }
        float b = (1.0f - tanhf(f)) * dp[d] + tanhf(g) * mp[d];
        tp[d] = b;
        ss = fmaf(b, b, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    __hip_bfloat16* op = out + (int64_t)t * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        op[d] = __float2bfloat16(tp[d] * rstd * __bfloat162float(norm_w[d]));
    }
}

__global__ void ctrl_proj_blend_rank64_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain_w,
    const __hip_bfloat16* __restrict__ forget_w,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    float* __restrict__ tmp_fp32,
    int T, int D)
{
    int l8 = threadIdx.x & 7;
    int d = (blockIdx.x << 5) + (threadIdx.x >> 3);
    int t = blockIdx.y;
    if (d >= D || t >= T) return;

    uint4 hv = reinterpret_cast<const uint4*>(ctrl_h + (int64_t)t * 64)[l8];
    uint4 gv = reinterpret_cast<const uint4*>(gain_w + (int64_t)d * 64)[l8];
    uint4 fv = reinterpret_cast<const uint4*>(forget_w + (int64_t)d * 64)[l8];

    float2 h0 = bf16x2_u32_to_f32x2(hv.x);
    float2 h1 = bf16x2_u32_to_f32x2(hv.y);
    float2 h2 = bf16x2_u32_to_f32x2(hv.z);
    float2 h3 = bf16x2_u32_to_f32x2(hv.w);

    float2 g0 = bf16x2_u32_to_f32x2(gv.x);
    float2 g1 = bf16x2_u32_to_f32x2(gv.y);
    float2 g2 = bf16x2_u32_to_f32x2(gv.z);
    float2 g3 = bf16x2_u32_to_f32x2(gv.w);

    float2 f0 = bf16x2_u32_to_f32x2(fv.x);
    float2 f1 = bf16x2_u32_to_f32x2(fv.y);
    float2 f2 = bf16x2_u32_to_f32x2(fv.z);
    float2 f3 = bf16x2_u32_to_f32x2(fv.w);

    float g = fmaf(h0.x, g0.x, fmaf(h0.y, g0.y, fmaf(h1.x, g1.x, fmaf(h1.y, g1.y,
              fmaf(h2.x, g2.x, fmaf(h2.y, g2.y, fmaf(h3.x, g3.x, h3.y * g3.y)))))));
    float f = fmaf(h0.x, f0.x, fmaf(h0.y, f0.y, fmaf(h1.x, f1.x, fmaf(h1.y, f1.y,
              fmaf(h2.x, f2.x, fmaf(h2.y, f2.y, fmaf(h3.x, f3.x, h3.y * f3.y)))))));

    g += __shfl_down(g, 4);
    g += __shfl_down(g, 2);
    g += __shfl_down(g, 1);
    f += __shfl_down(f, 4);
    f += __shfl_down(f, 2);
    f += __shfl_down(f, 1);

    if (l8 == 0) {
        int64_t idx = (int64_t)t * D + d;
        tmp_fp32[idx] = (1.0f - tanhf(f)) * dest[idx] + tanhf(g) * message[idx];
    }
}

__global__ void rmsnorm_fp32_to_bf16_kernel(
    const float* __restrict__ src,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const float* sp = src + (int64_t)t * D;
    __hip_bfloat16* op = out + (int64_t)t * D;
    float ss = 0.0f;
    if ((D & 3) == 0) {
        int D4 = D >> 2;
        const float4* sp4 = reinterpret_cast<const float4*>(sp);
        const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
        uint2* op4 = reinterpret_cast<uint2*>(op);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 v = sp4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        ss = block_reduce_sum(ss);
        float rstd = rsqrtf(ss / (float)D + eps);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 v = sp4[i];
            uint2 nv = nw4[i];
            float2 n01 = bf16x2_u32_to_f32x2(nv.x);
            float2 n23 = bf16x2_u32_to_f32x2(nv.y);
            op4[i] = make_uint2(
                f32x2_to_bf16x2_u32(v.x * rstd * n01.x, v.y * rstd * n01.y),
                f32x2_to_bf16x2_u32(v.z * rstd * n23.x, v.w * rstd * n23.y));
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = sp[d];
            ss = fmaf(v, v, ss);
        }
        ss = block_reduce_sum(ss);
        float rstd = rsqrtf(ss / (float)D + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            op[d] = __float2bfloat16(sp[d] * rstd * __bfloat162float(norm_w[d]));
        }
    }
}

void launch_fused_ctrl_blend_rmsnorm(
    const __hip_bfloat16* ctrl_h, const __hip_bfloat16* gain_w, const __hip_bfloat16* forget_w,
    const float* dest, const float* message, const __hip_bfloat16* norm_w,
    __hip_bfloat16* out, int T, int D, int rank, float eps, hipStream_t stream,
    float* tmp_fp32, bool transposed_weights)
{
    if (!transposed_weights && rank == 64 && tmp_fp32 != nullptr) {
        hipLaunchKernelGGL(ctrl_proj_blend_rank64_kernel, dim3((D + 31) / 32, T), dim3(256), 0, stream,
                           ctrl_h, gain_w, forget_w, dest, message, tmp_fp32, T, D);
        hipLaunchKernelGGL(rmsnorm_fp32_to_bf16_kernel, dim3(T), dim3(256), 0, stream,
                           tmp_fp32, norm_w, out, T, D, eps);
        return;
    }
    if (transposed_weights && ((D & 3) == 0) && (D >> 2) <= 256 * 4) {
        hipLaunchKernelGGL(fused_ctrl_blend_rmsnorm_transposed_kernel, dim3(T), dim3(256), 0, stream,
                           ctrl_h, gain_w, forget_w, dest, message, norm_w, out, T, D, rank, eps);
        return;
    }
    hipLaunchKernelGGL(fused_ctrl_blend_rmsnorm_kernel, dim3(T), dim3(256), 0, stream,
                       ctrl_h, gain_w, forget_w, dest, message, norm_w, out, tmp_fp32, T, D, rank, eps);
}

__global__ void ctrl_blend_rmsnorm_bf16_gf_kernel(
    const __hip_bfloat16* __restrict__ gain_bf16,
    const __hip_bfloat16* __restrict__ forget_bf16,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int64_t row = (int64_t)t * D;
    const __hip_bfloat16* gp = gain_bf16 + row;
    const __hip_bfloat16* fp = forget_bf16 + row;
    const float* dp = dest + row;
    const float* mp = message + row;
    __hip_bfloat16* op = out + row;
    float ss = 0.0f;
    if ((D & 3) == 0 && (D >> 2) <= (int)blockDim.x * 4) {
        int D4 = D >> 2;
        const uint2* gp4 = reinterpret_cast<const uint2*>(gp);
        const uint2* fp4 = reinterpret_cast<const uint2*>(fp);
        const float4* dp4 = reinterpret_cast<const float4*>(dp);
        const float4* mp4 = reinterpret_cast<const float4*>(mp);
        const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
        uint2* op4 = reinterpret_cast<uint2*>(op);
        float4 b_reg[4];
        int n_iter = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            uint2 gv = gp4[i];
            uint2 fv = fp4[i];
            float2 g01 = bf16x2_u32_to_f32x2(gv.x);
            float2 g23 = bf16x2_u32_to_f32x2(gv.y);
            float2 f01 = bf16x2_u32_to_f32x2(fv.x);
            float2 f23 = bf16x2_u32_to_f32x2(fv.y);
            float4 d = dp4[i];
            float4 m = mp4[i];
            float4 b;
            b.x = (1.0f - tanhf(f01.x)) * d.x + tanhf(g01.x) * m.x;
            b.y = (1.0f - tanhf(f01.y)) * d.y + tanhf(g01.y) * m.y;
            b.z = (1.0f - tanhf(f23.x)) * d.z + tanhf(g23.x) * m.z;
            b.w = (1.0f - tanhf(f23.y)) * d.w + tanhf(g23.y) * m.w;
            b_reg[n_iter++] = b;
            ss = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ss))));
        }
        ss = block_reduce_sum(ss);
        float rstd = rsqrtf(ss / (float)D + eps);
        int k = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 b = b_reg[k++];
            uint2 nv = nw4[i];
            float2 n01 = bf16x2_u32_to_f32x2(nv.x);
            float2 n23 = bf16x2_u32_to_f32x2(nv.y);
            op4[i] = make_uint2(
                f32x2_to_bf16x2_u32(b.x * rstd * n01.x, b.y * rstd * n01.y),
                f32x2_to_bf16x2_u32(b.z * rstd * n23.x, b.w * rstd * n23.y));
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float b = (1.0f - tanhf(__bfloat162float(fp[d]))) * dp[d] + tanhf(__bfloat162float(gp[d])) * mp[d];
            ss = fmaf(b, b, ss);
        }
        ss = block_reduce_sum(ss);
        float rstd = rsqrtf(ss / (float)D + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float b = (1.0f - tanhf(__bfloat162float(fp[d]))) * dp[d] + tanhf(__bfloat162float(gp[d])) * mp[d];
            op[d] = __float2bfloat16(b * rstd * __bfloat162float(norm_w[d]));
        }
    }
}

void launch_ctrl_blend_rmsnorm_bf16_gf(
    const __hip_bfloat16* gain_bf16, const __hip_bfloat16* forget_bf16,
    const float* dest, const float* message, const __hip_bfloat16* norm_w,
    __hip_bfloat16* out, int T, int D, float eps, hipStream_t stream)
{
    int threads = ((D & 3) == 0 && (D >> 2) >= 384 && (D >> 2) % 384 == 0) ? 384 : 256;
    hipLaunchKernelGGL(ctrl_blend_rmsnorm_bf16_gf_kernel, dim3(T), dim3(threads), 0, stream,
                       gain_bf16, forget_bf16, dest, message, norm_w, out, T, D, eps);
}

__global__ void pair_rms_norm_3x_kernel(
    const float* __restrict__ dest0,
    const float* __restrict__ dest1,
    const float* __restrict__ dest2,
    const float* __restrict__ msg_base,
    __hip_bfloat16* __restrict__ pair_out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    int s = blockIdx.y;
    if (t >= T || s >= 3) return;
    const float* dp = ((s == 0) ? dest0 : (s == 1 ? dest1 : dest2)) + (int64_t)t * D;
    const float* mp = msg_base + ((int64_t)s * T + t) * D;
    __hip_bfloat16* op = pair_out + ((int64_t)s * T + t) * (2 * D);

    int D4 = D >> 2;
    const float4* d4 = reinterpret_cast<const float4*>(dp);
    const float4* m4 = reinterpret_cast<const float4*>(mp);
    float d_ss = 0.0f, m_ss = 0.0f;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 dv = d4[i];
        float4 mv = m4[i];
        d_ss = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, fmaf(dv.z, dv.z, fmaf(dv.w, dv.w, d_ss))));
        m_ss = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, m_ss))));
    }
    d_ss = block_reduce_sum(d_ss);
    m_ss = block_reduce_sum(m_ss);
    float d_rstd = rsqrtf(d_ss / (float)D + eps);
    float m_rstd = rsqrtf(m_ss / (float)D + eps);
    uint2* op0 = reinterpret_cast<uint2*>(op);
    uint2* op1 = reinterpret_cast<uint2*>(op + D);
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 dv = d4[i];
        float4 mv = m4[i];
        op0[i] = make_uint2(f32x2_to_bf16x2_u32(dv.x * d_rstd, dv.y * d_rstd),
                            f32x2_to_bf16x2_u32(dv.z * d_rstd, dv.w * d_rstd));
        op1[i] = make_uint2(f32x2_to_bf16x2_u32(mv.x * m_rstd, mv.y * m_rstd),
                            f32x2_to_bf16x2_u32(mv.z * m_rstd, mv.w * m_rstd));
    }
}

__global__ void ctrl_down_3x_kernel(
    const __hip_bfloat16* __restrict__ pair_buf,
    const __hip_bfloat16* __restrict__ down0,
    const __hip_bfloat16* __restrict__ down1,
    const __hip_bfloat16* __restrict__ down2,
    __hip_bfloat16* __restrict__ ctrl_h,
    int T, int rank, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int row = blockIdx.x * (blockDim.x / warpSize) + wid;
    int t = blockIdx.y;
    int s = blockIdx.z;
    if (row >= rank || t >= T || s >= 3) return;
    const __hip_bfloat16* W = (s == 0) ? down0 : (s == 1 ? down1 : down2);
    const uint4* wp = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* xp = reinterpret_cast<const uint4*>(pair_buf + ((int64_t)s * T + t) * K);
    int K8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < K8; i += warpSize) {
        uint4 wv = wp[i];
        uint4 xv = xp[i];
        float2 w0 = bf16x2_u32_to_f32x2(wv.x);
        float2 w1 = bf16x2_u32_to_f32x2(wv.y);
        float2 w2 = bf16x2_u32_to_f32x2(wv.z);
        float2 w3 = bf16x2_u32_to_f32x2(wv.w);
        float2 x0 = bf16x2_u32_to_f32x2(xv.x);
        float2 x1 = bf16x2_u32_to_f32x2(xv.y);
        float2 x2 = bf16x2_u32_to_f32x2(xv.z);
        float2 x3 = bf16x2_u32_to_f32x2(xv.w);
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc))));
        acc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        ctrl_h[((int64_t)s * T + t) * rank + row] = __float2bfloat16(acc);
    }
}

__global__ void ctrl_proj_blend_rank64_3x_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain0,
    const __hip_bfloat16* __restrict__ gain1,
    const __hip_bfloat16* __restrict__ gain2,
    const __hip_bfloat16* __restrict__ forget0,
    const __hip_bfloat16* __restrict__ forget1,
    const __hip_bfloat16* __restrict__ forget2,
    const float* __restrict__ dest0,
    const float* __restrict__ dest1,
    const float* __restrict__ dest2,
    const float* __restrict__ msg_base,
    float* __restrict__ tmp_fp32,
    int T, int D)
{
    int l8 = threadIdx.x & 7;
    int d = (blockIdx.x << 5) + (threadIdx.x >> 3);
    int t = blockIdx.y;
    int s = blockIdx.z;
    if (d >= D || t >= T || s >= 3) return;
    const __hip_bfloat16* gain_w = (s == 0) ? gain0 : (s == 1 ? gain1 : gain2);
    const __hip_bfloat16* forget_w = (s == 0) ? forget0 : (s == 1 ? forget1 : forget2);
    uint4 hv = reinterpret_cast<const uint4*>(ctrl_h + ((int64_t)s * T + t) * 64)[l8];
    uint4 gv = reinterpret_cast<const uint4*>(gain_w + (int64_t)d * 64)[l8];
    uint4 fv = reinterpret_cast<const uint4*>(forget_w + (int64_t)d * 64)[l8];

    float2 h0 = bf16x2_u32_to_f32x2(hv.x);
    float2 h1 = bf16x2_u32_to_f32x2(hv.y);
    float2 h2 = bf16x2_u32_to_f32x2(hv.z);
    float2 h3 = bf16x2_u32_to_f32x2(hv.w);
    float2 g0 = bf16x2_u32_to_f32x2(gv.x);
    float2 g1 = bf16x2_u32_to_f32x2(gv.y);
    float2 g2 = bf16x2_u32_to_f32x2(gv.z);
    float2 g3 = bf16x2_u32_to_f32x2(gv.w);
    float2 f0 = bf16x2_u32_to_f32x2(fv.x);
    float2 f1 = bf16x2_u32_to_f32x2(fv.y);
    float2 f2 = bf16x2_u32_to_f32x2(fv.z);
    float2 f3 = bf16x2_u32_to_f32x2(fv.w);

    float g = fmaf(h0.x, g0.x, fmaf(h0.y, g0.y, fmaf(h1.x, g1.x, fmaf(h1.y, g1.y,
              fmaf(h2.x, g2.x, fmaf(h2.y, g2.y, fmaf(h3.x, g3.x, h3.y * g3.y)))))));
    float f = fmaf(h0.x, f0.x, fmaf(h0.y, f0.y, fmaf(h1.x, f1.x, fmaf(h1.y, f1.y,
              fmaf(h2.x, f2.x, fmaf(h2.y, f2.y, fmaf(h3.x, f3.x, h3.y * f3.y)))))));

    g += __shfl_down(g, 4);
    g += __shfl_down(g, 2);
    g += __shfl_down(g, 1);
    f += __shfl_down(f, 4);
    f += __shfl_down(f, 2);
    f += __shfl_down(f, 1);

    if (l8 == 0) {
        const float* dest = (s == 0) ? dest0 : (s == 1 ? dest1 : dest2);
        int64_t tidx = (int64_t)t * D + d;
        int64_t sidx = ((int64_t)s * T + t) * D + d;
        tmp_fp32[sidx] = (1.0f - tanhf(f)) * dest[tidx] + tanhf(g) * msg_base[sidx];
    }
}

__global__ void rmsnorm_fp32_to_bf16_3x_kernel(
    const float* __restrict__ src,
    const __hip_bfloat16* __restrict__ nw0,
    const __hip_bfloat16* __restrict__ nw1,
    const __hip_bfloat16* __restrict__ nw2,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    int s = blockIdx.y;
    if (t >= T || s >= 3) return;
    int64_t off = ((int64_t)s * T + t) * D;
    const float4* sp4 = reinterpret_cast<const float4*>(src + off);
    const uint2* nw4 = reinterpret_cast<const uint2*>((s == 0) ? nw0 : (s == 1 ? nw1 : nw2));
    uint2* op4 = reinterpret_cast<uint2*>(out + off);
    int D4 = D >> 2;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 v = sp4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 v = sp4[i];
        uint2 nv = nw4[i];
        float2 n01 = bf16x2_u32_to_f32x2(nv.x);
        float2 n23 = bf16x2_u32_to_f32x2(nv.y);
        op4[i] = make_uint2(
            f32x2_to_bf16x2_u32(v.x * rstd * n01.x, v.y * rstd * n01.y),
            f32x2_to_bf16x2_u32(v.z * rstd * n23.x, v.w * rstd * n23.y));
    }
}

void launch_ctrl_qkv_3x(
    const float* dest0, const float* dest1, const float* dest2,
    const float* msg_base,
    const __hip_bfloat16* down0, const __hip_bfloat16* down1, const __hip_bfloat16* down2,
    const __hip_bfloat16* gain0, const __hip_bfloat16* gain1, const __hip_bfloat16* gain2,
    const __hip_bfloat16* forget0, const __hip_bfloat16* forget1, const __hip_bfloat16* forget2,
    const __hip_bfloat16* nw0, const __hip_bfloat16* nw1, const __hip_bfloat16* nw2,
    __hip_bfloat16* pair_buf, __hip_bfloat16* ctrl_h, float* ctrl_tmp,
    __hip_bfloat16* out_base,
    int T, int D, int rank, float eps, hipStream_t stream,
    bool skip_pair_rms)
{
    int ws = has_wave64() ? 64 : 32;
    int nwarps = (T <= 4) ? 1 : (has_wave64() ? 4 : 8);
    if (!skip_pair_rms) {
        hipLaunchKernelGGL(pair_rms_norm_3x_kernel, dim3(T, 3), dim3(256), 0, stream,
                           dest0, dest1, dest2, msg_base, pair_buf, T, D, 1e-6f);
    }
    hipLaunchKernelGGL(ctrl_down_3x_kernel, dim3((rank + nwarps - 1) / nwarps, T, 3), dim3(nwarps * ws), 0, stream,
                       pair_buf, down0, down1, down2, ctrl_h, T, rank, 2 * D);
    hipLaunchKernelGGL(ctrl_proj_blend_rank64_3x_kernel, dim3((D + 31) / 32, T, 3), dim3(256), 0, stream,
                       ctrl_h, gain0, gain1, gain2, forget0, forget1, forget2,
                       dest0, dest1, dest2, msg_base, ctrl_tmp, T, D);
    hipLaunchKernelGGL(rmsnorm_fp32_to_bf16_3x_kernel, dim3(T, 3), dim3(256), 0, stream,
                       ctrl_tmp, nw0, nw1, nw2, out_base, T, D, eps);
}

template <typename OutT, int BM>
__global__ void bf16_gemv_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    int M, int N, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int row = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (row >= N) return;

    int K8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int i = lane; i < K8; i += warpSize) {
        uint4 wv = w8[i];
        float2 w0 = bf16x2_u32_to_f32x2(wv.x);
        float2 w1 = bf16x2_u32_to_f32x2(wv.y);
        float2 w2 = bf16x2_u32_to_f32x2(wv.z);
        float2 w3 = bf16x2_u32_to_f32x2(wv.w);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (int64_t)m * K)[i];
                float2 x0 = bf16x2_u32_to_f32x2(xv.x);
                float2 x1 = bf16x2_u32_to_f32x2(xv.y);
                float2 x2 = bf16x2_u32_to_f32x2(xv.z);
                float2 x3 = bf16x2_u32_to_f32x2(xv.w);
                float s = acc[m];
                s = fmaf(w0.x, x0.x, s);
                s = fmaf(w0.y, x0.y, s);
                s = fmaf(w1.x, x1.x, s);
                s = fmaf(w1.y, x1.y, s);
                s = fmaf(w2.x, x2.x, s);
                s = fmaf(w2.y, x2.y, s);
                s = fmaf(w3.x, x3.x, s);
                s = fmaf(w3.y, x3.y, s);
                acc[m] = s;
            }
        }
    }

    int rem_start = K8 << 3;
    if (rem_start < K) {
        const __hip_bfloat16* wr = W + (int64_t)row * K;
        for (int k = rem_start + lane; k < K; k += warpSize) {
            float wv = __bfloat162float(wr[k]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    acc[m] = fmaf(wv, __bfloat162float(X[(int64_t)m * K + k]), acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) {
                    Y[(int64_t)m * N + row] = __float2bfloat16(v);
                } else {
                    Y[(int64_t)m * N + row] = v;
                }
            }
        }
    }
}

void launch_bf16_gemv(
    const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y,
    int M, int N, int K, hipStream_t stream)
{
    int ws = has_wave64() ? 64 : 32;
    int nwarps = (N <= 256) ? 1 : (256 / ws);
    dim3 grid((N + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<__hip_bfloat16, 1>), grid, block, 0, stream, X, W, Y, 1, N, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<__hip_bfloat16, 4>), grid, block, 0, stream, X, W, Y, M, N, K);
    } else {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<__hip_bfloat16, 8>), grid, block, 0, stream, X, W, Y, M, N, K);
    }
}

void launch_bf16_gemv_fp32(
    const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y,
    int M, int N, int K, hipStream_t stream)
{
    int ws = has_wave64() ? 64 : 32;
    int nwarps = (N <= 256) ? 1 : (256 / ws);
    dim3 grid((N + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<float, 1>), grid, block, 0, stream, X, W, Y, 1, N, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<float, 4>), grid, block, 0, stream, X, W, Y, M, N, K);
    } else {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<float, 8>), grid, block, 0, stream, X, W, Y, M, N, K);
    }
}

__device__ __forceinline__ uint8_t f32_to_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag = 0u;
    if (ax >= 5.0f) mag = 7u;
    else if (ax >= 3.5f) mag = 6u;
    else if (ax >= 2.5f) mag = 5u;
    else if (ax >= 1.75f) mag = 4u;
    else if (ax >= 1.25f) mag = 3u;
    else if (ax >= 0.75f) mag = 2u;
    else if (ax >= 0.25f) mag = 1u;
    return sign | mag;
}

__global__ void quantize_bf16_to_nvfp4_kernel(
    const __hip_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ W_sc,
    int N, int K)
{
    int64_t scale_K = K >> 4;
    int64_t blk_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blks = (int64_t)N * scale_K;
    if (blk_idx >= total_blks) return;
    int64_t row = blk_idx / scale_K;
    int64_t blk = blk_idx - row * scale_K;

    const __hip_bfloat16* src = W_bf16 + row * K + blk * 16;
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = __bfloat162float(src[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    uint8_t sc_byte = f32_to_e4m3(amax * (1.0f / 6.0f));
    float sc = e4m3_to_f32(sc_byte);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    W_sc[blk_idx] = sc_byte;

    uint8_t* dst = W_fp4 + (row * (K >> 1) + blk * 8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = f32_to_e2m1(vals[i * 2] * inv_sc);
        uint8_t hi = f32_to_e2m1(vals[i * 2 + 1] * inv_sc);
        dst[i] = (uint8_t)(lo | (hi << 4));
    }
}

void launch_quantize_bf16_to_nvfp4(
    const __hip_bfloat16* W_bf16, uint8_t* W_fp4, uint8_t* W_sc,
    int N, int K, hipStream_t stream)
{
    int64_t total_blks = (int64_t)N * (K >> 4);
    hipLaunchKernelGGL(quantize_bf16_to_nvfp4_kernel, dim3((unsigned)((total_blks + 255) / 256)), dim3(256), 0, stream,
                       W_bf16, W_fp4, W_sc, N, K);
}

template <typename OutT, int BM>
__global__ void nvfp4_gemv_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    OutT* __restrict__ Y,
    int M, int N, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int row = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (row >= N) return;

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    const uint2* wp2 = reinterpret_cast<const uint2*>(W_fp4 + (int64_t)row * half_K);
    const uint8_t* sp = W_sc + (int64_t)row * scale_K;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < scale_K; blk += warpSize) {
        float bs = e4m3_to_f32(sp[blk]);
        uint2 wv = wp2[blk];
        float2 w0 = e2m1x2_from_u32<0>(wv.x);
        float2 w1 = e2m1x2_from_u32<1>(wv.x);
        float2 w2 = e2m1x2_from_u32<2>(wv.x);
        float2 w3 = e2m1x2_from_u32<3>(wv.x);
        float2 w4 = e2m1x2_from_u32<0>(wv.y);
        float2 w5 = e2m1x2_from_u32<1>(wv.y);
        float2 w6 = e2m1x2_from_u32<2>(wv.y);
        float2 w7 = e2m1x2_from_u32<3>(wv.y);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                const uint4* x8 = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
                uint4 xa = x8[blk * 2];
                uint4 xb = x8[blk * 2 + 1];
                float2 x0 = bf16x2_u32_to_f32x2(xa.x);
                float2 x1 = bf16x2_u32_to_f32x2(xa.y);
                float2 x2 = bf16x2_u32_to_f32x2(xa.z);
                float2 x3 = bf16x2_u32_to_f32x2(xa.w);
                float2 x4 = bf16x2_u32_to_f32x2(xb.x);
                float2 x5 = bf16x2_u32_to_f32x2(xb.y);
                float2 x6 = bf16x2_u32_to_f32x2(xb.z);
                float2 x7 = bf16x2_u32_to_f32x2(xb.w);
                float loc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, w1.y * x1.y)));
                loc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, loc))));
                loc = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w5.x, x5.x, fmaf(w5.y, x5.y, loc))));
                loc = fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, fmaf(w7.x, x7.x, fmaf(w7.y, x7.y, loc))));
                acc[m] = fmaf(loc, bs, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) {
                    if constexpr (BM == 1) {
                        if (sconv_w && sconv_state) {
                            float xt = __bfloat162float(__float2bfloat16(v));
                            float s0 = __bfloat162float(sconv_state[0 * N + row]);
                            float s1 = __bfloat162float(sconv_state[1 * N + row]);
                            float s2 = __bfloat162float(sconv_state[2 * N + row]);
                            float y = (__bfloat162float(sconv_w[row * 4 + 0]) * s0 +
                                       __bfloat162float(sconv_w[row * 4 + 1]) * s1 +
                                       __bfloat162float(sconv_w[row * 4 + 2]) * s2 +
                                       __bfloat162float(sconv_w[row * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                            sconv_state[0 * N + row] = __float2bfloat16(s1);
                            sconv_state[1 * N + row] = __float2bfloat16(s2);
                            sconv_state[2 * N + row] = __float2bfloat16(xt);
                            Y[row] = __float2bfloat16(y);
                            continue;
                        }
                    }
                    Y[(int64_t)m * N + row] = __float2bfloat16(v);
                } else {
                    Y[(int64_t)m * N + row] = v;
                }
            }
        }
    }
}

void launch_nvfp4_gemv(
    const __hip_bfloat16* X, const uint8_t* W_fp4, const uint8_t* W_sc,
    __hip_bfloat16* Y, int M, int N, int K, hipStream_t stream,
    const __hip_bfloat16* sconv_w, __hip_bfloat16* sconv_state)
{
    int nwarps = has_wave64() ? 4 : 8;
    dim3 grid((N + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<__hip_bfloat16, 1>), grid, block, 0, stream, X, W_fp4, W_sc, Y, 1, N, K, sconv_w, sconv_state);
    } else if (M <= 4) {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<__hip_bfloat16, 4>), grid, block, 0, stream, X, W_fp4, W_sc, Y, M, N, K, nullptr, nullptr);
    } else {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<__hip_bfloat16, 8>), grid, block, 0, stream, X, W_fp4, W_sc, Y, M, N, K, nullptr, nullptr);
    }
}

template <int BM>
__global__ void nvfp4_gemv_dual_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W1_fp4, const uint8_t* __restrict__ W1_sc, __hip_bfloat16* __restrict__ Y1, int N1,
    const uint8_t* __restrict__ W2_fp4, const uint8_t* __restrict__ W2_sc, __hip_bfloat16* __restrict__ Y2, int N2,
    int M, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int g_row = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (g_row >= N1 + N2) return;

    bool is2 = (g_row >= N1);
    int row = is2 ? (g_row - N1) : g_row;
    const uint8_t* W_fp4 = is2 ? W2_fp4 : W1_fp4;
    const uint8_t* W_sc = is2 ? W2_sc : W1_sc;
    __hip_bfloat16* Y = is2 ? Y2 : Y1;
    int N = is2 ? N2 : N1;

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    const uint2* wp2 = reinterpret_cast<const uint2*>(W_fp4 + (int64_t)row * half_K);
    const uint8_t* sp = W_sc + (int64_t)row * scale_K;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < scale_K; blk += warpSize) {
        float bs = e4m3_to_f32(sp[blk]);
        uint2 wv = wp2[blk];
        float2 w0 = e2m1x2_from_u32<0>(wv.x);
        float2 w1 = e2m1x2_from_u32<1>(wv.x);
        float2 w2 = e2m1x2_from_u32<2>(wv.x);
        float2 w3 = e2m1x2_from_u32<3>(wv.x);
        float2 w4 = e2m1x2_from_u32<0>(wv.y);
        float2 w5 = e2m1x2_from_u32<1>(wv.y);
        float2 w6 = e2m1x2_from_u32<2>(wv.y);
        float2 w7 = e2m1x2_from_u32<3>(wv.y);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                const uint4* x8 = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
                uint4 xa = x8[blk * 2];
                uint4 xb = x8[blk * 2 + 1];
                float2 x0 = bf16x2_u32_to_f32x2(xa.x);
                float2 x1 = bf16x2_u32_to_f32x2(xa.y);
                float2 x2 = bf16x2_u32_to_f32x2(xa.z);
                float2 x3 = bf16x2_u32_to_f32x2(xa.w);
                float2 x4 = bf16x2_u32_to_f32x2(xb.x);
                float2 x5 = bf16x2_u32_to_f32x2(xb.y);
                float2 x6 = bf16x2_u32_to_f32x2(xb.z);
                float2 x7 = bf16x2_u32_to_f32x2(xb.w);
                float loc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, w1.y * x1.y)));
                loc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, loc))));
                loc = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w5.x, x5.x, fmaf(w5.y, x5.y, loc))));
                loc = fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, fmaf(w7.x, x7.x, fmaf(w7.y, x7.y, loc))));
                acc[m] = fmaf(loc, bs, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(int64_t)m * N + row] = __float2bfloat16(v);
            }
        }
    }
}

void launch_nvfp4_gemv_dual(
    const __hip_bfloat16* X,
    const uint8_t* W1_fp4, const uint8_t* W1_sc, __hip_bfloat16* Y1, int N1,
    const uint8_t* W2_fp4, const uint8_t* W2_sc, __hip_bfloat16* Y2, int N2,
    int M, int K, hipStream_t stream)
{
    int nwarps = has_wave64() ? 4 : 8;
    dim3 grid((N1 + N2 + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((nvfp4_gemv_dual_wave64_kernel<1>), grid, block, 0, stream,
                           X, W1_fp4, W1_sc, Y1, N1, W2_fp4, W2_sc, Y2, N2, 1, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((nvfp4_gemv_dual_wave64_kernel<4>), grid, block, 0, stream,
                           X, W1_fp4, W1_sc, Y1, N1, W2_fp4, W2_sc, Y2, N2, M, K);
    } else {
        hipLaunchKernelGGL((nvfp4_gemv_dual_wave64_kernel<8>), grid, block, 0, stream,
                           X, W1_fp4, W1_sc, Y1, N1, W2_fp4, W2_sc, Y2, N2, M, K);
    }
}

template <int BM>
__global__ void nvfp4_gemv_triple_wave64_kernel(
    const __hip_bfloat16* __restrict__ X1, const uint8_t* __restrict__ W1_fp4, const uint8_t* __restrict__ W1_sc, __hip_bfloat16* __restrict__ Y1, int N1,
    const __hip_bfloat16* __restrict__ X2, const uint8_t* __restrict__ W2_fp4, const uint8_t* __restrict__ W2_sc, __hip_bfloat16* __restrict__ Y2, int N2,
    const __hip_bfloat16* __restrict__ X3, const uint8_t* __restrict__ W3_fp4, const uint8_t* __restrict__ W3_sc, __hip_bfloat16* __restrict__ Y3, int N3,
    int M, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int g_row = blockIdx.x * (blockDim.x / warpSize) + wid;
    int N12 = N1 + N2;
    if (g_row >= N12 + N3) return;

    const __hip_bfloat16* X;
    const uint8_t* W_fp4;
    const uint8_t* W_sc;
    __hip_bfloat16* Y;
    int N, row;
    if (g_row < N1) {
        X = X1; W_fp4 = W1_fp4; W_sc = W1_sc; Y = Y1; N = N1; row = g_row;
    } else if (g_row < N12) {
        X = X2; W_fp4 = W2_fp4; W_sc = W2_sc; Y = Y2; N = N2; row = g_row - N1;
    } else {
        X = X3; W_fp4 = W3_fp4; W_sc = W3_sc; Y = Y3; N = N3; row = g_row - N12;
    }

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    const uint2* wp2 = reinterpret_cast<const uint2*>(W_fp4 + (int64_t)row * half_K);
    const uint8_t* sp = W_sc + (int64_t)row * scale_K;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < scale_K; blk += warpSize) {
        float bs = e4m3_to_f32(sp[blk]);
        uint2 wv = wp2[blk];
        float2 w0 = e2m1x2_from_u32<0>(wv.x);
        float2 w1 = e2m1x2_from_u32<1>(wv.x);
        float2 w2 = e2m1x2_from_u32<2>(wv.x);
        float2 w3 = e2m1x2_from_u32<3>(wv.x);
        float2 w4 = e2m1x2_from_u32<0>(wv.y);
        float2 w5 = e2m1x2_from_u32<1>(wv.y);
        float2 w6 = e2m1x2_from_u32<2>(wv.y);
        float2 w7 = e2m1x2_from_u32<3>(wv.y);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                const uint4* x8 = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
                uint4 xa = x8[blk * 2];
                uint4 xb = x8[blk * 2 + 1];
                float2 x0 = bf16x2_u32_to_f32x2(xa.x);
                float2 x1 = bf16x2_u32_to_f32x2(xa.y);
                float2 x2 = bf16x2_u32_to_f32x2(xa.z);
                float2 x3 = bf16x2_u32_to_f32x2(xa.w);
                float2 x4 = bf16x2_u32_to_f32x2(xb.x);
                float2 x5 = bf16x2_u32_to_f32x2(xb.y);
                float2 x6 = bf16x2_u32_to_f32x2(xb.z);
                float2 x7 = bf16x2_u32_to_f32x2(xb.w);
                float loc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, w1.y * x1.y)));
                loc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, loc))));
                loc = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w5.x, x5.x, fmaf(w5.y, x5.y, loc))));
                loc = fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, fmaf(w7.x, x7.x, fmaf(w7.y, x7.y, loc))));
                acc[m] = fmaf(loc, bs, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[(int64_t)m * N + row] = __float2bfloat16(v);
            }
        }
    }
}

void launch_nvfp4_gemv_triple(
    const __hip_bfloat16* X1, const uint8_t* W1_fp4, const uint8_t* W1_sc, __hip_bfloat16* Y1, int N1,
    const __hip_bfloat16* X2, const uint8_t* W2_fp4, const uint8_t* W2_sc, __hip_bfloat16* Y2, int N2,
    const __hip_bfloat16* X3, const uint8_t* W3_fp4, const uint8_t* W3_sc, __hip_bfloat16* Y3, int N3,
    int M, int K, hipStream_t stream)
{
    int nwarps = has_wave64() ? 4 : 8;
    dim3 grid((N1 + N2 + N3 + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((nvfp4_gemv_triple_wave64_kernel<1>), grid, block, 0, stream,
                           X1, W1_fp4, W1_sc, Y1, N1, X2, W2_fp4, W2_sc, Y2, N2, X3, W3_fp4, W3_sc, Y3, N3, 1, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((nvfp4_gemv_triple_wave64_kernel<4>), grid, block, 0, stream,
                           X1, W1_fp4, W1_sc, Y1, N1, X2, W2_fp4, W2_sc, Y2, N2, X3, W3_fp4, W3_sc, Y3, N3, M, K);
    } else {
        hipLaunchKernelGGL((nvfp4_gemv_triple_wave64_kernel<8>), grid, block, 0, stream,
                           X1, W1_fp4, W1_sc, Y1, N1, X2, W2_fp4, W2_sc, Y2, N2, X3, W3_fp4, W3_sc, Y3, N3, M, K);
    }
}

void launch_nvfp4_gemv_fp32(
    const __hip_bfloat16* X, const uint8_t* W_fp4, const uint8_t* W_sc,
    float* Y, int M, int N, int K, hipStream_t stream)
{
    int nwarps = has_wave64() ? 4 : 8;
    dim3 grid((N + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<float, 1>), grid, block, 0, stream, X, W_fp4, W_sc, Y, 1, N, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<float, 4>), grid, block, 0, stream, X, W_fp4, W_sc, Y, M, N, K);
    } else {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<float, 8>), grid, block, 0, stream, X, W_fp4, W_sc, Y, M, N, K);
    }
}

__global__ void sconv_static_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    __hip_bfloat16* __restrict__ snap,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;

    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);

    for (int t = 0; t < T; ++t) {
        int64_t idx = (int64_t)t * C + c;
        float xt = __bfloat162float(x[idx]);
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
        __hip_bfloat16 out_v = __float2bfloat16(y);
        if (add_a) {
            float acc = __bfloat162float(add_a[idx]);
            if (add_b) acc = __bfloat162float(__float2bfloat16(acc + __bfloat162float(add_b[idx])));
            out_v = __float2bfloat16(acc + __bfloat162float(out_v));
        }
        out[idx] = out_v;
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)t * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

__global__ void sconv_static_prefill_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    int64_t idx = (int64_t)t * C + c;
    float xt = __bfloat162float(x[idx]);
    float x1 = (t >= 1) ? __bfloat162float(x[idx - C]) : __bfloat162float(state[2 * C + c]);
    float x2 = (t >= 2) ? __bfloat162float(x[idx - 2 * C]) : __bfloat162float(state[(t + 1) * C + c]);
    float x3 = (t >= 3) ? __bfloat162float(x[idx - 3 * C]) : __bfloat162float(state[t * C + c]);
    const float inv_sqrt5 = 0.44721359549995793f;
    float val = (w0 * x3 + w1 * x2 + w2 * x1 + w3 * xt + xt) * inv_sqrt5;
    if (add_a) {
        val = __bfloat162float(__float2bfloat16(val));
        float a = __bfloat162float(add_a[idx]);
        if (add_b) {
            float ab = __bfloat162float(__float2bfloat16(a + __bfloat162float(add_b[idx])));
            val = ab + val;
        } else {
            val = a + val;
        }
    }
    out[idx] = __float2bfloat16(val);
}

__global__ void sconv_update_state_kernel(
    const __hip_bfloat16* __restrict__ x,
    __hip_bfloat16* __restrict__ state,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __hip_bfloat16 s0 = state[0 * C + c];
    __hip_bfloat16 s1 = state[1 * C + c];
    __hip_bfloat16 s2 = state[2 * C + c];
    if (T >= 3) {
        s0 = x[(int64_t)(T - 3) * C + c];
        s1 = x[(int64_t)(T - 2) * C + c];
        s2 = x[(int64_t)(T - 1) * C + c];
    } else if (T == 2) {
        s0 = s2;
        s1 = x[0 * C + c];
        s2 = x[1 * C + c];
    } else if (T == 1) {
        s0 = s1;
        s1 = s2;
        s2 = x[0 * C + c];
    }
    state[0 * C + c] = s0;
    state[1 * C + c] = s1;
    state[2 * C + c] = s2;
}

void launch_sconv_static(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* state,
    __hip_bfloat16* out, int T, int C, hipStream_t stream,
    __hip_bfloat16* snap, const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    if (T >= 16 && !snap) {
        hipLaunchKernelGGL(sconv_static_prefill_kernel, dim3((C + 31) / 32, (T + 7) / 8), dim3(32, 8), 0, stream,
                           x, weight, state, out, add_a, add_b, T, C);
        hipLaunchKernelGGL(sconv_update_state_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                           x, state, T, C);
        return;
    }
    hipLaunchKernelGGL(sconv_static_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       x, weight, state, out, snap, add_a, add_b, T, C);
}

__global__ void sconv_static_kv_fused_kernel(
    const __hip_bfloat16* __restrict__ xk, const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk, __hip_bfloat16* __restrict__ ok, __hip_bfloat16* __restrict__ snap_k,
    const __hip_bfloat16* __restrict__ xv, const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv, __hip_bfloat16* __restrict__ ov, __hip_bfloat16* __restrict__ snap_v,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    bool is_v = (blockIdx.y == 1);
    const __hip_bfloat16* x = is_v ? xv : xk;
    const __hip_bfloat16* weight = is_v ? wv : wk;
    __hip_bfloat16* state = is_v ? sv : sk;
    __hip_bfloat16* out = is_v ? ov : ok;
    __hip_bfloat16* snap = is_v ? snap_v : snap_k;

    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;
    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);
    for (int t = 0; t < T; ++t) {
        int64_t idx = (int64_t)t * C + c;
        float xt = __bfloat162float(x[idx]);
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
        out[idx] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)t * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_static_kv(
    const __hip_bfloat16* xk, const __hip_bfloat16* wk, __hip_bfloat16* sk, __hip_bfloat16* ok,
    const __hip_bfloat16* xv, const __hip_bfloat16* wv, __hip_bfloat16* sv, __hip_bfloat16* ov,
    int T, int C, hipStream_t stream, __hip_bfloat16* snap_k, __hip_bfloat16* snap_v)
{
    if (T < 16 || snap_k || snap_v) {
        hipLaunchKernelGGL(sconv_static_kv_fused_kernel, dim3((C + 255) / 256, 2), dim3(256), 0, stream,
                           xk, wk, sk, ok, snap_k, xv, wv, sv, ov, snap_v, T, C);
        return;
    }
    launch_sconv_static(xk, wk, sk, ok, T, C, stream, snap_k);
    launch_sconv_static(xv, wv, sv, ov, T, C, stream, snap_v);
}

__global__ void sconv_dynamic_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ static_w,
    const __hip_bfloat16* __restrict__ dyn_w,
    __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    __hip_bfloat16* __restrict__ snap,
    int T, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int h = c / head_dim;

    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const float inv_3 = 1.0f / 3.0f;

    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);

    int dyn_stride = num_kv_heads * 4;
    for (int t = 0; t < T; ++t) {
        float xt = __bfloat162float(x[(int64_t)t * C + c]);
        const __hip_bfloat16* dw = dyn_w + (int64_t)t * dyn_stride + h * 4;
        float tap0 = sw0 + __bfloat162float(dw[0]);
        float tap1 = sw1 + __bfloat162float(dw[1]);
        float tap2 = sw2 + __bfloat162float(dw[2]);
        float tap3 = sw3 + __bfloat162float(dw[3]);
        float y = (tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3;
        out[(int64_t)t * C + c] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)t * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

__global__ void sconv_dynamic_prefill_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ static_w,
    const __hip_bfloat16* __restrict__ dyn_w,
    const __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    int T, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    int h = c / head_dim;
    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const __hip_bfloat16* dw = dyn_w + (int64_t)t * (num_kv_heads * 4) + h * 4;
    float tap0 = sw0 + __bfloat162float(dw[0]);
    float tap1 = sw1 + __bfloat162float(dw[1]);
    float tap2 = sw2 + __bfloat162float(dw[2]);
    float tap3 = sw3 + __bfloat162float(dw[3]);
    float xt = __bfloat162float(x[(int64_t)t * C + c]);
    float x1 = (t >= 1) ? __bfloat162float(x[(int64_t)(t - 1) * C + c]) : __bfloat162float(state[2 * C + c]);
    float x2 = (t >= 2) ? __bfloat162float(x[(int64_t)(t - 2) * C + c]) : __bfloat162float(state[(t + 1) * C + c]);
    float x3 = (t >= 3) ? __bfloat162float(x[(int64_t)(t - 3) * C + c]) : __bfloat162float(state[t * C + c]);
    const float inv_3 = 1.0f / 3.0f;
    out[(int64_t)t * C + c] = __float2bfloat16((tap0 * xt + tap1 * x1 + tap2 * x2 + tap3 * x3 + xt) * inv_3);
}

void launch_sconv_dynamic(
    const __hip_bfloat16* x, const __hip_bfloat16* static_w, const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state, __hip_bfloat16* out,
    int T, int num_kv_heads, int head_dim, hipStream_t stream, __hip_bfloat16* snap)
{
    int C = num_kv_heads * head_dim;
    if (T >= 16 && !snap) {
        hipLaunchKernelGGL(sconv_dynamic_prefill_kernel, dim3((C + 31) / 32, (T + 7) / 8), dim3(32, 8), 0, stream,
                           x, static_w, dyn_w, state, out, T, num_kv_heads, head_dim);
        hipLaunchKernelGGL(sconv_update_state_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                           x, state, T, C);
        return;
    }
    hipLaunchKernelGGL(sconv_dynamic_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       x, static_w, dyn_w, state, out, snap, T, num_kv_heads, head_dim);
}

__global__ void sconv_static_batch_verify_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ state_pool,
    __hip_bfloat16* __restrict__ snap_pool,
    const int32_t* __restrict__ d_slot_ids,
    __hip_bfloat16* __restrict__ out,
    int B, int L, int C,
    const __hip_bfloat16* __restrict__ add_a = nullptr,
    const __hip_bfloat16* __restrict__ add_b = nullptr)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= C) return;
    int slot = d_slot_ids[b];
    __hip_bfloat16* state = state_pool + (int64_t)slot * 3 * C;
    __hip_bfloat16* snap = snap_pool ? (snap_pool + (int64_t)slot * 8 * 3 * C) : nullptr;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;
    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);
    for (int l = 0; l < L; ++l) {
        int64_t idx = (int64_t)(b * L + l) * C + c;
        float xt = __bfloat162float(x[idx]);
        __hip_bfloat16 out_v = __float2bfloat16((w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5);
        if (add_a) {
            float acc = __bfloat162float(add_a[idx]);
            if (add_b) acc = __bfloat162float(__float2bfloat16(acc + __bfloat162float(add_b[idx])));
            out_v = __float2bfloat16(acc + __bfloat162float(out_v));
        }
        out[idx] = out_v;
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)l * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_static_batched(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* state_pool,
    const int32_t* d_slot_ids, __hip_bfloat16* out, int B, int C, hipStream_t stream)
{
    hipLaunchKernelGGL(sconv_static_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, weight, state_pool, nullptr, d_slot_ids, out, B, 1, C, nullptr, nullptr);
}

void launch_sconv_static_batch_verify(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* state_pool,
    __hip_bfloat16* snap_pool, const int32_t* d_slot_ids, __hip_bfloat16* out,
    int B, int L, int C, hipStream_t stream,
    const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    hipLaunchKernelGGL(sconv_static_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, weight, state_pool, snap_pool, d_slot_ids, out, B, L, C, add_a, add_b);
}

__global__ void sconv_dynamic_batch_verify_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ static_w,
    const __hip_bfloat16* __restrict__ dyn_w,
    __hip_bfloat16* __restrict__ state_pool,
    __hip_bfloat16* __restrict__ snap_pool,
    const int32_t* __restrict__ d_slot_ids,
    __hip_bfloat16* __restrict__ out,
    int B, int L, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= C) return;
    int h = c / head_dim;
    int slot = d_slot_ids[b];
    __hip_bfloat16* state = state_pool + (int64_t)slot * 3 * C;
    __hip_bfloat16* snap = snap_pool ? (snap_pool + (int64_t)slot * 8 * 3 * C) : nullptr;
    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const float inv_3 = 1.0f / 3.0f;
    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);
    int dyn_stride = num_kv_heads * 4;
    for (int l = 0; l < L; ++l) {
        int row = b * L + l;
        float xt = __bfloat162float(x[(int64_t)row * C + c]);
        const __hip_bfloat16* dw = dyn_w + (int64_t)row * dyn_stride + h * 4;
        float tap0 = sw0 + __bfloat162float(dw[0]);
        float tap1 = sw1 + __bfloat162float(dw[1]);
        float tap2 = sw2 + __bfloat162float(dw[2]);
        float tap3 = sw3 + __bfloat162float(dw[3]);
        out[(int64_t)row * C + c] = __float2bfloat16((tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)l * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_dynamic_batched(
    const __hip_bfloat16* x, const __hip_bfloat16* static_w, const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state_pool, const int32_t* d_slot_ids, __hip_bfloat16* out,
    int B, int num_kv_heads, int head_dim, hipStream_t stream)
{
    int C = num_kv_heads * head_dim;
    hipLaunchKernelGGL(sconv_dynamic_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, static_w, dyn_w, state_pool, nullptr, d_slot_ids, out, B, 1, num_kv_heads, head_dim);
}

void launch_sconv_dynamic_batch_verify(
    const __hip_bfloat16* x, const __hip_bfloat16* static_w, const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state_pool, __hip_bfloat16* snap_pool, const int32_t* d_slot_ids,
    __hip_bfloat16* out, int B, int L, int num_kv_heads, int head_dim, hipStream_t stream)
{
    int C = num_kv_heads * head_dim;
    hipLaunchKernelGGL(sconv_dynamic_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, static_w, dyn_w, state_pool, snap_pool, d_slot_ids, out, B, L, num_kv_heads, head_dim);
}

__global__ void attn_prep_q_r_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    int start_pos, const int32_t* __restrict__ d_pos, int T, bool is_local,
    int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    __hip_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __hip_bfloat16* qs_ptr = q_scale + (int64_t)h * head_dim;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        q_ptr[d] = __float2bfloat16(v * scale);
    }

    __hip_bfloat16* r_ptr = R + ((int64_t)t * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float r_sq = 0.0f;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_sq = fmaf(v, v, r_sq);
    }
    r_sq = block_reduce_sum(r_sq);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_ptr[d] = __float2bfloat16(v * r_sc);
    }
}

__global__ void attn_prep_kv_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_kv_heads || t >= T) return;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    int64_t slot = is_local ? (int64_t)(pos % cache_cap) : paged_kv_pos(block_table, pos);

    const __hip_bfloat16* kin = K_in + ((int64_t)t * n_kv_heads + h) * head_dim;
    const __hip_bfloat16* vin = V_in + ((int64_t)t * n_kv_heads + h) * head_dim;

    float k_sq = 0.0f, v_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float kv = __bfloat162float(kin[d]);
        float vv = __bfloat162float(vin[d]);
        k_sq = fmaf(kv, kv, k_sq);
        v_sq = fmaf(vv, vv, v_sq);
    }
    k_sq = block_reduce_sum(k_sq);
    v_sq = block_reduce_sum(v_sq);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq / (float)head_dim + eps);

    if (k_cache_fp8) {
        float km = 0.0f, vm = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            km = fmaxf(km, fabsf(__bfloat162float(kin[d]) * k_sc));
            vm = fmaxf(vm, fabsf(__bfloat162float(vin[d]) * v_rstd));
        }
        float k_amax = block_reduce_max(km);
        float v_amax = block_reduce_max(vm);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = slot * n_kv_heads + h;
        if (threadIdx.x == 0) {
            k_scale_fp8[sc_idx] = ks;
            v_scale_fp8[sc_idx] = vs;
        }
        uint8_t* kdst = k_cache_fp8 + sc_idx * head_dim;
        uint8_t* vdst = v_cache_fp8 + sc_idx * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = f32_to_e4m3(__bfloat162float(kin[d]) * k_sc * inv_ks);
            vdst[d] = f32_to_e4m3(__bfloat162float(vin[d]) * v_rstd * inv_vs);
        }
    } else {
        __hip_bfloat16* kdst = k_cache + (slot * n_kv_heads + h) * head_dim;
        __hip_bfloat16* vdst = v_cache + (slot * n_kv_heads + h) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = __float2bfloat16(__bfloat162float(kin[d]) * k_sc);
            vdst[d] = __float2bfloat16(__bfloat162float(vin[d]) * v_rstd);
        }
    }
}

__global__ void attn_prep_q_r_wave64_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    int start_pos, const int32_t* __restrict__ d_pos, int T, bool is_local,
    int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int lane = threadIdx.x;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    uint32_t* q_u32 = reinterpret_cast<uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    float2 qsv = bf16x2_u32_to_f32x2(qs_u32[lane]);
    float v0 = qv.x * qsv.x;
    float v1 = qv.y * qsv.y;
    float sum_sq = warp_reduce_sum(fmaf(v0, v0, v1 * v1));
    sum_sq = __shfl(sum_sq, 0);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    q_u32[lane] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

    __hip_bfloat16* r_ptr = R + ((int64_t)t * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float rv = (lane < d_rel) ? (__bfloat162float(r_ptr[lane]) * __bfloat162float(rs_ptr[lane])) : 0.0f;
    float r_sq = warp_reduce_sum(rv * rv);
    r_sq = __shfl(r_sq, 0);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    if (lane < d_rel) {
        r_ptr[lane] = __float2bfloat16(rv * r_sc);
    }
}

__global__ void attn_prep_kv_wave64_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local,
    int n_kv_heads, float qk_clip, float eps,
    const int32_t* __restrict__ block_table,
    __hip_bfloat16* __restrict__ k_bf16_out = nullptr,
    __hip_bfloat16* __restrict__ v_bf16_out = nullptr)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_kv_heads || t >= T) return;
    int lane = threadIdx.x;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    int64_t slot = is_local ? (int64_t)(pos % cache_cap) : paged_kv_pos(block_table, pos);

    const uint32_t* kin = reinterpret_cast<const uint32_t*>(K_in + ((int64_t)t * n_kv_heads + h) * 128);
    const uint32_t* vin = reinterpret_cast<const uint32_t*>(V_in + ((int64_t)t * n_kv_heads + h) * 128);
    float2 kv = bf16x2_u32_to_f32x2(kin[lane]);
    float2 vv = bf16x2_u32_to_f32x2(vin[lane]);

    float k_sq = __shfl(warp_reduce_sum(fmaf(kv.x, kv.x, kv.y * kv.y)), 0);
    float v_sq = __shfl(warp_reduce_sum(fmaf(vv.x, vv.x, vv.y * vv.y)), 0);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq * (1.0f / 128.0f) + eps);

    float k0 = kv.x * k_sc, k1 = kv.y * k_sc;
    float v0 = vv.x * v_rstd, v1 = vv.y * v_rstd;

    if (k_bf16_out && v_bf16_out) {
        reinterpret_cast<uint32_t*>(k_bf16_out + ((int64_t)t * n_kv_heads + h) * 128)[lane] = f32x2_to_bf16x2_u32(k0, k1);
        reinterpret_cast<uint32_t*>(v_bf16_out + ((int64_t)t * n_kv_heads + h) * 128)[lane] = f32x2_to_bf16x2_u32(v0, v1);
    }

    if (k_cache_fp8) {
        float k_amax = __shfl(warp_reduce_max(fmaxf(fabsf(k0), fabsf(k1))), 0);
        float v_amax = __shfl(warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1))), 0);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = slot * n_kv_heads + h;
        if (lane == 0) {
            k_scale_fp8[sc_idx] = ks;
            v_scale_fp8[sc_idx] = vs;
        }
        uint16_t* kdst = reinterpret_cast<uint16_t*>(k_cache_fp8 + sc_idx * 128);
        uint16_t* vdst = reinterpret_cast<uint16_t*>(v_cache_fp8 + sc_idx * 128);
        kdst[lane] = (uint16_t)f32_to_e4m3(k0 * inv_ks) | ((uint16_t)f32_to_e4m3(k1 * inv_ks) << 8);
        vdst[lane] = (uint16_t)f32_to_e4m3(v0 * inv_vs) | ((uint16_t)f32_to_e4m3(v1 * inv_vs) << 8);
    } else {
        uint32_t* kdst = reinterpret_cast<uint32_t*>(k_cache + (slot * n_kv_heads + h) * 128);
        uint32_t* vdst = reinterpret_cast<uint32_t*>(v_cache + (slot * n_kv_heads + h) * 128);
        kdst[lane] = f32x2_to_bf16x2_u32(k0, k1);
        vdst[lane] = f32x2_to_bf16x2_u32(v0, v1);
    }
}

void launch_attn_prep(
    __hip_bfloat16* Q, const __hip_bfloat16* K_in, const __hip_bfloat16* V_in, __hip_bfloat16* R,
    const __hip_bfloat16* q_scale, const __hip_bfloat16* r_scale,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8, const int32_t* block_table,
    __hip_bfloat16* k_bf16_out, __hip_bfloat16* v_bf16_out)
{
    if (has_wave64() && head_dim == 128 && d_rel <= 64) {
        hipLaunchKernelGGL(attn_prep_q_r_wave64_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                           Q, R, q_scale, r_scale, start_pos, d_pos, T, is_local,
                           n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
        hipLaunchKernelGGL(attn_prep_kv_wave64_kernel, dim3(n_kv_heads, T), dim3(64), 0, stream,
                           K_in, V_in, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                           start_pos, d_pos, T, cache_cap, is_local, n_kv_heads, qk_clip, eps, block_table,
                           k_bf16_out, v_bf16_out);
        return;
    }
    hipLaunchKernelGGL(attn_prep_q_r_kernel, dim3(n_heads, T), dim3(128), 0, stream,
                       Q, R, q_scale, r_scale, start_pos, d_pos, T, is_local,
                       n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
    hipLaunchKernelGGL(attn_prep_kv_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                       K_in, V_in, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       start_pos, d_pos, T, cache_cap, is_local, n_kv_heads, head_dim, qk_clip, eps, block_table);
}

__global__ void qrgs_prep_rel_fused_wave64_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const __hip_bfloat16* __restrict__ rel_proj,
    __hip_bfloat16* __restrict__ Q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ sinks_out,
    __hip_bfloat16* __restrict__ rel_logits_out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, bool is_local,
    int n_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int tid = threadIdx.x;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    int q_dim = n_heads * 128;
    int r_dim = n_heads * d_rel;
    int qrgs_dim = 2 * q_dim + r_dim + n_heads;
    const __hip_bfloat16* row = qrgs + (int64_t)t * qrgs_dim;

    __shared__ float s_r[64];

    if (tid < 64) {
        const uint32_t* q_in = reinterpret_cast<const uint32_t*>(row + (int64_t)h * 128);
        const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
        uint32_t* q_dst = reinterpret_cast<uint32_t*>(Q_out + ((int64_t)t * n_heads + h) * 128);
        float2 qv = bf16x2_u32_to_f32x2(q_in[tid]);
        float2 qsv = bf16x2_u32_to_f32x2(qs_u32[tid]);
        float v0 = qv.x * qsv.x;
        float v1 = qv.y * qsv.y;
        float sum_sq = __shfl(warp_reduce_sum(fmaf(v0, v0, v1 * v1)), 0);
        float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
        q_dst[tid] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

        const uint32_t* g_in = reinterpret_cast<const uint32_t*>(row + q_dim + r_dim + (int64_t)h * 128);
        uint32_t* g_dst = reinterpret_cast<uint32_t*>(gate_out + ((int64_t)t * n_heads + h) * 128);
        g_dst[tid] = g_in[tid];
        if (tid == 0) {
            sinks_out[(int64_t)t * n_heads + h] = row[2 * q_dim + r_dim + h];
        }

        const __hip_bfloat16* r_in = row + q_dim + (int64_t)h * d_rel;
        const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
        float rv = (tid < d_rel) ? (__bfloat162float(r_in[tid]) * __bfloat162float(rs_ptr[tid])) : 0.0f;
        float r_sq = __shfl(warp_reduce_sum(rv * rv), 0);
        float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
        if (tid < d_rel) {
            s_r[tid] = __bfloat162float(__float2bfloat16(rv * r_sc));
        }
    }
    __syncthreads();

    __hip_bfloat16* rl_dst = rel_logits_out + ((int64_t)t * n_heads + h) * rel_extent;
    if ((rel_extent & 1) == 0) {
        int re2 = rel_extent >> 1;
        uint32_t* rl2 = reinterpret_cast<uint32_t*>(rl_dst);
        for (int c = tid; c < re2; c += blockDim.x) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int k = 0; k < d_rel; ++k) {
                float rk = s_r[k];
                uint32_t pv = reinterpret_cast<const uint32_t*>(rel_proj + (int64_t)k * rel_extent)[c];
                float2 pf = bf16x2_u32_to_f32x2(pv);
                acc0 = fmaf(rk, pf.x, acc0);
                acc1 = fmaf(rk, pf.y, acc1);
            }
            rl2[c] = f32x2_to_bf16x2_u32(acc0, acc1);
        }
    } else {
        for (int c = tid; c < rel_extent; c += blockDim.x) {
            float acc = 0.0f;
            for (int k = 0; k < d_rel; ++k) {
                acc = fmaf(s_r[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + c]), acc);
            }
            rl_dst[c] = __float2bfloat16(acc);
        }
    }
}

// Wave32 fallback for the fused QRGS preparation.  A Q head contains 128
// scalars, so reducing it as 64 bf16x2 values is only correct for Wave64.
// This scalar version deliberately uses the block reducer across all 128
// lanes and keeps the existing Wave64 kernel untouched.
__global__ void qrgs_prep_rel_fused_wave32_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const __hip_bfloat16* __restrict__ rel_proj,
    __hip_bfloat16* __restrict__ Q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ sinks_out,
    __hip_bfloat16* __restrict__ rel_logits_out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, bool is_local,
    int n_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int tid = threadIdx.x;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    int q_dim = n_heads * 128;
    int r_dim = n_heads * d_rel;
    int qrgs_dim = 2 * q_dim + r_dim + n_heads;
    const __hip_bfloat16* row = qrgs + (int64_t)t * qrgs_dim;

    float qv = 0.0f;
    if (tid < 128) {
        qv = __bfloat162float(row[(int64_t)h * 128 + tid]) *
             __bfloat162float(q_scale[(int64_t)h * 128 + tid]);
    }
    float q_sq = block_reduce_sum(qv * qv);
    float q_sc = fminf(1.0f, qk_clip / (sqrtf(q_sq) + 1e-6f)) * tau;
    if (tid < 128) {
        Q_out[((int64_t)t * n_heads + h) * 128 + tid] = __float2bfloat16(qv * q_sc);
        gate_out[((int64_t)t * n_heads + h) * 128 + tid] =
            row[q_dim + r_dim + (int64_t)h * 128 + tid];
    }
    if (tid == 0) sinks_out[(int64_t)t * n_heads + h] = row[2 * q_dim + r_dim + h];

    float rv = 0.0f;
    if (tid < d_rel) {
        rv = __bfloat162float(row[q_dim + (int64_t)h * d_rel + tid]) *
             __bfloat162float(r_scale[(int64_t)h * d_rel + tid]);
    }
    float r_sq = block_reduce_sum(rv * rv);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    __shared__ float s_r[64];
    if (tid < d_rel) s_r[tid] = __bfloat162float(__float2bfloat16(rv * r_sc));
    __syncthreads();

    __hip_bfloat16* rl_dst = rel_logits_out + ((int64_t)t * n_heads + h) * rel_extent;
    for (int c = tid; c < rel_extent; c += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < d_rel; ++k) {
            acc = fmaf(s_r[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + c]), acc);
        }
        rl_dst[c] = __float2bfloat16(acc);
    }
}

void launch_qrgs_prep_rel_fused(
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    int start_pos, const int32_t* d_pos, int T, bool is_local,
    int n_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha,
    hipStream_t stream)
{
    int threads = (rel_extent >= 256) ? 256 : 64;
    if (has_wave64()) {
        hipLaunchKernelGGL(qrgs_prep_rel_fused_wave64_kernel, dim3(n_heads, T), dim3(threads), 0, stream,
                           qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                           start_pos, d_pos, T, is_local, n_heads, d_rel, rel_extent,
                           qk_clip, rel_clip, log_n_floor, log_alpha);
    } else {
        hipLaunchKernelGGL(qrgs_prep_rel_fused_wave32_kernel, dim3(n_heads, T), dim3(256), 0, stream,
                           qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                           start_pos, d_pos, T, is_local, n_heads, d_rel, rel_extent,
                           qk_clip, rel_clip, log_n_floor, log_alpha);
    }
}

__global__ void kv_sconv_prep_fused_wave64_kernel(
    const __hip_bfloat16* __restrict__ kv_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk,
    const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    __hip_bfloat16* __restrict__ snap_k,
    __hip_bfloat16* __restrict__ snap_v,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap,
    int n_kv_heads, float qk_clip, float eps)
{
    int h = blockIdx.x;
    if (h >= n_kv_heads) return;
    int lane = threadIdx.x;
    int kv_dim = n_kv_heads * 128;
    int c0 = h * 128 + lane * 2;
    int c1 = c0 + 1;
    int base_pos = d_pos ? *d_pos : start_pos;

    float kw0 = __bfloat162float(wk[c0 * 4 + 0]), kw1 = __bfloat162float(wk[c0 * 4 + 1]);
    float kw2 = __bfloat162float(wk[c0 * 4 + 2]), kw3 = __bfloat162float(wk[c0 * 4 + 3]);
    float kw0b = __bfloat162float(wk[c1 * 4 + 0]), kw1b = __bfloat162float(wk[c1 * 4 + 1]);
    float kw2b = __bfloat162float(wk[c1 * 4 + 2]), kw3b = __bfloat162float(wk[c1 * 4 + 3]);

    float vw0 = __bfloat162float(wv[c0 * 4 + 0]), vw1 = __bfloat162float(wv[c0 * 4 + 1]);
    float vw2 = __bfloat162float(wv[c0 * 4 + 2]), vw3 = __bfloat162float(wv[c0 * 4 + 3]);
    float vw0b = __bfloat162float(wv[c1 * 4 + 0]), vw1b = __bfloat162float(wv[c1 * 4 + 1]);
    float vw2b = __bfloat162float(wv[c1 * 4 + 2]), vw3b = __bfloat162float(wv[c1 * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;

    float ks0 = __bfloat162float(sk[0 * kv_dim + c0]), ks1 = __bfloat162float(sk[1 * kv_dim + c0]), ks2 = __bfloat162float(sk[2 * kv_dim + c0]);
    float ks0b = __bfloat162float(sk[0 * kv_dim + c1]), ks1b = __bfloat162float(sk[1 * kv_dim + c1]), ks2b = __bfloat162float(sk[2 * kv_dim + c1]);

    float vs0 = __bfloat162float(sv[0 * kv_dim + c0]), vs1 = __bfloat162float(sv[1 * kv_dim + c0]), vs2 = __bfloat162float(sv[2 * kv_dim + c0]);
    float vs0b = __bfloat162float(sv[0 * kv_dim + c1]), vs1b = __bfloat162float(sv[1 * kv_dim + c1]), vs2b = __bfloat162float(sv[2 * kv_dim + c1]);

    for (int t = 0; t < T; ++t) {
        uint32_t ku, vu;
        if (v_in) {
            ku = reinterpret_cast<const uint32_t*>(kv_in + (int64_t)t * kv_dim + h * 128)[lane];
            vu = reinterpret_cast<const uint32_t*>(v_in + (int64_t)t * kv_dim + h * 128)[lane];
        } else {
            const __hip_bfloat16* row = kv_in + (int64_t)t * (2 * kv_dim);
            ku = reinterpret_cast<const uint32_t*>(row + h * 128)[lane];
            vu = reinterpret_cast<const uint32_t*>(row + kv_dim + h * 128)[lane];
        }
        float2 kf = bf16x2_u32_to_f32x2(ku);
        float2 vf = bf16x2_u32_to_f32x2(vu);

        float ko0 = (fmaf(kw0, ks0, fmaf(kw1, ks1, fmaf(kw2, ks2, kw3 * kf.x))) + kf.x) * inv_sqrt5;
        float ko1 = (fmaf(kw0b, ks0b, fmaf(kw1b, ks1b, fmaf(kw2b, ks2b, kw3b * kf.y))) + kf.y) * inv_sqrt5;
        ks0 = ks1; ks1 = ks2; ks2 = kf.x;
        ks0b = ks1b; ks1b = ks2b; ks2b = kf.y;

        float vo0 = (fmaf(vw0, vs0, fmaf(vw1, vs1, fmaf(vw2, vs2, vw3 * vf.x))) + vf.x) * inv_sqrt5;
        float vo1 = (fmaf(vw0b, vs0b, fmaf(vw1b, vs1b, fmaf(vw2b, vs2b, vw3b * vf.y))) + vf.y) * inv_sqrt5;
        vs0 = vs1; vs1 = vs2; vs2 = vf.x;
        vs0b = vs1b; vs1b = vs2b; vs2b = vf.y;

        if (snap_k && t < 8) {
            __hip_bfloat16* sn = snap_k + (int64_t)t * 3 * kv_dim;
            sn[0 * kv_dim + c0] = __float2bfloat16(ks0); sn[1 * kv_dim + c0] = __float2bfloat16(ks1); sn[2 * kv_dim + c0] = __float2bfloat16(ks2);
            sn[0 * kv_dim + c1] = __float2bfloat16(ks0b); sn[1 * kv_dim + c1] = __float2bfloat16(ks1b); sn[2 * kv_dim + c1] = __float2bfloat16(ks2b);
        }
        if (snap_v && t < 8) {
            __hip_bfloat16* sn = snap_v + (int64_t)t * 3 * kv_dim;
            sn[0 * kv_dim + c0] = __float2bfloat16(vs0); sn[1 * kv_dim + c0] = __float2bfloat16(vs1); sn[2 * kv_dim + c0] = __float2bfloat16(vs2);
            sn[0 * kv_dim + c1] = __float2bfloat16(vs0b); sn[1 * kv_dim + c1] = __float2bfloat16(vs1b); sn[2 * kv_dim + c1] = __float2bfloat16(vs2b);
        }

        ko0 = __bfloat162float(__float2bfloat16(ko0));
        ko1 = __bfloat162float(__float2bfloat16(ko1));
        vo0 = __bfloat162float(__float2bfloat16(vo0));
        vo1 = __bfloat162float(__float2bfloat16(vo1));

        float k_sq = __shfl(warp_reduce_sum(fmaf(ko0, ko0, ko1 * ko1)), 0);
        float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
        float kn0 = ko0 * k_sc, kn1 = ko1 * k_sc;

        float v_sq = __shfl(warp_reduce_sum(fmaf(vo0, vo0, vo1 * vo1)), 0);
        float v_rstd = rsqrtf(v_sq / 128.0f + eps);
        float vn0 = vo0 * v_rstd, vn1 = vo1 * v_rstd;

        int slot_pos = (base_pos + t) % cache_cap;
        if (k_cache_fp8) {
            float k_amax = __shfl(warp_reduce_max(fmaxf(fabsf(kn0), fabsf(kn1))), 0);
            float v_amax = __shfl(warp_reduce_max(fmaxf(fabsf(vn0), fabsf(vn1))), 0);
            float ks_val = fmaxf(k_amax / 448.0f, 1e-12f);
            float vs_val = fmaxf(v_amax / 448.0f, 1e-12f);
            int64_t sc_idx = (int64_t)slot_pos * n_kv_heads + h;
            if (lane == 0) {
                k_scale_fp8[sc_idx] = ks_val;
                v_scale_fp8[sc_idx] = vs_val;
            }
            float iks = 1.0f / ks_val, ivs = 1.0f / vs_val;
            uint8_t* kp = k_cache_fp8 + sc_idx * 128 + lane * 2;
            uint8_t* vp = v_cache_fp8 + sc_idx * 128 + lane * 2;
            kp[0] = f32_to_e4m3(kn0 * iks); kp[1] = f32_to_e4m3(kn1 * iks);
            vp[0] = f32_to_e4m3(vn0 * ivs); vp[1] = f32_to_e4m3(vn1 * ivs);
        } else {
            uint32_t* kd = reinterpret_cast<uint32_t*>(k_cache + ((int64_t)slot_pos * n_kv_heads + h) * 128);
            uint32_t* vd = reinterpret_cast<uint32_t*>(v_cache + ((int64_t)slot_pos * n_kv_heads + h) * 128);
            kd[lane] = f32x2_to_bf16x2_u32(kn0, kn1);
            vd[lane] = f32x2_to_bf16x2_u32(vn0, vn1);
        }
    }

    sk[0 * kv_dim + c0] = __float2bfloat16(ks0); sk[1 * kv_dim + c0] = __float2bfloat16(ks1); sk[2 * kv_dim + c0] = __float2bfloat16(ks2);
    sk[0 * kv_dim + c1] = __float2bfloat16(ks0b); sk[1 * kv_dim + c1] = __float2bfloat16(ks1b); sk[2 * kv_dim + c1] = __float2bfloat16(ks2b);
    sv[0 * kv_dim + c0] = __float2bfloat16(vs0); sv[1 * kv_dim + c0] = __float2bfloat16(vs1); sv[2 * kv_dim + c0] = __float2bfloat16(vs2);
    sv[0 * kv_dim + c1] = __float2bfloat16(vs0b); sv[1 * kv_dim + c1] = __float2bfloat16(vs1b); sv[2 * kv_dim + c1] = __float2bfloat16(vs2b);
}

template <bool RoundBeforeNorm>
__global__ void kv_sconv_prep_fused_wave32_kernel(
    const __hip_bfloat16* __restrict__ kv_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk,
    const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    __hip_bfloat16* __restrict__ snap_k,
    __hip_bfloat16* __restrict__ snap_v,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap,
    int n_kv_heads, float qk_clip, float eps)
{
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_kv_heads) return;
    int kv_dim = n_kv_heads * 128;
    int c = h * 128 + d;
    int base_pos = d_pos ? *d_pos : start_pos;

    float kw0 = __bfloat162float(wk[c * 4 + 0]);
    float kw1 = __bfloat162float(wk[c * 4 + 1]);
    float kw2 = __bfloat162float(wk[c * 4 + 2]);
    float kw3 = __bfloat162float(wk[c * 4 + 3]);
    float vw0 = __bfloat162float(wv[c * 4 + 0]);
    float vw1 = __bfloat162float(wv[c * 4 + 1]);
    float vw2 = __bfloat162float(wv[c * 4 + 2]);
    float vw3 = __bfloat162float(wv[c * 4 + 3]);
    float ks0 = __bfloat162float(sk[0 * kv_dim + c]);
    float ks1 = __bfloat162float(sk[1 * kv_dim + c]);
    float ks2 = __bfloat162float(sk[2 * kv_dim + c]);
    float vs0 = __bfloat162float(sv[0 * kv_dim + c]);
    float vs1 = __bfloat162float(sv[1 * kv_dim + c]);
    float vs2 = __bfloat162float(sv[2 * kv_dim + c]);
    const float inv_sqrt5 = 0.44721359549995793f;

    for (int t = 0; t < T; ++t) {
        const __hip_bfloat16* krow;
        const __hip_bfloat16* vrow;
        if (v_in) {
            krow = kv_in + (int64_t)t * kv_dim;
            vrow = v_in + (int64_t)t * kv_dim;
        } else {
            krow = kv_in + (int64_t)t * (2 * kv_dim);
            vrow = krow + kv_dim;
        }
        float kf = __bfloat162float(krow[c]);
        float vf = __bfloat162float(vrow[c]);
        float ko = (fmaf(kw0, ks0, fmaf(kw1, ks1, fmaf(kw2, ks2, kw3 * kf))) + kf) * inv_sqrt5;
        float vo = (fmaf(vw0, vs0, fmaf(vw1, vs1, fmaf(vw2, vs2, vw3 * vf))) + vf) * inv_sqrt5;
        ks0 = ks1; ks1 = ks2; ks2 = kf;
        vs0 = vs1; vs1 = vs2; vs2 = vf;

        if (snap_k && t < 8) {
            __hip_bfloat16* sn = snap_k + (int64_t)t * 3 * kv_dim;
            sn[0 * kv_dim + c] = __float2bfloat16(ks0);
            sn[1 * kv_dim + c] = __float2bfloat16(ks1);
            sn[2 * kv_dim + c] = __float2bfloat16(ks2);
        }
        if (snap_v && t < 8) {
            __hip_bfloat16* sn = snap_v + (int64_t)t * 3 * kv_dim;
            sn[0 * kv_dim + c] = __float2bfloat16(vs0);
            sn[1 * kv_dim + c] = __float2bfloat16(vs1);
            sn[2 * kv_dim + c] = __float2bfloat16(vs2);
        }

        if (RoundBeforeNorm) {
            ko = __bfloat162float(__float2bfloat16(ko));
            vo = __bfloat162float(__float2bfloat16(vo));
        }
        float k_sq = block_reduce_sum(ko * ko);
        float v_sq = block_reduce_sum(vo * vo);
        float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
        float v_rstd = rsqrtf(v_sq * (1.0f / 128.0f) + eps);
        float kn = ko * k_sc;
        float vn = vo * v_rstd;
        int slot_pos = (base_pos + t) % cache_cap;

        if (k_cache_fp8) {
            float k_amax = block_reduce_max(fabsf(kn));
            float v_amax = block_reduce_max(fabsf(vn));
            float ks_val = fmaxf(k_amax / 448.0f, 1e-12f);
            float vs_val = fmaxf(v_amax / 448.0f, 1e-12f);
            int64_t sc_idx = (int64_t)slot_pos * n_kv_heads + h;
            if (d == 0) {
                k_scale_fp8[sc_idx] = ks_val;
                v_scale_fp8[sc_idx] = vs_val;
            }
            k_cache_fp8[sc_idx * 128 + d] = f32_to_e4m3(kn / ks_val);
            v_cache_fp8[sc_idx * 128 + d] = f32_to_e4m3(vn / vs_val);
        } else {
            k_cache[((int64_t)slot_pos * n_kv_heads + h) * 128 + d] = __float2bfloat16(kn);
            v_cache[((int64_t)slot_pos * n_kv_heads + h) * 128 + d] = __float2bfloat16(vn);
        }
    }

    sk[0 * kv_dim + c] = __float2bfloat16(ks0);
    sk[1 * kv_dim + c] = __float2bfloat16(ks1);
    sk[2 * kv_dim + c] = __float2bfloat16(ks2);
    sv[0 * kv_dim + c] = __float2bfloat16(vs0);
    sv[1 * kv_dim + c] = __float2bfloat16(vs1);
    sv[2 * kv_dim + c] = __float2bfloat16(vs2);
}

void launch_kv_sconv_prep_fused(
    const __hip_bfloat16* kv_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk,
    const __hip_bfloat16* wv, __hip_bfloat16* sv,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    hipStream_t stream,
    __hip_bfloat16* snap_k, __hip_bfloat16* snap_v,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8,
    const __hip_bfloat16* v_in)
{
    if (has_wave64()) {
        hipLaunchKernelGGL(kv_sconv_prep_fused_wave64_kernel, dim3(n_kv_heads), dim3(64), 0, stream,
                           kv_in, v_in, wk, sk, wv, sv, k_cache, v_cache,
                           k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                           snap_k, snap_v, start_pos, d_pos, T, cache_cap,
                           n_kv_heads, qk_clip, eps);
    } else {
        hipLaunchKernelGGL((kv_sconv_prep_fused_wave32_kernel<true>), dim3(n_kv_heads), dim3(128), 0, stream,
                           kv_in, v_in, wk, sk, wv, sv, k_cache, v_cache,
                           k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                           snap_k, snap_v, start_pos, d_pos, T, cache_cap,
                           n_kv_heads, qk_clip, eps);
    }
}

__global__ void qrgs_kv_local_prep_fused_wave64_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const __hip_bfloat16* __restrict__ rel_proj,
    __hip_bfloat16* __restrict__ Q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ sinks_out,
    __hip_bfloat16* __restrict__ rel_logits_out,
    const __hip_bfloat16* __restrict__ kv_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk,
    const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    __hip_bfloat16* __restrict__ snap_k,
    __hip_bfloat16* __restrict__ snap_v,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap,
    int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float eps)
{
    int bx = blockIdx.x;
    int q_blocks = n_heads * T;
    int tid = threadIdx.x;
    if (bx < q_blocks) {
        int t = bx / n_heads;
        int h = bx - t * n_heads;
        int q_dim = n_heads * 128;
        int r_dim = n_heads * d_rel;
        int qrgs_dim = 2 * q_dim + r_dim + n_heads;
        const __hip_bfloat16* row = qrgs + (int64_t)t * qrgs_dim;

        __shared__ float s_r[64];
        if (tid < 64) {
            const uint32_t* q_in = reinterpret_cast<const uint32_t*>(row + (int64_t)h * 128);
            const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
            uint32_t* q_dst = reinterpret_cast<uint32_t*>(Q_out + ((int64_t)t * n_heads + h) * 128);
            float2 qv = bf16x2_u32_to_f32x2(q_in[tid]);
            float2 qsv = bf16x2_u32_to_f32x2(qs_u32[tid]);
            float v0 = qv.x * qsv.x;
            float v1 = qv.y * qsv.y;
            float sum_sq = __shfl(warp_reduce_sum(fmaf(v0, v0, v1 * v1)), 0);
            float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f));
            q_dst[tid] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

            const uint32_t* g_in = reinterpret_cast<const uint32_t*>(row + q_dim + r_dim + (int64_t)h * 128);
            uint32_t* g_dst = reinterpret_cast<uint32_t*>(gate_out + ((int64_t)t * n_heads + h) * 128);
            g_dst[tid] = g_in[tid];
            if (tid == 0) {
                sinks_out[(int64_t)t * n_heads + h] = row[2 * q_dim + r_dim + h];
            }

            const __hip_bfloat16* r_in = row + q_dim + (int64_t)h * d_rel;
            const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
            float rv = (tid < d_rel) ? (__bfloat162float(r_in[tid]) * __bfloat162float(rs_ptr[tid])) : 0.0f;
            float r_sq = __shfl(warp_reduce_sum(rv * rv), 0);
            float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f));
            if (tid < d_rel) {
                s_r[tid] = __bfloat162float(__float2bfloat16(rv * r_sc));
            }
        }
        __syncthreads();

        __hip_bfloat16* rl_dst = rel_logits_out + ((int64_t)t * n_heads + h) * rel_extent;
        if ((rel_extent & 1) == 0) {
            int re2 = rel_extent >> 1;
            uint32_t* rl2 = reinterpret_cast<uint32_t*>(rl_dst);
            for (int c = tid; c < re2; c += blockDim.x) {
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    float rk = s_r[k];
                    uint32_t pv = reinterpret_cast<const uint32_t*>(rel_proj + (int64_t)k * rel_extent)[c];
                    float2 pf = bf16x2_u32_to_f32x2(pv);
                    acc0 = fmaf(rk, pf.x, acc0);
                    acc1 = fmaf(rk, pf.y, acc1);
                }
                rl2[c] = f32x2_to_bf16x2_u32(acc0, acc1);
            }
        } else {
            for (int c = tid; c < rel_extent; c += blockDim.x) {
                float acc = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    acc = fmaf(s_r[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + c]), acc);
                }
                rl_dst[c] = __float2bfloat16(acc);
            }
        }
        return;
    }

    int h = bx - q_blocks;
    if (h >= n_kv_heads || tid >= 64) return;
    int lane = tid;
    int kv_dim = n_kv_heads * 128;
    int c0 = h * 128 + lane * 2;
    int c1 = c0 + 1;
    int base_pos = d_pos ? *d_pos : start_pos;

    float kw0 = __bfloat162float(wk[c0 * 4 + 0]), kw1 = __bfloat162float(wk[c0 * 4 + 1]);
    float kw2 = __bfloat162float(wk[c0 * 4 + 2]), kw3 = __bfloat162float(wk[c0 * 4 + 3]);
    float kw0b = __bfloat162float(wk[c1 * 4 + 0]), kw1b = __bfloat162float(wk[c1 * 4 + 1]);
    float kw2b = __bfloat162float(wk[c1 * 4 + 2]), kw3b = __bfloat162float(wk[c1 * 4 + 3]);

    float vw0 = __bfloat162float(wv[c0 * 4 + 0]), vw1 = __bfloat162float(wv[c0 * 4 + 1]);
    float vw2 = __bfloat162float(wv[c0 * 4 + 2]), vw3 = __bfloat162float(wv[c0 * 4 + 3]);
    float vw0b = __bfloat162float(wv[c1 * 4 + 0]), vw1b = __bfloat162float(wv[c1 * 4 + 1]);
    float vw2b = __bfloat162float(wv[c1 * 4 + 2]), vw3b = __bfloat162float(wv[c1 * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;

    float ks0 = __bfloat162float(sk[0 * kv_dim + c0]), ks1 = __bfloat162float(sk[1 * kv_dim + c0]), ks2 = __bfloat162float(sk[2 * kv_dim + c0]);
    float ks0b = __bfloat162float(sk[0 * kv_dim + c1]), ks1b = __bfloat162float(sk[1 * kv_dim + c1]), ks2b = __bfloat162float(sk[2 * kv_dim + c1]);

    float vs0 = __bfloat162float(sv[0 * kv_dim + c0]), vs1 = __bfloat162float(sv[1 * kv_dim + c0]), vs2 = __bfloat162float(sv[2 * kv_dim + c0]);
    float vs0b = __bfloat162float(sv[0 * kv_dim + c1]), vs1b = __bfloat162float(sv[1 * kv_dim + c1]), vs2b = __bfloat162float(sv[2 * kv_dim + c1]);

    for (int t = 0; t < T; ++t) {
        uint32_t ku, vu;
        if (v_in) {
            ku = reinterpret_cast<const uint32_t*>(kv_in + (int64_t)t * kv_dim + h * 128)[lane];
            vu = reinterpret_cast<const uint32_t*>(v_in + (int64_t)t * kv_dim + h * 128)[lane];
        } else {
            const __hip_bfloat16* row = kv_in + (int64_t)t * (2 * kv_dim);
            ku = reinterpret_cast<const uint32_t*>(row + h * 128)[lane];
            vu = reinterpret_cast<const uint32_t*>(row + kv_dim + h * 128)[lane];
        }
        float2 kf = bf16x2_u32_to_f32x2(ku);
        float2 vf = bf16x2_u32_to_f32x2(vu);

        float ko0 = (fmaf(kw0, ks0, fmaf(kw1, ks1, fmaf(kw2, ks2, kw3 * kf.x))) + kf.x) * inv_sqrt5;
        float ko1 = (fmaf(kw0b, ks0b, fmaf(kw1b, ks1b, fmaf(kw2b, ks2b, kw3b * kf.y))) + kf.y) * inv_sqrt5;
        ks0 = ks1; ks1 = ks2; ks2 = kf.x;
        ks0b = ks1b; ks1b = ks2b; ks2b = kf.y;

        float vo0 = (fmaf(vw0, vs0, fmaf(vw1, vs1, fmaf(vw2, vs2, vw3 * vf.x))) + vf.x) * inv_sqrt5;
        float vo1 = (fmaf(vw0b, vs0b, fmaf(vw1b, vs1b, fmaf(vw2b, vs2b, vw3b * vf.y))) + vf.y) * inv_sqrt5;
        vs0 = vs1; vs1 = vs2; vs2 = vf.x;
        vs0b = vs1b; vs1b = vs2b; vs2b = vf.y;

        if (snap_k && t < 8) {
            __hip_bfloat16* stk = snap_k + (int64_t)t * 3 * kv_dim;
            stk[0 * kv_dim + c0] = __float2bfloat16(ks0); stk[1 * kv_dim + c0] = __float2bfloat16(ks1); stk[2 * kv_dim + c0] = __float2bfloat16(ks2);
            stk[0 * kv_dim + c1] = __float2bfloat16(ks0b); stk[1 * kv_dim + c1] = __float2bfloat16(ks1b); stk[2 * kv_dim + c1] = __float2bfloat16(ks2b);
        }
        if (snap_v && t < 8) {
            __hip_bfloat16* stv = snap_v + (int64_t)t * 3 * kv_dim;
            stv[0 * kv_dim + c0] = __float2bfloat16(vs0); stv[1 * kv_dim + c0] = __float2bfloat16(vs1); stv[2 * kv_dim + c0] = __float2bfloat16(vs2);
            stv[0 * kv_dim + c1] = __float2bfloat16(vs0b); stv[1 * kv_dim + c1] = __float2bfloat16(vs1b); stv[2 * kv_dim + c1] = __float2bfloat16(vs2b);
        }

        float ksq = __shfl(warp_reduce_sum(fmaf(ko0, ko0, ko1 * ko1)), 0);
        float ksc = fminf(1.0f, qk_clip / (sqrtf(ksq) + 1e-6f));
        ko0 *= ksc; ko1 *= ksc;

        float vsq = __shfl(warp_reduce_sum(fmaf(vo0, vo0, vo1 * vo1)), 0);
        float vrstd = rsqrtf(vsq * (1.0f / 128.0f) + eps);
        vo0 *= vrstd; vo1 *= vrstd;

        int64_t slot = (int64_t)((base_pos + t) % cache_cap);
        if (k_cache_fp8) {
            float kamax = __shfl(warp_reduce_max(fmaxf(fabsf(ko0), fabsf(ko1))), 0);
            float k_sc = fmaxf(kamax / 448.0f, 1e-12f);
            float inv_k = 1.0f / k_sc;
            int64_t sc_idx = slot * n_kv_heads + h;
            if (lane == 0) k_scale_fp8[sc_idx] = k_sc;
            uint16_t kp = (uint16_t)f32_to_e4m3(ko0 * inv_k) | ((uint16_t)f32_to_e4m3(ko1 * inv_k) << 8);
            reinterpret_cast<uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane] = kp;

            float vamax = __shfl(warp_reduce_max(fmaxf(fabsf(vo0), fabsf(vo1))), 0);
            float v_sc = fmaxf(vamax / 448.0f, 1e-12f);
            float inv_v = 1.0f / v_sc;
            if (lane == 0) v_scale_fp8[sc_idx] = v_sc;
            uint16_t vp = (uint16_t)f32_to_e4m3(vo0 * inv_v) | ((uint16_t)f32_to_e4m3(vo1 * inv_v) << 8);
            reinterpret_cast<uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane] = vp;
        } else {
            reinterpret_cast<uint32_t*>(k_cache + slot * kv_dim + h * 128)[lane] = f32x2_to_bf16x2_u32(ko0, ko1);
            reinterpret_cast<uint32_t*>(v_cache + slot * kv_dim + h * 128)[lane] = f32x2_to_bf16x2_u32(vo0, vo1);
        }
    }

    sk[0 * kv_dim + c0] = __float2bfloat16(ks0); sk[1 * kv_dim + c0] = __float2bfloat16(ks1); sk[2 * kv_dim + c0] = __float2bfloat16(ks2);
    sk[0 * kv_dim + c1] = __float2bfloat16(ks0b); sk[1 * kv_dim + c1] = __float2bfloat16(ks1b); sk[2 * kv_dim + c1] = __float2bfloat16(ks2b);
    sv[0 * kv_dim + c0] = __float2bfloat16(vs0); sv[1 * kv_dim + c0] = __float2bfloat16(vs1); sv[2 * kv_dim + c0] = __float2bfloat16(vs2);
    sv[0 * kv_dim + c1] = __float2bfloat16(vs0b); sv[1 * kv_dim + c1] = __float2bfloat16(vs1b); sv[2 * kv_dim + c1] = __float2bfloat16(vs2b);
}

void launch_qrgs_kv_local_prep_fused(
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const __hip_bfloat16* kv_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk,
    const __hip_bfloat16* wv, __hip_bfloat16* sv,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap,
    int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    __hip_bfloat16* snap_k, __hip_bfloat16* snap_v,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8)
{
    (void)log_n_floor;
    (void)log_alpha;
    if (has_wave64()) {
        int threads = (rel_extent >= 256) ? 256 : 64;
        hipLaunchKernelGGL(qrgs_kv_local_prep_fused_wave64_kernel, dim3(n_heads * T + n_kv_heads), dim3(threads), 0, stream,
                           qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                           kv_in, v_in, wk, sk, wv, sv, k_cache, v_cache,
                           k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                           snap_k, snap_v, start_pos, d_pos, T, cache_cap,
                           n_heads, n_kv_heads, d_rel, rel_extent, qk_clip, rel_clip, eps);
        return;
    }

    hipLaunchKernelGGL(qrgs_prep_rel_fused_wave32_kernel, dim3(n_heads, T), dim3(256), 0, stream,
                       qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                       start_pos, d_pos, T, true, n_heads, d_rel, rel_extent,
                       qk_clip, rel_clip, 1.0f, 0.0f);
    hipLaunchKernelGGL((kv_sconv_prep_fused_wave32_kernel<false>), dim3(n_kv_heads), dim3(128), 0, stream,
                       kv_in, v_in, wk, sk, wv, sv, k_cache, v_cache,
                       k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       snap_k, snap_v, start_pos, d_pos, T, cache_cap,
                       n_kv_heads, qk_clip, eps);
}

__global__ void sconv_dyn_proj_kv_t1_wave64_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ wk_proj,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wv_proj,
    __hip_bfloat16* __restrict__ out_kv,
    int dyn_dim, int D)
{
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int idx = blockIdx.x * 4 + wid;
    if (idx >= 2 * dyn_dim) return;
    bool is_v = (idx >= dyn_dim);
    int r = is_v ? (idx - dyn_dim) : idx;
    const uint4* x8 = reinterpret_cast<const uint4*>(is_v ? v_in : k_in);
    const uint4* w8 = reinterpret_cast<const uint4*>((is_v ? wv_proj : wk_proj) + (int64_t)r * D);
    int D8 = D >> 3;
    float acc = 0.0f;
    for (int i = lane; i < D8; i += 64) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        float2 x0 = bf16x2_u32_to_f32x2(xv.x);
        float2 x1 = bf16x2_u32_to_f32x2(xv.y);
        float2 x2 = bf16x2_u32_to_f32x2(xv.z);
        float2 x3 = bf16x2_u32_to_f32x2(xv.w);
        float2 w0 = bf16x2_u32_to_f32x2(wv.x);
        float2 w1 = bf16x2_u32_to_f32x2(wv.y);
        float2 w2 = bf16x2_u32_to_f32x2(wv.z);
        float2 w3 = bf16x2_u32_to_f32x2(wv.w);
        acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc))));
        acc = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc))));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out_kv[idx] = __float2bfloat16(acc);
}

__global__ void sconv_dyn_proj_kv_t1_wave32_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ wk_proj,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wv_proj,
    __hip_bfloat16* __restrict__ out_kv,
    int dyn_dim, int D)
{
    int idx = blockIdx.x;
    if (idx >= 2 * dyn_dim) return;
    bool is_v = idx >= dyn_dim;
    int r = is_v ? idx - dyn_dim : idx;
    const __hip_bfloat16* x = is_v ? v_in : k_in;
    const __hip_bfloat16* w = (is_v ? wv_proj : wk_proj) + (int64_t)r * D;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        acc = fmaf(__bfloat162float(x[d]), __bfloat162float(w[d]), acc);
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) out_kv[idx] = __float2bfloat16(acc);
}

__global__ void qrgs_kv_global_prep_fused_t1_wave64_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const __hip_bfloat16* __restrict__ rel_proj,
    __hip_bfloat16* __restrict__ Q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ sinks_out,
    __hip_bfloat16* __restrict__ rel_logits_out,
    const __hip_bfloat16* __restrict__ d_K,
    const __hip_bfloat16* __restrict__ d_V,
    const __hip_bfloat16* __restrict__ dyn_w_kv,
    const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk,
    const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    const int32_t* __restrict__ block_table,
    int start_pos, const int32_t* __restrict__ d_pos, int cache_cap,
    int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps)
{
    int bx = blockIdx.x;
    int tid = threadIdx.x;
    int pos = d_pos ? *d_pos : start_pos;
    if (bx < n_heads) {
        int h = bx;
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        float tau = 1.0f + log_alpha * logf(ratio);
        int q_dim = n_heads * 128;
        int r_dim = n_heads * d_rel;
        __shared__ float s_r[64];
        if (tid < 64) {
            const uint32_t* q_in = reinterpret_cast<const uint32_t*>(qrgs + (int64_t)h * 128);
            const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
            uint32_t* q_dst = reinterpret_cast<uint32_t*>(Q_out + (int64_t)h * 128);
            float2 qv = bf16x2_u32_to_f32x2(q_in[tid]);
            float2 qsv = bf16x2_u32_to_f32x2(qs_u32[tid]);
            float v0 = qv.x * qsv.x;
            float v1 = qv.y * qsv.y;
            float sum_sq = __shfl(warp_reduce_sum(fmaf(v0, v0, v1 * v1)), 0);
            float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
            q_dst[tid] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

            const uint32_t* g_in = reinterpret_cast<const uint32_t*>(qrgs + q_dim + r_dim + (int64_t)h * 128);
            uint32_t* g_dst = reinterpret_cast<uint32_t*>(gate_out + (int64_t)h * 128);
            g_dst[tid] = g_in[tid];
            if (tid == 0) sinks_out[h] = qrgs[2 * q_dim + r_dim + h];

            const __hip_bfloat16* r_in = qrgs + q_dim + (int64_t)h * d_rel;
            const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
            float rv = (tid < d_rel) ? (__bfloat162float(r_in[tid]) * __bfloat162float(rs_ptr[tid])) : 0.0f;
            float r_sq = __shfl(warp_reduce_sum(rv * rv), 0);
            float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
            if (tid < d_rel) s_r[tid] = __bfloat162float(__float2bfloat16(rv * r_sc));
        }
        __syncthreads();
        __hip_bfloat16* rl_dst = rel_logits_out + (int64_t)h * rel_extent;
        if ((rel_extent & 1) == 0) {
            int re2 = rel_extent >> 1;
            uint32_t* rl2 = reinterpret_cast<uint32_t*>(rl_dst);
            for (int c = tid; c < re2; c += blockDim.x) {
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    float rk = s_r[k];
                    uint32_t pv = reinterpret_cast<const uint32_t*>(rel_proj + (int64_t)k * rel_extent)[c];
                    float2 pf = bf16x2_u32_to_f32x2(pv);
                    acc0 = fmaf(rk, pf.x, acc0);
                    acc1 = fmaf(rk, pf.y, acc1);
                }
                rl2[c] = f32x2_to_bf16x2_u32(acc0, acc1);
            }
        } else {
            for (int c = tid; c < rel_extent; c += blockDim.x) {
                float acc = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    acc = fmaf(s_r[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + c]), acc);
                }
                rl_dst[c] = __float2bfloat16(acc);
            }
        }
        return;
    }

    int h = bx - n_heads;
    if (h >= n_kv_heads || tid >= 64) return;
    int lane = tid;
    int kv_dim = n_kv_heads * 128;
    int c0 = h * 128 + lane * 2;
    int c1 = c0 + 1;
    int dyn_dim = n_kv_heads * 4;
    const float inv_3 = 1.0f / 3.0f;

    const __hip_bfloat16* dwk = dyn_w_kv + h * 4;
    const __hip_bfloat16* dwv = dyn_w_kv + dyn_dim + h * 4;
    float dkw0 = __bfloat162float(dwk[0]), dkw1 = __bfloat162float(dwk[1]);
    float dkw2 = __bfloat162float(dwk[2]), dkw3 = __bfloat162float(dwk[3]);
    float dvw0 = __bfloat162float(dwv[0]), dvw1 = __bfloat162float(dwv[1]);
    float dvw2 = __bfloat162float(dwv[2]), dvw3 = __bfloat162float(dwv[3]);

    uint32_t ku = reinterpret_cast<const uint32_t*>(d_K + h * 128)[lane];
    uint32_t vu = reinterpret_cast<const uint32_t*>(d_V + h * 128)[lane];
    float2 kf = bf16x2_u32_to_f32x2(ku);
    float2 vf = bf16x2_u32_to_f32x2(vu);

    float ks0 = __bfloat162float(sk[0 * kv_dim + c0]), ks1 = __bfloat162float(sk[1 * kv_dim + c0]), ks2 = __bfloat162float(sk[2 * kv_dim + c0]);
    float ks0b = __bfloat162float(sk[0 * kv_dim + c1]), ks1b = __bfloat162float(sk[1 * kv_dim + c1]), ks2b = __bfloat162float(sk[2 * kv_dim + c1]);
    float ko0 = ((__bfloat162float(wk[0 * kv_dim + c0]) + dkw0) * kf.x + (__bfloat162float(wk[1 * kv_dim + c0]) + dkw1) * ks2 +
                 (__bfloat162float(wk[2 * kv_dim + c0]) + dkw2) * ks1 + (__bfloat162float(wk[3 * kv_dim + c0]) + dkw3) * ks0 + kf.x) * inv_3;
    float ko1 = ((__bfloat162float(wk[0 * kv_dim + c1]) + dkw0) * kf.y + (__bfloat162float(wk[1 * kv_dim + c1]) + dkw1) * ks2b +
                 (__bfloat162float(wk[2 * kv_dim + c1]) + dkw2) * ks1b + (__bfloat162float(wk[3 * kv_dim + c1]) + dkw3) * ks0b + kf.y) * inv_3;
    sk[0 * kv_dim + c0] = __float2bfloat16(ks1); sk[1 * kv_dim + c0] = __float2bfloat16(ks2); sk[2 * kv_dim + c0] = __float2bfloat16(kf.x);
    sk[0 * kv_dim + c1] = __float2bfloat16(ks1b); sk[1 * kv_dim + c1] = __float2bfloat16(ks2b); sk[2 * kv_dim + c1] = __float2bfloat16(kf.y);

    float vs0 = __bfloat162float(sv[0 * kv_dim + c0]), vs1 = __bfloat162float(sv[1 * kv_dim + c0]), vs2 = __bfloat162float(sv[2 * kv_dim + c0]);
    float vs0b = __bfloat162float(sv[0 * kv_dim + c1]), vs1b = __bfloat162float(sv[1 * kv_dim + c1]), vs2b = __bfloat162float(sv[2 * kv_dim + c1]);
    float vo0 = ((__bfloat162float(wv[0 * kv_dim + c0]) + dvw0) * vf.x + (__bfloat162float(wv[1 * kv_dim + c0]) + dvw1) * vs2 +
                 (__bfloat162float(wv[2 * kv_dim + c0]) + dvw2) * vs1 + (__bfloat162float(wv[3 * kv_dim + c0]) + dvw3) * vs0 + vf.x) * inv_3;
    float vo1 = ((__bfloat162float(wv[0 * kv_dim + c1]) + dvw0) * vf.y + (__bfloat162float(wv[1 * kv_dim + c1]) + dvw1) * vs2b +
                 (__bfloat162float(wv[2 * kv_dim + c1]) + dvw2) * vs1b + (__bfloat162float(wv[3 * kv_dim + c1]) + dvw3) * vs0b + vf.y) * inv_3;
    sv[0 * kv_dim + c0] = __float2bfloat16(vs1); sv[1 * kv_dim + c0] = __float2bfloat16(vs2); sv[2 * kv_dim + c0] = __float2bfloat16(vf.x);
    sv[0 * kv_dim + c1] = __float2bfloat16(vs1b); sv[1 * kv_dim + c1] = __float2bfloat16(vs2b); sv[2 * kv_dim + c1] = __float2bfloat16(vf.y);

    ko0 = __bfloat162float(__float2bfloat16(ko0));
    ko1 = __bfloat162float(__float2bfloat16(ko1));
    vo0 = __bfloat162float(__float2bfloat16(vo0));
    vo1 = __bfloat162float(__float2bfloat16(vo1));

    float ksq = __shfl(warp_reduce_sum(fmaf(ko0, ko0, ko1 * ko1)), 0);
    float ksc = fminf(1.0f, qk_clip / (sqrtf(ksq) + 1e-6f));
    ko0 *= ksc; ko1 *= ksc;

    float vsq = __shfl(warp_reduce_sum(fmaf(vo0, vo0, vo1 * vo1)), 0);
    float vrstd = rsqrtf(vsq * (1.0f / 128.0f) + eps);
    vo0 *= vrstd; vo1 *= vrstd;

    int64_t slot = block_table ? paged_kv_pos(block_table, pos) : (int64_t)pos;
    if (k_cache_fp8) {
        float kamax = __shfl(warp_reduce_max(fmaxf(fabsf(ko0), fabsf(ko1))), 0);
        float k_sc = fmaxf(kamax / 448.0f, 1e-12f);
        float inv_k = 1.0f / k_sc;
        int64_t sc_idx = slot * n_kv_heads + h;
        if (lane == 0) k_scale_fp8[sc_idx] = k_sc;
        uint16_t kp = (uint16_t)f32_to_e4m3(ko0 * inv_k) | ((uint16_t)f32_to_e4m3(ko1 * inv_k) << 8);
        reinterpret_cast<uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane] = kp;

        float vamax = __shfl(warp_reduce_max(fmaxf(fabsf(vo0), fabsf(vo1))), 0);
        float v_sc = fmaxf(vamax / 448.0f, 1e-12f);
        float inv_v = 1.0f / v_sc;
        if (lane == 0) v_scale_fp8[sc_idx] = v_sc;
        uint16_t vp = (uint16_t)f32_to_e4m3(vo0 * inv_v) | ((uint16_t)f32_to_e4m3(vo1 * inv_v) << 8);
        reinterpret_cast<uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane] = vp;
    } else {
        reinterpret_cast<uint32_t*>(k_cache + slot * kv_dim + h * 128)[lane] = f32x2_to_bf16x2_u32(ko0, ko1);
        reinterpret_cast<uint32_t*>(v_cache + slot * kv_dim + h * 128)[lane] = f32x2_to_bf16x2_u32(vo0, vo1);
    }
}

__global__ void kv_global_prep_fused_t1_wave32_kernel(
    const __hip_bfloat16* __restrict__ d_K,
    const __hip_bfloat16* __restrict__ d_V,
    const __hip_bfloat16* __restrict__ dyn_w_kv,
    const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk,
    const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    const int32_t* __restrict__ block_table,
    int start_pos, const int32_t* __restrict__ d_pos,
    int n_kv_heads, float qk_clip, float eps)
{
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_kv_heads) return;
    int pos = d_pos ? *d_pos : start_pos;
    int kv_dim = n_kv_heads * 128;
    int c = h * 128 + d;
    int dyn_dim = n_kv_heads * 4;
    const __hip_bfloat16* dwk = dyn_w_kv + h * 4;
    const __hip_bfloat16* dwv = dyn_w_kv + dyn_dim + h * 4;
    float kf = __bfloat162float(d_K[c]);
    float vf = __bfloat162float(d_V[c]);

    float ks0 = __bfloat162float(sk[0 * kv_dim + c]);
    float ks1 = __bfloat162float(sk[1 * kv_dim + c]);
    float ks2 = __bfloat162float(sk[2 * kv_dim + c]);
    float vs0 = __bfloat162float(sv[0 * kv_dim + c]);
    float vs1 = __bfloat162float(sv[1 * kv_dim + c]);
    float vs2 = __bfloat162float(sv[2 * kv_dim + c]);
    const float inv_3 = 1.0f / 3.0f;
    float ko = ((__bfloat162float(wk[0 * kv_dim + c]) + __bfloat162float(dwk[0])) * kf +
                (__bfloat162float(wk[1 * kv_dim + c]) + __bfloat162float(dwk[1])) * ks2 +
                (__bfloat162float(wk[2 * kv_dim + c]) + __bfloat162float(dwk[2])) * ks1 +
                (__bfloat162float(wk[3 * kv_dim + c]) + __bfloat162float(dwk[3])) * ks0 + kf) * inv_3;
    float vo = ((__bfloat162float(wv[0 * kv_dim + c]) + __bfloat162float(dwv[0])) * vf +
                (__bfloat162float(wv[1 * kv_dim + c]) + __bfloat162float(dwv[1])) * vs2 +
                (__bfloat162float(wv[2 * kv_dim + c]) + __bfloat162float(dwv[2])) * vs1 +
                (__bfloat162float(wv[3 * kv_dim + c]) + __bfloat162float(dwv[3])) * vs0 + vf) * inv_3;

    sk[0 * kv_dim + c] = __float2bfloat16(ks1);
    sk[1 * kv_dim + c] = __float2bfloat16(ks2);
    sk[2 * kv_dim + c] = __float2bfloat16(kf);
    sv[0 * kv_dim + c] = __float2bfloat16(vs1);
    sv[1 * kv_dim + c] = __float2bfloat16(vs2);
    sv[2 * kv_dim + c] = __float2bfloat16(vf);

    ko = __bfloat162float(__float2bfloat16(ko));
    vo = __bfloat162float(__float2bfloat16(vo));
    float k_sq = block_reduce_sum(ko * ko);
    float v_sq = block_reduce_sum(vo * vo);
    float kn = ko * fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float vn = vo * rsqrtf(v_sq * (1.0f / 128.0f) + eps);
    int64_t slot = block_table ? paged_kv_pos(block_table, pos) : (int64_t)pos;

    if (k_cache_fp8) {
        float k_amax = block_reduce_max(fabsf(kn));
        float v_amax = block_reduce_max(fabsf(vn));
        float ks_val = fmaxf(k_amax / 448.0f, 1e-12f);
        float vs_val = fmaxf(v_amax / 448.0f, 1e-12f);
        int64_t sc_idx = slot * n_kv_heads + h;
        if (d == 0) {
            k_scale_fp8[sc_idx] = ks_val;
            v_scale_fp8[sc_idx] = vs_val;
        }
        k_cache_fp8[sc_idx * 128 + d] = f32_to_e4m3(kn / ks_val);
        v_cache_fp8[sc_idx * 128 + d] = f32_to_e4m3(vn / vs_val);
    } else {
        k_cache[(slot * n_kv_heads + h) * 128 + d] = __float2bfloat16(kn);
        v_cache[(slot * n_kv_heads + h) * 128 + d] = __float2bfloat16(vn);
    }
}

void launch_qrgs_kv_global_prep_fused(
    const __hip_bfloat16* k_in, const __hip_bfloat16* k_sconv_proj,
    const __hip_bfloat16* v_in_act, const __hip_bfloat16* v_sconv_proj,
    __hip_bfloat16* dyn_w_buf,
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const __hip_bfloat16* d_K, const __hip_bfloat16* d_V,
    const __hip_bfloat16* wk, __hip_bfloat16* sk,
    const __hip_bfloat16* wv, __hip_bfloat16* sv,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int cache_cap,
    int D, int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8,
    const int32_t* block_table)
{
    int dyn_dim = n_kv_heads * 4;
    if (has_wave64()) {
        hipLaunchKernelGGL(sconv_dyn_proj_kv_t1_wave64_kernel, dim3((2 * dyn_dim + 3) / 4), dim3(256), 0, stream,
                           k_in, k_sconv_proj, v_in_act, v_sconv_proj, dyn_w_buf, dyn_dim, D);
        int threads = (rel_extent >= 256) ? 256 : 64;
        hipLaunchKernelGGL(qrgs_kv_global_prep_fused_t1_wave64_kernel, dim3(n_heads + n_kv_heads), dim3(threads), 0, stream,
                           qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                           d_K, d_V, dyn_w_buf, wk, sk, wv, sv, k_cache, v_cache,
                           k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8, block_table,
                           start_pos, d_pos, cache_cap, n_heads, n_kv_heads, d_rel, rel_extent,
                           qk_clip, rel_clip, log_n_floor, log_alpha, eps);
        return;
    }

    hipLaunchKernelGGL(sconv_dyn_proj_kv_t1_wave32_kernel, dim3(2 * dyn_dim), dim3(256), 0, stream,
                       k_in, k_sconv_proj, v_in_act, v_sconv_proj, dyn_w_buf, dyn_dim, D);
    hipLaunchKernelGGL(qrgs_prep_rel_fused_wave32_kernel, dim3(n_heads, 1), dim3(256), 0, stream,
                       qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                       start_pos, d_pos, 1, false, n_heads, d_rel, rel_extent,
                       qk_clip, rel_clip, log_n_floor, log_alpha);
    hipLaunchKernelGGL(kv_global_prep_fused_t1_wave32_kernel, dim3(n_kv_heads), dim3(128), 0, stream,
                       d_K, d_V, dyn_w_buf, wk, sk, wv, sv, k_cache, v_cache,
                       k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8, block_table,
                       start_pos, d_pos, n_kv_heads, qk_clip, eps);
    (void)cache_cap;
}

void launch_attn_prep_kv_only(
    const __hip_bfloat16* K_in, const __hip_bfloat16* V_in,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8, const int32_t* block_table,
    __hip_bfloat16* k_bf16_out, __hip_bfloat16* v_bf16_out)
{
    if (has_wave64() && head_dim == 128) {
        hipLaunchKernelGGL(attn_prep_kv_wave64_kernel, dim3(n_kv_heads, T), dim3(64), 0, stream,
                           K_in, V_in, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                           start_pos, d_pos, T, cache_cap, is_local, n_kv_heads, qk_clip, eps, block_table,
                           k_bf16_out, v_bf16_out);
        return;
    }
    hipLaunchKernelGGL(attn_prep_kv_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                       K_in, V_in, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       start_pos, d_pos, T, cache_cap, is_local, n_kv_heads, head_dim, qk_clip, eps, block_table);
}

__global__ void attn_prep_q_r_batched_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const int32_t* __restrict__ d_positions,
    int B, int L, bool is_local,
    int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int b = row / L;
    int l = row - b * L;
    int pos = d_positions[b] + l;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    __hip_bfloat16* q_ptr = Q + ((int64_t)row * n_heads + h) * head_dim;
    const __hip_bfloat16* qs_ptr = q_scale + (int64_t)h * head_dim;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        q_ptr[d] = __float2bfloat16(v * scale);
    }

    __hip_bfloat16* r_ptr = R + ((int64_t)row * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float r_sq = 0.0f;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_sq = fmaf(v, v, r_sq);
    }
    r_sq = block_reduce_sum(r_sq);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_ptr[d] = __float2bfloat16(v * r_sc);
    }
}

__global__ void attn_prep_kv_batched_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache_pool,
    __hip_bfloat16* __restrict__ v_cache_pool,
    uint8_t* __restrict__ k_cache_fp8_pool,
    uint8_t* __restrict__ v_cache_fp8_pool,
    float* __restrict__ k_scale_fp8_pool,
    float* __restrict__ v_scale_fp8_pool,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_kv_heads || row >= B * L) return;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int pos = d_positions[b] + l;

    int64_t kv_pos;
    if (is_local) {
        kv_pos = (int64_t)slot_id * cache_cap + (pos % cache_cap);
    } else {
        const int32_t* bt = block_tables ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
        kv_pos = bt ? paged_kv_pos(bt, pos) : ((int64_t)slot_id * cache_cap + pos);
    }

    const __hip_bfloat16* kin = K_in + ((int64_t)row * n_kv_heads + h) * head_dim;
    const __hip_bfloat16* vin = V_in + ((int64_t)row * n_kv_heads + h) * head_dim;

    float k_sq = 0.0f, v_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float kv = __bfloat162float(kin[d]);
        float vv = __bfloat162float(vin[d]);
        k_sq = fmaf(kv, kv, k_sq);
        v_sq = fmaf(vv, vv, v_sq);
    }
    k_sq = block_reduce_sum(k_sq);
    v_sq = block_reduce_sum(v_sq);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq / (float)head_dim + eps);

    if (k_cache_fp8_pool) {
        float km = 0.0f, vm = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            km = fmaxf(km, fabsf(__bfloat162float(kin[d]) * k_sc));
            vm = fmaxf(vm, fabsf(__bfloat162float(vin[d]) * v_rstd));
        }
        float k_amax = block_reduce_max(km);
        float v_amax = block_reduce_max(vm);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = kv_pos * n_kv_heads + h;
        if (threadIdx.x == 0) {
            k_scale_fp8_pool[sc_idx] = ks;
            v_scale_fp8_pool[sc_idx] = vs;
        }
        uint8_t* kdst = k_cache_fp8_pool + sc_idx * head_dim;
        uint8_t* vdst = v_cache_fp8_pool + sc_idx * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = f32_to_e4m3(__bfloat162float(kin[d]) * k_sc * inv_ks);
            vdst[d] = f32_to_e4m3(__bfloat162float(vin[d]) * v_rstd * inv_vs);
        }
    } else {
        __hip_bfloat16* kdst = k_cache_pool + (kv_pos * n_kv_heads + h) * head_dim;
        __hip_bfloat16* vdst = v_cache_pool + (kv_pos * n_kv_heads + h) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = __float2bfloat16(__bfloat162float(kin[d]) * k_sc);
            vdst[d] = __float2bfloat16(__bfloat162float(vin[d]) * v_rstd);
        }
    }
}

__global__ void attn_prep_q_r_batched_wave64_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const int32_t* __restrict__ d_positions,
    int B, int L, bool is_local,
    int n_heads, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int lane = threadIdx.x;
    int b = row / L;
    int l = row - b * L;
    int pos = d_positions[b] + l;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    uint32_t* q_u32 = reinterpret_cast<uint32_t*>(Q + ((int64_t)row * n_heads + h) * 128);
    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    float2 qsv = bf16x2_u32_to_f32x2(qs_u32[lane]);
    float v0 = qv.x * qsv.x;
    float v1 = qv.y * qsv.y;
    float sum_sq = __shfl(warp_reduce_sum(fmaf(v0, v0, v1 * v1)), 0);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    q_u32[lane] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

    __hip_bfloat16* r_ptr = R + ((int64_t)row * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float rv = (lane < d_rel) ? (__bfloat162float(r_ptr[lane]) * __bfloat162float(rs_ptr[lane])) : 0.0f;
    float r_sq = __shfl(warp_reduce_sum(rv * rv), 0);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    if (lane < d_rel) r_ptr[lane] = __float2bfloat16(rv * r_sc);
}

__global__ void attn_prep_kv_batched_wave64_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache_pool,
    __hip_bfloat16* __restrict__ v_cache_pool,
    uint8_t* __restrict__ k_cache_fp8_pool,
    uint8_t* __restrict__ v_cache_fp8_pool,
    float* __restrict__ k_scale_fp8_pool,
    float* __restrict__ v_scale_fp8_pool,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local,
    int n_kv_heads, float qk_clip, float eps,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_kv_heads || row >= B * L) return;
    int lane = threadIdx.x;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int pos = d_positions[b] + l;

    int64_t kv_pos;
    if (is_local) {
        kv_pos = (int64_t)slot_id * cache_cap + (pos % cache_cap);
    } else {
        const int32_t* bt = block_tables ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
        kv_pos = bt ? paged_kv_pos(bt, pos) : ((int64_t)slot_id * cache_cap + pos);
    }

    const uint32_t* kin = reinterpret_cast<const uint32_t*>(K_in + ((int64_t)row * n_kv_heads + h) * 128);
    const uint32_t* vin = reinterpret_cast<const uint32_t*>(V_in + ((int64_t)row * n_kv_heads + h) * 128);
    float2 kv = bf16x2_u32_to_f32x2(kin[lane]);
    float2 vv = bf16x2_u32_to_f32x2(vin[lane]);

    float k_sq = __shfl(warp_reduce_sum(fmaf(kv.x, kv.x, kv.y * kv.y)), 0);
    float v_sq = __shfl(warp_reduce_sum(fmaf(vv.x, vv.x, vv.y * vv.y)), 0);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq * (1.0f / 128.0f) + eps);
    float k0 = kv.x * k_sc, k1 = kv.y * k_sc;
    float v0 = vv.x * v_rstd, v1 = vv.y * v_rstd;

    if (k_cache_fp8_pool) {
        float k_amax = __shfl(warp_reduce_max(fmaxf(fabsf(k0), fabsf(k1))), 0);
        float v_amax = __shfl(warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1))), 0);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = kv_pos * n_kv_heads + h;
        if (lane == 0) {
            k_scale_fp8_pool[sc_idx] = ks;
            v_scale_fp8_pool[sc_idx] = vs;
        }
        uint16_t* kdst = reinterpret_cast<uint16_t*>(k_cache_fp8_pool + sc_idx * 128);
        uint16_t* vdst = reinterpret_cast<uint16_t*>(v_cache_fp8_pool + sc_idx * 128);
        kdst[lane] = (uint16_t)f32_to_e4m3(k0 * inv_ks) | ((uint16_t)f32_to_e4m3(k1 * inv_ks) << 8);
        vdst[lane] = (uint16_t)f32_to_e4m3(v0 * inv_vs) | ((uint16_t)f32_to_e4m3(v1 * inv_vs) << 8);
    } else {
        uint32_t* kdst = reinterpret_cast<uint32_t*>(k_cache_pool + (kv_pos * n_kv_heads + h) * 128);
        uint32_t* vdst = reinterpret_cast<uint32_t*>(v_cache_pool + (kv_pos * n_kv_heads + h) * 128);
        kdst[lane] = f32x2_to_bf16x2_u32(k0, k1);
        vdst[lane] = f32x2_to_bf16x2_u32(v0, v1);
    }
}

void launch_attn_prep_batched(
    __hip_bfloat16* Q, const __hip_bfloat16* K_in, const __hip_bfloat16* V_in, __hip_bfloat16* R,
    const __hip_bfloat16* q_scale, const __hip_bfloat16* r_scale,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8_pool, uint8_t* v_cache_fp8_pool,
    float* k_scale_fp8_pool, float* v_scale_fp8_pool,
    const int32_t* block_tables, int max_blocks_per_seq)
{
    if (has_wave64() && head_dim == 128 && d_rel <= 64) {
        hipLaunchKernelGGL(attn_prep_q_r_batched_wave64_kernel, dim3(n_heads, B * L), dim3(64), 0, stream,
                           Q, R, q_scale, r_scale, d_positions, B, L, is_local,
                           n_heads, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
        hipLaunchKernelGGL(attn_prep_kv_batched_wave64_kernel, dim3(n_kv_heads, B * L), dim3(64), 0, stream,
                           K_in, V_in, k_cache_pool, v_cache_pool,
                           k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                           d_slot_ids, d_positions, B, L, cache_cap, is_local,
                           n_kv_heads, qk_clip, eps, block_tables, max_blocks_per_seq);
        return;
    }
    hipLaunchKernelGGL(attn_prep_q_r_batched_kernel, dim3(n_heads, B * L), dim3(128), 0, stream,
                       Q, R, q_scale, r_scale, d_positions, B, L, is_local,
                       n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
    hipLaunchKernelGGL(attn_prep_kv_batched_kernel, dim3(n_kv_heads, B * L), dim3(128), 0, stream,
                       K_in, V_in, k_cache_pool, v_cache_pool,
                       k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                       d_slot_ids, d_positions, B, L, cache_cap, is_local,
                       n_kv_heads, head_dim, qk_clip, eps, block_tables, max_blocks_per_seq);
}

__global__ void attention_general_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const __hip_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    int d = threadIdx.x;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
    float l_val = 1.0f;
    float acc = 0.0f;

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = k_start; kp < k_end; ++kp) {
        int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
        float kv_val = 0.0f;
        float vv_val = 0.0f;
        if (k_cache_fp8) {
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            if (d < head_dim) {
                kv_val = e4m3_to_f32(k_cache_fp8[sc_idx * head_dim + d]) * ks;
                vv_val = e4m3_to_f32(v_cache_fp8[sc_idx * head_dim + d]) * vs;
            }
        } else {
            const __hip_bfloat16* k_ptr = k_cache + slot * kv_stride + kv_h * head_dim;
            const __hip_bfloat16* v_ptr = v_cache + slot * kv_stride + kv_h * head_dim;
            if (d < head_dim) {
                kv_val = __bfloat162float(k_ptr[d]);
                vv_val = __bfloat162float(v_ptr[d]);
            }
        }
        float dot = block_reduce_sum(qv * kv_val) * inv_sqrt_d;
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            dot += __bfloat162float(r_ptr[dist]);
        }
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv_val;
        m_val = m_new;
    }

    if (d < head_dim) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * head_dim;
        __hip_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * head_dim;
        float gv = __bfloat162float(g_ptr[d]);
        float sig = 1.0f / (1.0f + expf(-gv));
        o_ptr[d] = __float2bfloat16((acc / l_val) * sig);
    }
}

__global__ void attention_decode_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int lane = threadIdx.x;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
    float l_val = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8) {
        for (int kp = k_start; kp < k_end; ++kp) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = k_start; kp < k_end; ++kp) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
    float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
    float inv_l = 1.0f / l_val;
    float s0 = 1.0f / (1.0f + expf(-gv.x));
    float s1 = 1.0f / (1.0f + expf(-gv.y));
    o_u32[lane] = f32x2_to_bf16x2_u32((acc0 * inv_l) * s0, (acc1 * inv_l) * s1);
}

__global__ void attention_decode_16wave_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8) {
        int kp = k_start + wid;
        for (; kp + 16 < k_end; kp += 32) {
            int64_t s0 = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            int64_t s1 = is_local ? (int64_t)((kp + 16) % cache_cap) : paged_kv_pos(block_table, kp + 16);
            int64_t i0 = s0 * n_kv_heads + kv_h;
            int64_t i1 = s1 * n_kv_heads + kv_h;
            float ks0 = k_scale_fp8[i0], vs0 = v_scale_fp8[i0];
            float ks1 = k_scale_fp8[i1], vs1 = v_scale_fp8[i1];
            uint16_t kp0 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i0 * 128)[lane];
            uint16_t vp0 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i0 * 128)[lane];
            uint16_t kp1 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i1 * 128)[lane];
            uint16_t vp1 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i1 * 128)[lane];
            {
                float k0 = e4m3_to_f32(kp0 & 0xFFu) * ks0;
                float k1 = e4m3_to_f32(kp0 >> 8) * ks0;
                float v0 = e4m3_to_f32(vp0 & 0xFFu) * vs0;
                float v1 = e4m3_to_f32(vp0 >> 8) * vs0;
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - kp;
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
            {
                float k0 = e4m3_to_f32(kp1 & 0xFFu) * ks1;
                float k1 = e4m3_to_f32(kp1 >> 8) * ks1;
                float v0 = e4m3_to_f32(vp1 & 0xFFu) * vs1;
                float v1 = e4m3_to_f32(vp1 >> 8) * vs1;
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - (kp + 16);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
        }
        for (; kp < k_end; kp += 16) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = k_start + wid; kp < k_end; kp += 16) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_o0[16][64];
    __shared__ float sm_o1[16][64];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    sm_o0[wid][lane] = acc0;
    sm_o1[wid][lane] = acc1;
    __syncthreads();

    if (wid == 0) {
        float sink_v = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
        float lm = (lane < 16 && sm_l[lane] > 0.0f) ? sm_m[lane] : sink_v;
        float g_m = __shfl(warp_reduce_max(lm), 0);
        float w_lane = (lane < 16 && sm_l[lane] > 0.0f) ? expf(sm_m[lane] - g_m) : 0.0f;
        float wl_lane = (lane < 16) ? (sm_l[lane] * w_lane) : 0.0f;
        float g_l = expf(sink_v - g_m) + __shfl(warp_reduce_sum(wl_lane), 0);
        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            float sc = __shfl(w_lane, w);
            o0 = fmaf(sm_o0[w][lane], sc, o0);
            o1 = fmaf(sm_o1[w][lane], sc, o1);
        }
        const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
        float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
        float inv_l = 1.0f / g_l;
        float s0 = 1.0f / (1.0f + expf(-gv.x));
        float s1 = 1.0f / (1.0f + expf(-gv.y));
        o_u32[lane] = f32x2_to_bf16x2_u32((o0 * inv_l) * s0, (o1 * inv_l) * s1);
    }
}

__global__ void attention_decode_4wave_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8) {
        for (int kp = k_start + wid; kp < k_end; kp += 4) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = k_start + wid; kp < k_end; kp += 4) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o0[4][64];
    __shared__ float sm_o1[4][64];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    sm_o0[wid][lane] = acc0;
    sm_o1[wid][lane] = acc1;
    __syncthreads();

    if (wid == 0) {
        float g_m = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) g_m = fmaxf(g_m, sm_m[w]);
        }
        float g_l = expf(__bfloat162float(sinks[(int64_t)t * n_heads + h]) - g_m);
        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - g_m);
                g_l += sm_l[w] * sc;
                o0 = fmaf(sm_o0[w][lane], sc, o0);
                o1 = fmaf(sm_o1[w][lane], sc, o1);
            }
        }
        const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
        float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
        float inv_l = 1.0f / g_l;
        float s0 = 1.0f / (1.0f + expf(-gv.x));
        float s1 = 1.0f / (1.0f + expf(-gv.y));
        o_u32[lane] = f32x2_to_bf16x2_u32((o0 * inv_l) * s0, (o1 * inv_l) * s1);
    }
}

constexpr int kAttnSplits = 8;
constexpr int kAttnSplitsGlobal = 32;

__global__ void attention_splitk_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent, int n_splits,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int s = blockIdx.z;
    if (h >= n_heads || t >= T || s >= n_splits) return;
    int lane = threadIdx.x;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int k_len = k_end - k_start;
    int chunk = (k_len + n_splits - 1) / n_splits;
    int kp_lo = k_start + s * chunk;
    int kp_hi = min(k_end, kp_lo + chunk);

    float* out_s = split_scratch + (((int64_t)t * n_heads + h) * n_splits + s) * 130;
    if (kp_lo >= kp_hi) {
        if (lane == 0) {
            out_s[0] = -3.402823466e38f;
            out_s[1] = 0.0f;
        }
        return;
    }

    int kv_h = h / (n_heads / n_kv_heads);
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8) {
        int kp = kp_lo;
        for (; kp + 3 < kp_hi; kp += 4) {
            int64_t s0 = is_local ? (int64_t)((kp + 0) % cache_cap) : paged_kv_pos(block_table, kp + 0);
            int64_t s1 = is_local ? (int64_t)((kp + 1) % cache_cap) : paged_kv_pos(block_table, kp + 1);
            int64_t s2 = is_local ? (int64_t)((kp + 2) % cache_cap) : paged_kv_pos(block_table, kp + 2);
            int64_t s3 = is_local ? (int64_t)((kp + 3) % cache_cap) : paged_kv_pos(block_table, kp + 3);
            int64_t i0 = s0 * n_kv_heads + kv_h;
            int64_t i1 = s1 * n_kv_heads + kv_h;
            int64_t i2 = s2 * n_kv_heads + kv_h;
            int64_t i3 = s3 * n_kv_heads + kv_h;
            float ks0 = k_scale_fp8[i0], vs0 = v_scale_fp8[i0];
            float ks1 = k_scale_fp8[i1], vs1 = v_scale_fp8[i1];
            float ks2 = k_scale_fp8[i2], vs2 = v_scale_fp8[i2];
            float ks3 = k_scale_fp8[i3], vs3 = v_scale_fp8[i3];
            uint16_t kp0 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i0 * 128)[lane];
            uint16_t vp0 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i0 * 128)[lane];
            uint16_t kp1 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i1 * 128)[lane];
            uint16_t vp1 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i1 * 128)[lane];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i2 * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i2 * 128)[lane];
            uint16_t kp3 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i3 * 128)[lane];
            uint16_t vp3 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i3 * 128)[lane];

            float ks_a[4] = {ks0, ks1, ks2, ks3};
            float vs_a[4] = {vs0, vs1, vs2, vs3};
            uint16_t kp_a[4] = {kp0, kp1, kp2, kp3};
            uint16_t vp_a[4] = {vp0, vp1, vp2, vp3};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float k0 = e4m3_to_f32(kp_a[u] & 0xFFu) * ks_a[u];
                float k1 = e4m3_to_f32(kp_a[u] >> 8) * ks_a[u];
                float v0 = e4m3_to_f32(vp_a[u] & 0xFFu) * vs_a[u];
                float v1 = e4m3_to_f32(vp_a[u] >> 8) * vs_a[u];
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - (kp + u);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = expf(m_val - m_new);
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
        }
        for (; kp < kp_hi; ++kp) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = kp_lo; kp < kp_hi; ++kp) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    if (lane == 0) {
        out_s[0] = m_val;
        out_s[1] = l_val;
    }
    out_s[2 + lane * 2] = acc0;
    out_s[2 + lane * 2 + 1] = acc1;
}

__global__ void attention_splitk_reduce_kernel(
    const float* __restrict__ split_scratch,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int T, int n_heads, int n_splits)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int lane = threadIdx.x;

    const float* base = split_scratch + ((int64_t)t * n_heads + h) * n_splits * 130;
    float sink_v = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
    float m_max = sink_v;
    float l_tot = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (n_splits <= 64) {
        float ls_lane = (lane < n_splits) ? base[lane * 130 + 1] : 0.0f;
        float ms_lane = (lane < n_splits && ls_lane > 0.0f) ? base[lane * 130] : sink_v;
        m_max = __shfl(warp_reduce_max(ms_lane), 0);
        float w_lane = (lane < n_splits && ls_lane > 0.0f) ? expf(ms_lane - m_max) : 0.0f;
        l_tot = expf(sink_v - m_max) + __shfl(warp_reduce_sum(w_lane * ls_lane), 0);
        for (int s = 0; s < n_splits; ++s) {
            float w = __shfl(w_lane, s);
            if (w > 0.0f) {
                acc0 = fmaf(w, base[s * 130 + 2 + lane * 2], acc0);
                acc1 = fmaf(w, base[s * 130 + 2 + lane * 2 + 1], acc1);
            }
        }
    } else {
        for (int s = 0; s < n_splits; ++s) {
            float ls = base[s * 130 + 1];
            if (ls > 0.0f) m_max = fmaxf(m_max, base[s * 130]);
        }
        l_tot = expf(sink_v - m_max);
        for (int s = 0; s < n_splits; ++s) {
            float ls = base[s * 130 + 1];
            if (ls > 0.0f) {
                float w = expf(base[s * 130] - m_max);
                l_tot = fmaf(w, ls, l_tot);
                acc0 = fmaf(w, base[s * 130 + 2 + lane * 2], acc0);
                acc1 = fmaf(w, base[s * 130 + 2 + lane * 2 + 1], acc1);
            }
        }
    }
    const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
    float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
    float inv_l = 1.0f / l_tot;
    float s0 = 1.0f / (1.0f + expf(-gv.x));
    float s1 = 1.0f / (1.0f + expf(-gv.y));
    o_u32[lane] = f32x2_to_bf16x2_u32((acc0 * inv_l) * s0, (acc1 * inv_l) * s1);
}

__global__ void attention_fa2_prefill_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t_block = blockIdx.y * 16;
    if (h >= n_heads || t_block >= T) return;

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int kv_h = h / (n_heads / n_kv_heads);
    int base_pos = d_pos ? *d_pos : start_pos;
    const float inv_sqrt_d = 0.08838834764831845f;

    int t_q[4];
    int q_pos[4];
    int k_start[4];
    float q0[4], q1[4];
    float m_val[4], l_val[4], acc0[4], acc1[4];
    const __hip_bfloat16* r_ptr[4];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int t = t_block + wid * 4 + r;
        t_q[r] = t;
        if (t < T) {
            q_pos[r] = base_pos + t;
            k_start[r] = is_local ? max(0, q_pos[r] - window_size + 1) : 0;
            const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
            float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
            q0[r] = qv.x;
            q1[r] = qv.y;
            m_val[r] = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
            l_val[r] = 1.0f;
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
            r_ptr[r] = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
        } else {
            q_pos[r] = -1;
            k_start[r] = 0;
            q0[r] = q1[r] = 0.0f;
            m_val[r] = 0.0f;
            l_val[r] = 1.0f;
            acc0[r] = acc1[r] = 0.0f;
            r_ptr[r] = nullptr;
        }
    }

    int t_last = min(T - 1, t_block + 15);
    int k_min = is_local ? max(0, base_pos + t_block - window_size + 1) : 0;
    int k_max = base_pos + t_last + 1;

    __shared__ float s_K[32][128];
    __shared__ float s_V[32][128];
    int kv_stride = n_kv_heads * 128;

    for (int kp0 = k_min; kp0 < k_max; kp0 += 32) {
        int tile_len = min(32, k_max - kp0);
        for (int idx = threadIdx.x; idx < tile_len * 64; idx += 256) {
            int j = idx >> 6;
            int l = idx & 63;
            int kp = kp0 + j;
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            if (k_cache_fp8) {
                int64_t sc_idx = slot * n_kv_heads + kv_h;
                float ks = k_scale_fp8[sc_idx];
                float vs = v_scale_fp8[sc_idx];
                uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[l];
                uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[l];
                s_K[j][l * 2] = e4m3_to_f32(kp2 & 0xFFu) * ks;
                s_K[j][l * 2 + 1] = e4m3_to_f32(kp2 >> 8) * ks;
                s_V[j][l * 2] = e4m3_to_f32(vp2 & 0xFFu) * vs;
                s_V[j][l * 2 + 1] = e4m3_to_f32(vp2 >> 8) * vs;
            } else {
                const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
                const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
                float2 kv = bf16x2_u32_to_f32x2(k_u32[l]);
                float2 vv = bf16x2_u32_to_f32x2(v_u32[l]);
                s_K[j][l * 2] = kv.x;
                s_K[j][l * 2 + 1] = kv.y;
                s_V[j][l * 2] = vv.x;
                s_V[j][l * 2 + 1] = vv.y;
            }
        }
        __syncthreads();

        for (int j = 0; j < tile_len; ++j) {
            int kp = kp0 + j;
            float k0 = s_K[j][lane * 2];
            float k1 = s_K[j][lane * 2 + 1];
            float v0 = s_V[j][lane * 2];
            float v1 = s_V[j][lane * 2 + 1];

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (t_q[r] < T && kp >= k_start[r] && kp <= q_pos[r]) {
                    float dot = __shfl(warp_reduce_sum(fmaf(q0[r], k0, q1[r] * k1)), 0) * inv_sqrt_d;
                    int dist = q_pos[r] - kp;
                    if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[r][dist]);
                    float mn = fmaxf(m_val[r], dot);
                    float alpha = expf(m_val[r] - mn);
                    float p = expf(dot - mn);
                    l_val[r] = fmaf(l_val[r], alpha, p);
                    acc0[r] = fmaf(acc0[r], alpha, p * v0);
                    acc1[r] = fmaf(acc1[r], alpha, p * v1);
                    m_val[r] = mn;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int t = t_q[r];
        if (t < T) {
            const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
            uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
            float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
            float inv_l = 1.0f / l_val[r];
            float s0 = 1.0f / (1.0f + expf(-gv.x));
            float s1 = 1.0f / (1.0f + expf(-gv.y));
            o_u32[lane] = f32x2_to_bf16x2_u32((acc0[r] * inv_l) * s0, (acc1[r] * inv_l) * s1);
        }
    }
}

typedef short bf16x4_t __attribute__((ext_vector_type(4)));
typedef short bf16x8_t __attribute__((ext_vector_type(8)));

__global__ void attention_fa2_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table)
{
#if WG_ROCM_HAS_MFMA
    int h = blockIdx.x;
    int t_block = blockIdx.y * 64;
    if (h >= n_heads || t_block >= T) return;

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int q_local = lane & 15;
    int k_grp = lane >> 4;
    int t_q = t_block + wid * 16 + q_local;
    bool q_valid = (t_q < T);

    int kv_h = h / (n_heads / n_kv_heads);
    int base_pos = d_pos ? *d_pos : start_pos;
    int q_pos = base_pos + t_q;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    const float inv_sqrt_d = 0.08838834764831845f;

#if defined(__gfx950__)
    bf16x8_t q_reg[4];
    if (q_valid) {
        const uint4* q_ptr8 = reinterpret_cast<const uint4*>(Q + ((int64_t)t_q * n_heads + h) * 128);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint4 qv = q_ptr8[kt * 4 + k_grp];
            q_reg[kt] = *reinterpret_cast<const bf16x8_t*>(&qv);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) q_reg[kt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
#else
    bf16x4_t q_lo_reg[4], q_hi_reg[4];
    if (q_valid) {
        const uint2* q_ptr4 = reinterpret_cast<const uint2*>(Q + ((int64_t)t_q * n_heads + h) * 128);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint2 qlo = q_ptr4[kt * 8 + k_grp];
            uint2 qhi = q_ptr4[kt * 8 + 4 + k_grp];
            q_lo_reg[kt] = *reinterpret_cast<const bf16x4_t*>(&qlo);
            q_hi_reg[kt] = *reinterpret_cast<const bf16x4_t*>(&qhi);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            q_lo_reg[kt] = {0, 0, 0, 0};
            q_hi_reg[kt] = {0, 0, 0, 0};
        }
    }
#endif

    float m_val = q_valid ? __bfloat162float(sinks[(int64_t)t_q * n_heads + h]) : 0.0f;
    float l_val = 1.0f;
    f32x4_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const __hip_bfloat16* r_ptr = q_valid ? (rel_logits + ((int64_t)t_q * n_heads + h) * rel_extent) : nullptr;

    int t_last = min(T - 1, t_block + 63);
    int k_min = is_local ? max(0, base_pos + t_block - window_size + 1) : 0;
    int k_max = base_pos + t_last + 1;

    alignas(16) __shared__ short s_K[32][136];
    alignas(16) __shared__ short s_VT[128][40];
#if defined(__gfx950__)
    alignas(16) __shared__ short s_P[4][16][40];
#endif
    int kv_stride = n_kv_heads * 128;

    for (int kp0 = k_min; kp0 < k_max; kp0 += 32) {
        int tile_len = min(32, k_max - kp0);
        if (!k_cache_fp8) {
            for (int idx = threadIdx.x; idx < tile_len * 16; idx += 256) {
                int j = idx >> 4;
                int l = idx & 15;
                int kp = kp0 + j;
                int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache + slot * kv_stride + kv_h * 128);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache + slot * kv_stride + kv_h * 128);
                *reinterpret_cast<uint4*>(&s_K[j][l * 8]) = k_u4[l];
                uint4 vv = v_u4[l];
                const short* vs = reinterpret_cast<const short*>(&vv);
                int d0 = l * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = vs[u];
            }
        } else {
            int j = threadIdx.x >> 3;
            int l = threadIdx.x & 7;
            if (j < tile_len) {
                int kp = kp0 + j;
                int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
                int64_t sc_idx = slot * n_kv_heads + kv_h;
                float ks = k_scale_fp8[sc_idx];
                float vs = v_scale_fp8[sc_idx];
                uint4 kv16 = reinterpret_cast<const uint4*>(k_cache_fp8 + sc_idx * 128)[l];
                uint4 vv16 = reinterpret_cast<const uint4*>(v_cache_fp8 + sc_idx * 128)[l];
                uint32_t kw[4] = {kv16.x, kv16.y, kv16.z, kv16.w};
                uint32_t vw[4] = {vv16.x, vv16.y, vv16.z, vv16.w};
                int d0 = l * 16;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t k4 = kw[u];
                    uint32_t v4 = vw[u];
                    uint32_t kb0 = f32x2_to_bf16x2_u32(e4m3_to_f32(k4 & 0xFFu) * ks, e4m3_to_f32((k4 >> 8) & 0xFFu) * ks);
                    uint32_t kb1 = f32x2_to_bf16x2_u32(e4m3_to_f32((k4 >> 16) & 0xFFu) * ks, e4m3_to_f32((k4 >> 24) & 0xFFu) * ks);
                    *reinterpret_cast<uint2*>(&s_K[j][d0 + u * 4]) = make_uint2(kb0, kb1);
                    uint32_t vb0 = f32x2_to_bf16x2_u32(e4m3_to_f32(v4 & 0xFFu) * vs, e4m3_to_f32((v4 >> 8) & 0xFFu) * vs);
                    uint32_t vb1 = f32x2_to_bf16x2_u32(e4m3_to_f32((v4 >> 16) & 0xFFu) * vs, e4m3_to_f32((v4 >> 24) & 0xFFu) * vs);
                    s_VT[d0 + u * 4 + 0][j] = (short)(vb0 & 0xFFFFu);
                    s_VT[d0 + u * 4 + 1][j] = (short)(vb0 >> 16);
                    s_VT[d0 + u * 4 + 2][j] = (short)(vb1 & 0xFFFFu);
                    s_VT[d0 + u * 4 + 3][j] = (short)(vb1 >> 16);
                }
            } else {
                int d0 = l * 16;
                #pragma unroll
                for (int u = 0; u < 16; ++u) s_VT[d0 + u][j] = 0;
            }
        }
        if (tile_len < 32 && !k_cache_fp8) {
            for (int idx = threadIdx.x; idx < (32 - tile_len) * 16; idx += 256) {
                int j = tile_len + (idx >> 4);
                int d0 = (idx & 15) * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = 0;
            }
        }
        __syncthreads();

#if defined(__gfx950__)
        {
            int wave_t0 = t_block + wid * 16;
            if (base_pos + wave_t0 + 15 >= kp0) {
                f32x4_t s_acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
                f32x4_t s_acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                bool k0_valid = (q_local < tile_len);
                bool k1_valid = (16 + q_local < tile_len);
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    bf16x8_t k0_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                    bf16x8_t k1_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                    if (k0_valid) k0_reg = *reinterpret_cast<const bf16x8_t*>(&s_K[q_local][kt * 32 + k_grp * 8]);
                    if (k1_valid) k1_reg = *reinterpret_cast<const bf16x8_t*>(&s_K[16 + q_local][kt * 32 + k_grp * 8]);
                    s_acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_reg, q_reg[kt], s_acc0, 0, 0, 0);
                    s_acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_reg, q_reg[kt], s_acc1, 0, 0, 0);
                }

                float loc_max = -3.402823466e38f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int j0 = k_grp * 4 + i;
                    int kp_a = kp0 + j0;
                    if (q_valid && j0 < tile_len && kp_a >= k_start && kp_a <= q_pos) {
                        float sc = s_acc0[i] * inv_sqrt_d;
                        int dist = q_pos - kp_a;
                        if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                        s_acc0[i] = sc;
                        loc_max = fmaxf(loc_max, sc);
                    } else {
                        s_acc0[i] = -3.402823466e38f;
                    }
                    int j1 = 16 + j0;
                    int kp_b = kp0 + j1;
                    if (q_valid && j1 < tile_len && kp_b >= k_start && kp_b <= q_pos) {
                        float sc = s_acc1[i] * inv_sqrt_d;
                        int dist = q_pos - kp_b;
                        if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                        s_acc1[i] = sc;
                        loc_max = fmaxf(loc_max, sc);
                    } else {
                        s_acc1[i] = -3.402823466e38f;
                    }
                }
                loc_max = fmaxf(loc_max, wg_shfl_xor(loc_max, 16));
                loc_max = fmaxf(loc_max, wg_shfl_xor(loc_max, 32));

                float m_new = fmaxf(m_val, loc_max);
                const float kLog2E = 1.4426950408889634f;
                float alpha = exp2f((m_val - m_new) * kLog2E);
                l_val *= alpha;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                    o_acc[dt][2] *= alpha;
                    o_acc[dt][3] *= alpha;
                }

                float loc_sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float p0 = (s_acc0[i] > -1e30f) ? exp2f((s_acc0[i] - m_new) * kLog2E) : 0.0f;
                    float p1 = (s_acc1[i] > -1e30f) ? exp2f((s_acc1[i] - m_new) * kLog2E) : 0.0f;
                    loc_sum += p0 + p1;
                    __hip_bfloat16 pb0 = __float2bfloat16(p0);
                    __hip_bfloat16 pb1 = __float2bfloat16(p1);
                    s_P[wid][q_local][k_grp * 4 + i] = *reinterpret_cast<const short*>(&pb0);
                    s_P[wid][q_local][16 + k_grp * 4 + i] = *reinterpret_cast<const short*>(&pb1);
                }
                loc_sum += wg_shfl_xor(loc_sum, 16);
                loc_sum += wg_shfl_xor(loc_sum, 32);
                l_val += loc_sum;
                m_val = m_new;

                bf16x8_t p_reg = *reinterpret_cast<const bf16x8_t*>(&s_P[wid][q_local][k_grp * 8]);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    int d_col = dt * 16 + q_local;
                    bf16x8_t v_reg = *reinterpret_cast<const bf16x8_t*>(&s_VT[d_col][k_grp * 8]);
                    o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[dt], 0, 0, 0);
                }
            }
        }
#else
        for (int sub = 0; sub < tile_len; sub += 16) {
            int sub_len = min(16, tile_len - sub);
            int kp_sub = kp0 + sub;
            int wave_t0 = t_block + wid * 16;
            if (base_pos + wave_t0 + 15 < kp_sub) break;

            f32x4_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row = sub + q_local;
            bool k_row_valid = (q_local < sub_len);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                bf16x4_t k_lo = {0, 0, 0, 0}, k_hi = {0, 0, 0, 0};
                if (k_row_valid) {
                    int d0 = kt * 32 + k_grp * 4;
                    k_lo[0] = s_K[k_row][d0 + 0]; k_lo[1] = s_K[k_row][d0 + 1];
                    k_lo[2] = s_K[k_row][d0 + 2]; k_lo[3] = s_K[k_row][d0 + 3];
                    k_hi[0] = s_K[k_row][d0 + 16]; k_hi[1] = s_K[k_row][d0 + 17];
                    k_hi[2] = s_K[k_row][d0 + 18]; k_hi[3] = s_K[k_row][d0 + 19];
                }
                s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_lo, q_lo_reg[kt], s_acc, 0, 0, 0);
                s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_hi, q_hi_reg[kt], s_acc, 0, 0, 0);
            }

            float loc_max = -3.402823466e38f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int j_local = k_grp * 4 + i;
                int kp = kp_sub + j_local;
                if (q_valid && j_local < sub_len && kp >= k_start && kp <= q_pos) {
                    float sc = s_acc[i] * inv_sqrt_d;
                    int dist = q_pos - kp;
                    if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                    s_acc[i] = sc;
                    loc_max = fmaxf(loc_max, sc);
                } else {
                    s_acc[i] = -3.402823466e38f;
                }
            }
            loc_max = fmaxf(loc_max, wg_shfl_xor(loc_max, 16));
            loc_max = fmaxf(loc_max, wg_shfl_xor(loc_max, 32));

            float m_new = fmaxf(m_val, loc_max);
            float alpha = expf(m_val - m_new);
            l_val *= alpha;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc[dt][0] *= alpha;
                o_acc[dt][1] *= alpha;
                o_acc[dt][2] *= alpha;
                o_acc[dt][3] *= alpha;
            }

            float loc_sum = 0.0f;
            bf16x4_t p_reg;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float p = (s_acc[i] > -1e30f) ? expf(s_acc[i] - m_new) : 0.0f;
                loc_sum += p;
                __hip_bfloat16 pb = __float2bfloat16(p);
                p_reg[i] = *reinterpret_cast<const short*>(&pb);
            }
            loc_sum += wg_shfl_xor(loc_sum, 16);
            loc_sum += wg_shfl_xor(loc_sum, 32);
            l_val += loc_sum;
            m_val = m_new;

            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 16 + q_local;
                bf16x4_t v_reg;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int j_local = k_grp * 4 + i;
                    v_reg[i] = (j_local < sub_len) ? s_VT[d_col][sub + j_local] : (short)0;
                }
                o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v_reg, p_reg, o_acc[dt], 0, 0, 0);
            }
        }
#endif
        __syncthreads();
    }

    if (q_valid) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)t_q * n_heads + h) * 128;
        __hip_bfloat16* o_ptr = out + ((int64_t)t_q * n_heads + h) * 128;
        float inv_l = 1.0f / l_val;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d0 = dt * 16 + k_grp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gv = __bfloat162float(g_ptr[d0 + i]);
                float sig = 1.0f / (1.0f + expf(-gv));
                o_ptr[d0 + i] = __float2bfloat16((o_acc[dt][i] * inv_l) * sig);
            }
        }
    }
#endif
}

static bool has_gfx950() {
    static int cached = -1;
    if (cached < 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            cached = (parse_rocm_arch(prop.gcnArchName).family == RocmArchFamily::CDNA4) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}

bool rocm_is_gfx950() {
    return has_gfx950();
}

static bool has_cdna_mfma_bf16() {
    static int cached = -1;
    if (cached < 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            const RocmArchInfo arch = parse_rocm_arch(prop.gcnArchName);
            cached = (arch.has_mfma_bf16 && prop.warpSize == 64) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}

void launch_attention(
    const __hip_bfloat16* Q,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    const __hip_bfloat16* rel_logits, const __hip_bfloat16* gate, const __hip_bfloat16* sinks,
    __hip_bfloat16* out, float* split_scratch,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent, hipStream_t stream,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale_fp8, const float* v_scale_fp8, const int32_t* block_table)
{
    if (has_wave64() && head_dim == 128) {
        if (T >= 16) {
            if (has_cdna_mfma_bf16()) {
                hipLaunchKernelGGL(attention_fa2_mfma_gfx950_kernel, dim3(n_heads, (T + 63) / 64), dim3(256), 0, stream,
                                   Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                                   rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                                   window_size, n_heads, n_kv_heads, rel_extent, block_table);
                return;
            }
            hipLaunchKernelGGL(attention_fa2_prefill_wave64_kernel, dim3(n_heads, (T + 15) / 16), dim3(256), 0, stream,
                               Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                               rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                               window_size, n_heads, n_kv_heads, rel_extent, block_table);
            return;
        }
        if (T == 1) {
            hipLaunchKernelGGL(attention_decode_16wave_kernel, dim3(n_heads, T), dim3(1024), 0, stream,
                               Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                               rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                               window_size, n_heads, n_kv_heads, rel_extent, block_table);
            return;
        }
        bool use_split = (split_scratch != nullptr && T <= 8 && (d_pos != nullptr || (start_pos + T) >= 24));
        if (use_split) {
            int n_splits = is_local ? kAttnSplits : kAttnSplitsGlobal;
            hipLaunchKernelGGL(attention_splitk_wave64_kernel, dim3(n_heads, T, n_splits), dim3(64), 0, stream,
                               Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                               rel_logits, split_scratch, start_pos, d_pos, T, cache_cap, is_local,
                               window_size, n_heads, n_kv_heads, rel_extent, n_splits, block_table);
            hipLaunchKernelGGL(attention_splitk_reduce_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                               split_scratch, gate, sinks, out, T, n_heads, n_splits);
            return;
        }
        hipLaunchKernelGGL(attention_decode_wave64_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                           Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                           rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                           window_size, n_heads, n_kv_heads, rel_extent, block_table);
        return;
    }
    hipLaunchKernelGGL(attention_general_kernel, dim3(n_heads, T), dim3(head_dim), 0, stream,
                       Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                       window_size, n_heads, n_kv_heads, head_dim, rel_extent, block_table);
}

__global__ void attention_batched_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int q_pos = d_positions[b] + l;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const __hip_bfloat16* q_ptr = Q + ((int64_t)row * n_heads + h) * head_dim;
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)row * n_heads + h) * rel_extent;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    int d = threadIdx.x;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = __bfloat162float(sinks[(int64_t)row * n_heads + h]);
    float l_val = 1.0f;
    float acc = 0.0f;

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = k_start; kp < k_end; ++kp) {
        int64_t kv_pos = is_local
            ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
            : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
        float kv_val = 0.0f;
        float vv_val = 0.0f;
        if (k_cache_fp8_pool) {
            int64_t sc_idx = kv_pos * n_kv_heads + kv_h;
            float ks = k_scale_fp8_pool[sc_idx];
            float vs = v_scale_fp8_pool[sc_idx];
            if (d < head_dim) {
                kv_val = e4m3_to_f32(k_cache_fp8_pool[sc_idx * head_dim + d]) * ks;
                vv_val = e4m3_to_f32(v_cache_fp8_pool[sc_idx * head_dim + d]) * vs;
            }
        } else {
            const __hip_bfloat16* k_ptr = k_cache_pool + kv_pos * kv_stride + kv_h * head_dim;
            const __hip_bfloat16* v_ptr = v_cache_pool + kv_pos * kv_stride + kv_h * head_dim;
            if (d < head_dim) {
                kv_val = __bfloat162float(k_ptr[d]);
                vv_val = __bfloat162float(v_ptr[d]);
            }
        }
        float dot = block_reduce_sum(qv * kv_val) * inv_sqrt_d;
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            dot += __bfloat162float(r_ptr[dist]);
        }
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv_val;
        m_val = m_new;
    }

    if (d < head_dim) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)row * n_heads + h) * head_dim;
        __hip_bfloat16* o_ptr = out + ((int64_t)row * n_heads + h) * head_dim;
        float gv = __bfloat162float(g_ptr[d]);
        float sig = 1.0f / (1.0f + expf(-gv));
        o_ptr[d] = __float2bfloat16((acc / l_val) * sig);
    }
}

__global__ void attention_batched_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int lane = threadIdx.x;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int q_pos = d_positions[b] + l;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)row * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)row * n_heads + h) * rel_extent;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = __bfloat162float(sinks[(int64_t)row * n_heads + h]);
    float l_val = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8_pool) {
        int kp = k_start;
        for (; kp + 3 < k_end; kp += 4) {
            int64_t p0 = is_local ? ((int64_t)slot_id * cache_cap + ((kp + 0) % cache_cap)) : (bt ? paged_kv_pos(bt, kp + 0) : ((int64_t)slot_id * cache_cap + (kp + 0)));
            int64_t p1 = is_local ? ((int64_t)slot_id * cache_cap + ((kp + 1) % cache_cap)) : (bt ? paged_kv_pos(bt, kp + 1) : ((int64_t)slot_id * cache_cap + (kp + 1)));
            int64_t p2 = is_local ? ((int64_t)slot_id * cache_cap + ((kp + 2) % cache_cap)) : (bt ? paged_kv_pos(bt, kp + 2) : ((int64_t)slot_id * cache_cap + (kp + 2)));
            int64_t p3 = is_local ? ((int64_t)slot_id * cache_cap + ((kp + 3) % cache_cap)) : (bt ? paged_kv_pos(bt, kp + 3) : ((int64_t)slot_id * cache_cap + (kp + 3)));
            int64_t i0 = p0 * n_kv_heads + kv_h;
            int64_t i1 = p1 * n_kv_heads + kv_h;
            int64_t i2 = p2 * n_kv_heads + kv_h;
            int64_t i3 = p3 * n_kv_heads + kv_h;
            float ks_a[4] = {k_scale_fp8_pool[i0], k_scale_fp8_pool[i1], k_scale_fp8_pool[i2], k_scale_fp8_pool[i3]};
            float vs_a[4] = {v_scale_fp8_pool[i0], v_scale_fp8_pool[i1], v_scale_fp8_pool[i2], v_scale_fp8_pool[i3]};
            uint16_t kp_a[4] = {
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i0 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i1 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i2 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i3 * 128)[lane]};
            uint16_t vp_a[4] = {
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i0 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i1 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i2 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i3 * 128)[lane]};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float k0 = e4m3_to_f32(kp_a[u] & 0xFFu) * ks_a[u];
                float k1 = e4m3_to_f32(kp_a[u] >> 8) * ks_a[u];
                float v0 = e4m3_to_f32(vp_a[u] & 0xFFu) * vs_a[u];
                float v1 = e4m3_to_f32(vp_a[u] >> 8) * vs_a[u];
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - (kp + u);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = expf(m_val - m_new);
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
        }
        for (; kp < k_end; ++kp) {
            int64_t kv_pos = is_local
                ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
                : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
            int64_t sc_idx = kv_pos * n_kv_heads + kv_h;
            float ks = k_scale_fp8_pool[sc_idx];
            float vs = v_scale_fp8_pool[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = k_start; kp < k_end; ++kp) {
            int64_t kv_pos = is_local
                ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
                : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache_pool + kv_pos * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache_pool + kv_pos * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)row * n_heads + h) * 128);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)row * n_heads + h) * 128);
    float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
    float inv_l = 1.0f / l_val;
    float s0 = 1.0f / (1.0f + expf(-gv.x));
    float s1 = 1.0f / (1.0f + expf(-gv.y));
    o_u32[lane] = f32x2_to_bf16x2_u32((acc0 * inv_l) * s0, (acc1 * inv_l) * s1);
}

__global__ void attention_batched_splitk_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent, int n_splits,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    int s = blockIdx.z;
    if (h >= n_heads || row >= B * L || s >= n_splits) return;
    int lane = threadIdx.x;

    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int q_pos = d_positions[b] + l;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int k_len = k_end - k_start;
    int chunk = (k_len + n_splits - 1) / n_splits;
    int kp_lo = k_start + s * chunk;
    int kp_hi = min(k_end, kp_lo + chunk);

    float* out_s = split_scratch + (((int64_t)row * n_heads + h) * n_splits + s) * 130;
    if (kp_lo >= kp_hi) {
        if (lane == 0) {
            out_s[0] = -3.402823466e38f;
            out_s[1] = 0.0f;
        }
        return;
    }

    int kv_h = h / (n_heads / n_kv_heads);
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)row * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)row * n_heads + h) * rel_extent;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8_pool) {
        int kp = kp_lo;
        for (; kp + 3 < kp_hi; kp += 4) {
            int64_t p0 = is_local ? ((int64_t)slot_id * cache_cap + ((kp + 0) % cache_cap)) : (bt ? paged_kv_pos(bt, kp + 0) : ((int64_t)slot_id * cache_cap + (kp + 0)));
            int64_t p1 = is_local ? ((int64_t)slot_id * cache_cap + ((kp + 1) % cache_cap)) : (bt ? paged_kv_pos(bt, kp + 1) : ((int64_t)slot_id * cache_cap + (kp + 1)));
            int64_t p2 = is_local ? ((int64_t)slot_id * cache_cap + ((kp + 2) % cache_cap)) : (bt ? paged_kv_pos(bt, kp + 2) : ((int64_t)slot_id * cache_cap + (kp + 2)));
            int64_t p3 = is_local ? ((int64_t)slot_id * cache_cap + ((kp + 3) % cache_cap)) : (bt ? paged_kv_pos(bt, kp + 3) : ((int64_t)slot_id * cache_cap + (kp + 3)));
            int64_t i0 = p0 * n_kv_heads + kv_h;
            int64_t i1 = p1 * n_kv_heads + kv_h;
            int64_t i2 = p2 * n_kv_heads + kv_h;
            int64_t i3 = p3 * n_kv_heads + kv_h;
            float ks_a[4] = {k_scale_fp8_pool[i0], k_scale_fp8_pool[i1], k_scale_fp8_pool[i2], k_scale_fp8_pool[i3]};
            float vs_a[4] = {v_scale_fp8_pool[i0], v_scale_fp8_pool[i1], v_scale_fp8_pool[i2], v_scale_fp8_pool[i3]};
            uint16_t kp_a[4] = {
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i0 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i1 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i2 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i3 * 128)[lane]};
            uint16_t vp_a[4] = {
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i0 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i1 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i2 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i3 * 128)[lane]};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float k0 = e4m3_to_f32(kp_a[u] & 0xFFu) * ks_a[u];
                float k1 = e4m3_to_f32(kp_a[u] >> 8) * ks_a[u];
                float v0 = e4m3_to_f32(vp_a[u] & 0xFFu) * vs_a[u];
                float v1 = e4m3_to_f32(vp_a[u] >> 8) * vs_a[u];
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - (kp + u);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = expf(m_val - m_new);
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
        }
        for (; kp < kp_hi; ++kp) {
            int64_t kv_pos = is_local
                ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
                : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
            int64_t sc_idx = kv_pos * n_kv_heads + kv_h;
            float ks = k_scale_fp8_pool[sc_idx];
            float vs = v_scale_fp8_pool[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = kp_lo; kp < kp_hi; ++kp) {
            int64_t kv_pos = is_local
                ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
                : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache_pool + kv_pos * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache_pool + kv_pos * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    if (lane == 0) {
        out_s[0] = m_val;
        out_s[1] = l_val;
    }
    out_s[2 + lane * 2] = acc0;
    out_s[2 + lane * 2 + 1] = acc1;
}

__global__ void attention_batched_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
#if defined(__gfx950__)
    int kv_h = blockIdx.x;
    int b = blockIdx.y;
    if (kv_h >= n_kv_heads || b >= B) return;

    int gqa = n_heads / n_kv_heads;
    int q_rows = gqa * L;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int q_local = lane & 15;
    int k_grp = lane >> 4;
    int q_idx = wid * 16 + q_local;
    bool q_valid = (q_idx < q_rows);

    int h_local = q_valid ? (q_idx / L) : 0;
    int l_idx = q_valid ? (q_idx - h_local * L) : 0;
    int h = kv_h * gqa + h_local;
    int row = b * L + l_idx;

    int slot_id = d_slot_ids[b];
    int base_pos = d_positions[b];
    int q_pos = base_pos + l_idx;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    const float inv_sqrt_d = 0.08838834764831845f;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;

    bf16x8_t q_reg[4];
    if (q_valid) {
        const uint4* q_ptr8 = reinterpret_cast<const uint4*>(Q + ((int64_t)row * n_heads + h) * 128);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint4 qv = q_ptr8[kt * 4 + k_grp];
            q_reg[kt] = *reinterpret_cast<const bf16x8_t*>(&qv);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) q_reg[kt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    float m_val = q_valid ? __bfloat162float(sinks[(int64_t)row * n_heads + h]) : 0.0f;
    float l_val = 1.0f;
    f32x4_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const __hip_bfloat16* r_ptr = q_valid ? (rel_logits + ((int64_t)row * n_heads + h) * rel_extent) : nullptr;

    int k_min = is_local ? max(0, base_pos - window_size + 1) : 0;
    int k_max = base_pos + L;

    alignas(16) __shared__ short s_K[32][136];
    alignas(16) __shared__ short s_VT[128][40];
    alignas(16) __shared__ short s_P[4][16][40];
    int kv_stride = n_kv_heads * 128;

    for (int kp0 = k_min; kp0 < k_max; kp0 += 32) {
        int tile_len = min(32, k_max - kp0);
        if (!k_cache_fp8_pool) {
            for (int idx = threadIdx.x; idx < tile_len * 16; idx += blockDim.x) {
                int j = idx >> 4;
                int l8 = idx & 15;
                int kp = kp0 + j;
                int64_t kv_pos = is_local
                    ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
                    : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache_pool + kv_pos * kv_stride + kv_h * 128);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache_pool + kv_pos * kv_stride + kv_h * 128);
                *reinterpret_cast<uint4*>(&s_K[j][l8 * 8]) = k_u4[l8];
                uint4 vv = v_u4[l8];
                const short* vs = reinterpret_cast<const short*>(&vv);
                int d0 = l8 * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = vs[u];
            }
            if (tile_len < 32) {
                for (int idx = threadIdx.x; idx < (32 - tile_len) * 16; idx += blockDim.x) {
                    int j = tile_len + (idx >> 4);
                    int d0 = (idx & 15) * 8;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = 0;
                }
            }
        } else {
            for (int idx = threadIdx.x; idx < 32 * 8; idx += blockDim.x) {
                int j = idx >> 3;
                int l16 = idx & 7;
                if (j < tile_len) {
                    int kp = kp0 + j;
                    int64_t kv_pos = is_local
                        ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
                        : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
                    int64_t sc_idx = kv_pos * n_kv_heads + kv_h;
                    float ks = k_scale_fp8_pool[sc_idx];
                    float vs = v_scale_fp8_pool[sc_idx];
                    uint4 kv16 = reinterpret_cast<const uint4*>(k_cache_fp8_pool + sc_idx * 128)[l16];
                    uint4 vv16 = reinterpret_cast<const uint4*>(v_cache_fp8_pool + sc_idx * 128)[l16];
                    uint32_t kw[4] = {kv16.x, kv16.y, kv16.z, kv16.w};
                    uint32_t vw[4] = {vv16.x, vv16.y, vv16.z, vv16.w};
                    int d0 = l16 * 16;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint32_t k4 = kw[u];
                        uint32_t v4 = vw[u];
                        uint32_t kb0 = f32x2_to_bf16x2_u32(e4m3_to_f32(k4 & 0xFFu) * ks, e4m3_to_f32((k4 >> 8) & 0xFFu) * ks);
                        uint32_t kb1 = f32x2_to_bf16x2_u32(e4m3_to_f32((k4 >> 16) & 0xFFu) * ks, e4m3_to_f32((k4 >> 24) & 0xFFu) * ks);
                        *reinterpret_cast<uint2*>(&s_K[j][d0 + u * 4]) = make_uint2(kb0, kb1);
                        uint32_t vb0 = f32x2_to_bf16x2_u32(e4m3_to_f32(v4 & 0xFFu) * vs, e4m3_to_f32((v4 >> 8) & 0xFFu) * vs);
                        uint32_t vb1 = f32x2_to_bf16x2_u32(e4m3_to_f32((v4 >> 16) & 0xFFu) * vs, e4m3_to_f32((v4 >> 24) & 0xFFu) * vs);
                        s_VT[d0 + u * 4 + 0][j] = (short)(vb0 & 0xFFFFu);
                        s_VT[d0 + u * 4 + 1][j] = (short)(vb0 >> 16);
                        s_VT[d0 + u * 4 + 2][j] = (short)(vb1 & 0xFFFFu);
                        s_VT[d0 + u * 4 + 3][j] = (short)(vb1 >> 16);
                    }
                } else {
                    int d0 = l16 * 16;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) s_VT[d0 + u][j] = 0;
                }
            }
        }
        __syncthreads();

        f32x4_t s_acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        f32x4_t s_acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        bool k0_valid = (q_local < tile_len);
        bool k1_valid = (16 + q_local < tile_len);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            bf16x8_t k0_reg = {0, 0, 0, 0, 0, 0, 0, 0};
            bf16x8_t k1_reg = {0, 0, 0, 0, 0, 0, 0, 0};
            if (k0_valid) k0_reg = *reinterpret_cast<const bf16x8_t*>(&s_K[q_local][kt * 32 + k_grp * 8]);
            if (k1_valid) k1_reg = *reinterpret_cast<const bf16x8_t*>(&s_K[16 + q_local][kt * 32 + k_grp * 8]);
            s_acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_reg, q_reg[kt], s_acc0, 0, 0, 0);
            s_acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_reg, q_reg[kt], s_acc1, 0, 0, 0);
        }

        float loc_max = -3.402823466e38f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int j0 = k_grp * 4 + i;
            int kp_a = kp0 + j0;
            if (q_valid && j0 < tile_len && kp_a >= k_start && kp_a <= q_pos) {
                float sc = s_acc0[i] * inv_sqrt_d;
                int dist = q_pos - kp_a;
                if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                s_acc0[i] = sc;
                loc_max = fmaxf(loc_max, sc);
            } else {
                s_acc0[i] = -3.402823466e38f;
            }
            int j1 = 16 + j0;
            int kp_b = kp0 + j1;
            if (q_valid && j1 < tile_len && kp_b >= k_start && kp_b <= q_pos) {
                float sc = s_acc1[i] * inv_sqrt_d;
                int dist = q_pos - kp_b;
                if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                s_acc1[i] = sc;
                loc_max = fmaxf(loc_max, sc);
            } else {
                s_acc1[i] = -3.402823466e38f;
            }
        }
        loc_max = fmaxf(loc_max, wg_shfl_xor(loc_max, 16));
        loc_max = fmaxf(loc_max, wg_shfl_xor(loc_max, 32));

        float m_new = fmaxf(m_val, loc_max);
        const float kLog2E = 1.4426950408889634f;
        float alpha = exp2f((m_val - m_new) * kLog2E);
        l_val *= alpha;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
        }

        float loc_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p0 = (s_acc0[i] > -1e30f) ? exp2f((s_acc0[i] - m_new) * kLog2E) : 0.0f;
            float p1 = (s_acc1[i] > -1e30f) ? exp2f((s_acc1[i] - m_new) * kLog2E) : 0.0f;
            loc_sum += p0 + p1;
            __hip_bfloat16 pb0 = __float2bfloat16(p0);
            __hip_bfloat16 pb1 = __float2bfloat16(p1);
            s_P[wid][q_local][k_grp * 4 + i] = *reinterpret_cast<const short*>(&pb0);
            s_P[wid][q_local][16 + k_grp * 4 + i] = *reinterpret_cast<const short*>(&pb1);
        }
        loc_sum += wg_shfl_xor(loc_sum, 16);
        loc_sum += wg_shfl_xor(loc_sum, 32);
        l_val += loc_sum;
        m_val = m_new;

        bf16x8_t p_reg = *reinterpret_cast<const bf16x8_t*>(&s_P[wid][q_local][k_grp * 8]);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 16 + q_local;
            bf16x8_t v_reg = *reinterpret_cast<const bf16x8_t*>(&s_VT[d_col][k_grp * 8]);
            o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[dt], 0, 0, 0);
        }
        __syncthreads();
    }

    if (q_valid) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)row * n_heads + h) * 128;
        __hip_bfloat16* o_ptr = out + ((int64_t)row * n_heads + h) * 128;
        float inv_l = 1.0f / l_val;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d0 = dt * 16 + k_grp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gv = __bfloat162float(g_ptr[d0 + i]);
                float sig = 1.0f / (1.0f + expf(-gv));
                o_ptr[d0 + i] = __float2bfloat16((o_acc[dt][i] * inv_l) * sig);
            }
        }
    }
#endif
}

void launch_attention_batched(
    const __hip_bfloat16* Q,
    const __hip_bfloat16* k_cache_pool, const __hip_bfloat16* v_cache_pool,
    const __hip_bfloat16* rel_logits, const __hip_bfloat16* gate, const __hip_bfloat16* sinks,
    __hip_bfloat16* out, const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent, hipStream_t stream,
    const uint8_t* k_cache_fp8_pool, const uint8_t* v_cache_fp8_pool,
    const float* k_scale_fp8_pool, const float* v_scale_fp8_pool,
    const int32_t* block_tables, int max_blocks_per_seq,
    float* split_scratch)
{
    if (has_wave64() && head_dim == 128) {
        int T = B * L;
        if (has_gfx950() && B >= 4 && L >= 1 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0) {
            int gqa = n_heads / n_kv_heads;
            int q_rows = gqa * L;
            if (q_rows <= 64) {
                int n_waves = (q_rows + 15) / 16;
                hipLaunchKernelGGL(attention_batched_mfma_gfx950_kernel,
                                   dim3(n_kv_heads, B), dim3(n_waves * 64), 0, stream,
                                   Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                                   k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, gate, sinks, out,
                                   d_slot_ids, d_positions, B, L, cache_cap, is_local, window_size,
                                   n_heads, n_kv_heads, rel_extent, block_tables, max_blocks_per_seq);
                return;
            }
        }
        if (split_scratch != nullptr && T <= 64) {
            int n_splits = is_local ? kAttnSplits : kAttnSplitsGlobal;
            hipLaunchKernelGGL(attention_batched_splitk_wave64_kernel, dim3(n_heads, T, n_splits), dim3(64), 0, stream,
                               Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                               k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, split_scratch,
                               d_slot_ids, d_positions, B, L, cache_cap, is_local, window_size,
                               n_heads, n_kv_heads, rel_extent, n_splits, block_tables, max_blocks_per_seq);
            hipLaunchKernelGGL(attention_splitk_reduce_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                               split_scratch, gate, sinks, out, T, n_heads, n_splits);
            return;
        }
        hipLaunchKernelGGL(attention_batched_wave64_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                           Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                           k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, gate, sinks, out,
                           d_slot_ids, d_positions, B, L, cache_cap, is_local, window_size,
                           n_heads, n_kv_heads, rel_extent, block_tables, max_blocks_per_seq);
        return;
    }
    hipLaunchKernelGGL(attention_batched_kernel, dim3(n_heads, B * L), dim3(head_dim), 0, stream,
                       Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                       k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, gate, sinks, out,
                       d_slot_ids, d_positions, B, L, cache_cap, is_local, window_size,
                       n_heads, n_kv_heads, head_dim, rel_extent, block_tables, max_blocks_per_seq);
}

__global__ void moe_router_logits_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int T, int D, int E)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int e = blockIdx.x * (blockDim.x / warpSize) + wid;
    int t = blockIdx.y;
    if (e >= E || t >= T) return;
    const __hip_bfloat16* xp = x + (int64_t)t * D;
    const __hip_bfloat16* wp = weight + (int64_t)e * D;
    float acc = 0.0f;
    int D8 = D >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(xp);
    const uint4* w8 = reinterpret_cast<const uint4*>(wp);
    for (int i = lane; i < D8; i += warpSize) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        float2 x0 = bf16x2_u32_to_f32x2(xv.x);
        float2 x1 = bf16x2_u32_to_f32x2(xv.y);
        float2 x2 = bf16x2_u32_to_f32x2(xv.z);
        float2 x3 = bf16x2_u32_to_f32x2(xv.w);
        float2 w0 = bf16x2_u32_to_f32x2(wv.x);
        float2 w1 = bf16x2_u32_to_f32x2(wv.y);
        float2 w2 = bf16x2_u32_to_f32x2(wv.z);
        float2 w3 = bf16x2_u32_to_f32x2(wv.w);
        acc = fmaf(x0.x, w0.x, acc);
        acc = fmaf(x0.y, w0.y, acc);
        acc = fmaf(x1.x, w1.x, acc);
        acc = fmaf(x1.y, w1.y, acc);
        acc = fmaf(x2.x, w2.x, acc);
        acc = fmaf(x2.y, w2.y, acc);
        acc = fmaf(x3.x, w3.x, acc);
        acc = fmaf(x3.y, w3.y, acc);
    }
    for (int d = (D8 << 3) + lane; d < D; d += warpSize) {
        acc = fmaf(__bfloat162float(xp[d]), __bfloat162float(wp[d]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        logits[(int64_t)t * E + e] = acc;
    }
}

__global__ void moe_router_topk_wave64_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int E, int K, float route_scale)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;
    const float* lp = logits + (int64_t)t * E;

    float s[4];
    float p[4];
    int e_id[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int e = lane + r * 64;
        e_id[r] = e;
        if (e < E) {
            float pr = 1.0f / (1.0f + expf(-lp[e]));
            p[r] = pr;
            s[r] = pr + bias[e];
        } else {
            p[r] = 0.0f;
            s[r] = -1e30f;
        }
    }

    int32_t chosen[16];
    float chosen_w[16];
    float sum_w = 0.0f;

    for (int k = 0; k < K; ++k) {
        float loc_s = s[0];
        float loc_p = p[0];
        int loc_e = e_id[0];
        #pragma unroll
        for (int r = 1; r < 4; ++r) {
            if (s[r] > loc_s || (s[r] == loc_s && e_id[r] < loc_e)) {
                loc_s = s[r];
                loc_p = p[r];
                loc_e = e_id[r];
            }
        }
        float best_s = loc_s;
        float best_p = loc_p;
        int best_e = loc_e;
        for (int off = 32; off > 0; off >>= 1) {
            float os = __shfl_down(best_s, off);
            float op = __shfl_down(best_p, off);
            int oe = __shfl_down(best_e, off);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_p = op;
                best_e = oe;
            }
        }
        best_e = __shfl(best_e, 0);
        best_p = __shfl(best_p, 0);
        if (lane == 0) {
            chosen[k] = best_e;
            chosen_w[k] = best_p;
            sum_w += best_p;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (e_id[r] == best_e) s[r] = -1e30f;
        }
    }

    if (lane == 0) {
        float inv_sum = route_scale / fmaxf(sum_w, 1e-20f);
        for (int k = 0; k < K; ++k) {
            topk_ids[(int64_t)t * K + k] = chosen[k];
            topk_weights[(int64_t)t * K + k] = chosen_w[k] * inv_sum;
        }
    }
}

__global__ void moe_router_topk_general_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int E, int K, float route_scale)
{
    int t = blockIdx.x;
    if (t >= T) return;
    if (threadIdx.x != 0) return;
    const float* lp = logits + (int64_t)t * E;
    float s[256];
    float p[256];
    for (int e = 0; e < E; ++e) {
        float pr = 1.0f / (1.0f + expf(-lp[e]));
        p[e] = pr;
        s[e] = pr + bias[e];
    }
    int32_t chosen[16];
    float chosen_w[16];
    float sum_w = 0.0f;
    for (int k = 0; k < K; ++k) {
        float best_s = -1e30f;
        int best_e = 0;
        for (int e = 0; e < E; ++e) {
            if (s[e] > best_s) {
                best_s = s[e];
                best_e = e;
            }
        }
        chosen[k] = best_e;
        chosen_w[k] = p[best_e];
        sum_w += p[best_e];
        s[best_e] = -1e30f;
    }
    float inv_sum = route_scale / fmaxf(sum_w, 1e-20f);
    for (int k = 0; k < K; ++k) {
        topk_ids[(int64_t)t * K + k] = chosen[k];
        topk_weights[(int64_t)t * K + k] = chosen_w[k] * inv_sum;
    }
}

void launch_moe_router_topk_only(
    const float* logits, const float* bias, int32_t* topk_ids, float* topk_weights,
    int T, int E, int K, float route_scale, hipStream_t stream)
{
    if (has_wave64()) {
        hipLaunchKernelGGL(moe_router_topk_wave64_kernel, dim3(T), dim3(64), 0, stream,
                           logits, bias, topk_ids, topk_weights, T, E, K, route_scale);
        return;
    }
    hipLaunchKernelGGL(moe_router_topk_general_kernel, dim3(T), dim3(1), 0, stream,
                       logits, bias, topk_ids, topk_weights, T, E, K, route_scale);
}

__global__ void moe_router_fused_small_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int D, int E, int K, float route_scale)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;

    alignas(16) __shared__ uint4 s_x[512];
    __shared__ float s_logits[128];

    int D8 = D >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);
    for (int i = tid; i < D8; i += 1024) {
        s_x[i] = x8[i];
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int e = wid * 8 + r;
        if (e < E) {
            const uint4* w8 = reinterpret_cast<const uint4*>(weight + (int64_t)e * D);
            float acc = 0.0f;
            for (int i = lane; i < D8; i += 64) {
                uint4 xv = s_x[i];
                uint4 wv = w8[i];
                float2 x0 = bf16x2_u32_to_f32x2(xv.x);
                float2 x1 = bf16x2_u32_to_f32x2(xv.y);
                float2 x2 = bf16x2_u32_to_f32x2(xv.z);
                float2 x3 = bf16x2_u32_to_f32x2(xv.w);
                float2 w0 = bf16x2_u32_to_f32x2(wv.x);
                float2 w1 = bf16x2_u32_to_f32x2(wv.y);
                float2 w2 = bf16x2_u32_to_f32x2(wv.z);
                float2 w3 = bf16x2_u32_to_f32x2(wv.w);
                acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc))));
                acc = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc))));
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) s_logits[e] = acc;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float p0 = 0.0f, s0 = -1e30f;
        float p1 = 0.0f, s1 = -1e30f;
        if (lane < E) {
            p0 = 1.0f / (1.0f + expf(-s_logits[lane]));
            s0 = p0 + bias[lane];
        }
        int e1 = lane + 64;
        if (e1 < E) {
            p1 = 1.0f / (1.0f + expf(-s_logits[e1]));
            s1 = p1 + bias[e1];
        }
        int32_t chosen[16];
        float chosen_w[16];
        float sum_w = 0.0f;
        for (int k = 0; k < K; ++k) {
            bool pick1 = (s1 > s0);
            float best_s = pick1 ? s1 : s0;
            float best_p = pick1 ? p1 : p0;
            int best_e = pick1 ? e1 : lane;
            for (int off = 32; off > 0; off >>= 1) {
                float os = __shfl_down(best_s, off);
                float op = __shfl_down(best_p, off);
                int oe = __shfl_down(best_e, off);
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_p = op;
                    best_e = oe;
                }
            }
            best_e = __shfl(best_e, 0);
            best_p = __shfl(best_p, 0);
            if (lane == 0) {
                chosen[k] = best_e;
                chosen_w[k] = best_p;
                sum_w += best_p;
            }
            if (lane == best_e) s0 = -1e30f;
            if (e1 == best_e) s1 = -1e30f;
        }
        if (lane == 0) {
            float inv_sum = route_scale / fmaxf(sum_w, 1e-20f);
            for (int k = 0; k < K; ++k) {
                topk_ids[(int64_t)t * K + k] = chosen[k];
                topk_weights[(int64_t)t * K + k] = chosen_w[k] * inv_sum;
            }
        }
    }
}

void launch_moe_router(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, const float* bias,
    float* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int T, int D, int E, int K, float route_scale, hipStream_t stream)
{
    if (has_wave64() && T <= 8 && (D & 7) == 0) {
        launch_bf16_gemv_fp32(x, weight, logits_scratch, T, E, D, stream);
    } else {
        int nwarps = has_wave64() ? 4 : 8;
        hipLaunchKernelGGL(moe_router_logits_kernel, dim3((E + nwarps - 1) / nwarps, T), dim3(256), 0, stream,
                           x, weight, logits_scratch, T, D, E);
    }
    launch_moe_router_topk_only(logits_scratch, bias, topk_ids, topk_weights, T, E, K, route_scale, stream);
}

__global__ void moe_nvfp4_w13_lds_wave64_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    float* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int tk = blockIdx.y;
    int t = tk / K;

    __shared__ uint4 s_x[512];
    int D8 = D >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);
    if (tid < D8) s_x[tid] = x8[tid];
    __syncthreads();

    int j0 = blockIdx.x * 16 + wid * 2;
    if (j0 >= inter) return;
    bool has_j1 = (j0 + 1 < inter);

    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];
    float gscale = w13_amax[expert] / w13_denom[0];
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    int64_t exp_base = (int64_t)expert * (2 * inter);

    const uint2* wg0 = reinterpret_cast<const uint2*>(w13_u8 + (exp_base + 2 * j0) * half_D);
    const uint2* wu0 = reinterpret_cast<const uint2*>(w13_u8 + (exp_base + 2 * j0 + 1) * half_D);
    const uint8_t* sg0 = w13_scale + (exp_base + 2 * j0) * scale_D;
    const uint8_t* su0 = w13_scale + (exp_base + 2 * j0 + 1) * scale_D;

    const uint2* wg1 = has_j1 ? reinterpret_cast<const uint2*>(w13_u8 + (exp_base + 2 * j0 + 2) * half_D) : nullptr;
    const uint2* wu1 = has_j1 ? reinterpret_cast<const uint2*>(w13_u8 + (exp_base + 2 * j0 + 3) * half_D) : nullptr;
    const uint8_t* sg1 = has_j1 ? (w13_scale + (exp_base + 2 * j0 + 2) * scale_D) : nullptr;
    const uint8_t* su1 = has_j1 ? (w13_scale + (exp_base + 2 * j0 + 3) * scale_D) : nullptr;

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;
    for (int blk = lane; blk < scale_D; blk += 64) {
        uint4 xa = s_x[blk * 2];
        uint4 xb = s_x[blk * 2 + 1];
        float2 xf0 = bf16x2_u32_to_f32x2(xa.x);
        float2 xf1 = bf16x2_u32_to_f32x2(xa.y);
        float2 xf2 = bf16x2_u32_to_f32x2(xa.z);
        float2 xf3 = bf16x2_u32_to_f32x2(xa.w);
        float2 xf4 = bf16x2_u32_to_f32x2(xb.x);
        float2 xf5 = bf16x2_u32_to_f32x2(xb.y);
        float2 xf6 = bf16x2_u32_to_f32x2(xb.z);
        float2 xf7 = bf16x2_u32_to_f32x2(xb.w);

        auto dot16 = [&](uint2 wv) {
            float2 w0 = e2m1x2_from_u32<0>(wv.x);
            float2 w1 = e2m1x2_from_u32<1>(wv.x);
            float2 w2 = e2m1x2_from_u32<2>(wv.x);
            float2 w3 = e2m1x2_from_u32<3>(wv.x);
            float2 w4 = e2m1x2_from_u32<0>(wv.y);
            float2 w5 = e2m1x2_from_u32<1>(wv.y);
            float2 w6 = e2m1x2_from_u32<2>(wv.y);
            float2 w7 = e2m1x2_from_u32<3>(wv.y);
            float l = fmaf(w0.x, xf0.x, fmaf(w0.y, xf0.y, fmaf(w1.x, xf1.x, w1.y * xf1.y)));
            l = fmaf(w2.x, xf2.x, fmaf(w2.y, xf2.y, fmaf(w3.x, xf3.x, fmaf(w3.y, xf3.y, l))));
            l = fmaf(w4.x, xf4.x, fmaf(w4.y, xf4.y, fmaf(w5.x, xf5.x, fmaf(w5.y, xf5.y, l))));
            l = fmaf(w6.x, xf6.x, fmaf(w6.y, xf6.y, fmaf(w7.x, xf7.x, fmaf(w7.y, xf7.y, l))));
            return l;
        };

        acc_g0 = fmaf(dot16(wg0[blk]), e4m3_to_f32(sg0[blk]), acc_g0);
        acc_u0 = fmaf(dot16(wu0[blk]), e4m3_to_f32(su0[blk]), acc_u0);
        if (has_j1) {
            acc_g1 = fmaf(dot16(wg1[blk]), e4m3_to_f32(sg1[blk]), acc_g1);
            acc_u1 = fmaf(dot16(wu1[blk]), e4m3_to_f32(su1[blk]), acc_u1);
        }
    }
    acc_g0 = warp_reduce_sum(acc_g0) * gscale;
    acc_u0 = warp_reduce_sum(acc_u0) * gscale;
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g0));
        float y = (tanhf(acc_g0 / gate_cap) * gate_cap * sig * tanhf(acc_u0 / up_cap) * up_cap) * gamma;
        act_out[(int64_t)tk * inter + j0] = __bfloat162float(__float2bfloat16(y));
    }
    if (has_j1) {
        acc_g1 = warp_reduce_sum(acc_g1) * gscale;
        acc_u1 = warp_reduce_sum(acc_u1) * gscale;
        if (lane == 0) {
            float sig = 1.0f / (1.0f + expf(-acc_g1));
            float y = (tanhf(acc_g1 / gate_cap) * gate_cap * sig * tanhf(acc_u1 / up_cap) * up_cap) * gamma;
            act_out[(int64_t)tk * inter + j0 + 1] = __bfloat162float(__float2bfloat16(y));
        }
    }
}

__global__ void moe_nvfp4_w13_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    float* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int j = blockIdx.x * (blockDim.x / warpSize) + wid;
    int tk = blockIdx.y;
    if (j >= inter) return;

    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];

    float gscale = w13_amax[expert] / w13_denom[0];
    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;

    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_g) * half_D);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_u) * half_D);
    const uint8_t* sg = w13_scale + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale + ((int64_t)expert * (2 * inter) + row_u) * scale_D;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk = lane; blk < scale_D; blk += warpSize) {
        float bsg = e4m3_to_f32(sg[blk]);
        float bsu = e4m3_to_f32(su[blk]);
        uint2 wgv = wg2[blk];
        uint2 wuv = wu2[blk];
        uint4 xa = x8[blk * 2];
        uint4 xb = x8[blk * 2 + 1];

        float2 xf0 = bf16x2_u32_to_f32x2(xa.x);
        float2 xf1 = bf16x2_u32_to_f32x2(xa.y);
        float2 xf2 = bf16x2_u32_to_f32x2(xa.z);
        float2 xf3 = bf16x2_u32_to_f32x2(xa.w);
        float2 gf0 = e2m1x2_from_u32<0>(wgv.x);
        float2 gf1 = e2m1x2_from_u32<1>(wgv.x);
        float2 gf2 = e2m1x2_from_u32<2>(wgv.x);
        float2 gf3 = e2m1x2_from_u32<3>(wgv.x);
        float2 uf0 = e2m1x2_from_u32<0>(wuv.x);
        float2 uf1 = e2m1x2_from_u32<1>(wuv.x);
        float2 uf2 = e2m1x2_from_u32<2>(wuv.x);
        float2 uf3 = e2m1x2_from_u32<3>(wuv.x);
        float lg = fmaf(gf0.x, xf0.x, fmaf(gf0.y, xf0.y, fmaf(gf1.x, xf1.x, gf1.y * xf1.y)));
        lg = fmaf(gf2.x, xf2.x, fmaf(gf2.y, xf2.y, fmaf(gf3.x, xf3.x, fmaf(gf3.y, xf3.y, lg))));
        float lu = fmaf(uf0.x, xf0.x, fmaf(uf0.y, xf0.y, fmaf(uf1.x, xf1.x, uf1.y * xf1.y)));
        lu = fmaf(uf2.x, xf2.x, fmaf(uf2.y, xf2.y, fmaf(uf3.x, xf3.x, fmaf(uf3.y, xf3.y, lu))));

        float2 xf4 = bf16x2_u32_to_f32x2(xb.x);
        float2 xf5 = bf16x2_u32_to_f32x2(xb.y);
        float2 xf6 = bf16x2_u32_to_f32x2(xb.z);
        float2 xf7 = bf16x2_u32_to_f32x2(xb.w);
        float2 gf4 = e2m1x2_from_u32<0>(wgv.y);
        float2 gf5 = e2m1x2_from_u32<1>(wgv.y);
        float2 gf6 = e2m1x2_from_u32<2>(wgv.y);
        float2 gf7 = e2m1x2_from_u32<3>(wgv.y);
        float2 uf4 = e2m1x2_from_u32<0>(wuv.y);
        float2 uf5 = e2m1x2_from_u32<1>(wuv.y);
        float2 uf6 = e2m1x2_from_u32<2>(wuv.y);
        float2 uf7 = e2m1x2_from_u32<3>(wuv.y);
        lg = fmaf(gf4.x, xf4.x, fmaf(gf4.y, xf4.y, fmaf(gf5.x, xf5.x, fmaf(gf5.y, xf5.y, lg))));
        lg = fmaf(gf6.x, xf6.x, fmaf(gf6.y, xf6.y, fmaf(gf7.x, xf7.x, fmaf(gf7.y, xf7.y, lg))));
        lu = fmaf(uf4.x, xf4.x, fmaf(uf4.y, xf4.y, fmaf(uf5.x, xf5.x, fmaf(uf5.y, xf5.y, lu))));
        lu = fmaf(uf6.x, xf6.x, fmaf(uf6.y, xf6.y, fmaf(uf7.x, xf7.x, fmaf(uf7.y, xf7.y, lu))));
        acc_g = fmaf(lg, bsg, acc_g);
        acc_u = fmaf(lu, bsu, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g) * gscale;
    acc_u = warp_reduce_sum(acc_u) * gscale;

    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float g_cap = tanhf(acc_g / gate_cap) * gate_cap;
        float u_cap = tanhf(acc_u / up_cap) * up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[(int64_t)tk * inter + j] = __bfloat162float(__float2bfloat16(y));
    }
}

__global__ void moe_nvfp4_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int d = blockIdx.x * (blockDim.x / warpSize) + wid;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;

    float inv_denom = 1.0f / w2_denom[0];
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        float gscale = w2_amax[expert] * inv_denom;
        const uint2* w2r = reinterpret_cast<const uint2*>(w2_u8 + ((int64_t)expert * D + d) * half_I);
        const uint8_t* s2r = w2_scale + ((int64_t)expert * D + d) * scale_I;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);

        float acc = 0.0f;
        for (int blk = lane; blk < scale_I; blk += warpSize) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 wv = w2r[blk];
            float4 a0 = ar4[blk * 4 + 0];
            float4 a1 = ar4[blk * 4 + 1];
            float4 a2 = ar4[blk * 4 + 2];
            float4 a3 = ar4[blk * 4 + 3];

            float2 w0 = e2m1x2_from_u32<0>(wv.x);
            float2 w1 = e2m1x2_from_u32<1>(wv.x);
            float2 w2 = e2m1x2_from_u32<2>(wv.x);
            float2 w3 = e2m1x2_from_u32<3>(wv.x);
            float loc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a0.z, w1.y * a0.w)));
            loc = fmaf(w2.x, a1.x, fmaf(w2.y, a1.y, fmaf(w3.x, a1.z, fmaf(w3.y, a1.w, loc))));

            float2 w4 = e2m1x2_from_u32<0>(wv.y);
            float2 w5 = e2m1x2_from_u32<1>(wv.y);
            float2 w6 = e2m1x2_from_u32<2>(wv.y);
            float2 w7 = e2m1x2_from_u32<3>(wv.y);
            loc = fmaf(w4.x, a2.x, fmaf(w4.y, a2.y, fmaf(w5.x, a2.z, fmaf(w5.y, a2.w, loc))));
            loc = fmaf(w6.x, a3.x, fmaf(w6.y, a3.y, fmaf(w7.x, a3.z, fmaf(w7.y, a3.w, loc))));
            acc = fmaf(loc, bs, acc);
        }
        total = fmaf(acc, gscale, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        out[(int64_t)t * D + d] = __float2bfloat16(total);
    }
}

__global__ void moe_nvfp4_w2_parK4_wave64_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr,
    const __hip_bfloat16* __restrict__ add_a = nullptr,
    const __hip_bfloat16* __restrict__ add_b = nullptr)
{
    int d0 = blockIdx.x * 4;
    int t = blockIdx.y;
    if (d0 >= D || t >= T) return;

    int k = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (k < K) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        float gscale = w2_amax[expert] / w2_denom[0];
        int64_t half_I = inter >> 1;
        int64_t scale_I = inter >> 4;
        int64_t exp_base = (int64_t)expert * D;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);

        const uint2* wr[4];
        const uint8_t* sr[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int dr = d0 + r;
            wr[r] = (dr < D) ? reinterpret_cast<const uint2*>(w2_u8 + (exp_base + dr) * half_I) : nullptr;
            sr[r] = (dr < D) ? (w2_scale + (exp_base + dr) * scale_I) : nullptr;
        }

        for (int blk = lane; blk < scale_I; blk += 64) {
            float4 a0 = ar4[blk * 4 + 0];
            float4 a1 = ar4[blk * 4 + 1];
            float4 a2 = ar4[blk * 4 + 2];
            float4 a3 = ar4[blk * 4 + 3];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (wr[r]) {
                    float bs = e4m3_to_f32(sr[r][blk]);
                    uint2 wv = wr[r][blk];
                    float2 w0 = e2m1x2_from_u32<0>(wv.x);
                    float2 w1 = e2m1x2_from_u32<1>(wv.x);
                    float2 w2 = e2m1x2_from_u32<2>(wv.x);
                    float2 w3 = e2m1x2_from_u32<3>(wv.x);
                    float2 w4 = e2m1x2_from_u32<0>(wv.y);
                    float2 w5 = e2m1x2_from_u32<1>(wv.y);
                    float2 w6 = e2m1x2_from_u32<2>(wv.y);
                    float2 w7 = e2m1x2_from_u32<3>(wv.y);
                    float loc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a0.z, w1.y * a0.w)));
                    loc = fmaf(w2.x, a1.x, fmaf(w2.y, a1.y, fmaf(w3.x, a1.z, fmaf(w3.y, a1.w, loc))));
                    loc = fmaf(w4.x, a2.x, fmaf(w4.y, a2.y, fmaf(w5.x, a2.z, fmaf(w5.y, a2.w, loc))));
                    loc = fmaf(w6.x, a3.x, fmaf(w6.y, a3.y, fmaf(w7.x, a3.z, fmaf(w7.y, a3.w, loc))));
                    acc[r] = fmaf(loc, bs, acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (d0 + r < D) acc[r] = warp_reduce_sum(acc[r]) * gscale;
        }
    }

    __shared__ float sm[4][16];
    if (lane == 0 && k < K) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) sm[r][k] = acc[r];
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        int r = threadIdx.x;
        int d = d0 + r;
        if (d < D) {
            float tot = 0.0f;
            for (int i = 0; i < K; ++i) tot += sm[r][i];
            int64_t idx = (int64_t)t * D + d;
            if (T == 1 && sconv_w && sconv_state) {
                float xt = __bfloat162float(__float2bfloat16(tot));
                float s0 = __bfloat162float(sconv_state[0 * D + d]);
                float s1 = __bfloat162float(sconv_state[1 * D + d]);
                float s2 = __bfloat162float(sconv_state[2 * D + d]);
                float y = (__bfloat162float(sconv_w[d * 4 + 0]) * s0 +
                           __bfloat162float(sconv_w[d * 4 + 1]) * s1 +
                           __bfloat162float(sconv_w[d * 4 + 2]) * s2 +
                           __bfloat162float(sconv_w[d * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                __hip_bfloat16 out_v = __float2bfloat16(y);
                if (add_a) {
                    float a = __bfloat162float(add_a[idx]);
                    if (add_b) a = __bfloat162float(__float2bfloat16(a + __bfloat162float(add_b[idx])));
                    out_v = __float2bfloat16(a + __bfloat162float(out_v));
                }
                sconv_state[0 * D + d] = __float2bfloat16(s1);
                sconv_state[1 * D + d] = __float2bfloat16(s2);
                sconv_state[2 * D + d] = __float2bfloat16(xt);
                out[idx] = out_v;
            } else {
                out[idx] = __float2bfloat16(tot);
            }
        }
    }
}

__global__ void moe_nvfp4_w2_parK_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr,
    const __hip_bfloat16* __restrict__ add_a = nullptr,
    const __hip_bfloat16* __restrict__ add_b = nullptr)
{
    int d0 = blockIdx.x * 2;
    int t = blockIdx.y;
    if (d0 >= D || t >= T) return;
    bool has_d1 = (d0 + 1 < D);

    int k = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (k < K) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        float gscale = w2_amax[expert] / w2_denom[0];
        int64_t half_I = inter >> 1;
        int64_t scale_I = inter >> 4;
        const uint2* w2r0 = reinterpret_cast<const uint2*>(w2_u8 + ((int64_t)expert * D + d0) * half_I);
        const uint8_t* s2r0 = w2_scale + ((int64_t)expert * D + d0) * scale_I;
        const uint2* w2r1 = has_d1 ? reinterpret_cast<const uint2*>(w2_u8 + ((int64_t)expert * D + d0 + 1) * half_I) : nullptr;
        const uint8_t* s2r1 = has_d1 ? (w2_scale + ((int64_t)expert * D + d0 + 1) * scale_I) : nullptr;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);

        for (int blk = lane; blk < scale_I; blk += warpSize) {
            float4 a0 = ar4[blk * 4 + 0];
            float4 a1 = ar4[blk * 4 + 1];
            float4 a2 = ar4[blk * 4 + 2];
            float4 a3 = ar4[blk * 4 + 3];

            float bs0 = e4m3_to_f32(s2r0[blk]);
            uint2 wv0 = w2r0[blk];
            float2 w0 = e2m1x2_from_u32<0>(wv0.x);
            float2 w1 = e2m1x2_from_u32<1>(wv0.x);
            float2 w2 = e2m1x2_from_u32<2>(wv0.x);
            float2 w3 = e2m1x2_from_u32<3>(wv0.x);
            float2 w4 = e2m1x2_from_u32<0>(wv0.y);
            float2 w5 = e2m1x2_from_u32<1>(wv0.y);
            float2 w6 = e2m1x2_from_u32<2>(wv0.y);
            float2 w7 = e2m1x2_from_u32<3>(wv0.y);
            float loc0 = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a0.z, w1.y * a0.w)));
            loc0 = fmaf(w2.x, a1.x, fmaf(w2.y, a1.y, fmaf(w3.x, a1.z, fmaf(w3.y, a1.w, loc0))));
            loc0 = fmaf(w4.x, a2.x, fmaf(w4.y, a2.y, fmaf(w5.x, a2.z, fmaf(w5.y, a2.w, loc0))));
            loc0 = fmaf(w6.x, a3.x, fmaf(w6.y, a3.y, fmaf(w7.x, a3.z, fmaf(w7.y, a3.w, loc0))));
            acc0 = fmaf(loc0, bs0, acc0);

            if (has_d1) {
                float bs1 = e4m3_to_f32(s2r1[blk]);
                uint2 wv1 = w2r1[blk];
                float2 u0 = e2m1x2_from_u32<0>(wv1.x);
                float2 u1 = e2m1x2_from_u32<1>(wv1.x);
                float2 u2 = e2m1x2_from_u32<2>(wv1.x);
                float2 u3 = e2m1x2_from_u32<3>(wv1.x);
                float2 u4 = e2m1x2_from_u32<0>(wv1.y);
                float2 u5 = e2m1x2_from_u32<1>(wv1.y);
                float2 u6 = e2m1x2_from_u32<2>(wv1.y);
                float2 u7 = e2m1x2_from_u32<3>(wv1.y);
                float loc1 = fmaf(u0.x, a0.x, fmaf(u0.y, a0.y, fmaf(u1.x, a0.z, u1.y * a0.w)));
                loc1 = fmaf(u2.x, a1.x, fmaf(u2.y, a1.y, fmaf(u3.x, a1.z, fmaf(u3.y, a1.w, loc1))));
                loc1 = fmaf(u4.x, a2.x, fmaf(u4.y, a2.y, fmaf(u5.x, a2.z, fmaf(u5.y, a2.w, loc1))));
                loc1 = fmaf(u6.x, a3.x, fmaf(u6.y, a3.y, fmaf(u7.x, a3.z, fmaf(u7.y, a3.w, loc1))));
                acc1 = fmaf(loc1, bs1, acc1);
            }
        }
        acc0 = warp_reduce_sum(acc0) * gscale;
        if (has_d1) acc1 = warp_reduce_sum(acc1) * gscale;
    }

    __shared__ float sm0[16];
    __shared__ float sm1[16];
    if (lane == 0 && k < K) {
        sm0[k] = acc0;
        sm1[k] = acc1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        auto emit_d = [&](int d, float tot) {
            int64_t idx = (int64_t)t * D + d;
            if (T == 1 && sconv_w && sconv_state) {
                float xt = __bfloat162float(__float2bfloat16(tot));
                float s0 = __bfloat162float(sconv_state[0 * D + d]);
                float s1 = __bfloat162float(sconv_state[1 * D + d]);
                float s2 = __bfloat162float(sconv_state[2 * D + d]);
                float y = (__bfloat162float(sconv_w[d * 4 + 0]) * s0 +
                           __bfloat162float(sconv_w[d * 4 + 1]) * s1 +
                           __bfloat162float(sconv_w[d * 4 + 2]) * s2 +
                           __bfloat162float(sconv_w[d * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                __hip_bfloat16 out_v = __float2bfloat16(y);
                if (add_a) {
                    float acc = __bfloat162float(add_a[idx]);
                    if (add_b) acc = __bfloat162float(__float2bfloat16(acc + __bfloat162float(add_b[idx])));
                    out_v = __float2bfloat16(acc + __bfloat162float(out_v));
                }
                sconv_state[0 * D + d] = __float2bfloat16(s1);
                sconv_state[1 * D + d] = __float2bfloat16(s2);
                sconv_state[2 * D + d] = __float2bfloat16(xt);
                out[idx] = out_v;
            } else {
                out[idx] = __float2bfloat16(tot);
            }
        };
        float tot0 = 0.0f;
        for (int i = 0; i < K; ++i) tot0 += sm0[i];
        emit_d(d0, tot0);
        if (has_d1) {
            float tot1 = 0.0f;
            for (int i = 0; i < K; ++i) tot1 += sm1[i];
            emit_d(d0 + 1, tot1);
        }
    }
}

void launch_moe_nvfp4(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    float* act_scratch, __hip_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream,
    const __hip_bfloat16* sconv_w, __hip_bfloat16* sconv_state,
    const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    int ws = has_wave64() ? 64 : 32;
    int nwarps = 256 / ws;
    if (has_wave64() && D <= 4096 && (D & 15) == 0) {
        hipLaunchKernelGGL(moe_nvfp4_w13_lds_wave64_kernel, dim3((inter + 15) / 16, T * K), dim3(512), 0, stream,
                           x, topk_ids, topk_weights, w13_u8, w13_scale_e4m3, w13_amax, w13_denom,
                           act_scratch, T, D, inter, K, gate_cap, up_cap);
    } else {
        hipLaunchKernelGGL(moe_nvfp4_w13_kernel, dim3((inter + nwarps - 1) / nwarps, T * K), dim3(256), 0, stream,
                           x, topk_ids, topk_weights, w13_u8, w13_scale_e4m3, w13_amax, w13_denom,
                           act_scratch, T, D, inter, K, gate_cap, up_cap);
    }
    if (K <= 16 && T <= 16) {
        if (has_wave64()) {
            hipLaunchKernelGGL(moe_nvfp4_w2_parK4_wave64_kernel, dim3((D + 3) / 4, T), dim3(K * 64), 0, stream,
                               act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
                               out, T, D, inter, K, sconv_w, sconv_state, add_a, add_b);
        } else {
            hipLaunchKernelGGL(moe_nvfp4_w2_parK_kernel, dim3((D + 1) / 2, T), dim3(K * ws), 0, stream,
                               act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
                               out, T, D, inter, K, sconv_w, sconv_state, add_a, add_b);
        }
    } else {
        hipLaunchKernelGGL(moe_nvfp4_w2_kernel, dim3((D + nwarps - 1) / nwarps, T), dim3(256), 0, stream,
                           act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
                           out, T, D, inter, K);
    }
}

__global__ void moe_mxfp8_w13_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    float* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int j = blockIdx.x * (blockDim.x / warpSize) + wid;
    int tk = blockIdx.y;
    if (j >= inter) return;

    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];

    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t scale_D = D >> 5;
    const uint4* wg16 = reinterpret_cast<const uint4*>(w13_e4m3 + ((int64_t)expert * (2 * inter) + row_g) * D);
    const uint4* wu16 = reinterpret_cast<const uint4*>(w13_e4m3 + ((int64_t)expert * (2 * inter) + row_u) * D);
    const uint8_t* sg = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_u) * scale_D;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int blk = lane; blk < scale_D; blk += warpSize) {
        float bsg = ue8m0_to_f32(sg[blk]);
        float bsu = ue8m0_to_f32(su[blk]);
        float lg = 0.0f, lu = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint4 wgv = wg16[blk * 2 + sub];
            uint4 wuv = wu16[blk * 2 + sub];
            uint4 xa = x8[blk * 4 + sub * 2];
            uint4 xb = x8[blk * 4 + sub * 2 + 1];
            uint32_t gw_arr[4] = {wgv.x, wgv.y, wgv.z, wgv.w};
            uint32_t uw_arr[4] = {wuv.x, wuv.y, wuv.z, wuv.w};
            uint32_t x_arr[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t gw = gw_arr[w];
                uint32_t uw = uw_arr[w];
                float2 x01 = bf16x2_u32_to_f32x2(x_arr[w * 2]);
                float2 x23 = bf16x2_u32_to_f32x2(x_arr[w * 2 + 1]);
                lg = fmaf(e4m3_to_f32(gw & 0xFFu), x01.x, lg);
                lg = fmaf(e4m3_to_f32((gw >> 8) & 0xFFu), x01.y, lg);
                lg = fmaf(e4m3_to_f32((gw >> 16) & 0xFFu), x23.x, lg);
                lg = fmaf(e4m3_to_f32((gw >> 24) & 0xFFu), x23.y, lg);
                lu = fmaf(e4m3_to_f32(uw & 0xFFu), x01.x, lu);
                lu = fmaf(e4m3_to_f32((uw >> 8) & 0xFFu), x01.y, lu);
                lu = fmaf(e4m3_to_f32((uw >> 16) & 0xFFu), x23.x, lu);
                lu = fmaf(e4m3_to_f32((uw >> 24) & 0xFFu), x23.y, lu);
            }
        }
        acc_g = fmaf(lg, bsg, acc_g);
        acc_u = fmaf(lu, bsu, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float g_cap = tanhf(acc_g / gate_cap) * gate_cap;
        float u_cap = tanhf(acc_u / up_cap) * up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[(int64_t)tk * inter + j] = __bfloat162float(__float2bfloat16(y));
    }
}

__global__ void moe_mxfp8_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int d = blockIdx.x * (blockDim.x / warpSize) + wid;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;

    int64_t scale_I = inter >> 5;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        const uint4* w2r = reinterpret_cast<const uint4*>(w2_e4m3 + ((int64_t)expert * D + d) * inter);
        const uint8_t* s2r = w2_scale_ue8m0 + ((int64_t)expert * D + d) * scale_I;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);
        float acc = 0.0f;
        for (int blk = lane; blk < scale_I; blk += warpSize) {
            float bs = ue8m0_to_f32(s2r[blk]);
            float loc = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint4 wv = w2r[blk * 2 + sub];
                uint32_t w_arr[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float4 a = ar4[blk * 8 + sub * 4 + w];
                    uint32_t ww = w_arr[w];
                    loc = fmaf(e4m3_to_f32(ww & 0xFFu), a.x, loc);
                    loc = fmaf(e4m3_to_f32((ww >> 8) & 0xFFu), a.y, loc);
                    loc = fmaf(e4m3_to_f32((ww >> 16) & 0xFFu), a.z, loc);
                    loc = fmaf(e4m3_to_f32((ww >> 24) & 0xFFu), a.w, loc);
                }
            }
            acc = fmaf(loc, bs, acc);
        }
        total += acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        out[(int64_t)t * D + d] = __float2bfloat16(total);
    }
}

void launch_moe_mxfp8(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    float* act_scratch, __hip_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream)
{
    int nwarps = has_wave64() ? 4 : 8;
    hipLaunchKernelGGL(moe_mxfp8_w13_kernel, dim3((inter + nwarps - 1) / nwarps, T * K), dim3(256), 0, stream,
                       x, topk_ids, topk_weights, w13_e4m3, w13_scale_ue8m0,
                       act_scratch, T, D, inter, K, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_mxfp8_w2_kernel, dim3((D + nwarps - 1) / nwarps, T), dim3(256), 0, stream,
                       act_scratch, topk_ids, w2_e4m3, w2_scale_ue8m0, out, T, D, inter, K);
}

__global__ void dequant_nvfp4_matrix_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ scale_e4m3,
    const float* __restrict__ amax_ptr,
    const float* __restrict__ denom_ptr,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_pairs = (int64_t)N * half_K;
    if (idx >= total_pairs) return;
    int row = (int)(idx / half_K);
    int col_pair = (int)(idx - (int64_t)row * half_K);
    int blk = col_pair >> 3;
    float gscale = amax_ptr[expert] / denom_ptr[0];
    uint8_t byte_v = w_u8[((int64_t)expert * N + row) * half_K + col_pair];
    float bs = e4m3_to_f32(scale_e4m3[((int64_t)expert * N + row) * scale_K + blk]) * gscale;
    float2 f2 = e2m1x2_to_f32x2(byte_v);
    out_bf16[(int64_t)row * K + col_pair * 2] = __float2bfloat16(f2.x * bs);
    out_bf16[(int64_t)row * K + col_pair * 2 + 1] = __float2bfloat16(f2.y * bs);
}

__global__ void dequant_nvfp4_matrix_vec16_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ scale_e4m3,
    const float* __restrict__ amax_ptr,
    const float* __restrict__ denom_ptr,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t scale_K = K >> 4;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blks = (int64_t)N * scale_K;
    if (idx >= total_blks) return;

    float gscale = amax_ptr[expert] / denom_ptr[0];
    const uint2* w2 = reinterpret_cast<const uint2*>(w_u8 + (int64_t)expert * N * (K >> 1));
    const uint8_t* sc = scale_e4m3 + (int64_t)expert * total_blks;
    uint4* dst8 = reinterpret_cast<uint4*>(out_bf16);

    float bs = e4m3_to_f32(sc[idx]) * gscale;
    uint2 wv = w2[idx];
    float2 f0 = e2m1x2_from_u32<0>(wv.x);
    float2 f1 = e2m1x2_from_u32<1>(wv.x);
    float2 f2 = e2m1x2_from_u32<2>(wv.x);
    float2 f3 = e2m1x2_from_u32<3>(wv.x);
    float2 f4 = e2m1x2_from_u32<0>(wv.y);
    float2 f5 = e2m1x2_from_u32<1>(wv.y);
    float2 f6 = e2m1x2_from_u32<2>(wv.y);
    float2 f7 = e2m1x2_from_u32<3>(wv.y);

    dst8[idx * 2] = make_uint4(
        f32x2_to_bf16x2_u32(f0.x * bs, f0.y * bs),
        f32x2_to_bf16x2_u32(f1.x * bs, f1.y * bs),
        f32x2_to_bf16x2_u32(f2.x * bs, f2.y * bs),
        f32x2_to_bf16x2_u32(f3.x * bs, f3.y * bs));
    dst8[idx * 2 + 1] = make_uint4(
        f32x2_to_bf16x2_u32(f4.x * bs, f4.y * bs),
        f32x2_to_bf16x2_u32(f5.x * bs, f5.y * bs),
        f32x2_to_bf16x2_u32(f6.x * bs, f6.y * bs),
        f32x2_to_bf16x2_u32(f7.x * bs, f7.y * bs));
}

__global__ void moe_build_tiles_gpu_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ tok_idx,
    float* __restrict__ gammas,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_off,
    int32_t* __restrict__ tile_m_len,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ inv_idx,
    int T, int K, int E, int m_tile)
{
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_offsets[256];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_w_off[16];
    __shared__ int32_t s_w_nt[16];

    int tid = threadIdx.x;
    if (tid < E) s_counts[tid] = 0;
    __syncthreads();

    int TK = T * K;
    for (int i = tid; i < TK; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    int lane = tid & (warpSize - 1);
    int wid = tid / warpSize;
    int n_ewarps = (E + warpSize - 1) / warpSize;
    int c = (tid < E) ? s_counts[tid] : 0;
    int nt_e = (c > 0) ? ((c + m_tile - 1) / m_tile) : 0;
    int inc_c = c;
    int inc_nt = nt_e;
    if (wid < n_ewarps) {
        for (int d = 1; d < warpSize; d <<= 1) {
            int uc = __shfl_up(inc_c, d);
            int unt = __shfl_up(inc_nt, d);
            if (lane >= d) { inc_c += uc; inc_nt += unt; }
        }
        if (lane == warpSize - 1) {
            s_w_off[wid] = inc_c;
            s_w_nt[wid] = inc_nt;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc_c = 0;
        int acc_nt = 0;
        for (int w = 0; w < n_ewarps; ++w) {
            int tc = s_w_off[w];
            int tnt = s_w_nt[w];
            s_w_off[w] = acc_c;
            s_w_nt[w] = acc_nt;
            acc_c += tc;
            acc_nt += tnt;
        }
        *d_num_tiles = acc_nt;
    }
    __syncthreads();

    if (tid < E) {
        int off = s_w_off[wid] + (inc_c - c);
        int t_off = s_w_nt[wid] + (inc_nt - nt_e);
        s_offsets[tid] = off;
        s_cursor[tid] = off;
        for (int k = 0; k < nt_e; ++k) {
            int mo = k * m_tile;
            tile_expert[t_off + k] = tid;
            tile_m_off[t_off + k] = off + mo;
            tile_m_len[t_off + k] = min(m_tile, c - mo);
        }
    }
    __syncthreads();

    for (int i = tid; i < TK; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cursor[e], 1);
            tok_idx[pos] = i / K;
            gammas[pos] = topk_weights[i];
            if (inv_idx) inv_idx[i] = pos;
        } else if (inv_idx) {
            inv_idx[i] = -1;
        }
    }
}

void launch_moe_build_tiles_gpu(
    const int32_t* topk_ids, const float* topk_weights,
    int32_t* tok_idx, float* gammas,
    int32_t* tile_expert, int32_t* tile_m_off, int32_t* tile_m_len, int32_t* d_num_tiles,
    int T, int K, int E, int m_tile, hipStream_t stream, int32_t* inv_idx)
{
    int threads = (T * K >= 1024) ? 1024 : 256;
    hipLaunchKernelGGL(moe_build_tiles_gpu_kernel, dim3(1), dim3(threads), 0, stream,
                       topk_ids, topk_weights, tok_idx, gammas,
                       tile_expert, tile_m_off, tile_m_len, d_num_tiles, inv_idx, T, K, E, m_tile);
}

__global__ void moe_nvfp4_w13_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 128;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    const uint8_t* w_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    alignas(16) __shared__ short s_X[64][72];
    alignas(16) __shared__ short s_W[128][72];

    f32x4_t acc0[2], acc1[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_blk = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);

    for (int blk0 = 0; blk0 < scale_D; blk0 += 4) {
        int n_blks = min(4, (int)scale_D - blk0);
        int k_vec8 = n_blks * 2;
        if (tid < m_len * k_vec8) {
            int m = tid / k_vec8;
            int c8 = tid - m * k_vec8;
            uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D + blk0 * 16)[c8];
            *reinterpret_cast<uint4*>(&s_X[m][c8 * 8]) = xv;
        }

        if (ld_wvalid && ld_blk < n_blks) {
            int blk = blk0 + ld_blk;
            float bs = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk]);
            uint2 w8b = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_wrow * half_D + blk * 8);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 0]) = nvfp4_8_to_bf16x8_u4(w8b.x, bs);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 8]) = nvfp4_8_to_bf16x8_u4(w8b.y, bs);
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks * 2 < n_blks) {
                int c0 = ks * 32 + k_grp * 8;
                bf16x8_t w_reg0 = *reinterpret_cast<const bf16x8_t*>(&s_W[w_n * 32 + row_local][c0]);
                bf16x8_t w_reg1 = *reinterpret_cast<const bf16x8_t*>(&s_W[w_n * 32 + 16 + row_local][c0]);

                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int m_base = (w_m * 2 + mt) * 16;
                    if (m_base < m_len) {
                        int m_idx = m_base + row_local;
                        bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                        if (m_idx < m_len) {
                            x_reg = *reinterpret_cast<const bf16x8_t*>(&s_X[m_idx][c0]);
                        }
                        acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg0, x_reg, acc0[mt], 0, 0, 0);
                        acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg1, x_reg, acc1[mt], 0, 0, 0);
                    }
                }
            }
        }
        __syncthreads();
    }

    float gscale = w13_amax[expert] / w13_denom[0];
    int j0_a = ((w_row_base + w_n * 32) >> 1) + k_grp * 2;
    int j0_b = j0_a + 8;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_idx = (w_m * 2 + mt) * 16 + row_local;
        if (m_idx < m_len) {
            float gamma = gammas[m_off + m_idx];
            auto emit_pair = [&](int j, float g_raw, float u_raw) {
                if (j < inter) {
                    float g = g_raw * gscale;
                    float u = u_raw * gscale;
                    float sig = 1.0f / (1.0f + expf(-g));
                    float gc = tanhf(g / gate_cap) * gate_cap;
                    float uc = tanhf(u / up_cap) * up_cap;
                    act_bf16[(int64_t)(m_off + m_idx) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
                }
            };
            emit_pair(j0_a, acc0[mt][0], acc0[mt][1]);
            emit_pair(j0_a + 1, acc0[mt][2], acc0[mt][3]);
            emit_pair(j0_b, acc1[mt][0], acc1[mt][1]);
            emit_pair(j0_b + 1, acc1[mt][2], acc1[mt][3]);
        }
    }
#endif
}

__global__ void moe_nvfp4_w2_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    float* __restrict__ out_fp32,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 128;
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    const uint8_t* w_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s_exp = w2_scale + (int64_t)expert * D * scale_I;

    alignas(16) __shared__ short s_A[64][72];
    alignas(16) __shared__ short s_W[128][72];

    f32x4_t acc0[2], acc1[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_blk = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);

    for (int blk0 = 0; blk0 < scale_I; blk0 += 4) {
        int n_blks = min(4, (int)scale_I - blk0);
        int k_vec8 = n_blks * 2;
        if (tid < m_len * k_vec8) {
            int m = tid / k_vec8;
            int c8 = tid - m * k_vec8;
            uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter + blk0 * 16)[c8];
            *reinterpret_cast<uint4*>(&s_A[m][c8 * 8]) = av;
        }

        if (ld_dvalid && ld_blk < n_blks) {
            int blk = blk0 + ld_blk;
            float bs = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk]);
            uint2 w8b = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_drow * half_I + blk * 8);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 0]) = nvfp4_8_to_bf16x8_u4(w8b.x, bs);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 8]) = nvfp4_8_to_bf16x8_u4(w8b.y, bs);
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks * 2 < n_blks) {
                int c0 = ks * 32 + k_grp * 8;
                bf16x8_t w_reg0 = *reinterpret_cast<const bf16x8_t*>(&s_W[w_n * 32 + row_local][c0]);
                bf16x8_t w_reg1 = *reinterpret_cast<const bf16x8_t*>(&s_W[w_n * 32 + 16 + row_local][c0]);

                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int m_base = (w_m * 2 + mt) * 16;
                    if (m_base < m_len) {
                        int m_idx = m_base + row_local;
                        bf16x8_t a_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                        if (m_idx < m_len) {
                            a_reg = *reinterpret_cast<const bf16x8_t*>(&s_A[m_idx][c0]);
                        }
                        acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg0, a_reg, acc0[mt], 0, 0, 0);
                        acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg1, a_reg, acc1[mt], 0, 0, 0);
                    }
                }
            }
        }
        __syncthreads();
    }

    float gscale = w2_amax[expert] / w2_denom[0];
    int d_base0 = d_base_blk + w_n * 32 + k_grp * 4;
    int d_base1 = d_base0 + 16;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_idx = (w_m * 2 + mt) * 16 + row_local;
        if (m_idx < m_len) {
            int tok = tok_idx[m_off + m_idx];
            float* dst0 = out_fp32 + (int64_t)tok * D + d_base0;
            float* dst1 = out_fp32 + (int64_t)tok * D + d_base1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (d_base0 + i < D) atomicAdd(dst0 + i, acc0[mt][i] * gscale);
                if (d_base1 + i < D) atomicAdd(dst1 + i, acc1[mt][i] * gscale);
            }
        }
    }
#endif
}

__global__ void moe_mxfp8_w13_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 64;
    int64_t scale_D = D >> 5;
    const uint8_t* w_exp = w13_e4m3 + (int64_t)expert * (2 * inter) * D;
    const uint8_t* s_exp = w13_scale_ue8m0 + (int64_t)expert * (2 * inter) * scale_D;

    alignas(16) __shared__ short s_X[64][40];
    alignas(16) __shared__ short s_W[64][40];

    f32x4_t acc[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);

    for (int blk = 0; blk < scale_D; ++blk) {
        for (int idx = tid; idx < m_len * 4; idx += 256) {
            int m = idx >> 2;
            int c8 = idx & 3;
            uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D + blk * 32)[c8];
            *reinterpret_cast<uint4*>(&s_X[m][c8 * 8]) = xv;
        }

        if (ld_wvalid) {
            float bs = ue8m0_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk]);
            uint2 wv = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_wrow * D + blk * 32 + ld_q * 8);
            uint4 bf8 = make_uint4(
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = bf8;
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 8;
        int wr_s = wid * 16 + row_local;
        bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wr_s][c0]);

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int m_base = mt * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (m_idx < m_len) {
                    x_reg = *reinterpret_cast<const bf16x8_t*>(&s_X[m_idx][c0]);
                }
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, x_reg, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    int j0 = ((w_row_base + wid * 16) >> 1) + k_grp * 2;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        int m_idx = mt * 16 + row_local;
        if (m_idx < m_len) {
            float gamma = gammas[m_off + m_idx];
            if (j0 < inter) {
                float g = acc[mt][0];
                float u = acc[mt][1];
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + m_idx) * inter + j0] = __float2bfloat16((gc * sig * uc) * gamma);
            }
            if (j0 + 1 < inter) {
                float g = acc[mt][2];
                float u = acc[mt][3];
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + m_idx) * inter + j0 + 1] = __float2bfloat16((gc * sig * uc) * gamma);
            }
        }
    }
#endif
}

__global__ void moe_mxfp8_w2_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    float* __restrict__ out_fp32,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 64;
    int64_t scale_I = inter >> 5;
    const uint8_t* w_exp = w2_e4m3 + (int64_t)expert * D * inter;
    const uint8_t* s_exp = w2_scale_ue8m0 + (int64_t)expert * D * scale_I;

    alignas(16) __shared__ short s_A[64][40];
    alignas(16) __shared__ short s_W[64][40];

    f32x4_t acc[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);

    for (int blk = 0; blk < scale_I; ++blk) {
        for (int idx = tid; idx < m_len * 4; idx += 256) {
            int m = idx >> 2;
            int c8 = idx & 3;
            uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter + blk * 32)[c8];
            *reinterpret_cast<uint4*>(&s_A[m][c8 * 8]) = av;
        }

        if (ld_dvalid) {
            float bs = ue8m0_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk]);
            uint2 wv = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_drow * inter + blk * 32 + ld_q * 8);
            uint4 bf8 = make_uint4(
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = bf8;
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 8;
        int wr_s = wid * 16 + row_local;
        bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wr_s][c0]);

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int m_base = mt * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                bf16x8_t a_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (m_idx < m_len) {
                    a_reg = *reinterpret_cast<const bf16x8_t*>(&s_A[m_idx][c0]);
                }
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, a_reg, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    int d_base = d_base_blk + wid * 16 + k_grp * 4;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        int m_idx = mt * 16 + row_local;
        if (m_idx < m_len) {
            int tok = tok_idx[m_off + m_idx];
            float* dst = out_fp32 + (int64_t)tok * D + d_base;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (d_base + i < D) {
                    atomicAdd(dst + i, acc[mt][i]);
                }
            }
        }
    }
#endif
}

void launch_moe_nvfp4_grouped_mfma(
    const __hip_bfloat16* x_gathered, const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, float* out_fp32, int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    if (!has_gfx950()) {
        launch_moe_nvfp4_grouped_smallm(
            x_gathered, tok_idx, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles, max_tiles,
            w13_u8, w13_scale_e4m3, w13_amax, w13_denom, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
            act_bf16, out_fp32, D, inter, gate_cap, up_cap, stream);
        return;
    }
    hipLaunchKernelGGL(moe_nvfp4_w13_mfma_gfx950_kernel, dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                       x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_nvfp4_w2_mfma_gfx950_kernel, dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                       act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_u8, w2_scale_e4m3, w2_amax, w2_denom, out_fp32, D, inter);
}

void launch_moe_mxfp8_grouped_mfma(
    const __hip_bfloat16* x_gathered, const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    __hip_bfloat16* act_bf16, float* out_fp32, int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    if (!has_gfx950()) {
        launch_moe_mxfp8_grouped_smallm(
            x_gathered, tok_idx, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles, max_tiles,
            w13_e4m3, w13_scale_ue8m0, w2_e4m3, w2_scale_ue8m0,
            act_bf16, out_fp32, D, inter, gate_cap, up_cap, stream);
        return;
    }
    hipLaunchKernelGGL(moe_mxfp8_w13_mfma_gfx950_kernel, dim3((2 * inter + 63) / 64, max_tiles), dim3(256), 0, stream,
                       x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_e4m3, w13_scale_ue8m0, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_mxfp8_w2_mfma_gfx950_kernel, dim3((D + 63) / 64, max_tiles), dim3(256), 0, stream,
                       act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_e4m3, w2_scale_ue8m0, out_fp32, D, inter);
}

template <bool UseIdx>
__global__ void quantize_bf16_to_fp8_128_kernel(
    const __hip_bfloat16* __restrict__ src,
    const int32_t* __restrict__ idx,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sc,
    int M, int K)
{
    int wid = threadIdx.x / WG_ROCM_WAVE_SIZE;
    int lane = threadIdx.x & (WG_ROCM_WAVE_SIZE - 1);
    int waves_per_block = blockDim.x / WG_ROCM_WAVE_SIZE;
    int k128 = blockIdx.x * waves_per_block + wid;
    int K128 = K >> 7;
    int m = blockIdx.y;
    if (m >= M || k128 >= K128) return;

    int src_row = UseIdx ? idx[m] : m;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src + (int64_t)src_row * K + (int64_t)k128 * 128);
    float2 vals[2];
    int pair_idx[2];
    int count = 0;
    float amax = 0.0f;
    for (int i = lane; i < 64; i += WG_ROCM_WAVE_SIZE) {
        float2 v = bf16x2_u32_to_f32x2(src_u32[i]);
        vals[count] = v;
        pair_idx[count] = i;
        ++count;
        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    amax = warp_reduce_max(amax);
    amax = __shfl(amax, 0);

    uint8_t sc = f32_to_ue8m0_ceil(amax);
    float inv_sc = ue8m0_inv_f32(sc);
    if (lane == 0) {
        dst_sc[(int64_t)m * K128 + k128] = sc;
    }

    uint16_t* dst = reinterpret_cast<uint16_t*>(dst_fp8 + (int64_t)m * K + (int64_t)k128 * 128);
    for (int item = 0; item < count; ++item) {
        float a = vals[item].x * inv_sc;
        float b = vals[item].y * inv_sc;
        uint16_t packed;
#if defined(__gfx950__)
        uint32_t r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
        packed = (uint16_t)(r & 0xFFFFu);
#else
        packed = (uint16_t)f32_to_e4m3(a) | ((uint16_t)f32_to_e4m3(b) << 8);
#endif
        dst[pair_idx[item]] = packed;
    }
}

void launch_gather_bf16_to_fp8_128(
    const __hip_bfloat16* src, const int32_t* idx,
    uint8_t* dst_fp8, uint8_t* dst_sc, int M, int D, hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    int K128 = D >> 7;
    int waves_per_block = has_wave64() ? 4 : 8;
    hipLaunchKernelGGL((quantize_bf16_to_fp8_128_kernel<true>),
                       dim3((K128 + waves_per_block - 1) / waves_per_block, M), dim3(256), 0, stream,
                       src, idx, dst_fp8, dst_sc, M, D);
}

void launch_quantize_bf16_to_fp8_128(
    const __hip_bfloat16* src, uint8_t* dst_fp8, uint8_t* dst_sc, int M, int K, hipStream_t stream)
{
    if (M <= 0 || K <= 0) return;
    int K128 = K >> 7;
    int waves_per_block = has_wave64() ? 4 : 8;
    hipLaunchKernelGGL((quantize_bf16_to_fp8_128_kernel<false>),
                       dim3((K128 + waves_per_block - 1) / waves_per_block, M), dim3(256), 0, stream,
                       src, nullptr, dst_fp8, dst_sc, M, K);
}

__global__ void moe_nvfp4_w13_fp8_mfma16_gfx950_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 64;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    int K128 = D >> 7;
    const uint8_t* w_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    alignas(32) __shared__ uint8_t s_X[2][16][128];
    alignas(32) __shared__ uint8_t s_W[2][64][128];
    __shared__ uint8_t s_sx[2][16];
    __shared__ uint8_t s_sw[2][64];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);
    int xm = tid >> 3;
    int xq = tid & 7;

    auto load_stage = [&](int stage, int k128) {
        if (xm < 16) {
            if (xm < m_len) {
                *reinterpret_cast<uint4*>(&s_X[stage][xm][xq * 16]) =
                    reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xm) * D + (int64_t)k128 * 128)[xq];
            } else {
                *reinterpret_cast<uint4*>(&s_X[stage][xm][xq * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 16) {
            s_sx[stage][tid] = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }
        if (ld_wvalid) {
            int blk0 = k128 * 8 + ld_q * 2;
            float bs0 = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0]);
            float bs1 = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0 + 1]);
            float rmax = fmaxf(bs0, bs1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
            float inv_sw = ue8m0_inv_f32(sw);
            if (ld_q == 0) s_sw[stage][ld_r] = sw;

            uint4 w16b = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * half_D + (int64_t)blk0 * 8);
            uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b.x, bs0 * inv_sw);
            uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b.y, bs0 * inv_sw);
            uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b.z, bs1 * inv_sw);
            uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b.w, bs1 * inv_sw);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            if (ld_q == 0) s_sw[stage][ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    int c0 = k_grp * 32;
    int wr0 = wid * 16 + row_local;

    for (int k128 = 0; k128 < K128; ++k128) {
        int cur = k128 & 1;
        int nxt = cur ^ 1;

        uint4 x_nxt = make_uint4(0, 0, 0, 0);
        uint8_t sx_nxt = 127u;
        uint4 w16b_nxt = make_uint4(0, 0, 0, 0);
        float bs0_nxt = 0.0f, bs1_nxt = 0.0f;
        if (k128 + 1 < K128) {
            int kn = k128 + 1;
            if (xm < 16 && xm < m_len) {
                x_nxt = reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xm) * D + (int64_t)kn * 128)[xq];
            }
            if (tid < 16) {
                sx_nxt = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + kn] : 127u;
            }
            if (ld_wvalid) {
                int blk0 = kn * 8 + ld_q * 2;
                bs0_nxt = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0]);
                bs1_nxt = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0 + 1]);
                w16b_nxt = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * half_D + (int64_t)blk0 * 8);
            }
        }

        i32x8_t w_reg = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr0][c0]);
        int sw = (int)s_sw[cur][wr0];
        i32x8_t x_reg = *reinterpret_cast<const i32x8_t*>(&s_X[cur][row_local][c0]);
        int sx = (int)s_sx[cur][row_local];
        acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg, x_reg, acc, 0, 0, 0, sw, 0, sx);

        if (k128 + 1 < K128) {
            if (xm < 16) {
                *reinterpret_cast<uint4*>(&s_X[nxt][xm][xq * 16]) = x_nxt;
            }
            if (tid < 16) s_sx[nxt][tid] = sx_nxt;
            if (ld_wvalid) {
                float rmax = fmaxf(bs0_nxt, bs1_nxt);
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
                uint8_t sw_n = f32_to_ue8m0_ceil(rmax * 6.0f);
                float inv_sw = ue8m0_inv_f32(sw_n);
                if (ld_q == 0) s_sw[nxt][ld_r] = sw_n;
                uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b_nxt.x, bs0_nxt * inv_sw);
                uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b_nxt.y, bs0_nxt * inv_sw);
                uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b_nxt.z, bs1_nxt * inv_sw);
                uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b_nxt.w, bs1_nxt * inv_sw);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
            } else {
                if (ld_q == 0) s_sw[nxt][ld_r] = 127u;
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
        }
    }

    if (row_local < m_len) {
        float gscale = w13_amax[expert] / w13_denom[0];
        float gamma = gammas[m_off + row_local];
        int j0 = ((w_row_base + wid * 16) >> 1) + k_grp * 2;
        auto emit_pair = [&](int j, float g_raw, float u_raw) {
            if (j < inter) {
                float g = g_raw * gscale;
                float u = u_raw * gscale;
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + row_local) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
            }
        };
        emit_pair(j0, acc[0], acc[1]);
        emit_pair(j0 + 1, acc[2], acc[3]);
    }
#endif
}

__global__ void moe_nvfp4_w2_fp8_mfma16_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sc,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 64;
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    int K128 = inter >> 7;
    const uint8_t* w_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s_exp = w2_scale + (int64_t)expert * D * scale_I;

    alignas(32) __shared__ uint8_t s_A[2][16][128];
    alignas(32) __shared__ uint8_t s_W[2][64][128];
    __shared__ uint8_t s_sa[2][16];
    __shared__ uint8_t s_sw[2][64];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);
    int am = tid >> 3;
    int aq = tid & 7;

    auto load_stage = [&](int stage, int k128) {
        if (am < 16) {
            if (am < m_len) {
                *reinterpret_cast<uint4*>(&s_A[stage][am][aq * 16]) =
                    reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + am) * inter + (int64_t)k128 * 128)[aq];
            } else {
                *reinterpret_cast<uint4*>(&s_A[stage][am][aq * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 16) {
            s_sa[stage][tid] = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }
        if (ld_dvalid) {
            int blk0 = k128 * 8 + ld_q * 2;
            float bs0 = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0]);
            float bs1 = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0 + 1]);
            float rmax = fmaxf(bs0, bs1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
            float inv_sw = ue8m0_inv_f32(sw);
            if (ld_q == 0) s_sw[stage][ld_r] = sw;

            uint4 w16b = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * half_I + (int64_t)blk0 * 8);
            uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b.x, bs0 * inv_sw);
            uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b.y, bs0 * inv_sw);
            uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b.z, bs1 * inv_sw);
            uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b.w, bs1 * inv_sw);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            if (ld_q == 0) s_sw[stage][ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    int c0 = k_grp * 32;
    int wr0 = wid * 16 + row_local;

    for (int k128 = 0; k128 < K128; ++k128) {
        int cur = k128 & 1;
        int nxt = cur ^ 1;

        uint4 a_nxt = make_uint4(0, 0, 0, 0);
        uint8_t sa_nxt = 127u;
        uint4 w16b_nxt = make_uint4(0, 0, 0, 0);
        float bs0_nxt = 0.0f, bs1_nxt = 0.0f;
        if (k128 + 1 < K128) {
            int kn = k128 + 1;
            if (am < 16 && am < m_len) {
                a_nxt = reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + am) * inter + (int64_t)kn * 128)[aq];
            }
            if (tid < 16) {
                sa_nxt = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + kn] : 127u;
            }
            if (ld_dvalid) {
                int blk0 = kn * 8 + ld_q * 2;
                bs0_nxt = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0]);
                bs1_nxt = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0 + 1]);
                w16b_nxt = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * half_I + (int64_t)blk0 * 8);
            }
        }

        i32x8_t w_reg = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr0][c0]);
        int sw = (int)s_sw[cur][wr0];
        i32x8_t a_reg = *reinterpret_cast<const i32x8_t*>(&s_A[cur][row_local][c0]);
        int sa = (int)s_sa[cur][row_local];
        acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg, a_reg, acc, 0, 0, 0, sw, 0, sa);

        if (k128 + 1 < K128) {
            if (am < 16) {
                *reinterpret_cast<uint4*>(&s_A[nxt][am][aq * 16]) = a_nxt;
            }
            if (tid < 16) s_sa[nxt][tid] = sa_nxt;
            if (ld_dvalid) {
                float rmax = fmaxf(bs0_nxt, bs1_nxt);
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
                uint8_t sw_n = f32_to_ue8m0_ceil(rmax * 6.0f);
                float inv_sw = ue8m0_inv_f32(sw_n);
                if (ld_q == 0) s_sw[nxt][ld_r] = sw_n;
                uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b_nxt.x, bs0_nxt * inv_sw);
                uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b_nxt.y, bs0_nxt * inv_sw);
                uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b_nxt.z, bs1_nxt * inv_sw);
                uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b_nxt.w, bs1_nxt * inv_sw);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
            } else {
                if (ld_q == 0) s_sw[nxt][ld_r] = 127u;
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
        }
    }

    if (row_local < m_len) {
        float gscale = w2_amax[expert] / w2_denom[0];
        int d_base = d_base_blk + wid * 16 + k_grp * 4;
        if (d_base + 3 < D) {
            __hip_bfloat16* dst = y_exp_bf16 + (int64_t)(m_off + row_local) * D + d_base;
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                f32x2_to_bf16x2_u32(acc[0] * gscale, acc[1] * gscale),
                f32x2_to_bf16x2_u32(acc[2] * gscale, acc[3] * gscale));
        }
    }
#endif
}

template <int BM>
__global__ void moe_nvfp4_w13_fp8_mfma_gfx950_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    constexpr int kMT = BM / 32;
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 128;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    int K128 = D >> 7;
    const uint8_t* w_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    alignas(32) __shared__ uint8_t s_X[2][BM][128];
    alignas(32) __shared__ uint8_t s_W[2][128][128];
    __shared__ uint8_t s_sx[2][BM];
    __shared__ uint8_t s_sw[2][128];

    f32x4_t acc0[kMT], acc1[kMT];
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);
    int xm = tid >> 3;
    int xq = tid & 7;

    auto load_stage = [&](int stage, int k128) {
        #pragma unroll
        for (int xr = xm; xr < BM; xr += 64) {
            if (xr < m_len) {
                *reinterpret_cast<uint4*>(&s_X[stage][xr][xq * 16]) =
                    reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xr) * D + (int64_t)k128 * 128)[xq];
            } else {
                *reinterpret_cast<uint4*>(&s_X[stage][xr][xq * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < BM) {
            s_sx[stage][tid] = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }
        if (ld_wvalid) {
            int blk0 = k128 * 8 + ld_q * 2;
            float bs0 = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0]);
            float bs1 = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0 + 1]);
            float rmax = fmaxf(bs0, bs1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
            float inv_sw = ue8m0_inv_f32(sw);
            if (ld_q == 0) s_sw[stage][ld_r] = sw;

            uint4 w16b = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * half_D + (int64_t)blk0 * 8);
            uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b.x, bs0 * inv_sw);
            uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b.y, bs0 * inv_sw);
            uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b.z, bs1 * inv_sw);
            uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b.w, bs1 * inv_sw);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            if (ld_q == 0) s_sw[stage][ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    int c0 = k_grp * 32;
    int wr0 = w_n * 32 + row_local;
    int wr1 = wr0 + 16;

    for (int k128 = 0; k128 < K128; ++k128) {
        int cur = k128 & 1;
        int nxt = cur ^ 1;

        uint4 x_nxt[kMT / 2 > 0 ? kMT / 2 : 1];
        uint8_t sx_nxt = 127u;
        uint4 w16b_nxt = make_uint4(0, 0, 0, 0);
        float bs0_nxt = 0.0f, bs1_nxt = 0.0f;
        if (k128 + 1 < K128) {
            int kn = k128 + 1;
            int xi = 0;
            #pragma unroll
            for (int xr = xm; xr < BM; xr += 64) {
                x_nxt[xi++] = (xr < m_len)
                    ? reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xr) * D + (int64_t)kn * 128)[xq]
                    : make_uint4(0, 0, 0, 0);
            }
            if (tid < BM) {
                sx_nxt = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + kn] : 127u;
            }
            if (ld_wvalid) {
                int blk0 = kn * 8 + ld_q * 2;
                bs0_nxt = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0]);
                bs1_nxt = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0 + 1]);
                w16b_nxt = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * half_D + (int64_t)blk0 * 8);
            }
        }

        i32x8_t w_reg0 = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr0][c0]);
        i32x8_t w_reg1 = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr1][c0]);
        int sw0 = (int)s_sw[cur][wr0];
        int sw1 = (int)s_sw[cur][wr1];

        #pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            int m_base = (w_m * kMT + mt) * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                i32x8_t x_reg = *reinterpret_cast<const i32x8_t*>(&s_X[cur][m_idx][c0]);
                int sx = (int)s_sx[cur][m_idx];
                acc0[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg0, x_reg, acc0[mt], 0, 0, 0, sw0, 0, sx);
                acc1[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg1, x_reg, acc1[mt], 0, 0, 0, sw1, 0, sx);
            }
        }

        if (k128 + 1 < K128) {
            int xi = 0;
            #pragma unroll
            for (int xr = xm; xr < BM; xr += 64) {
                *reinterpret_cast<uint4*>(&s_X[nxt][xr][xq * 16]) = x_nxt[xi++];
            }
            if (tid < BM) s_sx[nxt][tid] = sx_nxt;
            if (ld_wvalid) {
                float rmax = fmaxf(bs0_nxt, bs1_nxt);
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
                uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
                float inv_sw = ue8m0_inv_f32(sw);
                if (ld_q == 0) s_sw[nxt][ld_r] = sw;
                uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b_nxt.x, bs0_nxt * inv_sw);
                uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b_nxt.y, bs0_nxt * inv_sw);
                uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b_nxt.z, bs1_nxt * inv_sw);
                uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b_nxt.w, bs1_nxt * inv_sw);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
            } else {
                if (ld_q == 0) s_sw[nxt][ld_r] = 127u;
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
        }
    }

    float gscale = w13_amax[expert] / w13_denom[0];
    int j0_a = ((w_row_base + w_n * 32) >> 1) + k_grp * 2;
    int j0_b = j0_a + 8;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        int m_idx = (w_m * kMT + mt) * 16 + row_local;
        if (m_idx < m_len) {
            float gamma = gammas[m_off + m_idx];
            auto emit_pair = [&](int j, float g_raw, float u_raw) {
                if (j < inter) {
                    float g = g_raw * gscale;
                    float u = u_raw * gscale;
                    float sig = 1.0f / (1.0f + expf(-g));
                    float gc = tanhf(g / gate_cap) * gate_cap;
                    float uc = tanhf(u / up_cap) * up_cap;
                    act_bf16[(int64_t)(m_off + m_idx) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
                }
            };
            emit_pair(j0_a, acc0[mt][0], acc0[mt][1]);
            emit_pair(j0_a + 1, acc0[mt][2], acc0[mt][3]);
            emit_pair(j0_b, acc1[mt][0], acc1[mt][1]);
            emit_pair(j0_b + 1, acc1[mt][2], acc1[mt][3]);
        }
    }
#endif
}

template <int BM>
__global__ void moe_nvfp4_w2_fp8_mfma_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sc,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
#if defined(__gfx950__)
    constexpr int kMT = BM / 32;
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 128;
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    int K128 = inter >> 7;
    const uint8_t* w_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s_exp = w2_scale + (int64_t)expert * D * scale_I;

    alignas(32) __shared__ uint8_t s_A[2][BM][128];
    alignas(32) __shared__ uint8_t s_W[2][128][128];
    __shared__ uint8_t s_sa[2][BM];
    __shared__ uint8_t s_sw[2][128];

    f32x4_t acc0[kMT], acc1[kMT];
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);
    int am = tid >> 3;
    int aq = tid & 7;

    auto load_stage = [&](int stage, int k128) {
        #pragma unroll
        for (int ar = am; ar < BM; ar += 64) {
            if (ar < m_len) {
                *reinterpret_cast<uint4*>(&s_A[stage][ar][aq * 16]) =
                    reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + ar) * inter + (int64_t)k128 * 128)[aq];
            } else {
                *reinterpret_cast<uint4*>(&s_A[stage][ar][aq * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < BM) {
            s_sa[stage][tid] = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }
        if (ld_dvalid) {
            int blk0 = k128 * 8 + ld_q * 2;
            float bs0 = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0]);
            float bs1 = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0 + 1]);
            float rmax = fmaxf(bs0, bs1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
            float inv_sw = ue8m0_inv_f32(sw);
            if (ld_q == 0) s_sw[stage][ld_r] = sw;

            uint4 w16b = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * half_I + (int64_t)blk0 * 8);
            uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b.x, bs0 * inv_sw);
            uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b.y, bs0 * inv_sw);
            uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b.z, bs1 * inv_sw);
            uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b.w, bs1 * inv_sw);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            if (ld_q == 0) s_sw[stage][ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    int c0 = k_grp * 32;
    int wr0 = w_n * 32 + row_local;
    int wr1 = wr0 + 16;

    for (int k128 = 0; k128 < K128; ++k128) {
        int cur = k128 & 1;
        int nxt = cur ^ 1;

        uint4 a_nxt[kMT / 2 > 0 ? kMT / 2 : 1];
        uint8_t sa_nxt = 127u;
        uint4 w16b_nxt = make_uint4(0, 0, 0, 0);
        float bs0_nxt = 0.0f, bs1_nxt = 0.0f;
        if (k128 + 1 < K128) {
            int kn = k128 + 1;
            int ai = 0;
            #pragma unroll
            for (int ar = am; ar < BM; ar += 64) {
                a_nxt[ai++] = (ar < m_len)
                    ? reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + ar) * inter + (int64_t)kn * 128)[aq]
                    : make_uint4(0, 0, 0, 0);
            }
            if (tid < BM) {
                sa_nxt = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + kn] : 127u;
            }
            if (ld_dvalid) {
                int blk0 = kn * 8 + ld_q * 2;
                bs0_nxt = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0]);
                bs1_nxt = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0 + 1]);
                w16b_nxt = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * half_I + (int64_t)blk0 * 8);
            }
        }

        i32x8_t w_reg0 = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr0][c0]);
        i32x8_t w_reg1 = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr1][c0]);
        int sw0 = (int)s_sw[cur][wr0];
        int sw1 = (int)s_sw[cur][wr1];

        #pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            int m_base = (w_m * kMT + mt) * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                i32x8_t a_reg = *reinterpret_cast<const i32x8_t*>(&s_A[cur][m_idx][c0]);
                int sa = (int)s_sa[cur][m_idx];
                acc0[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg0, a_reg, acc0[mt], 0, 0, 0, sw0, 0, sa);
                acc1[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg1, a_reg, acc1[mt], 0, 0, 0, sw1, 0, sa);
            }
        }

        if (k128 + 1 < K128) {
            int ai = 0;
            #pragma unroll
            for (int ar = am; ar < BM; ar += 64) {
                *reinterpret_cast<uint4*>(&s_A[nxt][ar][aq * 16]) = a_nxt[ai++];
            }
            if (tid < BM) s_sa[nxt][tid] = sa_nxt;
            if (ld_dvalid) {
                float rmax = fmaxf(bs0_nxt, bs1_nxt);
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
                uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
                float inv_sw = ue8m0_inv_f32(sw);
                if (ld_q == 0) s_sw[nxt][ld_r] = sw;
                uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b_nxt.x, bs0_nxt * inv_sw);
                uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b_nxt.y, bs0_nxt * inv_sw);
                uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b_nxt.z, bs1_nxt * inv_sw);
                uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b_nxt.w, bs1_nxt * inv_sw);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
            } else {
                if (ld_q == 0) s_sw[nxt][ld_r] = 127u;
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
        }
    }

    float gscale = w2_amax[expert] / w2_denom[0];
    int d_base0 = d_base_blk + w_n * 32 + k_grp * 4;
    int d_base1 = d_base0 + 16;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        int m_idx = (w_m * kMT + mt) * 16 + row_local;
        if (m_idx < m_len) {
            __hip_bfloat16* dst0 = y_exp_bf16 + (int64_t)(m_off + m_idx) * D + d_base0;
            __hip_bfloat16* dst1 = y_exp_bf16 + (int64_t)(m_off + m_idx) * D + d_base1;
            if (d_base0 + 3 < D) {
                *reinterpret_cast<uint2*>(dst0) = make_uint2(
                    f32x2_to_bf16x2_u32(acc0[mt][0] * gscale, acc0[mt][1] * gscale),
                    f32x2_to_bf16x2_u32(acc0[mt][2] * gscale, acc0[mt][3] * gscale));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (d_base0 + i < D) dst0[i] = __float2bfloat16(acc0[mt][i] * gscale);
                }
            }
            if (d_base1 + 3 < D) {
                *reinterpret_cast<uint2*>(dst1) = make_uint2(
                    f32x2_to_bf16x2_u32(acc1[mt][0] * gscale, acc1[mt][1] * gscale),
                    f32x2_to_bf16x2_u32(acc1[mt][2] * gscale, acc1[mt][3] * gscale));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (d_base1 + i < D) dst1[i] = __float2bfloat16(acc1[mt][i] * gscale);
                }
            }
        }
    }
#endif
}

__global__ void moe_mxfp8_w13_fp8_mfma_gfx950_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 128;
    int64_t scale_D = D >> 5;
    int K128 = D >> 7;
    const uint8_t* w_exp = w13_e4m3 + (int64_t)expert * (2 * inter) * D;
    const uint8_t* s_exp = w13_scale_ue8m0 + (int64_t)expert * (2 * inter) * scale_D;

    alignas(32) __shared__ uint8_t s_X[64][160];
    alignas(32) __shared__ uint8_t s_W[128][160];
    __shared__ uint8_t s_sx[64];
    __shared__ uint8_t s_sw[128];

    f32x4_t acc0[2], acc1[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);
    int xm = tid >> 3;
    int xq = tid & 7;

    for (int k128 = 0; k128 < K128; ++k128) {
        if (xm < m_len) {
            *reinterpret_cast<uint4*>(&s_X[xm][xq * 16]) =
                reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xm) * D + (int64_t)k128 * 128)[xq];
        } else {
            *reinterpret_cast<uint4*>(&s_X[xm][xq * 16]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            s_sx[tid] = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }

        if (ld_wvalid) {
            int blk = k128 * 4 + ld_q;
            uint8_t sb = s_exp[(int64_t)ld_wrow * scale_D + blk];
            int smax = (int)sb;
            smax = max(smax, __shfl_xor(smax, 1));
            smax = max(smax, __shfl_xor(smax, 2));
            if (ld_q == 0) s_sw[ld_r] = (uint8_t)smax;

            const uint4* wp = reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * D + (int64_t)blk * 32);
            if ((int)sb == smax) {
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = wp[0];
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = wp[1];
            } else {
                float ratio = ue8m0_to_f32(sb) * ue8m0_inv_f32((uint8_t)smax);
                auto rescale16 = [&](uint4 v) -> uint4 {
                    uint32_t in_w[4] = {v.x, v.y, v.z, v.w};
                    uint32_t out_w[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t w = in_w[i];
                        uint32_t r = 0;
                        r = __builtin_amdgcn_cvt_pk_fp8_f32(e4m3_to_f32(w & 0xFFu) * ratio, e4m3_to_f32((w >> 8) & 0xFFu) * ratio, r, false);
                        r = __builtin_amdgcn_cvt_pk_fp8_f32(e4m3_to_f32((w >> 16) & 0xFFu) * ratio, e4m3_to_f32((w >> 24) & 0xFFu) * ratio, r, true);
                        out_w[i] = r;
                    }
                    return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                };
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = rescale16(wp[0]);
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = rescale16(wp[1]);
            }
        } else {
            if (ld_q == 0) s_sw[ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 32;
        int wr0 = w_n * 32 + row_local;
        int wr1 = wr0 + 16;
        i32x8_t w_reg0 = *reinterpret_cast<const i32x8_t*>(&s_W[wr0][c0]);
        i32x8_t w_reg1 = *reinterpret_cast<const i32x8_t*>(&s_W[wr1][c0]);
        int sw0 = (int)s_sw[wr0];
        int sw1 = (int)s_sw[wr1];

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int m_base = (w_m * 2 + mt) * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                i32x8_t x_reg = *reinterpret_cast<const i32x8_t*>(&s_X[m_idx][c0]);
                int sx = (int)s_sx[m_idx];
                acc0[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg0, x_reg, acc0[mt], 0, 0, 0, sw0, 0, sx);
                acc1[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg1, x_reg, acc1[mt], 0, 0, 0, sw1, 0, sx);
            }
        }
        __syncthreads();
    }

    int j0_a = ((w_row_base + w_n * 32) >> 1) + k_grp * 2;
    int j0_b = j0_a + 8;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_idx = (w_m * 2 + mt) * 16 + row_local;
        if (m_idx < m_len) {
            float gamma = gammas[m_off + m_idx];
            auto emit_pair = [&](int j, float g, float u) {
                if (j < inter) {
                    float sig = 1.0f / (1.0f + expf(-g));
                    float gc = tanhf(g / gate_cap) * gate_cap;
                    float uc = tanhf(u / up_cap) * up_cap;
                    act_bf16[(int64_t)(m_off + m_idx) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
                }
            };
            emit_pair(j0_a, acc0[mt][0], acc0[mt][1]);
            emit_pair(j0_a + 1, acc0[mt][2], acc0[mt][3]);
            emit_pair(j0_b, acc1[mt][0], acc1[mt][1]);
            emit_pair(j0_b + 1, acc1[mt][2], acc1[mt][3]);
        }
    }
#endif
}

__global__ void moe_mxfp8_w2_fp8_mfma_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sc,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 128;
    int64_t scale_I = inter >> 5;
    int K128 = inter >> 7;
    const uint8_t* w_exp = w2_e4m3 + (int64_t)expert * D * inter;
    const uint8_t* s_exp = w2_scale_ue8m0 + (int64_t)expert * D * scale_I;

    alignas(32) __shared__ uint8_t s_A[64][160];
    alignas(32) __shared__ uint8_t s_W[128][160];
    __shared__ uint8_t s_sa[64];
    __shared__ uint8_t s_sw[128];

    f32x4_t acc0[2], acc1[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);
    int am = tid >> 3;
    int aq = tid & 7;

    for (int k128 = 0; k128 < K128; ++k128) {
        if (am < m_len) {
            *reinterpret_cast<uint4*>(&s_A[am][aq * 16]) =
                reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + am) * inter + (int64_t)k128 * 128)[aq];
        } else {
            *reinterpret_cast<uint4*>(&s_A[am][aq * 16]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            s_sa[tid] = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }

        if (ld_dvalid) {
            int blk = k128 * 4 + ld_q;
            uint8_t sb = s_exp[(int64_t)ld_drow * scale_I + blk];
            int smax = (int)sb;
            smax = max(smax, __shfl_xor(smax, 1));
            smax = max(smax, __shfl_xor(smax, 2));
            if (ld_q == 0) s_sw[ld_r] = (uint8_t)smax;

            const uint4* wp = reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * inter + (int64_t)blk * 32);
            if ((int)sb == smax) {
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = wp[0];
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = wp[1];
            } else {
                float ratio = ue8m0_to_f32(sb) * ue8m0_inv_f32((uint8_t)smax);
                auto rescale16 = [&](uint4 v) -> uint4 {
                    uint32_t in_w[4] = {v.x, v.y, v.z, v.w};
                    uint32_t out_w[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t w = in_w[i];
                        uint32_t r = 0;
                        r = __builtin_amdgcn_cvt_pk_fp8_f32(e4m3_to_f32(w & 0xFFu) * ratio, e4m3_to_f32((w >> 8) & 0xFFu) * ratio, r, false);
                        r = __builtin_amdgcn_cvt_pk_fp8_f32(e4m3_to_f32((w >> 16) & 0xFFu) * ratio, e4m3_to_f32((w >> 24) & 0xFFu) * ratio, r, true);
                        out_w[i] = r;
                    }
                    return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                };
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = rescale16(wp[0]);
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = rescale16(wp[1]);
            }
        } else {
            if (ld_q == 0) s_sw[ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 32;
        int wr0 = w_n * 32 + row_local;
        int wr1 = wr0 + 16;
        i32x8_t w_reg0 = *reinterpret_cast<const i32x8_t*>(&s_W[wr0][c0]);
        i32x8_t w_reg1 = *reinterpret_cast<const i32x8_t*>(&s_W[wr1][c0]);
        int sw0 = (int)s_sw[wr0];
        int sw1 = (int)s_sw[wr1];

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int m_base = (w_m * 2 + mt) * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                i32x8_t a_reg = *reinterpret_cast<const i32x8_t*>(&s_A[m_idx][c0]);
                int sa = (int)s_sa[m_idx];
                acc0[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg0, a_reg, acc0[mt], 0, 0, 0, sw0, 0, sa);
                acc1[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg1, a_reg, acc1[mt], 0, 0, 0, sw1, 0, sa);
            }
        }
        __syncthreads();
    }

    int d_base0 = d_base_blk + w_n * 32 + k_grp * 4;
    int d_base1 = d_base0 + 16;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_idx = (w_m * 2 + mt) * 16 + row_local;
        if (m_idx < m_len) {
            __hip_bfloat16* dst0 = y_exp_bf16 + (int64_t)(m_off + m_idx) * D + d_base0;
            __hip_bfloat16* dst1 = y_exp_bf16 + (int64_t)(m_off + m_idx) * D + d_base1;
            if (d_base0 + 3 < D) {
                *reinterpret_cast<uint2*>(dst0) = make_uint2(
                    f32x2_to_bf16x2_u32(acc0[mt][0], acc0[mt][1]),
                    f32x2_to_bf16x2_u32(acc0[mt][2], acc0[mt][3]));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (d_base0 + i < D) dst0[i] = __float2bfloat16(acc0[mt][i]);
                }
            }
            if (d_base1 + 3 < D) {
                *reinterpret_cast<uint2*>(dst1) = make_uint2(
                    f32x2_to_bf16x2_u32(acc1[mt][0], acc1[mt][1]),
                    f32x2_to_bf16x2_u32(acc1[mt][2], acc1[mt][3]));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (d_base1 + i < D) dst1[i] = __float2bfloat16(acc1[mt][i]);
                }
            }
        }
    }
#endif
}

void launch_moe_nvfp4_grouped_fp8_mfma(
    const uint8_t* x_fp8, const uint8_t* x_sc, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, uint8_t* act_fp8, uint8_t* act_sc, __hip_bfloat16* y_exp_bf16,
    int TK, int D, int inter, float gate_cap, float up_cap, hipStream_t stream,
    int m_tile)
{
    if (max_tiles <= 0) return;
    if (m_tile == 128) {
        hipLaunchKernelGGL((moe_nvfp4_w13_fp8_mfma_gfx950_kernel<128>), dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                           x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
        hipLaunchKernelGGL((moe_nvfp4_w2_fp8_mfma_gfx950_kernel<128>), dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                           act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, y_exp_bf16, D, inter);
    } else if (m_tile == 16) {
        hipLaunchKernelGGL(moe_nvfp4_w13_fp8_mfma16_gfx950_kernel, dim3((2 * inter + 63) / 64, max_tiles), dim3(256), 0, stream,
                           x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
        hipLaunchKernelGGL(moe_nvfp4_w2_fp8_mfma16_gfx950_kernel, dim3((D + 63) / 64, max_tiles), dim3(256), 0, stream,
                           act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, y_exp_bf16, D, inter);
    } else if (m_tile == 32) {
        hipLaunchKernelGGL((moe_nvfp4_w13_fp8_mfma_gfx950_kernel<32>), dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                           x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
        hipLaunchKernelGGL((moe_nvfp4_w2_fp8_mfma_gfx950_kernel<32>), dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                           act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, y_exp_bf16, D, inter);
    } else {
        hipLaunchKernelGGL((moe_nvfp4_w13_fp8_mfma_gfx950_kernel<64>), dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                           x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
        hipLaunchKernelGGL((moe_nvfp4_w2_fp8_mfma_gfx950_kernel<64>), dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                           act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, y_exp_bf16, D, inter);
    }
}

void launch_moe_mxfp8_grouped_fp8_mfma(
    const uint8_t* x_fp8, const uint8_t* x_sc, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    __hip_bfloat16* act_bf16, uint8_t* act_fp8, uint8_t* act_sc, __hip_bfloat16* y_exp_bf16,
    int TK, int D, int inter, float gate_cap, float up_cap, hipStream_t stream,
    int)
{
    if (max_tiles <= 0) return;
    hipLaunchKernelGGL(moe_mxfp8_w13_fp8_mfma_gfx950_kernel, dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                       x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_e4m3, w13_scale_ue8m0, act_bf16, D, inter, gate_cap, up_cap);
    launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
    hipLaunchKernelGGL(moe_mxfp8_w2_fp8_mfma_gfx950_kernel, dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                       act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_e4m3, w2_scale_ue8m0, y_exp_bf16, D, inter);
}

__global__ void moe_reduce_topk_bf16_kernel(
    const __hip_bfloat16* __restrict__ y_exp_bf16,
    const int32_t* __restrict__ inv_idx,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int K)
{
    int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int D8 = D >> 3;
    if (d8 >= D8 || t >= T) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const int32_t* inv_t = inv_idx + (int64_t)t * K;
    for (int k = 0; k < K; ++k) {
        int pos = inv_t[k];
        if (pos >= 0) {
            uint4 v = reinterpret_cast<const uint4*>(y_exp_bf16 + (int64_t)pos * D)[d8];
            float2 f0 = bf16x2_u32_to_f32x2(v.x);
            float2 f1 = bf16x2_u32_to_f32x2(v.y);
            float2 f2 = bf16x2_u32_to_f32x2(v.z);
            float2 f3 = bf16x2_u32_to_f32x2(v.w);
            s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
            s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
        }
    }
    reinterpret_cast<uint4*>(out + (int64_t)t * D)[d8] = make_uint4(
        f32x2_to_bf16x2_u32(s0, s1),
        f32x2_to_bf16x2_u32(s2, s3),
        f32x2_to_bf16x2_u32(s4, s5),
        f32x2_to_bf16x2_u32(s6, s7));
}

void launch_moe_reduce_topk_bf16(
    const __hip_bfloat16* y_exp_bf16, const int32_t* inv_idx,
    __hip_bfloat16* out, int T, int D, int K, hipStream_t stream)
{
    if (T <= 0 || D <= 0) return;
    int D8 = D >> 3;
    hipLaunchKernelGGL(moe_reduce_topk_bf16_kernel, dim3((D8 + 255) / 256, T), dim3(256), 0, stream,
                       y_exp_bf16, inv_idx, out, T, D, K);
}

__global__ void moe_nvfp4_w13_smallm_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int j = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (j >= inter) return;

    int expert = tile_expert[tile];
    int m_off_base = tile_m_off[tile];
    int m_len_tot = tile_m_len[tile];
    float gscale = w13_amax[expert] / w13_denom[0];

    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_g) * half_D);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_u) * half_D);
    const uint8_t* sg = w13_scale + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale + ((int64_t)expert * (2 * inter) + row_u) * scale_D;

    for (int m0 = 0; m0 < m_len_tot; m0 += 16) {
        int m_off = m_off_base + m0;
        int m_len = min(16, m_len_tot - m0);
        float acc_g[16];
        float acc_u[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc_g[m] = 0.0f;
            acc_u[m] = 0.0f;
        }

        for (int blk = lane; blk < scale_D; blk += warpSize) {
            float bsg = e4m3_to_f32(sg[blk]);
            float bsu = e4m3_to_f32(su[blk]);
            uint2 wgv = wg2[blk];
            uint2 wuv = wu2[blk];

            float2 gf0 = e2m1x2_from_u32<0>(wgv.x);
            float2 gf1 = e2m1x2_from_u32<1>(wgv.x);
            float2 gf2 = e2m1x2_from_u32<2>(wgv.x);
            float2 gf3 = e2m1x2_from_u32<3>(wgv.x);
            float2 gf4 = e2m1x2_from_u32<0>(wgv.y);
            float2 gf5 = e2m1x2_from_u32<1>(wgv.y);
            float2 gf6 = e2m1x2_from_u32<2>(wgv.y);
            float2 gf7 = e2m1x2_from_u32<3>(wgv.y);

            float2 uf0 = e2m1x2_from_u32<0>(wuv.x);
            float2 uf1 = e2m1x2_from_u32<1>(wuv.x);
            float2 uf2 = e2m1x2_from_u32<2>(wuv.x);
            float2 uf3 = e2m1x2_from_u32<3>(wuv.x);
            float2 uf4 = e2m1x2_from_u32<0>(wuv.y);
            float2 uf5 = e2m1x2_from_u32<1>(wuv.y);
            float2 uf6 = e2m1x2_from_u32<2>(wuv.y);
            float2 uf7 = e2m1x2_from_u32<3>(wuv.y);

            for (int m = 0; m < m_len; ++m) {
                const uint4* x8 = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D);
                uint4 xa = x8[blk * 2];
                uint4 xb = x8[blk * 2 + 1];
                float2 xf0 = bf16x2_u32_to_f32x2(xa.x);
                float2 xf1 = bf16x2_u32_to_f32x2(xa.y);
                float2 xf2 = bf16x2_u32_to_f32x2(xa.z);
                float2 xf3 = bf16x2_u32_to_f32x2(xa.w);
                float2 xf4 = bf16x2_u32_to_f32x2(xb.x);
                float2 xf5 = bf16x2_u32_to_f32x2(xb.y);
                float2 xf6 = bf16x2_u32_to_f32x2(xb.z);
                float2 xf7 = bf16x2_u32_to_f32x2(xb.w);

                float lg = fmaf(gf0.x, xf0.x, fmaf(gf0.y, xf0.y, fmaf(gf1.x, xf1.x, gf1.y * xf1.y)));
                lg = fmaf(gf2.x, xf2.x, fmaf(gf2.y, xf2.y, fmaf(gf3.x, xf3.x, fmaf(gf3.y, xf3.y, lg))));
                lg = fmaf(gf4.x, xf4.x, fmaf(gf4.y, xf4.y, fmaf(gf5.x, xf5.x, fmaf(gf5.y, xf5.y, lg))));
                lg = fmaf(gf6.x, xf6.x, fmaf(gf6.y, xf6.y, fmaf(gf7.x, xf7.x, fmaf(gf7.y, xf7.y, lg))));
                float lu = fmaf(uf0.x, xf0.x, fmaf(uf0.y, xf0.y, fmaf(uf1.x, xf1.x, uf1.y * xf1.y)));
                lu = fmaf(uf2.x, xf2.x, fmaf(uf2.y, xf2.y, fmaf(uf3.x, xf3.x, fmaf(uf3.y, xf3.y, lu))));
                lu = fmaf(uf4.x, xf4.x, fmaf(uf4.y, xf4.y, fmaf(uf5.x, xf5.x, fmaf(uf5.y, xf5.y, lu))));
                lu = fmaf(uf6.x, xf6.x, fmaf(uf6.y, xf6.y, fmaf(uf7.x, xf7.x, fmaf(uf7.y, xf7.y, lu))));

                acc_g[m] = fmaf(lg, bsg, acc_g[m]);
                acc_u[m] = fmaf(lu, bsu, acc_u[m]);
            }
        }

        for (int m = 0; m < m_len; ++m) {
            float g = warp_reduce_sum(acc_g[m]) * gscale;
            float u = warp_reduce_sum(acc_u[m]) * gscale;
            if (lane == 0) {
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + m) * inter + j] = __float2bfloat16((gc * sig * uc) * gammas[m_off + m]);
            }
        }
    }
}

__global__ void moe_nvfp4_w2_smallm_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    float* __restrict__ out_fp32,
    int D, int inter)
{
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int d = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (d >= D) return;

    int expert = tile_expert[tile];
    int m_off_base = tile_m_off[tile];
    int m_len_tot = tile_m_len[tile];
    float gscale = w2_amax[expert] / w2_denom[0];

    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    const uint2* w2r = reinterpret_cast<const uint2*>(w2_u8 + ((int64_t)expert * D + d) * half_I);
    const uint8_t* s2r = w2_scale + ((int64_t)expert * D + d) * scale_I;

    for (int m0 = 0; m0 < m_len_tot; m0 += 16) {
        int m_off = m_off_base + m0;
        int m_len = min(16, m_len_tot - m0);
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

        for (int blk = lane; blk < scale_I; blk += warpSize) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 wv = w2r[blk];
            float2 w0 = e2m1x2_from_u32<0>(wv.x);
            float2 w1 = e2m1x2_from_u32<1>(wv.x);
            float2 w2 = e2m1x2_from_u32<2>(wv.x);
            float2 w3 = e2m1x2_from_u32<3>(wv.x);
            float2 w4 = e2m1x2_from_u32<0>(wv.y);
            float2 w5 = e2m1x2_from_u32<1>(wv.y);
            float2 w6 = e2m1x2_from_u32<2>(wv.y);
            float2 w7 = e2m1x2_from_u32<3>(wv.y);

            for (int m = 0; m < m_len; ++m) {
                const uint4* a8 = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter);
                uint4 aa = a8[blk * 2];
                uint4 ab = a8[blk * 2 + 1];
                float2 af0 = bf16x2_u32_to_f32x2(aa.x);
                float2 af1 = bf16x2_u32_to_f32x2(aa.y);
                float2 af2 = bf16x2_u32_to_f32x2(aa.z);
                float2 af3 = bf16x2_u32_to_f32x2(aa.w);
                float2 af4 = bf16x2_u32_to_f32x2(ab.x);
                float2 af5 = bf16x2_u32_to_f32x2(ab.y);
                float2 af6 = bf16x2_u32_to_f32x2(ab.z);
                float2 af7 = bf16x2_u32_to_f32x2(ab.w);

                float loc = fmaf(w0.x, af0.x, fmaf(w0.y, af0.y, fmaf(w1.x, af1.x, w1.y * af1.y)));
                loc = fmaf(w2.x, af2.x, fmaf(w2.y, af2.y, fmaf(w3.x, af3.x, fmaf(w3.y, af3.y, loc))));
                loc = fmaf(w4.x, af4.x, fmaf(w4.y, af4.y, fmaf(w5.x, af5.x, fmaf(w5.y, af5.y, loc))));
                loc = fmaf(w6.x, af6.x, fmaf(w6.y, af6.y, fmaf(w7.x, af7.x, fmaf(w7.y, af7.y, loc))));
                acc[m] = fmaf(loc, bs, acc[m]);
            }
        }

        for (int m = 0; m < m_len; ++m) {
            float val = warp_reduce_sum(acc[m]) * gscale;
            if (lane == 0) {
                int tok = tok_idx[m_off + m];
                atomicAdd(&out_fp32[(int64_t)tok * D + d], val);
            }
        }
    }
}

__global__ void moe_mxfp8_w13_smallm_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int j = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (j >= inter) return;

    int expert = tile_expert[tile];
    int m_off_base = tile_m_off[tile];
    int m_len_tot = tile_m_len[tile];

    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t scale_D = D >> 5;
    const uint8_t* wg = w13_e4m3 + ((int64_t)expert * (2 * inter) + row_g) * D;
    const uint8_t* wu = w13_e4m3 + ((int64_t)expert * (2 * inter) + row_u) * D;
    const uint8_t* sg = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_u) * scale_D;

    int q_per_row = D >> 3;
    for (int m0 = 0; m0 < m_len_tot; m0 += 16) {
        int m_off = m_off_base + m0;
        int m_len = min(16, m_len_tot - m0);
        float acc_g[16];
        float acc_u[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc_g[m] = 0.0f;
            acc_u[m] = 0.0f;
        }

        for (int q = lane; q < q_per_row; q += warpSize) {
            int blk = q >> 2;
            float bsg = ue8m0_to_f32(sg[blk]);
            float bsu = ue8m0_to_f32(su[blk]);
            uint2 wgv = reinterpret_cast<const uint2*>(wg)[q];
            uint2 wuv = reinterpret_cast<const uint2*>(wu)[q];
            float g0 = e4m3_to_f32(wgv.x & 0xFFu) * bsg;
            float g1 = e4m3_to_f32((wgv.x >> 8) & 0xFFu) * bsg;
            float g2 = e4m3_to_f32((wgv.x >> 16) & 0xFFu) * bsg;
            float g3 = e4m3_to_f32((wgv.x >> 24) & 0xFFu) * bsg;
            float g4 = e4m3_to_f32(wgv.y & 0xFFu) * bsg;
            float g5 = e4m3_to_f32((wgv.y >> 8) & 0xFFu) * bsg;
            float g6 = e4m3_to_f32((wgv.y >> 16) & 0xFFu) * bsg;
            float g7 = e4m3_to_f32((wgv.y >> 24) & 0xFFu) * bsg;

            float u0 = e4m3_to_f32(wuv.x & 0xFFu) * bsu;
            float u1 = e4m3_to_f32((wuv.x >> 8) & 0xFFu) * bsu;
            float u2 = e4m3_to_f32((wuv.x >> 16) & 0xFFu) * bsu;
            float u3 = e4m3_to_f32((wuv.x >> 24) & 0xFFu) * bsu;
            float u4 = e4m3_to_f32(wuv.y & 0xFFu) * bsu;
            float u5 = e4m3_to_f32((wuv.y >> 8) & 0xFFu) * bsu;
            float u6 = e4m3_to_f32((wuv.y >> 16) & 0xFFu) * bsu;
            float u7 = e4m3_to_f32((wuv.y >> 24) & 0xFFu) * bsu;

            for (int m = 0; m < m_len; ++m) {
                uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D)[q];
                float2 x0 = bf16x2_u32_to_f32x2(xv.x);
                float2 x1 = bf16x2_u32_to_f32x2(xv.y);
                float2 x2 = bf16x2_u32_to_f32x2(xv.z);
                float2 x3 = bf16x2_u32_to_f32x2(xv.w);
                acc_g[m] = fmaf(g0, x0.x, fmaf(g1, x0.y, fmaf(g2, x1.x, fmaf(g3, x1.y, acc_g[m]))));
                acc_g[m] = fmaf(g4, x2.x, fmaf(g5, x2.y, fmaf(g6, x3.x, fmaf(g7, x3.y, acc_g[m]))));
                acc_u[m] = fmaf(u0, x0.x, fmaf(u1, x0.y, fmaf(u2, x1.x, fmaf(u3, x1.y, acc_u[m]))));
                acc_u[m] = fmaf(u4, x2.x, fmaf(u5, x2.y, fmaf(u6, x3.x, fmaf(u7, x3.y, acc_u[m]))));
            }
        }

        for (int m = 0; m < m_len; ++m) {
            float g = warp_reduce_sum(acc_g[m]);
            float u = warp_reduce_sum(acc_u[m]);
            if (lane == 0) {
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + m) * inter + j] = __float2bfloat16((gc * sig * uc) * gammas[m_off + m]);
            }
        }
    }
}

__global__ void moe_mxfp8_w2_smallm_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    float* __restrict__ out_fp32,
    int D, int inter)
{
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int d = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (d >= D) return;

    int expert = tile_expert[tile];
    int m_off_base = tile_m_off[tile];
    int m_len_tot = tile_m_len[tile];
    int64_t scale_I = inter >> 5;
    const uint8_t* w2r = w2_e4m3 + ((int64_t)expert * D + d) * inter;
    const uint8_t* s2r = w2_scale_ue8m0 + ((int64_t)expert * D + d) * scale_I;

    int q_per_row = inter >> 3;
    for (int m0 = 0; m0 < m_len_tot; m0 += 16) {
        int m_off = m_off_base + m0;
        int m_len = min(16, m_len_tot - m0);
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

        for (int q = lane; q < q_per_row; q += warpSize) {
            int blk = q >> 2;
            float bs = ue8m0_to_f32(s2r[blk]);
            uint2 wv = reinterpret_cast<const uint2*>(w2r)[q];
            float w0 = e4m3_to_f32(wv.x & 0xFFu) * bs;
            float w1 = e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs;
            float w2 = e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs;
            float w3 = e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs;
            float w4 = e4m3_to_f32(wv.y & 0xFFu) * bs;
            float w5 = e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs;
            float w6 = e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs;
            float w7 = e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs;

            for (int m = 0; m < m_len; ++m) {
                uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter)[q];
                float2 a0 = bf16x2_u32_to_f32x2(av.x);
                float2 a1 = bf16x2_u32_to_f32x2(av.y);
                float2 a2 = bf16x2_u32_to_f32x2(av.z);
                float2 a3 = bf16x2_u32_to_f32x2(av.w);
                acc[m] = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a1.x, fmaf(w3, a1.y, acc[m]))));
                acc[m] = fmaf(w4, a2.x, fmaf(w5, a2.y, fmaf(w6, a3.x, fmaf(w7, a3.y, acc[m]))));
            }
        }

        for (int m = 0; m < m_len; ++m) {
            float val = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                int tok = tok_idx[m_off + m];
                atomicAdd(&out_fp32[(int64_t)tok * D + d], val);
            }
        }
    }
}

__global__ void moe_nvfp4_w13_mfma16_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 64;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    const uint8_t* w_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    alignas(16) __shared__ short s_X[16][72];
    alignas(16) __shared__ short s_W[64][72];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);

    for (int blk0 = 0; blk0 < scale_D; blk0 += 4) {
        int n_blks = min(4, (int)scale_D - blk0);
        int k_vec8 = n_blks * 2;
        for (int idx = tid; idx < m_len * k_vec8; idx += 256) {
            int m = idx / k_vec8;
            int c8 = idx - m * k_vec8;
            uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D + blk0 * 16)[c8];
            *reinterpret_cast<uint4*>(&s_X[m][c8 * 8]) = xv;
        }

        if (ld_wvalid && ld_q < n_blks) {
            int blk = blk0 + ld_q;
            float bs = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk]);
            uint2 w8b = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_wrow * half_D + blk * 8);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 0]) = nvfp4_8_to_bf16x8_u4(w8b.x, bs);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 8]) = nvfp4_8_to_bf16x8_u4(w8b.y, bs);
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int wr_s = wid * 16 + row_local;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks * 2 < n_blks) {
                int c0 = ks * 32 + k_grp * 8;
                bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wr_s][c0]);
                bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row_local < m_len) {
                    x_reg = *reinterpret_cast<const bf16x8_t*>(&s_X[row_local][c0]);
                }
                acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, x_reg, acc, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (row_local < m_len) {
        float gscale = w13_amax[expert] / w13_denom[0];
        float gamma = gammas[m_off + row_local];
        int j0 = ((w_row_base + wid * 16) >> 1) + k_grp * 2;
        if (j0 < inter) {
            float g = acc[0] * gscale;
            float u = acc[1] * gscale;
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            act_bf16[(int64_t)(m_off + row_local) * inter + j0] = __float2bfloat16((gc * sig * uc) * gamma);
        }
        if (j0 + 1 < inter) {
            float g = acc[2] * gscale;
            float u = acc[3] * gscale;
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            act_bf16[(int64_t)(m_off + row_local) * inter + j0 + 1] = __float2bfloat16((gc * sig * uc) * gamma);
        }
    }
#endif
}

__global__ void moe_nvfp4_w2_mfma16_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    float* __restrict__ out_fp32,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 64;
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    const uint8_t* w_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s_exp = w2_scale + (int64_t)expert * D * scale_I;

    alignas(16) __shared__ short s_A[16][72];
    alignas(16) __shared__ short s_W[64][72];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);

    for (int blk0 = 0; blk0 < scale_I; blk0 += 4) {
        int n_blks = min(4, (int)scale_I - blk0);
        int k_vec8 = n_blks * 2;
        for (int idx = tid; idx < m_len * k_vec8; idx += 256) {
            int m = idx / k_vec8;
            int c8 = idx - m * k_vec8;
            uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter + blk0 * 16)[c8];
            *reinterpret_cast<uint4*>(&s_A[m][c8 * 8]) = av;
        }

        if (ld_dvalid && ld_q < n_blks) {
            int blk = blk0 + ld_q;
            float bs = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk]);
            uint2 w8b = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_drow * half_I + blk * 8);
            float2 f0 = e2m1x2_from_u32<0>(w8b.x);
            float2 f1 = e2m1x2_from_u32<1>(w8b.x);
            float2 f2 = e2m1x2_from_u32<2>(w8b.x);
            float2 f3 = e2m1x2_from_u32<3>(w8b.x);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 0]) = make_uint4(
                f32x2_to_bf16x2_u32(f0.x * bs, f0.y * bs),
                f32x2_to_bf16x2_u32(f1.x * bs, f1.y * bs),
                f32x2_to_bf16x2_u32(f2.x * bs, f2.y * bs),
                f32x2_to_bf16x2_u32(f3.x * bs, f3.y * bs));
            float2 f4 = e2m1x2_from_u32<0>(w8b.y);
            float2 f5 = e2m1x2_from_u32<1>(w8b.y);
            float2 f6 = e2m1x2_from_u32<2>(w8b.y);
            float2 f7 = e2m1x2_from_u32<3>(w8b.y);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 8]) = make_uint4(
                f32x2_to_bf16x2_u32(f4.x * bs, f4.y * bs),
                f32x2_to_bf16x2_u32(f5.x * bs, f5.y * bs),
                f32x2_to_bf16x2_u32(f6.x * bs, f6.y * bs),
                f32x2_to_bf16x2_u32(f7.x * bs, f7.y * bs));
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int wr_s = wid * 16 + row_local;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks * 2 < n_blks) {
                int c0 = ks * 32 + k_grp * 8;
                bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wr_s][c0]);
                bf16x8_t a_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row_local < m_len) {
                    a_reg = *reinterpret_cast<const bf16x8_t*>(&s_A[row_local][c0]);
                }
                acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, a_reg, acc, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (row_local < m_len) {
        float gscale = w2_amax[expert] / w2_denom[0];
        int d_base = d_base_blk + wid * 16 + k_grp * 4;
        int tok = tok_idx[m_off + row_local];
        float* dst = out_fp32 + (int64_t)tok * D + d_base;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (d_base + i < D) atomicAdd(dst + i, acc[i] * gscale);
        }
    }
#endif
}

void launch_moe_nvfp4_grouped_smallm(
    const __hip_bfloat16* x_gathered, const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, float* out_fp32, int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    if (has_gfx950()) {
        hipLaunchKernelGGL(moe_nvfp4_w13_mfma16_gfx950_kernel, dim3((2 * inter + 63) / 64, max_tiles), dim3(256), 0, stream,
                           x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        hipLaunchKernelGGL(moe_nvfp4_w2_mfma16_gfx950_kernel, dim3((D + 63) / 64, max_tiles), dim3(256), 0, stream,
                           act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, out_fp32, D, inter);
        return;
    }
    int nwarps = has_wave64() ? 4 : 8;
    hipLaunchKernelGGL(moe_nvfp4_w13_smallm_kernel, dim3((inter + nwarps - 1) / nwarps, max_tiles), dim3(256), 0, stream,
                       x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_nvfp4_w2_smallm_kernel, dim3((D + nwarps - 1) / nwarps, max_tiles), dim3(256), 0, stream,
                       act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_u8, w2_scale_e4m3, w2_amax, w2_denom, out_fp32, D, inter);
}

__global__ void moe_mxfp8_w13_mfma16_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 64;
    int64_t scale_D = D >> 5;
    const uint8_t* w_exp = w13_e4m3 + (int64_t)expert * (2 * inter) * D;
    const uint8_t* s_exp = w13_scale_ue8m0 + (int64_t)expert * (2 * inter) * scale_D;

    alignas(16) __shared__ short s_X[16][40];
    alignas(16) __shared__ short s_W[64][40];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);

    for (int blk = 0; blk < scale_D; ++blk) {
        if (tid < m_len * 4) {
            int m = tid >> 2;
            int c8 = tid & 3;
            uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D + blk * 32)[c8];
            *reinterpret_cast<uint4*>(&s_X[m][c8 * 8]) = xv;
        }
        if (ld_wvalid) {
            float bs = ue8m0_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk]);
            uint2 wv = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_wrow * D + blk * 32 + ld_q * 8);
            uint4 bf8 = make_uint4(
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = bf8;
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 8;
        bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wid * 16 + row_local][c0]);
        bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (row_local < m_len) {
            x_reg = *reinterpret_cast<const bf16x8_t*>(&s_X[row_local][c0]);
        }
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, x_reg, acc, 0, 0, 0);
        __syncthreads();
    }

    if (row_local < m_len) {
        float gamma = gammas[m_off + row_local];
        int j0 = ((w_row_base + wid * 16) >> 1) + k_grp * 2;
        if (j0 < inter) {
            float g = acc[0];
            float u = acc[1];
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            act_bf16[(int64_t)(m_off + row_local) * inter + j0] = __float2bfloat16((gc * sig * uc) * gamma);
        }
        if (j0 + 1 < inter) {
            float g = acc[2];
            float u = acc[3];
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            act_bf16[(int64_t)(m_off + row_local) * inter + j0 + 1] = __float2bfloat16((gc * sig * uc) * gamma);
        }
    }
#endif
}

__global__ void moe_mxfp8_w2_mfma16_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    float* __restrict__ out_fp32,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 64;
    int64_t scale_I = inter >> 5;
    const uint8_t* w_exp = w2_e4m3 + (int64_t)expert * D * inter;
    const uint8_t* s_exp = w2_scale_ue8m0 + (int64_t)expert * D * scale_I;

    alignas(16) __shared__ short s_A[16][40];
    alignas(16) __shared__ short s_W[64][40];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);

    for (int blk = 0; blk < scale_I; ++blk) {
        if (tid < m_len * 4) {
            int m = tid >> 2;
            int c8 = tid & 3;
            uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter + blk * 32)[c8];
            *reinterpret_cast<uint4*>(&s_A[m][c8 * 8]) = av;
        }
        if (ld_dvalid) {
            float bs = ue8m0_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk]);
            uint2 wv = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_drow * inter + blk * 32 + ld_q * 8);
            uint4 bf8 = make_uint4(
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = bf8;
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 8;
        bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wid * 16 + row_local][c0]);
        bf16x8_t a_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (row_local < m_len) {
            a_reg = *reinterpret_cast<const bf16x8_t*>(&s_A[row_local][c0]);
        }
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, a_reg, acc, 0, 0, 0);
        __syncthreads();
    }

    if (row_local < m_len) {
        int d_base = d_base_blk + wid * 16 + k_grp * 4;
        int tok = tok_idx[m_off + row_local];
        float* dst = out_fp32 + (int64_t)tok * D + d_base;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (d_base + i < D) atomicAdd(dst + i, acc[i]);
        }
    }
#endif
}

void launch_moe_mxfp8_grouped_smallm(
    const __hip_bfloat16* x_gathered, const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    __hip_bfloat16* act_bf16, float* out_fp32, int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    if (has_gfx950()) {
        hipLaunchKernelGGL(moe_mxfp8_w13_mfma16_gfx950_kernel, dim3((2 * inter + 63) / 64, max_tiles), dim3(256), 0, stream,
                           x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_e4m3, w13_scale_ue8m0, act_bf16, D, inter, gate_cap, up_cap);
        hipLaunchKernelGGL(moe_mxfp8_w2_mfma16_gfx950_kernel, dim3((D + 63) / 64, max_tiles), dim3(256), 0, stream,
                           act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_e4m3, w2_scale_ue8m0, out_fp32, D, inter);
        return;
    }
    int nwarps = has_wave64() ? 4 : 8;
    hipLaunchKernelGGL(moe_mxfp8_w13_smallm_kernel, dim3((inter + nwarps - 1) / nwarps, max_tiles), dim3(256), 0, stream,
                       x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_e4m3, w13_scale_ue8m0, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_mxfp8_w2_smallm_kernel, dim3((D + nwarps - 1) / nwarps, max_tiles), dim3(256), 0, stream,
                       act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_e4m3, w2_scale_ue8m0, out_fp32, D, inter);
}

void launch_dequant_nvfp4_matrix(
    const uint8_t* w_u8, const uint8_t* scale_e4m3,
    const float* amax_ptr, const float* denom_ptr, int expert,
    __hip_bfloat16* out_bf16, int N, int K, hipStream_t stream)
{
    if ((K & 15) == 0) {
        int64_t total_blks = (int64_t)N * (K >> 4);
        hipLaunchKernelGGL(dequant_nvfp4_matrix_vec16_kernel, dim3((unsigned)((total_blks + 255) / 256)), dim3(256), 0, stream,
                           w_u8, scale_e4m3, amax_ptr, denom_ptr, expert, out_bf16, N, K);
        return;
    }
    int64_t total_pairs = (int64_t)N * (K >> 1);
    hipLaunchKernelGGL(dequant_nvfp4_matrix_kernel, dim3((unsigned)((total_pairs + 255) / 256)), dim3(256), 0, stream,
                       w_u8, scale_e4m3, amax_ptr, denom_ptr, expert, out_bf16, N, K);
}

__global__ void dequant_mxfp8_matrix_kernel(
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ scale_ue8m0,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t scale_K = K >> 5;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int row = (int)(idx / K);
    int col = (int)(idx - (int64_t)row * K);
    int blk = col >> 5;
    float bs = ue8m0_to_f32(scale_ue8m0[((int64_t)expert * N + row) * scale_K + blk]);
    float v = e4m3_to_f32(w_e4m3[((int64_t)expert * N + row) * K + col]);
    out_bf16[idx] = __float2bfloat16(v * bs);
}

__global__ void dequant_mxfp8_matrix_vec8_kernel(
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ scale_ue8m0,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t k8 = K >> 3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * k8;
    if (idx >= total) return;
    int64_t blk = idx >> 2;
    float bs = ue8m0_to_f32(scale_ue8m0[(int64_t)expert * (total >> 2) + blk]);
    uint2 wv = reinterpret_cast<const uint2*>(w_e4m3 + (int64_t)expert * N * K)[idx];
    reinterpret_cast<uint4*>(out_bf16)[idx] = make_uint4(
        f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
        f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
        f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
        f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
}

void launch_dequant_mxfp8_matrix(
    const uint8_t* w_e4m3, const uint8_t* scale_ue8m0, int expert,
    __hip_bfloat16* out_bf16, int N, int K, hipStream_t stream)
{
    if ((K & 31) == 0) {
        int64_t total = (int64_t)N * (K >> 3);
        hipLaunchKernelGGL(dequant_mxfp8_matrix_vec8_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, stream,
                           w_e4m3, scale_ue8m0, expert, out_bf16, N, K);
        return;
    }
    int64_t total = (int64_t)N * K;
    hipLaunchKernelGGL(dequant_mxfp8_matrix_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, stream,
                       w_e4m3, scale_ue8m0, expert, out_bf16, N, K);
}

__global__ void gather_bf16_kernel(
    const __hip_bfloat16* __restrict__ src, const int32_t* __restrict__ idx,
    __hip_bfloat16* __restrict__ dst, int M, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || d >= D) return;
    dst[(int64_t)m * D + d] = src[(int64_t)idx[m] * D + d];
}

__global__ void gather_bf16_vec8_kernel(
    const __hip_bfloat16* __restrict__ src, const int32_t* __restrict__ idx,
    __hip_bfloat16* __restrict__ dst, int M, int D8)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || i >= D8) return;
    reinterpret_cast<uint4*>(dst)[(int64_t)m * D8 + i] =
        reinterpret_cast<const uint4*>(src)[(int64_t)idx[m] * D8 + i];
}

void launch_gather_bf16(
    const __hip_bfloat16* src, const int32_t* idx, __hip_bfloat16* dst,
    int M, int D, hipStream_t stream)
{
    if ((D & 7) == 0) {
        int D8 = D >> 3;
        hipLaunchKernelGGL(gather_bf16_vec8_kernel, dim3((D8 + 255) / 256, M), dim3(256), 0, stream, src, idx, dst, M, D8);
        return;
    }
    hipLaunchKernelGGL(gather_bf16_kernel, dim3((D + 255) / 256, M), dim3(256), 0, stream, src, idx, dst, M, D);
}

__global__ void swiglu_softcap_bf16_kernel(
    const __hip_bfloat16* __restrict__ gate_up, const float* __restrict__ gammas,
    __hip_bfloat16* __restrict__ act_out, int M, int inter, float gate_cap, float up_cap)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || j >= inter) return;
    float g = __bfloat162float(gate_up[(int64_t)m * (2 * inter) + 2 * j]);
    float u = __bfloat162float(gate_up[(int64_t)m * (2 * inter) + 2 * j + 1]);
    float sig = 1.0f / (1.0f + expf(-g));
    float gc = tanhf(g / gate_cap) * gate_cap;
    float uc = tanhf(u / up_cap) * up_cap;
    act_out[(int64_t)m * inter + j] = __float2bfloat16((gc * sig * uc) * gammas[m]);
}

void launch_swiglu_softcap_bf16(
    const __hip_bfloat16* gate_up, const float* gammas, __hip_bfloat16* act_out,
    int M, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    hipLaunchKernelGGL(swiglu_softcap_bf16_kernel, dim3((inter + 255) / 256, M), dim3(256), 0, stream,
                       gate_up, gammas, act_out, M, inter, gate_cap, up_cap);
}

__global__ void scatter_add_bf16_to_fp32_kernel(
    const __hip_bfloat16* __restrict__ src, const int32_t* __restrict__ idx,
    float* __restrict__ dst_fp32, int M, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || d >= D) return;
    atomicAdd(dst_fp32 + (int64_t)idx[m] * D + d, __bfloat162float(src[(int64_t)m * D + d]));
}

void launch_scatter_add_bf16_to_fp32(
    const __hip_bfloat16* src, const int32_t* idx, float* dst_fp32,
    int M, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(scatter_add_bf16_to_fp32_kernel, dim3((D + 255) / 256, M), dim3(256), 0, stream,
                       src, idx, dst_fp32, M, D);
}

__global__ void fp32_to_bf16_kernel(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}

__global__ void fp32_to_bf16_vec4_kernel(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, int N4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        reinterpret_cast<uint2*>(dst)[i] = make_uint2(
            f32x2_to_bf16x2_u32(v.x, v.y),
            f32x2_to_bf16x2_u32(v.z, v.w));
    }
}

void launch_fp32_to_bf16(const float* src, __hip_bfloat16* dst, int N, hipStream_t stream) {
    if ((N & 3) == 0) {
        int N4 = N >> 2;
        hipLaunchKernelGGL(fp32_to_bf16_vec4_kernel, dim3((N4 + 255) / 256), dim3(256), 0, stream, src, dst, N4);
        return;
    }
    hipLaunchKernelGGL(fp32_to_bf16_kernel, dim3((N + 255) / 256), dim3(256), 0, stream, src, dst, N);
}

__global__ void softcap_inplace_kernel(float* __restrict__ logits, int total, float softcap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        logits[i] = tanhf(logits[i] / softcap) * softcap;
    }
}

void launch_softcap_inplace(float* logits, int M, int vocab_size, float softcap, hipStream_t stream) {
    if (softcap <= 0.0f) return;
    int total = M * vocab_size;
    hipLaunchKernelGGL(softcap_inplace_kernel, dim3((total + 255) / 256), dim3(256), 0, stream, logits, total, softcap);
}

__global__ void batched_argmax_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ out_tokens, int M, int vocab_size)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (int64_t)m * vocab_size;
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = blockDim.x / warpSize;

    float best_v = -3.402823466e38f;
    int32_t best_i = 0;

    uintptr_t row_addr = reinterpret_cast<uintptr_t>(row);
    if ((row_addr & 15u) == 0u) {
        int v4 = vocab_size >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = threadIdx.x; i < v4; i += blockDim.x) {
            float4 v = row4[i];
            int base = i << 2;
            if (v.x > best_v) { best_v = v.x; best_i = base; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
            if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
            if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
        }
        for (int i = (v4 << 2) + threadIdx.x; i < vocab_size; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else if ((row_addr & 7u) == 0u) {
        int v2 = vocab_size >> 1;
        const float2* row2 = reinterpret_cast<const float2*>(row);
        for (int i = threadIdx.x; i < v2; i += blockDim.x) {
            float2 v = row2[i];
            int base = i << 1;
            if (v.x > best_v) { best_v = v.x; best_i = base; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
        }
        for (int i = (v2 << 1) + threadIdx.x; i < vocab_size; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        float ov = __shfl_down(best_v, off);
        int32_t oi = __shfl_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        best_v = (lane < nwarps) ? s_val[lane] : -3.402823466e38f;
        best_i = (lane < nwarps) ? s_idx[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off);
            int32_t oi = __shfl_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_tokens[m] = best_i;
    }
}

void launch_softcap_argmax(float* logits, int32_t* out_token, int vocab_size, float, hipStream_t stream) {
    hipLaunchKernelGGL(batched_argmax_kernel, dim3(1), dim3(1024), 0, stream, logits, out_token, 1, vocab_size);
}

void launch_batched_argmax(const float* logits, int32_t* out_tokens, int M, int vocab_size, hipStream_t stream) {
    hipLaunchKernelGGL(batched_argmax_kernel, dim3(M), dim3(1024), 0, stream, logits, out_tokens, M, vocab_size);
}

__device__ __forceinline__ float lookup_dry_penalty(
    int32_t global_tok,
    const SparseDryEntry* __restrict__ entries,
    int32_t begin, int32_t end)
{
    int32_t lo = begin, hi = end;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t t = entries[mid].token_id;
        if (t == global_tok) return entries[mid].penalty;
        if (t < global_tok) lo = mid + 1;
        else hi = mid;
    }
    return 0.0f;
}

__global__ void sampled_verify_extract_kernel(
    const float* __restrict__ logits,
    SampledRowSummary* __restrict__ out_summaries,
    SampledCand* __restrict__ out_cands,
    int M, int row_base, int vocab_local, int vocab_offset, int vocab_full,
    float softcap, SampledVerifyExtractArgs args,
    const SparseDryEntry* __restrict__ dry_entries,
    const int32_t* __restrict__ dry_offsets)
{
    int m = blockIdx.x;
    int gm = row_base + m;
    if (m >= M || gm >= kSampledVerifyMaxRows) return;
    SampledCand* row_cands = out_cands + (int64_t)gm * kSampledVerifyMaxCand;
    if (vocab_local <= 0) {
        if (threadIdx.x == 0) {
            out_summaries[gm] = {-1e38f, 0.0f, 0.0f, 0};
        }
        return;
    }

    __shared__ int32_t sm_dry_tok[kMaxGpuDryPerRow];
    __shared__ float sm_dry_pen[kMaxGpuDryPerRow];
    __shared__ int sm_dry_n;
    __shared__ int sm_dry_min;
    __shared__ int sm_dry_max;
    __shared__ int sm_row_has_dry;
    if (threadIdx.x == 0) {
        int n_local = 0;
        int dmin = vocab_local;
        int dmax = -1;
        int row_has_dry = 0;
        if (dry_entries != nullptr && dry_offsets != nullptr) {
            int d_beg = dry_offsets[gm];
            int d_end = dry_offsets[gm + 1];
            if (d_end > d_beg) row_has_dry = 1;
            for (int k = d_beg; k < d_end && n_local < kMaxGpuDryPerRow; ++k) {
                int loc = dry_entries[k].token_id - vocab_offset;
                if (loc >= 0 && loc < vocab_local) {
                    sm_dry_tok[n_local] = loc;
                    sm_dry_pen[n_local] = dry_entries[k].penalty;
                    if (loc < dmin) dmin = loc;
                    if (loc > dmax) dmax = loc;
                    ++n_local;
                }
            }
        }
        sm_dry_n = n_local;
        sm_dry_min = dmin;
        sm_dry_max = dmax;
        sm_row_has_dry = row_has_dry;
    }
    __syncthreads();

    const int n_dry = sm_dry_n;
    const int dry_min = sm_dry_min;
    const int dry_max = sm_dry_max;
    const bool row_has_dry = (sm_row_has_dry != 0);
    const float* row = logits + (int64_t)m * vocab_local;
    const float inv_temp = args.inv_temps[gm];
    const float top_p = args.top_ps[gm];
    const int32_t top_k = args.top_ks[gm];
    const int32_t bias_tok = args.bias_toks[gm];
    const float bias_val = args.bias_vals[gm];
    const int local_bias_idx =
        (bias_val != 0.0f && bias_tok >= vocab_offset && bias_tok < vocab_offset + vocab_local)
            ? (bias_tok - vocab_offset)
            : -1;
    const bool apply_softcap = (softcap > 0.0f) && (inv_temp > 0.0f || bias_val != 0.0f || row_has_dry);
    const float inv_cap = apply_softcap ? (1.0f / softcap) : 0.0f;

    auto eval_logit = [&](int local_i) -> float {
        float v = row[local_i];
        if (apply_softcap) v = tanhf(v * inv_cap) * softcap;
        if (local_i == local_bias_idx) v += bias_val;
        if (n_dry > 0 && local_i >= dry_min && local_i <= dry_max) {
            for (int dk = 0; dk < n_dry; ++dk) {
                if (sm_dry_tok[dk] == local_i) {
                    v -= sm_dry_pen[dk];
                    break;
                }
            }
        }
        return v;
    };

    __shared__ float s_val[1024];
    __shared__ int32_t s_idx[1024];
    __shared__ int32_t s_count;
    __shared__ int32_t s_hist[12];
    __shared__ SampledCand s_cands[kSampledVerifyMaxCand];

    float best_v = -3.402823466e38f;
    int32_t best_i = 0;
    if (local_bias_idx < 0 && n_dry == 0) {
        for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
            float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
            float v = eval_logit(i);
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    if (threadIdx.x < 12) s_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float ov = s_val[threadIdx.x + stride];
            int32_t oi = s_idx[threadIdx.x + stride];
            if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (local_bias_idx < 0 && n_dry == 0 && apply_softcap) {
            s_val[0] = tanhf(s_val[0] * inv_cap) * softcap;
        }
        s_count = 0;
    }
    __syncthreads();

    const float local_max = s_val[0];
    const int32_t argmax_tok = s_idx[0] + vocab_offset;
    if (inv_temp <= 0.0f) {
        if (threadIdx.x == 0) {
            row_cands[0].weight = 1.0f;
            row_cands[0].id = argmax_tok;
            out_summaries[gm] = {local_max, 1.0f, 0.0f, 1};
        }
        return;
    }

    const bool has_filter = (top_p < 1.0f) || (top_k > 0);
    const float retry_taus[12] = {1e-5f, 5e-5f, 2e-4f, 5e-4f, 1e-3f, 2.5e-3f, 5e-3f, 1e-2f, 2.5e-2f, 5e-2f, 0.15f, 0.4f};
    float tau = (top_k > 0) ? 1e-8f : ((top_p < 1.0f) ? 1e-5f : ((vocab_full > 1024) ? 1e-9f : 0.0f));
    int hb[12] = {};
    float thread_sum = 0.0f;
    for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
        float v = eval_logit(i);
        float w = expf((v - local_max) * inv_temp);
        thread_sum += w;
        if (w > tau) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < kSampledVerifyMaxCand) {
                s_cands[pos].weight = w;
                s_cands[pos].id = vocab_offset + i;
            }
            if (has_filter) {
                #pragma unroll
                for (int r = 0; r < 12; ++r) {
                    if (w > retry_taus[r]) ++hb[r];
                }
            }
        }
    }
    if (has_filter) {
        #pragma unroll
        for (int r = 0; r < 12; ++r) {
            if (hb[r]) atomicAdd(&s_hist[r], hb[r]);
        }
    }
    float local_sum = block_reduce_sum(thread_sum);
    int total_cands = s_count;

    if (total_cands > kSampledVerifyMaxCand && has_filter) {
        float chosen_tau = -1.0f;
        for (int r = 0; r < 12; ++r) {
            if (retry_taus[r] > tau && s_hist[r] <= kSampledVerifyMaxCand) {
                chosen_tau = retry_taus[r];
                break;
            }
        }
        if (chosen_tau > 0.0f) {
            tau = chosen_tau;
            __syncthreads();
            if (threadIdx.x == 0) s_count = 0;
            __syncthreads();
            float v_thresh = local_max + logf(tau) / inv_temp - 1e-4f;
            float raw_thresh = -3.402823466e38f;
            if (apply_softcap && local_bias_idx < 0 && n_dry == 0 && fabsf(v_thresh) < softcap * 0.9999f) {
                raw_thresh = atanhf(v_thresh * inv_cap) * softcap - 1e-3f;
            }
            for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
                if (raw_thresh > -1e30f && row[i] < raw_thresh) continue;
                float v = eval_logit(i);
                float w = expf((v - local_max) * inv_temp);
                if (w > tau) {
                    int pos = atomicAdd(&s_count, 1);
                    if (pos < kSampledVerifyMaxCand) {
                        s_cands[pos].weight = w;
                        s_cands[pos].id = vocab_offset + i;
                    }
                }
            }
            __syncthreads();
            total_cands = s_count;
        }
    }

    if (threadIdx.x == 0) {
        if (total_cands <= kSampledVerifyMaxCand) {
            for (int i = 1; i < total_cands; ++i) {
                SampledCand key = s_cands[i];
                int j = i - 1;
                while (j >= 0 && (s_cands[j].weight < key.weight || (s_cands[j].weight == key.weight && s_cands[j].id > key.id))) {
                    s_cands[j + 1] = s_cands[j];
                    --j;
                }
                s_cands[j + 1] = key;
            }
            out_summaries[gm] = {local_max, local_sum, tau, total_cands};
        } else {
            out_summaries[gm] = {local_max, local_sum, tau, kSampledVerifyMaxCand + 1};
        }
    }
    __syncthreads();
    if (total_cands <= kSampledVerifyMaxCand && threadIdx.x < total_cands) {
        row_cands[threadIdx.x] = s_cands[threadIdx.x];
    }
}

void launch_sampled_verify_extract(
    const float* logits, SampledRowSummary* out_summaries, SampledCand* out_cands,
    int M, int row_base, int vocab_local, int vocab_offset, int vocab_full,
    float softcap, SampledVerifyExtractArgs args, hipStream_t stream,
    const SparseDryEntry* dry_entries, const int32_t* dry_offsets)
{
    hipLaunchKernelGGL(sampled_verify_extract_kernel, dim3(M), dim3(1024), 0, stream,
                       logits, out_summaries, out_cands, M, row_base,
                       vocab_local, vocab_offset, vocab_full, softcap, args,
                       dry_entries, dry_offsets);
}

__global__ void gpu_block_verify_kernel(
    const SampledRowSummary* __restrict__ summaries,
    const SampledCand* __restrict__ cands,
    const DraftTokenDist* __restrict__ draft_dists,
    const int32_t* __restrict__ verify_tokens,
    SpecVerifyResult* __restrict__ out_results,
    int B, int L, GpuBlockVerifyParams params)
{
    int b = blockIdx.x;
    if (b >= B || threadIdx.x != 0) return;
    out_results[b].accepted = -1;
}

void launch_gpu_block_verify(
    const SampledRowSummary* summaries, const SampledCand* cands,
    const DraftTokenDist* draft_dists, const int32_t* verify_tokens,
    SpecVerifyResult* out_results, int B, int L, GpuBlockVerifyParams params, hipStream_t stream)
{
    hipLaunchKernelGGL(gpu_block_verify_kernel, dim3(B), dim3(1), 0, stream,
                       summaries, cands, draft_dists, verify_tokens, out_results, B, L, params);
}

__global__ void rollback_conv_states_batch_kernel(
    __hip_bfloat16* __restrict__ k_state, const __hip_bfloat16* __restrict__ k_snap,
    __hip_bfloat16* __restrict__ v_state, const __hip_bfloat16* __restrict__ v_snap,
    __hip_bfloat16* __restrict__ attn_state, const __hip_bfloat16* __restrict__ attn_snap,
    __hip_bfloat16* __restrict__ mlp_state, const __hip_bfloat16* __restrict__ mlp_snap,
    const int32_t* __restrict__ d_accepted_lens, const int32_t* __restrict__ d_slot_ids,
    int B, int kv_dim, int D)
{
    int b = blockIdx.x;
    int which = blockIdx.y;
    if (b >= B) return;
    int alen = d_accepted_lens[b];
    int slot = d_slot_ids[b];
    if (alen <= 0 || alen > 8 || slot < 0) return;
    int idx = alen - 1;
    int C = (which < 2) ? kv_dim : D;
    __hip_bfloat16* dst = (which == 0) ? k_state : (which == 1 ? v_state : (which == 2 ? attn_state : mlp_state));
    const __hip_bfloat16* src = (which == 0) ? k_snap : (which == 1 ? v_snap : (which == 2 ? attn_snap : mlp_snap));
    int64_t n_elems = (int64_t)3 * C;
    __hip_bfloat16* dp = dst + (int64_t)slot * n_elems;
    const __hip_bfloat16* sp = src + ((int64_t)slot * 8 + idx) * n_elems;
    int64_t n8 = n_elems >> 3;
    uint4* d8 = reinterpret_cast<uint4*>(dp);
    const uint4* s8 = reinterpret_cast<const uint4*>(sp);
    for (int64_t i = threadIdx.x; i < n8; i += blockDim.x) {
        d8[i] = s8[i];
    }
    for (int64_t i = (n8 << 3) + threadIdx.x; i < n_elems; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

void launch_rollback_conv_states_batch(
    __hip_bfloat16* k_state, const __hip_bfloat16* k_snap,
    __hip_bfloat16* v_state, const __hip_bfloat16* v_snap,
    __hip_bfloat16* attn_state, const __hip_bfloat16* attn_snap,
    __hip_bfloat16* mlp_state, const __hip_bfloat16* mlp_snap,
    const int32_t* d_accepted_lens, const int32_t* d_slot_ids,
    int B, int kv_dim, int D, hipStream_t stream)
{
    if (B <= 0) return;
    hipLaunchKernelGGL(rollback_conv_states_batch_kernel, dim3(B, 4), dim3(256), 0, stream,
                       k_state, k_snap, v_state, v_snap, attn_state, attn_snap, mlp_state, mlp_snap,
                       d_accepted_lens, d_slot_ids, B, kv_dim, D);
}

__global__ void dflash2_concat_taps_indexed_kernel(
    const __hip_bfloat16* __restrict__ aux_states, int aux_stride,
    const int32_t* __restrict__ d_aux_idx,
    __hip_bfloat16* __restrict__ out_cat, int T, int D)
{
    int64_t tot = (int64_t)T * 4 * D;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int t = (int)(idx / (4 * D));
    int rem = (int)(idx - (int64_t)t * 4 * D);
    int tap = rem / D;
    int d = rem - tap * D;
    int aux_t = d_aux_idx[t];
    out_cat[idx] = aux_states[(int64_t)tap * aux_stride + (int64_t)aux_t * D + d];
}

void launch_dflash2_concat_taps_indexed(
    const __hip_bfloat16* aux_states, int aux_stride,
    const int32_t* d_aux_idx,
    __hip_bfloat16* out_cat, int T, int D, hipStream_t stream)
{
    int64_t tot = (int64_t)T * 4 * D;
    hipLaunchKernelGGL(dflash2_concat_taps_indexed_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream,
                       aux_states, aux_stride, d_aux_idx, out_cat, T, D);
}

__global__ void dflash2_k_norm_rope_indexed_kernel(
    __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ k_norm,
    const int32_t* __restrict__ d_pos,
    int T, int kv_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= kv_heads || t >= T) return;
    int half = head_dim >> 1;
    int pos = d_pos[t];
    __hip_bfloat16* kp = K + ((int64_t)t * kv_heads + h) * head_dim;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(kp[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)head_dim + eps);
    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        float x0 = __bfloat162float(kp[d]) * rstd * __bfloat162float(k_norm[d]);
        float x1 = __bfloat162float(kp[d + half]) * rstd * __bfloat162float(k_norm[d + half]);
        float freq = 1.0f / powf(rope_theta, (float)(2 * d) / (float)head_dim);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        kp[d] = __float2bfloat16(x0 * c - x1 * s);
        kp[d + half] = __float2bfloat16(x0 * s + x1 * c);
    }
}

void launch_dflash2_k_norm_rope_indexed(
    __hip_bfloat16* K, const __hip_bfloat16* k_norm,
    const int32_t* d_pos, int T, int kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_k_norm_rope_indexed_kernel, dim3(kv_heads, T), dim3(head_dim), 0, stream,
                       K, k_norm, d_pos, T, kv_heads, head_dim, rope_theta, eps);
}

__global__ void dflash2_write_ctx_kv_indexed_kernel(
    const __hip_bfloat16* __restrict__ K, const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ k_cache_pool, __hip_bfloat16* __restrict__ v_cache_pool,
    const int32_t* __restrict__ d_slots, const int32_t* __restrict__ d_pos,
    int T, int kv_cap, int kv_heads, int head_dim)
{
    int kv_dim = kv_heads * head_dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)T * kv_dim;
    if (idx >= tot) return;
    int t = (int)(idx / kv_dim);
    int c = (int)(idx - (int64_t)t * kv_dim);
    int slot = d_slots[t];
    int dst_pos = d_pos[t] % kv_cap;
    int64_t dst_idx = ((int64_t)slot * kv_cap + dst_pos) * kv_dim + c;
    k_cache_pool[dst_idx] = K[idx];
    v_cache_pool[dst_idx] = V[idx];
}

void launch_dflash2_write_ctx_kv_indexed(
    const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slots, const int32_t* d_pos,
    int T, int kv_cap, int kv_heads, int head_dim, hipStream_t stream)
{
    int64_t tot = (int64_t)T * kv_heads * head_dim;
    hipLaunchKernelGGL(dflash2_write_ctx_kv_indexed_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream,
                       K, V, k_cache_pool, v_cache_pool, d_slots, d_pos, T, kv_cap, kv_heads, head_dim);
}

__global__ void dflash2_concat_taps_kernel(
    const __hip_bfloat16* __restrict__ aux_states, int aux_stride,
    __hip_bfloat16* __restrict__ out, int T, int D)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= 4 * D) return;
    int tap = col / D;
    int d = col - tap * D;
    out[(int64_t)t * 4 * D + col] = aux_states[(int64_t)tap * aux_stride + (int64_t)t * D + d];
}

void launch_dflash2_concat_taps(
    const __hip_bfloat16* aux_states, int aux_stride, __hip_bfloat16* out,
    int T, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_concat_taps_kernel, dim3((4 * D + 255) / 256, T), dim3(256), 0, stream,
                       aux_states, aux_stride, out, T, D);
}

__global__ void dflash2_grouped_dyn_conv_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ base_k,
    const __hip_bfloat16* __restrict__ dyn_k,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int group_size, int half_idx,
    const __hip_bfloat16* __restrict__ add_res = nullptr)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || d >= D) return;
    int nG = D / group_size;
    int g = d / group_size;
    int64_t d_base = (int64_t)t * 4 * nG + (int64_t)half_idx * 2 * nG + g;
    float w0 = __bfloat162float(base_k[d]) + __bfloat162float(dyn_k[d_base]);
    float w1 = __bfloat162float(base_k[D + d]) + __bfloat162float(dyn_k[d_base + nG]);
    float x0 = __bfloat162float(x[(int64_t)t * D + d]);
    float x1 = (t > 0) ? __bfloat162float(x[(int64_t)(t - 1) * D + d]) : 0.0f;
    __hip_bfloat16 cv = __float2bfloat16(fmaf(w0, x0, w1 * x1));
    int64_t oidx = (int64_t)t * D + d;
    if (add_res) {
        out[oidx] = __float2bfloat16(__bfloat162float(add_res[oidx]) + __bfloat162float(cv));
    } else {
        out[oidx] = cv;
    }
}

void launch_dflash2_grouped_dyn_conv(
    const __hip_bfloat16* x, const __hip_bfloat16* base_k, const __hip_bfloat16* dyn_k,
    __hip_bfloat16* out, int T, int D, int group_size, int half_idx, hipStream_t stream,
    const __hip_bfloat16* add_res)
{
    hipLaunchKernelGGL(dflash2_grouped_dyn_conv_kernel, dim3((D + 255) / 256, T), dim3(256), 0, stream,
                       x, base_k, dyn_k, out, T, D, group_size, half_idx, add_res);
}

__global__ void dflash2_qk_norm_rope_kernel(
    __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ norm_w,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int n_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int half = head_dim >> 1;
    __hip_bfloat16* p = X + ((int64_t)t * n_heads + h) * head_dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(p[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)head_dim + eps);

    int pos = (d_pos ? *d_pos : start_pos) + t;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = __bfloat162float(p[i]) * rstd * __bfloat162float(norm_w[i]);
        float x1 = __bfloat162float(p[i + half]) * rstd * __bfloat162float(norm_w[i + half]);
        float inv_freq = powf(rope_theta, -(2.0f * (float)i) / (float)head_dim);
        float ang = (float)pos * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        p[i] = __float2bfloat16(x0 * c - x1 * s);
        p[i + half] = __float2bfloat16(x0 * s + x1 * c);
    }
}

void launch_dflash2_qk_norm_rope(
    __hip_bfloat16* Q, __hip_bfloat16* K,
    const __hip_bfloat16* q_norm, const __hip_bfloat16* k_norm,
    int start_pos, int T, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream,
    const int32_t* d_pos)
{
    if (Q && q_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_kernel, dim3(n_heads, T), dim3(128), 0, stream,
                           Q, q_norm, start_pos, d_pos, T, n_heads, head_dim, rope_theta, eps);
    }
    if (K && k_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                           K, k_norm, start_pos, d_pos, T, n_kv_heads, head_dim, rope_theta, eps);
    }
}

__global__ void dflash2_write_ctx_kv_kernel(
    const __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    int start_pos, int T, int cap, int kv_dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || c >= kv_dim) return;
    int slot = (start_pos + t) % cap;
    k_cache[(int64_t)slot * kv_dim + c] = K[(int64_t)t * kv_dim + c];
    v_cache[(int64_t)slot * kv_dim + c] = V[(int64_t)t * kv_dim + c];
}

void launch_dflash2_write_ctx_kv(
    const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, int T, int cap, int n_kv_heads, int head_dim, hipStream_t stream)
{
    int kv_dim = n_kv_heads * head_dim;
    hipLaunchKernelGGL(dflash2_write_ctx_kv_kernel, dim3((kv_dim + 255) / 256, T), dim3(256), 0, stream,
                       K, V, k_cache, v_cache, start_pos, T, cap, kv_dim);
}

__global__ void dflash2_block_attn_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int anchor_pos, const int32_t* __restrict__ d_anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= blk) return;
    int kv_h = h / (n_heads / n_kv_heads);
    int apos = d_anchor_pos ? *d_anchor_pos : anchor_pos;
    int q_pos = apos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = apos;
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    int d = threadIdx.x;

    const __hip_bfloat16* q_ptr = q_blk + ((int64_t)t * n_heads + h) * head_dim;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = c_start; kp < c_end; ++kp) {
        int slot = kp % cap;
        const __hip_bfloat16* kp_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __hip_bfloat16* vp_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    for (int j = 0; j < blk; ++j) {
        const __hip_bfloat16* kp_ptr = k_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
        const __hip_bfloat16* vp_ptr = v_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    if (d < head_dim) {
        out[((int64_t)t * n_heads + h) * head_dim + d] = __float2bfloat16(acc / fmaxf(l_val, 1e-20f));
    }
}

__global__ void dflash2_block_attn_wave64_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int anchor_pos, const int32_t* __restrict__ d_anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= blk) return;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int kv_h = h / (n_heads / n_kv_heads);
    int apos = d_anchor_pos ? *d_anchor_pos : anchor_pos;
    int q_pos = apos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = apos;
    const float inv_sqrt_d = 0.08838834764831845f;

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_blk + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    for (int kp = c_start + wid; kp < c_end; kp += 4) {
        int slot = kp % cap;
        const uint32_t* kp_u32 = reinterpret_cast<const uint32_t*>(k_cache + (int64_t)slot * kv_stride + kv_h * 128);
        const uint32_t* vp_u32 = reinterpret_cast<const uint32_t*>(v_cache + (int64_t)slot * kv_stride + kv_h * 128);
        float2 kv = bf16x2_u32_to_f32x2(kp_u32[lane]);
        float2 vv = bf16x2_u32_to_f32x2(vp_u32[lane]);
        float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = fmaf(l_val, alpha, p);
        acc0 = fmaf(acc0, alpha, p * vv.x);
        acc1 = fmaf(acc1, alpha, p * vv.y);
        m_val = mn;
    }

    if (wid == 0) {
        for (int j = 0; j < blk; ++j) {
            const uint32_t* kp_u32 = reinterpret_cast<const uint32_t*>(k_blk + ((int64_t)j * n_kv_heads + kv_h) * 128);
            const uint32_t* vp_u32 = reinterpret_cast<const uint32_t*>(v_blk + ((int64_t)j * n_kv_heads + kv_h) * 128);
            float2 kv = bf16x2_u32_to_f32x2(kp_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(vp_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            float mn = fmaxf(m_val, dot);
            float alpha = expf(m_val - mn);
            float p = expf(dot - mn);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = mn;
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_a0[4][64];
    __shared__ float sm_a1[4][64];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    sm_a0[wid][lane] = acc0;
    sm_a1[wid][lane] = acc1;
    __syncthreads();

    if (wid == 0) {
        float m_max = -3.402823466e38f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        }
        float l_tot = 0.0f, o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - m_max);
                l_tot = fmaf(sc, sm_l[w], l_tot);
                o0 = fmaf(sc, sm_a0[w][lane], o0);
                o1 = fmaf(sc, sm_a1[w][lane], o1);
            }
        }
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
        float inv_l = 1.0f / fmaxf(l_tot, 1e-20f);
        o_u32[lane] = f32x2_to_bf16x2_u32(o0 * inv_l, o1 * inv_l);
    }
}

void launch_dflash2_block_attn(
    const __hip_bfloat16* q_blk, const __hip_bfloat16* k_blk, const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache, __hip_bfloat16* out,
    int anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim, hipStream_t stream,
    const int32_t* d_anchor_pos)
{
    if (has_wave64() && head_dim == 128) {
        hipLaunchKernelGGL(dflash2_block_attn_wave64_kernel, dim3(n_heads, blk), dim3(256), 0, stream,
                           q_blk, k_blk, v_blk, k_cache, v_cache, out,
                           anchor_pos, d_anchor_pos, blk, cap, window_size, n_heads, n_kv_heads);
        return;
    }
    hipLaunchKernelGGL(dflash2_block_attn_kernel, dim3(n_heads, blk), dim3(head_dim), 0, stream,
                       q_blk, k_blk, v_blk, k_cache, v_cache, out,
                       anchor_pos, d_anchor_pos, blk, cap, window_size, n_heads, n_kv_heads, head_dim);
}

__global__ void dflash2_silu_mul_kernel(
    const __hip_bfloat16* __restrict__ g,
    const __hip_bfloat16* __restrict__ u,
    __hip_bfloat16* __restrict__ out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float gv = __bfloat162float(g[i]);
        float uv = __bfloat162float(u[i]);
        out[i] = __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
    }
}

void launch_dflash2_silu_mul(
    const __hip_bfloat16* g, const __hip_bfloat16* u, __hip_bfloat16* out, int N, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_silu_mul_kernel, dim3((N + 255) / 256), dim3(256), 0, stream, g, u, out, N);
}

constexpr int kTopk16Parts = 32;
__device__ float g_df2_part_vals[8 * kTopk16Parts * 16];
__device__ int32_t g_df2_part_ids[8 * kTopk16Parts * 16];

__global__ void dflash2_topk16_part_kernel(
    const float* __restrict__ logits,
    int M, int V)
{
    int p = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;

    int chunk = (V + kTopk16Parts - 1) / kTopk16Parts;
    int lo = p * chunk;
    int hi = min(V, lo + chunk);
    const float* row = logits + (int64_t)m * V;

    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = blockDim.x / warpSize;

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_picked[16];
    if (threadIdx.x < 16) s_picked[threadIdx.x] = -1;
    __syncthreads();

    int out_base = (m * kTopk16Parts + p) * 16;

    for (int k = 0; k < 16; ++k) {
        float best_v = -3.402823466e38f;
        int32_t best_i = 0x7FFFFFFF;
        for (int i = lo + threadIdx.x; i < hi; i += 256) {
            bool skip = false;
            for (int q = 0; q < k; ++q) {
                if (s_picked[q] == i) { skip = true; break; }
            }
            if (!skip) {
                float v = row[i];
                if (v > best_v || (v == best_v && i < best_i)) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off);
            int32_t oi = __shfl_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_wv[wid] = best_v;
            s_wi[wid] = best_i;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = s_wv[0];
            int32_t bi = s_wi[0];
            for (int w = 1; w < nwarps; ++w) {
                if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) {
                    bv = s_wv[w];
                    bi = s_wi[w];
                }
            }
            s_picked[k] = bi;
            g_df2_part_vals[out_base + k] = bv;
            g_df2_part_ids[out_base + k] = bi;
        }
        __syncthreads();
    }
}

__global__ void dflash2_topk16_merge_kernel(
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ draft_to_target,
    int M)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & (warpSize - 1);
    int wid = tid / warpSize;
    int nwarps = blockDim.x / warpSize;
    int base = m * kTopk16Parts * 16;

    float my_v = g_df2_part_vals[base + tid];
    int32_t my_i = g_df2_part_ids[base + tid];

    __shared__ float s_wv[16];
    __shared__ int32_t s_wi[16];
    __shared__ int32_t s_best_i;

    for (int k = 0; k < 16; ++k) {
        float bv = my_v;
        int32_t bi = my_i;
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            float ov = __shfl_down(bv, off);
            int32_t oi = __shfl_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[wid] = bv;
            s_wi[wid] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = s_wv[0];
            int32_t fi = s_wi[0];
            for (int w = 1; w < nwarps; ++w) {
                if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) {
                    fv = s_wv[w];
                    fi = s_wi[w];
                }
            }
            s_best_i = fi;
            top_vals[m * 16 + k] = fv;
            top_ids[m * 16 + k] = draft_to_target ? draft_to_target[fi] : fi;
        }
        __syncthreads();
        if (my_i == s_best_i) my_v = -3.402823466e38f;
    }
}

__global__ void dflash2_topk16_singlepass_kernel(
    const float* __restrict__ logits,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ draft_to_target,
    int M, int V)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (int64_t)m * V;
    int tid = threadIdx.x;
    int lane = tid & (warpSize - 1);
    int wid = tid / warpSize;
    int nwarps = blockDim.x / warpSize;

    float v0 = -3.402823466e38f, v1 = -3.402823466e38f, v2 = -3.402823466e38f;
    int32_t i0 = 0x7FFFFFFF, i1 = 0x7FFFFFFF, i2 = 0x7FFFFFFF;

    auto push = [&](float v, int32_t idx) {
        if (v < v2) return;
        if (v > v0 || (v == v0 && idx < i0)) {
            v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx;
        } else if (v > v1 || (v == v1 && idx < i1)) {
            v2 = v1; i2 = i1; v1 = v; i1 = idx;
        } else if (v > v2 || (v == v2 && idx < i2)) {
            v2 = v; i2 = idx;
        }
    };

    int V4 = V >> 2;
    if (((uintptr_t)row & 15) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = tid; i < V4; i += blockDim.x) {
            float4 fv = row4[i];
            int32_t base = i << 2;
            push(fv.x, base + 0);
            push(fv.y, base + 1);
            push(fv.z, base + 2);
            push(fv.w, base + 3);
        }
        for (int i = (V4 << 2) + tid; i < V; i += blockDim.x) {
            push(row[i], i);
        }
    } else if (((uintptr_t)row & 7) == 0) {
        int V2 = V >> 1;
        const float2* row2 = reinterpret_cast<const float2*>(row);
        for (int i = tid; i < V2; i += blockDim.x) {
            float2 fv = row2[i];
            int32_t base = i << 1;
            push(fv.x, base + 0);
            push(fv.y, base + 1);
        }
        for (int i = (V2 << 1) + tid; i < V; i += blockDim.x) {
            push(row[i], i);
        }
    } else {
        for (int i = tid; i < V; i += blockDim.x) {
            push(row[i], i);
        }
    }

    __shared__ float s_wv[16];
    __shared__ int32_t s_wi[16];
    __shared__ float s_top_v[16];
    __shared__ int32_t s_top_i[16];
    __shared__ int32_t s_need_rescan;
    __shared__ int32_t s_cand_cnt;
    __shared__ float s_cand_v[512];
    __shared__ int32_t s_cand_i[512];

    float cur_v = v0;
    int32_t cur_i = i0;
    bool used0 = false;
    for (int k = 0; k < 16; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            float ov = __shfl_down(bv, off);
            int32_t oi = __shfl_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = s_wv[0];
            int32_t fi = s_wi[0];
            for (int w = 1; w < nwarps; ++w) {
                if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) { fv = s_wv[w]; fi = s_wi[w]; }
            }
            s_top_v[k] = fv;
            s_top_i[k] = fi;
        }
        __syncthreads();
        if (cur_i == s_top_i[k]) {
            if (!used0) { used0 = true; cur_v = v1; cur_i = i1; }
            else { cur_v = -3.402823466e38f; cur_i = 0x7FFFFFFF; }
        }
    }

    float thresh = s_top_v[15];
    int32_t thresh_i = s_top_i[15];
    if (tid == 0) { s_need_rescan = 0; s_cand_cnt = 0; }
    __syncthreads();
    if (v2 > thresh || (v2 == thresh && i2 < thresh_i)) atomicExch(&s_need_rescan, 1);
    __syncthreads();

    if (s_need_rescan) {
        for (int i = tid; i < V; i += blockDim.x) {
            float v = row[i];
            if (v > thresh || (v == thresh && i <= thresh_i)) {
                int pos = atomicAdd(&s_cand_cnt, 1);
                if (pos < 512) { s_cand_v[pos] = v; s_cand_i[pos] = i; }
            }
        }
        __syncthreads();
        if (s_cand_cnt > 512) {
            for (int k = 0; k < 16; ++k) {
                float bv = -3.402823466e38f;
                int32_t bi = 0x7FFFFFFF;
                for (int i = tid; i < V; i += blockDim.x) {
                    bool taken = false;
                    for (int p = 0; p < k; ++p) {
                        if (s_top_i[p] == i) { taken = true; break; }
                    }
                    float v = row[i];
                    if (!taken && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
                }
                for (int off = warpSize >> 1; off > 0; off >>= 1) {
                    float ov = __shfl_down(bv, off);
                    int32_t oi = __shfl_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
                __syncthreads();
                if (tid == 0) {
                    float fv = s_wv[0];
                    int32_t fi = s_wi[0];
                    for (int w = 1; w < nwarps; ++w) {
                        if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) { fv = s_wv[w]; fi = s_wi[w]; }
                    }
                    s_top_v[k] = fv;
                    s_top_i[k] = fi;
                }
                __syncthreads();
            }
        } else if (s_cand_cnt > 0) {
            int cnt = s_cand_cnt;
            for (int k = 0; k < 16; ++k) {
                float bv = -3.402823466e38f;
                int32_t bi = 0x7FFFFFFF;
                for (int c = tid; c < cnt; c += blockDim.x) {
                    float v = s_cand_v[c];
                    int32_t id = s_cand_i[c];
                    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
                }
                for (int off = warpSize >> 1; off > 0; off >>= 1) {
                    float ov = __shfl_down(bv, off);
                    int32_t oi = __shfl_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
                __syncthreads();
                if (tid == 0) {
                    float fv = s_wv[0];
                    int32_t fi = s_wi[0];
                    for (int w = 1; w < nwarps; ++w) {
                        if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) { fv = s_wv[w]; fi = s_wi[w]; }
                    }
                    if (fv > -3.0e38f) { s_top_v[k] = fv; s_top_i[k] = fi; }
                }
                __syncthreads();
                for (int c = tid; c < cnt; c += blockDim.x) {
                    if (s_cand_i[c] == s_top_i[k]) s_cand_v[c] = -3.402823466e38f;
                }
                __syncthreads();
            }
        }
    }

    if (tid < 16) {
        int32_t id = s_top_i[tid];
        top_vals[m * 16 + tid] = s_top_v[tid];
        top_ids[m * 16 + tid] = (draft_to_target && id >= 0 && id < V) ? draft_to_target[id] : id;
    }
}

void launch_dflash2_topk16(
    const float* logits, float* top_vals, int32_t* top_ids,
    const int32_t* draft_to_target, int M, int V, hipStream_t stream)
{
    if (M <= 0) return;
    if (M <= 8 && V >= 32768) {
        hipLaunchKernelGGL(dflash2_topk16_part_kernel, dim3(kTopk16Parts, M), dim3(256), 0, stream,
                           logits, M, V);
        hipLaunchKernelGGL(dflash2_topk16_merge_kernel, dim3(M), dim3(kTopk16Parts * 16), 0, stream,
                           top_vals, top_ids, draft_to_target, M);
        return;
    }
    hipLaunchKernelGGL(dflash2_topk16_singlepass_kernel, dim3(M), dim3(512), 0, stream,
                       logits, top_vals, top_ids, draft_to_target, M, V);
}

__global__ void dflash2_select_path_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __hip_bfloat16* __restrict__ h_sel,
    const __hip_bfloat16* __restrict__ pred_cb,
    const __hip_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_tok,
    int nd, int rank,
    const DFlash2SelectParams* __restrict__ sel_params,
    DraftTokenDist* __restrict__ out_q)
{
    int lane = threadIdx.x;
    int32_t pred = *d_anchor_tok;
    float inv_temp = sel_params ? sel_params->inv_temp : 0.0f;
    float top_p = sel_params ? sel_params->top_p : 1.0f;
    int top_k = sel_params ? sel_params->top_k : 0;
    float softcap = (sel_params && sel_params->softcap > 0.0f) ? sel_params->softcap : 30.0f;

    for (int pos = 0; pos < nd; ++pos) {
        const __hip_bfloat16* hp = h_sel + (int64_t)pos * rank;
        const __hip_bfloat16* pp = pred_cb + (int64_t)pred * rank;
        float vals[16];
        float base_vals[16];
        int32_t ids[16];
        float max_s = -3.402823466e38f;
        float max_base = -3.402823466e38f;

        if (rank == 256 && warpSize == 64) {
            uint2 hv = reinterpret_cast<const uint2*>(hp)[lane];
            uint2 pv = reinterpret_cast<const uint2*>(pp)[lane];
            float2 h01 = bf16x2_u32_to_f32x2(hv.x);
            float2 h23 = bf16x2_u32_to_f32x2(hv.y);
            float2 p01 = bf16x2_u32_to_f32x2(pv.x);
            float2 p23 = bf16x2_u32_to_f32x2(pv.y);
            float hp0 = h01.x * p01.x;
            float hp1 = h01.y * p01.y;
            float hp2 = h23.x * p23.x;
            float hp3 = h23.y * p23.y;

            for (int k = 0; k < 16; ++k) {
                int32_t cid = top_ids[pos * 16 + k];
                uint2 sv = reinterpret_cast<const uint2*>(succ_cb + (int64_t)cid * 256)[lane];
                float2 s01 = bf16x2_u32_to_f32x2(sv.x);
                float2 s23 = bf16x2_u32_to_f32x2(sv.y);
                float dot = warp_reduce_sum(fmaf(hp0, s01.x, fmaf(hp1, s01.y, fmaf(hp2, s23.x, hp3 * s23.y))));
                if (lane == 0) {
                    ids[k] = cid;
                    float base_l = top_vals[pos * 16 + k];
                    float base_sc = tanhf(base_l / softcap) * softcap;
                    base_vals[k] = base_sc;
                    if (base_sc > max_base) max_base = base_sc;
                    float s = tanhf((base_l + dot) / softcap) * softcap;
                    vals[k] = s;
                    if (s > max_s) max_s = s;
                }
            }
        } else {
            for (int k = 0; k < 16; ++k) {
                int32_t cid = top_ids[pos * 16 + k];
                const __hip_bfloat16* sp = succ_cb + (int64_t)cid * rank;
                float dot = 0.0f;
                for (int r = lane; r < rank; r += warpSize) {
                    dot = fmaf(__bfloat162float(hp[r]) * __bfloat162float(pp[r]), __bfloat162float(sp[r]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    ids[k] = cid;
                    float base_l = top_vals[pos * 16 + k];
                    float base_sc = tanhf(base_l / softcap) * softcap;
                    base_vals[k] = base_sc;
                    if (base_sc > max_base) max_base = base_sc;
                    float s = tanhf((base_l + dot) / softcap) * softcap;
                    vals[k] = s;
                    if (s > max_s) max_s = s;
                }
            }
        }

        int32_t chosen = 0;
        if (lane == 0) {
            float eff_inv_t = (inv_temp > 0.0f) ? inv_temp : 1.0f;
            float pre_sum = 0.0f;
            for (int k = 0; k < 16; ++k) pre_sum += expf((base_vals[k] - max_base) * eff_inv_t);
            float pre_conf = 1.0f / fmaxf(pre_sum, 1e-20f);

            for (int i = 1; i < 16; ++i) {
                float kv = vals[i];
                int32_t ki = ids[i];
                int j = i - 1;
                while (j >= 0 && (vals[j] < kv || (vals[j] == kv && ids[j] > ki))) {
                    vals[j + 1] = vals[j];
                    ids[j + 1] = ids[j];
                    --j;
                }
                vals[j + 1] = kv;
                ids[j + 1] = ki;
            }

            chosen = ids[0];
            if (inv_temp > 0.0f) {
                int keep = (top_k > 0 && top_k < 16) ? top_k : 16;
                float sum_w = 0.0f;
                for (int k = 0; k < keep; ++k) {
                    vals[k] = expf((vals[k] - max_s) * inv_temp);
                    sum_w += vals[k];
                }
                if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
                    float cum = 0.0f;
                    int cut = keep;
                    for (int k = 0; k < keep; ++k) {
                        cum += vals[k] / sum_w;
                        if (cum >= top_p) { cut = k + 1; break; }
                    }
                    keep = cut;
                    sum_w = 0.0f;
                    for (int k = 0; k < keep; ++k) sum_w += vals[k];
                }
                float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;
                float u = sel_params ? sel_params->u[pos] : 0.0f;
                float acc = 0.0f;
                bool picked = false;
                chosen = ids[keep - 1];
                for (int k = 0; k < keep; ++k) {
                    float p = vals[k] * inv_sum;
                    if (out_q) {
                        out_q[pos].probs[k] = p;
                        out_q[pos].ids[k] = ids[k];
                    }
                    acc += p;
                    if (!picked && u < acc) {
                        chosen = ids[k];
                        picked = true;
                    }
                }
                if (out_q) {
                    out_q[pos].count = keep;
                    out_q[pos].pre_conf = pre_conf;
                }
            } else if (out_q) {
                out_q[pos].count = 1;
                out_q[pos].ids[0] = chosen;
                out_q[pos].probs[0] = 1.0f;
                out_q[pos].pre_conf = pre_conf;
            }
            out_tok[pos] = chosen;
        }
        pred = __shfl(chosen, 0);
    }
}

void launch_dflash2_select_path(
    const int32_t* d_anchor_tok, const float* top_vals, const int32_t* top_ids,
    const __hip_bfloat16* h_sel, const __hip_bfloat16* pred_cb, const __hip_bfloat16* succ_cb,
    int32_t* out_tok, int nd, int rank, hipStream_t stream,
    const DFlash2SelectParams* sel_params, DraftTokenDist* out_q)
{
    hipLaunchKernelGGL(dflash2_select_path_kernel, dim3(1), dim3(has_wave64() ? 64 : 32), 0, stream,
                       d_anchor_tok, top_vals, top_ids, h_sel, pred_cb, succ_cb,
                       out_tok, nd, rank, sel_params, out_q);
}

__global__ void vision_layernorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    const __hip_bfloat16* __restrict__ b,
    __hip_bfloat16* __restrict__ out,
    int S, int D, float eps)
{
    int s = blockIdx.x;
    if (s >= S) return;
    const __hip_bfloat16* xp = x + (int64_t)s * D;
    __hip_bfloat16* op = out + (int64_t)s * D;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += __bfloat162float(xp[d]);
    float mean = block_reduce_sum(sum) / (float)D;
    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = __bfloat162float(xp[d]) - mean;
        var = fmaf(diff, diff, var);
    }
    float rstd = rsqrtf(block_reduce_sum(var) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (__bfloat162float(xp[d]) - mean) * rstd * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        op[d] = __float2bfloat16(v);
    }
}

void launch_vision_layernorm(
    const __hip_bfloat16* x, const __hip_bfloat16* w, const __hip_bfloat16* b,
    __hip_bfloat16* out, int S, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(vision_layernorm_kernel, dim3(S), dim3(256), 0, stream, x, w, b, out, S, D, eps);
}

__global__ void vision_bidir_attn_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ out,
    int S, int n_heads, int head_dim)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= S) return;
    int d = threadIdx.x;
    const float inv_sd = rsqrtf((float)head_dim);
    float qv = (d < head_dim) ? __bfloat162float(Q[((int64_t)t * n_heads + h) * head_dim + d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        float kv = (d < head_dim) ? __bfloat162float(K[((int64_t)s * n_heads + h) * head_dim + d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(V[((int64_t)s * n_heads + h) * head_dim + d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sd;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }
    if (d < head_dim) {
        out[((int64_t)t * n_heads + h) * head_dim + d] = __float2bfloat16(acc / fmaxf(l_val, 1e-20f));
    }
}

void launch_vision_bidir_attn(
    const __hip_bfloat16* Q, const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* out, int S, int n_heads, int head_dim, hipStream_t stream)
{
    hipLaunchKernelGGL(vision_bidir_attn_kernel, dim3(n_heads, S), dim3(head_dim), 0, stream,
                       Q, K, V, out, S, n_heads, head_dim);
}

__global__ void vision_spatial_merge_kernel(
    const __hip_bfloat16* __restrict__ hidden,
    __hip_bfloat16* __restrict__ merged,
    int gh, int gw, int D)
{
    int mh = gh / 2;
    int mw = gw / 2;
    int idx = blockIdx.x;
    if (idx >= mh * mw) return;
    int r = idx / mw;
    int c = idx % mw;
    __hip_bfloat16* dst = merged + (int64_t)idx * (4 * D);
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int p_idx = (r * 2 + dy) * gw + (c * 2 + dx) + 1;
            const __hip_bfloat16* src = hidden + (int64_t)p_idx * D;
            __hip_bfloat16* out_chunk = dst + (int64_t)(dy * 2 + dx) * D;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                out_chunk[d] = src[d];
            }
        }
    }
}

void launch_vision_spatial_merge(
    const __hip_bfloat16* hidden, __hip_bfloat16* merged,
    int gh, int gw, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(vision_spatial_merge_kernel, dim3((gh / 2) * (gw / 2)), dim3(256), 0, stream,
                       hidden, merged, gh, gw, D);
}

__global__ void vision_scatter_embeds_kernel(
    __hip_bfloat16* __restrict__ stack,
    const __hip_bfloat16* __restrict__ img_embeds,
    const int32_t* __restrict__ img_positions,
    int n_img_toks, int start_pos, int T, int D)
{
    int i = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_img_toks || d >= D) return;
    int pos = img_positions[i];
    if (pos >= start_pos && pos < start_pos + T) {
        stack[(int64_t)(pos - start_pos) * D + d] = img_embeds[(int64_t)i * D + d];
    }
}

void launch_vision_scatter_embeds(
    __hip_bfloat16* stack, const __hip_bfloat16* img_embeds,
    const int32_t* img_positions, int n_img_toks,
    int start_pos, int T, int D, hipStream_t stream)
{
    if (n_img_toks <= 0) return;
    hipLaunchKernelGGL(vision_scatter_embeds_kernel, dim3((D + 255) / 256, n_img_toks), dim3(256), 0, stream,
                       stack, img_embeds, img_positions, n_img_toks, start_pos, T, D);
}

__global__ void dflash2_grouped_dyn_conv_batched_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ base_k,
    const __hip_bfloat16* __restrict__ dyn_k,
    __hip_bfloat16* __restrict__ out,
    int B_seq, int blk, int D, int group_size, int half_idx,
    const __hip_bfloat16* __restrict__ add_res = nullptr)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    int T = B_seq * blk;
    if (d >= D || row >= T) return;
    int b = row / blk;
    int l = row - b * blk;
    int g = d / group_size;
    int n_groups = D / group_size;
    const __hip_bfloat16* dk = dyn_k + (int64_t)row * (4 * n_groups) + (half_idx * 2 * n_groups);
    float k0 = __bfloat162float(base_k[0 * D + d]) + __bfloat162float(dk[0 * n_groups + g]);
    float k1 = __bfloat162float(base_k[1 * D + d]) + __bfloat162float(dk[1 * n_groups + g]);
    float x_cur = __bfloat162float(x[(int64_t)row * D + d]);
    float x_prev = (l > 0) ? __bfloat162float(x[(int64_t)(row - 1) * D + d]) : 0.0f;
    __hip_bfloat16 cv = __float2bfloat16(fmaf(k0, x_cur, k1 * x_prev));
    int64_t oidx = (int64_t)row * D + d;
    if (add_res) {
        out[oidx] = __float2bfloat16(__bfloat162float(add_res[oidx]) + __bfloat162float(cv));
    } else {
        out[oidx] = cv;
    }
}

void launch_dflash2_grouped_dyn_conv_batched(
    const __hip_bfloat16* x, const __hip_bfloat16* base_k, const __hip_bfloat16* dyn_k,
    __hip_bfloat16* out, int B_seq, int blk, int D, int group_size, int half_idx, hipStream_t stream,
    const __hip_bfloat16* add_res)
{
    hipLaunchKernelGGL(dflash2_grouped_dyn_conv_batched_kernel, dim3((D + 255) / 256, B_seq * blk), dim3(256), 0, stream,
                       x, base_k, dyn_k, out, B_seq, blk, D, group_size, half_idx, add_res);
}

__global__ void dflash2_qk_norm_rope_batched_kernel(
    __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ d_anchor_pos,
    int B_seq, int blk, int n_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B_seq * blk) return;
    int b = row / blk;
    int l = row - b * blk;
    int half = head_dim >> 1;
    __hip_bfloat16* p = X + ((int64_t)row * n_heads + h) * head_dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(p[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)head_dim + eps);

    int pos = d_anchor_pos[b] + l;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = __bfloat162float(p[i]) * rstd * __bfloat162float(norm_w[i]);
        float x1 = __bfloat162float(p[i + half]) * rstd * __bfloat162float(norm_w[i + half]);
        float inv_freq = powf(rope_theta, -(2.0f * (float)i) / (float)head_dim);
        float ang = (float)pos * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        p[i] = __float2bfloat16(x0 * c - x1 * s);
        p[i + half] = __float2bfloat16(x0 * s + x1 * c);
    }
}

void launch_dflash2_qk_norm_rope_batched(
    __hip_bfloat16* Q, __hip_bfloat16* K,
    const __hip_bfloat16* q_norm, const __hip_bfloat16* k_norm,
    const int32_t* d_anchor_pos, int B_seq, int blk, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream)
{
    int T = B_seq * blk;
    if (Q && q_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_batched_kernel, dim3(n_heads, T), dim3(128), 0, stream,
                           Q, q_norm, d_anchor_pos, B_seq, blk, n_heads, head_dim, rope_theta, eps);
    }
    if (K && k_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_batched_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                           K, k_norm, d_anchor_pos, B_seq, blk, n_kv_heads, head_dim, rope_theta, eps);
    }
}

__global__ void dflash2_block_attn_batched_wave64_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_anchor_pos,
    int B_seq, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B_seq * blk) return;
    int b = row / blk;
    int t = row - b * blk;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int kv_h = h / (n_heads / n_kv_heads);
    int slot_id = d_slot_ids[b];
    int apos = d_anchor_pos[b];
    int q_pos = apos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = apos;
    const float inv_sqrt_d = 0.08838834764831845f;

    int kv_stride = n_kv_heads * 128;
    const __hip_bfloat16* k_cache = k_cache_pool + (int64_t)slot_id * cap * kv_stride;
    const __hip_bfloat16* v_cache = v_cache_pool + (int64_t)slot_id * cap * kv_stride;

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_blk + ((int64_t)row * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int kp = c_start + wid; kp < c_end; kp += 4) {
        int slot = kp % cap;
        const uint32_t* kp_u32 = reinterpret_cast<const uint32_t*>(k_cache + (int64_t)slot * kv_stride + kv_h * 128);
        const uint32_t* vp_u32 = reinterpret_cast<const uint32_t*>(v_cache + (int64_t)slot * kv_stride + kv_h * 128);
        float2 kv = bf16x2_u32_to_f32x2(kp_u32[lane]);
        float2 vv = bf16x2_u32_to_f32x2(vp_u32[lane]);
        float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = fmaf(l_val, alpha, p);
        acc0 = fmaf(acc0, alpha, p * vv.x);
        acc1 = fmaf(acc1, alpha, p * vv.y);
        m_val = mn;
    }

    int blk_base = b * blk;
    if (wid == 0) {
        for (int j = 0; j < blk; ++j) {
            const uint32_t* kp_u32 = reinterpret_cast<const uint32_t*>(k_blk + ((int64_t)(blk_base + j) * n_kv_heads + kv_h) * 128);
            const uint32_t* vp_u32 = reinterpret_cast<const uint32_t*>(v_blk + ((int64_t)(blk_base + j) * n_kv_heads + kv_h) * 128);
            float2 kv = bf16x2_u32_to_f32x2(kp_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(vp_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            float mn = fmaxf(m_val, dot);
            float alpha = expf(m_val - mn);
            float p = expf(dot - mn);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = mn;
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_a0[4][64];
    __shared__ float sm_a1[4][64];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    sm_a0[wid][lane] = acc0;
    sm_a1[wid][lane] = acc1;
    __syncthreads();

    if (wid == 0) {
        float m_max = -3.402823466e38f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        }
        float l_tot = 0.0f, o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - m_max);
                l_tot = fmaf(sc, sm_l[w], l_tot);
                o0 = fmaf(sc, sm_a0[w][lane], o0);
                o1 = fmaf(sc, sm_a1[w][lane], o1);
            }
        }
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)row * n_heads + h) * 128);
        float inv_l = 1.0f / fmaxf(l_tot, 1e-20f);
        o_u32[lane] = f32x2_to_bf16x2_u32(o0 * inv_l, o1 * inv_l);
    }
}

__global__ void dflash2_block_attn_batched_generic_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_anchor_pos,
    int B_seq, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B_seq * blk) return;
    int b = row / blk;
    int t = row - b * blk;
    int kv_h = h / (n_heads / n_kv_heads);
    int slot_id = d_slot_ids[b];
    int apos = d_anchor_pos[b];
    int q_pos = apos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = apos;
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    int d = threadIdx.x;

    int kv_stride = n_kv_heads * head_dim;
    const __hip_bfloat16* k_cache = k_cache_pool + (int64_t)slot_id * cap * kv_stride;
    const __hip_bfloat16* v_cache = v_cache_pool + (int64_t)slot_id * cap * kv_stride;

    const __hip_bfloat16* q_ptr = q_blk + ((int64_t)row * n_heads + h) * head_dim;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;

    for (int kp = c_start; kp < c_end; ++kp) {
        int slot = kp % cap;
        const __hip_bfloat16* kp_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __hip_bfloat16* vp_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    int blk_base = b * blk;
    for (int j = 0; j < blk; ++j) {
        const __hip_bfloat16* kp_ptr = k_blk + ((int64_t)(blk_base + j) * n_kv_heads + kv_h) * head_dim;
        const __hip_bfloat16* vp_ptr = v_blk + ((int64_t)(blk_base + j) * n_kv_heads + kv_h) * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    if (d < head_dim) {
        out[((int64_t)row * n_heads + h) * head_dim + d] = __float2bfloat16(acc / fmaxf(l_val, 1e-20f));
    }
}

void launch_dflash2_block_attn_batched(
    const __hip_bfloat16* q_blk, const __hip_bfloat16* k_blk, const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache_pool, const __hip_bfloat16* v_cache_pool, __hip_bfloat16* out,
    const int32_t* d_slot_ids, const int32_t* d_anchor_pos,
    int B_seq, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim, hipStream_t stream)
{
    if (has_wave64() && head_dim == 128) {
        hipLaunchKernelGGL(dflash2_block_attn_batched_wave64_kernel, dim3(n_heads, B_seq * blk), dim3(256), 0, stream,
                           q_blk, k_blk, v_blk, k_cache_pool, v_cache_pool, out,
                           d_slot_ids, d_anchor_pos, B_seq, blk, cap, window_size, n_heads, n_kv_heads);
        return;
    }
    hipLaunchKernelGGL(dflash2_block_attn_batched_generic_kernel, dim3(n_heads, B_seq * blk), dim3(head_dim), 0, stream,
                       q_blk, k_blk, v_blk, k_cache_pool, v_cache_pool, out,
                       d_slot_ids, d_anchor_pos, B_seq, blk, cap, window_size, n_heads, n_kv_heads, head_dim);
}

__global__ void dflash2_extract_draft_rows_kernel(
    const __hip_bfloat16* __restrict__ res,
    __hip_bfloat16* __restrict__ out,
    int B_seq, int blk, int nd, int D)
{
    int row = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B_seq * nd || d >= D) return;
    int b = row / nd;
    int j = row - b * nd;
    out[(int64_t)row * D + d] = res[(int64_t)(b * blk + 1 + j) * D + d];
}

void launch_dflash2_extract_draft_rows(
    const __hip_bfloat16* res, __hip_bfloat16* out,
    int B_seq, int blk, int nd, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_extract_draft_rows_kernel, dim3((D + 255) / 256, B_seq * nd), dim3(256), 0, stream,
                       res, out, B_seq, blk, nd, D);
}

__global__ void dflash2_select_path_batched_kernel(
    const int32_t* __restrict__ d_anchor_toks,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __hip_bfloat16* __restrict__ h_sel,
    const __hip_bfloat16* __restrict__ pred_cb,
    const __hip_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_toks,
    int B_seq, int nd, int rank,
    const DFlash2SelectParams* __restrict__ sel_params,
    DraftTokenDist* __restrict__ out_q)
{
    int b = blockIdx.x;
    if (b >= B_seq) return;
    int lane = threadIdx.x;
    const DFlash2SelectParams* sp_b = sel_params ? (sel_params + b) : nullptr;
    float softcap = (sp_b && sp_b->softcap > 0.0f) ? sp_b->softcap : 30.0f;
    float inv_temp = sp_b ? sp_b->inv_temp : 0.0f;
    float top_p = sp_b ? sp_b->top_p : 1.0f;
    int top_k = sp_b ? sp_b->top_k : 0;

    int32_t pred = d_anchor_toks[b];
    const float* tv_b = top_vals + (int64_t)b * nd * 16;
    const int32_t* ti_b = top_ids + (int64_t)b * nd * 16;
    const __hip_bfloat16* hs_b = h_sel + (int64_t)b * nd * rank;
    int32_t* ot_b = out_toks + (int64_t)b * nd;
    DraftTokenDist* oq_b = out_q ? (out_q + (int64_t)b * nd) : nullptr;

    for (int pos = 0; pos < nd; ++pos) {
        const __hip_bfloat16* hp = hs_b + (int64_t)pos * rank;
        const __hip_bfloat16* pp = pred_cb + (int64_t)pred * rank;
        float vals[16];
        float base_vals[16];
        int32_t ids[16];
        float max_s = -3.402823466e38f;
        float max_base = -3.402823466e38f;

        if (rank == 256 && warpSize == 64) {
            uint2 hv = reinterpret_cast<const uint2*>(hp)[lane];
            uint2 pv = reinterpret_cast<const uint2*>(pp)[lane];
            float2 h01 = bf16x2_u32_to_f32x2(hv.x);
            float2 h23 = bf16x2_u32_to_f32x2(hv.y);
            float2 p01 = bf16x2_u32_to_f32x2(pv.x);
            float2 p23 = bf16x2_u32_to_f32x2(pv.y);
            float hp0 = h01.x * p01.x;
            float hp1 = h01.y * p01.y;
            float hp2 = h23.x * p23.x;
            float hp3 = h23.y * p23.y;
            for (int k = 0; k < 16; ++k) {
                int32_t cid = ti_b[pos * 16 + k];
                uint2 sv = reinterpret_cast<const uint2*>(succ_cb + (int64_t)cid * 256)[lane];
                float2 s01 = bf16x2_u32_to_f32x2(sv.x);
                float2 s23 = bf16x2_u32_to_f32x2(sv.y);
                float dot = warp_reduce_sum(fmaf(hp0, s01.x, fmaf(hp1, s01.y, fmaf(hp2, s23.x, hp3 * s23.y))));
                if (lane == 0) {
                    ids[k] = cid;
                    float base_l = tv_b[pos * 16 + k];
                    float base_sc = tanhf(base_l / softcap) * softcap;
                    base_vals[k] = base_sc;
                    if (base_sc > max_base) max_base = base_sc;
                    float s = tanhf((base_l + dot) / softcap) * softcap;
                    vals[k] = s;
                    if (s > max_s) max_s = s;
                }
            }
        } else {
            for (int k = 0; k < 16; ++k) {
                int32_t cid = ti_b[pos * 16 + k];
                const __hip_bfloat16* sp = succ_cb + (int64_t)cid * rank;
                float dot = 0.0f;
                for (int r = lane; r < rank; r += warpSize) {
                    dot = fmaf(__bfloat162float(hp[r]) * __bfloat162float(pp[r]), __bfloat162float(sp[r]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    ids[k] = cid;
                    float base_l = tv_b[pos * 16 + k];
                    float base_sc = tanhf(base_l / softcap) * softcap;
                    base_vals[k] = base_sc;
                    if (base_sc > max_base) max_base = base_sc;
                    float s = tanhf((base_l + dot) / softcap) * softcap;
                    vals[k] = s;
                    if (s > max_s) max_s = s;
                }
            }
        }

        int32_t chosen = 0;
        if (lane == 0) {
            float eff_inv_t = (inv_temp > 0.0f) ? inv_temp : 1.0f;
            float pre_sum = 0.0f;
            for (int k = 0; k < 16; ++k) pre_sum += expf((base_vals[k] - max_base) * eff_inv_t);
            float pre_conf = 1.0f / fmaxf(pre_sum, 1e-20f);
            for (int i = 1; i < 16; ++i) {
                float kv = vals[i];
                int32_t ki = ids[i];
                int j = i - 1;
                while (j >= 0 && (vals[j] < kv || (vals[j] == kv && ids[j] > ki))) {
                    vals[j + 1] = vals[j];
                    ids[j + 1] = ids[j];
                    --j;
                }
                vals[j + 1] = kv;
                ids[j + 1] = ki;
            }
            chosen = ids[0];
            if (inv_temp > 0.0f) {
                int keep = (top_k > 0 && top_k < 16) ? top_k : 16;
                float sum_w = 0.0f;
                for (int k = 0; k < keep; ++k) {
                    vals[k] = expf((vals[k] - max_s) * inv_temp);
                    sum_w += vals[k];
                }
                if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
                    float cum = 0.0f;
                    int cut = keep;
                    for (int k = 0; k < keep; ++k) {
                        cum += vals[k] / sum_w;
                        if (cum >= top_p) { cut = k + 1; break; }
                    }
                    keep = cut;
                    sum_w = 0.0f;
                    for (int k = 0; k < keep; ++k) sum_w += vals[k];
                }
                float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;
                float u = sp_b ? sp_b->u[pos] : 0.0f;
                float acc = 0.0f;
                bool picked = false;
                chosen = ids[keep - 1];
                for (int k = 0; k < keep; ++k) {
                    float p = vals[k] * inv_sum;
                    if (oq_b) { oq_b[pos].probs[k] = p; oq_b[pos].ids[k] = ids[k]; }
                    acc += p;
                    if (!picked && u < acc) { chosen = ids[k]; picked = true; }
                }
                if (oq_b) { oq_b[pos].count = keep; oq_b[pos].pre_conf = pre_conf; }
            } else if (oq_b) {
                oq_b[pos].count = 1;
                oq_b[pos].ids[0] = chosen;
                oq_b[pos].probs[0] = 1.0f;
                oq_b[pos].pre_conf = pre_conf;
            }
            ot_b[pos] = chosen;
        }
        pred = __shfl(chosen, 0);
    }
}

void launch_dflash2_select_path_batched(
    const int32_t* d_anchor_toks, const float* top_vals, const int32_t* top_ids,
    const __hip_bfloat16* h_sel, const __hip_bfloat16* pred_cb, const __hip_bfloat16* succ_cb,
    int32_t* out_toks, int B_seq, int nd, int rank, hipStream_t stream,
    const DFlash2SelectParams* sel_params, DraftTokenDist* out_q)
{
    hipLaunchKernelGGL(dflash2_select_path_batched_kernel, dim3(B_seq), dim3(has_wave64() ? 64 : 32), 0, stream,
                       d_anchor_toks, top_vals, top_ids, h_sel, pred_cb, succ_cb,
                       out_toks, B_seq, nd, rank, sel_params, out_q);
}

__global__ void reset_conv_states_slot_kernel(
    __hip_bfloat16* const* __restrict__ ptrs,
    int slot_id, int kv_dim, int D, int n_visits)
{
    int v = blockIdx.x;
    int kind = blockIdx.y;
    if (v >= n_visits || kind >= 4) return;
    int len = (kind < 2) ? (3 * kv_dim) : (3 * D);
    __hip_bfloat16* dst = ptrs[v * 4 + kind] + (int64_t)slot_id * len;
    int len8 = len >> 3;
    uint4* dst8 = reinterpret_cast<uint4*>(dst);
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int i = threadIdx.x; i < len8; i += blockDim.x) {
        dst8[i] = z;
    }
    int tail = len8 << 3;
    for (int i = tail + threadIdx.x; i < len; i += blockDim.x) {
        dst[i] = __float2bfloat16(0.0f);
    }
}

void launch_reset_conv_states_slot(
    __hip_bfloat16* const* d_ptrs, int slot_id, int kv_dim, int D, int n_visits, hipStream_t stream)
{
    if (n_visits <= 0) return;
    hipLaunchKernelGGL(reset_conv_states_slot_kernel, dim3(n_visits, 4), dim3(256), 0, stream,
                       d_ptrs, slot_id, kv_dim, D, n_visits);
}

}
