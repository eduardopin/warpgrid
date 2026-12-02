#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

// Dequantize row-wise FP8 E4M3 weights [rows, cols] + per-row float scales [rows] -> BF16 [rows, cols].
// Used in --low-mem mode so prefill runs on cuBLAS BF16 Tensor Cores via a shared scratch matrix
// without keeping duplicate BF16 copies of dense projections in VRAM.
void launch_dequant_fp8_rowwise_to_bf16(
    const uint8_t* w_fp8,
    const float* w_sc,
    __nv_bfloat16* out,
    int rows, int cols,
    cudaStream_t stream);

// Dequantize one Q3_G64 expert matrix [rows, cols] -> BF16 [rows, cols].
// Layout matches scripts/quantize_q2.py and src/metal/kernels.metal:
//   w_lo: [E, rows, cols/4] U8 (2-bit LSBs, 4 vals/byte)
//   w_hi: [E, rows, cols/8] U8 (1-bit MSB, 8 vals/byte)
//   w_sc: [E, rows, cols/64] F16
//   w_mn: [E, rows, cols/64] F16
void launch_dequant_q3_matrix(
    const uint8_t* w_lo,
    const uint8_t* w_hi,
    const __half* w_sc,
    const __half* w_mn,
    int expert_idx,
    __nv_bfloat16* out,
    int rows, int cols,
    cudaStream_t stream);

// Dequantize one Q2_G64 expert matrix [rows, cols] -> BF16 [rows, cols].
//   w_u8: [E, rows, cols/4] U8 (2-bit vals, 4 vals/byte)
//   w_sc: [E, rows, cols/64] F16
//   w_mn: [E, rows, cols/64] F16
void launch_dequant_q2_matrix(
    const uint8_t* w_u8,
    const __half* w_sc,
    const __half* w_mn,
    int expert_idx,
    __nv_bfloat16* out,
    int rows, int cols,
    cudaStream_t stream);

// VRAM-resident Q3_G64 MoE forward (decode & small-batch T=1..N).
void launch_moe_q3(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w13_lo,
    const uint8_t* w13_hi,
    const __half* w13_scale,
    const __half* w13_min,
    const uint8_t* w2_lo,
    const uint8_t* w2_hi,
    const __half* w2_scale,
    const __half* w2_min,
    float* act_scratch,   // [T * K * inter]
    __nv_bfloat16* out,   // [T, D]
    int T, int D, int inter, int K,
    float gate_cap, float up_cap,
    cudaStream_t stream);

// VRAM-resident Q2_G64 MoE forward (decode & small-batch T=1..N).
void launch_moe_q2(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w13_u8,
    const __half* w13_scale,
    const __half* w13_min,
    const uint8_t* w2_u8,
    const __half* w2_scale,
    const __half* w2_min,
    float* act_scratch,   // [T * K * inter]
    __nv_bfloat16* out,   // [T, D]
    int T, int D, int inter, int K,
    float gate_cap, float up_cap,
    cudaStream_t stream);

// Single-expert quantized MoE forward (for TierManager VRAM cache slots & double-buffered PCIe staging).
// Processes M tokens indexed by tok_idx[0..M-1] with router weights gammas[0..M-1],
// accumulating the expert's output into out_fp32[tok_idx[m], 0..D-1] via atomicAdd.
// Expert weight pointers point directly to the single expert (no expert_idx stride).
void launch_moe_single_expert_q3(
    const __nv_bfloat16* x,       // [T, D]
    const int32_t* tok_idx,       // [M]
    const float* gammas,          // [M]
    const uint8_t* w13_lo,        // [2*inter, D/4]
    const uint8_t* w13_hi,        // [2*inter, D/8]
    const __half* w13_scale,      // [2*inter, D/64]
    const __half* w13_min,        // [2*inter, D/64]
    const uint8_t* w2_lo,         // [D, inter/4]
    const uint8_t* w2_hi,         // [D, inter/8]
    const __half* w2_scale,       // [D, inter/64]
    const __half* w2_min,         // [D, inter/64]
    float* act_scratch,           // [M * inter]
    float* out_fp32,              // [T, D]
    int M, int D, int inter,
    float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_single_expert_q2(
    const __nv_bfloat16* x,
    const int32_t* tok_idx,
    const float* gammas,
    const uint8_t* w13_u8,        // [2*inter, D/4]
    const __half* w13_scale,      // [2*inter, D/64]
    const __half* w13_min,        // [2*inter, D/64]
    const uint8_t* w2_u8,         // [D, inter/4]
    const __half* w2_scale,       // [D, inter/64]
    const __half* w2_min,         // [D, inter/64]
    float* act_scratch,           // [M * inter]
    float* out_fp32,              // [T, D]
    int M, int D, int inter,
    float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_single_expert_nvfp4(
    const __nv_bfloat16* x,
    const int32_t* tok_idx,
    const float* gammas,
    const uint8_t* w13_u8,        // [2*inter, D/2]
    const uint8_t* w13_scale,     // [2*inter, D/16] E4M3
    float w13_gscale,             // amax / denom
    const uint8_t* w2_u8,         // [D, inter/2]
    const uint8_t* w2_scale,      // [D, inter/16] E4M3
    float w2_gscale,
    float* act_scratch,           // [M * inter]
    float* out_fp32,              // [T, D]
    int M, int D, int inter,
    float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_single_expert_mxfp8(
    const __nv_bfloat16* x,
    const int32_t* tok_idx,
    const float* gammas,
    const uint8_t* w13_u8,        // [2*inter, D] E4M3
    const uint8_t* w13_scale,     // [2*inter, D/32] UE8M0
    const uint8_t* w2_u8,         // [D, inter] E4M3
    const uint8_t* w2_scale,      // [D, inter/32] UE8M0
    float* act_scratch,           // [M * inter]
    float* out_fp32,              // [T, D]
    int M, int D, int inter,
    float gate_cap, float up_cap,
    cudaStream_t stream);

// Add FP32 buffer into FP32 destination (used to merge CPU-computed cold expert outputs into GPU out_fp32).
void launch_add_fp32_inplace(
    float* dst,
    const float* src,
    int n,
    cudaStream_t stream);

} // namespace ink
