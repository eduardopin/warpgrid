#pragma once

#include <cmath>
#include <cstddef>

namespace ink {

enum class RocmArchFamily {
    Unknown,
    CDNA2,
    CDNA3,
    CDNA4,
    RDNA2,
    RDNA3,
    RDNA4,
};

struct RocmArchInfo {
    RocmArchFamily family = RocmArchFamily::Unknown;
    int wave_size = 0;
    bool has_mfma_bf16 = false;
    bool has_mfma_fp8 = false;
    bool has_wmma_bf16 = false;
    bool has_wmma_fp8 = false;
    bool has_fp8_native = false;
    int lds_per_cu_kb = 0;
    int recommended_block_threads = 0;
    // RDNA 3.5 (gfx1150 Strix Point, gfx1151 Strix Halo / Radeon 8060S, gfx1152 Krackan Point): same
    // Wave32 + WMMA BF16 ISA as RDNA3, so it shares the RDNA3 family and kernels.
    bool is_rdna35 = false;
    // Integrated GPU sharing system RAM (Phoenix / Hawk Point gfx1103 and every RDNA 3.5 part).
    bool is_apu = false;
};

inline bool rocm_arch_token_is(const char* arch, const char* expected) {
    if (!arch || !expected) return false;
    std::size_t i = 0;
    while (expected[i] != '\0') {
        if (arch[i] != expected[i]) return false;
        ++i;
    }
    return arch[i] == '\0' || arch[i] == ':';
}

inline RocmArchInfo parse_rocm_arch(const char* arch) {
    RocmArchInfo info{};

    if (rocm_arch_token_is(arch, "gfx90a")) {
        info.family = RocmArchFamily::CDNA2;
        info.wave_size = 64;
        info.has_mfma_bf16 = true;
        info.lds_per_cu_kb = 64;
    } else if (rocm_arch_token_is(arch, "gfx940") ||
               rocm_arch_token_is(arch, "gfx941") ||
               rocm_arch_token_is(arch, "gfx942")) {
        info.family = RocmArchFamily::CDNA3;
        info.wave_size = 64;
        info.has_mfma_bf16 = true;
        info.has_mfma_fp8 = true;
        info.has_fp8_native = true;
        info.lds_per_cu_kb = 64;
    } else if (rocm_arch_token_is(arch, "gfx950")) {
        info.family = RocmArchFamily::CDNA4;
        info.wave_size = 64;
        info.has_mfma_bf16 = true;
        info.has_mfma_fp8 = true;
        info.has_fp8_native = true;
        info.lds_per_cu_kb = 160;
    } else if (rocm_arch_token_is(arch, "gfx1030") ||
               rocm_arch_token_is(arch, "gfx1031") ||
               rocm_arch_token_is(arch, "gfx1032")) {
        info.family = RocmArchFamily::RDNA2;
        info.wave_size = 32;
        info.lds_per_cu_kb = 64;
    } else if (rocm_arch_token_is(arch, "gfx1100") ||
               rocm_arch_token_is(arch, "gfx1101") ||
               rocm_arch_token_is(arch, "gfx1102") ||
               rocm_arch_token_is(arch, "gfx1103")) {
        info.family = RocmArchFamily::RDNA3;
        info.wave_size = 32;
        info.has_wmma_bf16 = true;
        info.lds_per_cu_kb = 64;
        info.is_apu = rocm_arch_token_is(arch, "gfx1103");
    } else if (rocm_arch_token_is(arch, "gfx1150") ||
               rocm_arch_token_is(arch, "gfx1151") ||
               rocm_arch_token_is(arch, "gfx1152")) {
        info.family = RocmArchFamily::RDNA3;
        info.wave_size = 32;
        info.has_wmma_bf16 = true;
        info.lds_per_cu_kb = 64;
        info.is_rdna35 = true;
        info.is_apu = true;
    } else if (rocm_arch_token_is(arch, "gfx1200") ||
               rocm_arch_token_is(arch, "gfx1201")) {
        info.family = RocmArchFamily::RDNA4;
        info.wave_size = 32;
        info.has_wmma_bf16 = true;
        info.has_wmma_fp8 = true;
        info.has_fp8_native = true;
        info.lds_per_cu_kb = 64;
    }

    if (info.family != RocmArchFamily::Unknown) {
        info.recommended_block_threads = 256;
    }
    return info;
}

inline const char* rocm_arch_family_name(RocmArchFamily family) {
    switch (family) {
        case RocmArchFamily::CDNA2: return "CDNA2";
        case RocmArchFamily::CDNA3: return "CDNA3";
        case RocmArchFamily::CDNA4: return "CDNA4";
        case RocmArchFamily::RDNA2: return "RDNA2";
        case RocmArchFamily::RDNA3: return "RDNA3";
        case RocmArchFamily::RDNA4: return "RDNA4";
        default: return "Unknown";
    }
}

}  // namespace ink

#if defined(__AMDGCN_WAVEFRONT_SIZE)
#define WG_ROCM_WAVE_SIZE __AMDGCN_WAVEFRONT_SIZE
#define WG_ROCM_IS_WAVE32 (__AMDGCN_WAVEFRONT_SIZE == 32)
#elif defined(__HIP_DEVICE_COMPILE__)
#define WG_ROCM_WAVE_SIZE warpSize
#define WG_ROCM_IS_WAVE32 (warpSize == 32)
#else
// Host-only users should use parse_rocm_arch().  A nonzero fallback also keeps
// HIP's host compilation pass free of constant divide-by-zero expressions.
#define WG_ROCM_WAVE_SIZE 64
#define WG_ROCM_IS_WAVE32 0
#endif

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__)
#define WG_ROCM_IS_RDNA 1
#else
#define WG_ROCM_IS_RDNA 0
#endif

#if defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || \
    defined(__gfx942__) || defined(__gfx950__)
#define WG_ROCM_HAS_MFMA 1
#else
#define WG_ROCM_HAS_MFMA 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__)
#define WG_ROCM_HAS_WMMA 1
#else
#define WG_ROCM_HAS_WMMA 0
#endif

#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || \
    defined(__gfx950__)
#define WG_ROCM_HAS_FP8_MFMA 1
#else
#define WG_ROCM_HAS_FP8_MFMA 0
#endif

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
namespace ink {

template <typename T>
__device__ __forceinline__ T wg_shfl_xor(T value, int lane_mask) {
    return __shfl_xor(value, lane_mask, WG_ROCM_WAVE_SIZE);
}

template <typename T>
__device__ __forceinline__ T wg_wave_reduce_sum(T value) {
    for (int offset = WG_ROCM_WAVE_SIZE >> 1; offset > 0; offset >>= 1) {
        value += __shfl_down(value, offset, WG_ROCM_WAVE_SIZE);
    }
    return value;
}

__device__ __forceinline__ float wg_wave_reduce_max(float value) {
    for (int offset = WG_ROCM_WAVE_SIZE >> 1; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down(value, offset, WG_ROCM_WAVE_SIZE));
    }
    return value;
}

}  // namespace ink
#endif
