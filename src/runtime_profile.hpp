#pragma once
#include <string>

namespace ink {

// Static runtime profile, filled ONCE at server startup (never touched on the decode/prefill path).
// Zero / empty values mean "not reported by this backend" and render as "—" on the dashboard.
struct RuntimeProfile {
    // KV compression & memory (ratio and bytes/token describe the context-scaling KV cache vs a BF16 baseline)
    std::string kv_format;
    double kv_compression_ratio = 0.0;
    double kv_bytes_per_token = 0.0;
    double kv_total_mib = 0.0;
    std::string weight_format;
    double model_load_s = 0.0;
    // Hardware & startup calibration
    std::string gpu_name;
    double vram_total_mib = 0.0;
    bool low_mem = false;
    bool hybrid_moe = false;
    bool unified_memory = false;
    int vram_expert_slots = 0;
    int total_experts = 0;
    double cal_h2d_ms = 0.0;
    double cal_cpu_m1_ms = 0.0;
    double cal_cpu_m4_ms = 0.0;
    int cpu_pcie_threshold = 0;
    bool parallel_cpu_split = false;
    int cpu_threads = 0;
    std::string cpu_isa;
    int prefix_snapshots = 0;
    bool ssd_cache_enabled = false;
    int ssd_cache_dirs = 0;
    // Hardware device route profile (multi-arch dispatch metadata)
    std::string device_route_name;
};

// Deterministic hardware-to-kernel routing profile (inspired by ninfer-all / LMDeploy).
// Separates Ada (sm_89), Hopper (sm_90), and Blackwell (sm_120/sm_121) FP8/FP4 paths
// cleanly so Hopper datacenter GPUs get native FP8 while Blackwell unlocks NVFP4 TC.
struct DeviceRouteProfile {
    std::string backend;          // "cuda", "rocm", "metal", "vulkan", "cpu"
    std::string arch_id;          // e.g. "sm_89", "sm_90a", "sm_121a", "gfx950", "metal4"
    std::string route_name;       // human-readable route label
    bool supports_fp8_tc = false;
    bool supports_nvfp4_tc = false;
    bool supports_bf16_tc = false;
    bool supports_cuda_graphs = false;
    bool supports_peer_vram = false;
    int recommended_chunk = 512;
    int max_verify_batch = 16;
    std::string preferred_kv_format = "fp8";
};

inline DeviceRouteProfile resolve_cuda_route_profile(int cc_major, int cc_minor, double vram_gib = 0.0) {
    DeviceRouteProfile p;
    p.backend = "cuda";
    p.arch_id = "sm_" + std::to_string(cc_major * 10 + cc_minor);
    p.supports_cuda_graphs = (cc_major >= 7);
    p.supports_peer_vram = (cc_major >= 7);
    p.supports_bf16_tc = (cc_major >= 8);
    if (cc_major >= 10) {
        p.route_name = (cc_major == 12 && cc_minor == 1) ? "blackwell-gb10-unified" : "blackwell-nvfp4-tc";
        p.supports_fp8_tc = true;
        p.supports_nvfp4_tc = true;
        p.recommended_chunk = (vram_gib > 0.0 && vram_gib < 24.0) ? 1024 : 4096;
        p.max_verify_batch = 64;
        p.preferred_kv_format = "fp8";
    } else if (cc_major == 9) {
        p.route_name = "hopper-fp8-wgmma";
        p.supports_fp8_tc = true;
        p.supports_nvfp4_tc = false;
        p.recommended_chunk = 4096;
        p.max_verify_batch = 64;
        p.preferred_kv_format = "fp8";
    } else if (cc_major == 8 && cc_minor >= 9) {
        p.route_name = (vram_gib > 0.0 && vram_gib <= 8.5) ? "ada-smallbox-hybrid" : "ada-fp8-tc";
        p.supports_fp8_tc = true;
        p.supports_nvfp4_tc = false;
        p.recommended_chunk = (vram_gib > 0.0 && vram_gib <= 8.5) ? 512 : 2048;
        p.max_verify_batch = (vram_gib > 0.0 && vram_gib <= 8.5) ? 8 : 32;
        p.preferred_kv_format = (vram_gib > 0.0 && vram_gib <= 8.5) ? "int4_bms" : "fp8";
    } else if (cc_major == 8) {
        p.route_name = "ampere-bf16-tc";
        p.supports_fp8_tc = false;
        p.supports_nvfp4_tc = false;
        p.recommended_chunk = (vram_gib > 0.0 && vram_gib <= 12.5) ? 512 : 2048;
        p.max_verify_batch = 16;
        p.preferred_kv_format = "fp8";
    } else {
        p.route_name = "legacy-cuda-fp16";
        p.recommended_chunk = 512;
        p.max_verify_batch = 8;
        p.preferred_kv_format = "fp16";
    }
    return p;
}

inline DeviceRouteProfile resolve_rocm_route_profile(const std::string& gfx_arch) {
    DeviceRouteProfile p;
    p.backend = "rocm";
    p.arch_id = gfx_arch.empty() ? "gfx_unknown" : gfx_arch;
    p.supports_cuda_graphs = true;
    p.supports_bf16_tc = true;
    if (gfx_arch.rfind("gfx95", 0) == 0) {
        p.route_name = "cdna4-fp8-mfma";
        p.supports_fp8_tc = true;
        p.supports_nvfp4_tc = true;
        p.recommended_chunk = 4096;
        p.max_verify_batch = 64;
    } else if (gfx_arch.rfind("gfx94", 0) == 0) {
        p.route_name = "cdna3-fp8-mfma";
        p.supports_fp8_tc = true;
        p.recommended_chunk = 4096;
        p.max_verify_batch = 64;
    } else if (gfx_arch.rfind("gfx12", 0) == 0) {
        p.route_name = "rdna4-wmma-fp8";
        p.supports_fp8_tc = true;
        p.recommended_chunk = 2048;
        p.max_verify_batch = 32;
    } else {
        p.route_name = "rdna3-wave32-portable";
        p.recommended_chunk = 1024;
        p.max_verify_batch = 16;
    }
    return p;
}

inline DeviceRouteProfile resolve_metal_route_profile(int metal_major, double unified_ram_gib = 0.0) {
    DeviceRouteProfile p;
    p.backend = "metal";
    p.arch_id = (metal_major >= 4) ? "metal4" : "metal3";
    p.supports_bf16_tc = true;
    p.supports_fp8_tc = (metal_major >= 4);
    p.route_name = (metal_major >= 4)
                       ? ((unified_ram_gib > 0.0 && unified_ram_gib <= 24.0) ? "metal4-smallbox" : "metal4-mpp-matmul2d")
                       : ((unified_ram_gib > 0.0 && unified_ram_gib <= 24.0) ? "metal3-smallbox" : "metal3-simdgroup");
    p.recommended_chunk = (unified_ram_gib > 0.0 && unified_ram_gib <= 24.0) ? 512 : 4096;
    p.max_verify_batch = (unified_ram_gib > 0.0 && unified_ram_gib <= 24.0) ? 4 : 64;
    p.preferred_kv_format = (unified_ram_gib > 0.0 && unified_ram_gib <= 24.0) ? "int4_bms" : "fp8";
    return p;
}

} // namespace ink
