#pragma once
// DeepSeek-V4-Flash-0731 Precision-First 3-Tier MoE Expert Manager (AMD ROCm / HIP).
//
// Matches official DeepSeek-V4 MoE execution semantics:
//   - Tier 1: VRAM Hot Expert LFU Pool (contiguous buffer, LFU-aged LRU policy, double-buffered PCIe staging)
//   - Tier 2: Bounded Pinned Host RAM LRU with CPU FP32 fallback
//   - Tier 3: NVMe pread per-layer shards via pre-resolved SafetensorsFile::ResolvedSlice
//   - Single FP32 accumulator across all experts (zero BF16 truncation between routed experts)
//   - Zero silent precision downgrade: native MXFP4 (I8 packed E2M1 + F8_E8M0 scales)
#include "models/deepseek_v4/config.hpp"
#include "models/deepseek_v4/cpu_model.hpp"
#include "models/deepseek_v4/rocm/kernels.hpp"
#include "safetensors.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct DeepSeekV4TierStats {
    uint64_t total_expert_calls = 0;
    uint64_t vram_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t nvme_misses = 0;
    uint64_t vram_promotions = 0;
    uint64_t cpu_executions = 0;
    uint64_t pcie_streams = 0;
    int vram_slots = 0;
    int ram_slots = 0;
};

// Self-contained LFU-aged LRU admission and replacement policy for ROCm build.
// Implements exact decay_period, decay, rank, and hysteresis-based select_slot without CUDA dependencies.
struct DsV4LfuAgedLruPolicy {
    static uint64_t decay_period(int num_slots) {
        return std::max<uint64_t>(256u, static_cast<uint64_t>(std::max(0, num_slots)) * 4u);
    }

    static void decay(std::vector<uint32_t>& hit_counts) {
        for (auto& count : hit_counts) count >>= 1;
    }

    static uint64_t rank(uint64_t frequency_score, uint64_t last_step, int num_slots) {
        const uint64_t weight = static_cast<uint64_t>(std::max(1, num_slots));
        const uint64_t limit = std::numeric_limits<uint64_t>::max();
        if (frequency_score > (limit - last_step) / weight) return limit;
        return frequency_score * weight + last_step;
    }

    template <typename IsOccupied, typename ScoreAt, typename LastStepAt>
    static int select_slot(int num_slots, uint64_t candidate_score, uint64_t now,
                           IsOccupied is_occupied, ScoreAt score_at, LastStepAt last_step_at) {
        if (num_slots <= 0) return -1;
        int victim = -1;
        uint64_t best_rank = std::numeric_limits<uint64_t>::max();
        uint64_t best_step = std::numeric_limits<uint64_t>::max();
        for (int s = 0; s < num_slots; ++s) {
            if (!is_occupied(s)) return s;
            const uint64_t last = last_step_at(s);
            const uint64_t candidate_rank = rank(score_at(s), last, num_slots);
            if (candidate_rank < best_rank ||
                (candidate_rank == best_rank && last < best_step)) {
                best_rank = candidate_rank;
                best_step = last;
                victim = s;
            }
        }

        if (victim < 0) return -1;
        const uint64_t victim_score = score_at(victim);
        if (best_step == 0) return candidate_score >= victim_score ? victim : -1;

        const uint64_t admission_rank = rank(candidate_score, now, num_slots);
        const uint64_t hysteresis = 3u * static_cast<uint64_t>(std::max(1, num_slots));
        const uint64_t threshold = (best_rank > std::numeric_limits<uint64_t>::max() - hysteresis)
                                     ? std::numeric_limits<uint64_t>::max()
                                     : best_rank + hysteresis;
        return admission_rank > threshold ? victim : -1;
    }
};

// Pure host FP32 reference calculation for an MXFP4 routed expert.
// Usable without GPU and as a CPU fallback when VRAM/PCIe are saturated.
inline void dsv4_cpu_mxfp4_expert_accum(
    const float* x_f32,
    const uint8_t* blob,
    const DeepSeekV4ExpertLayout& layout,
    float route_weight,
    float swiglu_limit,
    float* out_f32)
{
    const int D = layout.hidden_size;
    const int I = layout.moe_inter;
    const int half_D = D / 2;
    const int sk_D = D / 32;
    const int half_I = I / 2;
    const int sk_I = I / 32;

    const uint8_t* w1_data  = blob + layout.off_w1;
    const uint8_t* w1_scale = blob + layout.off_w1_sc;
    const uint8_t* w3_data  = blob + layout.off_w3;
    const uint8_t* w3_scale = blob + layout.off_w3_sc;
    const uint8_t* w2_data  = blob + layout.off_w2;
    const uint8_t* w2_scale = blob + layout.off_w2_sc;

    std::vector<float> act((size_t)I);

    for (int i = 0; i < I; ++i) {
        const uint8_t* r1 = w1_data + (size_t)i * (size_t)half_D;
        const uint8_t* sc1 = w1_scale + (size_t)i * (size_t)sk_D;
        const uint8_t* r3 = w3_data + (size_t)i * (size_t)half_D;
        const uint8_t* sc3 = w3_scale + (size_t)i * (size_t)sk_D;

        double g_acc = 0.0;
        double u_acc = 0.0;

        for (int bk = 0; bk < sk_D; ++bk) {
            float s1 = dsv4_math::e8m0_to_f32(sc1[bk]);
            float s3 = dsv4_math::e8m0_to_f32(sc3[bk]);
            double blk_g = 0.0;
            double blk_u = 0.0;
            int c0 = bk * 32;
            for (int j = 0; j < 32; j += 2) {
                uint8_t p1 = r1[(c0 + j) >> 1];
                uint8_t p3 = r3[(c0 + j) >> 1];
                float x0 = x_f32[c0 + j];
                float x1 = x_f32[c0 + j + 1];

                float b1_0 = dsv4_math::fp4_e2m1_to_f32(p1 & 0x0Fu);
                float b1_1 = dsv4_math::fp4_e2m1_to_f32((p1 >> 4) & 0x0Fu);
                float b3_0 = dsv4_math::fp4_e2m1_to_f32(p3 & 0x0Fu);
                float b3_1 = dsv4_math::fp4_e2m1_to_f32((p3 >> 4) & 0x0Fu);

                blk_g += (double)b1_0 * (double)x0 + (double)b1_1 * (double)x1;
                blk_u += (double)b3_0 * (double)x0 + (double)b3_1 * (double)x1;
            }
            g_acc += blk_g * (double)s1;
            u_acc += blk_u * (double)s3;
        }

        float g = (float)g_acc;
        float u = (float)u_acc;
        if (swiglu_limit > 0.0f) {
            u = std::clamp(u, -swiglu_limit, swiglu_limit);
            g = std::min(g, swiglu_limit);
        }
        // Official DeepSeek-V4-Flash-0731 semantics (inference/model.py:609-611):
        // route_weight is applied in FP32 before BF16 cast prior to w2 down-projection.
        float h = dsv4_math::silu_f32(g) * u * route_weight;
        act[(size_t)i] = dsv4_math::round_bf16(h);
    }

    for (int d = 0; d < D; ++d) {
        const uint8_t* r2 = w2_data + (size_t)d * (size_t)half_I;
        const uint8_t* sc2 = w2_scale + (size_t)d * (size_t)sk_I;
        double d_acc = 0.0;

        for (int bk = 0; bk < sk_I; ++bk) {
            float s2 = dsv4_math::e8m0_to_f32(sc2[bk]);
            double blk_d = 0.0;
            int c0 = bk * 32;
            for (int j = 0; j < 32; j += 2) {
                uint8_t p2 = r2[(c0 + j) >> 1];
                float a0 = act[(size_t)(c0 + j)];
                float a1 = act[(size_t)(c0 + j + 1)];
                float b2_0 = dsv4_math::fp4_e2m1_to_f32(p2 & 0x0Fu);
                float b2_1 = dsv4_math::fp4_e2m1_to_f32((p2 >> 4) & 0x0Fu);
                blk_d += (double)b2_0 * (double)a0 + (double)b2_1 * (double)a1;
            }
            d_acc += blk_d * (double)s2;
        }
        out_f32[d] += (float)d_acc;
    }
}

class DeepSeekV4TierManager {
public:
    struct VramSlot {
        int layer = -1;
        int expert = -1;
        uint64_t score = 0;
        uint64_t last_step = 0;
        hipEvent_t done_ev = nullptr;
        hipEvent_t use_done_ev = nullptr;
    };

    struct RamSlot {
        int layer = -1;
        int expert = -1;
        uint64_t last_step = 0;
        hipEvent_t dma_done_ev = nullptr;
    };

    struct ExpertResolvedSlices {
        SafetensorsFile::ResolvedSlice w1;
        SafetensorsFile::ResolvedSlice w1_sc;
        SafetensorsFile::ResolvedSlice w3;
        SafetensorsFile::ResolvedSlice w3_sc;
        SafetensorsFile::ResolvedSlice w2;
        SafetensorsFile::ResolvedSlice w2_sc;
    };

private:
    DeepSeekV4Config cfg_;
    DeepSeekV4ExpertLayout layout_;
    size_t slot_stride_ = 0;
    int num_layers_ = 0;
    int n_routed_experts_ = 0;
    int total_experts_ = 0;

    // Tier 1: VRAM Hot Expert LFU Pool
    int num_vram_slots_ = 0;
    uint8_t* d_vram_pool_ = nullptr;
    std::vector<VramSlot> vram_slots_;
    std::vector<int32_t> slot_of_;     // [total_experts] -> vram slot or -1
    std::vector<uint32_t> hit_counts_; // [total_experts] -> frequency counter
    uint64_t step_counter_ = 0;
    uint64_t decay_period_ = 256;

    // Double-buffered PCIe staging ring
    uint8_t* d_stage_[2] = {nullptr, nullptr};
    uint8_t* h_stage_[2] = {nullptr, nullptr};
    bool h_stage_pinned_[2] = {false, false};
    hipEvent_t stage_done_ev_[2] = {nullptr, nullptr};
    hipEvent_t stage_use_done_ev_[2] = {nullptr, nullptr};
    hipStream_t promo_stream_ = nullptr;
    int stage_toggle_ = 0;

    // Tier 2: Bounded Host RAM LRU Pool
    int num_ram_slots_ = 0;
    uint8_t* ram_pool_ = nullptr;
    bool ram_pool_pinned_ = false;
    std::vector<RamSlot> ram_slots_;
    std::vector<int32_t> ram_slot_of_; // [total_experts] -> ram slot or -1

    // Tier 3: Pre-resolved Safetensors Slices
    std::vector<ExpertResolvedSlices> resolved_;

    // Host scratch for CPU fallback
    std::vector<float> h_x_f32_;
    std::vector<float> h_cpu_accum_;
    float* d_cpu_accum_ = nullptr;

    DeepSeekV4TierStats stats_{};
    bool initialized_ = false;

    int flat_idx(int layer, int eid) const {
        return layer * n_routed_experts_ + eid;
    }

    uint8_t* slot_ptr(int slot) const {
        return d_vram_pool_ + (size_t)slot * slot_stride_;
    }

    uint8_t* ram_ptr(int slot) const {
        return ram_pool_ + (size_t)slot * slot_stride_;
    }

public:
    DeepSeekV4TierManager() = default;
    ~DeepSeekV4TierManager() { destroy(); }

    DeepSeekV4TierManager(const DeepSeekV4TierManager&) = delete;
    DeepSeekV4TierManager& operator=(const DeepSeekV4TierManager&) = delete;

    static void build_expert_blob(
        const SafetensorsFile& sf,
        int layer,
        int eid,
        uint8_t* dst_blob,
        const DeepSeekV4ExpertLayout& layout)
    {
        const std::string p = "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(eid) + ".";
        sf.read_slice(p + "w1.weight", 0, dst_blob + layout.off_w1, layout.len_w1);
        sf.read_slice(p + "w1.scale",  0, dst_blob + layout.off_w1_sc, layout.len_w1_sc);
        sf.read_slice(p + "w3.weight", 0, dst_blob + layout.off_w3, layout.len_w3);
        sf.read_slice(p + "w3.scale",  0, dst_blob + layout.off_w3_sc, layout.len_w3_sc);
        sf.read_slice(p + "w2.weight", 0, dst_blob + layout.off_w2, layout.len_w2);
        sf.read_slice(p + "w2.scale",  0, dst_blob + layout.off_w2_sc, layout.len_w2_sc);
    }

    void load_from_nvme(int layer, int eid, uint8_t* dst_blob, bool nocache = true) const {
        int idx = flat_idx(layer, eid);
        const auto& rs = resolved_[(size_t)idx];
        SafetensorsFile::pread_resolved(rs.w1,    0, dst_blob + layout_.off_w1,    layout_.len_w1,    nocache);
        SafetensorsFile::pread_resolved(rs.w1_sc, 0, dst_blob + layout_.off_w1_sc, layout_.len_w1_sc, nocache);
        SafetensorsFile::pread_resolved(rs.w3,    0, dst_blob + layout_.off_w3,    layout_.len_w3,    nocache);
        SafetensorsFile::pread_resolved(rs.w3_sc, 0, dst_blob + layout_.off_w3_sc, layout_.len_w3_sc, nocache);
        SafetensorsFile::pread_resolved(rs.w2,    0, dst_blob + layout_.off_w2,    layout_.len_w2,    nocache);
        SafetensorsFile::pread_resolved(rs.w2_sc, 0, dst_blob + layout_.off_w2_sc, layout_.len_w2_sc, nocache);
    }

    static size_t detect_available_host_ram_bytes() {
#if defined(__linux__)
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (f) {
            char line[256];
            while (std::fgets(line, sizeof(line), f)) {
                unsigned long long kb = 0;
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    std::fclose(f);
                    return (size_t)kb * 1024u;
                }
            }
            std::fclose(f);
        }
#endif
        return 4ULL * 1024ULL * 1024ULL * 1024ULL;
    }

    static void check_hip(hipError_t err, const char* what) {
        if (err != hipSuccess) {
            throw std::runtime_error(std::string(what) + " failed: " + hipGetErrorString(err));
        }
    }

    void init(
        const SafetensorsFile& sf,
        const DeepSeekV4Config& cfg,
        size_t vram_budget_bytes = 0,
        size_t ram_budget_bytes = 0)
    {
        destroy();

        cfg_ = cfg;
        num_layers_ = cfg.num_hidden_layers;
        n_routed_experts_ = cfg.n_routed_experts;
        total_experts_ = num_layers_ * n_routed_experts_;
        layout_ = DeepSeekV4ExpertLayout::make(cfg.hidden_size, cfg.moe_intermediate_size);
        slot_stride_ = layout_.total_bytes;

        // Tier 3: Resolve all expert tensor slices up front
        resolved_.resize((size_t)total_experts_);
        for (int il = 0; il < num_layers_; ++il) {
            for (int e = 0; e < n_routed_experts_; ++e) {
                const std::string p = "layers." + std::to_string(il) + ".ffn.experts." + std::to_string(e) + ".";
                auto& rs = resolved_[(size_t)flat_idx(il, e)];
                rs.w1    = sf.resolve(p + "w1.weight");
                rs.w1_sc = sf.resolve(p + "w1.scale");
                rs.w3    = sf.resolve(p + "w3.weight");
                rs.w3_sc = sf.resolve(p + "w3.scale");
                rs.w2    = sf.resolve(p + "w2.weight");
                rs.w2_sc = sf.resolve(p + "w2.scale");
            }
        }

        // Tier 1: Determine VRAM slot count strictly respecting hardware / explicit budget
        size_t eff_vram_budget = vram_budget_bytes;
        if (eff_vram_budget == 0) {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b > 0) {
                size_t headroom = std::min<size_t>(2ULL * 1024ULL * 1024ULL * 1024ULL, free_b / 5);
                size_t usable = (free_b > headroom) ? (free_b - headroom) : 0;
                eff_vram_budget = std::min<size_t>(usable, (size_t)total_experts_ * slot_stride_);
            } else {
                hipGetLastError();
                eff_vram_budget = (size_t)total_experts_ * slot_stride_;
            }
        }
        num_vram_slots_ = std::min<int>(total_experts_, (int)(eff_vram_budget / slot_stride_));

        if (num_vram_slots_ > 0) {
            check_hip(hipMalloc(&d_vram_pool_, (size_t)num_vram_slots_ * slot_stride_),
                      "hipMalloc DeepSeekV4 Tier 1 VRAM pool");
            vram_slots_.resize((size_t)num_vram_slots_);
            for (int s = 0; s < num_vram_slots_; ++s) {
                check_hip(hipEventCreateWithFlags(&vram_slots_[s].done_ev, hipEventDisableTiming),
                          "hipEventCreate done_ev");
                check_hip(hipEventCreateWithFlags(&vram_slots_[s].use_done_ev, hipEventDisableTiming),
                          "hipEventCreate use_done_ev");
            }
        }

        slot_of_.assign((size_t)total_experts_, -1);
        hit_counts_.assign((size_t)total_experts_, 0);
        decay_period_ = DsV4LfuAgedLruPolicy::decay_period(std::max(1, num_vram_slots_));

        // Staging double buffers
        check_hip(hipStreamCreateWithFlags(&promo_stream_, hipStreamNonBlocking),
                  "hipStreamCreate promo_stream");
        for (int i = 0; i < 2; ++i) {
            check_hip(hipMalloc(&d_stage_[i], slot_stride_), "hipMalloc staging buffer");
            check_hip(hipEventCreateWithFlags(&stage_done_ev_[i], hipEventDisableTiming),
                      "hipEventCreate stage_done_ev");
            check_hip(hipEventCreateWithFlags(&stage_use_done_ev_[i], hipEventDisableTiming),
                      "hipEventCreate stage_use_done_ev");

            hipError_t err = hipHostMalloc((void**)&h_stage_[i], slot_stride_, hipHostMallocPortable);
            if (err == hipSuccess) {
                h_stage_pinned_[i] = true;
            } else {
                hipGetLastError();
                h_stage_[i] = static_cast<uint8_t*>(std::aligned_alloc(64, slot_stride_));
                h_stage_pinned_[i] = false;
                if (!h_stage_[i]) throw std::bad_alloc();
            }
        }

        // If resident mode, preload all experts to VRAM directly
        if (num_vram_slots_ == total_experts_ && total_experts_ > 0) {
            for (int idx = 0; idx < total_experts_; ++idx) {
                int il = idx / n_routed_experts_;
                int eid = idx % n_routed_experts_;
                load_from_nvme(il, eid, h_stage_[0], true);
                check_hip(hipMemcpy(slot_ptr(idx), h_stage_[0], slot_stride_, hipMemcpyHostToDevice),
                          "hipMemcpy resident expert");
                vram_slots_[idx].layer = il;
                vram_slots_[idx].expert = eid;
                vram_slots_[idx].score = 1;
                vram_slots_[idx].last_step = 1;
                slot_of_[idx] = idx;
            }
        }

        // Tier 2: Determine bounded RAM slot count (never exceeds budget or 50% of MemAvailable)
        if (ram_budget_bytes > 0) {
            num_ram_slots_ = std::min<int>(total_experts_, (int)(ram_budget_bytes / slot_stride_));
        } else if (num_vram_slots_ < total_experts_) {
            size_t avail_ram = detect_available_host_ram_bytes();
            size_t auto_ram_budget = avail_ram / 2;
            int remaining = total_experts_ - num_vram_slots_;
            num_ram_slots_ = std::min<int>(remaining, (int)(auto_ram_budget / slot_stride_));
        } else {
            num_ram_slots_ = 0;
        }

        if (num_ram_slots_ > 0) {
            size_t ram_bytes = (size_t)num_ram_slots_ * slot_stride_;
            hipError_t err = hipHostMalloc((void**)&ram_pool_, ram_bytes, hipHostMallocPortable);
            if (err == hipSuccess) {
                ram_pool_pinned_ = true;
            } else {
                hipGetLastError();
                ram_pool_ = static_cast<uint8_t*>(std::aligned_alloc(64, ram_bytes));
                ram_pool_pinned_ = false;
                if (!ram_pool_) throw std::bad_alloc();
            }
            ram_slots_.resize((size_t)num_ram_slots_);
            for (int r = 0; r < num_ram_slots_; ++r) {
                check_hip(hipEventCreateWithFlags(&ram_slots_[r].dma_done_ev, hipEventDisableTiming),
                          "hipEventCreate ram dma_done_ev");
            }
            ram_slot_of_.assign((size_t)total_experts_, -1);
        }

        // Host scratch for CPU fallback
        h_x_f32_.resize((size_t)cfg.hidden_size);
        h_cpu_accum_.resize((size_t)cfg.hidden_size);
        check_hip(hipMalloc(&d_cpu_accum_, (size_t)cfg.hidden_size * sizeof(float)),
                  "hipMalloc CPU accum buffer");

        stats_ = {};
        stats_.vram_slots = num_vram_slots_;
        stats_.ram_slots = num_ram_slots_;
        initialized_ = true;
    }

    void destroy() {
        if (promo_stream_) {
            hipStreamSynchronize(promo_stream_);
            hipStreamDestroy(promo_stream_);
            promo_stream_ = nullptr;
        }

        for (auto& s : vram_slots_) {
            if (s.done_ev) { hipEventDestroy(s.done_ev); s.done_ev = nullptr; }
            if (s.use_done_ev) { hipEventDestroy(s.use_done_ev); s.use_done_ev = nullptr; }
        }
        vram_slots_.clear();

        for (int i = 0; i < 2; ++i) {
            if (stage_done_ev_[i]) { hipEventDestroy(stage_done_ev_[i]); stage_done_ev_[i] = nullptr; }
            if (stage_use_done_ev_[i]) { hipEventDestroy(stage_use_done_ev_[i]); stage_use_done_ev_[i] = nullptr; }
            if (d_stage_[i]) { hipFree(d_stage_[i]); d_stage_[i] = nullptr; }
            if (h_stage_[i]) {
                if (h_stage_pinned_[i]) hipHostFree(h_stage_[i]);
                else std::free(h_stage_[i]);
                h_stage_[i] = nullptr;
            }
            h_stage_pinned_[i] = false;
        }

        if (d_vram_pool_) {
            hipFree(d_vram_pool_);
            d_vram_pool_ = nullptr;
        }

        for (auto& rs : ram_slots_) {
            if (rs.dma_done_ev) { hipEventDestroy(rs.dma_done_ev); rs.dma_done_ev = nullptr; }
        }
        ram_slots_.clear();
        ram_slot_of_.clear();

        if (ram_pool_) {
            if (ram_pool_pinned_) hipHostFree(ram_pool_);
            else std::free(ram_pool_);
            ram_pool_ = nullptr;
        }
        ram_pool_pinned_ = false;

        if (d_cpu_accum_) {
            hipFree(d_cpu_accum_);
            d_cpu_accum_ = nullptr;
        }

        resolved_.clear();
        slot_of_.clear();
        hit_counts_.clear();
        step_counter_ = 0;
        initialized_ = false;
    }

    void execute_layer_experts(
        int layer_id,
        const __hip_bfloat16* d_x,
        const int32_t* h_eids,
        const float* h_ewts,
        int K,
        __hip_bfloat16* d_inter_scratch,
        float* d_accum_f32,
        hipStream_t stream,
        bool use_cpu_fallback = false)
    {
        if (K <= 0) return;

        ++step_counter_;
        if ((step_counter_ % decay_period_) == 0) {
            DsV4LfuAgedLruPolicy::decay(hit_counts_);
            for (auto& vs : vram_slots_) vs.score >>= 1;
        }

        // Deterministic expert execution order: std::sort by expert_id
        std::vector<int> order((size_t)K);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return h_eids[a] < h_eids[b];
        });

        bool host_x_copied = false;
        bool cpu_accum_used = false;

        for (int oi : order) {
            int eid = h_eids[oi];
            float route_weight = h_ewts[oi];
            int flat = flat_idx(layer_id, eid);

            ++stats_.total_expert_calls;
            ++hit_counts_[flat];

            // 1. Check Tier 1 VRAM hit
            int vslot = slot_of_[flat];
            if (vslot >= 0) {
                ++stats_.vram_hits;
                vram_slots_[vslot].last_step = step_counter_;
                vram_slots_[vslot].score++;
                dsv4_mxfp4_expert_swiglu_down_accum(
                    d_x, slot_ptr(vslot), layout_, route_weight, cfg_.swiglu_limit,
                    d_inter_scratch, d_accum_f32, stream);
                hipEventRecord(vram_slots_[vslot].use_done_ev, stream);
                continue;
            }

            // 2. VRAM miss: Check Tier 2 RAM LRU or Tier 3 NVMe
            uint8_t* host_blob = nullptr;
            int rslot = (num_ram_slots_ > 0) ? ram_slot_of_[flat] : -1;
            int hstage_idx = -1;

            if (rslot >= 0) {
                ++stats_.ram_hits;
                ram_slots_[rslot].last_step = step_counter_;
                host_blob = ram_ptr(rslot);
            } else {
                ++stats_.nvme_misses;
                if (num_ram_slots_ > 0) {
                    // Evict oldest RAM slot
                    int victim_ram = 0;
                    uint64_t oldest_step = ram_slots_[0].last_step;
                    for (int r = 0; r < num_ram_slots_; ++r) {
                        if (ram_slots_[r].layer < 0) {
                            victim_ram = r;
                            break;
                        }
                        if (ram_slots_[r].last_step < oldest_step) {
                            oldest_step = ram_slots_[r].last_step;
                            victim_ram = r;
                        }
                    }
                    if (ram_slots_[victim_ram].layer >= 0) {
                        // Ensure any in-flight H2D DMA from this RAM slot finished before overwriting on CPU
                        hipEventSynchronize(ram_slots_[victim_ram].dma_done_ev);
                        int old_flat = flat_idx(ram_slots_[victim_ram].layer, ram_slots_[victim_ram].expert);
                        ram_slot_of_[old_flat] = -1;
                    }
                    rslot = victim_ram;
                    ram_slots_[rslot].layer = layer_id;
                    ram_slots_[rslot].expert = eid;
                    ram_slots_[rslot].last_step = step_counter_;
                    ram_slot_of_[flat] = rslot;
                    host_blob = ram_ptr(rslot);
                    load_from_nvme(layer_id, eid, host_blob, true);
                } else {
                    hstage_idx = stage_toggle_;
                    stage_toggle_ ^= 1;
                    // Ensure previous H2D DMA from h_stage_[hstage_idx] finished before CPU overwrites it
                    hipEventSynchronize(stage_done_ev_[hstage_idx]);
                    host_blob = h_stage_[hstage_idx];
                    load_from_nvme(layer_id, eid, host_blob, true);
                }
            }

            // 3. Execution path: CPU fallback vs GPU (promotion or staging)
            if (use_cpu_fallback) {
                ++stats_.cpu_executions;
                if (!host_x_copied) {
                    std::vector<uint16_t> h_bf16((size_t)layout_.hidden_size);
                    hipMemcpyAsync(h_bf16.data(), d_x, (size_t)layout_.hidden_size * sizeof(__hip_bfloat16),
                                   hipMemcpyDeviceToHost, stream);
                    hipStreamSynchronize(stream);
                    for (int d = 0; d < layout_.hidden_size; ++d) {
                        h_x_f32_[d] = dsv4_math::bf16_to_f32(h_bf16[d]);
                    }
                    std::fill(h_cpu_accum_.begin(), h_cpu_accum_.end(), 0.0f);
                    host_x_copied = true;
                    cpu_accum_used = true;
                }
                dsv4_cpu_mxfp4_expert_accum(
                    h_x_f32_.data(), host_blob, layout_, route_weight, cfg_.swiglu_limit,
                    h_cpu_accum_.data());
                continue;
            }

            // GPU Execution: Try LFU-aged LRU promotion into VRAM
            int candidate_score = (int)hit_counts_[flat];
            int victim_slot = (num_vram_slots_ > 0) ? DsV4LfuAgedLruPolicy::select_slot(
                num_vram_slots_,
                candidate_score,
                step_counter_,
                [&](int s) { return vram_slots_[s].layer >= 0; },
                [&](int s) { return vram_slots_[s].score; },
                [&](int s) { return vram_slots_[s].last_step; }
            ) : -1;

            if (victim_slot >= 0) {
                // VRAM Promotion
                ++stats_.vram_promotions;
                if (vram_slots_[victim_slot].layer >= 0) {
                    int old_flat = flat_idx(vram_slots_[victim_slot].layer, vram_slots_[victim_slot].expert);
                    slot_of_[old_flat] = -1;
                }

                uint8_t* slot_dst = slot_ptr(victim_slot);
                // Ensure previous GPU compute in this slot finished before writing new weights
                hipStreamWaitEvent(promo_stream_, vram_slots_[victim_slot].use_done_ev, 0);
                hipMemcpyAsync(slot_dst, host_blob, slot_stride_, hipMemcpyHostToDevice, promo_stream_);
                hipEventRecord(vram_slots_[victim_slot].done_ev, promo_stream_);
                if (rslot >= 0) {
                    hipEventRecord(ram_slots_[rslot].dma_done_ev, promo_stream_);
                } else if (hstage_idx >= 0) {
                    hipEventRecord(stage_done_ev_[hstage_idx], promo_stream_);
                }

                vram_slots_[victim_slot].layer = layer_id;
                vram_slots_[victim_slot].expert = eid;
                vram_slots_[victim_slot].score = candidate_score;
                vram_slots_[victim_slot].last_step = step_counter_;
                slot_of_[flat] = victim_slot;

                // Compute stream waits for H2D transfer to complete
                hipStreamWaitEvent(stream, vram_slots_[victim_slot].done_ev, 0);
                dsv4_mxfp4_expert_swiglu_down_accum(
                    d_x, slot_dst, layout_, route_weight, cfg_.swiglu_limit,
                    d_inter_scratch, d_accum_f32, stream);
                hipEventRecord(vram_slots_[victim_slot].use_done_ev, stream);
            } else {
                // PCIe Double-Buffered Staging (no promotion)
                ++stats_.pcie_streams;
                int stg = (hstage_idx >= 0) ? hstage_idx : stage_toggle_;
                if (hstage_idx < 0) stage_toggle_ ^= 1;

                hipStreamWaitEvent(promo_stream_, stage_use_done_ev_[stg], 0);
                hipMemcpyAsync(d_stage_[stg], host_blob, slot_stride_, hipMemcpyHostToDevice, promo_stream_);
                hipEventRecord(stage_done_ev_[stg], promo_stream_);
                if (rslot >= 0) {
                    hipEventRecord(ram_slots_[rslot].dma_done_ev, promo_stream_);
                }

                hipStreamWaitEvent(stream, stage_done_ev_[stg], 0);
                dsv4_mxfp4_expert_swiglu_down_accum(
                    d_x, d_stage_[stg], layout_, route_weight, cfg_.swiglu_limit,
                    d_inter_scratch, d_accum_f32, stream);
                hipEventRecord(stage_use_done_ev_[stg], stream);
            }
        }

        // If CPU fallback was executed, sum host output back into single FP32 accumulator
        if (cpu_accum_used) {
            hipMemcpyAsync(d_cpu_accum_, h_cpu_accum_.data(), (size_t)layout_.hidden_size * sizeof(float),
                           hipMemcpyHostToDevice, stream);
            dsv4_add_vec_f32(d_accum_f32, d_cpu_accum_, layout_.hidden_size, stream);
        }
    }

    const DeepSeekV4ExpertLayout& layout() const { return layout_; }
    size_t slot_stride() const { return slot_stride_; }
    DeepSeekV4TierStats stats() const { return stats_; }
};

inline void build_expert_blob(
    const SafetensorsFile& sf,
    int layer,
    int eid,
    uint8_t* dst_blob,
    const DeepSeekV4ExpertLayout& layout)
{
    DeepSeekV4TierManager::build_expert_blob(sf, layer, eid, dst_blob, layout);
}

} // namespace ink
