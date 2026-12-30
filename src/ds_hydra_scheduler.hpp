#pragma once
// Hydra-50 DeepSeek 3-Tier Scheduler: Union-Cost Economic-K Governor, Cold-Only Mass
// Pruner, Ghost-Route Prefetcher, and Route Trace Recorder.
// Clean-room Apache-2.0.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace ink {

// --- Union-Cost Spec Governor ---
// Given draft acceptance probabilities and expert residency, computes optimal
// draft length k* = argmax_k(expected_emitted(k) / T(k)).

struct UnionCostResult {
    int chosen_k = 0;
    double expected_emitted = 0.0;
    double predicted_tok_s = 0.0;
    int predicted_u_ram = 0;
    int predicted_s_ssd = 0;
    double t_draft_ms = 0.0;
    double t_gpu_ms = 0.0;
    double t_cpu_ram_ms = 0.0;
    double t_ssd_ms = 0.0;
    double t_sync_ms = 0.0;
    const char* stopped_reason = "none";
};

enum class ExpertResidency : uint8_t {
    VRAM = 0,
    RAM = 1,
    SSD = 2
};

struct UnionCostConfig {
    double t_draft_per_token_ms = 0.5;
    double t_gpu_base_ms = 1.0;
    double t_gpu_per_expert_ms = 0.08;
    double ram_bw_gbps = 75.0;
    double pcie_bw_gbps = 50.0;
    double ssd_bw_gbps = 10.0;
    double expert_size_mib = 9.49;
    double t_sync_ms = 0.3;
    int max_draft_k = 8;
    int experts_per_token = 6;
    int num_layers = 40;
};

class UnionCostSpecGovernor {
public:
    explicit UnionCostSpecGovernor(const UnionCostConfig& cfg) : cfg_(cfg) {}

    UnionCostResult compute(
        const double* p_acc, int K_max,
        const int* predicted_expert_ids, int pred_stride,
        const ExpertResidency* residency_map, int n_experts,
        int n_layers) const {

        const int K = std::min(K_max, cfg_.max_draft_k);
        UnionCostResult best{};
        best.stopped_reason = "no_improvement";

        double cumulative_p = 1.0;
        double expected_emitted_prev = 0.0;

        std::vector<bool> seen_ram(static_cast<size_t>(n_experts) * n_layers, false);
        std::vector<bool> seen_ssd(static_cast<size_t>(n_experts) * n_layers, false);
        int total_u_ram = 0;
        int total_s_ssd = 0;

        for (int k = 0; k <= K; ++k) {
            double expected_emitted = 0.0;
            if (k == 0) {
                expected_emitted = 1.0;
            } else {
                expected_emitted = expected_emitted_prev + cumulative_p;
            }

            int delta_u_ram = 0;
            int delta_s_ssd = 0;

            if (predicted_expert_ids && residency_map && k < K_max) {
                for (int l = 0; l < n_layers; ++l) {
                    int token_offset = k * pred_stride + l * cfg_.experts_per_token;
                    for (int e = 0; e < cfg_.experts_per_token; ++e) {
                        int idx = token_offset + e;
                        if (idx < 0) continue;
                        int eid = predicted_expert_ids[idx];
                        if (eid < 0 || eid >= n_experts) continue;
                        size_t key = static_cast<size_t>(l) * n_experts + eid;
                        ExpertResidency res = residency_map[key];
                        if (res == ExpertResidency::RAM && !seen_ram[key]) {
                            seen_ram[key] = true;
                            ++delta_u_ram;
                        }
                        if (res == ExpertResidency::SSD && !seen_ssd[key]) {
                            seen_ssd[key] = true;
                            ++delta_s_ssd;
                        }
                    }
                }
            }

            total_u_ram += delta_u_ram;
            total_s_ssd += delta_s_ssd;

            double t_draft = cfg_.t_draft_per_token_ms * (k + 1);
            double t_gpu = cfg_.t_gpu_base_ms + cfg_.t_gpu_per_expert_ms *
                           cfg_.experts_per_token * n_layers * (k + 1);

            double ram_bytes = static_cast<double>(total_u_ram) * cfg_.expert_size_mib * 1024.0 * 1024.0;
            double t_cpu_ram = (cfg_.ram_bw_gbps > 0.0)
                ? (ram_bytes / (cfg_.ram_bw_gbps * 1e9 / 1e3))
                : 0.0;

            double ssd_bytes = static_cast<double>(total_s_ssd) * cfg_.expert_size_mib * 1024.0 * 1024.0;
            double pcie_bytes = ram_bytes;
            double t_ssd = 0.0;
            if (cfg_.ssd_bw_gbps > 0.0 && total_s_ssd > 0) {
                t_ssd = ssd_bytes / (cfg_.ssd_bw_gbps * 1e9 / 1e3);
            }
            double t_pcie = 0.0;
            if (cfg_.pcie_bw_gbps > 0.0 && total_u_ram > 0) {
                t_pcie = pcie_bytes / (cfg_.pcie_bw_gbps * 1e9 / 1e3);
            }
            (void)t_pcie;

            double T_round = t_draft + std::max(t_gpu, t_cpu_ram) + t_ssd + cfg_.t_sync_ms;
            double tok_per_s = (T_round > 0.0) ? (expected_emitted / T_round * 1000.0) : 0.0;

            if (tok_per_s > best.predicted_tok_s || k == 0) {
                best.chosen_k = k;
                best.expected_emitted = expected_emitted;
                best.predicted_tok_s = tok_per_s;
                best.predicted_u_ram = total_u_ram;
                best.predicted_s_ssd = total_s_ssd;
                best.t_draft_ms = t_draft;
                best.t_gpu_ms = t_gpu;
                best.t_cpu_ram_ms = t_cpu_ram;
                best.t_ssd_ms = t_ssd;
                best.t_sync_ms = cfg_.t_sync_ms;
                best.stopped_reason = "optimal";
            }

            if (k < K_max && k > 0) {
                cumulative_p *= p_acc[k - 1];
            }
            expected_emitted_prev = expected_emitted;
        }

        return best;
    }

private:
    UnionCostConfig cfg_;
};

// --- Cold-Only Mass Pruner ---
// HARD INVARIANT: NEVER prunes any expert with is_vram_resident == true.

struct PrunedExpert {
    int expert_id = -1;
    float weight = 0.0f;
    bool is_vram_resident = false;
    bool was_pruned = false;
};

struct MassPrunerConfig {
    float cold_weight_thresh = 0.02f;
    float max_cold_mass_drop = 0.12f;
    int min_k = 2;
};

struct MassPrunerResult {
    std::vector<PrunedExpert> experts;
    float dropped_mass = 0.0f;
    int n_kept = 0;
    int n_pruned = 0;
};

class ColdOnlyMassPruner {
public:
    explicit ColdOnlyMassPruner(const MassPrunerConfig& cfg = {}) : cfg_(cfg) {}

    MassPrunerResult prune(const int* expert_ids, const float* weights,
                           const bool* is_vram_resident, int top_k) const {
        MassPrunerResult result;
        result.experts.resize(static_cast<size_t>(top_k));

        float total_weight = 0.0f;
        for (int i = 0; i < top_k; ++i) {
            result.experts[i].expert_id = expert_ids[i];
            result.experts[i].weight = weights[i];
            result.experts[i].is_vram_resident = is_vram_resident[i];
            result.experts[i].was_pruned = false;
            total_weight += weights[i];
        }

        if (total_weight <= 0.0f) {
            result.n_kept = top_k;
            return result;
        }

        float inv_total = 1.0f / total_weight;
        float dropped = 0.0f;
        int kept = 0;

        for (int i = 0; i < top_k; ++i) {
            auto& ex = result.experts[i];
            if (ex.is_vram_resident) {
                ++kept;
                continue;
            }
            float norm_w = ex.weight * inv_total;
            if (norm_w < cfg_.cold_weight_thresh &&
                dropped + ex.weight <= cfg_.max_cold_mass_drop * total_weight &&
                (top_k - result.n_pruned - 1) >= cfg_.min_k) {
                ex.was_pruned = true;
                dropped += ex.weight;
                ++result.n_pruned;
            } else {
                ++kept;
            }
        }

        result.dropped_mass = dropped;
        result.n_kept = top_k - result.n_pruned;

        // Renormalize kept weights
        if (result.n_pruned > 0 && result.n_kept > 0) {
            float kept_sum = 0.0f;
            for (int i = 0; i < top_k; ++i) {
                if (!result.experts[i].was_pruned) kept_sum += result.experts[i].weight;
            }
            if (kept_sum > 0.0f) {
                float renorm = total_weight / kept_sum;
                for (int i = 0; i < top_k; ++i) {
                    if (!result.experts[i].was_pruned) {
                        result.experts[i].weight *= renorm;
                    }
                }
            }
        }

        return result;
    }

private:
    MassPrunerConfig cfg_;
};

// --- Ghost-Route Prefetcher ---

struct PrefetchEntry {
    int layer = -1;
    int expert_id = -1;
    ExpertResidency residency = ExpertResidency::VRAM;
    float priority = 0.0f;
    bool is_useful_hit = false;
};

struct GhostPrefetchResult {
    std::vector<PrefetchEntry> schedule;
    int useful_hits = 0;
    int wasted_prefetches = 0;
    int total_prefetches = 0;
};

struct GhostPrefetchConfig {
    float recall = 0.80f;
    int max_prefetches_per_step = 128;
};

class GhostRoutePrefetcher {
public:
    explicit GhostRoutePrefetcher(const GhostPrefetchConfig& cfg = {}) : cfg_(cfg) {}

    GhostPrefetchResult build_schedule(
        const int* predicted_layer_routes,
        int n_tokens, int n_layers, int experts_per_token,
        const ExpertResidency* residency_map, int n_experts,
        const int* actual_layer_routes = nullptr) const {

        GhostPrefetchResult result;

        struct RawEntry {
            int layer;
            int expert_id;
            ExpertResidency residency;
            float deadline_priority;
        };
        std::vector<RawEntry> candidates;

        std::vector<bool> seen(static_cast<size_t>(n_layers) * n_experts, false);

        for (int tok = 0; tok < n_tokens; ++tok) {
            for (int l = 0; l < n_layers; ++l) {
                for (int e = 0; e < experts_per_token; ++e) {
                    int idx = (tok * n_layers + l) * experts_per_token + e;
                    int eid = predicted_layer_routes[idx];
                    if (eid < 0 || eid >= n_experts) continue;

                    size_t key = static_cast<size_t>(l) * n_experts + eid;
                    if (seen[key]) continue;
                    seen[key] = true;

                    ExpertResidency res = residency_map[key];
                    if (res == ExpertResidency::VRAM) continue;

                    float priority = static_cast<float>(n_layers - l) +
                                   static_cast<float>(n_tokens - tok) * 0.01f;
                    if (res == ExpertResidency::SSD) priority += static_cast<float>(n_layers);

                    candidates.push_back({l, eid, res, priority});
                }
            }
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const RawEntry& a, const RawEntry& b) {
                      return a.deadline_priority > b.deadline_priority;
                  });

        int max_pf = std::min(cfg_.max_prefetches_per_step,
                             static_cast<int>(candidates.size()));
        result.schedule.reserve(static_cast<size_t>(max_pf));

        std::vector<bool> actual_set;
        if (actual_layer_routes) {
            actual_set.resize(static_cast<size_t>(n_layers) * n_experts, false);
            for (int tok = 0; tok < n_tokens; ++tok) {
                for (int l = 0; l < n_layers; ++l) {
                    for (int e = 0; e < experts_per_token; ++e) {
                        int idx = (tok * n_layers + l) * experts_per_token + e;
                        int eid = actual_layer_routes[idx];
                        if (eid >= 0 && eid < n_experts) {
                            actual_set[static_cast<size_t>(l) * n_experts + eid] = true;
                        }
                    }
                }
            }
        }

        for (int i = 0; i < max_pf; ++i) {
            const auto& c = candidates[static_cast<size_t>(i)];
            PrefetchEntry pe;
            pe.layer = c.layer;
            pe.expert_id = c.expert_id;
            pe.residency = c.residency;
            pe.priority = c.deadline_priority;

            if (actual_layer_routes) {
                size_t key = static_cast<size_t>(c.layer) * n_experts + c.expert_id;
                pe.is_useful_hit = actual_set[key];
            }

            result.schedule.push_back(pe);
            ++result.total_prefetches;
            if (pe.is_useful_hit) {
                ++result.useful_hits;
            } else if (actual_layer_routes) {
                ++result.wasted_prefetches;
            }
        }

        return result;
    }

private:
    GhostPrefetchConfig cfg_;
};

// --- Route Trace Recorder & Reader ---

struct RouteTraceEntry {
    uint32_t step = 0;
    uint32_t layer = 0;
    int32_t expert_ids[6] = {};
    float weights[6] = {};
    uint32_t accepted_tokens = 0;
};

class RouteTraceRecorder {
public:
    explicit RouteTraceRecorder(size_t capacity = 100000) {
        entries_.reserve(capacity);
    }

    void record(uint32_t step, uint32_t layer, const int32_t* ids, const float* weights,
                int top_k, uint32_t accepted_tokens) {
        RouteTraceEntry e;
        e.step = step;
        e.layer = layer;
        e.accepted_tokens = accepted_tokens;
        int n = std::min(top_k, 6);
        for (int i = 0; i < n; ++i) {
            e.expert_ids[i] = ids[i];
            e.weights[i] = weights[i];
        }
        entries_.push_back(e);
    }

    size_t size() const noexcept { return entries_.size(); }
    const RouteTraceEntry& at(size_t i) const { return entries_.at(i); }

    bool save_binary(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0x48594452u; // "HYDR"
        uint32_t version = 1u;
        uint32_t count = static_cast<uint32_t>(entries_.size());
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(&version), 4);
        f.write(reinterpret_cast<const char*>(&count), 4);
        for (const auto& e : entries_) {
            f.write(reinterpret_cast<const char*>(&e), sizeof(RouteTraceEntry));
        }
        return f.good();
    }

    void clear() { entries_.clear(); }

private:
    std::vector<RouteTraceEntry> entries_;
};

class RouteTraceReader {
public:
    bool load_binary(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0, version = 0, count = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&count), 4);
        if (magic != 0x48594452u || version != 1u) return false;
        entries_.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            f.read(reinterpret_cast<char*>(&entries_[i]), sizeof(RouteTraceEntry));
        }
        return f.good();
    }

    size_t size() const noexcept { return entries_.size(); }
    const RouteTraceEntry& at(size_t i) const { return entries_.at(i); }

private:
    std::vector<RouteTraceEntry> entries_;
};

} // namespace ink
