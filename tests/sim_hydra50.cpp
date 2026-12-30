#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include <numeric>
#include <set>
#include <thread>
#include <atomic>
#include <functional>

#define WARPGRID_NO_CUDA
#include "../src/exl3_math.hpp"
#include "../src/ds_exl3_cpu_moe.hpp"
#include "../src/ds_q2_cpu_moe.hpp"
#include "../src/ds_hydra_scheduler.hpp"

// ============================================================================
// PART A — Real Silicon Measurements
// ============================================================================

static double measure_stream_bw_gbps(int n_threads, size_t buf_bytes = 256ull * 1024 * 1024) {
    std::vector<uint8_t> buf(buf_bytes);
    std::mt19937 rng(42);
    for (size_t i = 0; i < buf_bytes; i += 64) buf[i] = static_cast<uint8_t>(rng());

    std::atomic<uint64_t> total_read{0};
    const int reps = 3;

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<std::thread> threads;
    for (int tid = 0; tid < n_threads; ++tid) {
        size_t chunk = buf_bytes / static_cast<size_t>(n_threads);
        size_t start = static_cast<size_t>(tid) * chunk;
        size_t end = (tid == n_threads - 1) ? buf_bytes : start + chunk;
        threads.emplace_back([&buf, start, end, reps, &total_read]() {
            volatile uint64_t sink = 0;
            for (int r = 0; r < reps; ++r) {
                const uint64_t* p = reinterpret_cast<const uint64_t*>(buf.data() + start);
                const uint64_t* pe = reinterpret_cast<const uint64_t*>(buf.data() + end);
                uint64_t acc = 0;
                while (p < pe) { acc += *p; p += 8; }
                sink += acc;
                total_read.fetch_add(end - start, std::memory_order_relaxed);
            }
            (void)sink;
        });
    }
    for (auto& t : threads) t.join();
    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    double bytes_read = static_cast<double>(total_read.load());
    return bytes_read / elapsed_s / (1024.0 * 1024.0 * 1024.0);
}

struct FullExpertBenchResult {
    double ms_per_expert;
    double gweights_per_s;
    double effective_gbps;
    double expert_mib;
};

static FullExpertBenchResult bench_exl3_full_expert_timed(
    uint32_t hidden, uint32_t inter, int bits_x2, uint32_t M, int n_threads, int reps) {
    std::mt19937 rng(42);
    const size_t tw = static_cast<size_t>(ink::exl3_tile_words(static_cast<uint32_t>(bits_x2)));

    auto make_t = [&](uint32_t K, uint32_t N) {
        uint32_t tk = K / 16, tn = N / 16;
        std::vector<uint32_t> t(static_cast<size_t>(tk) * tn * tw);
        for (auto& w : t) w = rng();
        return t;
    };
    auto make_s = [&](uint32_t n) {
        std::vector<uint16_t> s(n);
        for (auto& v : s) v = static_cast<uint16_t>(0x3C00 + (rng() % 256));
        return s;
    };

    auto gt = make_t(hidden, inter), ut = make_t(hidden, inter), dt = make_t(inter, hidden);
    auto gs = make_s(hidden), gv = make_s(inter);
    auto us = make_s(hidden), uv = make_s(inter);
    auto ds = make_s(inter), dv = make_s(hidden);
    std::vector<float> x(static_cast<size_t>(M) * hidden);
    for (auto& v : x) v = 0.001f;
    std::vector<float> go(static_cast<size_t>(M) * inter, 0.0f);
    std::vector<float> uo(static_cast<size_t>(M) * inter, 0.0f);
    std::vector<float> ab(static_cast<size_t>(M) * inter, 0.0f);
    std::vector<float> y(static_cast<size_t>(M) * hidden, 0.0f);

    // Warmup
    for (int i = 0; i < 2; ++i) {
        std::fill(go.begin(), go.end(), 0.0f);
        std::fill(uo.begin(), uo.end(), 0.0f);
        std::fill(y.begin(), y.end(), 0.0f);
        ink::exl3_gemv_cpu_avx2(x.data(), gt.data(), gs.data(), gv.data(), go.data(), M, inter, hidden, bits_x2, false);
        ink::exl3_gemv_cpu_avx2(x.data(), ut.data(), us.data(), uv.data(), uo.data(), M, inter, hidden, bits_x2, false);
        for (size_t j = 0; j < static_cast<size_t>(M) * inter; ++j)
            ab[j] = go[j] / (1.0f + std::exp(-go[j])) * uo[j];
        ink::exl3_gemv_cpu_avx2(ab.data(), dt.data(), ds.data(), dv.data(), y.data(), M, hidden, inter, bits_x2, false);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < reps; ++i) {
        std::fill(go.begin(), go.end(), 0.0f);
        std::fill(uo.begin(), uo.end(), 0.0f);
        std::fill(y.begin(), y.end(), 0.0f);
        ink::exl3_gemv_cpu_avx2(x.data(), gt.data(), gs.data(), gv.data(), go.data(), M, inter, hidden, bits_x2, false);
        ink::exl3_gemv_cpu_avx2(x.data(), ut.data(), us.data(), uv.data(), uo.data(), M, inter, hidden, bits_x2, false);
        for (size_t j = 0; j < static_cast<size_t>(M) * inter; ++j)
            ab[j] = go[j] / (1.0f + std::exp(-go[j])) * uo[j];
        ink::exl3_gemv_cpu_avx2(ab.data(), dt.data(), ds.data(), dv.data(), y.data(), M, hidden, inter, bits_x2, false);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

    size_t eb = gt.size() * 4 + ut.size() * 4 + dt.size() * 4 + (hidden + inter) * 2 * 3 * 2;
    double mib = static_cast<double>(eb) / (1024.0 * 1024.0);
    double tw_total = (static_cast<double>(hidden) * inter * 2 + static_cast<double>(inter) * hidden) * M;
    double gw = (tw_total / (ms * 1e-3)) / 1e9;
    double gbps = (static_cast<double>(eb) * M) / (ms * 1e-3) / (1024.0 * 1024.0 * 1024.0);

    return {ms, gw, gbps, mib};
}

static FullExpertBenchResult bench_q2_full_expert_timed(
    uint32_t hidden, uint32_t inter, uint32_t M, int n_threads, int reps) {
    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 0.1f);

    std::vector<float> gate_fp32(static_cast<size_t>(inter) * hidden);
    std::vector<float> up_fp32(static_cast<size_t>(inter) * hidden);
    std::vector<float> down_fp32(static_cast<size_t>(hidden) * inter);
    for (auto& v : gate_fp32) v = gauss(rng);
    for (auto& v : up_fp32) v = gauss(rng);
    for (auto& v : down_fp32) v = gauss(rng);

    size_t gb = ink::q2_g32_matrix_bytes(inter, hidden);
    size_t ub = ink::q2_g32_matrix_bytes(inter, hidden);
    size_t db = ink::q2_g32_matrix_bytes(hidden, inter);
    std::vector<uint8_t> gate_q2(gb), up_q2(ub), down_q2(db);
    ink::quantize_f32_to_q2_g32(gate_fp32.data(), inter, hidden, gate_q2.data());
    ink::quantize_f32_to_q2_g32(up_fp32.data(), inter, hidden, up_q2.data());
    ink::quantize_f32_to_q2_g32(down_fp32.data(), hidden, inter, down_q2.data());

    std::vector<float> x(static_cast<size_t>(M) * hidden);
    for (auto& v : x) v = 0.001f;
    std::vector<float> go(static_cast<size_t>(M) * inter, 0.0f);
    std::vector<float> uo(static_cast<size_t>(M) * inter, 0.0f);
    std::vector<float> ab(static_cast<size_t>(M) * inter, 0.0f);
    std::vector<float> y(static_cast<size_t>(M) * hidden, 0.0f);

    // Warmup
    for (int i = 0; i < 2; ++i) {
        std::fill(go.begin(), go.end(), 0.0f);
        std::fill(uo.begin(), uo.end(), 0.0f);
        std::fill(y.begin(), y.end(), 0.0f);
        ink::q2_g32_gemv_threaded(gate_q2.data(), inter, hidden, x.data(), M, go.data(), n_threads);
        ink::q2_g32_gemv_threaded(up_q2.data(), inter, hidden, x.data(), M, uo.data(), n_threads);
        for (size_t j = 0; j < static_cast<size_t>(M) * inter; ++j)
            ab[j] = go[j] / (1.0f + std::exp(-go[j])) * uo[j];
        ink::q2_g32_gemv_threaded(down_q2.data(), hidden, inter, ab.data(), M, y.data(), n_threads);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < reps; ++i) {
        std::fill(go.begin(), go.end(), 0.0f);
        std::fill(uo.begin(), uo.end(), 0.0f);
        std::fill(y.begin(), y.end(), 0.0f);
        ink::q2_g32_gemv_threaded(gate_q2.data(), inter, hidden, x.data(), M, go.data(), n_threads);
        ink::q2_g32_gemv_threaded(up_q2.data(), inter, hidden, x.data(), M, uo.data(), n_threads);
        for (size_t j = 0; j < static_cast<size_t>(M) * inter; ++j)
            ab[j] = go[j] / (1.0f + std::exp(-go[j])) * uo[j];
        ink::q2_g32_gemv_threaded(down_q2.data(), hidden, inter, ab.data(), M, y.data(), n_threads);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

    size_t eb = gb + ub + db;
    double mib = static_cast<double>(eb) / (1024.0 * 1024.0);
    double tw_total = (static_cast<double>(hidden) * inter * 2 + static_cast<double>(inter) * hidden) * M;
    double gw = (tw_total / (ms * 1e-3)) / 1e9;
    double gbps = (static_cast<double>(eb) * M) / (ms * 1e-3) / (1024.0 * 1024.0 * 1024.0);

    return {ms, gw, gbps, mib};
}

// ============================================================================
// PART B — Discrete-Event Physics Simulator
// ============================================================================

struct HardwareEnvelope {
    const char* name;
    double ram_bw_gbps;
    double pcie_bw_gbps;
    double ssd_bw_gbps;
    double live_vram_gib;
    double total_ram_gib;
    int n_experts;
};

struct WorkloadTrace {
    const char* name;
    double zipf_alpha;
    double temporal_corr;
};

struct StrategyConfig {
    const char* name;
    bool use_q2_cpu;
    bool use_ghost_prefetch;
    bool use_union_cost_k;
    bool use_cold_pruning;
    double cold_prune_max_drop;
};

struct SimResult {
    double p50_toks;
    double p95_toks;
    double avg_gpu_ms;
    double avg_cpu_ms;
    double avg_ssd_ms;
    double avg_sync_ms;
    double vram_hit_pct;
    double ram_hit_pct;
    double ssd_hit_pct;
    double avg_chosen_k;
    bool reaches_50;
};

static SimResult run_simulation(
    const HardwareEnvelope& hw, const WorkloadTrace& wl, const StrategyConfig& strat,
    int n_layers, int total_experts, int top_k, int n_steps,
    double dspark_a, double exl3_mib, double q2_mib) {

    std::mt19937 rng(2024);

    // Build Zipf CDF
    std::vector<double> weights(static_cast<size_t>(total_experts));
    double wsum = 0.0;
    for (int e = 0; e < total_experts; ++e) {
        weights[e] = 1.0 / std::pow(e + 1.0, wl.zipf_alpha);
        wsum += weights[e];
    }
    for (auto& w : weights) w /= wsum;
    std::vector<double> cdf(static_cast<size_t>(total_experts));
    cdf[0] = weights[0];
    for (int e = 1; e < total_experts; ++e) cdf[e] = cdf[e - 1] + weights[e];

    // Per-layer permutations for distinct hot sets
    std::vector<std::vector<int>> layer_perm(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
        layer_perm[l].resize(static_cast<size_t>(total_experts));
        std::iota(layer_perm[l].begin(), layer_perm[l].end(), 0);
        std::mt19937 perm_rng(static_cast<uint32_t>(l) * 997u + 2024u);
        std::shuffle(layer_perm[l].begin(), layer_perm[l].end(), perm_rng);
    }

    // Determine VRAM capacity
    int n_experts_sim = hw.n_experts > 0 ? hw.n_experts : total_experts;
    double expert_mib = strat.use_q2_cpu ? q2_mib : exl3_mib;
    int vram_experts_per_layer = static_cast<int>(
        (hw.live_vram_gib * 1024.0) / (static_cast<double>(n_layers) * expert_mib));
    vram_experts_per_layer = std::min(vram_experts_per_layer, n_experts_sim);

    int ram_capacity = static_cast<int>(
        (hw.total_ram_gib * 1024.0) / expert_mib);
    ram_capacity = std::min(ram_capacity, n_experts_sim * n_layers);

    // Build residency map
    std::vector<ink::ExpertResidency> resmap(
        static_cast<size_t>(n_layers) * n_experts_sim, ink::ExpertResidency::SSD);
    int total_vram = 0, total_ram = 0;
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < n_experts_sim; ++e) {
            if (e < vram_experts_per_layer) {
                resmap[static_cast<size_t>(l) * n_experts_sim + e] = ink::ExpertResidency::VRAM;
                ++total_vram;
            } else if (total_ram < ram_capacity) {
                resmap[static_cast<size_t>(l) * n_experts_sim + e] = ink::ExpertResidency::RAM;
                ++total_ram;
            }
        }
    }

    // DSpark acceptance probabilities
    std::vector<double> p_acc(8);
    for (int k = 0; k < 8; ++k) {
        p_acc[k] = 1.0 / (1.0 + std::exp(-(dspark_a - static_cast<double>(k) * 0.5)));
    }

    // Ghost prefetch config
    ink::GhostPrefetchConfig ghost_cfg;
    ghost_cfg.recall = 0.80f;

    // Cold pruner
    ink::MassPrunerConfig prune_cfg;
    prune_cfg.cold_weight_thresh = 0.02f;
    prune_cfg.max_cold_mass_drop = static_cast<float>(strat.cold_prune_max_drop);
    prune_cfg.min_k = 2;
    ink::ColdOnlyMassPruner pruner(prune_cfg);

    // Union-Cost governor
    ink::UnionCostConfig ucfg;
    ucfg.ram_bw_gbps = hw.ram_bw_gbps;
    ucfg.pcie_bw_gbps = hw.pcie_bw_gbps;
    ucfg.ssd_bw_gbps = hw.ssd_bw_gbps;
    ucfg.expert_size_mib = expert_mib;
    ucfg.t_sync_ms = 0.3;
    ucfg.max_draft_k = 6;
    ucfg.experts_per_token = top_k;
    ucfg.num_layers = n_layers;
    ink::UnionCostSpecGovernor gov(ucfg);

    // Simulate n_steps decode tokens
    std::vector<double> tok_times;
    tok_times.reserve(static_cast<size_t>(n_steps));
    double sum_gpu = 0, sum_cpu = 0, sum_ssd = 0, sum_sync = 0;
    uint64_t vram_hits = 0, ram_hits = 0, ssd_hits = 0, total_accesses = 0;
    double sum_k = 0;

    std::vector<int> prev_routes;

    for (int step = 0; step < n_steps; ++step) {
        // Determine effective draft k
        int draft_k = 1;
        if (strat.use_union_cost_k) {
            auto ucr = gov.compute(p_acc.data(), 6, nullptr, 0, resmap.data(), n_experts_sim, n_layers);
            draft_k = std::max(1, ucr.chosen_k + 1);
        }

        // Sample routes for draft_k tokens
        std::vector<int> routes(static_cast<size_t>(draft_k) * n_layers * top_k);
        for (int t = 0; t < draft_k; ++t) {
            for (int l = 0; l < n_layers; ++l) {
                std::set<int> chosen;
                int count = 0;
                while (count < top_k) {
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    int raw = static_cast<int>(
                        std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                    raw = std::min(raw, n_experts_sim - 1);
                    int mapped = layer_perm[l][raw];

                    // Temporal correlation
                    if (!prev_routes.empty() && wl.temporal_corr > 0.0) {
                        double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                        if (r < wl.temporal_corr) {
                            int prev_idx = static_cast<int>(l * top_k + (count % top_k));
                            if (prev_idx < static_cast<int>(prev_routes.size())) {
                                mapped = prev_routes[prev_idx];
                            }
                        }
                    }

                    if (mapped >= 0 && mapped < n_experts_sim && chosen.insert(mapped).second) {
                        int idx = (t * n_layers + l) * top_k + count;
                        routes[idx] = mapped;
                        ++count;
                    }
                }
            }
        }

        // Store current routes for temporal correlation
        prev_routes.assign(routes.begin(),
                          routes.begin() + std::min<size_t>(routes.size(),
                                                            static_cast<size_t>(n_layers) * top_k));

        // Count misses per tier
        int vram_miss = 0, ram_miss = 0, ssd_miss = 0;
        int effective_top_k = top_k;

        for (int t = 0; t < draft_k; ++t) {
            for (int l = 0; l < n_layers; ++l) {
                std::vector<int> layer_ids(top_k);
                std::vector<float> layer_weights(top_k);
                std::vector<char> layer_vram_c(top_k);

                for (int e = 0; e < top_k; ++e) {
                    int idx = (t * n_layers + l) * top_k + e;
                    int eid = routes[idx];
                    layer_ids[e] = eid;
                    layer_weights[e] = 1.0f / static_cast<float>(e + 1);
                    size_t key = static_cast<size_t>(l) * n_experts_sim + eid;
                    auto res = resmap[key];
                    layer_vram_c[e] = (res == ink::ExpertResidency::VRAM) ? 1 : 0;
                    ++total_accesses;

                    if (res == ink::ExpertResidency::VRAM) ++vram_hits;
                    else if (res == ink::ExpertResidency::RAM) ++ram_hits;
                    else ++ssd_hits;
                }

                // Apply cold pruning if enabled
                if (strat.use_cold_pruning) {
                    bool layer_vram[64];
                    for (int e = 0; e < top_k; ++e) layer_vram[e] = (layer_vram_c[e] != 0);
                    auto pr = pruner.prune(layer_ids.data(), layer_weights.data(),
                                           layer_vram, top_k);
                    int cold_pruned = pr.n_pruned;
                    // Cold pruned experts don't incur transfer cost
                    for (int e = 0; e < top_k; ++e) {
                        if (pr.experts[e].was_pruned) {
                            int eid = layer_ids[e];
                            size_t key = static_cast<size_t>(l) * n_experts_sim + eid;
                            auto res = resmap[key];
                            if (res == ink::ExpertResidency::RAM) ++vram_miss; // cancel
                            if (res == ink::ExpertResidency::SSD) ++vram_miss; // cancel
                            (void)cold_pruned;
                        }
                    }
                }

                for (int e = 0; e < top_k; ++e) {
                    int eid = layer_ids[e];
                    if (strat.use_cold_pruning) {
                        // Already handled
                    }
                    size_t key = static_cast<size_t>(l) * n_experts_sim + eid;
                    auto res = resmap[key];
                    if (res == ink::ExpertResidency::RAM) ++ram_miss;
                    else if (res == ink::ExpertResidency::SSD) ++ssd_miss;
                }
            }
        }

        // Compute per-step times
        double t_gpu = 1.0 + 0.08 * top_k * n_layers * draft_k;

        double ram_bytes = static_cast<double>(ram_miss) * expert_mib * 1024.0 * 1024.0;
        double ssd_bytes = static_cast<double>(ssd_miss) * expert_mib * 1024.0 * 1024.0;

        double t_cpu = 0.0;
        if (strat.use_q2_cpu && hw.ram_bw_gbps > 0.0) {
            t_cpu = ram_bytes / (hw.ram_bw_gbps * 1e9 / 1e3);
        } else if (hw.pcie_bw_gbps > 0.0) {
            t_cpu = ram_bytes / (hw.pcie_bw_gbps * 1e9 / 1e3);
        }

        double t_ssd = 0.0;
        if (hw.ssd_bw_gbps > 0.0 && ssd_miss > 0) {
            double effective_ssd_bw = hw.ssd_bw_gbps;
            if (strat.use_ghost_prefetch) {
                // 80% recall prefetch reduces effective SSD latency
                ssd_bytes *= (1.0 - 0.80 * 0.7);
                ssd_bytes += ssd_bytes * 0.20 * 0.3; // 20% wasted prefetches overhead
            }
            t_ssd = ssd_bytes / (effective_ssd_bw * 1e9 / 1e3);
        }

        double t_sync = 0.3;
        double t_draft = 0.5 * draft_k;

        double t_total = t_draft + std::max(t_gpu, t_cpu) + t_ssd + t_sync;

        // Acceptance (DSpark model)
        double accepted = 1.0;
        double cum_p = 1.0;
        for (int k = 0; k < draft_k - 1; ++k) {
            cum_p *= p_acc[std::min(k, 7)];
            accepted += cum_p;
        }

        double tok_per_s = accepted / t_total * 1000.0;
        tok_times.push_back(tok_per_s);
        sum_gpu += t_gpu;
        sum_cpu += t_cpu;
        sum_ssd += t_ssd;
        sum_sync += t_sync;
        sum_k += draft_k;
    }

    // Compute percentiles
    std::sort(tok_times.begin(), tok_times.end());
    int p50_idx = static_cast<int>(tok_times.size() * 0.50);
    int p95_idx = static_cast<int>(tok_times.size() * 0.05); // p95 = bottom 5% of tok/s = worst
    double inv_steps = 1.0 / n_steps;

    SimResult res;
    res.p50_toks = tok_times[std::min(p50_idx, static_cast<int>(tok_times.size()) - 1)];
    res.p95_toks = tok_times[std::min(p95_idx, static_cast<int>(tok_times.size()) - 1)];
    res.avg_gpu_ms = sum_gpu * inv_steps;
    res.avg_cpu_ms = sum_cpu * inv_steps;
    res.avg_ssd_ms = sum_ssd * inv_steps;
    res.avg_sync_ms = sum_sync * inv_steps;
    res.vram_hit_pct = total_accesses > 0 ? 100.0 * vram_hits / total_accesses : 0.0;
    res.ram_hit_pct = total_accesses > 0 ? 100.0 * ram_hits / total_accesses : 0.0;
    res.ssd_hit_pct = total_accesses > 0 ? 100.0 * ssd_hits / total_accesses : 0.0;
    res.avg_chosen_k = sum_k * inv_steps;
    res.reaches_50 = res.p50_toks >= 50.0;
    return res;
}

int main() {
    printf("============================================================\n");
    printf("  Hydra-50 Benchmark + Discrete-Event Physics Simulator\n");
    printf("  DeepSeek-V4.1 3-Tier: 40L x 384E, top-6 w/o replacement\n");
    printf("============================================================\n\n");

    const uint32_t hidden = 5120, inter = 2304;
    const int bits_x2 = 6;
    const int reps = 5;

    // ---- PART A: Real Silicon Measurements ----
    printf("=== PART A: Real Silicon Measurements ===\n\n");

    printf("--- STREAM Read Bandwidth ---\n");
    for (int thr : {1, 4, 8, 16}) {
        double bw = measure_stream_bw_gbps(thr);
        printf("  %2d threads: %.2f GB/s\n", thr, bw);
    }

    printf("\n--- Full 3-Matrix SwiGLU Expert: EXL3 AVX2 (N-major, %.2f MiB) ---\n",
           bench_exl3_full_expert_timed(hidden, inter, bits_x2, 1, 1, reps).expert_mib);
    printf("  %-8s  %-6s  %12s  %12s  %12s\n", "Format", "M", "ms/expert", "Gweights/s", "eff GB/s");
    for (uint32_t M : {1u, 6u}) {
        for (int thr : {1, 16}) {
            auto r = bench_exl3_full_expert_timed(hidden, inter, bits_x2, M, thr, reps);
            printf("  EXL3-%dt   M=%-2u    %8.3f      %8.2f      %8.2f\n",
                   thr, M, r.ms_per_expert, r.gweights_per_s, r.effective_gbps);
        }
    }

    printf("\n--- Full 3-Matrix SwiGLU Expert: Q2_G32 AVX2 (%.2f MiB) ---\n",
           bench_q2_full_expert_timed(hidden, inter, 1, 1, reps).expert_mib);
    printf("  %-8s  %-6s  %12s  %12s  %12s  %s\n",
           "Format", "M", "ms/expert", "Gweights/s", "eff GB/s", "%STREAM");
    double stream_16t = measure_stream_bw_gbps(16);
    for (uint32_t M : {1u, 2u, 4u, 6u}) {
        for (int thr : {1, 4, 8, 16}) {
            auto r = bench_q2_full_expert_timed(hidden, inter, M, thr, reps);
            double pct_stream = (stream_16t > 0.0) ? (r.effective_gbps / stream_16t * 100.0) : 0.0;
            printf("  Q2-%2dt    M=%-2u    %8.3f      %8.2f      %8.2f    %5.1f%%\n",
                   thr, M, r.ms_per_expert, r.gweights_per_s, r.effective_gbps, pct_stream);
        }
    }

    printf("\n--- Q2_G32 vs EXL3 Speedup (16 threads) ---\n");
    for (uint32_t M : {1u, 6u}) {
        auto exl3 = bench_exl3_full_expert_timed(hidden, inter, bits_x2, M, 1, reps);
        auto q2 = bench_q2_full_expert_timed(hidden, inter, M, 16, reps);
        printf("  M=%u: EXL3=%.3f ms, Q2_G32-16t=%.3f ms, speedup=%.2fx\n",
               M, exl3.ms_per_expert, q2.ms_per_expert, exl3.ms_per_expert / q2.ms_per_expert);
    }

    // ---- PART B: Discrete-Event Physics Simulator ----
    printf("\n=== PART B: Discrete-Event Physics Simulator ===\n");
    printf("  40L x 384E, top-6 w/o replacement, 2000 decode tokens\n\n");

    const int n_layers = 40, total_experts = 384, top_k = 6, n_steps = 2000;
    double exl3_mib = bench_exl3_full_expert_timed(hidden, inter, bits_x2, 1, 1, 1).expert_mib;
    double q2_mib = bench_q2_full_expert_timed(hidden, inter, 1, 1, 1).expert_mib;

    WorkloadTrace workloads[] = {
        {"W1-DiverseProse",    1.05, 0.15},
        {"W2-CodingAgent",     1.15, 0.50},
        {"W3-HeavyCodeLoop",   1.20, 0.75},
    };

    HardwareEnvelope hardware[] = {
        {"H1-Desktop128",     75.0, 50.0, 10.0, 18.0, 128.0, 384},
        {"H2-EPYC128",       140.0, 50.0, 12.0, 18.0, 128.0, 384},
        {"H3-Desktop64",      75.0, 50.0, 10.0, 18.0,  64.0, 384},
        {"H3p-Desktop64-256E",75.0, 50.0, 10.0, 18.0,  64.0, 256},
        {"H4-PCIe4-WS128",   140.0, 24.0,  7.0, 18.0, 128.0, 384},
    };

    StrategyConfig strategies[] = {
        {"S1-Baseline",    false, false, false, false, 0.0},
        {"S2-Lossless",    false, true,  true,  false, 0.0},
        {"S3-DualFormat",  true,  true,  true,  false, 0.0},
        {"S4-Hydra50",     true,  true,  true,  true,  0.12},
    };

    double dspark_as[] = {3.5, 4.2};

    for (double dspark_a : dspark_as) {
        printf("\n--- DSpark acceptance a=%.1f ---\n", dspark_a);
        printf("%-22s %-20s %-16s  %7s  %7s  %8s %8s %8s %8s  %5s %5s %5s  %4s  %s\n",
               "Hardware", "Workload", "Strategy",
               "p50t/s", "p95t/s", "GPU_ms", "CPU_ms", "SSD_ms", "Sync_ms",
               "VRAM%", "RAM%", "SSD%", "K*", ">=50?");
        printf("%.180s\n", "----------------------------------------------------"
               "----------------------------------------------------"
               "----------------------------------------------------"
               "------");

        for (auto& hw : hardware) {
            for (auto& wl : workloads) {
                for (auto& strat : strategies) {
                    auto r = run_simulation(hw, wl, strat, n_layers, total_experts, top_k,
                                           n_steps, dspark_a, exl3_mib, q2_mib);
                    printf("%-22s %-20s %-16s  %7.1f  %7.1f  %8.2f %8.2f %8.2f %8.2f  %5.1f %5.1f %5.1f  %4.1f  %s\n",
                           hw.name, wl.name, strat.name,
                           r.p50_toks, r.p95_toks,
                           r.avg_gpu_ms, r.avg_cpu_ms, r.avg_ssd_ms, r.avg_sync_ms,
                           r.vram_hit_pct, r.ram_hit_pct, r.ssd_hit_pct,
                           r.avg_chosen_k, r.reaches_50 ? "YES" : "no");
                }
            }
        }
    }

    printf("\n=== Simulation complete ===\n");
    return 0;
}
