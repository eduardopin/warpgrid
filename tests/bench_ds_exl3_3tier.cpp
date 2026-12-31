#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include <set>

#define WARPGRID_NO_CUDA
#include "../src/exl3_math.hpp"
#include "../src/ds_cold_moe.hpp"
#include "../src/ds_exl3_cpu_moe.hpp"
#include "../src/ds_q2_cpu_moe.hpp"

static void bench_q2_pool(uint32_t N, uint32_t K) {
    std::mt19937 rng(42);
    std::vector<uint8_t> w(ink::q2_g32_matrix_bytes(N, K));
    for (size_t i = 0; i < w.size(); ++i) w[i] = i % 9 == 8 ? 0x18 : uint8_t(rng());
    std::vector<float> x(6 * K, .01f), y(6 * N);
    printf("\nQ2_G32 persistent pool (%s), %u x %u projection, median of 31 runs\n",
           ink::q2_g32_active_isa_name(), N, K);
    for (int threads : {1, 2, 4, 8, 16}) {
        ink::DsQ2ThreadPool pool(threads);
        for (uint32_t M : {1u, 6u}) {
            std::vector<double> samples;
            for (int i = -3; i < 31; ++i) {
                std::fill(y.begin(), y.end(), 0.0f);
                const auto start = std::chrono::steady_clock::now();
                ink::q2_g32_gemv_threaded(w.data(), N, K, x.data(), M, y.data(), pool);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                if (i >= 0) samples.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
            }
            std::sort(samples.begin(), samples.end());
            printf("  %2dt M=%u %9.2f us/projection\n", threads, M, samples[samples.size() / 2]);
        }
    }
}

// Bench a full 3-matrix SwiGLU expert (gate + up + down) in EXL3 format.
static void bench_exl3_full_expert(uint32_t hidden, uint32_t inter, int bits_x2,
                                    bool n_major, int threads, uint32_t M, int reps) {
    std::mt19937 rng(42);

    // gate: hidden -> inter
    const uint32_t gate_K = hidden, gate_N = inter;
    const uint32_t gate_tk = gate_K / 16u, gate_tn = gate_N / 16u;
    // up: hidden -> inter
    const uint32_t up_K = hidden, up_N = inter;
    const uint32_t up_tk = up_K / 16u, up_tn = up_N / 16u;
    // down: inter -> hidden
    const uint32_t down_K = inter, down_N = hidden;
    const uint32_t down_tk = down_K / 16u, down_tn = down_N / 16u;

    const size_t tw = static_cast<size_t>(ink::exl3_tile_words(static_cast<uint32_t>(bits_x2)));

    auto make_trellis = [&](uint32_t tk, uint32_t tn) -> std::vector<uint32_t> {
        std::vector<uint32_t> t(static_cast<size_t>(tk) * tn * tw);
        for (auto& w : t) w = rng();
        return t;
    };
    auto make_scales = [&](uint32_t n) -> std::vector<uint16_t> {
        std::vector<uint16_t> s(n);
        for (auto& v : s) v = static_cast<uint16_t>(0x3C00 + (rng() % 256));
        return s;
    };

    auto gate_t = make_trellis(gate_tk, gate_tn);
    auto gate_suh = make_scales(gate_K);
    auto gate_svh = make_scales(gate_N);

    auto up_t = make_trellis(up_tk, up_tn);
    auto up_suh = make_scales(up_K);
    auto up_svh = make_scales(up_N);

    auto down_t = make_trellis(down_tk, down_tn);
    auto down_suh = make_scales(down_K);
    auto down_svh = make_scales(down_N);

    std::vector<float> x(static_cast<size_t>(M) * hidden);
    for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 1000) - 500) * 0.001f;
    std::vector<float> gate_out(static_cast<size_t>(M) * inter, 0.0f);
    std::vector<float> up_out(static_cast<size_t>(M) * inter, 0.0f);
    std::vector<float> act(static_cast<size_t>(M) * inter, 0.0f);
    std::vector<float> y(static_cast<size_t>(M) * hidden, 0.0f);

    // Warmup
    for (int i = 0; i < 2; ++i) {
        std::fill(gate_out.begin(), gate_out.end(), 0.0f);
        std::fill(up_out.begin(), up_out.end(), 0.0f);
        std::fill(y.begin(), y.end(), 0.0f);
        ink::exl3_gemv_cpu_avx2(x.data(), gate_t.data(), gate_suh.data(), gate_svh.data(),
                                 gate_out.data(), M, gate_N, gate_K, bits_x2, n_major);
        ink::exl3_gemv_cpu_avx2(x.data(), up_t.data(), up_suh.data(), up_svh.data(),
                                 up_out.data(), M, up_N, up_K, bits_x2, n_major);
        for (size_t j = 0; j < static_cast<size_t>(M) * inter; ++j) {
            act[j] = gate_out[j] / (1.0f + std::exp(-gate_out[j])) * up_out[j];
        }
        ink::exl3_gemv_cpu_avx2(act.data(), down_t.data(), down_suh.data(), down_svh.data(),
                                 y.data(), M, down_N, down_K, bits_x2, n_major);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < reps; ++i) {
        std::fill(gate_out.begin(), gate_out.end(), 0.0f);
        std::fill(up_out.begin(), up_out.end(), 0.0f);
        std::fill(y.begin(), y.end(), 0.0f);
        ink::exl3_gemv_cpu_avx2(x.data(), gate_t.data(), gate_suh.data(), gate_svh.data(),
                                 gate_out.data(), M, gate_N, gate_K, bits_x2, n_major);
        ink::exl3_gemv_cpu_avx2(x.data(), up_t.data(), up_suh.data(), up_svh.data(),
                                 up_out.data(), M, up_N, up_K, bits_x2, n_major);
        for (size_t j = 0; j < static_cast<size_t>(M) * inter; ++j) {
            act[j] = gate_out[j] / (1.0f + std::exp(-gate_out[j])) * up_out[j];
        }
        ink::exl3_gemv_cpu_avx2(act.data(), down_t.data(), down_suh.data(), down_svh.data(),
                                 y.data(), M, down_N, down_K, bits_x2, n_major);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_per_call = elapsed_ms / reps;

    // 3 matrices total: gate(5120x2304) + up(5120x2304) + down(2304x5120) = 35.39M weights
    double total_weights = (static_cast<double>(gate_K) * gate_N +
                            static_cast<double>(up_K) * up_N +
                            static_cast<double>(down_K) * down_N) * M;
    double gweights_per_s = (total_weights / (ms_per_call * 1e-3)) / 1e9;

    size_t gate_bytes = gate_t.size() * 4 + gate_K * 2 + gate_N * 2;
    size_t up_bytes = up_t.size() * 4 + up_K * 2 + up_N * 2;
    size_t down_bytes = down_t.size() * 4 + down_K * 2 + down_N * 2;
    size_t expert_bytes = gate_bytes + up_bytes + down_bytes;
    double expert_mib = static_cast<double>(expert_bytes) / (1024.0 * 1024.0);
    double effective_gbps = (static_cast<double>(expert_bytes) * M) / (ms_per_call * 1e-3) / (1024.0 * 1024.0 * 1024.0);

    printf("  %s M=%u: %.3f ms/full-expert  %.2f Gweights/s  %.2f GB/s effective  (%.2f MiB/expert 3-matrix)\n",
           n_major ? "N-major" : "K-major", M, ms_per_call, gweights_per_s, effective_gbps, expert_mib);
}

// Zipf trace with per-layer shuffled hot sets and sampling WITHOUT replacement.
static void bench_zipf_admission(int L, int E, int top_k, int steps, double pool_pct) {
    std::mt19937 rng(2024);

    std::vector<double> weights(static_cast<size_t>(E));
    double sum = 0.0;
    for (int e = 0; e < E; ++e) { weights[e] = 1.0 / std::pow(e + 1.0, 1.1); sum += weights[e]; }
    for (auto& w : weights) w /= sum;
    std::vector<double> cdf(static_cast<size_t>(E));
    cdf[0] = weights[0];
    for (int e = 1; e < E; ++e) cdf[e] = cdf[e-1] + weights[e];

    // Per-layer shuffled hot sets: each layer has its own permutation of expert IDs
    std::vector<std::vector<int>> layer_perm(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        layer_perm[l].resize(static_cast<size_t>(E));
        std::iota(layer_perm[l].begin(), layer_perm[l].end(), 0);
        std::mt19937 perm_rng(2024u + static_cast<uint32_t>(l) * 997u);
        std::shuffle(layer_perm[l].begin(), layer_perm[l].end(), perm_rng);
    }

    auto run = [&](const char* label, uint32_t margin, uint32_t max_prom) {
        int cold_pct = static_cast<int>(100.0 - pool_pct);
        auto plan = ink::DsColdMoePlan::build(L, static_cast<uint32_t>(E), cold_pct, false);
        ink::DsColdVramCache cache;
        uint64_t slot_stride = 14ull << 20;
        int hot_per_layer = (E * static_cast<int>(pool_pct)) / 100;
        uint64_t budget = static_cast<uint64_t>(hot_per_layer) * slot_stride;
        cache.init(plan, budget, slot_stride, 16384u);
        cache.set_admission_params(margin, max_prom);

        uint64_t hits = 0, total = 0, promotions = 0;
        std::mt19937 sim_rng(2024);

        // Sample 6 DISTINCT experts WITHOUT replacement per layer per step
        auto sample_distinct = [&](int layer, int* out_ids) {
            std::set<int> chosen;
            int count = 0;
            while (count < top_k) {
                double u = std::uniform_real_distribution<double>(0.0, 1.0)(sim_rng);
                int raw = static_cast<int>(std::min<int>(
                    static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin()), E - 1));
                // Apply per-layer permutation
                int mapped = layer_perm[layer][raw];
                if (chosen.insert(mapped).second) {
                    out_ids[count++] = mapped;
                }
            }
        };

        for (int step = 0; step < steps; ++step) {
            cache.begin_step();
            for (int l = 0; l < L; ++l) {
                int experts[6];
                sample_distinct(l, experts);
                for (int k = 0; k < top_k; ++k) {
                    uint32_t e = static_cast<uint32_t>(experts[k]);
                    cache.record_access(l, e);
                    ++total;
                    if (cache.is_resident(l, e)) {
                        cache.record_hit(l, e);
                        ++hits;
                    } else {
                        auto res = (margin > 0 || max_prom > 0)
                            ? cache.promote_admitted(l, e, [](int) {})
                            : cache.promote(l, e, [](int) {});
                        if (res.dyn_slot >= 0) ++promotions;
                    }
                }
            }
        }
        double hit_rate = 100.0 * static_cast<double>(hits) / static_cast<double>(total);
        double pcie_mb_per_tok = static_cast<double>(promotions) * 14.0 / static_cast<double>(steps);
        printf("  %s: hit_rate=%.1f%%  promotions=%lu  PCIe=%.1f MB/tok\n",
               label, hit_rate, (unsigned long)promotions, pcie_mb_per_tok);
    };

    printf("\nZipf trace %dL x %dE top-%d (distinct/layer, shuffled hot sets), %.0f%% VRAM pool (~%d GB live), %d steps:\n",
           L, E, top_k, pool_pct,
           static_cast<int>(pool_pct * E * 14.0 / 100.0 / 1024.0), steps);
    run("Unfiltered LFU      ", 0, 0);
    run("Exact-Freq(m=2,p=2) ", 2, 2);
}

int main() {
    printf("=== DeepSeek-V4.1-Flash-1214 EXL3 3-Tier Benchmark ===\n");

    const uint32_t hidden = 5120, inter = 2304;
    const int bits_x2 = 6;

    bench_q2_pool(inter, hidden);

    // Compute full 3-matrix expert size
    size_t gate_trellis = ink::exl3_trellis_bytes(hidden, inter, bits_x2);
    size_t up_trellis = ink::exl3_trellis_bytes(hidden, inter, bits_x2);
    size_t down_trellis = ink::exl3_trellis_bytes(inter, hidden, bits_x2);
    size_t scale_bytes = hidden * 2 + inter * 2 + hidden * 2 + inter * 2 + inter * 2 + hidden * 2;
    double expert_mib = static_cast<double>(gate_trellis + up_trellis + down_trellis + scale_bytes) / (1024.0 * 1024.0);
    double total_weights_m = (static_cast<double>(hidden) * inter * 2 + static_cast<double>(inter) * hidden) / 1e6;

    printf("\nFull 3-matrix SwiGLU expert: gate(%u->%u) + up(%u->%u) + down(%u->%u)\n",
           hidden, inter, hidden, inter, inter, hidden);
    printf("  Total weights: %.2fM  Total size: %.2f MiB\n", total_weights_m, expert_mib);

    const int reps = 5;
    printf("\n--- Full 3-matrix SwiGLU expert GEMV (gate+up+SiLU+down) ---\n");
    for (bool n_maj : {false, true}) {
        for (uint32_t M : {1u, 2u, 4u, 6u}) {
            bench_exl3_full_expert(hidden, inter, bits_x2, n_maj, 1, M, reps);
        }
    }

    printf("\n--- Projected decode performance (full 3-matrix expert) ---\n");
    {
        // Measure single-thread full expert time
        std::mt19937 rng(42);
        const uint32_t gate_K = hidden, gate_N = inter;
        const uint32_t gate_tk = gate_K / 16, gate_tn = gate_N / 16;
        const uint32_t down_K = inter, down_N = hidden;
        const uint32_t down_tk = down_K / 16, down_tn = down_N / 16;
        const size_t tw = static_cast<size_t>(ink::exl3_tile_words(static_cast<uint32_t>(bits_x2)));

        auto make_t = [&](uint32_t tk, uint32_t tn) {
            std::vector<uint32_t> t(static_cast<size_t>(tk) * tn * tw);
            for (auto& w : t) w = rng();
            return t;
        };
        auto make_s = [&](uint32_t n) {
            std::vector<uint16_t> s(n);
            for (auto& v : s) v = static_cast<uint16_t>(0x3C00 + (rng() % 256));
            return s;
        };

        auto gt = make_t(gate_tk, gate_tn), ut = make_t(gate_tk, gate_tn), dt = make_t(down_tk, down_tn);
        auto gs = make_s(gate_K), gv = make_s(gate_N);
        auto us = make_s(gate_K), uv = make_s(gate_N);
        auto ds = make_s(down_K), dv = make_s(down_N);
        std::vector<float> x(hidden), go(inter, 0.0f), uo(inter, 0.0f), act_buf(inter, 0.0f), y(hidden, 0.0f);
        for (auto& v : x) v = 0.001f;

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < reps; ++i) {
            std::fill(go.begin(), go.end(), 0.0f);
            std::fill(uo.begin(), uo.end(), 0.0f);
            std::fill(y.begin(), y.end(), 0.0f);
            ink::exl3_gemv_cpu_avx2(x.data(), gt.data(), gs.data(), gv.data(), go.data(), 1, gate_N, gate_K, bits_x2, false);
            ink::exl3_gemv_cpu_avx2(x.data(), ut.data(), us.data(), uv.data(), uo.data(), 1, gate_N, gate_K, bits_x2, false);
            for (uint32_t j = 0; j < inter; ++j) act_buf[j] = go[j] / (1.0f + std::exp(-go[j])) * uo[j];
            ink::exl3_gemv_cpu_avx2(act_buf.data(), dt.data(), ds.data(), dv.data(), y.data(), 1, down_N, down_K, bits_x2, false);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms_1t = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

        double ms_per_tok_1t = ms_1t * 6.0 * 40.0;
        printf("  1-thread full-expert: %.3f ms/expert -> %.1f ms/tok (6-of-384 x 40L)\n", ms_1t, ms_per_tok_1t);
        for (int cores : {4, 8, 16, 64}) {
            double ms_per_tok = ms_per_tok_1t / cores;
            double tok_per_s = 1000.0 / ms_per_tok;
            printf("  %d-core projected: %.1f ms/tok -> %.1f tok/s\n", cores, ms_per_tok, tok_per_s);
        }
    }

    bench_zipf_admission(40, 384, 6, 5000, 6.0);
    bench_zipf_admission(40, 384, 6, 5000, 10.0);

    printf("\n=== Benchmark complete ===\n");
    return 0;
}
