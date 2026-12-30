#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

#define WARPGRID_NO_CUDA
#include "../src/exl3_math.hpp"
#include "../src/ds_cold_moe.hpp"
#include "../src/ds_exl3_cpu_moe.hpp"

static void bench_exl3_gemv(uint32_t hidden, uint32_t inter, int bits_x2,
                             bool n_major, int threads, uint32_t M, int reps) {
    std::mt19937 rng(42);
    const uint32_t K = hidden, N = inter;
    const uint32_t tiles_k = K / 16u, tiles_n = N / 16u;
    const size_t tw = static_cast<size_t>(ink::exl3_tile_words(static_cast<uint32_t>(bits_x2)));
    const size_t trellis_words = static_cast<size_t>(tiles_k) * tiles_n * tw;

    std::vector<uint32_t> trellis(trellis_words);
    for (auto& w : trellis) w = rng();

    std::vector<uint8_t> trellis_n_buf;
    const uint32_t* trellis_ptr = trellis.data();
    if (n_major) {
        trellis_n_buf.resize(trellis_words * sizeof(uint32_t));
        std::memcpy(trellis_n_buf.data(), trellis.data(), trellis_n_buf.size());
        ink::exl3_repack_trellis_n_major(trellis_n_buf, tiles_k, tiles_n, bits_x2);
        trellis_ptr = reinterpret_cast<const uint32_t*>(trellis_n_buf.data());
    }

    std::vector<uint16_t> suh(K), svh(N);
    for (auto& s : suh) s = static_cast<uint16_t>(0x3C00 + (rng() % 256));
    for (auto& s : svh) s = static_cast<uint16_t>(0x3C00 + (rng() % 256));

    std::vector<float> x(static_cast<size_t>(M) * K);
    for (auto& v : x) v = static_cast<float>(rng() % 1000 - 500) * 0.001f;
    std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);

    for (int i = 0; i < 2; ++i) {
        ink::exl3_gemv_cpu_avx2(x.data(), trellis_ptr, suh.data(), svh.data(),
                                 y.data(), M, N, K, bits_x2, n_major);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < reps; ++i) {
        ink::exl3_gemv_cpu_avx2(x.data(), trellis_ptr, suh.data(), svh.data(),
                                 y.data(), M, N, K, bits_x2, n_major);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_per_call = elapsed_ms / reps;

    size_t expert_bytes = trellis_words * sizeof(uint32_t) + K * 2 + N * 2;
    double expert_mib = static_cast<double>(expert_bytes) / (1024.0 * 1024.0);

    double total_weights = static_cast<double>(K) * N * M;
    double gweights_per_s = (total_weights / (ms_per_call * 1e-3)) / 1e9;
    double effective_gbps = (static_cast<double>(expert_bytes) * M) / (ms_per_call * 1e-3) / (1024.0 * 1024.0 * 1024.0);

    printf("  %s M=%u: %.3f ms/expert  %.2f Gweights/s  %.2f GB/s effective  (%.1f MiB/expert)\n",
           n_major ? "N-major" : "K-major", M, ms_per_call, gweights_per_s, effective_gbps, expert_mib);
}

static void bench_zipf_admission(int L, int E, int top_k, int steps, double pool_pct) {
    std::mt19937 rng(2024);

    std::vector<double> weights(static_cast<size_t>(E));
    double sum = 0.0;
    for (int e = 0; e < E; ++e) { weights[e] = 1.0 / std::pow(e + 1.0, 1.1); sum += weights[e]; }
    for (auto& w : weights) w /= sum;
    std::vector<double> cdf(static_cast<size_t>(E));
    cdf[0] = weights[0];
    for (int e = 1; e < E; ++e) cdf[e] = cdf[e-1] + weights[e];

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
        auto sim_sample = [&]() -> uint32_t {
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(sim_rng);
            return static_cast<uint32_t>(std::min<int>(
                static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin()), E - 1));
        };

        for (int step = 0; step < steps; ++step) {
            cache.begin_step();
            for (int l = 0; l < L; ++l) {
                for (int k = 0; k < top_k; ++k) {
                    uint32_t e = sim_sample();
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

    printf("\nZipf trace %dL x %dE top-%d, %.0f%% VRAM pool (~%d GB live), %d steps:\n",
           L, E, top_k, pool_pct,
           static_cast<int>(pool_pct * E * 14.0 / 100.0 / 1024.0), steps);
    run("Unfiltered LFU      ", 0, 0);
    run("Exact-Freq(m=2,p=2) ", 2, 2);
}

int main() {
    printf("=== DeepSeek-V4.1-Flash-1214 EXL3 3-Tier Benchmark ===\n");
    printf("\nExpert shape: hidden=5120 intermediate=2304 bits_x2=6 (%.2f MiB/expert)\n",
           static_cast<double>(ink::exl3_trellis_bytes(5120, 2304, 6) +
                               ink::exl3_trellis_bytes(2304, 5120, 6) +
                               ink::exl3_trellis_bytes(5120, 2304, 6) +
                               5120*2 + 2304*2 + 5120*2 + 2304*2 + 2304*2 + 5120*2) / (1024.0 * 1024.0));

    const uint32_t hidden = 5120, inter = 2304;
    const int bits_x2 = 6;
    const int reps = 5;

    printf("\n--- Single-expert GEMV (decode + dot) ---\n");
    for (bool n_maj : {false, true}) {
        for (uint32_t M : {1u, 2u, 4u, 6u}) {
            bench_exl3_gemv(hidden, inter, bits_x2, n_maj, 1, M, reps);
        }
    }

    printf("\n--- Projected decode performance ---\n");
    {
        std::mt19937 rng(42);
        const uint32_t K = hidden, N = inter;
        const uint32_t tiles_k = K / 16, tiles_n = N / 16;
        const size_t tw = static_cast<size_t>(ink::exl3_tile_words(static_cast<uint32_t>(bits_x2)));
        std::vector<uint32_t> trellis(tiles_k * tiles_n * tw);
        for (auto& w : trellis) w = rng();
        std::vector<uint16_t> suh(K), svh(N);
        for (auto& s : suh) s = static_cast<uint16_t>(0x3C00 + (rng() % 256));
        for (auto& s : svh) s = static_cast<uint16_t>(0x3C00 + (rng() % 256));
        std::vector<float> x(K), y(N);
        for (auto& v : x) v = 0.001f;

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < reps; ++i)
            ink::exl3_gemv_cpu_avx2(x.data(), trellis.data(), suh.data(), svh.data(),
                                     y.data(), 1, N, K, bits_x2, false);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms_1t = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

        double ms_per_tok_1t = ms_1t * 6.0 * 40.0;
        printf("  1-thread: %.3f ms/expert -> %.1f ms/tok (6-of-384 x 40L)\n", ms_1t, ms_per_tok_1t);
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
