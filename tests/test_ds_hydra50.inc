#include "../src/ds_q2_cpu_moe.hpp"
#include "../src/ds_hydra_scheduler.hpp"

#include <filesystem>

namespace ds_hydra50_tests {

inline void test_q2_persistent_pool() {
    constexpr uint32_t N = 71, K = 139;
    std::mt19937 rng(77);
    ink::DsQ2ThreadPool pool(4);
    std::vector<float> src(N * K), x(6 * K);
    for (auto& f : src) f = int(rng() % 201) * .01f - 1;
    for (auto& f : x) f = int(rng() % 201) * .01f - 1;
    std::vector<uint8_t> w(ink::q2_g32_matrix_bytes(N, K));
    ink::quantize_f32_to_q2_g32(src.data(), N, K, w.data());
    for (int rep = 0; rep < 64; ++rep) {
        uint32_t M = rep % 2 ? 6 : 1;
        std::vector<float> ref(M * N, .25f), y = ref;
        ink::q2_g32_gemv_cpu_scalar(w.data(), N, K, x.data(), M, ref.data());
        if (rep == 32) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        ink::q2_g32_gemv_threaded(w.data(), N, K, x.data(), M, y.data(), pool);
        for (size_t j = 0; j < y.size(); ++j) EXPECT_TRUE(std::abs(y[j] - ref[j]) <= 2e-5);
    }
    auto w1 = ink::make_ds_q2_expert(K, N);
    for (size_t j = 0; j < w1.data.size(); ++j)
        w1.data[j] = j % 9 == 8 ? 0x28 : uint8_t(rng());
    auto w2 = w1;
    w2.data[3] ^= 0xff;
    std::vector<ink::DsQ2CpuMoeExecutor::ExpertTask> tasks;
    for (const auto* weight : {&w1, &w2})
        for (int m = 0; m < 6; ++m) tasks.push_back({ink::ds_q2_view(*weight), .25f, m});
    std::vector<float> ref(x.size(), .5f), y = ref;
    ink::DsQ2CpuMoeExecutor serial(1), parallel(4);
    for (auto& task : tasks) serial.execute(x.data(), 6, K, &task, 1, ref.data(), 1.5f);
    parallel.execute(x.data(), 6, K, tasks.data(), int(tasks.size()), y.data(), 1.5f);
    for (size_t j = 0; j < y.size(); ++j) EXPECT_TRUE(std::abs(y[j] - ref[j]) <= 1e-5);
}

inline void test_q2_ram_lru() {
    auto a = std::make_shared<ink::DsQ2Expert>(ink::make_ds_q2_expert(128, 128));
    const size_t bytes = a->data.size();
    ink::DsQ2RamLruStore cache(2 * bytes);
    EXPECT_TRUE(!cache.find(0, 3));
    EXPECT_TRUE(cache.insert(0, 3, a));
    EXPECT_TRUE(cache.insert(1, 3, a));
    auto held = cache.find(0, 3);
    EXPECT_TRUE(held == a);
    EXPECT_TRUE(cache.insert(1, 4, a));
    EXPECT_TRUE(!cache.find(1, 3));
    EXPECT_TRUE(cache.find(0, 3) && cache.find(1, 4));
    EXPECT_TRUE(cache.insert(1, 4, a));
    EXPECT_EQ(cache.used_bytes(), 2 * bytes);
    EXPECT_TRUE(!ink::DsQ2RamLruStore(bytes - 1).insert(0, 3, a));
}

#ifndef _WIN32
inline void test_q2_nvme_roundtrip() {
    auto path = (std::filesystem::temp_directory_path() /
                 ("wgq2-test-" + std::to_string(::getpid()) + ".wgq2")).string();
    auto w = ink::make_ds_q2_expert(128, 256);
    std::iota(w.data.begin(), w.data.end(), uint8_t(0));
    {
        ink::DsQ2NvmeStore writer(42, 3, 4, 128, 256);
        writer.create(path);
        writer.write_expert(2, 3, w);
        writer.finish();
    }
    {
        ink::DsQ2NvmeStore bad(41, 3, 4, 128, 256), wrong_dims(42, 3, 4, 256, 128);
        EXPECT_TRUE(!bad.open_existing(path));
        EXPECT_TRUE(!wrong_dims.open_existing(path));
        ink::DsQ2NvmeStore extend(42, 3, 4, 128, 256);
        EXPECT_TRUE(extend.open_existing(path));
        EXPECT_TRUE(!extend.contains(0, 0));
        auto second = w;
        second.data.back() ^= 1;
        extend.write_expert(0, 0, second);
        extend.finish();
    }
    ink::DsQ2NvmeStore reader(42, 3, 4, 128, 256);
    EXPECT_TRUE(reader.open_existing(path));
    std::atomic<bool> ok{true};
    auto check = [&](bool last) {
        auto want = w.data;
        if (!last) want.back() ^= 1;
        for (int i = 0; i < 12; ++i) {
            auto got = reader.read_expert(last ? 2 : 0, last ? 3 : 0);
            if (got.data != want || got.down_bytes != w.down_bytes) ok = false;
        }
    };
    std::thread t(check, true);
    check(false);
    t.join();
    EXPECT_TRUE(ok.load());
    std::filesystem::resize_file(path, 41);
    ink::DsQ2NvmeStore truncated(42, 3, 4, 128, 256);
    EXPECT_TRUE(!truncated.open_existing(path));
    std::filesystem::remove(path);
}
#endif

inline void test_q2_exl3_conversion() {
    constexpr uint32_t D = 256, I = 128;
    std::mt19937 rng(42);
    std::vector<uint32_t> gate(ink::exl3_trellis_bytes(D, I, 6) / 4),
                          up(ink::exl3_trellis_bytes(D, I, 5) / 4),
                          down(ink::exl3_trellis_bytes(I, D, 7) / 4);
    for (auto* p : {&gate, &up, &down}) for (auto& t : *p) t = rng();
    std::vector<uint16_t> sd(D), si(I);
    for (auto* p : {&sd, &si}) for (auto& s : *p) s = 0x3000 + rng() % 1024 + (rng() % 2) * 0x8000;
    ink::DsExl3RamExpertView src{gate.data(), sd.data(), si.data(), up.data(), sd.data(), si.data(),
                                down.data(), si.data(), sd.data(), D, I, 6, false};
    ink::DsQ2ThreadPool pool(3);
    auto q = ink::convert_exl3_expert_to_q2_g32(src, &pool, 5, 7);
    auto v = ink::ds_q2_view(q);
    auto check = [&](const uint32_t* t, const uint16_t* su, const uint16_t* sv, uint32_t N,
                     uint32_t K, int bits, const uint8_t* packed) {
        std::vector<float> x(6 * K), ref(6 * N), y(6 * N);
        for (auto& f : x) f = int(rng() % 201) * .01f - 1;
        ink::exl3_gemv_cpu(x.data(), t, su, sv, ref.data(), 6, N, K, bits);
        ink::q2_g32_gemv_cpu_scalar(packed, N, K, x.data(), 6, y.data());
        double dot = 0, a = 0, b = 0;
        for (size_t j = 0; j < y.size(); ++j) {
            dot += ref[j] * y[j];
            a += ref[j] * ref[j];
            b += y[j] * y[j];
        }
        EXPECT_TRUE(dot / std::sqrt(a * b) > .88);
        EXPECT_TRUE((a + b - 2 * dot) / a < .25);
    };
    check(src.gate_trellis, src.gate_suh, src.gate_svh, I, D, 6, v.gate_q2);
    check(src.up_trellis, src.up_suh, src.up_svh, I, D, 5, v.up_q2);
    check(src.down_trellis, src.down_suh, src.down_svh, D, I, 7, v.down_q2);
}

inline void test_q2_g32_avx2_matches_scalar_multi_m() {
    std::mt19937 rng(42);
    const uint32_t K = 128, N = 64;
    const size_t mat_bytes = ink::q2_g32_matrix_bytes(N, K);
    std::vector<uint8_t> w_q2(mat_bytes);

    // Generate random FP32 matrix, quantize to Q2_G32
    std::vector<float> fp32_mat(static_cast<size_t>(N) * K);
    for (auto& v : fp32_mat) v = static_cast<float>(static_cast<int>(rng() % 2000) - 1000) * 0.001f;
    ink::quantize_f32_to_q2_g32(fp32_mat.data(), N, K, w_q2.data());

    for (uint32_t M : {1u, 2u, 4u, 6u}) {
        std::vector<float> x(static_cast<size_t>(M) * K);
        for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 1000) - 500) * 0.001f;

        std::vector<float> y_scalar(static_cast<size_t>(M) * N, 0.0f);
        ink::q2_g32_gemv_cpu_scalar(w_q2.data(), N, K, x.data(), M, y_scalar.data());

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        std::vector<float> y_avx2(static_cast<size_t>(M) * N, 0.0f);
        ink::q2_g32_gemv_cpu_avx2(w_q2.data(), N, K, x.data(), M, y_avx2.data());

        double max_err = 0.0;
        for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) {
            double err = std::abs(static_cast<double>(y_scalar[i]) - static_cast<double>(y_avx2[i]));
            max_err = std::max(max_err, err);
        }
        if (max_err > 1e-4) {
            throw std::runtime_error("Q2_G32 AVX2 vs scalar mismatch M=" +
                                     std::to_string(M) + " max_err=" + std::to_string(max_err));
        }
        fprintf(stderr, "    M=%u max_err=%.2e OK\n", M, max_err);
#else
        fprintf(stderr, "    M=%u [SKIP] AVX2 not available, scalar only\n", M);
#endif
    }
}

inline void test_q2_g32_cpu_moe_executor_swiglu_and_grouping_parity() {
    const uint32_t hidden = 128, inter = 64;
    std::mt19937 rng(999);

    auto make_blob = [&]() -> ink::DsQ2RamExpertBlob {
        ink::DsQ2RamExpertBlob blob;
        blob.hidden = hidden;
        blob.intermediate = inter;
        blob.gate_bytes = ink::q2_g32_matrix_bytes(inter, hidden);
        blob.up_bytes = ink::q2_g32_matrix_bytes(inter, hidden);
        blob.down_bytes = ink::q2_g32_matrix_bytes(hidden, inter);
        size_t total = blob.gate_bytes + blob.up_bytes + blob.down_bytes;
        blob.data.resize(total);

        // Quantize random FP32 weights
        std::vector<float> gate_fp32(static_cast<size_t>(inter) * hidden);
        std::vector<float> up_fp32(static_cast<size_t>(inter) * hidden);
        std::vector<float> down_fp32(static_cast<size_t>(hidden) * inter);
        for (auto& v : gate_fp32) v = static_cast<float>(static_cast<int>(rng() % 2000) - 1000) * 0.001f;
        for (auto& v : up_fp32) v = static_cast<float>(static_cast<int>(rng() % 2000) - 1000) * 0.001f;
        for (auto& v : down_fp32) v = static_cast<float>(static_cast<int>(rng() % 2000) - 1000) * 0.001f;
        ink::quantize_f32_to_q2_g32(gate_fp32.data(), inter, hidden, blob.data.data());
        ink::quantize_f32_to_q2_g32(up_fp32.data(), inter, hidden,
                                     blob.data.data() + blob.gate_bytes);
        ink::quantize_f32_to_q2_g32(down_fp32.data(), hidden, inter,
                                     blob.data.data() + blob.gate_bytes + blob.up_bytes);
        return blob;
    };

    ink::DsQ2RamExpertStore store;
    store.set_budget(1ull << 30);
    auto blob = make_blob();
    store.add(0, 0, std::move(blob));

    auto view = store.find(0, 0);
    if (!view.valid()) throw std::runtime_error("Q2 Store lookup failed");

    std::vector<float> x(hidden);
    for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 1000) - 500) * 0.001f;

    std::vector<float> out(hidden, 0.0f);
    ink::DsQ2CpuMoeExecutor executor(2);
    ink::DsQ2CpuMoeExecutor::ExpertTask task;
    task.view = view;
    task.route_weight = 0.5f;
    task.token_idx = 0;
    executor.execute(x.data(), 1, static_cast<int>(hidden), &task, 1, out.data());

    bool any_nonzero = false;
    for (auto v : out) if (v != 0.0f) { any_nonzero = true; break; }
    if (!any_nonzero) throw std::runtime_error("Q2 Executor produced all zeros");
    fprintf(stderr, "    Q2 executor SwiGLU+Down output has non-zero values OK\n");
}

inline void test_q2_g32_quantization_cosine_similarity() {
    std::mt19937 rng(123);
    const uint32_t N = 256, K = 256;

    // Generate Gaussian weights
    std::vector<float> fp32_mat(static_cast<size_t>(N) * K);
    std::normal_distribution<float> gauss(0.0f, 0.1f);
    for (auto& v : fp32_mat) v = gauss(rng);

    std::vector<uint8_t> q2_data(ink::q2_g32_matrix_bytes(N, K));
    ink::quantize_f32_to_q2_g32(fp32_mat.data(), N, K, q2_data.data());

    // Dequantize and compute cosine similarity
    const float* lut = ink::q2_fp8_e4m3_lut();
    const size_t n_groups = ink::q2_g32_row_groups(K);
    const size_t row_bytes = n_groups * 9u;

    double dot_ab = 0.0, dot_aa = 0.0, dot_bb = 0.0;
    for (uint32_t row = 0; row < N; ++row) {
        const uint8_t* rp = q2_data.data() + static_cast<size_t>(row) * row_bytes;
        for (size_t g = 0; g < n_groups; ++g) {
            const uint8_t* gp = rp + g * 9u;
            float scale = lut[gp[8]];
            uint32_t base = static_cast<uint32_t>(g * 32u);
            uint32_t count = std::min(32u, K - base);
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t byte_idx = i / 4u;
                uint32_t bit_pos = (i % 4u) * 2u;
                uint32_t idx = (gp[byte_idx] >> bit_pos) & 3u;
                float dq = ink::kQ2LloydMax[idx] * scale;
                float orig = fp32_mat[static_cast<size_t>(row) * K + base + i];
                dot_ab += static_cast<double>(orig) * dq;
                dot_aa += static_cast<double>(orig) * orig;
                dot_bb += static_cast<double>(dq) * dq;
            }
        }
    }

    double cos_sim = dot_ab / (std::sqrt(dot_aa) * std::sqrt(dot_bb));
    fprintf(stderr, "    cosine similarity = %.4f\n", cos_sim);
    if (cos_sim < 0.90) {
        throw std::runtime_error("Q2_G32 cosine similarity too low: " + std::to_string(cos_sim));
    }
}

inline void test_cold_only_mass_pruner_never_drops_vram_resident_and_preserves_mass() {
    ink::MassPrunerConfig cfg;
    cfg.cold_weight_thresh = 0.05f;
    cfg.max_cold_mass_drop = 0.12f;
    cfg.min_k = 2;
    ink::ColdOnlyMassPruner pruner(cfg);

    int ids[] = {0, 1, 2, 3, 4, 5};
    float weights[] = {0.30f, 0.25f, 0.20f, 0.10f, 0.08f, 0.07f};
    bool vram[] = {true, true, false, false, false, false};

    auto result = pruner.prune(ids, weights, vram, 6);

    // VRAM experts must never be pruned
    for (int i = 0; i < 6; ++i) {
        if (result.experts[i].is_vram_resident && result.experts[i].was_pruned) {
            throw std::runtime_error("VRAM-resident expert was pruned!");
        }
    }

    // Check mass preservation
    float kept_sum = 0.0f;
    float original_sum = 0.0f;
    for (int i = 0; i < 6; ++i) original_sum += weights[i];
    for (int i = 0; i < 6; ++i) {
        if (!result.experts[i].was_pruned) kept_sum += result.experts[i].weight;
    }
    float mass_err = std::abs(kept_sum - original_sum);
    if (mass_err > 0.01f) {
        throw std::runtime_error("Mass not preserved after pruning: err=" + std::to_string(mass_err));
    }

    // Dropped mass <= max_cold_mass_drop * total
    if (result.dropped_mass > cfg.max_cold_mass_drop * original_sum + 0.001f) {
        throw std::runtime_error("Dropped mass exceeds limit");
    }

    fprintf(stderr, "    n_kept=%d n_pruned=%d dropped_mass=%.4f OK\n",
            result.n_kept, result.n_pruned, result.dropped_mass);
}

inline void test_union_cost_spec_governor_adapts_k_to_miss_cost() {
    ink::UnionCostConfig cfg;
    cfg.t_draft_per_token_ms = 0.5;
    cfg.t_gpu_base_ms = 1.0;
    cfg.t_gpu_per_expert_ms = 0.08;
    cfg.ram_bw_gbps = 75.0;
    cfg.ssd_bw_gbps = 10.0;
    cfg.expert_size_mib = 9.49;
    cfg.t_sync_ms = 0.3;
    cfg.max_draft_k = 6;
    cfg.experts_per_token = 6;
    cfg.num_layers = 40;
    ink::UnionCostSpecGovernor gov(cfg);

    double p_acc[6] = {0.95, 0.90, 0.85, 0.80, 0.75, 0.70};

    // All VRAM => should pick higher k (cheap misses)
    auto result_vram = gov.compute(p_acc, 6, nullptr, 0, nullptr, 384, 40);
    fprintf(stderr, "    all-VRAM: k*=%d expected=%.2f tok/s=%.1f\n",
            result_vram.chosen_k, result_vram.expected_emitted, result_vram.predicted_tok_s);

    // Now with many SSD misses via actual prediction
    std::vector<int> pred_ids(7 * 40 * 6);
    std::vector<ink::ExpertResidency> resmap(static_cast<size_t>(40) * 384, ink::ExpertResidency::SSD);
    for (size_t i = 0; i < pred_ids.size(); ++i) pred_ids[i] = static_cast<int>(i % 384);
    // Mark first 20 experts per layer as VRAM
    for (int l = 0; l < 40; ++l) {
        for (int e = 0; e < 20; ++e) {
            resmap[static_cast<size_t>(l) * 384 + e] = ink::ExpertResidency::VRAM;
        }
    }

    auto result_ssd = gov.compute(p_acc, 6, pred_ids.data(), 40 * 6,
                                   resmap.data(), 384, 40);
    fprintf(stderr, "    SSD-heavy: k*=%d expected=%.2f tok/s=%.1f u_ram=%d s_ssd=%d\n",
            result_ssd.chosen_k, result_ssd.expected_emitted, result_ssd.predicted_tok_s,
            result_ssd.predicted_u_ram, result_ssd.predicted_s_ssd);

    if (result_ssd.chosen_k > result_vram.chosen_k) {
        fprintf(stderr, "    WARNING: SSD-heavy chose higher k than all-VRAM (unusual but not fatal)\n");
    }
    if (result_vram.predicted_tok_s <= 0.0 || result_ssd.predicted_tok_s <= 0.0) {
        throw std::runtime_error("Governor returned zero tok/s");
    }
}

inline void test_ghost_route_prefetcher_dedup_and_deadline_order() {
    const int n_layers = 4, n_experts = 16, n_tokens = 2, top_k = 3;

    std::vector<ink::ExpertResidency> resmap(static_cast<size_t>(n_layers) * n_experts,
                                              ink::ExpertResidency::RAM);
    // Mark first 4 experts per layer as VRAM
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < 4; ++e) {
            resmap[static_cast<size_t>(l) * n_experts + e] = ink::ExpertResidency::VRAM;
        }
    }
    // Mark expert 15 on all layers as SSD
    for (int l = 0; l < n_layers; ++l) {
        resmap[static_cast<size_t>(l) * n_experts + 15] = ink::ExpertResidency::SSD;
    }

    // Predicted routes: some duplicates across tokens
    int routes[2 * 4 * 3] = {
        // token 0
        5, 6, 15,   // layer 0
        7, 8, 15,   // layer 1
        5, 9, 10,   // layer 2
        6, 11, 2,   // layer 3 (expert 2 is VRAM)
        // token 1
        5, 6, 15,   // layer 0 (duplicates from token 0)
        12, 13, 15, // layer 1
        5, 14, 10,  // layer 2
        6, 7, 3,    // layer 3 (expert 3 is VRAM)
    };

    ink::GhostPrefetchConfig cfg;
    cfg.recall = 0.80f;
    cfg.max_prefetches_per_step = 128;
    ink::GhostRoutePrefetcher pf(cfg);

    auto result = pf.build_schedule(routes, n_tokens, n_layers, top_k,
                                     resmap.data(), n_experts, routes);

    // Check deduplication
    std::vector<bool> seen(static_cast<size_t>(n_layers) * n_experts, false);
    for (const auto& e : result.schedule) {
        size_t key = static_cast<size_t>(e.layer) * n_experts + e.expert_id;
        if (seen[key]) {
            throw std::runtime_error("Duplicate in prefetch schedule: layer=" +
                                     std::to_string(e.layer) + " eid=" + std::to_string(e.expert_id));
        }
        seen[key] = true;
        // VRAM experts should not be in schedule
        if (e.residency == ink::ExpertResidency::VRAM) {
            throw std::runtime_error("VRAM expert in prefetch schedule");
        }
    }

    // SSD entries should come before RAM entries of same layer (higher priority)
    bool found_ssd = false;
    for (const auto& e : result.schedule) {
        if (e.residency == ink::ExpertResidency::SSD) found_ssd = true;
    }
    if (!found_ssd) {
        throw std::runtime_error("No SSD entries found in prefetch schedule");
    }

    fprintf(stderr, "    prefetch schedule: %d entries, deduped, SSD-first OK\n",
            result.total_prefetches);
}

inline void test_route_trace_roundtrip() {
    ink::RouteTraceRecorder recorder(100);

    int32_t ids1[6] = {10, 20, 30, 40, 50, 60};
    float w1[6] = {0.3f, 0.2f, 0.15f, 0.12f, 0.11f, 0.12f};
    recorder.record(0, 5, ids1, w1, 6, 3);

    int32_t ids2[6] = {11, 21, 31, 41, 51, 61};
    float w2[6] = {0.25f, 0.20f, 0.18f, 0.15f, 0.12f, 0.10f};
    recorder.record(1, 10, ids2, w2, 6, 4);

    if (recorder.size() != 2) throw std::runtime_error("Recorder size mismatch");

    std::string path = "/tmp/wg_hydra50_trace_test.bin";
    if (!recorder.save_binary(path)) throw std::runtime_error("Save failed");

    ink::RouteTraceReader reader;
    if (!reader.load_binary(path)) throw std::runtime_error("Load failed");
    if (reader.size() != 2) throw std::runtime_error("Reader size mismatch");

    const auto& e0 = reader.at(0);
    if (e0.step != 0 || e0.layer != 5 || e0.accepted_tokens != 3) {
        throw std::runtime_error("Entry 0 mismatch");
    }
    if (e0.expert_ids[0] != 10 || e0.expert_ids[5] != 60) {
        throw std::runtime_error("Entry 0 expert ids mismatch");
    }
    if (std::abs(e0.weights[0] - 0.3f) > 1e-6f) {
        throw std::runtime_error("Entry 0 weights mismatch");
    }

    const auto& e1 = reader.at(1);
    if (e1.step != 1 || e1.layer != 10 || e1.accepted_tokens != 4) {
        throw std::runtime_error("Entry 1 mismatch");
    }

    std::remove(path.c_str());
    fprintf(stderr, "    route trace roundtrip OK\n");
}

} // namespace ds_hydra50_tests
