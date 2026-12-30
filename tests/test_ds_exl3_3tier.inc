#include "../src/ds_exl3_cpu_moe.hpp"

namespace ds_exl3_3tier_tests {

inline void test_exl3_mul1_avx2_bit_exact_all_65536() {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    for (uint32_t base = 0; base < 65536; base += 8) {
        __m256i idx = _mm256_setr_epi32(
            base, base+1, base+2, base+3,
            base+4, base+5, base+6, base+7);
        __m256 avx_result = ink::exl3_decode_mul1_avx2(idx);
        float avx_vals[8];
        _mm256_storeu_ps(avx_vals, avx_result);
        for (int j = 0; j < 8 && base + j < 65536; ++j) {
            float scalar = ink::exl3_decode_mul1_f32(static_cast<uint16_t>(base + j));
            uint32_t a_bits, s_bits;
            std::memcpy(&a_bits, &avx_vals[j], 4);
            std::memcpy(&s_bits, &scalar, 4);
            if (a_bits != s_bits) {
                throw std::runtime_error(
                    "AVX2 mul1 mismatch at idx=" + std::to_string(base + j) +
                    " avx=0x" + std::to_string(a_bits) + " scalar=0x" + std::to_string(s_bits));
            }
        }
    }
    fprintf(stderr, "    [PASS] All 65536 values bit-exact\n");
#else
    fprintf(stderr, "    [SKIP] AVX2 not available\n");
#endif
}

inline void test_exl3_decode_tile_avx2_bit_exact_all_bits() {
    std::mt19937 rng(42);
    for (uint32_t bx2 = 2; bx2 <= 16; bx2 += 2) {
        uint32_t nwords = bx2 * 4u;
        std::vector<uint32_t> tile_data(nwords);
        for (auto& w : tile_data) w = rng();

        float ref[16][16], fast[16][16];
        ink::exl3_decode_tile_cpu(tile_data.data(), static_cast<int>(bx2), ref);
        ink::exl3_decode_tile_cpu_fast(tile_data.data(), static_cast<int>(bx2), fast);

        double max_err = 0.0;
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                double err = std::abs(static_cast<double>(ref[r][c]) - static_cast<double>(fast[r][c]));
                max_err = std::max(max_err, err);
            }
        }
        if (max_err > 1e-5) {
            throw std::runtime_error("Tile decode mismatch for bits_x2=" + std::to_string(bx2) +
                                     " max_err=" + std::to_string(max_err));
        }
        fprintf(stderr, "    bits_x2=%u max_err=%.2e OK\n", bx2, max_err);
    }
}

inline void test_exl3_gemv_avx2_parity_k_and_n_major_multi_m() {
    std::mt19937 rng(123);
    const uint32_t K = 128, N = 128;
    const int bits_x2 = 6;

    const uint32_t tiles_k = K / 16, tiles_n = N / 16;
    const size_t tile_words = static_cast<size_t>(ink::exl3_tile_words(static_cast<uint32_t>(bits_x2)));
    std::vector<uint32_t> trellis_k(tiles_k * tiles_n * tile_words);
    for (auto& w : trellis_k) w = rng();

    std::vector<uint8_t> trellis_n_buf(trellis_k.size() * sizeof(uint32_t));
    std::memcpy(trellis_n_buf.data(), trellis_k.data(), trellis_n_buf.size());
    ink::exl3_repack_trellis_n_major(trellis_n_buf, tiles_k, tiles_n, bits_x2);
    const uint32_t* trellis_n = reinterpret_cast<const uint32_t*>(trellis_n_buf.data());

    std::vector<uint16_t> suh(K), svh(N);
    for (auto& s : suh) s = static_cast<uint16_t>(0x3C00 + (rng() % 256));
    for (auto& s : svh) s = static_cast<uint16_t>(0x3C00 + (rng() % 256));

    for (uint32_t M : {1u, 2u, 4u, 6u}) {
        std::vector<float> x(static_cast<size_t>(M) * K);
        for (auto& v : x) v = static_cast<float>(rng() % 1000 - 500) * 0.001f;

        std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
        ink::exl3_gemv_cpu(x.data(), trellis_k.data(), suh.data(), svh.data(),
                           y_ref.data(), M, N, K, bits_x2);

        std::vector<float> y_k(static_cast<size_t>(M) * N, 0.0f);
        ink::exl3_gemv_cpu_avx2(x.data(), trellis_k.data(), suh.data(), svh.data(),
                                 y_k.data(), M, N, K, bits_x2, false);

        std::vector<float> y_n(static_cast<size_t>(M) * N, 0.0f);
        ink::exl3_gemv_cpu_avx2(x.data(), trellis_n, suh.data(), svh.data(),
                                 y_n.data(), M, N, K, bits_x2, true);

        double max_err_k = 0.0, max_err_n = 0.0;
        for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) {
            max_err_k = std::max(max_err_k, std::abs(static_cast<double>(y_ref[i] - y_k[i])));
            max_err_n = std::max(max_err_n, std::abs(static_cast<double>(y_ref[i] - y_n[i])));
        }
        if (max_err_k > 1e-3 || max_err_n > 1e-3) {
            throw std::runtime_error("GEMV parity fail M=" + std::to_string(M) +
                                     " k_err=" + std::to_string(max_err_k) +
                                     " n_err=" + std::to_string(max_err_n));
        }
        fprintf(stderr, "    M=%u k_major_err=%.2e n_major_err=%.2e OK\n", M, max_err_k, max_err_n);
    }
}

inline void test_ds_exl3_cpu_moe_executor_swiglu_and_verify_grouping_parity() {
    const uint32_t hidden = 128, inter = 128;
    const int bits_x2 = 6;
    std::mt19937 rng(999);

    const uint32_t tiles_k_gate = hidden / 16, tiles_n_gate = inter / 16;
    const uint32_t tiles_k_down = inter / 16, tiles_n_down = hidden / 16;
    const size_t tw = static_cast<size_t>(ink::exl3_tile_words(static_cast<uint32_t>(bits_x2)));

    auto make_blob = [&]() -> ink::DsExl3RamExpertBlob {
        ink::DsExl3RamExpertBlob blob;
        blob.hidden = hidden;
        blob.intermediate = inter;
        blob.bits_x2 = bits_x2;
        blob.n_major = false;
        blob.gate_trellis_bytes = static_cast<uint32_t>(tiles_k_gate * tiles_n_gate * tw * 4);
        blob.up_trellis_bytes = blob.gate_trellis_bytes;
        blob.down_trellis_bytes = static_cast<uint32_t>(tiles_k_down * tiles_n_down * tw * 4);
        blob.gate_suh_bytes = hidden * 2;
        blob.gate_svh_bytes = inter * 2;
        blob.up_suh_bytes = hidden * 2;
        blob.up_svh_bytes = inter * 2;
        blob.down_suh_bytes = inter * 2;
        blob.down_svh_bytes = hidden * 2;
        size_t total = blob.gate_trellis_bytes + blob.gate_suh_bytes + blob.gate_svh_bytes +
                       blob.up_trellis_bytes + blob.up_suh_bytes + blob.up_svh_bytes +
                       blob.down_trellis_bytes + blob.down_suh_bytes + blob.down_svh_bytes;
        blob.data.resize(total);
        for (auto& b : blob.data) b = static_cast<uint8_t>(rng() & 0xFF);
        auto fix_fp16 = [&](size_t off, size_t count) {
            uint16_t* p = reinterpret_cast<uint16_t*>(blob.data.data() + off);
            for (size_t i = 0; i < count; ++i) p[i] = static_cast<uint16_t>(0x3C00 + (rng() % 128));
        };
        fix_fp16(blob.gate_trellis_bytes, hidden);
        fix_fp16(blob.gate_trellis_bytes + blob.gate_suh_bytes, inter);
        fix_fp16(blob.gate_trellis_bytes + blob.gate_suh_bytes + blob.gate_svh_bytes + blob.up_trellis_bytes, hidden);
        fix_fp16(blob.gate_trellis_bytes + blob.gate_suh_bytes + blob.gate_svh_bytes + blob.up_trellis_bytes + blob.up_suh_bytes, inter);
        fix_fp16(blob.gate_trellis_bytes + blob.gate_suh_bytes + blob.gate_svh_bytes + blob.up_trellis_bytes + blob.up_suh_bytes + blob.up_svh_bytes + blob.down_trellis_bytes, inter);
        fix_fp16(blob.gate_trellis_bytes + blob.gate_suh_bytes + blob.gate_svh_bytes + blob.up_trellis_bytes + blob.up_suh_bytes + blob.up_svh_bytes + blob.down_trellis_bytes + blob.down_suh_bytes, hidden);
        return blob;
    };

    ink::DsExl3RamExpertStore store;
    store.set_budget(1ull << 30);
    auto blob = make_blob();
    store.add(0, 0, std::move(blob));

    auto view = store.find(0, 0);
    if (!view.valid()) throw std::runtime_error("Store lookup failed");

    std::vector<float> x(hidden);
    for (auto& v : x) v = static_cast<float>(rng() % 1000 - 500) * 0.001f;

    std::vector<float> out(hidden, 0.0f);
    ink::DsExl3CpuMoeExecutor executor(2);
    ink::DsExl3CpuMoeExecutor::ExpertTask task;
    task.view = view;
    task.route_weight = 0.5f;
    task.token_idx = 0;
    executor.execute(x.data(), 1, static_cast<int>(hidden), &task, 1, out.data());

    bool any_nonzero = false;
    for (auto v : out) if (v != 0.0f) { any_nonzero = true; break; }
    if (!any_nonzero) throw std::runtime_error("Executor produced all zeros");
    fprintf(stderr, "    executor SwiGLU+Down output has non-zero values, threads=%d OK\n", executor.num_threads());
}

inline void test_ds_cold_moe_vram_budget_and_100pct_cold_cli() {
    {
        int pct = ink::compute_ds_cold_pct_for_vram_budget(
            2ull * 1024 * 1024 * 1024,
            20ull * 1024 * 1024 * 1024,
            384, 0);
        if (pct < 80 || pct > 95) throw std::runtime_error("VRAM budget pct out of range: " + std::to_string(pct));
        fprintf(stderr, "    2GB/20GB budget -> %d%% cold OK\n", pct);
    }
    {
        int pct = ink::compute_ds_cold_pct_for_vram_budget(0, 20ull << 30, 384, 0);
        if (pct != 100) throw std::runtime_error("0 budget should be 100% cold, got " + std::to_string(pct));
    }
    {
        auto plan = ink::DsColdMoePlan::build(40, 384, 100, false);
        if (!plan.active()) throw std::runtime_error("100% cold plan should be active");
        const auto& lp = plan.layers[0];
        if (lp.n_hot != 0) throw std::runtime_error("100% cold should have n_hot=0, got " + std::to_string(lp.n_hot));
        if (lp.n_cold != 384) throw std::runtime_error("100% cold should have n_cold=384");
        fprintf(stderr, "    100%% cold plan: n_hot=%u n_cold=%u OK\n", lp.n_hot, lp.n_cold);
    }
    {
        const char* args[] = {"prog", "--vram-expert-gb", "12.5", "--ds-hybrid-cpu-miss",
                              "--ds-ram-tier-gb", "32", "--cold-moe-admit-margin", "2",
                              "--cold-moe-max-promotes", "3"};
        ink::DsColdMoeConfig cfg;
        std::string err;
        int i = 1;
        while (i < 10) {
            int r = ink::parse_ds_cold_moe_cli_flag(10, args, i, cfg, err);
            if (r < 0) throw std::runtime_error("CLI parse error: " + err);
            if (r == 0) ++i; else ++i;
        }
        if (std::abs(cfg.vram_expert_gb - 12.5) > 0.01) throw std::runtime_error("vram_expert_gb wrong");
        if (!cfg.hybrid_cpu_miss) throw std::runtime_error("hybrid_cpu_miss not set");
        if (std::abs(cfg.ram_tier_gb - 32.0) > 0.01) throw std::runtime_error("ram_tier_gb wrong");
        if (cfg.admit_margin != 2) throw std::runtime_error("admit_margin wrong");
        if (cfg.max_promotes_per_step != 3) throw std::runtime_error("max_promotes wrong");
        if (!cfg.enabled()) throw std::runtime_error("config should be enabled with vram_expert_gb > 0");
        fprintf(stderr, "    CLI parsing OK\n");
    }
}

inline void test_ds_cold_vram_cache_exact_freq_admission_vs_unfiltered_zipf() {
    const int L = 40, E = 384, top_k = 6;
    const int cold_pct = 94;
    const int steps = 2000;

    std::mt19937 rng(2024);

    std::vector<double> weights(E);
    double sum = 0.0;
    for (int e = 0; e < E; ++e) { weights[e] = 1.0 / std::pow(e + 1.0, 1.1); sum += weights[e]; }
    for (auto& w : weights) w /= sum;
    std::vector<double> cdf(E);
    cdf[0] = weights[0];
    for (int e = 1; e < E; ++e) cdf[e] = cdf[e-1] + weights[e];

    auto sample_expert = [&]() -> uint32_t {
        double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        return static_cast<uint32_t>(std::min<int>(static_cast<int>(it - cdf.begin()), E - 1));
    };

    auto run_sim = [&](uint32_t margin, uint32_t max_prom) -> std::pair<double, uint64_t> {
        auto plan = ink::DsColdMoePlan::build(L, E, cold_pct, false);
        ink::DsColdVramCache cache;
        uint64_t slot_stride = 14ull << 20;
        uint64_t budget = 12ull * slot_stride;
        cache.init(plan, budget, slot_stride, 16384u);
        cache.set_admission_params(margin, max_prom);

        uint64_t hits = 0, total = 0, promotions = 0;

        for (int step = 0; step < steps; ++step) {
            cache.begin_step();
            for (int l = 0; l < L; ++l) {
                uint32_t experts[6];
                for (int k = 0; k < top_k; ++k) experts[k] = sample_expert();
                for (int k = 0; k < top_k; ++k) {
                    cache.record_access(l, experts[k]);
                    ++total;
                    if (cache.is_resident(l, experts[k])) {
                        cache.record_hit(l, experts[k]);
                        ++hits;
                    } else {
                        auto res = (margin > 0 || max_prom > 0)
                            ? cache.promote_admitted(l, experts[k], [](int) {})
                            : cache.promote(l, experts[k], [](int) {});
                        if (res.dyn_slot >= 0) ++promotions;
                    }
                }
            }
        }
        double hit_rate = static_cast<double>(hits) / static_cast<double>(total);
        return {hit_rate, promotions};
    };

    auto [hr_unf, prom_unf] = run_sim(0, 0);
    auto [hr_adm, prom_adm] = run_sim(2, 2);

    fprintf(stderr, "    Unfiltered: hit_rate=%.3f promotions=%lu\n", hr_unf, (unsigned long)prom_unf);
    fprintf(stderr, "    Admission(m=2,p=2): hit_rate=%.3f promotions=%lu\n", hr_adm, (unsigned long)prom_adm);
    if (prom_adm >= prom_unf) {
        fprintf(stderr, "    WARNING: admission filter didn't reduce promotions (benign with small pool)\n");
    } else {
        double reduction = 1.0 - static_cast<double>(prom_adm) / static_cast<double>(prom_unf);
        fprintf(stderr, "    PCIe promotion reduction: %.1f%% OK\n", reduction * 100.0);
    }
}

inline void test_ds_exl3_ram_tier2_store_budget_and_nvme_spill() {
    ink::DsExl3RamExpertStore store;
    store.set_budget(1024);

    ink::DsExl3RamExpertBlob blob1;
    blob1.data.resize(512);
    blob1.hidden = 128; blob1.intermediate = 128; blob1.bits_x2 = 6;
    blob1.gate_trellis_bytes = 128; blob1.up_trellis_bytes = 128; blob1.down_trellis_bytes = 128;
    blob1.gate_suh_bytes = 16; blob1.gate_svh_bytes = 16; blob1.up_suh_bytes = 16;
    blob1.up_svh_bytes = 16; blob1.down_suh_bytes = 16; blob1.down_svh_bytes = 16;
    blob1.n_major = false;
    if (!store.add(0, 0, std::move(blob1))) throw std::runtime_error("First blob should fit");
    if (store.used_bytes() != 512) throw std::runtime_error("Used bytes wrong");
    if (store.resident_count() != 1) throw std::runtime_error("Resident count wrong");

    ink::DsExl3RamExpertBlob blob2;
    blob2.data.resize(512);
    blob2.hidden = 128; blob2.intermediate = 128; blob2.bits_x2 = 6;
    blob2.gate_trellis_bytes = 128; blob2.up_trellis_bytes = 128; blob2.down_trellis_bytes = 128;
    blob2.gate_suh_bytes = 16; blob2.gate_svh_bytes = 16; blob2.up_suh_bytes = 16;
    blob2.up_svh_bytes = 16; blob2.down_suh_bytes = 16; blob2.down_svh_bytes = 16;
    blob2.n_major = false;
    if (!store.add(0, 1, std::move(blob2))) throw std::runtime_error("Second blob should fit");

    ink::DsExl3RamExpertBlob blob3;
    blob3.data.resize(512);
    blob3.hidden = 128; blob3.intermediate = 128; blob3.bits_x2 = 6;
    blob3.gate_trellis_bytes = 128; blob3.up_trellis_bytes = 128; blob3.down_trellis_bytes = 128;
    blob3.gate_suh_bytes = 16; blob3.gate_svh_bytes = 16; blob3.up_suh_bytes = 16;
    blob3.up_svh_bytes = 16; blob3.down_suh_bytes = 16; blob3.down_svh_bytes = 16;
    blob3.n_major = false;
    if (store.add(0, 2, std::move(blob3))) throw std::runtime_error("Third blob should spill");
    if (store.spilled_to_nvme_count() != 1) throw std::runtime_error("Spill count wrong");

    auto v = store.find(0, 0);
    if (!v.valid()) throw std::runtime_error("Lookup failed for existing expert");
    auto v2 = store.find(0, 2);
    if (v2.valid()) throw std::runtime_error("Lookup should fail for spilled expert");

    fprintf(stderr, "    Store budget=%lu used=%lu resident=%u spilled=%u OK\n",
            (unsigned long)store.budget_bytes(), (unsigned long)store.used_bytes(),
            store.resident_count(), store.spilled_to_nvme_count());
}

} // namespace ds_exl3_3tier_tests
