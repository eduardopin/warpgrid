// DeepSeek-V4-Flash-0731 Precision-First CUDA & 3-Tier Unit Tests.
//
// Tests:
//   1. Always (even without NVIDIA GPU driver):
//      - DeepSeekV4ExpertLayout math and 64-byte alignment
//      - build_expert_blob against synthetic safetensors
//      - dsv4_cpu_mxfp4_expert_accum vs exact FP32 SwiGLU reference math
//   2. When CUDA device is available (cudaGetDeviceCount(&n) == cudaSuccess && n > 0):
//      - Full parity of DeepSeekV4CudaModel against oracle_expected.json (cosine >= 0.9999, argmax 100%)
//      - Resident VRAM mode (vram_budget = 0, ram_budget = 0)
//      - Constrained 3-Tier mode (4 VRAM slots + 4 RAM slots forcing LFU promotions and NVMe pread)
//   3. When no GPU driver is loaded:
//      - Prints "[SKIP] CUDA device unavailable (driver offline); host 3-tier tests PASSED" and returns 0.
#include "json.hpp"
#include "models/deepseek_v4/config.hpp"
#include "models/deepseek_v4/cpu_model.hpp"
#include "models/deepseek_v4/cuda/model.hpp"
#include "models/deepseek_v4/cuda/tier_manager.hpp"
#include "safetensors.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n"; } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    double _da = (double)(a), _db = (double)(b); \
    if (std::isfinite(_da) && std::isfinite(_db) && std::fabs(_da - _db) <= (tol)) { ++g_pass; } \
    else { ++g_fail; std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) \
                     << " got=" << _da << " expected=" << _db << " diff=" << std::fabs(_da - _db) << "\n"; } \
} while (0)

static void test_host_layout_and_math() {
    using namespace ink;

    // 1. Official DeepSeek-V4-Flash-0731 dimensions (D=4096, I=2048)
    auto el_full = DeepSeekV4ExpertLayout::make(4096, 2048);
    CHECK(el_full.total_bytes == 13369344u, "Official routed expert layout == exact 12.75 MiB (13,369,344 B)");
    CHECK(el_full.off_w1 == 0, "off_w1 == 0");
    CHECK(el_full.len_w1 == (size_t)2048 * 2048, "len_w1 == 2048 * 2048");
    CHECK((el_full.off_w1_sc % 64) == 0, "off_w1_sc 64-byte aligned");
    CHECK((el_full.off_w3 % 64) == 0, "off_w3 64-byte aligned");
    CHECK((el_full.off_w3_sc % 64) == 0, "off_w3_sc 64-byte aligned");
    CHECK((el_full.off_w2 % 64) == 0, "off_w2 64-byte aligned");
    CHECK((el_full.off_w2_sc % 64) == 0, "off_w2_sc 64-byte aligned");

    // 2. Synthetic layout (D=64, I=32)
    const int D = 64;
    const int I = 32;
    auto el_synth = DeepSeekV4ExpertLayout::make(D, I);
    CHECK((el_synth.total_bytes % 64) == 0, "Synthetic layout total bytes 64-byte aligned");

    // Construct synthetic expert blob in memory with deterministic weights
    std::vector<uint8_t> blob(el_synth.total_bytes, 0);

    // w1: packed 0x21 (low=1.0, high=0.5), scale=127 (1.0)
    uint8_t* w1_d = blob.data() + el_synth.off_w1;
    uint8_t* w1_s = blob.data() + el_synth.off_w1_sc;
    std::fill(w1_d, w1_d + el_synth.len_w1, 0x21); // E2M1: 1 -> 1.0, 2 -> 0.5
    std::fill(w1_s, w1_s + el_synth.len_w1_sc, 127); // E8M0: 127 -> 2^(127-127) = 1.0

    // w3: packed 0x11 (low=0.5, high=0.5), scale=127 (1.0)
    uint8_t* w3_d = blob.data() + el_synth.off_w3;
    uint8_t* w3_s = blob.data() + el_synth.off_w3_sc;
    std::fill(w3_d, w3_d + el_synth.len_w3, 0x11);
    std::fill(w3_s, w3_s + el_synth.len_w3_sc, 127);

    // w2: packed 0x11 (low=0.5, high=0.5), scale=127 (1.0)
    uint8_t* w2_d = blob.data() + el_synth.off_w2;
    uint8_t* w2_s = blob.data() + el_synth.off_w2_sc;
    std::fill(w2_d, w2_d + el_synth.len_w2, 0x11);
    std::fill(w2_s, w2_s + el_synth.len_w2_sc, 127);

    std::vector<float> x(D, 0.25f);
    std::vector<float> out(D, 0.0f);

    // Run dsv4_cpu_mxfp4_expert_accum
    float route_weight = 1.5f;
    float swiglu_limit = 10.0f;
    dsv4_cpu_mxfp4_expert_accum(x.data(), blob.data(), el_synth, route_weight, swiglu_limit, out.data());

    // Exact analytical check:
    // w1 * x: 32 pairs of (0.25*0.5 + 0.25*1.0) = 12.0 -> clamped to 10.0
    // w3 * x: 32 pairs of (0.25*0.5 + 0.25*0.5) = 8.0
    // act[i] = round_bf16(silu(10.0) * 8.0 * 1.5)
    // w2 * act: 32 * 0.5 * act[i] = 16.0 * act[i]
    const float expected_act = dsv4_math::round_bf16(dsv4_math::silu_f32(10.0f) * 8.0f * 1.5f);
    const float expected_out = 16.0f * expected_act;
    for (int d = 0; d < D; ++d) {
        CHECK_NEAR(out[d], expected_out, 1e-3, "dsv4_cpu_mxfp4_expert_accum exact match");
    }
}

static void test_host_oracle_blob(const std::string& oracle_dir) {
    using namespace ink;
    if (oracle_dir.empty() || !std::filesystem::exists(oracle_dir + "/config.json")) return;

    auto cfg = DeepSeekV4Config::load_file(oracle_dir + "/config.json");
    SafetensorsFile sf;
    sf.open_dir(oracle_dir);
    auto layout = DeepSeekV4ExpertLayout::make(cfg.hidden_size, cfg.moe_intermediate_size);

    // Build contiguous MXFP4 expert blob from synthetic safetensors and compare against DsV4LinearWeight reference
    std::vector<uint8_t> blob(layout.total_bytes, 0);
    build_expert_blob(sf, 0, 0, blob.data(), layout);

    std::vector<float> x((size_t)cfg.hidden_size);
    for (int d = 0; d < cfg.hidden_size; ++d) x[(size_t)d] = 0.01f * (float)((d % 17) - 8);

    std::vector<float> out_blob((size_t)cfg.hidden_size, 0.0f);
    dsv4_cpu_mxfp4_expert_accum(x.data(), blob.data(), layout, 1.25f, cfg.swiglu_limit, out_blob.data());

    // Reference computation using SafetensorsFile + DsV4LinearWeight directly
    auto load_ref = [&](const std::string& w_name, const std::string& s_name) {
        DsV4LinearWeight w;
        const auto& m = sf.info(w_name);
        w.dtype = DsV4WeightDtype::MXFP4;
        w.rows = (int)m.shape[0];
        w.cols = (int)m.shape[1] * 2;
        w.fp4_blk_k = cfg.fp4_block_size;
        sf.load_to_host(w_name, w.data);
        sf.load_to_host(s_name, w.scale);
        return w;
    };
    const std::string p = "layers.0.ffn.experts.0.";
    auto w1 = load_ref(p + "w1.weight", p + "w1.scale");
    auto w3 = load_ref(p + "w3.weight", p + "w3.scale");
    auto w2 = load_ref(p + "w2.weight", p + "w2.scale");

    std::vector<float> g((size_t)cfg.moe_intermediate_size), u((size_t)cfg.moe_intermediate_size),
                       act((size_t)cfg.moe_intermediate_size), out_ref((size_t)cfg.hidden_size, 0.0f);
    w1.matvec(x.data(), g.data(), false);
    w3.matvec(x.data(), u.data(), false);
    for (int i = 0; i < cfg.moe_intermediate_size; ++i) {
        float gv = std::min(g[(size_t)i], cfg.swiglu_limit);
        float uv = std::clamp(u[(size_t)i], -cfg.swiglu_limit, cfg.swiglu_limit);
        act[(size_t)i] = dsv4_math::round_bf16(dsv4_math::silu_f32(gv) * uv * 1.25f);
    }
    w2.matvec(act.data(), out_ref.data(), false);

    float max_diff = 0.0f;
    for (int d = 0; d < cfg.hidden_size; ++d) {
        max_diff = std::max(max_diff, std::fabs(out_blob[(size_t)d] - out_ref[(size_t)d]));
    }
    CHECK_NEAR(max_diff, 0.0f, 1e-5, "build_expert_blob + dsv4_cpu_mxfp4_expert_accum matches SafetensorsFile ref");
}

static void test_oracle_gpu_parity(const std::string& oracle_dir) {
    if (oracle_dir.empty() || !std::filesystem::exists(oracle_dir + "/oracle_expected.json")) {
        std::cout << "[INFO] Oracle files not found; skipping GPU parity check\n";
        return;
    }

    std::ifstream f(oracle_dir + "/oracle_expected.json");
    std::ostringstream ss;
    ss << f.rdbuf();
    auto expected = json::parse(ss.str());

    std::vector<int32_t> prompt;
    for (const auto& v : expected["prompt"].arr) prompt.push_back(v.as_int());

    auto run_model_check = [&](size_t vram_budget, size_t ram_budget, const char* label) {
        ink::DeepSeekV4CudaModel model;
        model.load(oracle_dir, 64, vram_budget, ram_budget);

        auto logits = model.forward_logits(prompt, 0);
        const auto& steps = expected["steps"].arr;

        for (size_t si = 0; si < steps.size(); ++si) {
            if (si > 0) {
                int32_t tok = steps[si]["token"].as_int();
                int pos = steps[si]["pos"].as_int();
                logits = model.step_token(tok, pos, true);
            }
            const auto& exp_logits = steps[si]["logits"].arr;
            CHECK(logits.size() == exp_logits.size(), std::string(label) + " vocab size");

            double dot = 0.0, na = 0.0, nb = 0.0;
            float max_diff = 0.0f;
            int best_idx = 0;
            for (size_t i = 0; i < logits.size(); ++i) {
                if (logits[i] > logits[(size_t)best_idx]) best_idx = (int)i;
                double a = (double)logits[i];
                double b = exp_logits[i].as_double();
                dot += a * b;
                na += a * a;
                nb += b * b;
                max_diff = std::max(max_diff, (float)std::fabs(a - b));
            }
            double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
            std::cout << "  [" << label << " step " << si << "] cos=" << cos_sim
                      << " max_diff=" << max_diff << " argmax=" << best_idx
                      << " (exp=" << steps[si]["argmax"].as_int() << ")\n";
            CHECK(cos_sim >= 0.9999, std::string(label) + " step " + std::to_string(si) + " cosine >= 0.9999");
            CHECK_NEAR(max_diff, 0.0f, 5e-2, std::string(label) + " step " + std::to_string(si) + " max logit diff < 0.05");
            CHECK(best_idx == steps[si]["argmax"].as_int(), std::string(label) + " step " + std::to_string(si) + " argmax 100%");
        }

        return model.tier_stats();
    };

    // Mode 1: Resident VRAM Mode
    auto stats_res = run_model_check(0, 0, "CUDA resident");
    CHECK(stats_res.total_expert_calls > 0, "Resident total expert calls > 0");

    // Mode 2: Constrained 3-Tier Mode (4 VRAM slots + 4 RAM slots forcing LFU promotions and NVMe pread)
    auto cfg = ink::DeepSeekV4Config::load_file(oracle_dir + "/config.json");
    auto layout = ink::DeepSeekV4ExpertLayout::make(cfg.hidden_size, cfg.moe_intermediate_size);
    size_t slot_stride = layout.total_bytes;

    auto stats_tier = run_model_check(4 * slot_stride, 4 * slot_stride, "CUDA 3-Tier (4 VRAM + 4 RAM)");
    CHECK(stats_tier.total_expert_calls > 0, "3-Tier total expert calls > 0");
    CHECK(stats_tier.vram_promotions > 0 || stats_tier.nvme_misses > 0, "3-Tier exercised promotions or NVMe pread");
}

int main(int argc, char** argv) {
    std::string oracle_dir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--oracle-dir") oracle_dir = argv[i + 1];
    }
    if (oracle_dir.empty()) {
        const std::string default_dir = "/tmp/dsv4_oracle_auto";
        if (std::filesystem::exists(default_dir + "/oracle_expected.json")) {
            oracle_dir = default_dir;
        } else if (std::filesystem::exists("/tmp/dsv4_oracle/oracle_expected.json")) {
            oracle_dir = "/tmp/dsv4_oracle";
        }
    }

    // 1. Host-only tests (always runs, zero GPU required)
    test_host_layout_and_math();
    test_host_oracle_blob(oracle_dir);

    // 2. Check CUDA device availability
    int dev_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
    if (dev_err != cudaSuccess || dev_count <= 0) {
        cudaGetLastError(); // clear error state
        std::cout << "[SKIP] CUDA device unavailable (driver offline); host 3-tier tests: "
                  << g_pass << " passed, " << g_fail << " failed\n";
        return g_fail == 0 ? 0 : 1;
    }

    // 3. GPU Parity Tests
    test_oracle_gpu_parity(oracle_dir);

    std::cout << "test_deepseek_v4_cuda: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
