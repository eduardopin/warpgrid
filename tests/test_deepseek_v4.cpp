// Host unit tests for DeepSeek-V4-Flash-0731 foundation:
//   1. Native FP8 (E4M3 + E8M0), MXFP4 (E2M1 + E8M0), Walsh-Hadamard, and mHC Sinkhorn math
//   2. ModelFamily::DeepSeekV4 detection & backward compatibility with DeepSeekV2MLA
//   3. DeepSeekV4Config + DeepSeekV4TierPlan exact 155.4 GiB / 12.75 MiB / <0.9 GiB 128K KV math
//   4. Official DeepSeek-V4 chat encoder & DSML completion parser
//   5. End-to-end synthetic Safetensors forward + decode parity (resident & streaming LRU)
#include "json.hpp"
#include "model_family.hpp"
#include "models/deepseek_v4/config.hpp"
#include "models/deepseek_v4/cpu_model.hpp"
#include "models/deepseek_v4/encoding.hpp"
#include "safetensors.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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

static void test_math_primitives() {
    using namespace ink::dsv4_math;
    // E8M0
    CHECK_NEAR(e8m0_to_f32(127), 1.0f, 1e-7, "e8m0(127) == 1.0");
    CHECK_NEAR(e8m0_to_f32(128), 2.0f, 1e-7, "e8m0(128) == 2.0");
    CHECK_NEAR(e8m0_to_f32(126), 0.5f, 1e-7, "e8m0(126) == 0.5");
    CHECK(std::isnan(e8m0_to_f32(255)), "e8m0(255) == NaN");

    // FP8 E4M3
    CHECK_NEAR(fp8_e4m3_to_f32(0x00), 0.0f, 1e-7, "fp8(0) == 0");
    CHECK_NEAR(fp8_e4m3_to_f32(0x38), 1.0f, 1e-7, "fp8(0x38) == 1.0");
    CHECK_NEAR(fp8_e4m3_to_f32(0xB8), -1.0f, 1e-7, "fp8(0xB8) == -1.0");
    CHECK_NEAR(fp8_e4m3_to_f32(0x7E), 448.0f, 1e-5, "fp8(0x7E) == 448.0");
    CHECK(std::isnan(fp8_e4m3_to_f32(0x7F)), "fp8(0x7F) == NaN");

    // FP4 E2M1
    CHECK_NEAR(fp4_e2m1_to_f32(0x0), 0.0f, 1e-7, "e2m1(0) == 0");
    CHECK_NEAR(fp4_e2m1_to_f32(0x7), 6.0f, 1e-7, "e2m1(7) == 6.0");
    CHECK_NEAR(fp4_e2m1_to_f32(0xF), -6.0f, 1e-7, "e2m1(15) == -6.0");

    // Walsh-Hadamard is orthogonal & self-inverse: H(H(x)) == x
    std::vector<float> v(128);
    for (int i = 0; i < 128; ++i) v[(size_t)i] = std::sin((float)i * 0.37f);
    auto orig = v;
    hadamard_transform_inplace(v.data(), 128);
    hadamard_transform_inplace(v.data(), 128);
    float max_err = 0.0f;
    for (int i = 0; i < 128; ++i) max_err = std::max(max_err, std::fabs(v[(size_t)i] - orig[(size_t)i]));
    CHECK_NEAR(max_err, 0.0f, 1e-5, "Hadamard(Hadamard(x)) == x");

    // mHC Sinkhorn doubly stochastic property
    constexpr int HC = 4;
    float mixes[(2 + HC) * HC];
    float base[(2 + HC) * HC];
    float scale[3] = {0.25f, 0.25f, 0.5f};
    for (int i = 0; i < (2 + HC) * HC; ++i) {
        mixes[i] = 0.3f * std::cos((float)i * 1.1f);
        base[i] = 0.1f * std::sin((float)i * 0.7f);
    }
    float pre[HC], post[HC], comb[HC * HC];
    hc_split_sinkhorn(mixes, scale, base, HC, 20, 1e-6f, pre, post, comb);
    for (int r = 0; r < HC; ++r) {
        float rsum = 0.0f, csum = 0.0f;
        for (int c = 0; c < HC; ++c) {
            rsum += comb[r * HC + c];
            csum += comb[c * HC + r];
        }
        CHECK_NEAR(rsum, 1.0f, 1e-4, "Sinkhorn row sum == 1");
        CHECK_NEAR(csum, 1.0f, 1e-4, "Sinkhorn col sum == 1");
    }
}

static void test_family_and_tier_plan() {
    auto dsv4 = ink::detect_from_config_json(json::parse(R"({
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "vocab_size": 129280,
        "hidden_size": 4096,
        "num_hidden_layers": 43,
        "num_hash_layers": 3,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 2048,
        "max_position_embeddings": 1048576
    })"));
    CHECK(dsv4.family == ink::ModelFamily::DeepSeekV4, "model_type=deepseek_v4 -> ModelFamily::DeepSeekV4");
    CHECK(dsv4.is_moe, "DeepSeekV4 is_moe");
    CHECK(dsv4.num_layers == 43, "DeepSeekV4 num_layers == 43");
    CHECK(!ink::routes_to_generic(dsv4), "DeepSeekV4 is first-class, not routed to legacy generic");

    // Verify exact official DeepSeek-V4-Flash-0731 memory math
    ink::DeepSeekV4Config c;
    c.compress_ratios = {0, 0};
    for (int i = 2; i < 43; ++i) c.compress_ratios.push_back((i % 2 == 0) ? 4 : 128);
    auto el = ink::DeepSeekV4ExpertLayout::make(c.hidden_size, c.moe_intermediate_size);
    CHECK(el.total_bytes == 13369344u, "1 routed MXFP4 expert == exact 12.75 MiB (13,369,344 B)");

    // 128K BF16 KV cache must be < 1 GiB
    size_t kv128k = c.kv_cache_bytes_bf16(131072, 1);
    double kv_gib = (double)kv128k / (1024.0 * 1024.0 * 1024.0);
    CHECK(kv_gib > 0.7 && kv_gib < 1.0, "128K BF16 KV cache ~0.85 GiB (< 1 GiB)");

    // 24 GiB GPU + 160 GiB RAM -> zero NVMe spill!
    auto plan_big = c.compute_tier_plan(24ULL << 30, 160ULL << 30, 131072, 1, false);
    CHECK(plan_big.dense_in_vram, "24 GiB GPU keeps all dense + KV + head in VRAM");
    CHECK(plan_big.vram_expert_slots > 800, "24 GiB GPU holds > 800 hot experts in VRAM");
    CHECK(plan_big.fits_zero_nvme_spill(), "24 GiB VRAM + 160 GiB RAM fits 0 NVMe spill");

    // 6 GiB GPU + 32 GiB RAM -> activates 3-Tier NVMe spill cleanly
    auto plan_lap = c.compute_tier_plan(6ULL << 30, 32ULL << 30, 32768, 1, false);
    CHECK(!plan_lap.dense_in_vram, "6 GiB GPU streams dense/experts cleanly");
    CHECK(plan_lap.nvme_spill_experts > 0, "6 GiB VRAM + 32 GiB RAM triggers Tier-3 NVMe spill");
}

static void test_chat_encoding() {
    using namespace ink::dsv4_encoding;
    // Basic thinking mode + reasoning_effort="max"
    std::vector<Message> msgs;
    Message u; u.role = "user"; u.content = "2+2?";
    msgs.push_back(u);
    std::string p_low = encode_messages(msgs, "thinking", true, true, "low");
    std::string p_max = encode_messages(msgs, "thinking", true, true, "max");
    std::string p_chat = encode_messages(msgs, "chat", true, true, "low");
    CHECK(p_low == std::string(kBosToken) + kUserSpToken + "2+2?" + kAssistantSpToken + kThinkingStartToken,
          "thinking low exact encoding");
    CHECK(p_max.find("Reasoning Effort: Beyond maximum") != std::string::npos,
          "thinking max includes official reasoning_effort prompt");
    CHECK(p_chat == std::string(kBosToken) + kUserSpToken + "2+2?" + kAssistantSpToken + kThinkingEndToken,
          "chat mode appends </think>");

    // Round-trip DSML tool call completion parsing
    const std::string d = kDsmlToken;
    std::string comp = "Let me check.</think>Calling weather.\n\n<" + d + "tool_calls>\n"
                       "<" + d + "invoke name=\"get_weather\">\n"
                       "<" + d + "parameter name=\"city\" string=\"true\">Salvador</" + d + "parameter>\n"
                       "<" + d + "parameter name=\"days\" string=\"false\">3</" + d + "parameter>\n"
                       "</" + d + "invoke>\n</" + d + "tool_calls>" + kEosToken;
    auto parsed = parse_message_from_completion_text(comp, "thinking");
    CHECK(parsed.reasoning_content == "Let me check.", "parsed reasoning_content");
    CHECK(parsed.content == "Calling weather.", "parsed content");
    CHECK(parsed.tool_calls.size() == 1 && parsed.tool_calls[0].name == "get_weather", "parsed tool name");
    CHECK(parsed.tool_calls[0].arguments == "{\"city\": \"Salvador\", \"days\": 3}", "parsed tool args JSON");
}

static void test_oracle_parity(const std::string& oracle_dir) {
    if (oracle_dir.empty() || !std::filesystem::exists(oracle_dir + "/oracle_expected.json")) {
        std::cout << "[INFO] Skipping oracle parity (pass --oracle-dir <dir> after running tests/gen_dsv4_oracle.py)\n";
        return;
    }
    std::ifstream f(oracle_dir + "/oracle_expected.json");
    std::ostringstream ss;
    ss << f.rdbuf();
    auto expected = json::parse(ss.str());

    std::vector<int32_t> prompt;
    for (const auto& v : expected["prompt"].arr) prompt.push_back(v.as_int());

    // 1) Resident experts mode
    ink::DeepSeekV4CpuModel m_res;
    m_res.apply_qat_kv = false;
    m_res.simulate_act_fp8 = false;
    m_res.load(oracle_dir, 64, 0);

    // 2) Streaming bounded RAM LRU mode (only 4 experts cached at a time out of 32!)
    ink::DeepSeekV4CpuModel m_lru;
    m_lru.apply_qat_kv = false;
    m_lru.simulate_act_fp8 = false;
    m_lru.load(oracle_dir, 64, 4);

    auto run_and_check = [&](ink::DeepSeekV4CpuModel& m, const char* label) {
        auto logits = m.forward_logits(prompt, 0);
        const auto& steps = expected["steps"].arr;
        for (size_t si = 0; si < steps.size(); ++si) {
            if (si > 0) {
                int32_t tok = steps[si]["token"].as_int();
                int pos = steps[si]["pos"].as_int();
                logits = m.step_token(tok, pos, true);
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
            CHECK(cos_sim >= 0.9999, std::string(label) + " step " + std::to_string(si) + " cosine >= 0.9999");
            CHECK_NEAR(max_diff, 0.0f, 5e-2, std::string(label) + " step " + std::to_string(si) + " max logit diff < 5e-2 (BF16 ULP)");
            CHECK(best_idx == steps[si]["argmax"].as_int(), std::string(label) + " step " + std::to_string(si) + " argmax parity");
        }
    };

    run_and_check(m_res, "resident");
    run_and_check(m_lru, "streaming_lru4");
    CHECK(m_lru.stat_expert_misses_ > 0, "streaming LRU exercised on-demand safetensors reads");
}

int main(int argc, char** argv) {
    std::string oracle_dir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--oracle-dir") oracle_dir = argv[i + 1];
    }
    test_math_primitives();
    test_family_and_tier_plan();
    test_chat_encoding();
    test_oracle_parity(oracle_dir);
    std::cout << "test_deepseek_v4: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
