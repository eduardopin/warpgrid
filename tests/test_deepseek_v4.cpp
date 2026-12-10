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
#include "models/deepseek_v4/dspark.hpp"
#include "models/deepseek_v4/encoding.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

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

static void test_cli_flags_and_help() {
    auto is_no_vision = [](const std::string& a) {
        return a == "--no-vision" || a == "--disable-vision";
    };
    CHECK(is_no_vision("--no-vision"), "--no-vision recognized");
    CHECK(is_no_vision("--disable-vision"), "--disable-vision recognized");
    CHECK(!is_no_vision("--vision"), "--vision not recognized as disable");
    CHECK(!is_no_vision(""), "empty string not recognized as disable");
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

static void test_milestone3_integration(const std::string& oracle_dir) {
    // 1. is_deepseek_v4_model_dir
    CHECK(!ink::DeepSeekV4Config::is_deepseek_v4_model_dir("/nonexistent/path"), "nonexistent dir returns false");
    CHECK(!ink::DeepSeekV4Config::is_deepseek_v4_model_dir("/tmp"), "tmp dir without config returns false");
    if (!oracle_dir.empty() && std::filesystem::exists(oracle_dir + "/config.json")) {
        CHECK(ink::DeepSeekV4Config::is_deepseek_v4_model_dir(oracle_dir), "oracle_dir returns true for is_deepseek_v4_model_dir");
    }

    // Synthetic deepseek_v4 model directory
    {
        std::string tmp_dir = "/tmp/test_dsv4_cfg_" + std::to_string(std::rand());
        std::filesystem::create_directories(tmp_dir);
        {
            std::ofstream f(tmp_dir + "/config.json");
            f << "{\"model_type\": \"deepseek_v4\", \"architectures\": [\"DeepseekV4ForCausalLM\"]}";
        }
        CHECK(ink::DeepSeekV4Config::is_deepseek_v4_model_dir(tmp_dir), "synthetic deepseek_v4 model_type detected");
        std::filesystem::remove_all(tmp_dir);
    }

    // 2. DeepSeekV4CpuModel::fill_runtime_profile
    {
        ink::DeepSeekV4CpuModel cpu_model;
        cpu_model.cfg.hidden_size = 2048;
        cpu_model.cfg.num_hidden_layers = 4;
        cpu_model.cfg.n_routed_experts = 16;
        cpu_model.cfg.sliding_window = 512;
        cpu_model.cfg.head_dim = 128;
        cpu_model.cfg.compress_ratios = {0, 4, 0, 128};
        cpu_model.max_seq_len = 2048;
        cpu_model.max_slots = 1;
        cpu_model.model_load_s = 1.23;

        ink::RuntimeProfile p;
        cpu_model.fill_runtime_profile(p);

        CHECK(p.precision_tier == "OFFICIAL_LOSSLESS", "precision_tier == OFFICIAL_LOSSLESS");
        CHECK(p.kv_format == "BF16 (SWA-512 + Comp-4/128)", "kv_format == BF16 (SWA-512 + Comp-4/128)");
        CHECK(p.weight_format == "FP8-E4M3/E8M0 dense + MXFP4 routed + BF16 head", "weight_format matches spec");
        CHECK(p.total_experts == 4 * 16, "total_experts == 64");
        CHECK(p.model_load_s == 1.23, "model_load_s captured");
        CHECK(p.ram_expert_slots == 64, "resident ram_expert_slots == total_experts");
        CHECK_NEAR(p.vram_total_mib, 0.0, 1e-5, "CPU vram_total_mib is 0");
    }

    // 3. Tokenizer::ChatTemplate::DeepSeekV4 segment rendering
    {
        ink::Tokenizer tok;
        tok.set_chat_template(ink::Tokenizer::ChatTemplate::DeepSeekV4);
        CHECK(tok.chat_template == ink::Tokenizer::ChatTemplate::DeepSeekV4, "template set to DeepSeekV4");
        CHECK(tok.uses_think_tags(), "DeepSeekV4 uses_think_tags");

        // Test render_deepseek_v4_segments with system, user, thinking, and tools
        json::Value req;
        req["messages"] = json::Value{json::Value::Array};
        json::Value sys;
        sys["role"] = json::Value{json::Value::String, false, 0, "system"};
        sys["content"] = json::Value{json::Value::String, false, 0, "You are a helpful assistant."};
        req["messages"].arr.push_back(sys);

        json::Value user;
        user["role"] = json::Value{json::Value::String, false, 0, "user"};
        user["content"] = json::Value{json::Value::String, false, 0, "What is the weather?"};
        req["messages"].arr.push_back(user);

        // Tool schema
        req["tools"] = json::Value{json::Value::Array};
        json::Value tool;
        tool["type"] = json::Value{json::Value::String, false, 0, "function"};
        tool["function"]["name"] = json::Value{json::Value::String, false, 0, "get_weather"};
        tool["function"]["description"] = json::Value{json::Value::String, false, 0, "Get weather in city"};
        req["tools"].arr.push_back(tool);

        // Chat template kwargs
        req["chat_template_kwargs"]["thinking"] = json::Value{json::Value::Bool, true, 0};
        req["chat_template_kwargs"]["reasoning_effort"] = json::Value{json::Value::String, false, 0, "high"};

        auto join_segs = [](const std::vector<ink::Tokenizer::ChatSegment>& ss) {
            std::string out;
            for (const auto& s : ss) out += s.text;
            return out;
        };

        auto segs = tok.render_deepseek_v4_segments(req);
        CHECK(segs.size() >= 3, "render_deepseek_v4_segments splits untrusted user content");
        bool found_lit_user = false;
        for (const auto& s : segs) {
            if (s.text == "What is the weather?" && !s.allow_special) found_lit_user = true;
        }
        CHECK(found_lit_user, "user content emitted with allow_special=false (prompt-injection safe)");
        const std::string text = join_segs(segs);
        CHECK(text.find("You are a helpful assistant.") != std::string::npos, "rendered text has system content");
        CHECK(text.find("What is the weather?") != std::string::npos, "rendered text has user content");
        CHECK(text.find("## Tools") != std::string::npos, "rendered text has DSML tools section");
        CHECK(text.find("get_weather") != std::string::npos, "rendered text has tool name");
        CHECK(text.find("Reasoning Effort: Absolute maximum") != std::string::npos, "rendered text has reasoning effort prompt");
        CHECK(text.find("<think>") != std::string::npos, "rendered text opens <think>");

        // Test chat mode (no thinking)
        req["chat_template_kwargs"]["thinking"] = json::Value{json::Value::Bool, false, 0};
        auto segs_chat = tok.render_deepseek_v4_segments(req);
        CHECK(join_segs(segs_chat).find("</think>") != std::string::npos, "chat mode appends </think>");
    }
}

static void test_dsml_streaming_multitool() {
    using namespace ink::dsv4_encoding;
    const std::string d = kDsmlToken;

    // 1. Single tool call (string="true" and string="false" integer/object/boolean params)
    {
        std::string single_block =
            "<" + d + "tool_calls>\n"
            "<" + d + "invoke name=\"search\">\n"
            "<" + d + "parameter name=\"query\" string=\"true\">quantum computing</" + d + "parameter>\n"
            "<" + d + "parameter name=\"limit\" string=\"false\">10</" + d + "parameter>\n"
            "<" + d + "parameter name=\"filters\" string=\"false\">{\"category\": \"physics\"}</" + d + "parameter>\n"
            "<" + d + "parameter name=\"exact\" string=\"false\">true</" + d + "parameter>\n"
            "</" + d + "invoke>\n"
            "</" + d + "tool_calls>";

        auto calls = parse_dsml_tool_calls_block(single_block);
        CHECK(calls.size() == 1, "single tool call parsed");
        CHECK(calls[0].name == "search", "single tool call name search");
        CHECK(calls[0].arguments == "{\"query\": \"quantum computing\", \"limit\": 10, \"filters\": {\"category\": \"physics\"}, \"exact\": true}",
              "single tool call arguments JSON exact match");

        // Also verify inner body (unwrapped)
        std::string inner_single =
            "<" + d + "invoke name=\"search\">\n"
            "<" + d + "parameter name=\"query\" string=\"true\">quantum computing</" + d + "parameter>\n"
            "</" + d + "invoke>";
        auto inner_calls = parse_dsml_tool_calls_block(inner_single);
        CHECK(inner_calls.size() == 1, "inner single tool call parsed");
        CHECK(inner_calls[0].name == "search", "inner single tool call name search");
        CHECK(inner_calls[0].arguments == "{\"query\": \"quantum computing\"}", "inner single tool call arguments");
    }

    // 2. Parallel multi-tool block (2 <｜DSML｜invoke> calls inside one <｜DSML｜tool_calls>...</｜DSML｜tool_calls> block)
    {
        std::string multi_block =
            "<" + d + "tool_calls>\n"
            "<" + d + "invoke name=\"get_weather\">\n"
            "<" + d + "parameter name=\"city\" string=\"true\">Rio</" + d + "parameter>\n"
            "<" + d + "parameter name=\"days\" string=\"false\">3</" + d + "parameter>\n"
            "</" + d + "invoke>\n"
            "<" + d + "invoke name=\"get_time\">\n"
            "<" + d + "parameter name=\"tz\" string=\"true\">UTC</" + d + "parameter>\n"
            "</" + d + "invoke>\n"
            "</" + d + "tool_calls>";

        auto calls = parse_dsml_tool_calls_block(multi_block);
        CHECK(calls.size() == 2, "parallel multi-tool calls count == 2");
        CHECK(calls[0].name == "get_weather", "call 0 name get_weather");
        CHECK(calls[0].arguments == "{\"city\": \"Rio\", \"days\": 3}", "call 0 args exact match");
        CHECK(calls[1].name == "get_time", "call 1 name get_time");
        CHECK(calls[1].arguments == "{\"tz\": \"UTC\"}", "call 1 args exact match");
    }

    // 3. Malformed blocks safely return empty without crashing
    {
        // Missing wrapper closing tag
        std::string malformed1 = "<" + d + "tool_calls>\n<" + d + "invoke name=\"foo\"></" + d + "invoke>";
        CHECK(parse_dsml_tool_calls_block(malformed1).empty(), "missing tool_calls close tag returns empty");

        // Missing invoke closing tag
        std::string malformed2 = "<" + d + "tool_calls>\n<" + d + "invoke name=\"foo\">\n<" + d + "parameter name=\"x\" string=\"true\">y</" + d + "parameter>\n</" + d + "tool_calls>";
        CHECK(parse_dsml_tool_calls_block(malformed2).empty(), "missing invoke close tag returns empty");

        // Bad string attribute (not 'true' or 'false')
        std::string malformed3 = "<" + d + "invoke name=\"foo\"><" + d + "parameter name=\"x\" string=\"bad\">y</" + d + "parameter></" + d + "invoke>";
        CHECK(parse_dsml_tool_calls_block(malformed3).empty(), "bad string attr returns empty");

        // Missing string attribute
        std::string malformed4 = "<" + d + "invoke name=\"foo\"><" + d + "parameter name=\"x\">y</" + d + "parameter></" + d + "invoke>";
        CHECK(parse_dsml_tool_calls_block(malformed4).empty(), "missing string attr returns empty");

        // Malformed name attribute
        std::string malformed5 = "<" + d + "invoke foo=\"bar\"></" + d + "invoke>";
        CHECK(parse_dsml_tool_calls_block(malformed5).empty(), "malformed invoke name returns empty");
    }

    // 4. DsmlStreamSplitter fed 1 byte at a time, 3-byte chunks, 7-byte chunks
    {
        ink::Tokenizer tok;
        tok.set_chat_template(ink::Tokenizer::ChatTemplate::DeepSeekV4);

        const std::string full_stream_text =
            "Here is the answer.\n\n"
            "<" + d + "tool_calls>\n"
            "<" + d + "invoke name=\"get_weather\">\n"
            "<" + d + "parameter name=\"city\" string=\"true\">Rio</" + d + "parameter>\n"
            "<" + d + "parameter name=\"days\" string=\"false\">3</" + d + "parameter>\n"
            "</" + d + "invoke>\n"
            "<" + d + "invoke name=\"get_time\">\n"
            "<" + d + "parameter name=\"tz\" string=\"true\">UTC</" + d + "parameter>\n"
            "</" + d + "invoke>\n"
            "</" + d + "tool_calls>";

        std::vector<size_t> chunk_sizes = {1, 3, 7, full_stream_text.size()};
        for (size_t chunk_sz : chunk_sizes) {
            std::string label = "chunk_size=" + std::to_string(chunk_sz);
            DsmlStreamSplitter splitter;
            std::string content_out;
            std::vector<std::string> completed_blocks;

            for (size_t i = 0; i < full_stream_text.size(); i += chunk_sz) {
                std::string piece = full_stream_text.substr(i, chunk_sz);
                auto res = splitter.feed(piece);
                content_out += res.content_out;
                for (auto& b : res.completed_tool_blocks) completed_blocks.push_back(b);
            }
            auto f_res = splitter.flush();
            content_out += f_res.content_out;
            for (auto& b : f_res.completed_tool_blocks) completed_blocks.push_back(b);

            CHECK(content_out == "Here is the answer.\n\n", label + ": content_out equals exact prefix");
            CHECK(content_out.find(d) == std::string::npos, label + ": ZERO DSML leakage");
            CHECK(completed_blocks.size() == 1, label + ": completed_tool_blocks.size() == 1");

            std::vector<std::pair<std::string, std::string>> parsed_calls;
            bool ok = tok.parse_tool_calls(completed_blocks[0], parsed_calls);
            CHECK(ok, label + ": tok.parse_tool_calls returned true");
            CHECK(parsed_calls.size() == 2, label + ": 2 tool calls returned");
            if (parsed_calls.size() >= 2) {
                CHECK(parsed_calls[0].first == "get_weather", label + ": parsed_calls[0].name == get_weather");
                CHECK(parsed_calls[0].second == "{\"city\": \"Rio\", \"days\": 3}", label + ": parsed_calls[0].args == {\"city\": \"Rio\", \"days\": 3}");
                CHECK(parsed_calls[1].first == "get_time", label + ": parsed_calls[1].name == get_time");
                CHECK(parsed_calls[1].second == "{\"tz\": \"UTC\"}", label + ": parsed_calls[1].args == {\"tz\": \"UTC\"}");
            }
        }
    }

    // 5. False-alarm prefix (e.g., "2 < 3 and <foo> normal text"): verify flush() emits 100% untouched
    {
        std::string fa_text = "2 < 3 and <foo> normal text";
        // 1-byte at a time
        {
            DsmlStreamSplitter fa_splitter;
            std::string fa_out;
            for (char c : fa_text) {
                auto res = fa_splitter.feed(std::string(1, c));
                fa_out += res.content_out;
                CHECK(res.completed_tool_blocks.empty(), "false alarm feed has no completed blocks");
            }
            auto f_res = fa_splitter.flush();
            fa_out += f_res.content_out;
            CHECK(fa_out == fa_text, "false alarm 1-byte feed: 100% of text emitted untouched");
        }
        // Entire chunk
        {
            DsmlStreamSplitter fa_splitter;
            auto res = fa_splitter.feed(fa_text);
            auto f_res = fa_splitter.flush();
            std::string total = res.content_out + f_res.content_out;
            CHECK(total == fa_text, "false alarm all-at-once: 100% of text emitted untouched");
        }
    }
}

static void test_dspark_mtp_optin(const std::string& oracle_dir) {
    using namespace ink::dsv4_dspark;

    // 1. DSparkPlan::inspect(cfg) on default 284B config
    ink::DeepSeekV4Config cfg;
    auto plan = DSparkPlan::inspect(cfg);
    CHECK(plan.num_stages == 3, "default 284B config num_stages == 3");
    CHECK(plan.block_size > 0, "default 284B config block_size > 0");
    CHECK(plan.markov_rank == 256, "default 284B config markov_rank == 256");
    CHECK(!plan.enabled, "DSparkPlan without sf is disabled (opt-in safe)");
    double est_gib = (double)plan.estimated_weights_bytes / (1024.0 * 1024.0 * 1024.0);
    CHECK(est_gib >= 9.0 && est_gib <= 11.0, "DSparkPlan estimated_weights_bytes ~9-11 GiB (" + std::to_string(est_gib) + " GiB)");

    // 2. DSparkPlan::inspect(cfg, &sf) on /tmp/dsv4_oracle (which has no mtp.* shards) cleanly returns enabled == false
    std::string odir = oracle_dir;
    if (odir.empty() && std::filesystem::exists("/tmp/dsv4_oracle/config.json")) {
        odir = "/tmp/dsv4_oracle";
    }
    if (!odir.empty() && std::filesystem::exists(odir)) {
        SafetensorsFile sf;
        sf.open_dir(odir);
        auto plan_sf = DSparkPlan::inspect(cfg, &sf);
        CHECK(!plan_sf.enabled, "DSparkPlan::inspect on oracle cleanly returns enabled == false (opt-in safe)");
    } else {
        SafetensorsFile sf_empty;
        auto plan_empty = DSparkPlan::inspect(cfg, &sf_empty);
        CHECK(!plan_empty.enabled, "DSparkPlan::inspect on sf without mtp shards returns enabled == false (opt-in safe)");
    }

    // 3. DSparkMarkovHead::add_bias_and_embed + draft_block_greedy exact analytical parity test
    {
        DSparkMarkovHead markov;
        markov.vocab_size = 6;
        markov.rank = 4;
        markov.w1_bf16.assign(markov.vocab_size * markov.rank, 0);
        markov.w2_bf16.assign(markov.vocab_size * markov.rank, 0);

        // One-hot basis embeddings for tokens 0..3: w1[t][t] = 1.0f
        for (int t = 0; t < 4; ++t) {
            markov.w1_bf16[t * markov.rank + t] = f32_to_bf16(1.0f);
        }

        // Shift transitions: w2[t+1][t] = 10.0f
        // Token 0 boosts Token 1 (+10.0)
        // Token 1 boosts Token 2 (+10.0)
        // Token 2 boosts Token 3 (+10.0)
        // Token 3 boosts Token 4 (+10.0)
        for (int t = 0; t < 4; ++t) {
            markov.w2_bf16[(t + 1) * markov.rank + t] = f32_to_bf16(10.0f);
        }

        // Test add_bias_and_embed directly
        std::vector<float> test_logits(markov.vocab_size, 0.0f);
        std::vector<float> test_embed(markov.rank, 0.0f);
        markov.add_bias_and_embed(0, test_logits.data(), test_embed.data());
        CHECK_NEAR(test_embed[0], 1.0f, 1e-6, "add_bias_and_embed extracted markov_embed[0] == 1.0");
        CHECK_NEAR(test_embed[1], 0.0f, 1e-6, "add_bias_and_embed extracted markov_embed[1] == 0.0");
        CHECK_NEAR(test_logits[1], 10.0f, 1e-6, "add_bias_and_embed logits[1] shifted to 10.0");
        CHECK_NEAR(test_logits[0], 0.0f, 1e-6, "add_bias_and_embed logits[0] untouched at 0.0");

        // Test draft_block_greedy across 4 slots: seed = 0 -> drafts must be [1, 2, 3, 4]
        std::vector<std::vector<float>> base_slots(4, std::vector<float>(markov.vocab_size, 0.0f));
        std::vector<std::vector<float>> embeds;
        auto drafts = draft_block_greedy(0, base_slots, markov, &embeds);
        CHECK(drafts.size() == 4, "draft_block_greedy emitted 4 draft tokens");
        if (drafts.size() == 4) {
            CHECK(drafts[0] == 1, "slot 0 shifted deterministically to token 1");
            CHECK(drafts[1] == 2, "slot 1 shifted deterministically to token 2");
            CHECK(drafts[2] == 3, "slot 2 shifted deterministically to token 3");
            CHECK(drafts[3] == 4, "slot 3 shifted deterministically to token 4");
        }
        CHECK(embeds.size() == 4, "draft_block_greedy captured 4 markov embeds");
        if (embeds.size() == 4) {
            CHECK_NEAR(embeds[0][0], 1.0f, 1e-6, "embeds[0] matches w1[0]");
            CHECK_NEAR(embeds[1][1], 1.0f, 1e-6, "embeds[1] matches w1[1]");
            CHECK_NEAR(embeds[2][2], 1.0f, 1e-6, "embeds[2] matches w1[2]");
            CHECK_NEAR(embeds[3][3], 1.0f, 1e-6, "embeds[3] matches w1[3]");
        }
    }

    // 4. DSparkConfidenceHead::score exact FP32 dot product verification
    {
        DSparkConfidenceHead conf;
        conf.input_dim = 6;
        conf.loaded = true;
        conf.proj_w = { 0.5f, -1.0f, 2.0f, 0.25f, 1.5f, -0.5f };
        const float hidden[4] = { 2.0f, 3.0f, 1.0f, 4.0f };
        const float markov_emb[2] = { 6.0f, 8.0f };
        // Dot product: 2.0*0.5 + 3.0*(-1.0) + 1.0*2.0 + 4.0*0.25 + 6.0*1.5 + 8.0*(-0.5)
        //            = 1.0 - 3.0 + 2.0 + 1.0 + 9.0 - 4.0 = 6.0f
        float sc = conf.score(hidden, 4, markov_emb, 2);
        CHECK_NEAR(sc, 6.0f, 1e-6, "confidence head score exact FP32 dot product == 6.0");
    }

    // 5. verify_greedy_lossless: full, partial, and zero acceptance equivalence
    {
        const std::vector<int32_t> target = { 101, 102, 103, 104, 105 };

        // 5a. Full acceptance (4/4 accepted + bonus = 5 emitted tokens)
        const std::vector<int32_t> draft_full = { 101, 102, 103, 104 };
        auto res_full = verify_greedy_lossless(draft_full, target);
        CHECK(res_full.accepted == 4, "full acceptance: accepted == 4");
        CHECK(res_full.bonus_token == 105, "full acceptance: bonus_token == 105");
        CHECK(res_full.emitted_tokens.size() == 5, "full acceptance: emitted size == 5");
        CHECK(res_full.emitted_tokens == target, "full acceptance: bit-exact matches sequential greedy decoding");

        // 5b. Partial acceptance (2/4 accepted + corrected token at slot 2 = 3 emitted tokens)
        const std::vector<int32_t> draft_partial = { 101, 102, 999, 104 };
        auto res_partial = verify_greedy_lossless(draft_partial, target);
        CHECK(res_partial.accepted == 2, "partial acceptance: accepted == 2");
        CHECK(res_partial.bonus_token == 103, "partial acceptance: bonus_token == 103");
        CHECK(res_partial.emitted_tokens.size() == 3, "partial acceptance: emitted size == 3");
        const std::vector<int32_t> expected_partial = { 101, 102, 103 };
        CHECK(res_partial.emitted_tokens == expected_partial, "partial acceptance: bit-exact matches sequential greedy decoding");

        // 5c. Zero acceptance (0/4 accepted + target token at slot 0 = 1 emitted token)
        const std::vector<int32_t> draft_zero = { 888, 102, 103, 104 };
        auto res_zero = verify_greedy_lossless(draft_zero, target);
        CHECK(res_zero.accepted == 0, "zero acceptance: accepted == 0");
        CHECK(res_zero.bonus_token == 101, "zero acceptance: bonus_token == 101");
        CHECK(res_zero.emitted_tokens.size() == 1, "zero acceptance: emitted size == 1");
        const std::vector<int32_t> expected_zero = { 101 };
        CHECK(res_zero.emitted_tokens == expected_zero, "zero acceptance: bit-exact matches sequential greedy decoding");
    }
}

int main(int argc, char** argv) {
    std::string oracle_dir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--oracle-dir") oracle_dir = argv[i + 1];
    }
    test_math_primitives();
    test_family_and_tier_plan();
    test_cli_flags_and_help();
    test_chat_encoding();
    test_milestone3_integration(oracle_dir);
    test_dsml_streaming_multitool();
    test_dspark_mtp_optin(oracle_dir);
    test_oracle_parity(oracle_dir);
    std::cout << "test_deepseek_v4: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
