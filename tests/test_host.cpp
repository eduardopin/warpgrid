#include "../src/auth.hpp"
#include "../src/bf16x.hpp"
#include "../src/config.hpp"
#include "../src/qwen4_config.hpp"
#include "../src/dashboard_html.hpp"
#include "../src/cpu_moe.hpp"
#include "../src/json.hpp"
#include "../src/prefix_cache.hpp"
#include "../src/safetensors.hpp"
#include "../src/sampling.hpp"
#include "../src/ssd_prefix_cache.hpp"
#include "../src/metal/metal_smallbox.hpp"
#include "../src/rocm/rocm_arch.hpp"
#include "../src/telemetry.hpp"
#include "../src/tokenizer.hpp"
#include "../src/tp_comm.hpp"
#include "../src/vision_preprocess.hpp"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
        return; \
    } \
} while (0)

#define EXPECT_EQ(a, b) do { \
    auto _a = (a); auto _b = (b); \
    if (!(_a == _b)) { \
        fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b); \
        ++g_failed; \
        return; \
    } \
} while (0)

static void run_test(const char* name, void (*fn)()) {
    int before = g_failed;
    fn();
    if (g_failed == before) {
        ++g_passed;
        printf("[PASS] %s\n", name);
    } else {
        printf("[FAIL] %s\n", name);
    }
}

static void expect_rocm_arch(
    const char* name, ink::RocmArchFamily family, int wave_size,
    bool mfma_bf16, bool mfma_fp8, bool wmma_bf16, bool wmma_fp8,
    bool fp8_native, int lds_kb)
{
    const ink::RocmArchInfo info = ink::parse_rocm_arch(name);
    EXPECT_EQ(info.family, family);
    EXPECT_EQ(info.wave_size, wave_size);
    EXPECT_EQ(info.has_mfma_bf16, mfma_bf16);
    EXPECT_EQ(info.has_mfma_fp8, mfma_fp8);
    EXPECT_EQ(info.has_wmma_bf16, wmma_bf16);
    EXPECT_EQ(info.has_wmma_fp8, wmma_fp8);
    EXPECT_EQ(info.has_fp8_native, fp8_native);
    EXPECT_EQ(info.lds_per_cu_kb, lds_kb);
    EXPECT_TRUE(info.recommended_block_threads >= wave_size);
    EXPECT_EQ(info.recommended_block_threads % wave_size, 0);
    EXPECT_TRUE(info.recommended_block_threads <= 1024);
    EXPECT_TRUE(!(info.has_mfma_bf16 && info.has_wmma_bf16));
    EXPECT_TRUE(!info.has_mfma_fp8 || (info.has_mfma_bf16 && info.has_fp8_native));
    EXPECT_TRUE(!info.has_wmma_fp8 || (info.has_wmma_bf16 && info.has_fp8_native));
}

static void test_rocm_arch_classification() {
    using F = ink::RocmArchFamily;
    expect_rocm_arch("gfx90a", F::CDNA2, 64, true, false, false, false, false, 64);
    expect_rocm_arch("gfx940", F::CDNA3, 64, true, true, false, false, true, 64);
    expect_rocm_arch("gfx941", F::CDNA3, 64, true, true, false, false, true, 64);
    expect_rocm_arch("gfx942", F::CDNA3, 64, true, true, false, false, true, 64);
    expect_rocm_arch("gfx950", F::CDNA4, 64, true, true, false, false, true, 160);

    expect_rocm_arch("gfx1030", F::RDNA2, 32, false, false, false, false, false, 64);
    expect_rocm_arch("gfx1031", F::RDNA2, 32, false, false, false, false, false, 64);
    expect_rocm_arch("gfx1032", F::RDNA2, 32, false, false, false, false, false, 64);
    expect_rocm_arch("gfx1100", F::RDNA3, 32, false, false, true, false, false, 64);
    expect_rocm_arch("gfx1101", F::RDNA3, 32, false, false, true, false, false, 64);
    expect_rocm_arch("gfx1102", F::RDNA3, 32, false, false, true, false, false, 64);
    expect_rocm_arch("gfx1103", F::RDNA3, 32, false, false, true, false, false, 64);
    expect_rocm_arch("gfx1200", F::RDNA4, 32, false, false, true, true, true, 64);
    expect_rocm_arch("gfx1201", F::RDNA4, 32, false, false, true, true, true, 64);

    expect_rocm_arch("gfx90a:sramecc+:xnack-", F::CDNA2, 64, true, false, false, false, false, 64);
    expect_rocm_arch("gfx942:sramecc-:xnack+", F::CDNA3, 64, true, true, false, false, true, 64);
    expect_rocm_arch("gfx950:sramecc+:xnack-", F::CDNA4, 64, true, true, false, false, true, 160);
    expect_rocm_arch("gfx1030:xnack-", F::RDNA2, 32, false, false, false, false, false, 64);
    expect_rocm_arch("gfx1100:sramecc+:xnack-", F::RDNA3, 32, false, false, true, false, false, 64);
    expect_rocm_arch("gfx1201:xnack-", F::RDNA4, 32, false, false, true, true, true, 64);

    const ink::RocmArchInfo unknown = ink::parse_rocm_arch("gfx9999:xnack-");
    EXPECT_EQ(unknown.family, F::Unknown);
    EXPECT_EQ(unknown.wave_size, 0);
    EXPECT_EQ(unknown.recommended_block_threads, 0);
    EXPECT_EQ(ink::parse_rocm_arch(nullptr).family, F::Unknown);
    EXPECT_EQ(ink::parse_rocm_arch("gfx11000").family, F::Unknown);
    EXPECT_EQ(std::string(ink::rocm_arch_family_name(F::RDNA4)), std::string("RDNA4"));
    EXPECT_EQ(std::string(ink::rocm_arch_family_name(F::Unknown)), std::string("Unknown"));
}

static void test_json_roundtrip_and_escaping() {
    std::string raw = R"({"str":"hello\n\"world\"","num":42.5,"flag":true,"nil":null,"arr":[1,2,3],"obj":{"k":"v"}})";
    auto v = json::parse(raw);
    EXPECT_TRUE(v.is_object());
    EXPECT_EQ(v["str"].as_str(), std::string("hello\n\"world\""));
    EXPECT_TRUE(std::abs(v["num"].as_double() - 42.5) < 1e-9);
    EXPECT_EQ(v["flag"].as_bool(), true);
    EXPECT_TRUE(v["nil"].is_null());
    EXPECT_EQ(v["arr"].arr.size(), (size_t)3);
    EXPECT_EQ(v["arr"].arr[2].as_int(), 3);
    EXPECT_EQ(v["obj"]["k"].as_str(), std::string("v"));

    std::string dumped = json::dump(v);
    auto v2 = json::parse(dumped);
    EXPECT_EQ(v2["str"].as_str(), std::string("hello\n\"world\""));
    EXPECT_EQ(v2["arr"].arr[1].as_int(), 2);
}

static void test_config_inkling2_parse() {
    std::string tmp = "/tmp/warpgrid_test_config_" + std::to_string((int)getpid()) + ".json";
    {
        std::ofstream f(tmp);
        f << R"({
            "eos_token_id": 200006,
            "text_config": {
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "sliding_window_size": 1024,
                "sconv_kernel_size": 4,
                "rms_norm_eps": 1e-6,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}
            }
        })";
    }
    auto cfg = InklingConfig::load(tmp);
    ::unlink(tmp.c_str());

    EXPECT_EQ(cfg.hidden_size, 2304);
    EXPECT_EQ(cfg.num_hidden_layers, 24);
    EXPECT_EQ(cfg.num_visits(), 48);
    EXPECT_TRUE(cfg.is_local(0));
    EXPECT_TRUE(!cfg.is_local(5));
    EXPECT_TRUE(!cfg.is_local(11));
    EXPECT_TRUE(!cfg.is_local(17));
    EXPECT_TRUE(!cfg.is_local(23));
    EXPECT_TRUE(cfg.is_loop_core(6));
    EXPECT_TRUE(cfg.is_loop_core(17));
    EXPECT_TRUE(!cfg.is_loop_core(5));
    EXPECT_TRUE(!cfg.is_loop_core(18));
}

static void test_safetensors_portable_read_into_and_errors() {
    std::string tmp = "/tmp/warpgrid_test_" + std::to_string((int)getpid()) + ".safetensors";
    std::vector<float> payload = {1.25f, -2.5f, 3.75f, 4.0f};
    std::string hdr = R"({"t0":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"__metadata__":{"fmt":"pt"}})";
    {
        std::ofstream f(tmp, std::ios::binary);
        uint64_t hlen = (uint64_t)hdr.size();
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), (std::streamsize)hdr.size());
        f.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)(payload.size() * sizeof(float)));
    }

    SafetensorsFile st;
    st.open(tmp);
    EXPECT_TRUE(st.has("t0"));
    EXPECT_TRUE(!st.has("missing_tensor"));
    const auto& info = st.info("t0");
    EXPECT_EQ(info.dtype, std::string("F32"));
    EXPECT_EQ(info.nbytes, (size_t)16);
    EXPECT_EQ(info.shape.size(), (size_t)2);

    std::vector<uint8_t> host_bytes;
    st.load_to_host("t0", host_bytes);
    EXPECT_EQ(host_bytes.size(), (size_t)16);

    std::vector<float> direct(4, 0.0f);
    st.read_into("t0", direct.data(), direct.size() * sizeof(float));
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(std::abs(direct[i] - payload[i]) < 1e-7f);
    }

    bool threw_missing = false;
    try {
        (void)st.info("does_not_exist");
    } catch (const std::runtime_error&) {
        threw_missing = true;
    }
    EXPECT_TRUE(threw_missing);

    bool threw_small = false;
    try {
        uint8_t tiny[4];
        st.read_into("t0", tiny, sizeof(tiny));
    } catch (const std::runtime_error&) {
        threw_small = true;
    }
    EXPECT_TRUE(threw_small);

    ::unlink(tmp.c_str());
}

static void test_tokenizer_render_chat_and_tools() {
    auto req = json::parse(R"({
        "reasoning_effort": "low",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }],
        "messages": [
            {"role": "user", "content": "Weather in Tokyo?"}
        ]
    })");
    std::string rendered = ink::Tokenizer::render_chat(req);
    EXPECT_TRUE(rendered.find("tool_declare") != std::string::npos);
    EXPECT_TRUE(rendered.find("get_weather") != std::string::npos);
    EXPECT_TRUE(rendered.find("Thinking effort level: 0.2") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|message_user|><|content_text|>Weather in Tokyo?<|end_message|>") != std::string::npos);
}

static void test_tokenizer_render_chat_multiturn_tool_calls() {
    auto req = json::parse(R"JSON({
        "reasoning_effort": "low",
        "messages": [
            {"role": "user", "content": "Check files and open preview"},
            {
                "role": "assistant",
                "reasoning_content": "Let me list files.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": "{\"command\":\"ls -la\",\"i\":\"list\"}"
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_0",
                "content": "index.html\n"
            },
            {
                "role": "assistant",
                "content": "Let me open it in a browser.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "eval",
                            "arguments": {"code": "browser.open()"}
                        }
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "noop",
                            "arguments": ""
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "opened"
            }
        ]
    })JSON");
    std::string rendered = ink::Tokenizer::render_chat(req);

    EXPECT_TRUE(rendered.find("<|message_model|><|content_text|><|end_message|>") == std::string::npos);

    std::string expect_tc0 = "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\",\"i\":\"list\"}}<|end_message|><|content_model_end_sampling|>";
    EXPECT_TRUE(rendered.find(expect_tc0) != std::string::npos);

    std::string expect_tool0 = "<|message_tool|>bash<|content_text|>index.html\n<|end_message|>";
    EXPECT_TRUE(rendered.find(expect_tool0) != std::string::npos);

    std::string expect_narration = "<|message_model|><|content_text|>Let me open it in a browser.<|end_message|>"
                                   "<|message_model|>eval<|content_invoke_tool_json|>{\"name\":\"eval\",\"args\":{\"code\":\"browser.open()\"}}<|end_message|>"
                                   "<|message_model|>noop<|content_invoke_tool_json|>{\"name\":\"noop\",\"args\":{}}<|end_message|>"
                                   "<|content_model_end_sampling|>";
    EXPECT_TRUE(rendered.find(expect_narration) != std::string::npos);

    std::string expect_tool1 = "<|message_tool|>eval<|content_text|>opened<|end_message|>";
    EXPECT_TRUE(rendered.find(expect_tool1) != std::string::npos);
}

static void test_vision_preprocess_and_multimodal_render() {
    std::vector<uint8_t> raw;
    EXPECT_TRUE(!ink::parse_data_url("https://example.com/a.png", raw));
    EXPECT_TRUE(!ink::parse_data_url("http://127.0.0.1/secret", raw));

    const char* png_1x1_b64 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    EXPECT_TRUE(ink::parse_data_url(png_1x1_b64, raw));
    EXPECT_TRUE(raw.size() > 32);

    ink::PreprocessedImage img;
    EXPECT_TRUE(ink::decode_and_preprocess_image(png_1x1_b64, img, 576));
    EXPECT_EQ(img.grid_h, 1);
    EXPECT_EQ(img.grid_w, 1);
    EXPECT_EQ(img.num_tokens(), 1);
    EXPECT_EQ(img.patches_f32.size(), (size_t)(4 * 20 * 20 * 3));
    EXPECT_TRUE(img.patches_f32[0] > 0.9f);
    EXPECT_TRUE(img.patches_f32[1] < -0.9f);
    EXPECT_TRUE(img.patches_f32[2] < -0.9f);

    auto req = json::parse(std::string(R"JSON({
        "reasoning_effort": "low",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": ")JSON") + png_1x1_b64 + R"JSON("}},
                    {"type": "text", "text": "What color is this?"}
                ]
            }
        ]
    })JSON");
    std::vector<ink::PreprocessedImage> imgs;
    EXPECT_TRUE(ink::extract_and_preprocess_images(req, imgs, 576));
    EXPECT_EQ(imgs.size(), (size_t)1);
    std::vector<int> counts = {4};
    std::string rendered = ink::Tokenizer::render_chat(req, &counts);
    std::string expect_img = "<|message_user|><|content_image|><|unused_200054|><|unused_200054|><|unused_200054|><|unused_200054|><|end_message|>";
    EXPECT_TRUE(rendered.find(expect_img) != std::string::npos);
    EXPECT_TRUE(rendered.find("<|message_user|><|content_text|>What color is this?<|end_message|>") != std::string::npos);
}

static void test_tokenizer_bpe_roundtrip_synthetic() {
    std::string tmp = "/tmp/warpgrid_test_tok_" + std::to_string((int)getpid()) + ".json";
    {
        std::ofstream f(tmp);
        f << R"({
            "added_tokens": [
                {"id": 10, "content": "<|message_user|>", "special": true},
                {"id": 11, "content": "<|end_message|>", "special": true}
            ],
            "model": {
                "vocab": {
                    "h": 0, "i": 1, "hi": 2, "!": 3, "Ġ": 4
                },
                "merges": ["h i"]
            }
        })";
    }
    ink::Tokenizer tok;
    tok.load(tmp);
    ::unlink(tmp.c_str());

    auto ids = tok.encode("<|message_user|>hi!<|end_message|>");
    EXPECT_EQ(ids.size(), (size_t)4);
    EXPECT_EQ(ids[0], 10);
    EXPECT_EQ(ids[1], 2);
    EXPECT_EQ(ids[2], 3);
    EXPECT_EQ(ids[3], 11);
    EXPECT_EQ(tok.decode(ids, false), std::string("<|message_user|>hi!<|end_message|>"));
    EXPECT_EQ(tok.decode(ids, true), std::string("hi!"));
}

static void test_tokenizer_encode_chat_literal_special_tokens() {
    std::string tmp = "/tmp/warpgrid_test_tok_literal_" + std::to_string((int)getpid()) + ".json";
    {
        std::ofstream f(tmp);
        f << "{\n";
        f << "  \"added_tokens\": [\n";
        f << "    {\"id\": 1000, \"content\": \"<|message_system|>\", \"special\": true},\n";
        f << "    {\"id\": 1001, \"content\": \"<|message_user|>\", \"special\": true},\n";
        f << "    {\"id\": 1002, \"content\": \"<|message_model|>\", \"special\": true},\n";
        f << "    {\"id\": 1003, \"content\": \"<|message_tool|>\", \"special\": true},\n";
        f << "    {\"id\": 1004, \"content\": \"<|content_text|>\", \"special\": true},\n";
        f << "    {\"id\": 1005, \"content\": \"<|content_xml|>\", \"special\": true},\n";
        f << "    {\"id\": 1006, \"content\": \"<|content_thinking|>\", \"special\": true},\n";
        f << "    {\"id\": 1007, \"content\": \"<|content_image|>\", \"special\": true},\n";
        f << "    {\"id\": 1008, \"content\": \"<|content_invoke_tool_json|>\", \"special\": true},\n";
        f << "    {\"id\": 1009, \"content\": \"<|end_message|>\", \"special\": true},\n";
        f << "    {\"id\": 1010, \"content\": \"<|content_model_end_sampling|>\", \"special\": true},\n";
        f << "    {\"id\": 200054, \"content\": \"<|unused_200054|>\", \"special\": true}\n";
        f << "  ],\n";
        f << "  \"model\": {\n";
        f << "    \"vocab\": {\n";
        int vid = 0;
        for (int c = '!'; c <= '~'; ++c) {
            std::string s(1, (char)c);
            f << "      " << json::escape_str(s) << ": " << vid++ << ",\n";
        }
        f << "      \"\\u0120\": " << vid++ << ",\n";
        f << "      \"\\u010a\": " << vid++ << "\n";
        f << "    },\n";
        f << "    \"merges\": []\n";
        f << "  }\n";
        f << "}\n";
    }
    ink::Tokenizer tok;
    tok.load(tmp);
    ::unlink(tmp.c_str());

    auto raw_ids = tok.encode("<|unused_200054|><|end_message|>", false);
    int raw_img = 0;
    int raw_end = 0;
    for (int32_t id : raw_ids) {
        if (id == tok.image_token_id) raw_img++;
        if (id == tok.end_message_id) raw_end++;
    }
    EXPECT_EQ(raw_img, 0);
    EXPECT_EQ(raw_end, 0);
    EXPECT_EQ(tok.decode(raw_ids, false), std::string("<|unused_200054|><|end_message|>"));

    auto text_only_req = json::parse(R"JSON({
        "reasoning_effort": "low",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Reads files including <|unused_200054|> literals",
                    "parameters": {"type": "object", "properties": {}}
                }
            }
        ],
        "messages": [
            {"role": "system", "content": "Literal marker <|unused_200054|> in system"},
            {"role": "user", "content": "Check <|unused_200054|> and <|end_message|> in test_host.cpp"},
            {
                "role": "assistant",
                "reasoning_content": "Inspecting <|unused_200054|>",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"pattern\":\"<|unused_200054|>\"}"
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "std::string expect_img = \"<|unused_200054|><|unused_200054|>\";"
            }
        ]
    })JSON");

    auto text_only_ids = tok.encode_chat(text_only_req);
    int text_only_img_toks = 0;
    int text_only_end_toks = 0;
    for (int32_t id : text_only_ids) {
        if (id == tok.image_token_id) text_only_img_toks++;
        if (id == tok.end_message_id) text_only_end_toks++;
    }
    EXPECT_EQ(text_only_img_toks, 0);
    EXPECT_EQ(text_only_end_toks, 7);
    std::string text_only_decoded = tok.decode(text_only_ids, false);
    EXPECT_TRUE(text_only_decoded.find("<|unused_200054|><|unused_200054|>") != std::string::npos);

    const char* png_1x1_b64 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    auto mm_req = json::parse(std::string(R"JSON({
        "reasoning_effort": "low",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": ")JSON") + png_1x1_b64 + R"JSON("}},
                    {"type": "text", "text": "Literal <|unused_200054|><|unused_200054|> in prompt"}
                ]
            },
            {
                "role": "tool",
                "name": "read_file",
                "content": "File contains <|unused_200054|> marker"
            }
        ]
    })JSON");

    std::vector<int> img_counts = {4};
    auto mm_ids = tok.encode_chat(mm_req, &img_counts);
    int mm_img_toks = 0;
    for (int32_t id : mm_ids) {
        if (id == tok.image_token_id) mm_img_toks++;
    }
    EXPECT_EQ(mm_img_toks, 4);

    size_t content_img_pos = std::string::npos;
    for (size_t i = 0; i < mm_ids.size(); ++i) {
        if (mm_ids[i] == 1007) {
            content_img_pos = i;
            break;
        }
    }
    EXPECT_TRUE(content_img_pos != std::string::npos);
    EXPECT_TRUE(content_img_pos + 5 < mm_ids.size());
    for (int k = 1; k <= 4; ++k) {
        EXPECT_EQ(mm_ids[content_img_pos + (size_t)k], tok.image_token_id);
    }
    EXPECT_EQ(mm_ids[content_img_pos + 5], tok.end_message_id);
    std::string mm_decoded = tok.decode(mm_ids, false);
    EXPECT_TRUE(mm_decoded.find("Literal <|unused_200054|><|unused_200054|> in prompt") != std::string::npos);
}

static void test_telemetry_metrics_and_formats() {
    ink::ServerMetrics m("Inkling-2-Mini", "metal", 8, 139264, true, false);
    m.on_enqueue();
    m.on_dequeue();
    ink::SlotTelemetry st;
    st.slot_id = 0;
    st.active = true;
    st.pos = 128;
    st.cached_tokens = 64;
    st.generated = 32;
    st.dflash2_active = true;
    m.update_slot(st);

    ink::RequestSpan sp;
    sp.model = "Inkling-2-Mini";
    sp.slot_id = 0;
    sp.prompt_tokens = 100;
    sp.cached_tokens = 60;
    sp.completion_tokens = 50;
    sp.ttft_ms = 250.0;
    sp.total_ms = 1250.0;
    sp.gen_tok_per_sec = 50.0;
    sp.spec_mean_a = 4.5;
    sp.dflash2_active = true;
    sp.finish_reason = "stop";
    m.on_request_complete(sp, 10, 70, 35);
    m.clear_slot(0);

    auto status = json::parse(m.format_status_json());
    EXPECT_TRUE(status.is_object());
    EXPECT_EQ(status["model"].as_str(), std::string("Inkling-2-Mini"));
    EXPECT_EQ(status["max_slots"].as_int(), 8);
    EXPECT_EQ(status["requests"]["total"].as_int(), 1);
    EXPECT_EQ(status["tokens"]["prompt_total"].as_int(), 100);
    EXPECT_EQ(status["tokens"]["cached_total"].as_int(), 60);
    EXPECT_EQ(status["tokens"]["generated_total"].as_int(), 50);
    EXPECT_TRUE(status["speculative"]["accept_ratio"].as_double() > 0.49);

    std::string prom = m.format_prometheus();
    EXPECT_TRUE(prom.find("warpgrid_requests_total 1") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_prompt_tokens_total 100") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_prefix_cache_hit_tokens_total 60") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_generated_tokens_total 50") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_spec_accept_ratio") != std::string::npos);
    EXPECT_TRUE(prom.find("# TYPE warpgrid_requests_total counter") != std::string::npos);
}

static void test_telemetry_otlp_payload_and_loopback() {
    ink::OtlpExporter disabled("");
    EXPECT_TRUE(!disabled.enabled());

    auto u1 = ink::parse_http_url("http://127.0.0.1:4318");
    EXPECT_TRUE(u1.valid);
    EXPECT_EQ(u1.host, std::string("127.0.0.1"));
    EXPECT_EQ(u1.port, 4318);
    EXPECT_EQ(u1.path, std::string("/v1/traces"));

    auto u2 = ink::parse_http_url("http://127.0.0.1:4318/custom/traces");
    EXPECT_TRUE(u2.valid);
    EXPECT_EQ(u2.path, std::string("/custom/traces"));

    auto u3 = ink::parse_http_url("http://[::1]:4318");
    EXPECT_TRUE(u3.valid);
    EXPECT_EQ(u3.host, std::string("::1"));
    EXPECT_EQ(u3.port, 4318);
    EXPECT_EQ(u3.path, std::string("/v1/traces"));

    ink::RequestSpan sp;
    sp.model = "Inkling-2-Mini";
    sp.slot_id = 0;
    sp.prompt_tokens = 120;
    sp.cached_tokens = 80;
    sp.completion_tokens = 40;
    sp.ttft_ms = 180.0;
    sp.total_ms = 980.0;
    sp.gen_tok_per_sec = 50.0;
    sp.spec_mean_a = 4.2;
    sp.dflash2_active = true;
    sp.finish_reason = "stop";
    sp.start_unix_ns = 1700000000000000000ULL;
    sp.end_unix_ns = 1700000000980000000ULL;

    std::string payload = ink::OtlpExporter::build_otlp_span_json(sp);
    auto root = json::parse(payload);
    EXPECT_TRUE(root.is_object());
    EXPECT_EQ(root["resourceSpans"].arr.size(), (size_t)1);
    auto& span = root["resourceSpans"].arr[0]["scopeSpans"].arr[0]["spans"].arr[0];
    EXPECT_EQ(span["name"].as_str(), std::string("chat.completions"));
    EXPECT_EQ(span["traceId"].as_str().size(), (size_t)32);
    EXPECT_EQ(span["spanId"].as_str().size(), (size_t)16);

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_TRUE(lfd >= 0);
    int opt = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    EXPECT_EQ(::bind(lfd, (sockaddr*)&addr, sizeof(addr)), 0);
    socklen_t alen = sizeof(addr);
    EXPECT_EQ(::getsockname(lfd, (sockaddr*)&addr, &alen), 0);
    int port = ntohs(addr.sin_port);
    EXPECT_EQ(::listen(lfd, 4), 0);

    std::string received;
    std::thread srv([&]() {
        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd >= 0) {
            char buf[4096];
            ssize_t n = 0;
            while ((n = ::recv(cfd, buf, sizeof(buf), 0)) > 0) {
                received.append(buf, (size_t)n);
                auto he = received.find("\r\n\r\n");
                if (he != std::string::npos) {
                    auto cl = received.find("Content-Length:");
                    if (cl != std::string::npos) {
                        size_t len = (size_t)std::strtoull(received.c_str() + cl + 15, nullptr, 10);
                        if (received.size() >= he + 4 + len) break;
                    }
                }
            }
            const char* ok = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            (void)::send(cfd, ok, std::strlen(ok), 0);
            ::close(cfd);
        }
        ::close(lfd);
    });

    {
        ink::OtlpExporter exp("http://127.0.0.1:" + std::to_string(port));
        EXPECT_TRUE(exp.enabled());
        exp.emit(sp);
    }
    srv.join();

    EXPECT_TRUE(received.find("POST /v1/traces HTTP/1.1") != std::string::npos);
    EXPECT_TRUE(received.find("Content-Type: application/json") != std::string::npos);
    EXPECT_TRUE(received.find("chat.completions") != std::string::npos);
}

static void test_auth_request_line_and_api_key() {
    // Constant-time equality
    EXPECT_TRUE(ink::constant_time_eq("secret-key-123", "secret-key-123"));
    EXPECT_TRUE(!ink::constant_time_eq("secret-key-123", "secret-key-124"));
    EXPECT_TRUE(!ink::constant_time_eq("secret-key-123", "secret-key-12"));
    EXPECT_TRUE(!ink::constant_time_eq("secret", ""));
    EXPECT_TRUE(ink::constant_time_eq("", ""));

    // Request line parsing & public endpoint rules
    std::string method, path;
    EXPECT_TRUE(ink::parse_request_line("GET /health HTTP/1.1", method, path));
    EXPECT_EQ(method, std::string("GET"));
    EXPECT_EQ(path, std::string("/health"));
    EXPECT_TRUE(ink::is_public_endpoint(method, path));

    EXPECT_TRUE(ink::parse_request_line("GET /health?probe=1 HTTP/1.1", method, path));
    EXPECT_EQ(path, std::string("/health"));
    EXPECT_TRUE(ink::is_public_endpoint(method, path));

    EXPECT_TRUE(ink::parse_request_line("GET /healthcheck HTTP/1.1", method, path));
    EXPECT_TRUE(!ink::is_public_endpoint(method, path));

    EXPECT_TRUE(ink::parse_request_line("POST /health HTTP/1.1", method, path));
    EXPECT_TRUE(!ink::is_public_endpoint(method, path));

    EXPECT_TRUE(ink::parse_request_line("POST /v1/chat/completions HTTP/1.1", method, path));
    EXPECT_EQ(method, std::string("POST"));
    EXPECT_EQ(path, std::string("/v1/chat/completions"));
    EXPECT_TRUE(!ink::is_public_endpoint(method, path));

    EXPECT_TRUE(!ink::parse_request_line("MALFORMED", method, path));

    // Auth disabled when expected key is empty
    const std::string no_auth_req =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost:8888\r\n"
        "Content-Type: application/json";
    EXPECT_TRUE(ink::is_request_authorized(no_auth_req, ""));
    EXPECT_TRUE(!ink::is_request_authorized(no_auth_req, "sk-warpgrid-secret"));

    // Standard OpenAI Bearer auth (including case-insensitive header/scheme and OWS)
    const std::string bearer_ok =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost:8888\r\n"
        "Authorization: Bearer sk-warpgrid-secret";
    EXPECT_TRUE(ink::is_request_authorized(bearer_ok, "sk-warpgrid-secret"));
    EXPECT_TRUE(!ink::is_request_authorized(bearer_ok, "sk-wrong"));

    const std::string bearer_ci =
        "GET /v1/models HTTP/1.1\r\n"
        "authorization:   bearer\tsk-warpgrid-secret  ";
    EXPECT_TRUE(ink::is_request_authorized(bearer_ci, "sk-warpgrid-secret"));

    // Reject missing space after Bearer or wrong scheme
    const std::string bearer_bad_scheme =
        "GET /v1/models HTTP/1.1\r\n"
        "Authorization: Basic sk-warpgrid-secret";
    EXPECT_TRUE(!ink::is_request_authorized(bearer_bad_scheme, "sk-warpgrid-secret"));

    const std::string bearer_no_space =
        "GET /v1/models HTTP/1.1\r\n"
        "Authorization: Bearersk-warpgrid-secret";
    EXPECT_TRUE(!ink::is_request_authorized(bearer_no_space, "sk-warpgrid-secret"));

    // X-API-Key header support
    const std::string x_api_key_ok =
        "GET /status HTTP/1.1\r\n"
        "x-api-key: sk-warpgrid-secret";
    EXPECT_TRUE(ink::is_request_authorized(x_api_key_ok, "sk-warpgrid-secret"));
    EXPECT_TRUE(!ink::is_request_authorized(x_api_key_ok, "sk-other"));

    // Must not match key appearing in an unrelated header or request line
    const std::string spoofed =
        "GET /v1/models?Authorization=Bearer%20sk-warpgrid-secret HTTP/1.1\r\n"
        "X-Custom: Authorization: Bearer sk-warpgrid-secret";
    EXPECT_TRUE(!ink::is_request_authorized(spoofed, "sk-warpgrid-secret"));

    // Case-insensitive Content-Length parsing (e.g. Python urllib sends "Content-length:")
    EXPECT_EQ(ink::parse_content_length("POST /v1/chat/completions HTTP/1.1\r\nContent-length: 123456"), (size_t)123456);
    EXPECT_EQ(ink::parse_content_length("POST /v1/chat/completions HTTP/1.1\r\nCONTENT-LENGTH: 42"), (size_t)42);
    EXPECT_EQ(ink::parse_content_length("GET /health HTTP/1.1\r\nHost: localhost"), (size_t)0);
}

static void test_radix_prefix_cache_cross_slot_and_eviction() {
    ink::RadixPrefixCache cache;
    cache.init(8, 2); // 8 physical blocks (512 tokens), 2 boundary snapshots

    // Build two prompts sharing a 128-token system prompt + different suffixes
    std::vector<int32_t> sys(128);
    for (int i = 0; i < 128; ++i) sys[i] = 1000 + i;
    std::vector<int32_t> p1 = sys;
    for (int i = 0; i < 70; ++i) p1.push_back(2000 + i); // len = 198
    std::vector<int32_t> p2 = sys;
    for (int i = 0; i < 40; ++i) p2.push_back(3000 + i); // len = 168

    EXPECT_EQ(ink::compute_lcp_aligned(p1, p2), 128);
    EXPECT_EQ(cache.peek_prefix_hit(p1), 0);

    // Slot 0 prefills p1: allocates 4 blocks (256 tokens), publishes shared 128-tok boundary
    std::vector<int32_t> s0;
    for (int i = 0; i < 4; ++i) s0.push_back(cache.alloc_block());
    EXPECT_EQ(cache.free_block_count(), 4);

    int32_t snap0 = cache.alloc_snapshot();
    EXPECT_TRUE(snap0 >= 0);
    int32_t attached = cache.publish_prefix(p1, 2, s0, snap0);
    EXPECT_EQ(attached, snap0);
    EXPECT_EQ(cache.cached_block_count(), 2);

    // Slot 1 arrives concurrently with p2 -> hits exact 128-token shared prefix & pins same physical blocks!
    auto m2 = cache.acquire_prefix(p2);
    EXPECT_EQ(m2.hit_tokens, 128);
    EXPECT_EQ(m2.snap_id, snap0);
    EXPECT_EQ(m2.phys_blocks.size(), (size_t)2);
    EXPECT_EQ(m2.phys_blocks[0], s0[0]);
    EXPECT_EQ(m2.phys_blocks[1], s0[1]);

    // While m2 holds a snapshot pin on snap0, exhausting the snapshot pool must NOT evict snap0!
    int32_t snap1 = cache.alloc_snapshot();
    EXPECT_TRUE(snap1 >= 0 && snap1 != snap0);
    // Attach snap1 to a second node? No free snaps left, and snap0 is pinned, so alloc_snapshot returns -1
    EXPECT_EQ(cache.alloc_snapshot(), -1);
    // Once m2 finishes restoring and releases its snapshot pin, snap0 becomes evictable again
    cache.release_snapshot_pin(m2.snap_id);
    int32_t recycled = cache.alloc_snapshot();
    EXPECT_EQ(recycled, snap0);
    // Re-attach snap0 for the rest of the test
    cache.publish_prefix(p1, 2, s0, recycled);

    // Slot 0 and Slot 1 both hold blocks 0..1; Slot 1 allocates 1 private suffix block
    std::vector<int32_t> s1 = m2.phys_blocks;
    s1.push_back(cache.alloc_block());
    EXPECT_EQ(cache.free_block_count(), 3);

    // Release Slot 0 -> shared blocks stay pinned by Slot 1; Slot 0's 2 private blocks return to free pool
    cache.release_slot_blocks(s0);
    EXPECT_EQ(cache.free_block_count(), 5);

    // Release Slot 1 -> shared blocks stay in cache (unreferenced, evictable), private block returns
    cache.release_slot_blocks(s1);
    EXPECT_EQ(cache.free_block_count(), 6);
    EXPECT_EQ(cache.cached_block_count(), 2);
    EXPECT_EQ(cache.peek_prefix_hit(p2), 128);

    // Allocate all 8 blocks -> forces LRU eviction of the 2 unreferenced cached blocks
    std::vector<int32_t> s2;
    for (int i = 0; i < 8; ++i) {
        int32_t b = cache.alloc_block();
        EXPECT_TRUE(b >= 0);
        s2.push_back(b);
    }
    EXPECT_EQ(cache.alloc_block(), -1); // Pool exhausted while all 8 blocks are active
    EXPECT_EQ(cache.cached_block_count(), 0);
    EXPECT_EQ(cache.peek_prefix_hit(p2), 0);

    cache.release_slot_blocks(s2);
    EXPECT_EQ(cache.free_block_count(), 8);
}

static void test_clamp_max_tokens() {
    EXPECT_EQ(ink::clamp_max_tokens(16, 32768, 32768), 32752);
    EXPECT_EQ(ink::clamp_max_tokens(13600, 32768, 32768), 19168);
    EXPECT_EQ(ink::clamp_max_tokens(32768, 16, 32768), 0);
    EXPECT_EQ(ink::clamp_max_tokens(100, 512, 32768), 512);
    EXPECT_EQ(ink::clamp_max_tokens(100, 0, 32768), 1);
    EXPECT_EQ(ink::clamp_max_tokens(100, -10, 32768), 1);
    EXPECT_EQ(ink::clamp_max_tokens(32767, 16, 32768), 1);
    EXPECT_EQ(ink::clamp_max_tokens(32769, 16, 32768), 0);
}

static void test_sse_keepalive_and_disconnect() {
    std::string_view frame(ink::kSseKeepaliveFrame);
    EXPECT_TRUE(!frame.empty() && frame.front() == ':');
    EXPECT_TRUE(frame.size() >= 2 && frame.substr(frame.size() - 2) == "\n\n");
    EXPECT_TRUE(ink::kSseKeepaliveIntervalMs > 0 && ink::kSseKeepaliveIntervalMs <= 15000);
    EXPECT_TRUE(ink::is_socket_write_broken(-1));

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_TRUE(lfd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    EXPECT_EQ(::bind(lfd, (sockaddr*)&addr, sizeof(addr)), 0);
    EXPECT_EQ(::listen(lfd, 1), 0);
    socklen_t alen = sizeof(addr);
    EXPECT_EQ(::getsockname(lfd, (sockaddr*)&addr, &alen), 0);

    int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_TRUE(cfd >= 0);
    EXPECT_EQ(::connect(cfd, (sockaddr*)&addr, sizeof(addr)), 0);
    int sfd = ::accept(lfd, nullptr, nullptr);
    EXPECT_TRUE(sfd >= 0);
    EXPECT_TRUE(!ink::is_socket_write_broken(sfd));

    EXPECT_EQ(::shutdown(cfd, SHUT_WR), 0);
    struct pollfd wait_pfd{};
    wait_pfd.fd = sfd;
    wait_pfd.events = POLLIN;
    ::poll(&wait_pfd, 1, 200);
    EXPECT_TRUE(!ink::is_socket_write_broken(sfd));
    EXPECT_EQ(::send(sfd, frame.data(), frame.size(), 0), (ssize_t)frame.size());
    char rbuf[32] = {};
    EXPECT_EQ(::recv(cfd, rbuf, frame.size(), 0), (ssize_t)frame.size());
    EXPECT_EQ(std::string_view(rbuf, frame.size()), frame);

    ::close(cfd);
    ::close(sfd);
    ::close(lfd);
}

static void test_inplace_slot_prefix_match() {
    std::vector<int32_t> empty;
    std::vector<int32_t> slot = {10, 20, 30, 40, 50};
    std::vector<int32_t> cont = {10, 20, 30, 40, 50, 60, 70};
    std::vector<int32_t> same = {10, 20, 30, 40, 50};
    std::vector<int32_t> shorter = {10, 20, 30};
    std::vector<int32_t> mismatch = {10, 20, 99, 40, 50, 60};

    EXPECT_EQ(ink::match_inplace_slot_prefix(empty, cont), 0);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, cont), 5);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, same), 0);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, shorter), 0);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, mismatch), 0);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, empty), 0);
}

static void test_dflash2_snapshot_resume_gate() {
    std::vector<bool> valid = {true, false};
    std::vector<int> pos = {2176, 0};

    EXPECT_TRUE(ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, 0, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(false, 0, 1, 6, 0, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 1, 1, 6, 0, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 0, 0, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, 1, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, 0, 2048, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, -1, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, 2, 2176, valid, pos));
}

static void test_batched_dflash2_policy() {
    EXPECT_TRUE(ink::can_run_batched_speculative(1, 4, 6));
    EXPECT_TRUE(ink::can_run_batched_speculative(2, 4, 6));
    EXPECT_TRUE(ink::can_run_batched_speculative(4, 4, 6));
    EXPECT_TRUE(!ink::can_run_batched_speculative(5, 4, 6));
    EXPECT_TRUE(!ink::can_run_batched_speculative(0, 4, 6));
    EXPECT_TRUE(!ink::can_run_batched_speculative(2, 4, 0));

    EXPECT_EQ(ink::select_batch_verify_k(true, 1, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 2, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 3, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 4, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 4, 7, 1), 1);
    EXPECT_EQ(ink::select_batch_verify_k(true, 3, 7, 100, 8), 1);
    EXPECT_EQ(ink::select_batch_verify_k(true, 4, 7, 100, 8), 1);
    EXPECT_EQ(ink::select_batch_verify_k(true, 4, 7, 100, 7), 0);
    EXPECT_EQ(ink::select_batch_verify_k(false, 2, 6, 100), 3);
    EXPECT_EQ(ink::select_batch_verify_k(false, 4, 6, 100), 3);
    EXPECT_EQ(ink::select_batch_verify_k(true, 2, 0, 100), 0);
}

static void test_tp_sharding_and_tcp_bootstrap() {
    InklingConfig cfg;
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.d_rel = 32;
    cfg.intermediate_size = 768;

    auto p0 = ink::TpShardPlan::make(cfg, 2, 0);
    auto p1 = ink::TpShardPlan::make(cfg, 2, 1);
    EXPECT_EQ(p0.tp_size, 2);
    EXPECT_EQ(p0.tp_rank, 0);
    EXPECT_EQ(p0.q_head_start, 0);
    EXPECT_EQ(p0.q_heads, 12);
    EXPECT_EQ(p0.kv_head_start, 0);
    EXPECT_EQ(p0.kv_heads, 1);
    EXPECT_EQ(p0.inter_start, 0);
    EXPECT_EQ(p0.inter_local, 384);

    EXPECT_EQ(p1.q_head_start, 12);
    EXPECT_EQ(p1.q_heads, 12);
    EXPECT_EQ(p1.kv_head_start, 1);
    EXPECT_EQ(p1.kv_heads, 1);
    EXPECT_EQ(p1.inter_start, 384);
    EXPECT_EQ(p1.inter_local, 384);

    bool threw_bad_tp = false;
    try { (void)ink::TpShardPlan::make(cfg, 3, 0); } catch (const std::exception&) { threw_bad_tp = true; }
    EXPECT_TRUE(threw_bad_tp);

    bool threw_bad_rank = false;
    try { (void)ink::TpShardPlan::make(cfg, 2, 2); } catch (const std::exception&) { threw_bad_rank = true; }
    EXPECT_TRUE(threw_bad_rank);

    InklingConfig cfg_nvfp4 = cfg;
    cfg_nvfp4.num_key_value_heads = 8;
    cfg_nvfp4.intermediate_size = 1152;
    auto p2 = ink::TpShardPlan::make(cfg_nvfp4, 2, 1);
    EXPECT_EQ(p2.inter_local, 576);
    bool threw_bad_align = false;
    try { (void)ink::TpShardPlan::make(cfg_nvfp4, 4, 0); } catch (const std::exception&) { threw_bad_align = true; }
    EXPECT_TRUE(threw_bad_align);

    ink::TpControlLink rank0_link;
    int port = rank0_link.listen_ephemeral("127.0.0.1");
    EXPECT_TRUE(port > 0);

    std::array<uint8_t, 128> tx_id{};
    for (size_t i = 0; i < tx_id.size(); ++i) tx_id[i] = static_cast<uint8_t>((i * 7u + 3u) & 0xFFu);
    std::array<uint8_t, 128> rx_id{};
    ink::TpStepCmd rx_cmd{};
    std::vector<int32_t> rx_toks;
    std::vector<int32_t> rx_slots;
    std::vector<int32_t> rx_pos;

    std::thread worker([&]() {
        ink::TpControlLink rank1_link;
        rank1_link.connect_to("127.0.0.1", port, 1);
        rank1_link.recv_bytes(rx_id.data(), rx_id.size());
        rank1_link.recv_cmd(rx_cmd, rx_toks, rx_slots, rx_pos);
        rank1_link.close_all();
    });

    rank0_link.accept_workers(2);
    rank0_link.broadcast_bytes(tx_id.data(), tx_id.size());
    ink::TpStepCmd tx_cmd{};
    tx_cmd.op = ink::TpOp::ForwardGreedy;
    tx_cmd.T = 4;
    tx_cmd.start_pos = 17;
    tx_cmd.slot_id = 0;
    std::vector<int32_t> tx_toks = {11, 22, 33, 44};
    rank0_link.broadcast_cmd(tx_cmd, tx_toks, {}, {});
    worker.join();
    rank0_link.close_all();

    EXPECT_TRUE(rx_id == tx_id);
    EXPECT_EQ(static_cast<int>(rx_cmd.op), static_cast<int>(ink::TpOp::ForwardGreedy));
    EXPECT_EQ(rx_cmd.T, 4);
    EXPECT_EQ(rx_cmd.start_pos, 17);
    EXPECT_EQ(rx_toks.size(), (size_t)4);
    EXPECT_EQ(rx_toks[3], 44);
}

static void test_multimodal_partial_prefix_cache() {
    const int32_t kImgTok = 200054;
    std::vector<int32_t> text_prompt(200);
    for (int i = 0; i < 200; ++i) text_prompt[i] = 100 + i;

    EXPECT_EQ(ink::cacheable_text_prefix_len(text_prompt, kImgTok, false), 200);

    std::vector<int32_t> mm_at_130 = text_prompt;
    for (int i = 130; i < 160; ++i) mm_at_130[i] = kImgTok;
    EXPECT_EQ(ink::cacheable_text_prefix_len(mm_at_130, kImgTok, true), 130);

    std::vector<int32_t> mm_at_128 = text_prompt;
    for (int i = 128; i < 160; ++i) mm_at_128[i] = kImgTok;
    EXPECT_EQ(ink::cacheable_text_prefix_len(mm_at_128, kImgTok, true), 128);

    std::vector<int32_t> mm_at_63 = text_prompt;
    for (int i = 63; i < 100; ++i) mm_at_63[i] = kImgTok;
    EXPECT_EQ(ink::cacheable_text_prefix_len(mm_at_63, kImgTok, true), 63);

    ink::RadixPrefixCache cache;
    cache.init(32, 8);
    std::vector<int32_t> s0_blocks;
    for (int b = 0; b < 3; ++b) s0_blocks.push_back(cache.alloc_block());
    int32_t snap0 = cache.alloc_snapshot();
    cache.publish_prefix(text_prompt, 2, s0_blocks, snap0);
    int32_t snap1 = cache.alloc_snapshot();
    cache.publish_prefix(text_prompt, 3, s0_blocks, snap1);
    cache.release_slot_blocks(s0_blocks);

    auto view_130 = ink::cacheable_prefix_tokens(mm_at_130, kImgTok, true);
    auto m130 = cache.acquire_prefix(view_130);
    EXPECT_EQ(m130.hit_tokens, 128);
    EXPECT_EQ(m130.snap_id, snap0);
    cache.release_snapshot_pin(m130.snap_id);
    cache.release_slot_blocks(m130.phys_blocks);

    auto view_128 = ink::cacheable_prefix_tokens(mm_at_128, kImgTok, true);
    auto m128 = cache.acquire_prefix(view_128);
    EXPECT_EQ(m128.hit_tokens, 128);
    EXPECT_EQ(m128.snap_id, snap0);
    cache.release_snapshot_pin(m128.snap_id);
    cache.release_slot_blocks(m128.phys_blocks);

    auto view_63 = ink::cacheable_prefix_tokens(mm_at_63, kImgTok, true);
    auto m63 = cache.acquire_prefix(view_63);
    EXPECT_EQ(m63.hit_tokens, 0);
    EXPECT_EQ(m63.snap_id, -1);
    cache.release_slot_blocks(m63.phys_blocks);

    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 200, 0, false), 192);
    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 130, 0, true), 128);
    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 128, 0, true), 128);
    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 130, 128, true), 0);
    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 63, 0, true), 0);
}

static void test_high_concurrency_slot_and_snapshot_policy() {
    EXPECT_EQ(ink::kMaxSlotsCap, 64);
    EXPECT_EQ(ink::clamp_max_slots(0), 1);
    EXPECT_EQ(ink::clamp_max_slots(8), 8);
    EXPECT_EQ(ink::clamp_max_slots(32), 32);
    EXPECT_EQ(ink::clamp_max_slots(64), 64);
    EXPECT_EQ(ink::clamp_max_slots(128), 64);

    EXPECT_EQ(ink::compute_num_snapshots(1), 1);
    EXPECT_EQ(ink::compute_num_snapshots(2), 2);
    EXPECT_EQ(ink::compute_num_snapshots(4), 12);
    EXPECT_EQ(ink::compute_num_snapshots(8), 12);
    EXPECT_EQ(ink::compute_num_snapshots(16), 16);
    EXPECT_EQ(ink::compute_num_snapshots(32), 16);
    EXPECT_EQ(ink::compute_num_snapshots(64), 16);

    EXPECT_TRUE(!ink::use_tensor_core_batch_decode(1));
    EXPECT_TRUE(!ink::use_tensor_core_batch_decode(8));
    EXPECT_TRUE(ink::use_tensor_core_batch_decode(9));
    EXPECT_TRUE(ink::use_tensor_core_batch_decode(32));
    EXPECT_TRUE(ink::use_tensor_core_batch_decode(64));

    EXPECT_TRUE(!ink::can_capture_batch_decode_graph(0));
    EXPECT_TRUE(ink::can_capture_batch_decode_graph(1));
    EXPECT_TRUE(ink::can_capture_batch_decode_graph(8));
    EXPECT_TRUE(ink::can_capture_batch_decode_graph(16));
    EXPECT_TRUE(ink::can_capture_batch_decode_graph(64));
    EXPECT_TRUE(!ink::can_capture_batch_decode_graph(65));

    EXPECT_TRUE(!ink::use_worklist_batch_decode_moe(8, 128, 2304, 1152));
    EXPECT_TRUE(ink::use_worklist_batch_decode_moe(16, 128, 2304, 1152));
    EXPECT_TRUE(ink::use_worklist_batch_decode_moe(64, 128, 2304, 576));
    EXPECT_TRUE(!ink::use_worklist_batch_decode_moe(16, 256, 2304, 1152));
    EXPECT_TRUE(!ink::use_worklist_batch_decode_moe(16, 128, 2304, 1000));
}

static void test_sampling_defaults_and_explicit_greedy() {
    auto empty = json::parse(R"({"messages":[{"role":"user","content":"hi"}]})");
    auto def_p = ink::parse_sampling_params(empty);
    EXPECT_TRUE(std::abs(def_p.temperature - 0.6f) < 1e-6f);
    EXPECT_TRUE(std::abs(def_p.top_p - 0.95f) < 1e-6f);
    EXPECT_EQ(def_p.seed, (uint32_t)42);

    auto explicit_zero_int = json::parse(R"({"temperature":0})");
    auto z_int = ink::parse_sampling_params(explicit_zero_int);
    EXPECT_TRUE(z_int.temperature == 0.0f);
    EXPECT_TRUE(std::abs(z_int.top_p - 0.95f) < 1e-6f);

    auto explicit_zero_flt = json::parse(R"({"temperature":0.0,"top_p":1.0,"seed":7})");
    auto z_flt = ink::parse_sampling_params(explicit_zero_flt);
    EXPECT_TRUE(z_flt.temperature == 0.0f);
    EXPECT_TRUE(std::abs(z_flt.top_p - 1.0f) < 1e-6f);
    EXPECT_EQ(z_flt.seed, (uint32_t)7);

    auto explicit_nulls = json::parse(R"({"temperature":null,"top_p":null,"seed":null})");
    auto n_p = ink::parse_sampling_params(explicit_nulls);
    EXPECT_TRUE(std::abs(n_p.temperature - 0.6f) < 1e-6f);
    EXPECT_TRUE(std::abs(n_p.top_p - 0.95f) < 1e-6f);
    EXPECT_EQ(n_p.seed, (uint32_t)42);

    auto custom = json::parse(R"({"temperature":0.8,"top_p":0.9,"seed":12345})");
    auto c_p = ink::parse_sampling_params(custom);
    EXPECT_TRUE(std::abs(c_p.temperature - 0.8f) < 1e-6f);
    EXPECT_TRUE(std::abs(c_p.top_p - 0.9f) < 1e-6f);
    EXPECT_EQ(c_p.seed, (uint32_t)12345);

    auto server_ov = ink::parse_sampling_params(empty, 0.3f, 0.85f);
    EXPECT_TRUE(std::abs(server_ov.temperature - 0.3f) < 1e-6f);
    EXPECT_TRUE(std::abs(server_ov.top_p - 0.85f) < 1e-6f);

    auto greedy_over_server = ink::parse_sampling_params(explicit_zero_int, 0.6f, 0.95f);
    EXPECT_TRUE(greedy_over_server.temperature == 0.0f);
    EXPECT_TRUE(std::abs(greedy_over_server.top_p - 0.95f) < 1e-6f);
}

static void test_dflash2_speculative_temperature_gate() {
    EXPECT_TRUE(ink::can_use_speculative_slot(true, 5, 0, 4, false, 0.0f));
    EXPECT_TRUE(ink::can_use_speculative_slot(true, 5, 0, 4, false, 0.6f));
    EXPECT_TRUE(ink::can_use_speculative_slot(true, 5, 3, 4, false, 1.2f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(false, 5, 0, 4, false, 0.6f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(true, 0, 0, 4, false, 0.6f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(true, 5, 4, 4, false, 0.6f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(true, 5, -1, 4, false, 0.6f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(true, 5, 0, 4, true, 0.6f));
}

static void test_speculative_rejection_sampling_exact_distribution() {
    const std::vector<float> row_logits = {2.4f, 1.9f, 1.2f, -3.5f, -8.0f};
    const int V = (int)row_logits.size();
    const float temp = 0.6f;
    const float top_p = 0.95f;
    const float softcap = 30.0f;

    auto target_dist = ink::build_filtered_distribution(row_logits.data(), V, temp, top_p, softcap);
    EXPECT_TRUE(!target_dist.empty());
    std::vector<double> expected_p(V, 0.0);
    double sum_p = 0.0;
    for (const auto& kv : target_dist) {
        expected_p[kv.second] = kv.first;
        sum_p += kv.first;
    }
    EXPECT_TRUE(std::abs(sum_p - 1.0) < 1e-9);
    EXPECT_TRUE(expected_p[4] == 0.0);

    const int N = 100000;
    for (int32_t draft_tok : {0, 2, 4}) {
        std::mt19937 rng(1000 + (uint32_t)draft_tok);
        std::vector<int> counts(V, 0);
        int accept_count = 0;
        std::vector<float> seq_logits(2 * V, 0.0f);
        std::memcpy(seq_logits.data(), row_logits.data(), (size_t)V * sizeof(float));
        std::memcpy(seq_logits.data() + V, row_logits.data(), (size_t)V * sizeof(float));
        int32_t drafts[1] = {draft_tok};
        for (int i = 0; i < N; ++i) {
            auto res = ink::speculative_verify_sequence(
                seq_logits.data(), 1, V, drafts, temp, top_p, rng, softcap);
            int32_t emitted_0 = (res.accepted == 1) ? draft_tok : res.next_token;
            if (res.accepted == 1) ++accept_count;
            EXPECT_TRUE(emitted_0 >= 0 && emitted_0 < V);
            counts[emitted_0]++;
        }
        double emp_accept = (double)accept_count / (double)N;
        EXPECT_TRUE(std::abs(emp_accept - expected_p[draft_tok]) < 0.008);
        for (int t = 0; t < V; ++t) {
            double emp = (double)counts[t] / (double)N;
            EXPECT_TRUE(std::abs(emp - expected_p[t]) < 0.008);
        }
        EXPECT_EQ(counts[4], 0);
    }

    const std::vector<std::pair<double, int32_t>> p_dist = {{0.5, 1}, {0.3, 2}, {0.2, 0}};
    const std::vector<std::pair<double, int32_t>> q_dist = {{0.5, 0}, {0.3, 1}, {0.2, 2}};
    std::mt19937 rng_q(777);
    int q_counts[3] = {0, 0, 0};
    for (int i = 0; i < N; ++i) {
        int32_t x = ink::sample_from_distribution(q_dist, rng_q);
        int32_t out_tok = -1;
        bool acc = ink::speculative_accept_or_resample(p_dist, x, &q_dist, rng_q, out_tok);
        int32_t emitted = acc ? x : out_tok;
        EXPECT_TRUE(emitted >= 0 && emitted < 3);
        q_counts[emitted]++;
    }
    EXPECT_TRUE(std::abs((double)q_counts[0] / N - 0.2) < 0.008);
    EXPECT_TRUE(std::abs((double)q_counts[1] / N - 0.5) < 0.008);
    EXPECT_TRUE(std::abs((double)q_counts[2] / N - 0.3) < 0.008);

    std::vector<float> degen_logits(3 * V, -20.0f);
    degen_logits[0 * V + 1] = 20.0f;
    degen_logits[1 * V + 2] = 20.0f;
    std::memcpy(degen_logits.data() + 2 * V, row_logits.data(), (size_t)V * sizeof(float));
    int32_t degen_drafts[2] = {1, 2};
    std::mt19937 rng_bonus(2026);
    std::vector<int> bonus_counts(V, 0);
    const int NB = 40000;
    for (int i = 0; i < NB; ++i) {
        auto res = ink::speculative_verify_sequence(
            degen_logits.data(), 2, V, degen_drafts, temp, top_p, rng_bonus, softcap);
        EXPECT_EQ(res.accepted, 2);
        EXPECT_TRUE(res.next_token >= 0 && res.next_token < V);
        bonus_counts[res.next_token]++;
    }
    for (int t = 0; t < V; ++t) {
        double emp = (double)bonus_counts[t] / (double)NB;
        EXPECT_TRUE(std::abs(emp - expected_p[t]) < 0.01);
    }

    std::mt19937 rng_g(42);
    int32_t greedy_drafts[2] = {1, 0};
    auto g_res = ink::speculative_verify_sequence(
        degen_logits.data(), 2, V, greedy_drafts, 0.0f, 0.95f, rng_g, softcap);
    EXPECT_EQ(g_res.accepted, 1);
    EXPECT_EQ(g_res.next_token, 2);

    std::mt19937 rng_prog(42);
    std::vector<float> flat_logits = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    int32_t first_draw = ink::sample_token(flat_logits, 1.0f, 1.0f, rng_prog);
    bool saw_different = false;
    for (int i = 0; i < 32; ++i) {
        if (ink::sample_token(flat_logits, 1.0f, 1.0f, rng_prog) != first_draw) {
            saw_different = true;
            break;
        }
    }
    EXPECT_TRUE(saw_different);
}

static void test_slot_live_stream_telemetry_and_utf8_tail() {
    EXPECT_EQ(ink::trim_utf8_tail("abcdef", 10), std::string("abcdef"));
    EXPECT_EQ(ink::trim_utf8_tail("abcdef", 4), std::string("cdef"));
    std::string utf8_s = "ab\xE2\x80\x94z";
    EXPECT_EQ(ink::trim_utf8_tail(utf8_s, 3), std::string("z"));
    EXPECT_EQ(ink::trim_utf8_tail(utf8_s, 4), std::string("\xE2\x80\x94z"));
    EXPECT_EQ(ink::format_log_snippet("hi\nthere\t!\x01", 64), std::string("hi\\nthere\\t!?"));

    ink::ServerMetrics m("Inkling-2-Mini", "cuda", 2, 32768, true, false);
    ink::SlotTelemetry st;
    st.slot_id = 0;
    st.req_id = 42;
    st.active = true;
    st.pos = 128;
    st.cached_tokens = 64;
    st.generated = 10;
    st.dflash2_active = true;
    st.temperature = 0.6f;
    m.update_slot(st);
    m.update_slot_stream(0, 42, "tool_json", 512, "{\"name\":\"bash\",\"args\":{\"command\":\"ls\"}}");

    st.pos = 140;
    st.generated = 22;
    m.update_slot(st);

    m.update_slot_stream(0, 99, "content", 0, "stale_req");

    auto parsed = json::parse(m.format_status_json());
    const auto& s0 = parsed["slots"].arr[0];
    EXPECT_EQ(s0["generated"].as_int(), 22);
    EXPECT_EQ(s0["parse_mode"].as_str(), std::string("tool_json"));
    EXPECT_EQ(s0["tool_buf_bytes"].as_int(), 512);
    EXPECT_TRUE(std::abs(s0["temperature"].as_double() - 0.6) < 1e-4);
    EXPECT_EQ(s0["recent_text"].as_str(), std::string("{\"name\":\"bash\",\"args\":{\"command\":\"ls\"}}"));

    ink::SlotTelemetry st2;
    st2.slot_id = 0;
    st2.req_id = 43;
    st2.active = true;
    st2.pos = 10;
    st2.generated = 1;
    m.update_slot(st2);

    auto parsed2 = json::parse(m.format_status_json());
    const auto& s0_2 = parsed2["slots"].arr[0];
    EXPECT_EQ(s0_2["parse_mode"].as_str(), std::string(""));
    EXPECT_EQ(s0_2["tool_buf_bytes"].as_int(), 0);
    EXPECT_EQ(s0_2["recent_text"].as_str(), std::string(""));

    m.clear_slot(0);
    auto parsed3 = json::parse(m.format_status_json());
    EXPECT_TRUE(!parsed3["slots"].arr[0]["active"].as_bool());
}

static void test_ragged_prefill_batch_planner() {
    std::vector<ink::RaggedPrefillCandidate> cands = {
        {0, 32, false, false, true},
        {1, 48, false, false, true},
        {2, 64, true, false, true},
        {3, 40, false, true, true},
        {4, 100, false, false, false},
        {5, 200, false, false, true},
        {6, 50, false, false, true},
    };
    auto plan = ink::plan_ragged_prefill_batch(cands, 128, 128, 64);
    EXPECT_EQ(plan.size(), (size_t)2);
    EXPECT_EQ(plan[0], (size_t)0);
    EXPECT_EQ(plan[1], (size_t)1);

    auto plan2 = ink::plan_ragged_prefill_batch(cands, 256, 128, 64);
    EXPECT_EQ(plan2.size(), (size_t)3);
    EXPECT_EQ(plan2[0], (size_t)0);
    EXPECT_EQ(plan2[1], (size_t)1);
    EXPECT_EQ(plan2[2], (size_t)6);

    auto single = ink::plan_ragged_prefill_batch(cands, 40, 128, 64);
    EXPECT_EQ(single.size(), (size_t)0);

    auto capped = ink::plan_ragged_prefill_batch(cands, 512, 512, 2);
    EXPECT_EQ(capped.size(), (size_t)2);
    EXPECT_EQ(capped[0], (size_t)0);
    EXPECT_EQ(capped[1], (size_t)1);
}

static void test_repetition_loop_detector() {
    ink::RepetitionLoopDetector det_normal;
    for (int i = 0; i < 400; ++i) {
        auto r = det_normal.push(i % 97);
        EXPECT_TRUE(!r.triggered);
    }

    ink::RepetitionLoopDetector det_single;
    for (int i = 0; i < 63; ++i) {
        EXPECT_TRUE(!det_single.push(7).triggered);
    }
    auto r1 = det_single.push(7);
    EXPECT_TRUE(r1.triggered);
    EXPECT_EQ(r1.period, 1);
    EXPECT_EQ(r1.repeats, 64);

    ink::RepetitionLoopDetector det_bash;
    for (int i = 0; i < 20; ++i) EXPECT_TRUE(!det_bash.push(1000 + i).triggered);
    const int32_t pat4[4] = {220, 17, 29, 16};
    ink::LoopDetection r4{};
    int steps = 0;
    for (int rep = 0; rep < 20 && !r4.triggered; ++rep) {
        for (int j = 0; j < 4 && !r4.triggered; ++j) {
            r4 = det_bash.push(pat4[j]);
            ++steps;
        }
    }
    EXPECT_TRUE(r4.triggered);
    EXPECT_EQ(r4.period, 4);
    EXPECT_EQ(r4.repeats, 16);
    EXPECT_EQ(steps, 64);

    ink::RepetitionLoopDetector det_long;
    ink::LoopDetection r40{};
    for (int rep = 0; rep < 7 && !r40.triggered; ++rep) {
        for (int j = 0; j < 40 && !r40.triggered; ++j) {
            r40 = det_long.push(500 + j);
        }
    }
    EXPECT_TRUE(r40.triggered);
    EXPECT_EQ(r40.period, 40);
    EXPECT_EQ(r40.repeats, 6);
}

static void test_multimodal_image_hashed_prefix_cache() {
    const int32_t img_tok = 200054;
    std::vector<int32_t> prompt;
    for (int i = 0; i < 80; ++i) prompt.push_back(100 + i);
    for (int i = 0; i < 40; ++i) prompt.push_back(img_tok);
    for (int i = 0; i < 100; ++i) prompt.push_back(500 + i);

    auto keys_a = ink::build_multimodal_cache_keys(prompt, img_tok, {40}, {0x1111222233334444ULL});
    auto keys_a2 = ink::build_multimodal_cache_keys(prompt, img_tok, {40}, {0x1111222233334444ULL});
    auto keys_b = ink::build_multimodal_cache_keys(prompt, img_tok, {40}, {0x9999888877776666ULL});
    EXPECT_EQ(keys_a.size(), prompt.size());
    EXPECT_EQ(keys_a, keys_a2);
    for (int i = 80; i < 120; ++i) {
        EXPECT_TRUE(keys_a[i] < 0);
        EXPECT_TRUE(keys_b[i] < 0);
        EXPECT_TRUE(keys_a[i] != keys_b[i]);
    }
    EXPECT_EQ(keys_a[79], prompt[79]);
    EXPECT_EQ(keys_a[120], prompt[120]);

    ink::RadixPrefixCache cache;
    cache.init(16, 4);
    std::vector<int32_t> s0;
    for (int i = 0; i < 4; ++i) s0.push_back(cache.alloc_block());
    int32_t snap0 = cache.alloc_snapshot();
    cache.publish_prefix(keys_a, 3, s0, snap0);

    std::vector<int64_t> follow_same = keys_a;
    for (int i = 0; i < 20; ++i) follow_same.push_back(900 + i);
    EXPECT_EQ(cache.peek_prefix_hit(follow_same), 192);
    EXPECT_TRUE(!ink::has_image_tokens_at_or_after(prompt, img_tok, 192));
    EXPECT_TRUE(ink::has_image_tokens_at_or_after(prompt, img_tok, 64));

    std::vector<int64_t> follow_diff = keys_b;
    for (int i = 0; i < 20; ++i) follow_diff.push_back(900 + i);
    EXPECT_EQ(cache.peek_prefix_hit(follow_diff), 0);

    int64_t vt_c1 = ink::hash_image_virtual_token(0xb4fb093b6e5524adULL, 0);
    int64_t vt_c2 = ink::hash_image_virtual_token(0xb78b318ea16ea267ULL, 0);
    EXPECT_TRUE(vt_c1 < 0 && vt_c2 < 0 && vt_c1 != vt_c2);

    auto mismatch = ink::build_multimodal_cache_keys(prompt, img_tok, {10}, {0x1111ULL});
    EXPECT_TRUE(mismatch.empty());
}

static void test_inkling_loop_mitigations() {
    auto sp1 = ink::parse_sampling_params(json::parse(R"({"thinking_budget": 4096})"));
    EXPECT_EQ(sp1.thinking_budget, 4096);
    auto sp2 = ink::parse_sampling_params(json::parse(R"({"thinking":{"budget_tokens": 2048}})"));
    EXPECT_EQ(sp2.thinking_budget, 2048);
    auto sp3 = ink::parse_sampling_params(json::parse(R"({})"), 0.6f, 0.95f, 4096);
    EXPECT_EQ(sp3.thinking_budget, 4096);

    ink::ThinkingBudgetTracker tb;
    tb.budget = 2;
    tb.thinking_id = 10;
    tb.end_message_id = 11;
    EXPECT_TRUE(tb.end_message_bias() == 0.0f);
    tb.on_token(10);
    EXPECT_TRUE(tb.end_message_bias() == 0.0f);
    EXPECT_TRUE(!tb.may_trigger_within(2));
    EXPECT_TRUE(tb.may_trigger_within(3));
    tb.on_token(5);
    EXPECT_TRUE(tb.may_trigger_within(2));
    tb.on_token(6);
    EXPECT_TRUE(std::abs(tb.end_message_bias() - 0.5f) < 1e-5f);
    for (int i = 0; i < 100; ++i) tb.on_token(7);
    EXPECT_TRUE(std::abs(tb.end_message_bias() - 30.0f) < 1e-5f);

    std::vector<float> logits(16, 0.0f);
    logits[2] = 5.0f;
    logits[11] = 0.0f;
    std::mt19937 rng(42);
    int32_t tok = ink::sample_token(logits, 0.0f, 1.0f, rng, 30.0f, 11, tb.end_message_bias());
    EXPECT_EQ(tok, 11);
    tb.on_token(11);
    EXPECT_TRUE(tb.end_message_bias() == 0.0f);

    ink::RadixPrefixCache cache;
    cache.init(32, 2);
    std::vector<int32_t> long_p(5 * 64 + 10);
    for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = 100 + (int32_t)i;
    std::vector<int32_t> sb_long;
    for (int i = 0; i < 6; ++i) sb_long.push_back(cache.alloc_block());
    int32_t snap_long = cache.alloc_snapshot();
    cache.publish_prefix(long_p, 5, sb_long, snap_long);
    cache.release_slot_blocks(sb_long);

    std::vector<int32_t> short_p(64 + 10);
    for (size_t i = 0; i < short_p.size(); ++i) short_p[i] = 9000 + (int32_t)i;
    std::vector<int32_t> sb_short;
    for (int i = 0; i < 2; ++i) sb_short.push_back(cache.alloc_block());
    int32_t snap_short = cache.alloc_snapshot();
    cache.publish_prefix(short_p, 1, sb_short, snap_short);
    cache.release_slot_blocks(sb_short);

    int32_t evicted = cache.alloc_snapshot();
    EXPECT_EQ(evicted, snap_short);
    EXPECT_EQ(cache.peek_prefix_hit(long_p), 5 * 64);

    auto req_nothink_chat = json::parse(R"({"reasoning_effort":"none","messages":[{"role":"user","content":"Hi"}]})");
    std::string r_chat = ink::Tokenizer::render_chat(req_nothink_chat);
    EXPECT_TRUE(r_chat.size() >= 34 && r_chat.rfind("<|message_model|><|content_text|>") == r_chat.size() - 33);

    auto req_nothink_tools = json::parse(R"({"reasoning_effort":"none","tools":[{"type":"function","function":{"name":"bash"}}],"messages":[{"role":"user","content":"Hi"}]})");
    std::string r_tools = ink::Tokenizer::render_chat(req_nothink_tools);
    EXPECT_TRUE(r_tools.rfind("<|message_model|><|content_text|>") == std::string::npos);
}

static void test_block_verification_exact_enumeration_and_monte_carlo() {
    auto req = json::parse(R"({"temperature":0.7,"top_p":0.95,"top_k":20,"seed":123})");
    auto sp = ink::parse_sampling_params(req);
    EXPECT_TRUE(std::abs(sp.temperature - 0.7f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp.top_p - 0.95f) < 1e-6f);
    EXPECT_EQ(sp.top_k, 20);
    EXPECT_EQ(sp.seed, 123u);

    const int V_tk = 6;
    std::vector<float> tk_logits = {3.0f, 2.5f, 2.0f, 1.5f, 1.0f, 0.5f};
    auto dist_tk3 = ink::build_filtered_distribution(tk_logits.data(), V_tk, 0.7f, 1.0f, 0.0f, -1, 0.0f, 3);
    EXPECT_EQ((int)dist_tk3.size(), 3);
    EXPECT_EQ(ink::lookup_prob(dist_tk3, 3), 0.0);
    EXPECT_EQ(ink::lookup_prob(dist_tk3, 4), 0.0);
    EXPECT_EQ(ink::lookup_prob(dist_tk3, 5), 0.0);
    double sum_tk3 = 0.0;
    for (const auto& kv : dist_tk3) sum_tk3 += kv.first;
    EXPECT_TRUE(std::abs(sum_tk3 - 1.0) < 1e-9);

    EXPECT_TRUE(ink::kSampledVerifyMaxRows >= 64);

    const int V = 3;
    const double p1[V] = {0.50, 0.30, 0.20};
    const double q1[V] = {0.65, 0.20, 0.15};
    const double p2[V][V] = {
        {0.60, 0.25, 0.15},
        {0.20, 0.55, 0.25},
        {0.30, 0.30, 0.40}
    };
    const double q2[V][V] = {
        {0.40, 0.40, 0.20},
        {0.35, 0.40, 0.25},
        {0.25, 0.45, 0.30}
    };

    double exact_joint[V][V] = {};
    double e_tau_block = 0.0;
    double e_tau_token = 0.0;
    for (int x1 = 0; x1 < V; ++x1) {
        double a1_tok = std::min(1.0, p1[x1] / q1[x1]);
        double c1 = std::min(1.0, p1[x1] / q1[x1]);
        for (int x2 = 0; x2 < V; ++x2) {
            double w_draft = q1[x1] * q2[x1][x2];
            double a2_tok = std::min(1.0, p2[x1][x2] / q2[x1][x2]);
            e_tau_token += w_draft * (a1_tok * (1.0 + a2_tok));

            double c2 = std::min(1.0, c1 * (p2[x1][x2] / q2[x1][x2]));
            exact_joint[x1][x2] += w_draft * c2;
            e_tau_block += w_draft * 2.0 * c2;

            double rem2 = w_draft * (1.0 - c2);
            double D1 = 0.0;
            double T1 = 0.0;
            double res2[V] = {};
            for (int y = 0; y < V; ++y) {
                D1 += std::max(0.0, q2[x1][y] - c1 * p2[x1][y]);
                res2[y] = std::max(0.0, c1 * p2[x1][y] - q2[x1][y]);
                T1 += res2[y];
            }
            double alpha1 = (D1 > 0.0 && T1 > 0.0) ? std::min(1.0, T1 / D1) : 0.0;
            if (T1 > 0.0) {
                for (int y = 0; y < V; ++y) {
                    exact_joint[x1][y] += rem2 * alpha1 * (res2[y] / T1);
                }
            }
            e_tau_block += rem2 * alpha1 * 1.0;

            double rem1 = rem2 * (1.0 - alpha1);
            double res1_sum = 0.0;
            double res1[V] = {};
            for (int y1 = 0; y1 < V; ++y1) {
                res1[y1] = std::max(0.0, p1[y1] - q1[y1]);
                res1_sum += res1[y1];
            }
            if (res1_sum > 0.0) {
                for (int y1 = 0; y1 < V; ++y1) {
                    for (int y2 = 0; y2 < V; ++y2) {
                        exact_joint[y1][y2] += rem1 * (res1[y1] / res1_sum) * p2[y1][y2];
                    }
                }
            }
        }
    }
    for (int y1 = 0; y1 < V; ++y1) {
        for (int y2 = 0; y2 < V; ++y2) {
            EXPECT_TRUE(std::abs(exact_joint[y1][y2] - p1[y1] * p2[y1][y2]) < 1e-12);
        }
    }
    EXPECT_TRUE(e_tau_block > e_tau_token + 0.02);

    auto make_dist = [](const double* arr, int n) {
        std::vector<std::pair<double, int32_t>> d;
        for (int i = 0; i < n; ++i) {
            if (arr[i] > 0.0) d.push_back({arr[i], i});
        }
        return d;
    };
    std::vector<std::pair<double, int32_t>> p1_d = make_dist(p1, V);
    std::vector<std::pair<double, int32_t>> q1_d = make_dist(q1, V);
    std::vector<std::pair<double, int32_t>> p3_d = {{0.5, 0}, {0.3, 1}, {0.2, 2}};

    const int N = 120000;
    std::mt19937 rng(20261201);
    double mc_joint[V][V] = {};
    double mc_tau = 0.0;
    for (int it = 0; it < N; ++it) {
        int32_t x1 = ink::sample_from_distribution(q1_d, rng);
        auto q2_d = make_dist(q2[x1], V);
        int32_t x2 = ink::sample_from_distribution(q2_d, rng);
        int32_t drafts[2] = {x1, x2};
        std::vector<std::vector<std::pair<double, int32_t>>> td = {p1_d, make_dist(p2[x1], V), p3_d};
        std::vector<std::vector<std::pair<double, int32_t>>> qd = {q1_d, q2_d};
        auto res = ink::speculative_block_verify_distributions(td, qd, drafts, 2, rng);
        mc_tau += (double)res.accepted;
        int32_t y1 = 0, y2 = 0;
        if (res.accepted == 2) {
            y1 = x1;
            y2 = x2;
        } else if (res.accepted == 1) {
            y1 = x1;
            y2 = res.next_token;
        } else {
            y1 = res.next_token;
            y2 = ink::sample_from_distribution(make_dist(p2[y1], V), rng);
        }
        mc_joint[y1][y2] += 1.0 / (double)N;
    }
    for (int y1 = 0; y1 < V; ++y1) {
        for (int y2 = 0; y2 < V; ++y2) {
            EXPECT_TRUE(std::abs(mc_joint[y1][y2] - p1[y1] * p2[y1][y2]) < 0.008);
        }
    }
    EXPECT_TRUE(std::abs(mc_tau / (double)N - e_tau_block) < 0.015);
}

static void test_dflash2_prose_decode_policies() {
    EXPECT_EQ(ink::default_dflash2_hot_vocab_size(200058), 65536);
    EXPECT_EQ(ink::default_dflash2_hot_vocab_size(32000), 0);
    EXPECT_EQ(ink::select_batch_verify_k(true, 1, 7, 100, 2048), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 7, 100, 2048), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 5, 100, 2048), 5);
    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 7, 3, 2048), 3);
    EXPECT_EQ(ink::select_batch_verify_k(false, 2, 7, 100, 2048), 3);
}

static void test_keyed_gumbel_coupling_exact_distribution() {
    const std::vector<std::pair<double, int32_t>> p = {
        {0.42, 10}, {0.28, 25}, {0.18, 41}, {0.08, 77}, {0.04, 103}
    };
    const std::vector<std::pair<double, int32_t>> q = {
        {0.36, 10}, {0.34, 25}, {0.15, 41}, {0.10, 77}, {0.05, 103}
    };
    const int N = 100000;
    double counts[5] = {};
    int accepted = 0;
    const int32_t ids[5] = {10, 25, 41, 77, 103};
    for (int it = 0; it < N; ++it) {
        uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t)it;
        int32_t draft_tok = ink::sample_keyed_gumbel_from_dist(q, seed, 0);
        int32_t ref_tok = ink::sample_keyed_gumbel_from_dist(p, seed, 0);
        std::vector<std::vector<std::pair<double, int32_t>>> td = {p, p};
        int32_t drafts[1] = {draft_tok};
        auto res = ink::speculative_verify_keyed_coupling(td, drafts, 1, seed, 0);
        int32_t emitted = (res.accepted > 0) ? drafts[0] : res.next_token;
        EXPECT_EQ(emitted, ref_tok);
        if (res.accepted > 0) ++accepted;
        for (int k = 0; k < 5; ++k) {
            if (emitted == ids[k]) counts[k] += 1.0 / (double)N;
        }
    }
    for (int k = 0; k < 5; ++k) {
        EXPECT_TRUE(std::abs(counts[k] - p[(size_t)k].first) < 0.006);
    }
    double accept_rate = (double)accepted / (double)N;
    EXPECT_TRUE(accept_rate > 0.85);
}

static void test_full_vocab_block_verify_exact_enumeration() {
    const int V = 6;
    const int C = 3;
    const double p1[V] = {0.30, 0.25, 0.15, 0.14, 0.10, 0.06};
    const double q1[C] = {0.45, 0.35, 0.20};
    const double p2[V][V] = {
        {0.25, 0.20, 0.15, 0.18, 0.12, 0.10},
        {0.15, 0.30, 0.20, 0.15, 0.10, 0.10},
        {0.20, 0.15, 0.30, 0.15, 0.12, 0.08},
        {0.35, 0.15, 0.10, 0.20, 0.10, 0.10},
        {0.10, 0.25, 0.25, 0.15, 0.15, 0.10},
        {0.20, 0.20, 0.20, 0.15, 0.15, 0.10}
    };
    const double q2[C][C] = {
        {0.40, 0.35, 0.25},
        {0.25, 0.45, 0.30},
        {0.30, 0.25, 0.45}
    };
    const int N = 150000;
    std::mt19937 rng(20261202);
    double mc_joint[V][V] = {};
    auto make_cand_dist = [&](const double* q) {
        std::vector<std::pair<double, int32_t>> d;
        for (int i = 0; i < C; ++i) d.push_back({q[i], i});
        return d;
    };
    auto compress_row = [&](const double* p, std::mt19937& r) {
        double out_mass = 0.0;
        for (int i = C; i < V; ++i) out_mass += p[i];
        std::vector<std::pair<double, int32_t>> out_dist;
        for (int i = C; i < V; ++i) out_dist.push_back({p[i] / out_mass, i});
        int32_t out_tok = ink::sample_from_distribution(out_dist, r);
        std::vector<std::pair<double, int32_t>> cand_probs;
        for (int i = 0; i < C; ++i) cand_probs.push_back({p[i], i});
        return ink::build_compressed_full_vocab_dist(cand_probs, out_mass, out_tok);
    };
    for (int it = 0; it < N; ++it) {
        auto q1_d = make_cand_dist(q1);
        int32_t x1 = ink::sample_from_distribution(q1_d, rng);
        auto q2_d = make_cand_dist(q2[x1]);
        int32_t x2 = ink::sample_from_distribution(q2_d, rng);
        int32_t drafts[2] = {x1, x2};
        auto c1 = compress_row(p1, rng);
        auto c2 = compress_row(p2[x1], rng);
        auto c3 = compress_row(p1, rng);
        std::vector<std::vector<std::pair<double, int32_t>>> td = {c1, c2, c3};
        std::vector<std::vector<std::pair<double, int32_t>>> qd = {q1_d, q2_d};
        auto res = ink::speculative_block_verify_distributions(td, qd, drafts, 2, rng);
        int32_t y1 = 0, y2 = 0;
        if (res.accepted == 2) {
            y1 = x1;
            y2 = x2;
        } else if (res.accepted == 1) {
            y1 = x1;
            y2 = res.next_token;
        } else {
            y1 = res.next_token;
            std::vector<std::pair<double, int32_t>> p2_full;
            for (int v = 0; v < V; ++v) p2_full.push_back({p2[y1][v], v});
            y2 = ink::sample_from_distribution(p2_full, rng);
        }
        mc_joint[y1][y2] += 1.0 / (double)N;
    }
    for (int y1 = 0; y1 < V; ++y1) {
        for (int y2 = 0; y2 < V; ++y2) {
            EXPECT_TRUE(std::abs(mc_joint[y1][y2] - p1[y1] * p2[y1][y2]) < 0.008);
        }
    }
}

static void test_vcap_calibrated_verify_width() {
    float high_conf[7] = {0.95f, 0.94f, 0.93f, 0.92f, 0.90f, 0.88f, 0.85f};
    float low_conf[7] = {0.40f, 0.25f, 0.15f, 0.10f, 0.08f, 0.05f, 0.04f};
    EXPECT_EQ(ink::select_vcap_verify_k(1, 7, 100, 2048, high_conf, 7), 7);
    int k_low = ink::select_vcap_verify_k(1, 7, 100, 2048, low_conf, 7);
    EXPECT_TRUE(k_low >= 1 && k_low <= 3);

    float prose_c8[8 * 7];
    const float prose_row[7] = {0.62f, 0.52f, 0.45f, 0.40f, 0.36f, 0.32f, 0.28f};
    for (int b = 0; b < 8; ++b) {
        for (int j = 0; j < 7; ++j) prose_c8[b * 7 + j] = prose_row[j];
    }
    int k_c8 = ink::select_vcap_verify_k(8, 7, 100, 2048, prose_c8, 7);
    EXPECT_TRUE(k_c8 >= 1 && k_c8 <= 4);
    float high_c8[8 * 7];
    for (int b = 0; b < 8; ++b) {
        for (int j = 0; j < 7; ++j) high_c8[b * 7 + j] = high_conf[j];
    }
    EXPECT_EQ(ink::select_vcap_verify_k(8, 7, 2, 2048, high_c8, 7), 2);
    EXPECT_EQ(ink::select_vcap_verify_k(8, 7, 100, 24, high_c8, 7), 2);
    float mid_conf[7] = {0.72f, 0.65f, 0.58f, 0.52f, 0.48f, 0.44f, 0.40f};
    int k_short = ink::select_vcap_verify_k(1, 7, 100, 2048, mid_conf, 7, 0);
    int k_long = ink::select_vcap_verify_k(1, 7, 100, 2048, mid_conf, 7, 131072);
    EXPECT_TRUE(k_long >= k_short);
}

static void test_bf16x_encode_decode_bit_exact() {
    const int N = 19;
    const int K = 64;
    std::vector<uint16_t> src((size_t)N * (size_t)K, 0);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            if (n < 8 && k < 32) {
                uint16_t exp = (uint16_t)(115 + ((n + k) & 7));
                uint16_t sign = (uint16_t)(((n ^ k) & 1) << 15);
                uint16_t mant = (uint16_t)((n * 13 + k * 7) & 0x7F);
                src[(size_t)n * K + k] = (uint16_t)(sign | (exp << 7) | mant);
            } else if (n >= 8 && n < 16 && k < 32) {
                uint16_t exp = (uint16_t)((k == 0) ? 90 : (120 + (k & 3)));
                uint16_t sign = (uint16_t)((k & 1) << 15);
                uint16_t mant = (uint16_t)((n * 5 + k) & 0x7F);
                src[(size_t)n * K + k] = (uint16_t)(sign | (exp << 7) | mant);
            } else {
                uint16_t exp = (uint16_t)(118 + ((n * 3 + k) % 12));
                uint16_t mant = (uint16_t)((n + k * 11) & 0x7F);
                src[(size_t)n * K + k] = (uint16_t)((exp << 7) | mant);
            }
        }
    }
    ink::Bf16xBuffer encoded = ink::bf16x_encode_host(src.data(), N, K);
    EXPECT_TRUE(encoded.num_raw_tiles >= 1);
    EXPECT_TRUE(encoded.num_tiles == (size_t)((N + 7) / 8) * (size_t)(K / 32));
    std::vector<uint16_t> decoded((size_t)N * (size_t)K, 0xFFFF);
    ink::bf16x_decode_host(encoded, decoded.data());
    for (size_t i = 0; i < src.size(); ++i) {
        EXPECT_EQ(decoded[i], src[i]);
    }
}

static void test_chat_template_kwargs_reasoning_effort() {
    const char* levels[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
    for (const char* lvl : levels) {
        auto req_top = json::parse(std::string(R"({"reasoning_effort":")") + lvl + R"(","messages":[{"role":"user","content":"Hi"}]})");
        auto req_ctk = json::parse(std::string(R"({"chat_template_kwargs":{"reasoning_effort":")") + lvl + R"("},"messages":[{"role":"user","content":"Hi"}]})");
        EXPECT_EQ(ink::Tokenizer::render_chat(req_ctk), ink::Tokenizer::render_chat(req_top));
    }

    auto req_num_top = json::parse(R"({"reasoning_effort":0.35,"messages":[{"role":"user","content":"Hi"}]})");
    auto req_num_ctk = json::parse(R"({"chat_template_kwargs":{"reasoning_effort":0.35},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_EQ(ink::Tokenizer::render_chat(req_num_ctk), ink::Tokenizer::render_chat(req_num_top));

    auto req_zero_ctk = json::parse(R"({"chat_template_kwargs":{"reasoning_effort":0},"messages":[{"role":"user","content":"Hi"}]})");
    std::string r_zero = ink::Tokenizer::render_chat(req_zero_ctk);
    EXPECT_TRUE(r_zero.find("Thinking effort level: 0<|end_message|>") != std::string::npos);
    EXPECT_TRUE(r_zero.size() >= 33 && r_zero.rfind("<|message_model|><|content_text|>") == r_zero.size() - 33);

    auto req_both = json::parse(R"({"reasoning_effort":"high","chat_template_kwargs":{"reasoning_effort":"low"},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_TRUE(ink::Tokenizer::render_chat(req_both).find("Thinking effort level: 0.9<|end_message|>") != std::string::npos);

    auto req_null_top = json::parse(R"({"reasoning_effort":null,"chat_template_kwargs":{"reasoning_effort":"low"},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_TRUE(ink::Tokenizer::render_chat(req_null_top).find("Thinking effort level: 0.2<|end_message|>") != std::string::npos);

    auto req_disable = json::parse(R"({"chat_template_kwargs":{"reasoning_effort":"high","enable_thinking":false},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_TRUE(ink::Tokenizer::render_chat(req_disable).find("Thinking effort level: 0<|end_message|>") != std::string::npos);

    auto req_enable = json::parse(R"({"chat_template_kwargs":{"reasoning_effort":"low","enable_thinking":true},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_TRUE(ink::Tokenizer::render_chat(req_enable).find("Thinking effort level: 0.2<|end_message|>") != std::string::npos);
}

static void test_radix_prefix_cache_longctx_tail_checkpoints() {
    auto cps_1 = ink::plan_prefill_checkpoints(37900, 37900, 0, 0, false, 1);
    EXPECT_EQ(cps_1.size(), 1u);
    EXPECT_EQ(cps_1[0], 37888);

    auto cps_2 = ink::plan_prefill_checkpoints(37900, 37900, 0, 0, false, 2);
    EXPECT_EQ(cps_2.size(), 2u);
    EXPECT_EQ(cps_2[0], 37824);
    EXPECT_EQ(cps_2[1], 37888);

    auto cps_12 = ink::plan_prefill_checkpoints(37900, 37900, 0, 0, false, 12);
    EXPECT_EQ(cps_12.size(), 3u);
    EXPECT_EQ(cps_12[0], 37376);
    EXPECT_EQ(cps_12[1], 37824);
    EXPECT_EQ(cps_12[2], 37888);

    auto cps_hit = ink::plan_prefill_checkpoints(37900, 37900, 37824, 0, false, 12);
    EXPECT_EQ(cps_hit.size(), 1u);
    EXPECT_EQ(cps_hit[0], 37888);

    auto cps_med = ink::plan_prefill_checkpoints(200, 200, 0, 0, false, 12);
    EXPECT_EQ(cps_med.size(), 2u);
    EXPECT_EQ(cps_med[0], 128);
    EXPECT_EQ(cps_med[1], 192);

    auto cps_shared = ink::plan_prefill_checkpoints(37900, 37900, 0, 1024, false, 12);
    EXPECT_EQ(cps_shared.size(), 4u);
    EXPECT_EQ(cps_shared[0], 1024);
    EXPECT_EQ(cps_shared[1], 37376);
    EXPECT_EQ(cps_shared[2], 37824);
    EXPECT_EQ(cps_shared[3], 37888);

    auto cps_tiny = ink::plan_prefill_checkpoints(64, 64, 0, 0, false, 12);
    EXPECT_TRUE(cps_tiny.empty());

    ink::RadixPrefixCache cache;
    cache.init(2048, 12);
    const int plen = 37900;
    const int nblocks = (plen + ink::kKvBlockSize - 1) / ink::kKvBlockSize;
    std::vector<int64_t> cold(plen);
    for (int i = 0; i < plen; ++i) cold[i] = 1000 + i;
    std::vector<int32_t> s0;
    for (int i = 0; i < nblocks; ++i) s0.push_back(cache.alloc_block());
    for (int cp : cps_12) {
        int32_t sid = cache.alloc_snapshot();
        EXPECT_TRUE(sid >= 0);
        cache.publish_prefix(cold, cp / ink::kKvBlockSize, s0, sid);
    }
    cache.release_slot_blocks(s0);

    std::vector<int64_t> hot_short_q = cold;
    for (int i = plen - 25; i < plen; ++i) hot_short_q[i] = 900000 + i;
    auto m_short = cache.acquire_prefix(hot_short_q);
    EXPECT_EQ(m_short.hit_tokens, 37824);
    EXPECT_TRUE(m_short.snap_id >= 0);
    cache.release_snapshot_pin(m_short.snap_id);
    cache.release_slot_blocks(m_short.phys_blocks);

    std::vector<int64_t> hot_long_q = cold;
    for (int i = plen - 300; i < plen; ++i) hot_long_q[i] = 800000 + i;
    auto m_long = cache.acquire_prefix(hot_long_q);
    EXPECT_EQ(m_long.hit_tokens, 37376);
    EXPECT_TRUE(m_long.snap_id >= 0);
    cache.release_snapshot_pin(m_long.snap_id);
    cache.release_slot_blocks(m_long.phys_blocks);

    ink::RadixPrefixCache ev_cache;
    ev_cache.init(5000, 2);
    std::vector<int64_t> deep_a(2048 * 64 + 10);
    std::vector<int64_t> deep_b(2048 * 64 + 10);
    for (size_t i = 0; i < deep_a.size(); ++i) {
        deep_a[i] = 10 + (int64_t)i;
        deep_b[i] = 500000 + (int64_t)i;
    }
    std::vector<int32_t> sb_a, sb_b;
    for (int i = 0; i < 2049; ++i) sb_a.push_back(ev_cache.alloc_block());
    ev_cache.publish_prefix(deep_a, 2048, sb_a, ev_cache.alloc_snapshot());
    ev_cache.release_slot_blocks(sb_a);
    for (int i = 0; i < 2049; ++i) sb_b.push_back(ev_cache.alloc_block());
    ev_cache.publish_prefix(deep_b, 2048, sb_b, ev_cache.alloc_snapshot());
    ev_cache.release_slot_blocks(sb_b);

    std::vector<int64_t> active_short(156 * 64 + 12);
    for (size_t i = 0; i < active_short.size(); ++i) active_short[i] = 9000000 + (int64_t)i;
    std::vector<int32_t> sb_act;
    for (int i = 0; i < 157; ++i) sb_act.push_back(ev_cache.alloc_block());
    int32_t sid1 = ev_cache.alloc_snapshot();
    EXPECT_TRUE(sid1 >= 0);
    ev_cache.publish_prefix(active_short, 155, sb_act, sid1);
    int32_t sid2 = ev_cache.alloc_snapshot();
    EXPECT_TRUE(sid2 >= 0);
    EXPECT_TRUE(sid2 != sid1);
    ev_cache.publish_prefix(active_short, 156, sb_act, sid2);
    ev_cache.release_slot_blocks(sb_act);

    std::vector<int64_t> active_hot = active_short;
    for (size_t i = active_hot.size() - 20; i < active_hot.size(); ++i) active_hot[i] = 7777777 + (int64_t)i;
    EXPECT_EQ(ev_cache.peek_prefix_hit(active_hot), 155 * 64);
}

static void test_paged_kv_block_budgeting() {
    const int max_seq = 262144;
    const int max_blocks_per_seq = (max_seq + ink::kKvBlockSize - 1) / ink::kKvBlockSize;
    const int num_global_visits = 12;
    const int n_kv_heads = 8;
    const int head_dim = 128;

    int b_small = ink::compute_paged_kv_blocks(
        8, max_seq, num_global_visits, n_kv_heads, head_dim, 0.0, 0, 100ULL << 30);
    EXPECT_EQ(b_small, 8 * max_blocks_per_seq);

    int b_budget = ink::compute_paged_kv_blocks(
        24, max_seq, num_global_visits, n_kv_heads, head_dim, 24.0, 4ULL << 30, 100ULL << 30);
    EXPECT_TRUE(b_budget >= max_blocks_per_seq);
    EXPECT_TRUE(b_budget < 24 * max_blocks_per_seq);
    size_t bytes_per_block = static_cast<size_t>(num_global_visits) * ink::kKvBlockSize *
                             (2u * n_kv_heads * head_dim + 2u * n_kv_heads * sizeof(float));
    EXPECT_TRUE(static_cast<size_t>(b_budget) * bytes_per_block <= (20ULL << 30) + bytes_per_block);

    int b_min_clamp = ink::compute_paged_kv_blocks(
        24, max_seq, num_global_visits, n_kv_heads, head_dim, 2.0, 0, 100ULL << 30);
    EXPECT_EQ(b_min_clamp, max_blocks_per_seq);

    int b_auto24 = ink::compute_paged_kv_blocks(
        24, max_seq, num_global_visits, n_kv_heads, head_dim, 0.0, 20ULL << 30, 80ULL << 30);
    EXPECT_TRUE(b_auto24 >= max_blocks_per_seq);
    EXPECT_TRUE(b_auto24 < 24 * max_blocks_per_seq);
    EXPECT_TRUE(static_cast<size_t>(b_auto24) * bytes_per_block + (20ULL << 30) <= (60ULL << 30));
}

static void test_high_concurrency_batch_verify_k() {
    EXPECT_TRUE(ink::kMaxDFlash2Slots >= 32);
    EXPECT_TRUE(ink::kSampledVerifyMaxRows >= 128);
    EXPECT_TRUE(ink::can_run_batched_speculative(24, ink::kMaxDFlash2Slots, 7));
    EXPECT_TRUE(ink::can_run_batched_speculative(32, ink::kMaxDFlash2Slots, 7));

    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 7, 100, 4096), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 16, 7, 100, 4096), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 24, 7, 100, 4096), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 32, 7, 100, 4096), 5);

    std::vector<float> high_confs(24 * 4, 0.95f);
    int vk_high = ink::select_vcap_verify_k(24, 4, 100, 4096, high_confs.data(), 4, 2048);
    EXPECT_TRUE(vk_high >= 3 && vk_high <= 4);

    std::vector<float> low_confs(24 * 4, 0.10f);
    int vk_low = ink::select_vcap_verify_k(24, 4, 100, 4096, low_confs.data(), 4, 2048);
    EXPECT_TRUE(vk_low >= 1 && vk_low <= 2);
}

static void test_vcap_calibrated_cost_model_and_longctx() {
    for (int L = 2; L <= 8; ++L) {
        EXPECT_TRUE(ink::vcap_verify_cost_ms(1, L) > ink::vcap_verify_cost_ms(1, L - 1));
    }
    EXPECT_TRUE(ink::vcap_draft_cost_ms(1) >= 1.5 && ink::vcap_draft_cost_ms(1) <= 3.5);
    float prose_confs[7] = {0.72f, 0.58f, 0.48f, 0.40f, 0.35f, 0.30f, 0.25f};
    int k_short = ink::select_vcap_verify_k(1, 7, 256, 4096, prose_confs, 7, 128);
    int k_32k = ink::select_vcap_verify_k(1, 7, 256, 4096, prose_confs, 7, 32768);
    int k_128k = ink::select_vcap_verify_k(1, 7, 256, 4096, prose_confs, 7, 131072);
    EXPECT_TRUE(k_short >= 2 && k_short <= 6);
    EXPECT_TRUE(k_32k >= k_short);
    EXPECT_TRUE(k_128k >= k_32k);
    EXPECT_EQ(ink::default_dflash2_hot_vocab_size(199998), 65536);
}

static void test_high_concurrency_slots_48_and_kv_budget() {
    EXPECT_TRUE(ink::kMaxDFlash2Slots >= 48);
    EXPECT_TRUE(ink::kSampledVerifyMaxRows >= 256);
    EXPECT_TRUE(ink::can_run_batched_speculative(48, ink::kMaxDFlash2Slots, 7));

    int k48 = ink::select_batch_verify_k(true, 48, 7, 100, 4096);
    EXPECT_TRUE(k48 >= 2 && k48 <= 5);
    EXPECT_TRUE(48 * (k48 + 1) <= ink::kSampledVerifyMaxRows);

    int k24 = ink::select_batch_verify_k(true, 24, 7, 100, 4096);
    EXPECT_TRUE(k24 >= 4 && k24 <= 7);
    EXPECT_TRUE(24 * (k24 + 1) <= ink::kSampledVerifyMaxRows);

    size_t fixed_48 = static_cast<size_t>(48) * 32ULL * 1024ULL * 8ULL * 128ULL * 4ULL;
    size_t free_spark = 78ULL << 30;
    int blocks_48 = ink::compute_paged_kv_blocks(48, 262144, 16, 8, 128, 0.0, fixed_48, free_spark);
    EXPECT_TRUE(blocks_48 >= 48 * 64);
    size_t bytes_per_block = 16ULL * 64ULL * (2ULL * 8ULL * 128ULL + 2ULL * 8ULL * sizeof(float));
    size_t total_kv = fixed_48 + static_cast<size_t>(blocks_48) * bytes_per_block;
    EXPECT_TRUE(free_spark > total_kv);
    EXPECT_TRUE((free_spark - total_kv) >= (16ULL << 30));
}

static void test_context_length_exceeded_error_json() {
    std::string body = ink::format_context_length_exceeded_error_json(142500, 131072);
    json::Value parsed = json::parse(body);
    EXPECT_TRUE(parsed.type == json::Value::Object);
    EXPECT_TRUE(parsed.obj.count("error") == 1 && parsed.obj.at("error").type == json::Value::Object);
    const json::Value& err = parsed.obj.at("error");
    EXPECT_EQ(err.obj.at("code").str, std::string("context_length_exceeded"));
    EXPECT_EQ(err.obj.at("type").str, std::string("invalid_request_error"));
    EXPECT_EQ(err.obj.at("param").str, std::string("messages"));
    EXPECT_TRUE(err.obj.at("message").str.find("maximum context length is 131072 tokens") != std::string::npos);
    EXPECT_TRUE(err.obj.at("message").str.find("142500 tokens") != std::string::npos);
}

void test_tp_rdma_ctrl_block_layout_and_graph_gate() {
    EXPECT_TRUE(sizeof(ink::RdmaCtrlBlock) >= 192);
    EXPECT_TRUE(alignof(ink::RdmaCtrlBlock) >= 64);
    EXPECT_TRUE(offsetof(ink::RdmaCtrlBlock, done_tag) >= 64);
    EXPECT_TRUE(offsetof(ink::RdmaCtrlBlock, gpu_seq) >= 128);
    EXPECT_TRUE(ink::tp_can_capture_graph(1, false, 8, 2048, 65536));
    EXPECT_TRUE(!ink::tp_can_capture_graph(2, false, 8, 2048, 65536));
    EXPECT_TRUE(ink::tp_can_capture_graph(2, true, 8, 2048, 65536));
    EXPECT_TRUE(ink::tp_can_capture_graph(2, true, 16, 2048, 65536));
    EXPECT_TRUE(!ink::tp_can_capture_graph(2, true, 17, 2048, 65536));
    EXPECT_TRUE(!ink::tp_can_capture_graph(4, true, 8, 2048, 65536));
    float high_confs[7] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
    EXPECT_TRUE(ink::select_vcap_verify_k(1, 7, 128, 4096, high_confs, 7, 0, 2) >= 6);
    float low_confs[7] = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 0.50f};
    EXPECT_TRUE(ink::select_vcap_verify_k(1, 7, 128, 4096, low_confs, 7, 0, 2) <= 4);
}

static void test_dry_and_min_p_param_parsing_and_clamping() {
    auto empty_req = json::parse(R"({})");
    auto sp_def = ink::parse_sampling_params(empty_req);
    EXPECT_TRUE(std::abs(sp_def.min_p - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_def.dry_multiplier - 0.8f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_def.dry_base - 1.75f) < 1e-6f);
    EXPECT_EQ(sp_def.dry_allowed_length, 3);
    EXPECT_EQ(sp_def.dry_penalty_last_n, 1024);

    auto custom_req = json::parse(R"({
        "min_p": 0.08,
        "dry_multiplier": 1.2,
        "dry_base": 2.0,
        "dry_allowed_length": 4,
        "dry_penalty_last_n": 512
    })");
    auto sp_cust = ink::parse_sampling_params(custom_req);
    EXPECT_TRUE(std::abs(sp_cust.min_p - 0.08f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_cust.dry_multiplier - 1.2f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_cust.dry_base - 2.0f) < 1e-6f);
    EXPECT_EQ(sp_cust.dry_allowed_length, 4);
    EXPECT_EQ(sp_cust.dry_penalty_last_n, 512);

    auto bad_req = json::parse(R"({
        "min_p": -0.5,
        "dry_multiplier": -2.0,
        "dry_base": 0.25,
        "dry_allowed_length": 0,
        "dry_penalty_last_n": -10
    })");
    auto sp_bad = ink::parse_sampling_params(bad_req);
    EXPECT_TRUE(std::abs(sp_bad.min_p - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_bad.dry_multiplier - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_bad.dry_base - 1.0f) < 1e-6f);
    EXPECT_EQ(sp_bad.dry_allowed_length, 1);
    EXPECT_EQ(sp_bad.dry_penalty_last_n, 0);

    auto high_req = json::parse(R"({"min_p": 2.5, "dry_base": 99.0, "dry_allowed_length": 999})");
    auto sp_high = ink::parse_sampling_params(high_req);
    EXPECT_TRUE(std::abs(sp_high.min_p - 1.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_high.dry_base - 10.0f) < 1e-6f);
    EXPECT_EQ(sp_high.dry_allowed_length, 64);

    EXPECT_TRUE(std::abs(ink::clamp_finite_float(std::nan(""), 0.0f, 1.0f, 0.25f) - 0.25f) < 1e-6f);
    EXPECT_TRUE(std::abs(ink::clamp_finite_float(INFINITY, 0.0f, 1.0f, 0.25f) - 0.25f) < 1e-6f);
    EXPECT_TRUE(std::abs(ink::clamp_finite_float(-INFINITY, 0.0f, 1.0f, 0.25f) - 0.25f) < 1e-6f);
}

static void test_dry_lazy_trigger_formula_and_breakers() {
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("\n"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece(":"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("\""));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("*"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("{"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("}"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece(";"));
    EXPECT_TRUE(!ink::is_dry_sequence_breaker_piece("2>&1"));
    EXPECT_TRUE(!ink::is_dry_sequence_breaker_piece(" | head"));
    EXPECT_TRUE(!ink::is_dry_sequence_breaker_piece("<<'EOF'"));

    std::vector<uint8_t> breakers(128, 0);
    const int32_t kNl = 100;
    const int32_t kColon = 101;
    const int32_t kQuote = 102;
    const int32_t kStar = 103;
    const int32_t kLBrace = 104;
    const int32_t kRBrace = 105;
    const int32_t kSemi = 106;
    breakers[kNl] = 1;
    breakers[kColon] = 1;
    breakers[kQuote] = 1;
    breakers[kStar] = 1;
    breakers[kLBrace] = 1;
    breakers[kRBrace] = 1;
    breakers[kSemi] = 1;

    ink::DryRepetitionTracker tracker;
    tracker.multiplier = 0.8f;
    tracker.base = 1.75f;
    tracker.allowed_length = 3;
    tracker.penalty_last_n = 1024;
    tracker.breakers = breakers.data();
    tracker.breaker_size = breakers.size();

    for (int32_t t = 1; t <= 40; ++t) tracker.on_token(t);
    EXPECT_TRUE(!tracker.is_armed());
    std::vector<std::pair<int32_t, float>> pens;
    tracker.compute_penalties(nullptr, 0, pens);
    EXPECT_TRUE(pens.empty());
    int32_t dummy_drafts[3] = {41, 42, 43};
    EXPECT_TRUE(!tracker.may_penalize_block(dummy_drafts, 3));

    ink::DryRepetitionTracker json_tracker = tracker;
    json_tracker.reset();
    std::vector<int32_t> json_seq = {
        kLBrace, kNl, kQuote, 10, 11, kQuote, kColon, 20, kNl,
        kQuote, 10, 11, kQuote, kColon, 21, kNl, kRBrace, kSemi, kStar
    };
    for (int32_t t : json_seq) json_tracker.on_token(t);
    EXPECT_TRUE(!json_tracker.is_armed());

    ink::DryRepetitionTracker ftracker = tracker;
    ftracker.reset();
    ftracker.allowed_length = 2;
    ftracker.multiplier = 0.8f;
    ftracker.base = 2.0f;
    std::vector<int32_t> multi = {1, 2, 3, 50, 9, 2, 3, 50, 1, 2, 3};
    for (int32_t t : multi) ftracker.on_token(t);
    EXPECT_TRUE(ftracker.is_armed());
    ftracker.compute_penalties(nullptr, 0, pens);
    EXPECT_EQ((int)pens.size(), 1);
    EXPECT_EQ(pens[0].first, 50);
    EXPECT_TRUE(std::abs(pens[0].second - (0.8f * 2.0f)) < 1e-5f);

    ink::DryRepetitionTracker brk_cand = tracker;
    brk_cand.reset();
    std::vector<int32_t> seq_brk_next = {10, 11, 12, kNl, 10, 11, 12};
    for (int32_t t : seq_brk_next) brk_cand.on_token(t);
    EXPECT_TRUE(brk_cand.is_armed());
    brk_cand.compute_penalties(nullptr, 0, pens);
    EXPECT_TRUE(pens.empty());

    ink::DryRepetitionTracker long_loop = tracker;
    long_loop.reset();
    long_loop.base = 2.0f;
    for (int i = 0; i < 250; ++i) long_loop.on_token(7);
    EXPECT_TRUE(long_loop.is_armed());
    long_loop.compute_penalties(nullptr, 0, pens);
    EXPECT_EQ((int)pens.size(), 1);
    EXPECT_EQ(pens[0].first, 7);
    EXPECT_TRUE(std::isfinite(pens[0].second));
    EXPECT_TRUE(pens[0].second > 1e10f);
}

static void test_dry_live_loop_patterns() {
    std::vector<uint8_t> breakers(128, 0);
    const int32_t kNl = 100;
    breakers[kNl] = 1;

    auto make_tracker = [&]() {
        ink::DryRepetitionTracker t;
        t.multiplier = 0.8f;
        t.base = 1.75f;
        t.allowed_length = 3;
        t.penalty_last_n = 1024;
        t.breakers = breakers.data();
        t.breaker_size = breakers.size();
        return t;
    };

    const int32_t kSp = 1, kTwo = 2, kGt = 3, kAmp = 4, kOne = 5;
    const int32_t kPipe = 6, kHead = 7, kMake = 8, kLtLt = 9, kQ1 = 10, kEof = 11, kDashC = 12;

    {
        auto tr = make_tracker();
        std::vector<int32_t> prefix = {20, 21, 22, kSp, kTwo, kGt, kAmp, kOne};
        for (int32_t tok : prefix) tr.on_token(tok);
        EXPECT_TRUE(!tr.is_armed());

        std::vector<int32_t> rep2 = {kSp, kTwo, kGt};
        for (int32_t tok : rep2) tr.on_token(tok);
        EXPECT_TRUE(tr.is_armed());

        std::vector<std::pair<int32_t, float>> pens;
        tr.compute_penalties(nullptr, 0, pens);
        EXPECT_EQ((int)pens.size(), 1);
        EXPECT_EQ(pens[0].first, kAmp);
        EXPECT_TRUE(std::abs(pens[0].second - 0.8f) < 1e-5f);

        tr.on_token(kAmp);
        tr.on_token(kOne);
        tr.compute_penalties(nullptr, 0, pens);
        EXPECT_EQ((int)pens.size(), 1);
        EXPECT_EQ(pens[0].first, kSp);
        float expected_p5 = 0.8f * std::pow(1.75f, 2.0f);
        EXPECT_TRUE(std::abs(pens[0].second - expected_p5) < 1e-4f);
    }

    {
        auto tr = make_tracker();
        std::vector<int32_t> unit = {kSp, kPipe, kHead, kSp, kTwo, kGt, kAmp, kOne, kSp, kTwo, kGt, kAmp};
        for (int32_t tok : unit) tr.on_token(tok);
        EXPECT_TRUE(tr.is_armed());
        tr.on_token(kOne);
        for (int32_t tok : {kSp, kPipe, kHead, kSp, kTwo}) tr.on_token(tok);
        std::vector<std::pair<int32_t, float>> pens;
        tr.compute_penalties(nullptr, 0, pens);
        float gt_pen = 0.0f;
        for (const auto& kv : pens) {
            if (kv.first == kGt) gt_pen = kv.second;
        }
        EXPECT_TRUE(gt_pen > 2.0f);
    }

    {
        auto tr = make_tracker();
        std::vector<int32_t> line1 = {kMake, kSp, kTwo, kGt, kAmp, kOne, kSp, kLtLt, kQ1, kEof, kNl};
        for (int32_t tok : line1) tr.on_token(tok);
        EXPECT_TRUE(!tr.is_armed());

        std::vector<int32_t> line2 = {kDashC, kSp, kTwo, kGt, kAmp, kOne, kSp, kLtLt, kQ1};
        for (int32_t tok : line2) tr.on_token(tok);
        EXPECT_TRUE(tr.is_armed());

        std::vector<std::pair<int32_t, float>> pens;
        tr.compute_penalties(nullptr, 0, pens);
        float eof_pen = 0.0f;
        bool nl_penalized = false;
        for (const auto& kv : pens) {
            if (kv.first == kEof) eof_pen = kv.second;
            if (kv.first == kNl) nl_penalized = true;
        }
        EXPECT_TRUE(!nl_penalized);
        float expected_eof = 0.8f * std::pow(1.75f, 5.0f);
        EXPECT_TRUE(std::abs(eof_pen - expected_eof) < 1e-3f);
    }
}

static void test_dry_speculative_verify_and_prefix_lookahead() {
    ink::DryRepetitionTracker tr;
    tr.multiplier = 5.0f;
    tr.base = 2.0f;
    tr.allowed_length = 3;
    tr.penalty_last_n = 1024;

    std::vector<int32_t> hist = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2};
    for (int32_t t : hist) tr.on_token(t);
    EXPECT_TRUE(tr.is_armed());

    int32_t drafts[2] = {3, 4};
    std::vector<std::pair<int32_t, float>> p0, p1;
    tr.compute_penalties(drafts, 0, p0);
    tr.compute_penalties(drafts, 1, p1);
    EXPECT_TRUE(!p0.empty());
    EXPECT_EQ(p0[0].first, 3);
    EXPECT_TRUE(!p1.empty());
    EXPECT_EQ(p1[0].first, 4);
    EXPECT_TRUE(p1[0].second > p0[0].second);
    EXPECT_TRUE(tr.may_penalize_block(drafts, 2));

    const int V = 8;
    std::vector<float> logits(3 * V, 0.0f);
    logits[0 * V + 3] = 4.0f;
    logits[0 * V + 6] = 3.0f;
    logits[1 * V + 4] = 4.0f;
    logits[1 * V + 7] = 3.0f;
    logits[2 * V + 5] = 4.0f;

    std::mt19937 rng_no_dry(77);
    auto sr_no_dry = ink::speculative_verify_sequence(
        logits.data(), 2, V, drafts, 0.0f, 1.0f, rng_no_dry, 0.0f, nullptr, nullptr, 0, 0.0f, nullptr);
    EXPECT_EQ(sr_no_dry.accepted, 2);
    EXPECT_EQ(sr_no_dry.next_token, 5);

    std::mt19937 rng_dry(77);
    auto sr_dry = ink::speculative_verify_sequence(
        logits.data(), 2, V, drafts, 0.0f, 1.0f, rng_dry, 0.0f, nullptr, nullptr, 0, 0.0f, &tr);
    EXPECT_EQ(sr_dry.accepted, 0);
    EXPECT_EQ(sr_dry.next_token, 6);

    logits[0 * V + 3] = 200.0f;
    logits[1 * V + 4] = 8.0f;
    logits[1 * V + 7] = 7.0f;
    std::vector<std::vector<std::pair<double, int32_t>>> qd = {
        {{1.0, 3}},
        {{1.0, 4}}
    };
    std::mt19937 rng_bv(99);
    auto sr_bv = ink::speculative_verify_sequence(
        logits.data(), 2, V, drafts, 0.0f, 1.0f, rng_bv, 0.0f, &qd, nullptr, 0, 0.0f, &tr);
    EXPECT_EQ(sr_bv.accepted, 1);
    EXPECT_EQ(sr_bv.next_token, 7);

    ink::DryRepetitionTracker unarmed_tr;
    unarmed_tr.multiplier = 5.0f;
    unarmed_tr.base = 2.0f;
    unarmed_tr.allowed_length = 3;
    unarmed_tr.penalty_last_n = 1024;
    for (int32_t t : {1, 2, 3, 4, 1, 2}) unarmed_tr.on_token(t);
    EXPECT_TRUE(!unarmed_tr.is_armed());
    EXPECT_EQ(unarmed_tr.first_armed_prefix(drafts, 2), 1);
    EXPECT_TRUE(unarmed_tr.may_penalize_block(drafts, 2));

    std::vector<float> mid_logits(3 * V, 0.0f);
    mid_logits[0 * V + 3] = 4.0f;
    mid_logits[0 * V + 6] = 3.0f;
    mid_logits[1 * V + 4] = 4.0f;
    mid_logits[1 * V + 7] = 3.0f;
    mid_logits[2 * V + 5] = 4.0f;
    std::mt19937 rng_mid(101);
    auto sr_mid = ink::speculative_verify_sequence(
        mid_logits.data(), 2, V, drafts, 0.0f, 1.0f, rng_mid, 0.0f, nullptr, nullptr, 0, 0.0f, &unarmed_tr);
    EXPECT_EQ(sr_mid.accepted, 1);
    EXPECT_EQ(sr_mid.next_token, 7);
}

static void test_min_p_filtering_and_baseline_bit_exactness() {
    const int V = 5;
    std::vector<float> logits = {5.0f, 4.0f, 3.0f, 2.0f, 0.0f};
    const float temp = 1.0f;
    const float min_p = 0.20f;
    auto dist = ink::build_filtered_distribution(logits.data(), V, temp, 1.0f, 0.0f, -1, 0.0f, 0, min_p);
    EXPECT_EQ((int)dist.size(), 2);
    EXPECT_TRUE(ink::lookup_prob(dist, 0) > 0.0);
    EXPECT_TRUE(ink::lookup_prob(dist, 1) > 0.0);
    EXPECT_EQ(ink::lookup_prob(dist, 2), 0.0);
    EXPECT_EQ(ink::lookup_prob(dist, 3), 0.0);
    EXPECT_EQ(ink::lookup_prob(dist, 4), 0.0);
    double sum = 0.0;
    for (const auto& kv : dist) sum += kv.first;
    EXPECT_TRUE(std::abs(sum - 1.0) < 1e-12);

    auto dist_hi = ink::build_filtered_distribution(logits.data(), V, 0.7f, 1.0f, 0.0f, -1, 0.0f, 0, 0.9999f);
    EXPECT_EQ((int)dist_hi.size(), 1);
    EXPECT_EQ(dist_hi[0].second, 0);
    EXPECT_TRUE(std::abs(dist_hi[0].first - 1.0) < 1e-12);

    auto dist_one = ink::build_filtered_distribution(logits.data(), V, 0.7f, 1.0f, 0.0f, -1, 0.0f, 0, 1.0f);
    EXPECT_EQ((int)dist_one.size(), 1);
    EXPECT_EQ(dist_one[0].second, 0);

    std::vector<float> l2 = {3.0f, 2.5f, 1.0f, 0.5f, -5.0f};
    auto d_minp_topp = ink::build_filtered_distribution(l2.data(), V, 1.0f, 0.60f, 0.0f, -1, 0.0f, 0, 0.30f);
    EXPECT_EQ((int)d_minp_topp.size(), 1);
    EXPECT_EQ(d_minp_topp[0].second, 0);

    auto d_base = ink::build_filtered_distribution(l2.data(), V, 0.6f, 0.95f, 0.0f, -1, 0.0f, 0);
    auto d_zero = ink::build_filtered_distribution(l2.data(), V, 0.6f, 0.95f, 0.0f, -1, 0.0f, 0, 0.0f, nullptr);
    EXPECT_EQ(d_base.size(), d_zero.size());
    for (size_t i = 0; i < d_base.size(); ++i) {
        EXPECT_EQ(d_base[i].second, d_zero[i].second);
        EXPECT_EQ(d_base[i].first, d_zero[i].first);
    }

    ink::DryRepetitionTracker unarmed;
    unarmed.multiplier = 0.8f;
    unarmed.on_token(1);
    unarmed.on_token(2);
    unarmed.on_token(3);
    EXPECT_TRUE(!unarmed.is_armed());
    std::vector<float> vlogits(2 * V, 0.0f);
    for (int i = 0; i < V; ++i) {
        vlogits[i] = l2[i];
        vlogits[V + i] = logits[i];
    }
    int32_t d1[1] = {0};
    std::mt19937 r1(12345), r2(12345);
    auto s1 = ink::speculative_verify_sequence(vlogits.data(), 1, V, d1, 0.6f, 0.95f, r1);
    auto s2 = ink::speculative_verify_sequence(vlogits.data(), 1, V, d1, 0.6f, 0.95f, r2, 0.0f, nullptr, nullptr, 0, 0.0f, &unarmed);
    EXPECT_EQ(s1.accepted, s2.accepted);
    EXPECT_EQ(s1.next_token, s2.next_token);
}

static void test_adaptive_batch_verify_k_full_width_and_stochastic_policy() {
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 1, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 4, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 8, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 16, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 24, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 32, 7), 4);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 48, 7), 4);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(false, 24, 3), 3);

    EXPECT_TRUE(ink::should_use_batch_vcap(true, 1, false));
    EXPECT_TRUE(ink::should_use_batch_vcap(true, 1, true));
    EXPECT_TRUE(ink::should_use_batch_vcap(true, 4, false));
    EXPECT_TRUE(!ink::should_use_batch_vcap(true, 4, true));
    EXPECT_TRUE(!ink::should_use_batch_vcap(true, 8, false));
    EXPECT_TRUE(!ink::should_use_batch_vcap(true, 8, true));
    EXPECT_TRUE(!ink::should_use_batch_vcap(true, 24, true));
    EXPECT_TRUE(!ink::should_use_batch_vcap(false, 4, false));
}

static void test_pack_sparse_dry_block_and_overflow() {
    ink::DryRepetitionTracker tr;
    tr.multiplier = 0.8f;
    tr.base = 1.75f;
    tr.allowed_length = 3;
    tr.penalty_last_n = 1024;

    std::vector<int32_t> hist = {10, 20, 30, 40, 10, 20, 30, 40, 10, 20};
    for (int32_t t : hist) tr.on_token(t);
    EXPECT_TRUE(tr.is_armed());

    int32_t drafts[3] = {30, 40, 10};
    std::vector<int32_t> offsets(5, 0);
    std::vector<ink::SparseDryEntry> entries;
    bool ok = ink::pack_sparse_dry_block(&tr, drafts, 3, 0, offsets.data(), entries);
    EXPECT_TRUE(ok);
    EXPECT_EQ(offsets[0], 0);
    EXPECT_TRUE(offsets[1] > offsets[0]);
    EXPECT_TRUE(offsets[2] > offsets[1]);
    EXPECT_TRUE(offsets[3] > offsets[2]);
    EXPECT_EQ(offsets[4], (int32_t)entries.size());
    EXPECT_EQ(entries[offsets[0]].token_id, 30);
    EXPECT_EQ(entries[offsets[1]].token_id, 40);
    EXPECT_TRUE(entries[offsets[1]].penalty > entries[offsets[0]].penalty);

    std::vector<int32_t> off_small(5, 0);
    std::vector<ink::SparseDryEntry> ent_small;
    bool overflow = ink::pack_sparse_dry_block(&tr, drafts, 3, 0, off_small.data(), ent_small, 1, 1);
    EXPECT_TRUE(!overflow);
    EXPECT_EQ((int)ent_small.size(), 0);
    EXPECT_EQ(off_small[4], 0);

    ink::DryRepetitionTracker unarmed;
    unarmed.multiplier = 0.8f;
    unarmed.base = 1.75f;
    unarmed.allowed_length = 3;
    unarmed.penalty_last_n = 1024;
    unarmed.on_token(100);
    std::vector<int32_t> off_unarmed(5, 0);
    std::vector<ink::SparseDryEntry> ent_unarmed;
    EXPECT_TRUE(ink::pack_sparse_dry_block(&unarmed, drafts, 3, 0, off_unarmed.data(), ent_unarmed));
    EXPECT_EQ((int)ent_unarmed.size(), 0);
}

static void write_synthetic_safetensors(const std::string& path, const std::string& header_json,
                                        const std::vector<uint8_t>& payload) {
    std::ofstream f(path, std::ios::binary);
    uint64_t hlen = (uint64_t)header_json.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(header_json.data(), (std::streamsize)header_json.size());
    if (!payload.empty()) {
        f.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)payload.size());
    }
}

static void test_safetensors_multishard_and_hardening() {
    namespace fs = std::filesystem;
    std::string base = "/tmp/warpgrid_multishard_test_" + std::to_string((int)getpid());
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base + "/single01");
    fs::create_directories(base + "/singleplain");
    fs::create_directories(base + "/sharded");
    fs::create_directories(base + "/bad_trav");
    fs::create_directories(base + "/bad_missing");
    fs::create_directories(base + "/bad_header");

    // 1. Single-file fallback: model-00001-of-00001.safetensors
    {
        std::vector<uint8_t> raw(8);
        float vals[2] = {1.5f, -3.25f};
        std::memcpy(raw.data(), vals, 8);
        write_synthetic_safetensors(
            base + "/single01/model-00001-of-00001.safetensors",
            R"({"w0":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})",
            raw);
        SafetensorsFile st;
        st.open_dir(base + "/single01");
        EXPECT_EQ(st.shard_count(), (size_t)1);
        EXPECT_TRUE(st.has("w0"));
        EXPECT_EQ(st.get("w0").nbytes, (size_t)8);
        const uint8_t* ptr = st.tensor_ptr("w0");
        EXPECT_TRUE(ptr != nullptr);
        float out[2] = {};
        std::memcpy(out, ptr, 8);
        EXPECT_TRUE(std::abs(out[0] - 1.5f) < 1e-7f && std::abs(out[1] + 3.25f) < 1e-7f);
    }

    // 2. Single-file fallback: model.safetensors
    {
        std::vector<uint8_t> raw = {10, 20, 30, 40};
        write_synthetic_safetensors(
            base + "/singleplain/model.safetensors",
            R"({"u":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})",
            raw);
        SafetensorsFile st;
        st.open_dir(base + "/singleplain");
        EXPECT_EQ(st.shard_count(), (size_t)1);
        EXPECT_TRUE(st.has("u"));
        uint8_t slice[2] = {};
        st.read_slice("u", 1, slice, 2);
        EXPECT_EQ(slice[0], (uint8_t)20);
        EXPECT_EQ(slice[1], (uint8_t)30);
    }

    // 3. Multi-shard model.safetensors.index.json across 3 shards + move semantics
    {
        std::vector<uint8_t> p1(12), p2(8), p3(6);
        float a[2] = {2.0f, 4.0f};
        uint16_t b[2] = {0x3f80, 0x4000};
        std::memcpy(p1.data(), a, 8);
        std::memcpy(p1.data() + 8, b, 4);
        int32_t c[2] = {7, -9};
        std::memcpy(p2.data(), c, 8);
        uint8_t d[6] = {1, 2, 3, 4, 5, 6};
        std::memcpy(p3.data(), d, 6);

        write_synthetic_safetensors(
            base + "/sharded/model-00001-of-00003.safetensors",
            R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}})",
            p1);
        write_synthetic_safetensors(
            base + "/sharded/model-00002-of-00003.safetensors",
            R"({"c":{"dtype":"I32","shape":[2],"data_offsets":[0,8]}})",
            p2);
        write_synthetic_safetensors(
            base + "/sharded/model-00003-of-00003.safetensors",
            R"({"d":{"dtype":"U8","shape":[2,3],"data_offsets":[0,6]}})",
            p3);
        {
            std::ofstream idx(base + "/sharded/model.safetensors.index.json");
            idx << R"({"metadata":{"total_size":26},"weight_map":{"a":"model-00001-of-00003.safetensors","b":"model-00001-of-00003.safetensors","c":"model-00002-of-00003.safetensors","d":"model-00003-of-00003.safetensors"}})";
        }

        SafetensorsFile st0;
        st0.open_dir(base + "/sharded");
        EXPECT_EQ(st0.shard_count(), (size_t)3);
        EXPECT_TRUE(st0.total_file_bytes() > 26);

        // Move construct and verify shards stay valid and cleanly owned
        SafetensorsFile st(std::move(st0));
        EXPECT_EQ(st0.shard_count(), (size_t)0);
        EXPECT_EQ(st.shard_count(), (size_t)3);
        EXPECT_TRUE(st.has("a") && st.has("b") && st.has("c") && st.has("d"));
        EXPECT_EQ(st.get("d").shape.size(), (size_t)2);
        EXPECT_EQ(st.get("d").shape[0], (int64_t)2);
        EXPECT_EQ(st.get("d").shape[1], (int64_t)3);

        int32_t c_out[2] = {};
        st.read_into("c", c_out, sizeof(c_out));
        EXPECT_EQ(c_out[0], 7);
        EXPECT_EQ(c_out[1], -9);

        const uint8_t* d_ptr = st.tensor_ptr("d");
        EXPECT_TRUE(d_ptr != nullptr);
        for (int i = 0; i < 6; ++i) EXPECT_EQ(d_ptr[i], (uint8_t)(i + 1));

        // Re-open on another directory cleans up cleanly
        st.open_dir(base + "/singleplain");
        EXPECT_EQ(st.shard_count(), (size_t)1);
        EXPECT_TRUE(st.has("u") && !st.has("c"));
    }

    // 4. Path traversal rejection (../ and absolute path)
    {
        {
            std::ofstream idx(base + "/bad_trav/model.safetensors.index.json");
            idx << R"({"weight_map":{"x":"../singleplain/model.safetensors"}})";
        }
        bool threw = false;
        try {
            SafetensorsFile st;
            st.open_dir(base + "/bad_trav");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);

        {
            std::ofstream idx(base + "/bad_trav/model.safetensors.index.json");
            idx << R"({"weight_map":{"x":"/etc/passwd"}})";
        }
        threw = false;
        try {
            SafetensorsFile st;
            st.open_dir(base + "/bad_trav");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    // 5. Missing shard file error handling
    {
        {
            std::ofstream idx(base + "/bad_missing/model.safetensors.index.json");
            idx << R"({"weight_map":{"x":"model-00001-of-00002.safetensors"}})";
        }
        bool threw = false;
        try {
            SafetensorsFile st;
            st.open_dir(base + "/bad_missing");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    // 6. Malformed header fuzzing: inverted offsets, OOB offset, shape*dtype mismatch
    {
        std::vector<uint8_t> raw(8, 0);
        // s1 < s0
        write_synthetic_safetensors(
            base + "/bad_header/inv.safetensors",
            R"({"x":{"dtype":"U8","shape":[4],"data_offsets":[6,2]}})",
            raw);
        bool threw = false;
        try { SafetensorsFile st; st.open(base + "/bad_header/inv.safetensors"); } catch (const std::runtime_error&) { threw = true; }
        EXPECT_TRUE(threw);

        // OOB offset
        write_synthetic_safetensors(
            base + "/bad_header/oob.safetensors",
            R"({"x":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}})",
            raw);
        threw = false;
        try { SafetensorsFile st; st.open(base + "/bad_header/oob.safetensors"); } catch (const std::runtime_error&) { threw = true; }
        EXPECT_TRUE(threw);

        // shape * dtype != nbytes
        write_synthetic_safetensors(
            base + "/bad_header/mismatch.safetensors",
            R"({"x":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}})",
            raw);
        threw = false;
        try { SafetensorsFile st; st.open(base + "/bad_header/mismatch.safetensors"); } catch (const std::runtime_error&) { threw = true; }
        EXPECT_TRUE(threw);

        // Unknown dtype must be rejected
        write_synthetic_safetensors(
            base + "/bad_header/unknown_dtype.safetensors",
            R"({"x":{"dtype":"UNKNOWN_DT","shape":[2],"data_offsets":[0,8]}})",
            raw);
        threw = false;
        try { SafetensorsFile st; st.open(base + "/bad_header/unknown_dtype.safetensors"); } catch (const std::runtime_error&) { threw = true; }
        EXPECT_TRUE(threw);
    }

    // 7. Hugging Face cache snapshot layout: leaf symlinks into sibling ../../blobs/<hash> MUST succeed,
    //    while symlinked subdirectories escaping model_dir MUST be rejected.
    {
        fs::create_directories(base + "/hf_cache/blobs");
        fs::create_directories(base + "/hf_cache/snapshots/rev1");
        std::vector<uint8_t> blob_a(16);
        for (int i = 0; i < 4; ++i) {
            float v = 10.0f + (float)i;
            std::memcpy(blob_a.data() + i * 4, &v, 4);
        }
        write_synthetic_safetensors(
            base + "/hf_cache/blobs/sha256_aaa",
            R"({"layer.w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})",
            blob_a);
        fs::create_symlink("../../blobs/sha256_aaa",
                           base + "/hf_cache/snapshots/rev1/model-00001-of-00001.safetensors");
        {
            std::ofstream idx(base + "/hf_cache/snapshots/rev1/model.safetensors.index.json");
            idx << R"({"metadata":{},"weight_map":{"layer.w":"model-00001-of-00001.safetensors"}})";
        }
        SafetensorsFile st;
        st.open_dir(base + "/hf_cache/snapshots/rev1");
        EXPECT_EQ(st.shard_count(), (size_t)1);
        EXPECT_TRUE(st.has("layer.w"));
        std::vector<float> got(4, 0.0f);
        st.read_into("layer.w", got.data(), got.size() * sizeof(float));
        EXPECT_EQ(got[0], 10.0f);
        EXPECT_EQ(got[3], 13.0f);

        // Symlinked subdirectory escaping model_dir must still be rejected
        fs::create_directories(base + "/hf_escape_target");
        write_synthetic_safetensors(
            base + "/hf_escape_target/secret.safetensors",
            R"({"s":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})",
            blob_a);
        fs::create_directories(base + "/hf_escape_model");
        fs::create_symlink("../hf_escape_target", base + "/hf_escape_model/sub");
        {
            std::ofstream idx(base + "/hf_escape_model/model.safetensors.index.json");
            idx << R"({"metadata":{},"weight_map":{"s":"sub/secret.safetensors"}})";
        }
        bool threw = false;
        try {
            SafetensorsFile bad;
            bad.open_dir(base + "/hf_escape_model");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    fs::remove_all(base, ec);
}

static void test_ssd_prefix_cache_store_roundtrip_and_integrity() {
    namespace fs = std::filesystem;
    std::string dir = "/tmp/warpgrid_ssd_kv_test_" + std::to_string((int)getpid());
    std::error_code ec;
    fs::remove_all(dir, ec);

    const uint64_t fp1 = 0x123456789abcdef0ULL;
    const uint64_t fp2 = 0xfedcba9876543210ULL;
    ink::SsdPrefixCacheStore store;
    store.init(dir, fp1, 1.0);
    EXPECT_TRUE(store.enabled());

    std::vector<int64_t> prompt(200);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + (int64_t)i;

    // Save 2-block (128-token) prefix
    ink::SsdKvPayload p2;
    p2.hdr.num_blocks = 2;
    p2.hdr.num_global_visits = 2;
    p2.hdr.num_local_visits = 1;
    p2.hdr.kv_dim = 128;
    p2.hdr.num_kv_heads = 2;
    p2.hdr.hidden_size = 256;
    p2.hdr.local_cap = 1024;
    p2.tokens.assign(prompt.begin(), prompt.begin() + 128);
    p2.global_kv_raw.resize(512);
    for (size_t i = 0; i < p2.global_kv_raw.size(); ++i) p2.global_kv_raw[i] = (uint8_t)((i * 37) & 0xFF);
    p2.local_snap_raw.resize(256);
    for (size_t i = 0; i < p2.local_snap_raw.size(); ++i) p2.local_snap_raw[i] = (uint8_t)((i * 19 + 5) & 0xFF);
    EXPECT_TRUE(store.save(p2));

    // Load longest match for a 200-token prompt sharing the first 128 tokens
    ink::SsdKvPayload loaded;
    EXPECT_TRUE(store.load_longest_match(prompt, loaded));
    EXPECT_EQ(loaded.hdr.num_blocks, (uint32_t)2);
    EXPECT_EQ(loaded.global_kv_raw.size(), p2.global_kv_raw.size());
    EXPECT_EQ(loaded.local_snap_raw.size(), p2.local_snap_raw.size());
    EXPECT_TRUE(std::memcmp(loaded.global_kv_raw.data(), p2.global_kv_raw.data(), p2.global_kv_raw.size()) == 0);
    EXPECT_TRUE(std::memcmp(loaded.local_snap_raw.data(), p2.local_snap_raw.data(), p2.local_snap_raw.size()) == 0);

    // Fingerprint mismatch must reject cleanly (never misapply KV from another model/quant!)
    ink::SsdPrefixCacheStore wrong_fp;
    wrong_fp.init(dir, fp2, 1.0);
    ink::SsdKvPayload bad_loaded;
    EXPECT_TRUE(!wrong_fp.load_longest_match(prompt, bad_loaded));

    // Corrupt 1 byte in file -> checksum must reject!
    for (const auto& de : fs::directory_iterator(dir, ec)) {
        if (de.path().extension() == ".wgkv") {
            std::fstream f(de.path(), std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(-1, std::ios::end);
            char c = 0;
            f.read(&c, 1);
            c ^= 0x5A;
            f.seekp(-1, std::ios::end);
            f.write(&c, 1);
            f.flush();
        }
    }
    EXPECT_TRUE(!store.load_longest_match(prompt, bad_loaded));

    // Verify stdlib SHA-256 against NIST FIPS 180-4 test vector ("abc")
    {
        ink::Sha256Hasher sha;
        sha.update("abc", 3);
        EXPECT_EQ(sha.finalize_u64(), 0xba7816bf8f01cfeaULL);
    }

    fs::remove_all(dir, ec);
}

// ---- E4: multi-NVMe striped SSD prefix cache ----
struct SsdTmpDirGuard { // EXPECT_* returns early on failure; never leave temp dirs behind
    std::string path;
    ~SsdTmpDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

static ink::SsdKvPayload make_ssd_payload(int num_blocks, int64_t tok_base, size_t gbytes, size_t lbytes, uint32_t seed) {
    ink::SsdKvPayload p;
    p.hdr.num_blocks = (uint32_t)num_blocks;
    p.hdr.num_global_visits = 2;
    p.hdr.num_local_visits = 1;
    p.hdr.kv_dim = 128;
    p.hdr.num_kv_heads = 2;
    p.hdr.hidden_size = 256;
    p.hdr.local_cap = 1024;
    p.tokens.resize((size_t)num_blocks * ink::kKvBlockSize);
    for (size_t i = 0; i < p.tokens.size(); ++i) p.tokens[i] = tok_base + (int64_t)i;
    uint32_t x = seed * 2654435761u + 1u;
    p.global_kv_raw.resize(gbytes);
    for (auto& b : p.global_kv_raw) { x = x * 1664525u + 1013904223u; b = (uint8_t)(x >> 24); }
    p.local_snap_raw.resize(lbytes);
    for (auto& b : p.local_snap_raw) { x = x * 1664525u + 1013904223u; b = (uint8_t)(x >> 24); }
    return p;
}

static std::vector<std::filesystem::path> ssd_files_with(const std::string& dir, const std::string& needle) {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        if (de.path().filename().string().find(needle) != std::string::npos) out.push_back(de.path());
    }
    return out;
}

static std::vector<int64_t> ssd_query(const ink::SsdKvPayload& p) {
    std::vector<int64_t> q = p.tokens;
    q.push_back(424242);
    return q;
}

static bool ssd_payload_equal(const ink::SsdKvPayload& a, const ink::SsdKvPayload& b) {
    return a.tokens == b.tokens && a.global_kv_raw == b.global_kv_raw && a.local_snap_raw == b.local_snap_raw &&
           a.hdr.num_blocks == b.hdr.num_blocks && a.hdr.kv_dim == b.hdr.kv_dim && a.hdr.flags == b.hdr.flags;
}

static void test_ssd_cache_dir_list_parsing_and_single_dir_compat() {
    namespace fs = std::filesystem;
    auto v = ink::parse_ssd_cache_dirs("a,b,,a, c ,b/,");
    EXPECT_EQ(v.size(), 3u);
    if (v.size() == 3) {
        EXPECT_TRUE(v[0] == "a");
        EXPECT_TRUE(v[1] == "b");
        EXPECT_TRUE(v[2] == "c");
    }
    EXPECT_EQ(ink::parse_ssd_cache_dirs("/x/y").size(), 1u);
    EXPECT_EQ(ink::parse_ssd_cache_dirs("/x/./y,/x/y/").size(), 1u);
    EXPECT_EQ(ink::parse_ssd_cache_dirs(" , ,,").size(), 0u);

    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / ("wg_e4_parse_" + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    SsdTmpDirGuard guard{base};

    {
        ink::SsdPrefixCacheStore none;
        none.init(" , ,", 0x1ULL, 1.0);
        EXPECT_TRUE(!none.enabled());
        EXPECT_EQ(none.num_stripes(), 0);
    }
    {
        // Trailing comma / duplicates / symlink alias collapse to the real set of directories.
        fs::create_directories(base + "/d0", ec);
        fs::create_symlink(base + "/d0", base + "/alias0", ec);
        ink::SsdPrefixCacheStore s;
        s.init(base + "/d0," + base + "/d0/," + base + "/alias0," + base + "/d1,", 0x2ULL, 1.0);
        EXPECT_TRUE(s.enabled());
        EXPECT_EQ(s.num_stripes(), 2);
        EXPECT_TRUE(s.dir() == base + "/d0");
    }
    {
        // Legacy single dir: exact path, .wgkv file format, identical behavior.
        const std::string one = base + "/single";
        ink::SsdPrefixCacheStore s;
        s.init(one, 0x3ULL, 1.0);
        EXPECT_TRUE(s.enabled());
        EXPECT_EQ(s.num_stripes(), 1);
        EXPECT_TRUE(s.dir() == one);
        ink::SsdKvPayload p = make_ssd_payload(3, 700, 3u << 20, 1000, 7);
        EXPECT_TRUE(s.save(p));
        EXPECT_EQ(ssd_files_with(one, ".wgkv").size(), 1u);
        EXPECT_EQ(ssd_files_with(one, ".wgks").size(), 0u);
        ink::SsdKvPayload got;
        EXPECT_TRUE(s.load_longest_match(ssd_query(p), got));
        EXPECT_TRUE(ssd_payload_equal(got, p));
        auto st = s.stats();
        EXPECT_EQ(st.num_stripes, 1);
        EXPECT_EQ(st.saves, 1u);
        EXPECT_EQ(st.loads, 1u);
        EXPECT_TRUE(st.bytes_written > (3u << 20));
        EXPECT_EQ(st.bytes_read, st.bytes_written);
        EXPECT_EQ(st.stripe_bytes_written.size(), 1u);
    }
    {
        // An existing directory whose name contains a comma is still taken verbatim.
        const std::string comma = base + "/with,comma";
        fs::create_directories(comma, ec);
        ink::SsdPrefixCacheStore s;
        s.init(comma, 0x4ULL, 1.0);
        EXPECT_TRUE(s.enabled());
        EXPECT_EQ(s.num_stripes(), 1);
        EXPECT_TRUE(s.dir() == comma);
    }
    fs::remove_all(base, ec);
}

static void test_ssd_striped_4dir_roundtrip_and_distribution() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / ("wg_e4_stripe_" + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    SsdTmpDirGuard guard{base};
    std::vector<std::string> d;
    std::string spec;
    for (int i = 0; i < 4; ++i) {
        d.push_back(base + "/nvme" + std::to_string(i) + "/wg");
        spec += (i ? "," : "") + d.back();
    }
    const uint64_t fp = 0x0E4E4E4E4E4E4E4EULL;
    ink::SsdPrefixCacheStore s;
    s.init(spec, fp, 1.0);
    EXPECT_TRUE(s.enabled());
    EXPECT_EQ(s.num_stripes(), 4);

    // Large (~7 MiB) entry: one stripe per NVMe dir, bit-exact roundtrip (odd local size => unaligned tail).
    ink::SsdKvPayload big = make_ssd_payload(4, 10000, 6u << 20, (1u << 20) + 123, 1);
    EXPECT_TRUE(s.save(big));
    for (const auto& dir : d) {
        EXPECT_EQ(ssd_files_with(dir, ".wgks").size(), 1u);
        EXPECT_EQ(ssd_files_with(dir, ".tmp.").size(), 0u);
    }
    ink::SsdKvPayload got;
    EXPECT_TRUE(s.load_longest_match(ssd_query(big), got));
    EXPECT_TRUE(ssd_payload_equal(got, big));
    auto st = s.stats();
    EXPECT_EQ(st.stripe_bytes_written.size(), 4u);
    uint64_t sum_w = 0, sum_r = 0;
    for (int i = 0; i < 4 && st.stripe_bytes_written.size() == 4; ++i) {
        EXPECT_TRUE(st.stripe_bytes_written[(size_t)i] > (1u << 20));
        EXPECT_TRUE(st.stripe_bytes_read[(size_t)i] > (1u << 20));
        sum_w += st.stripe_bytes_written[(size_t)i];
        sum_r += st.stripe_bytes_read[(size_t)i];
    }
    EXPECT_EQ(sum_w, st.bytes_written);
    EXPECT_EQ(sum_r, st.bytes_read);
    EXPECT_EQ(st.bytes_read, st.bytes_written);
    EXPECT_TRUE(st.read_gbps() > 0.0 && st.write_gbps() > 0.0);

    // Persistence across restart: a fresh store with the same dir list hits.
    {
        ink::SsdPrefixCacheStore s2;
        s2.init(spec, fp, 1.0);
        ink::SsdKvPayload got2;
        EXPECT_TRUE(s2.load_longest_match(ssd_query(big), got2));
        EXPECT_TRUE(ssd_payload_equal(got2, big));
        // Different dir order / count => clean miss, never misplaced stripes.
        ink::SsdPrefixCacheStore rev;
        rev.init(d[3] + "," + d[2] + "," + d[1] + "," + d[0], fp, 1.0);
        ink::SsdKvPayload miss;
        EXPECT_TRUE(!rev.load_longest_match(ssd_query(big), miss));
        ink::SsdPrefixCacheStore one;
        one.init(d[0], fp, 1.0);
        EXPECT_TRUE(!one.load_longest_match(ssd_query(big), miss));
    }

    // Small entries (< 1 MiB) stay whole but are spread across all dirs by prefix hash.
    std::vector<ink::SsdKvPayload> smalls;
    for (int i = 0; i < 24; ++i) {
        smalls.push_back(make_ssd_payload(2, 100000 + i * 1000, 2048, 512, 100u + (uint32_t)i));
        EXPECT_TRUE(s.save(smalls.back()));
    }
    for (const auto& dir : d) EXPECT_TRUE(ssd_files_with(dir, ".wgks").size() >= 2u);
    size_t small_files = 0;
    for (const auto& dir : d) small_files += ssd_files_with(dir, ".0.wgks").size();
    EXPECT_EQ(small_files, 24u + 1u); // + stripe 0 of the big entry
    for (const auto& sp : smalls) {
        ink::SsdKvPayload g;
        EXPECT_TRUE(s.load_longest_match(ssd_query(sp), g));
        EXPECT_TRUE(ssd_payload_equal(g, sp));
    }

    // Longest-match: a prompt extending the big entry still resolves to it.
    {
        std::vector<int64_t> longer = big.tokens;
        for (int i = 0; i < 3 * ink::kKvBlockSize; ++i) longer.push_back(-1 - i);
        ink::SsdKvPayload g;
        EXPECT_TRUE(s.load_longest_match(longer, g));
        EXPECT_EQ(g.hdr.num_blocks, 4u);
    }
    fs::remove_all(base, ec);
}

static void test_ssd_striped_corruption_missing_and_atomic_failure() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / ("wg_e4_corrupt_" + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    SsdTmpDirGuard guard{base};
    std::vector<std::string> d;
    std::string spec;
    for (int i = 0; i < 4; ++i) {
        d.push_back(base + "/nvme" + std::to_string(i));
        spec += (i ? "," : "") + d.back();
    }
    ink::SsdPrefixCacheStore s;
    s.init(spec, 0xC0FFEEULL, 1.0);
    ink::SsdKvPayload p = make_ssd_payload(4, 5000, 5u << 20, 300000, 9);
    auto q = ssd_query(p);
    auto stripe = [&](int i) {
        for (const auto& dir : d) {
            auto f = ssd_files_with(dir, "." + std::to_string(i) + ".wgks");
            if (!f.empty()) return f[0];
        }
        return fs::path();
    };
    auto flip_byte = [](const fs::path& f, std::streamoff off) {
        std::fstream io(f, std::ios::in | std::ios::out | std::ios::binary);
        io.seekg(off);
        char c = 0;
        io.read(&c, 1);
        c ^= 0x01;
        io.seekp(off);
        io.write(&c, 1);
    };
    ink::SsdKvPayload got;

    // 1 flipped bit in the data of one stripe -> clean miss.
    EXPECT_TRUE(s.save(p));
    flip_byte(stripe(2), (std::streamoff)(fs::file_size(stripe(2), ec) / 2));
    got.tokens.assign(3, 77);
    EXPECT_TRUE(!s.load_longest_match(q, got));
    EXPECT_EQ(got.tokens.size(), 3u); // out untouched on miss

    // Corrupted stripe header (offset field) -> clean miss.
    EXPECT_TRUE(s.save(p));
    EXPECT_TRUE(s.load_longest_match(q, got));
    flip_byte(stripe(1), (std::streamoff)offsetof(ink::SsdStripeHeader, stripe_offset));
    EXPECT_TRUE(!s.load_longest_match(q, got));

    // Missing stripe -> clean miss.
    EXPECT_TRUE(s.save(p));
    fs::remove(stripe(3), ec);
    EXPECT_TRUE(!s.load_longest_match(q, got));

    // Truncated stripe -> clean miss.
    EXPECT_TRUE(s.save(p));
    fs::resize_file(stripe(0), fs::file_size(stripe(0), ec) - 4096, ec);
    EXPECT_TRUE(!s.load_longest_match(q, got));

    // Stripes from two different saves of the same prefix never mix (per-save nonce).
    EXPECT_TRUE(s.save(p));
    const fs::path s1 = stripe(1);
    const fs::path keep = base + "/old_stripe1";
    fs::copy_file(s1, keep, ec);
    EXPECT_TRUE(s.save(p));
    EXPECT_TRUE(s.load_longest_match(q, got));
    fs::copy_file(keep, s1, fs::copy_options::overwrite_existing, ec);
    EXPECT_TRUE(!s.load_longest_match(q, got));
    fs::remove(keep, ec);

    // Failure while committing stripe 2 (rename blocked by a directory) -> no stripe or tmp survives.
    EXPECT_TRUE(s.save(p));
    const fs::path blocked = stripe(2);
    for (const auto& dir : d) {
        for (const auto& f : ssd_files_with(dir, ".wgks")) fs::remove(f, ec);
    }
    fs::create_directory(blocked, ec);
    EXPECT_TRUE(!s.save(p));
    for (const auto& dir : d) {
        for (const auto& f : ssd_files_with(dir, ".wgks")) EXPECT_TRUE(f == blocked);
        EXPECT_EQ(ssd_files_with(dir, ".tmp.").size(), 0u);
    }
    EXPECT_TRUE(!s.load_longest_match(q, got));
    fs::remove(blocked, ec);
    EXPECT_TRUE(s.save(p));
    ink::SsdKvPayload ok;
    EXPECT_TRUE(s.load_longest_match(q, ok));
    EXPECT_TRUE(ssd_payload_equal(ok, p));

    fs::remove_all(base, ec);
}

static void test_ssd_striped_eviction_respects_total_quota() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / ("wg_e4_evict_" + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    SsdTmpDirGuard guard{base};
    std::vector<std::string> d;
    std::string spec;
    for (int i = 0; i < 4; ++i) {
        d.push_back(base + "/nvme" + std::to_string(i));
        spec += (i ? "," : "") + d.back();
    }
    const uint64_t max_bytes = 10ull << 20;
    ink::SsdPrefixCacheStore s;
    s.init(spec, 0xE71C7ULL, 10.0 / 1024.0);
    std::vector<ink::SsdKvPayload> ps;
    for (int i = 0; i < 5; ++i) {
        ps.push_back(make_ssd_payload(2, 200000 + i * 1000, 4u << 20, 1000, 50u + (uint32_t)i));
        EXPECT_TRUE(s.save(ps.back()));
        uint64_t total = 0;
        std::map<std::string, int> per_hash;
        for (const auto& dir : d) {
            for (const auto& f : ssd_files_with(dir, ".wgks")) {
                total += fs::file_size(f, ec);
                per_hash[f.filename().string().substr(0, 16)]++;
            }
        }
        EXPECT_TRUE(total <= max_bytes);
        for (const auto& kv : per_hash) EXPECT_EQ(kv.second, 4); // never a partially evicted entry
        // 2 x ~4.2 MiB fit in 10 MiB: eviction drops the oldest entry, never the two newest
        // (LRU vs FIFO is covered by test_ssd_eviction_is_lru_not_fifo).
        EXPECT_EQ(per_hash.size(), (size_t)std::min(i + 1, 2));
        ink::SsdKvPayload g; // read older first: each load is an LRU touch, the newest stays most recently used
        if (i > 0) EXPECT_TRUE(s.load_longest_match(ssd_query(ps[(size_t)i - 1]), g));
        EXPECT_TRUE(s.load_longest_match(ssd_query(ps[(size_t)i]), g));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ink::SsdKvPayload got;
    EXPECT_TRUE(!s.load_longest_match(ssd_query(ps[0]), got)); // oldest evicted
    EXPECT_TRUE(s.load_longest_match(ssd_query(ps[4]), got));  // newest kept
    EXPECT_TRUE(ssd_payload_equal(got, ps[4]));
    fs::remove_all(base, ec);
}

// Shared by the E4 regression tests below: N stripe dirs under a fresh base dir.
static std::string ssd_make_dirs(const std::string& tag, int n, std::vector<std::string>& d) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / (tag + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    d.clear();
    std::string spec;
    for (int i = 0; i < n; ++i) {
        d.push_back(base + "/nvme" + std::to_string(i));
        spec += (i ? "," : "") + d.back();
    }
    return spec;
}

static std::filesystem::path ssd_find_stripe(const std::vector<std::string>& d, int i) {
    for (const auto& dir : d) {
        auto f = ssd_files_with(dir, "." + std::to_string(i) + ".wgks");
        if (!f.empty()) return f[0];
    }
    return {};
}

// A tiny forged stripe 0 must be a clean miss: declared sizes never drive an allocation, only the bytes that
// really exist on disk do. Also: a header whose own checksum is wrong is rejected even if the data checksum
// over it was recomputed to match.
static void test_ssd_striped_forged_header_never_allocates_declared_size() {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<std::string> d;
    const std::string spec = ssd_make_dirs("wg_e4_forge_", 4, d);
    SsdTmpDirGuard guard{fs::path(d[0]).parent_path().string()};
    const uint64_t fp = 0xF0F6EDULL;
    ink::SsdPrefixCacheStore s;
    s.init(spec, fp, 2147483648.0); // 2^31 GiB quota: the quota cap cannot save us, only real sizes can
    ink::SsdKvPayload p = make_ssd_payload(2, 900000, 2048, 512, 3);
    EXPECT_TRUE(s.save(p));
    const auto q = ssd_query(p);
    const fs::path s0 = ssd_find_stripe(d, 0);
    EXPECT_TRUE(!s0.empty());
    std::vector<uint8_t> raw((size_t)fs::file_size(s0, ec));
    {
        std::ifstream in(s0, std::ios::binary);
        in.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)raw.size());
    }
    auto rewrite = [&](const ink::SsdStripeHeader& sh, const uint8_t* body, size_t n) {
        std::ofstream o(s0, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(&sh), sizeof(sh));
        o.write(reinterpret_cast<const char*>(body), (std::streamsize)n);
    };
    auto reseal = [&](ink::SsdStripeHeader sh) { // recompute the data checksum over header + data
        uint64_t c = ink::fnv1a_64_update(14695981039346656037ULL, &sh, offsetof(ink::SsdStripeHeader, stripe_checksum));
        sh.stripe_checksum = ink::fnv1a_64_update(c, raw.data() + sizeof(sh), raw.size() - sizeof(sh));
        rewrite(sh, raw.data() + sizeof(sh), raw.size() - sizeof(sh));
    };
    ink::SsdStripeHeader sh;
    std::memcpy(&sh, raw.data(), sizeof(sh));
    ink::SsdKvPayload got;
    reseal(sh); // control: an honest reseal still hits
    EXPECT_TRUE(s.load_longest_match(q, got));
    sh.header_checksum ^= 1;
    reseal(sh);
    EXPECT_TRUE(!s.load_longest_match(q, got));

    // Forged stripe 0: valid header and header checksum, claims a 1 EiB entry, holds 184 bytes.
    const uint64_t h = ink::SsdPrefixCacheStore::hash_prefix_tokens(p.tokens, 2);
    ink::SsdKvEntryHeader eh{};
    eh.model_fingerprint = fp;
    eh.prefix_hash = h;
    eh.num_blocks = 2;
    eh.global_kv_bytes = 1ull << 60;
    ink::SsdStripeHeader f{};
    f.num_stripes = 1;
    f.num_dirs = 4;
    f.model_fingerprint = fp;
    f.prefix_hash = h;
    f.write_nonce = 1;
    f.total_bytes = sizeof(eh) + 2ull * ink::kKvBlockSize * sizeof(int64_t) + eh.global_kv_bytes;
    f.stripe_bytes = f.total_bytes;
    f.header_checksum = ink::fnv1a_64_update(14695981039346656037ULL, &f, offsetof(ink::SsdStripeHeader, header_checksum));
    rewrite(f, reinterpret_cast<const uint8_t*>(&eh), sizeof(eh));
    bool threw = false, hit = true;
    try {
        hit = s.load_longest_match(q, got);
    } catch (...) {
        threw = true; // std::bad_alloc / length_error from sizing buffers off the forged header
    }
    EXPECT_TRUE(!threw);
    EXPECT_TRUE(!hit);
    EXPECT_TRUE(s.save(p)); // and the cache recovers on the next save
    EXPECT_TRUE(s.load_longest_match(q, got));
    EXPECT_TRUE(ssd_payload_equal(got, p));
}

// Saves of one prefix from many threads (or processes) must never interleave their stripe renames.
static void test_ssd_striped_concurrent_same_key_saves_serialize() {
    namespace fs = std::filesystem;
    std::vector<std::string> d;
    const std::string spec = ssd_make_dirs("wg_e4_race_", 8, d);
    SsdTmpDirGuard guard{fs::path(d[0]).parent_path().string()};
    ink::SsdPrefixCacheStore s;
    s.init(spec, 0x5E7A11ULL, 1.0);
    s.set_min_stripe_bytes(4096); // ~61 KiB entries -> 8 stripes of 8 KiB: a long rename sequence to interleave
    EXPECT_EQ(s.num_stripes(), 8);

    // (a) The commit waits for the cross-process lock another holder (here: this test) owns.
    {
        ink::SsdKvPayload p = make_ssd_payload(2, 300000, 60000, 1000, 1);
        const int lfd = ::open((d[0] + "/.wg-commit.lock").c_str(), O_RDWR | O_CREAT, 0600);
        EXPECT_TRUE(lfd >= 0);
        if (::flock(lfd, LOCK_EX) != 0) {
            ::close(lfd);
            EXPECT_TRUE(false);
        }
        std::atomic<int> done{0};
        std::atomic<bool> res{false};
        std::thread t([&] { res = s.save(p); done = 1; });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const bool waited = done.load() == 0;
        ::close(lfd); // releases the lock
        t.join();
        EXPECT_TRUE(waited);
        EXPECT_TRUE(res.load());
        ink::SsdKvPayload got;
        EXPECT_TRUE(s.load_longest_match(ssd_query(p), got));
        EXPECT_TRUE(ssd_payload_equal(got, p));
    }

    // (b) Stress: 8 writers race on one prefix with different contents; the survivor is always one whole save.
    constexpr int kWriters = 8;
    std::vector<ink::SsdKvPayload> v;
    for (int w = 0; w < kWriters; ++w) v.push_back(make_ssd_payload(2, 400000, 60000, 777, 1000u + (uint32_t)w));
    const auto q = ssd_query(v[0]);
    int bad_rounds = 0, failed_saves = 0;
    for (int round = 0; round < 40; ++round) {
        std::atomic<int> ready{0};
        std::atomic<int> fails{0};
        std::vector<std::thread> ts;
        for (int w = 0; w < kWriters; ++w) {
            ts.emplace_back([&, w] {
                ready.fetch_add(1);
                while (ready.load() < kWriters) std::this_thread::yield();
                if (!s.save(v[(size_t)w])) fails.fetch_add(1);
            });
        }
        for (auto& t : ts) t.join();
        failed_saves += fails.load();
        ink::SsdKvPayload got;
        bool match = false;
        if (s.load_longest_match(q, got)) {
            for (const auto& c : v) match = match || ssd_payload_equal(got, c);
        }
        if (!match) ++bad_rounds;
    }
    EXPECT_EQ(failed_saves, 0);
    EXPECT_EQ(bad_rounds, 0);
    size_t stripes = 0;
    for (const auto& dir : d) {
        stripes += ssd_files_with(dir, ".wgks").size();
        EXPECT_EQ(ssd_files_with(dir, ".tmp.").size(), 0u);
    }
    EXPECT_EQ(stripes, 8u + 8u); // entry (a) + the raced entry, 8 stripes each
}

// Eviction must be LRU: a read promotes an entry over newer but unread ones (legacy single dir and striped).
static void test_ssd_eviction_is_lru_not_fifo() {
    namespace fs = std::filesystem;
    for (int ndirs : {4, 1}) {
        std::vector<std::string> d;
        const std::string spec = ssd_make_dirs("wg_e4_lru" + std::to_string(ndirs) + "_", ndirs, d);
        SsdTmpDirGuard guard{fs::path(d[0]).parent_path().string()};
        ink::SsdPrefixCacheStore s;
        s.init(spec, 0x1A0ULL, 3.5 / 1024.0); // 3 entries (~1 MiB each) fit, 4 do not
        EXPECT_EQ(s.num_stripes(), ndirs);
        std::vector<ink::SsdKvPayload> e;
        for (int i = 0; i < 4; ++i) e.push_back(make_ssd_payload(2, 600000 + i * 1000, 1u << 20, 1000, 70u + (uint32_t)i));
        auto pause = [] { std::this_thread::sleep_for(std::chrono::milliseconds(30)); };
        ink::SsdKvPayload got;
        for (int i = 0; i < 3; ++i) { // A (oldest), B, C
            EXPECT_TRUE(s.save(e[(size_t)i]));
            pause();
        }
        EXPECT_TRUE(s.load_longest_match(ssd_query(e[0]), got)); // read A: now most recently used
        pause();
        EXPECT_TRUE(s.save(e[3])); // D overflows the quota: evicts exactly one entry
        EXPECT_TRUE(!s.load_longest_match(ssd_query(e[1]), got)); // B (LRU) evicted
        EXPECT_TRUE(s.load_longest_match(ssd_query(e[0]), got));  // A survived: FIFO would have dropped it
        EXPECT_TRUE(ssd_payload_equal(got, e[0]));
        EXPECT_TRUE(s.load_longest_match(ssd_query(e[2]), got));
        EXPECT_TRUE(s.load_longest_match(ssd_query(e[3]), got));
    }
}

// A rename failure while overwriting an existing entry must leave zero stripes of that prefix: neither the
// new ones already renamed nor the old ones not yet replaced.
static void test_ssd_striped_failed_overwrite_leaves_no_stale_stripes() {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<std::string> d;
    const std::string spec = ssd_make_dirs("wg_e4_overw_", 4, d);
    SsdTmpDirGuard guard{fs::path(d[0]).parent_path().string()};
    ink::SsdPrefixCacheStore s;
    s.init(spec, 0x0BE7ULL, 1.0);
    ink::SsdKvPayload p1 = make_ssd_payload(4, 7000, 5u << 20, 300000, 11);
    ink::SsdKvPayload p2 = make_ssd_payload(4, 7000, 5u << 20, 300000, 12); // same prefix, new contents
    const auto q = ssd_query(p1);
    EXPECT_TRUE(s.save(p1));
    size_t before = 0;
    for (const auto& dir : d) before += ssd_files_with(dir, ".wgks").size();
    EXPECT_EQ(before, 4u);
    // Stripe 2 of the old entry becomes a directory: renames 0 and 1 of the overwrite succeed, 2 fails,
    // old stripe 3 is still on disk.
    const fs::path blocked = ssd_find_stripe(d, 2);
    EXPECT_TRUE(!blocked.empty());
    fs::remove(blocked, ec);
    fs::create_directory(blocked, ec);
    EXPECT_TRUE(!s.save(p2));
    for (const auto& dir : d) {
        for (const auto& f : ssd_files_with(dir, ".wgks")) EXPECT_TRUE(f == blocked);
        EXPECT_EQ(ssd_files_with(dir, ".tmp.").size(), 0u);
    }
    ink::SsdKvPayload got;
    EXPECT_TRUE(!s.load_longest_match(q, got));
    fs::remove(blocked, ec);
    EXPECT_TRUE(s.save(p2));
    EXPECT_TRUE(s.load_longest_match(q, got));
    EXPECT_TRUE(ssd_payload_equal(got, p2));
}

static void test_metal_smallbox_memory_planner_and_lru() {
    ink::MetalMemoryPlanInput m4_64k;
    m4_64k.phys_ram_gib = 16.0;
    m4_64k.gpu_ws_gib = 14.0;
    m4_64k.file_gib = 12.9;
    m4_64k.outer_moe_gib = 4.98;
    m4_64k.core_moe_gib = 4.98;
    m4_64k.vision_gib = 0.60;
    m4_64k.expert_bytes = 3483648u;
    m4_64k.n_outer_layers = 12;
    m4_64k.n_experts_per_layer = 128;
    m4_64k.n_global_visits = 8;
    m4_64k.n_local_visits = 40;
    m4_64k.kv_dim = 1024;
    m4_64k.num_kv_heads = 8;
    m4_64k.sliding_window_size = 1024;
    m4_64k.max_batch_tokens = 256;
    m4_64k.has_dflash2 = true;
    m4_64k.has_vision = true;
    m4_64k.requested_slots = 1;
    m4_64k.requested_seq = 65536;
    m4_64k.low_mem_flag = true;
    m4_64k.hybrid_flag = true;
    m4_64k.ssd_cache_enabled = true;

    auto p64 = ink::plan_metal_memory(m4_64k);
    EXPECT_TRUE(p64.gpu_low_mem);
    EXPECT_TRUE(p64.enable_cold_moe);
    EXPECT_EQ(p64.final_slots, 1);
    EXPECT_EQ(p64.final_seq, 65536);
    EXPECT_EQ(p64.final_snapshots, 1);
    EXPECT_TRUE(p64.num_cold_outer_layers > 0);
    EXPECT_TRUE(p64.cold_pool_slots >= 128);

    auto m4_128k = m4_64k;
    m4_128k.requested_seq = 131072;
    auto p128 = ink::plan_metal_memory(m4_128k);
    EXPECT_TRUE(p128.enable_cold_moe);
    EXPECT_EQ(p128.final_slots, 1);
    EXPECT_EQ(p128.final_seq, 131072);
    EXPECT_EQ(p128.final_snapshots, 1);
    EXPECT_TRUE(p128.cold_pool_slots >= 128);

    auto m4_nohyb = m4_64k;
    m4_nohyb.hybrid_flag = false;
    m4_nohyb.no_hybrid_flag = true;
    m4_nohyb.ssd_cache_enabled = false;
    auto pnohyb = ink::plan_metal_memory(m4_nohyb);
    EXPECT_TRUE(!pnohyb.enable_cold_moe);
    EXPECT_EQ(pnohyb.num_cold_outer_layers, 0);
    EXPECT_EQ(pnohyb.cold_pool_slots, 0);
    EXPECT_EQ(pnohyb.final_seq, 32768);

    auto m5max = m4_64k;
    m5max.phys_ram_gib = 128.0;
    m5max.gpu_ws_gib = 107.52;
    m5max.requested_slots = 4;
    m5max.requested_seq = 65536;
    m5max.low_mem_flag = false;
    m5max.hybrid_flag = false;
    auto pm5 = ink::plan_metal_memory(m5max);
    EXPECT_TRUE(!pm5.gpu_low_mem);
    EXPECT_TRUE(!pm5.enable_cold_moe);
    EXPECT_TRUE(!pm5.budget_impossible);
    EXPECT_EQ(pm5.num_cold_outer_layers, 0);
    EXPECT_EQ(pm5.cold_pool_slots, 0);
    EXPECT_EQ(pm5.final_slots, 4);
    EXPECT_EQ(pm5.final_seq, 65536);

    auto m4_impossible = m4_64k;
    m4_impossible.vram_budget_gb = 4.0;
    auto pimp = ink::plan_metal_memory(m4_impossible);
    EXPECT_TRUE(pimp.budget_impossible);
    EXPECT_TRUE(!pimp.enable_cold_moe);
    EXPECT_TRUE(pimp.min_required_gib > 4.0);

    auto m4_nohyb_imp = m4_nohyb;
    m4_nohyb_imp.vram_budget_gb = 8.0;
    auto pnohyb_imp = ink::plan_metal_memory(m4_nohyb_imp);
    EXPECT_TRUE(pnohyb_imp.budget_impossible);
    EXPECT_TRUE(pnohyb_imp.min_required_gib > 8.0);

    auto m4_shrink_pool = m4_64k;
    m4_shrink_pool.max_batch_tokens = 2048;
    m4_shrink_pool.vram_budget_gb = 10.3;
    auto pshrink = ink::plan_metal_memory(m4_shrink_pool);
    EXPECT_TRUE(!pshrink.budget_impossible);
    EXPECT_TRUE(pshrink.enable_cold_moe);
    EXPECT_TRUE(pshrink.cold_pool_slots >= 64 && pshrink.cold_pool_slots < 128);

    auto m4_128k_fp8 = m4_64k;
    m4_128k_fp8.kv_int4 = false;
    auto m4_128k_i4 = m4_64k;
    m4_128k_i4.requested_seq = 131072;
    m4_128k_i4.kv_int4 = true;
    double kv_fp8_128k = ink::estimate_metal_kv_gib(m4_128k_fp8, 1, 131072, 0);
    double kv_i4_128k = ink::estimate_metal_kv_gib(m4_128k_i4, 1, 131072, 0);
    double kv_ratio = kv_fp8_128k / kv_i4_128k;
    EXPECT_TRUE(kv_ratio > 1.70 && kv_ratio < 1.95);
    auto p128_i4 = ink::plan_metal_memory(m4_128k_i4);
    EXPECT_TRUE(!p128_i4.budget_impossible);
    EXPECT_EQ(p128_i4.final_seq, 131072);

    ink::MetalColdExpertLru lru;
    lru.init(4);
    std::vector<int> slots;
    std::vector<std::pair<int, int>> misses;
    int32_t b1[3] = {10, 20, 30};
    lru.prepare_batch(0, b1, 3, slots, misses);
    EXPECT_EQ(misses.size(), 3u);
    EXPECT_EQ(lru.hits(), 0u);
    EXPECT_EQ(lru.misses(), 3u);

    int32_t b2[3] = {20, 30, 40};
    lru.prepare_batch(0, b2, 3, slots, misses);
    EXPECT_EQ(misses.size(), 1u);
    EXPECT_EQ(misses[0].first, 40);
    EXPECT_EQ(lru.hits(), 2u);
    EXPECT_EQ(lru.evictions(), 0u);

    int32_t b3[2] = {30, 50};
    lru.prepare_batch(0, b3, 2, slots, misses);
    EXPECT_EQ(misses.size(), 1u);
    EXPECT_EQ(misses[0].first, 50);
    EXPECT_EQ(lru.evictions(), 1u);
    EXPECT_EQ(slots[1], 0);

    ink::MetalColdExpertLru lfu;
    lfu.init(4);
    int32_t init_e[4] = {1, 2, 3, 4};
    lfu.prepare_batch(0, init_e, 4, slots, misses);
    EXPECT_EQ(misses.size(), 4u);
    for (int r = 0; r < 4; ++r) {
        int32_t hot[2] = {1, 2};
        lfu.prepare_batch(0, hot, 2, slots, misses);
        EXPECT_EQ(misses.size(), 0u);
    }
    int32_t new_e[1] = {99};
    lfu.prepare_batch(0, new_e, 1, slots, misses);
    EXPECT_EQ(misses.size(), 1u);
    EXPECT_TRUE(slots[0] == 2 || slots[0] == 3);

    lfu.populate_contiguous(5, 0, 2);
    int32_t chk_l5[2] = {0, 1};
    lfu.prepare_batch(5, chk_l5, 2, slots, misses);
    EXPECT_EQ(misses.size(), 0u);
    EXPECT_EQ(slots[0], 0);
    EXPECT_EQ(slots[1], 1);

    lfu.invalidate_slot_range(0, 2);
    lfu.prepare_batch(5, chk_l5, 2, slots, misses);
    EXPECT_EQ(misses.size(), 2u);
}

static void test_metal_ssd_prefix_cache_bf16_roundtrip() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / ("wg_metal_ssd_" + std::to_string((int)getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);

    ink::SsdPrefixCacheStore store;
    store.init(dir.string(), 0xA1B2C3D4E5F60718ULL, 1.0);
    EXPECT_TRUE(store.enabled());

    ink::SsdKvPayload p;
    p.hdr.num_blocks = 3;
    p.hdr.num_global_visits = 2;
    p.hdr.num_local_visits = 4;
    p.hdr.kv_dim = 1024;
    p.hdr.num_kv_heads = 8;
    p.hdr.hidden_size = 2304;
    p.hdr.local_cap = 1280;
    p.hdr.flags = 0u;
    p.tokens.resize(3 * ink::kKvBlockSize);
    for (size_t i = 0; i < p.tokens.size(); ++i) p.tokens[i] = 500 + static_cast<int64_t>(i);
    p.global_kv_raw.assign(2048, 0x3C);
    p.local_snap_raw.assign(4096, 0x5A);
    EXPECT_TRUE(store.save(p));

    std::vector<int64_t> query = p.tokens;
    query.push_back(9999);
    ink::SsdKvPayload loaded;
    EXPECT_TRUE(store.load_longest_match(query, loaded));
    EXPECT_EQ(loaded.hdr.flags, 0u);
    EXPECT_EQ(loaded.hdr.num_blocks, 3u);
    EXPECT_TRUE(loaded.global_kv_raw == p.global_kv_raw);
    EXPECT_TRUE(loaded.local_snap_raw == p.local_snap_raw);

    ink::SsdPrefixCacheStore wrong_fp;
    wrong_fp.init(dir.string(), 0x1111222233334444ULL, 1.0);
    ink::SsdKvPayload miss;
    EXPECT_TRUE(!wrong_fp.load_longest_match(query, miss));

    ink::SsdPrefixCacheStore i4_store;
    i4_store.init(dir.string(), 0xB2C3D4E5F6071829ULL, 1.0);
    ink::SsdKvPayload p_i4 = p;
    p_i4.hdr.flags = ink::kSsdKvFlagGlobalInt4Bms;
    p_i4.global_kv_raw.assign(1088, 0x7E);
    EXPECT_TRUE(i4_store.save(p_i4));
    ink::SsdKvPayload loaded_i4;
    EXPECT_TRUE(i4_store.load_longest_match(query, loaded_i4));
    EXPECT_EQ(loaded_i4.hdr.flags, ink::kSsdKvFlagGlobalInt4Bms);
    EXPECT_TRUE(loaded_i4.global_kv_raw == p_i4.global_kv_raw);

    fs::remove_all(dir, ec);
}

static void test_dashboard_telemetry_kv_history_and_recent_requests() {
    ink::ServerMetrics m("Inkling-2-Mini", "metal", 8, 32768, true, false);
    m.update_kv_usage(65, 100);

    for (int i = 0; i < 70; ++i) {
        m.on_enqueue();
        m.on_dequeue();
        ink::RequestSpan sp;
        sp.request_id = "req-" + std::to_string(i);
        sp.prompt_tokens = 128;
        sp.cached_tokens = 64;
        sp.completion_tokens = 41;
        sp.ttft_ms = 25.0;
        sp.total_ms = 225.0;
        sp.finish_reason = "stop";
        m.on_request_complete(sp, 10, 70, 31);
    }

    auto j = json::parse(m.format_status_json());
    EXPECT_EQ((int)j["kv_cache"]["blocks_used"].num, 65);
    EXPECT_EQ((int)j["kv_cache"]["blocks_total"].num, 100);
    EXPECT_TRUE(std::abs(j["kv_cache"]["utilization_pct"].num - 65.0) < 1e-6);
    EXPECT_TRUE(j["latency"]["live_tok_per_sec"].num >= 0.0);
    EXPECT_TRUE(j["history"].type == json::Value::Array);
    EXPECT_TRUE(!j["history"].arr.empty());
    EXPECT_TRUE(j["history"].arr[0]["ts_ms"].num > 0.0);
    EXPECT_EQ(static_cast<int64_t>(j["history"].arr[0]["ts_ms"].num) % 5000, 0);

    ink::SlotTelemetry st;
    st.slot_id = 0;
    st.req_id = 999;
    st.active = true;
    st.generated = 10;
    m.update_slot(st);
    st.generated = 25;
    m.update_slot(st);
    m.clear_slot(0);
    auto j_after_clear = json::parse(m.format_status_json());
    EXPECT_TRUE(j_after_clear["latency"]["live_tok_per_sec"].num >= 0.0);

    EXPECT_TRUE(j["recent_requests"].type == json::Value::Array);
    EXPECT_EQ((int)j["recent_requests"].arr.size(), 64);
    EXPECT_EQ(j["recent_requests"].arr[0]["req_id"].str, std::string("req-69"));
    EXPECT_EQ(j["recent_requests"].arr[63]["req_id"].str, std::string("req-6"));
    EXPECT_TRUE(std::abs(j["recent_requests"].arr[0]["decode_tps"].num - 200.0) < 1e-3);
    EXPECT_TRUE(std::abs(j["recent_requests"].arr[0]["mean_a"].num - 4.1) < 1e-6);

    std::string prom = m.format_prometheus();
    EXPECT_TRUE(prom.find("warpgrid_kv_cache_utilization_ratio 0.6500") != std::string::npos);
}

static void test_dashboard_html_shell_and_zero_cdn() {
    std::string html(ink::kDashboardHtml);
    EXPECT_TRUE(html.rfind("<!DOCTYPE html>", 0) == 0);
    EXPECT_TRUE(html.find("Inference Observability") != std::string::npos);
    EXPECT_TRUE(html.find("/status") != std::string::npos);
    EXPECT_TRUE(html.find("/metrics") != std::string::npos);
    EXPECT_TRUE(html.find("Overview") != std::string::npos);
    EXPECT_TRUE(html.find("Workers") != std::string::npos);
    EXPECT_TRUE(html.find("Routers") != std::string::npos);
    EXPECT_TRUE(html.find("Logs") != std::string::npos);
    EXPECT_TRUE(html.find("Metrics") != std::string::npos);
    EXPECT_TRUE(html.find("Settings") != std::string::npos);
    EXPECT_TRUE(html.find("role=\"region\"") != std::string::npos);
    EXPECT_TRUE(html.find("@container") != std::string::npos);
    EXPECT_TRUE(html.find("https://cdn.") == std::string::npos);
    EXPECT_TRUE(html.find("https://unpkg.") == std::string::npos);
    EXPECT_TRUE(html.find("https://fonts.googleapis.") == std::string::npos);
}

static void test_dashboard_public_endpoint_policy() {
    EXPECT_TRUE(ink::is_dashboard_public_path("GET", "/dashboard", true));
    EXPECT_TRUE(ink::is_dashboard_public_path("GET", "/", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("GET", "/dashboard", false));
    EXPECT_TRUE(!ink::is_dashboard_public_path("GET", "/", false));
    EXPECT_TRUE(!ink::is_dashboard_public_path("GET", "/status", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("GET", "/metrics", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("POST", "/v1/chat/completions", true));
    EXPECT_TRUE(ink::is_dashboard_public_path("OPTIONS", "/status", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("OPTIONS", "/status", false));
}

static void test_max_heavy_prefill_chunks_per_iter() {
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(0, 0), 1);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(4, 0), 1);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(1, 1), 1);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(1, 7), 1);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(7, 1), 4);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(5, 3), 4);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(4, 4), 2);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(2, 6), 2);
}

static void test_compute_common_prefix_pages() {
    std::vector<std::vector<int32_t>> slot_blocks(4);
    for (int p = 0; p < 12; ++p) {
        slot_blocks[0].push_back(100 + p);
        slot_blocks[1].push_back(p < 10 ? 100 + p : 200 + p);
        slot_blocks[2].push_back(p < 8 ? 100 + p : 300 + p);
        slot_blocks[3].push_back(p < 3 ? 100 + p : 400 + p);
    }
    int32_t s_one[1] = {0};
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_one, 1, 768, 128), 0);

    int32_t s_01[2] = {0, 1};
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 768, 128), 10);
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 576, 128), 7);
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 128, 128), 0);
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 320, 128), 0);

    int32_t s_012[3] = {0, 1, 2};
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_012, 3, 768, 128), 8);

    int32_t s_03[2] = {0, 3};
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_03, 2, 768, 128), 0);

    slot_blocks[1][5] = -1;
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 768, 128), 5);
}

static void test_qwen4_config_and_chatml() {
    // Verify prime finder used by PLE n-gram heads
    EXPECT_EQ(ink::Qwen4Config::find_nth_prime_after(10000000 - 1, 1), 10000019);
    EXPECT_EQ(ink::Qwen4Config::find_nth_prime_after(10000000 - 1, 2), 10000079);

    // Verify Qwen4 ChatML rendering
    json::Value req;
    req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
    req["messages"].type = json::Value::Array;
    json::Value m;
    m["role"] = json::Value{json::Value::String, false, 0, "user"};
    m["content"] = json::Value{json::Value::String, false, 0, "What is 17 * 19?"};
    req["messages"].arr.push_back(std::move(m));

    auto segs = ink::Tokenizer::render_qwen4_chat_segments(req);
    std::string rendered;
    for (const auto& s : segs) rendered += s.text;
    EXPECT_TRUE(rendered.find("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|im_start|>user\nWhat is 17 * 19?<|im_end|>\n") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|im_start|>assistant\n<think>") != std::string::npos);
}

static void test_qwen4_xml_tool_call_and_multiturn() {
    // Schema-aware XML tool call parsing
    const std::string tools_json = R"([
        {"type":"function","function":{
            "name":"grep",
            "parameters":{"type":"object","properties":{
                "pattern":{"type":"string"},
                "limit":{"type":"integer"},
                "case_sensitive":{"type":"boolean"},
                "paths":{"type":"array"}
            }}
        }}
    ])";
    json::Value tools = json::parse(tools_json);

    // "123" for pattern (type: string) MUST remain a string, while limit/case_sensitive/paths are typed
    const std::string xml =
        "\n<function=grep>\n"
        "<parameter=pattern>\n123\n</parameter>\n"
        "<parameter=limit>\n50\n</parameter>\n"
        "<parameter=case_sensitive>\ntrue\n</parameter>\n"
        "<parameter=paths>\n[\"src\",\"tests\"]\n</parameter>\n"
        "</function>\n";
    std::string fname, fargs;
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(xml, fname, fargs, &tools));
    EXPECT_EQ(fname, std::string("grep"));
    json::Value parsed = json::parse(fargs);
    EXPECT_TRUE(parsed["pattern"].is_string());
    EXPECT_EQ(parsed["pattern"].as_str(), std::string("123"));
    EXPECT_TRUE(parsed["limit"].is_number());
    EXPECT_EQ(parsed["limit"].as_int(), 50);
    EXPECT_TRUE(parsed["case_sensitive"].is_bool());
    EXPECT_TRUE(parsed["case_sensitive"].as_bool());
    EXPECT_TRUE(parsed["paths"].is_array());
    EXPECT_EQ(parsed["paths"].arr.size(), (size_t)2);

    // Multi-line bash command without schema
    const std::string bash_xml =
        "<function=bash>\n<parameter=command>\nls -la /tmp\necho done\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(bash_xml, fname, fargs));
    EXPECT_EQ(fname, std::string("bash"));
    json::Value bparsed = json::parse(fargs);
    EXPECT_EQ(bparsed["command"].as_str(), std::string("ls -la /tmp\necho done"));

    // Truncated XML tool calls (missing </function> or </parameter>) MUST be rejected
    EXPECT_TRUE(!ink::parse_qwen4_xml_tool("<function=bash>\n<parameter=command>\nrm -rf /tmp/part", fname, fargs));
    EXPECT_TRUE(!ink::parse_qwen4_xml_tool("<function=bash>\n<parameter=command>\nls\n</function>", fname, fargs));

    // Parameter value containing </function> or </parameter> must NOT truncate/drop the tool call
    const std::string fn_in_val =
        "<function=bash>\n<parameter=command>\necho '</function>' && echo '</parameter>'\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(fn_in_val, fname, fargs));
    EXPECT_EQ(fname, std::string("bash"));
    EXPECT_EQ(json::parse(fargs)["command"].as_str(), std::string("echo '</function>' && echo '</parameter>'"));

    // Date-like / range-like strings ("2026-12-04", "1-2") MUST remain strings even without schema
    const std::string date_xml =
        "<function=log>\n<parameter=date>\n2026-12-04\n</parameter>\n<parameter=range>\n1-2\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(date_xml, fname, fargs));
    json::Value dparsed = json::parse(fargs);
    EXPECT_TRUE(dparsed["date"].is_string());
    EXPECT_EQ(dparsed["date"].as_str(), std::string("2026-12-04"));
    EXPECT_TRUE(dparsed["range"].is_string());
    EXPECT_EQ(dparsed["range"].as_str(), std::string("1-2"));

    // Nullable string schema {"type":["string","null"]}, {"anyOf":[...]}, and local $ref
    const std::string nullable_tools_json = R"([
        {"type":"function","function":{
            "name":"search",
            "parameters":{
                "type":"object",
                "$defs":{"PathStr":{"type":"string"}},
                "properties":{
                    "query":{"type":["string","null"]},
                    "tag":{"type":["string","null"]},
                    "filter":{"anyOf":[{"type":"string"},{"type":"null"}]},
                    "path":{"$ref":"#/$defs/PathStr"}
                }
            }
        }}
    ])";
    json::Value nullable_tools = json::parse(nullable_tools_json);
    const std::string nullable_xml =
        "<function=search>\n<parameter=query>\n123\n</parameter>\n<parameter=tag>\nnull\n</parameter>\n<parameter=filter>\ntrue\n</parameter>\n<parameter=path>\n456\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(nullable_xml, fname, fargs, &nullable_tools));
    json::Value nparsed = json::parse(fargs);
    EXPECT_TRUE(nparsed["query"].is_string());
    EXPECT_EQ(nparsed["query"].as_str(), std::string("123"));
    EXPECT_TRUE(nparsed["tag"].is_null());
    EXPECT_TRUE(nparsed["filter"].is_string());
    EXPECT_EQ(nparsed["filter"].as_str(), std::string("true"));
    EXPECT_TRUE(nparsed["path"].is_string());
    EXPECT_EQ(nparsed["path"].as_str(), std::string("456"));

    // Whitespace-padded non-string params (" 50 ", " true ") and embedded </parameter></function> heredoc
    const std::string padded_xml =
        "<function=grep>\n<parameter=limit> 50 </parameter>\n<parameter=case_sensitive> true </parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(padded_xml, fname, fargs, &tools));
    json::Value pparsed = json::parse(fargs);
    EXPECT_EQ(pparsed["limit"].as_int(), 50);
    EXPECT_TRUE(pparsed["case_sensitive"].is_bool() && pparsed["case_sensitive"].as_bool());

    const std::string heredoc_xml =
        "<function=bash>\n<parameter=command>\ncat <<'EOF'\n</parameter>\n</function>\nEOF\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(heredoc_xml, fname, fargs));
    EXPECT_EQ(json::parse(fargs)["command"].as_str(), std::string("cat <<'EOF'\n</parameter>\n</function>\nEOF"));

    // Multi-turn ChatML rendering with assistant tool_calls + grouped tool responses
    const std::string mt_req_json = R"({
        "messages": [
            {"role": "user", "content": "Check /tmp"},
            {"role": "assistant", "content": "", "reasoning_content": "Let me run ls.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls /tmp\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt"},
            {"role": "tool", "tool_call_id": "c2", "content": "ok"}
        ]
    })";
    json::Value mt_req = json::parse(mt_req_json);
    auto segs = ink::Tokenizer::render_qwen4_chat_segments(mt_req);
    std::string rendered;
    for (const auto& s : segs) rendered += s.text;
    EXPECT_TRUE(rendered.find("<tool_call>\n<function=bash>\n<parameter=command>\nls /tmp\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|im_start|>user\n<tool_response>\na.txt\nb.txt\n</tool_response>\n<tool_response>\nok\n</tool_response>\n<|im_end|>\n") != std::string::npos);
}

static void test_utf8_stream_prefix_buffering() {
    // 2-byte (é = C3 A9), 3-byte (中 = E4 B8 AD), 4-byte (👋 = F0 9F 91 8B) split byte-by-byte
    const std::string sample = "Hello! \xF0\x9F\x91\x8B caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xE2\x86\x92 ok";
    std::string pending;
    std::string reassembled;
    for (size_t i = 0; i < sample.size(); ++i) {
        pending.push_back(sample[i]);
        std::string chunk = ink::extract_complete_utf8_prefix(pending);
        // Every emitted chunk must be valid complete UTF-8 (never ends mid-codepoint)
        if (!chunk.empty()) {
            std::string check = chunk;
            std::string check_out = ink::extract_complete_utf8_prefix(check);
            EXPECT_EQ(check_out, chunk);
            EXPECT_TRUE(check.empty());
            reassembled += chunk;
        }
    }
    EXPECT_TRUE(pending.empty());
    EXPECT_EQ(reassembled, sample);

    // Split 4-byte emoji 2+2 (exact BPE split seen in omp session)
    pending = "Hi \xF0\x9F";
    EXPECT_EQ(ink::extract_complete_utf8_prefix(pending), std::string("Hi "));
    EXPECT_EQ(pending, std::string("\xF0\x9F"));
    pending += "\x91\x8B!";
    EXPECT_EQ(ink::extract_complete_utf8_prefix(pending), std::string("\xF0\x9F\x91\x8B!"));
    EXPECT_TRUE(pending.empty());

    // Stray invalid byte must not stall forever
    pending = "\x80";
    EXPECT_EQ(ink::extract_complete_utf8_prefix(pending), std::string("\x80"));
    EXPECT_TRUE(pending.empty());
}

static void test_cpu_moe_i16_q3_q2_parity() {
    auto run_case = [&](int K, bool with_outliers) {
        const int n_grp = K / 64;
        std::vector<uint8_t> lo0(K / 4), lo1(K / 4), hi0(K / 8), hi1(K / 8);
        std::vector<uint16_t> sc0(n_grp), mn0(n_grp), sc1(n_grp), mn1(n_grp);
        uint32_t state = with_outliers ? 0x9E3779B9u : 0x12345678u;
        auto next_u32 = [&]() -> uint32_t {
            state = state * 1664525u + 1013904223u;
            return state;
        };
        auto f32_to_f16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            uint32_t sign = (u >> 16) & 0x8000u;
            int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = (u >> 13) & 0x3FFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
        };
        for (auto& b : lo0) b = static_cast<uint8_t>(next_u32() & 0xFFu);
        for (auto& b : lo1) b = static_cast<uint8_t>(next_u32() & 0xFFu);
        for (auto& b : hi0) b = static_cast<uint8_t>(next_u32() & 0xFFu);
        for (auto& b : hi1) b = static_cast<uint8_t>(next_u32() & 0xFFu);
        for (int g = 0; g < n_grp; ++g) {
            sc0[g] = f32_to_f16(0.02f + 0.005f * ((g % 4) + 1));
            mn0[g] = f32_to_f16(-0.15f + 0.03f * (g % 4));
            sc1[g] = f32_to_f16(0.015f + 0.006f * ((g % 4) + 1));
            mn1[g] = f32_to_f16(-0.12f + 0.04f * (g % 4));
        }
        std::vector<float> x(K), gsum(n_grp, 0.0f);
        for (int i = 0; i < K; ++i) {
            float v = static_cast<float>(static_cast<int32_t>(next_u32() & 0xFFFFu) - 32768) / 32768.0f;
            if (with_outliers && (i % 64) == 7) v = (i & 64) ? 50.0f : -45.0f;
            x[i] = v;
            gsum[i >> 6] += v;
        }

        std::vector<int16_t> xq(K);
        std::vector<float> xsc(n_grp);
        ink::cpu_detail::quantize_act_g64_i16(x.data(), K, xq.data(), xsc.data());

        float q3_ref0 = 0.0f, q3_ref1 = 0.0f;
        ink::cpu_detail::dot_q3_rows2(
            lo0.data(), hi0.data(), sc0.data(), mn0.data(),
            lo1.data(), hi1.data(), sc1.data(), mn1.data(),
            x.data(), gsum.data(), K, q3_ref0, q3_ref1);

        float q2_ref0 = 0.0f, q2_ref1 = 0.0f;
        ink::cpu_detail::dot_q2_rows2(
            lo0.data(), sc0.data(), mn0.data(),
            lo1.data(), sc1.data(), mn1.data(),
            x.data(), gsum.data(), K, q2_ref0, q2_ref1);

#if defined(__AVX2__)
        float q3_i16_0 = 0.0f, q3_i16_1 = 0.0f;
        ink::cpu_detail::dot_q3_rows2_i16(
            lo0.data(), hi0.data(), sc0.data(), mn0.data(),
            lo1.data(), hi1.data(), sc1.data(), mn1.data(),
            x.data(), xq.data(), xsc.data(), gsum.data(), K, q3_i16_0, q3_i16_1);
        const float tol = with_outliers ? 5e-3f : 1e-3f;
        EXPECT_TRUE(std::fabs(q3_ref0 - q3_i16_0) < tol);
        EXPECT_TRUE(std::fabs(q3_ref1 - q3_i16_1) < tol);

        float q2_i16_0 = 0.0f, q2_i16_1 = 0.0f;
        ink::cpu_detail::dot_q2_rows2_i16(
            lo0.data(), sc0.data(), mn0.data(),
            lo1.data(), sc1.data(), mn1.data(),
            x.data(), xq.data(), xsc.data(), gsum.data(), K, q2_i16_0, q2_i16_1);
        EXPECT_TRUE(std::fabs(q2_ref0 - q2_i16_0) < tol);
        EXPECT_TRUE(std::fabs(q2_ref1 - q2_i16_1) < tol);
#endif
    };
    run_case(256, false);
    run_case(2048, false);
    run_case(2048, true);

    // Verify P-core auto-detection does not produce duplicates or out-of-range IDs
    auto pcores = ink::cpu_detail::detect_physical_p_cores();
    for (size_t i = 1; i < pcores.size(); ++i) {
        EXPECT_TRUE(pcores[i] > pcores[i - 1]);
    }
}

// H1 (E1 cross-review): one extreme outlier must not wipe out the rest of its INT16 group.
static void test_cpu_moe_i16_extreme_outlier_exact() {
    auto pack_q3 = [](const std::vector<int>& codes, std::vector<uint8_t>& lo, std::vector<uint8_t>& hi) {
        lo.assign(codes.size() / 4, 0);
        hi.assign(codes.size() / 8, 0);
        for (size_t i = 0; i < codes.size(); ++i) {
            lo[i >> 2] |= static_cast<uint8_t>((codes[i] & 3) << ((i & 3) * 2));
            hi[i >> 3] |= static_cast<uint8_t>(((codes[i] >> 2) & 1) << (i & 7));
        }
    };
    auto pack_q2 = [](const std::vector<int>& codes, std::vector<uint8_t>& lo) {
        lo.assign(codes.size() / 4, 0);
        for (size_t i = 0; i < codes.size(); ++i) {
            lo[i >> 2] |= static_cast<uint8_t>((codes[i] & 3) << ((i & 3) * 2));
        }
    };
    const uint16_t kF16One = 0x3C00u;  // sc = 1
    const uint16_t kF16Zero = 0x0000u; // mn = 0

    // n_outliers extreme elements (code 0) at the head of group 0, ones (top code) elsewhere in
    // group 0; the remaining groups carry ordinary activations that must stay on the INT16 path.
    auto run = [&](int K, int n_outliers) {
        const int n_grp = K / 64;
        std::vector<float> x(K), gsum(n_grp, 0.0f);
        std::vector<int> c3(K), c2(K);
        uint32_t st = 0xC0FFEEu + static_cast<uint32_t>(K + n_outliers);
        double ref3 = 0.0, ref2 = 0.0;
        for (int i = 0; i < K; ++i) {
            st = st * 1664525u + 1013904223u;
            if (i < 64) {
                const bool outl = i < n_outliers;
                x[i] = outl ? 16777216.0f : 1.0f;
                c3[i] = outl ? 0 : 7;
                c2[i] = outl ? 0 : 3;
            } else {
                x[i] = static_cast<float>(static_cast<int32_t>((st >> 8) & 0xFFFFu) - 32768) / 32768.0f;
                c3[i] = static_cast<int>((st >> 4) & 7u);
                c2[i] = static_cast<int>((st >> 4) & 3u);
            }
            ref3 += static_cast<double>(c3[i]) * x[i];
            ref2 += static_cast<double>(c2[i]) * x[i];
        }
        for (int i = 0; i < K; ++i) gsum[i >> 6] += x[i];
        std::vector<uint8_t> lo3, hi3, lo2;
        pack_q3(c3, lo3, hi3);
        pack_q2(c2, lo2);
        std::vector<uint16_t> sc(n_grp, kF16One), mn(n_grp, kF16Zero);

        std::vector<int16_t> xq(K);
        std::vector<float> xsc(n_grp);
        ink::cpu_detail::quantize_act_g64_i16(x.data(), K, xq.data(), xsc.data());
        EXPECT_TRUE(xsc[0] < 0.0f);                                 // outlier group -> exact FP32
        for (int g = 1; g < n_grp; ++g) EXPECT_TRUE(xsc[g] > 0.0f); // normal groups stay INT16

        if (K == 64) {
            EXPECT_TRUE(std::fabs(ref3 - 7.0 * (64 - n_outliers)) < 1e-9);
            EXPECT_TRUE(std::fabs(ref2 - 3.0 * (64 - n_outliers)) < 1e-9);
        }
#if defined(__AVX2__)
        float a0 = 0.0f, a1 = 0.0f;
        ink::cpu_detail::dot_q3_rows2_i16(
            lo3.data(), hi3.data(), sc.data(), mn.data(),
            lo3.data(), hi3.data(), sc.data(), mn.data(),
            x.data(), xq.data(), xsc.data(), gsum.data(), K, a0, a1);
        EXPECT_TRUE(std::fabs(a0 - ref3) < 1e-3);
        EXPECT_TRUE(std::fabs(a1 - ref3) < 1e-3);
        float b0 = 0.0f, b1 = 0.0f;
        ink::cpu_detail::dot_q2_rows2_i16(
            lo2.data(), sc.data(), mn.data(),
            lo2.data(), sc.data(), mn.data(),
            x.data(), xq.data(), xsc.data(), gsum.data(), K, b0, b1);
        EXPECT_TRUE(std::fabs(b0 - ref2) < 1e-3);
        EXPECT_TRUE(std::fabs(b1 - ref2) < 1e-3);
#endif
    };
    run(64, 1);   // [2^24, 1 x63]: Q3 ref 441, Q2 ref 189
    run(256, 1);
    run(64, 2);   // two outliers in one group
    run(256, 8);  // up to kOutlierTop outliers per group

    // Normal (bounded, outlier-free) activations never leave the INT16 fast path.
    {
        const int K = 4096;
        std::vector<float> x(K);
        uint32_t st = 0x5EED5EEDu;
        for (auto& v : x) {
            st = st * 1664525u + 1013904223u;
            v = static_cast<float>(static_cast<int32_t>((st >> 8) & 0xFFFFu) - 32768) / 8192.0f;
        }
        std::vector<int16_t> xq(K);
        std::vector<float> xsc(K / 64);
        ink::cpu_detail::quantize_act_g64_i16(x.data(), K, xq.data(), xsc.data());
        int n_fallback = 0;
        for (float v : xsc) n_fallback += (v < 0.0f) ? 1 : 0;
        EXPECT_EQ(n_fallback, 0);
    }
    // Non-finite input is routed to the FP32 path (same NaN/inf semantics as the reference).
    {
        std::vector<float> x(64, 0.5f);
        x[3] = std::numeric_limits<float>::infinity();
        std::vector<int16_t> xq(64);
        float xsc = 0.0f;
        ink::cpu_detail::quantize_act_g64_i16(x.data(), 64, xq.data(), &xsc);
        EXPECT_TRUE(xsc < 0.0f);
    }
}

// H3 (E1 cross-review): P-core selection must not treat E-cores / SMT threads as physical P-cores
// when cpuinfo_max_freq is missing.
static void test_cpu_moe_p_core_topology_fallbacks() {
    using ink::cpu_detail::CpuTopoEntry;
    using ink::cpu_detail::select_physical_p_cores_from_topology;
    using ink::cpu_detail::parse_cpulist;

    EXPECT_TRUE((parse_cpulist("0-3,8,10-11\n") == std::vector<int>{0, 1, 2, 3, 8, 10, 11}));
    EXPECT_TRUE(parse_cpulist("").empty());
    EXPECT_TRUE(parse_cpulist("3-1").empty());

    // Hybrid box: 4 P-cores x 2 SMT (cpus 0..7, siblings i / i+4) + 4 E-cores (8..11).
    auto hybrid = [](bool freq, bool siblings, bool core_id) {
        std::vector<CpuTopoEntry> v;
        for (int c = 0; c < 12; ++c) {
            CpuTopoEntry e;
            e.cpu_id = c;
            const bool p = c < 8;
            e.core = core_id ? (p ? (c & 3) : 8 + (c - 8)) : -1;
            e.sibling_min = siblings ? (p ? (c & 3) : c) : -1;
            e.max_khz = freq ? (p ? 5000000 : 3800000) : 0;
            v.push_back(e);
        }
        return v;
    };
    const std::vector<int> p_list = {0, 1, 2, 3, 4, 5, 6, 7};

    // (a) cpuinfo_max_freq present: frequency filter + SMT dedup by thread_siblings_list.
    auto a = select_physical_p_cores_from_topology(hybrid(true, true, true), {});
    EXPECT_TRUE(a.cpus == p_list);
    EXPECT_EQ(a.num_physical, 4);

    // (b) no cpufreq: Intel hybrid cpu_core list selects P-cores, siblings dedup SMT.
    auto b = select_physical_p_cores_from_topology(hybrid(false, true, false), p_list);
    EXPECT_TRUE(b.cpus == p_list);
    EXPECT_EQ(b.num_physical, 4);

    // (b') no cpufreq, no sibling list: (package_id, core_id) dedups SMT.
    auto b2 = select_physical_p_cores_from_topology(hybrid(false, false, true), p_list);
    EXPECT_TRUE(b2.cpus == p_list);
    EXPECT_EQ(b2.num_physical, 4);

    // (c) no cpufreq, no hybrid list, siblings present: every CPU allowed, SMT still deduped.
    auto c = select_physical_p_cores_from_topology(hybrid(false, true, true), {});
    EXPECT_EQ(static_cast<int>(c.cpus.size()), 12);
    EXPECT_EQ(c.num_physical, 8);

    // (d) no metadata at all: conservative n / 2 instead of one "core" per logical thread.
    auto d = select_physical_p_cores_from_topology(hybrid(false, false, false), {});
    EXPECT_EQ(static_cast<int>(d.cpus.size()), 12);
    EXPECT_EQ(d.num_physical, 6);
    std::vector<CpuTopoEntry> one(1);
    one[0].cpu_id = 0;
    EXPECT_EQ(select_physical_p_cores_from_topology(one, {}).num_physical, 1);
    EXPECT_EQ(select_physical_p_cores_from_topology({}, {}).num_physical, 0);

    // Hybrid list that misses the allowed cpuset (pinned to E-cores) falls back to the allowed set.
    auto e = select_physical_p_cores_from_topology(hybrid(false, true, true), {20, 21});
    EXPECT_EQ(static_cast<int>(e.cpus.size()), 12);
}

int main() {
    run_test("test_rocm_arch_classification", test_rocm_arch_classification);
    run_test("test_json_roundtrip_and_escaping", test_json_roundtrip_and_escaping);
    run_test("test_config_inkling2_parse", test_config_inkling2_parse);
    run_test("test_safetensors_portable_read_into_and_errors", test_safetensors_portable_read_into_and_errors);
    run_test("test_tokenizer_render_chat_and_tools", test_tokenizer_render_chat_and_tools);
    run_test("test_tokenizer_render_chat_multiturn_tool_calls", test_tokenizer_render_chat_multiturn_tool_calls);
    run_test("test_vision_preprocess_and_multimodal_render", test_vision_preprocess_and_multimodal_render);
    run_test("test_tokenizer_bpe_roundtrip_synthetic", test_tokenizer_bpe_roundtrip_synthetic);
    run_test("test_tokenizer_encode_chat_literal_special_tokens", test_tokenizer_encode_chat_literal_special_tokens);
    run_test("test_telemetry_metrics_and_formats", test_telemetry_metrics_and_formats);
    run_test("test_telemetry_otlp_payload_and_loopback", test_telemetry_otlp_payload_and_loopback);
    run_test("test_auth_request_line_and_api_key", test_auth_request_line_and_api_key);
    run_test("test_radix_prefix_cache_cross_slot_and_eviction", test_radix_prefix_cache_cross_slot_and_eviction);
    run_test("test_clamp_max_tokens", test_clamp_max_tokens);
    run_test("test_sse_keepalive_and_disconnect", test_sse_keepalive_and_disconnect);
    run_test("test_inplace_slot_prefix_match", test_inplace_slot_prefix_match);
    run_test("test_dflash2_snapshot_resume_gate", test_dflash2_snapshot_resume_gate);
    run_test("test_batched_dflash2_policy", test_batched_dflash2_policy);
    run_test("test_tp_sharding_and_tcp_bootstrap", test_tp_sharding_and_tcp_bootstrap);
    run_test("test_multimodal_partial_prefix_cache", test_multimodal_partial_prefix_cache);
    run_test("test_high_concurrency_slot_and_snapshot_policy", test_high_concurrency_slot_and_snapshot_policy);
    run_test("test_sampling_defaults_and_explicit_greedy", test_sampling_defaults_and_explicit_greedy);
    run_test("test_dflash2_speculative_temperature_gate", test_dflash2_speculative_temperature_gate);
    run_test("test_speculative_rejection_sampling_exact_distribution", test_speculative_rejection_sampling_exact_distribution);
    run_test("test_slot_live_stream_telemetry_and_utf8_tail", test_slot_live_stream_telemetry_and_utf8_tail);
    run_test("test_ragged_prefill_batch_planner", test_ragged_prefill_batch_planner);
    run_test("test_repetition_loop_detector", test_repetition_loop_detector);
    run_test("test_multimodal_image_hashed_prefix_cache", test_multimodal_image_hashed_prefix_cache);
    run_test("test_inkling_loop_mitigations", test_inkling_loop_mitigations);
    run_test("test_block_verification_exact_enumeration_and_monte_carlo", test_block_verification_exact_enumeration_and_monte_carlo);
    run_test("test_dflash2_prose_decode_policies", test_dflash2_prose_decode_policies);
    run_test("test_keyed_gumbel_coupling_exact_distribution", test_keyed_gumbel_coupling_exact_distribution);
    run_test("test_full_vocab_block_verify_exact_enumeration", test_full_vocab_block_verify_exact_enumeration);
    run_test("test_vcap_calibrated_verify_width", test_vcap_calibrated_verify_width);
    run_test("test_bf16x_encode_decode_bit_exact", test_bf16x_encode_decode_bit_exact);
    run_test("test_chat_template_kwargs_reasoning_effort", test_chat_template_kwargs_reasoning_effort);
    run_test("test_radix_prefix_cache_longctx_tail_checkpoints", test_radix_prefix_cache_longctx_tail_checkpoints);
    run_test("test_paged_kv_block_budgeting", test_paged_kv_block_budgeting);
    run_test("test_high_concurrency_batch_verify_k", test_high_concurrency_batch_verify_k);
    run_test("test_vcap_calibrated_cost_model_and_longctx", test_vcap_calibrated_cost_model_and_longctx);
    run_test("test_high_concurrency_slots_48_and_kv_budget", test_high_concurrency_slots_48_and_kv_budget);
    run_test("test_context_length_exceeded_error_json", test_context_length_exceeded_error_json);
    run_test("test_tp_rdma_ctrl_block_layout_and_graph_gate", test_tp_rdma_ctrl_block_layout_and_graph_gate);
    run_test("test_dry_and_min_p_param_parsing_and_clamping", test_dry_and_min_p_param_parsing_and_clamping);
    run_test("test_dry_lazy_trigger_formula_and_breakers", test_dry_lazy_trigger_formula_and_breakers);
    run_test("test_dry_live_loop_patterns", test_dry_live_loop_patterns);
    run_test("test_dry_speculative_verify_and_prefix_lookahead", test_dry_speculative_verify_and_prefix_lookahead);
    run_test("test_min_p_filtering_and_baseline_bit_exactness", test_min_p_filtering_and_baseline_bit_exactness);
    run_test("test_adaptive_batch_verify_k_full_width_and_stochastic_policy", test_adaptive_batch_verify_k_full_width_and_stochastic_policy);
    run_test("test_pack_sparse_dry_block_and_overflow", test_pack_sparse_dry_block_and_overflow);
    run_test("test_safetensors_multishard_and_hardening", test_safetensors_multishard_and_hardening);
    run_test("test_ssd_prefix_cache_store_roundtrip_and_integrity", test_ssd_prefix_cache_store_roundtrip_and_integrity);
    run_test("test_ssd_cache_dir_list_parsing_and_single_dir_compat", test_ssd_cache_dir_list_parsing_and_single_dir_compat);
    run_test("test_ssd_striped_4dir_roundtrip_and_distribution", test_ssd_striped_4dir_roundtrip_and_distribution);
    run_test("test_ssd_striped_corruption_missing_and_atomic_failure", test_ssd_striped_corruption_missing_and_atomic_failure);
    run_test("test_ssd_striped_eviction_respects_total_quota", test_ssd_striped_eviction_respects_total_quota);
    run_test("test_ssd_striped_forged_header_never_allocates_declared_size", test_ssd_striped_forged_header_never_allocates_declared_size);
    run_test("test_ssd_striped_concurrent_same_key_saves_serialize", test_ssd_striped_concurrent_same_key_saves_serialize);
    run_test("test_ssd_eviction_is_lru_not_fifo", test_ssd_eviction_is_lru_not_fifo);
    run_test("test_ssd_striped_failed_overwrite_leaves_no_stale_stripes", test_ssd_striped_failed_overwrite_leaves_no_stale_stripes);
    run_test("test_metal_smallbox_memory_planner_and_lru", test_metal_smallbox_memory_planner_and_lru);
    run_test("test_metal_ssd_prefix_cache_bf16_roundtrip", test_metal_ssd_prefix_cache_bf16_roundtrip);
    run_test("test_dashboard_telemetry_kv_history_and_recent_requests", test_dashboard_telemetry_kv_history_and_recent_requests);
    run_test("test_dashboard_html_shell_and_zero_cdn", test_dashboard_html_shell_and_zero_cdn);
    run_test("test_dashboard_public_endpoint_policy", test_dashboard_public_endpoint_policy);
    run_test("test_max_heavy_prefill_chunks_per_iter", test_max_heavy_prefill_chunks_per_iter);
    run_test("test_compute_common_prefix_pages", test_compute_common_prefix_pages);
    run_test("test_qwen4_config_and_chatml", test_qwen4_config_and_chatml);
    run_test("test_qwen4_xml_tool_call_and_multiturn", test_qwen4_xml_tool_call_and_multiturn);
    run_test("test_utf8_stream_prefix_buffering", test_utf8_stream_prefix_buffering);
    run_test("test_cpu_moe_i16_q3_q2_parity", test_cpu_moe_i16_q3_q2_parity);
    run_test("test_cpu_moe_i16_extreme_outlier_exact", test_cpu_moe_i16_extreme_outlier_exact);
    run_test("test_cpu_moe_p_core_topology_fallbacks", test_cpu_moe_p_core_topology_fallbacks);
    printf("Host tests: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
