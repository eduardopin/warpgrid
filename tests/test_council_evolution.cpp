// Council Evolution Integration, Dogfooding & Microbenchmark Suite
// Covers all 5 fronts implemented on upstream/main:
//   Frente 1: Anthropic /v1/messages (sync + native SSE + tools + thinking),
//             OpenAI /v1/completions (sync + stream + FIM + echo),
//             /tokenize, /detokenize, /props,
//             frequency/presence/repetition_penalty, logit_bias, logprobs/top_logprobs,
//             stream_options.include_usage.
//   Frente 2: SpecCostGovernor (tok/ms regression bypass + probe),
//             HiCache async SSD prefix hydration & partial RAM->SSD extension (64->128),
//             scheduler anti-starvation aging.
//   Frente 3: DeviceRouteProfile multi-arch dispatch (Ampere/Ada/Hopper/Blackwell/ROCm/Metal).
//   Frente 4: CPU MoE AVX-VNNI bit-exact parity + Q3PairGroup64 L2 repack microbenchmark,
//             PeerGpuExpertBank heterogeneous multi-GPU routing & LFU-LRU eviction.
//   Frente 5: Zero-dep Jinja2 chat_template renderer + Warpfile/JSON ModelManifest.
#include "anthropic_compat.hpp"
#include "cpu_moe.hpp"
#include "deepseek_server.hpp"
#include "http_server_common.hpp"
#include "jinja_template.hpp"
#include "model_manifest.hpp"
#include "peer_gpu_pool.hpp"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "sampling.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace ink;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
        return; \
    } \
} while (0)

// ---- Minimal synthetic Tokenizer + MockModel for live loopback HTTP dogfooding ----

static Tokenizer make_synthetic_tokenizer() {
    Tokenizer tok;
    std::vector<std::string> vocab(128);
    for (int i = 0; i < 128; ++i) {
        if (i >= 32 && i < 127) vocab[i] = std::string(1, static_cast<char>(i));
        else if (i == 10) vocab[i] = "\n";
        else if (i == 1) vocab[i] = "<|bos|>";
        else if (i == 2) vocab[i] = "<|endoftext|>";
        else if (i == 3) vocab[i] = "<|im_end|>";
        else if (i == 4) vocab[i] = "<|im_start|>";
        else vocab[i] = "<t" + std::to_string(i) + ">";
    }
    tok.load_from_vocab(vocab, nullptr, {}, true);
    tok.bos_id = 1;
    tok.eos_id = 2;
    tok.end_message_id = 3;
    tok.set_chat_template(Tokenizer::ChatTemplate::ChatML);
    return tok;
}

struct MockCfg {
    int unpadded_vocab_size = 128;
    float final_logit_softcapping = 0.0f;
    int sliding_window_size = 0;
    int rel_extent = 0;
};

struct MockModel {
    MockCfg cfg;
    int max_slots = 4;
    int max_seq_len = 2048;
    int max_batch_tokens = 1024;
    int num_kv_blocks = 128;
    int num_snapshots = 8;
    int draft_k = 0;
    int tp_size = 1;
    std::string dflash2_dir;

    // Configurable outputs for deterministic dogfooding
    std::vector<int32_t> scripted_tokens; // ASCII token IDs emitted sequentially
    std::vector<int> slot_gen_step = std::vector<int>(8, 0);
    bool mock_ssd_enabled = false;
    int mock_ssd_hit_tokens = 0;
    std::atomic<int> ssd_import_calls{0};

    std::string backend_name() const { return "mock-cpu"; }
    bool has_vision() const { return false; }
    int max_dspark_slots() const { return 0; }
    int dspark_swa_window() const { return 0; }
    bool ssd_cache_enabled() const { return mock_ssd_enabled; }
    bool snapshots_include_dspark() const { return false; }

    void set_common_prefix_pages(int) {}
    void set_slot_block_table(int, const int32_t*, int) {}
    void reset_cache(int slot) { if (slot >= 0 && slot < (int)slot_gen_step.size()) slot_gen_step[slot] = 0; }
    void save_boundary_snapshot(int, int32_t) {}
    bool restore_boundary_snapshot(int slot, int32_t) { reset_cache(slot); return true; }
    void commit_dspark_context(int, int, int = 0, int = 0) {}

    bool import_prefix_from_ssd(const std::vector<int64_t>& keys,
                                RadixPrefixCache& cache,
                                PrefixMatch& out_match) {
        ssd_import_calls.fetch_add(1, std::memory_order_relaxed);
        if (!mock_ssd_enabled || mock_ssd_hit_tokens <= 0) return false;
        int want = std::min(mock_ssd_hit_tokens, (int)keys.size() - 1);
        int n_blocks = want / kKvBlockSize;
        if (n_blocks <= 0) return false;
        out_match.phys_blocks.clear();
        for (int b = 0; b < n_blocks; ++b) {
            int32_t blk = cache.alloc_block();
            if (blk < 0) return false;
            out_match.phys_blocks.push_back(blk);
        }
        out_match.hit_tokens = n_blocks * kKvBlockSize;
        out_match.snap_id = cache.alloc_snapshot();
        return true;
    }

    bool export_prefix_to_ssd(int, const std::vector<int64_t>&, int, const std::vector<int32_t>&, int32_t) {
        return mock_ssd_enabled;
    }

    void fill_logits_for_slot(int slot, float* out, bool is_prefill = false) {
        for (int i = 0; i < cfg.unpadded_vocab_size; ++i) out[i] = -2.0f;
        int step = 0;
        if (is_prefill) {
            // Multiple prefill chunks (e.g. prefix checkpoints) may invoke forward_* before decode;
            // keep prefill pinned at scripted_tokens[0] and advance from index 1 during decode.
            step = 0;
            if (slot >= 0 && slot < (int)slot_gen_step.size()) slot_gen_step[slot] = 1;
        } else {
            step = (slot >= 0 && slot < (int)slot_gen_step.size()) ? slot_gen_step[slot]++ : 0;
        }
        int32_t tok = (step < (int)scripted_tokens.size()) ? scripted_tokens[step] : 3; // im_end stop
        out[tok] = 6.0f;
        // Runner-up tokens for meaningful top_logprobs & penalty tests
        out[(tok == 'A') ? static_cast<int>('B') : static_cast<int>('A')] = 4.5f;
        out[(tok == 'C') ? static_cast<int>('D') : static_cast<int>('C')] = 3.0f;
    }

    void prepare_slot_vision(int, const std::vector<PreprocessedImage>&, const std::vector<int32_t>&, int32_t) {}
    void clear_slot_vision(int) {}
    bool supports_ragged_prefill() const { return false; }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    template <typename... Args> SpecVerifyResult forward_verify_sampled(Args&&...) { return {}; }
    template <typename... Args> void rollback_conv_states(Args&&...) {}
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    template <typename... Args> void forward_batch_verify_sampled(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    template <typename... Args> void commit_dspark_context_batch(Args&&...) {}

    void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int slot) {
        logits.assign(cfg.unpadded_vocab_size, 0.0f);
        fill_logits_for_slot(slot, logits.data(), true);
    }

    int32_t forward_and_greedy(const int32_t*, int, int, int slot) {
        std::vector<float> logits(cfg.unpadded_vocab_size);
        fill_logits_for_slot(slot, logits.data(), true);
        return argmax_token(logits.data(), cfg.unpadded_vocab_size);
    }

    void forward_batch_decode_logits(const int32_t*, const int32_t* slots, const int32_t*, int B, std::vector<float>& out) {
        out.assign((size_t)B * cfg.unpadded_vocab_size, 0.0f);
        for (int b = 0; b < B; ++b) {
            fill_logits_for_slot(slots[b], out.data() + (size_t)b * cfg.unpadded_vocab_size);
        }
    }

    void forward_batch_decode_greedy(const int32_t*, const int32_t* slots, const int32_t*, int B, int32_t* out) {
        std::vector<float> logits(cfg.unpadded_vocab_size);
        for (int b = 0; b < B; ++b) {
            fill_logits_for_slot(slots[b], logits.data());
            out[b] = argmax_token(logits.data(), cfg.unpadded_vocab_size);
        }
    }

    void draft_tokens(int32_t, int, int, int32_t*, int = 0, const DFlash2SelectParams* = nullptr, DraftTokenDist* = nullptr) {}
    void forward_verify_greedy(const int32_t*, int, int, int32_t*, int = 0) {}
    void forward_verify_logits(const int32_t*, int, int, std::vector<float>&, int = 0) {}
    void forward_batch_verify_greedy(const int32_t*, const int32_t*, const int32_t*, int, int, int32_t*) {}
    void forward_batch_verify_logits(const int32_t*, const int32_t*, const int32_t*, int, int, std::vector<float>&) {}
};

// Minimal TCP HTTP client for live server dogfooding
static std::string http_request(int port, const std::string& method, const std::string& path,
                                const std::string& body = "", const std::string& extra_hdrs = "") {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    for (int attempt = 0; attempt < 40; ++attempt) {
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
        if (attempt == 39) { ::close(fd); return ""; }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << extra_hdrs
        << "Connection: close\r\n\r\n"
        << body;
    std::string s = req.str();
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, 0);
        if (n <= 0) break;
        sent += (size_t)n;
    }
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, (size_t)n);
    }
    ::close(fd);
    return resp;
}

static std::string http_body(const std::string& raw) {
    size_t p = raw.find("\r\n\r\n");
    return (p == std::string::npos) ? "" : raw.substr(p + 4);
}

static int pick_free_port() {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    socklen_t len = sizeof(addr);
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
    int port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

// ---- Test 1: Frente 1 — Anthropic /v1/messages + /v1/completions + /tokenize + /props + OpenAI Parity ----
static void test_frente1_live_http_dogfooding() {
    MockModel model;
    model.scripted_tokens = {'H', 'e', 'l', 'l', 'o', '!', 3};
    Tokenizer tok = make_synthetic_tokenizer();
    int port = pick_free_port();

    OpenAIServer<MockModel> srv(model, tok, "warpgrid-dogfood", port,
                                "", "secret-key", 0.0f, 1.0f, false, true);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct SrvGuard {
        OpenAIServer<MockModel>& s;
        std::thread& t;
        ~SrvGuard() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const std::string auth_anthropic = "x-api-key: secret-key\r\n";
    const std::string auth_bearer = "Authorization: Bearer secret-key\r\n";

    // 1a. GET /props
    {
        std::string raw = http_request(port, "GET", "/props", "", auth_bearer);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["model"].as_str() == "warpgrid-dogfood");
        CHECK(j["capabilities"]["anthropic_messages"].as_bool(false) == true);
        CHECK(j["capabilities"]["partial_ssd_prefix_extension"].as_bool(false) == true);
    }

    // 1b. POST /tokenize & POST /detokenize roundtrip
    {
        std::string raw_t = http_request(port, "POST", "/tokenize", "{\"content\":\"WarpGrid!\"}", auth_bearer);
        CHECK(raw_t.find("HTTP/1.1 200 OK") != std::string::npos);
        auto jt = json::parse(http_body(raw_t));
        CHECK(jt["count"].as_int(0) == 9);

        std::string detok_body = "{\"tokens\":" + json::dump(jt["tokens"]) + "}";
        std::string raw_d = http_request(port, "POST", "/detokenize", detok_body, auth_bearer);
        CHECK(raw_d.find("HTTP/1.1 200 OK") != std::string::npos);
        auto jd = json::parse(http_body(raw_d));
        CHECK(jd["content"].as_str() == "WarpGrid!");

        // Cycle 2: /detokenize rejects non-integer and out-of-range token IDs with 400
        std::string raw_bad_f = http_request(port, "POST", "/detokenize", "{\"tokens\":[1.5]}", auth_bearer);
        CHECK(raw_bad_f.find("HTTP/1.1 400") != std::string::npos);
        std::string raw_bad_oob = http_request(port, "POST", "/detokenize", "{\"tokens\":[99999]}", auth_bearer);
        CHECK(raw_bad_oob.find("HTTP/1.1 400") != std::string::npos);
    }

    // 1c. POST /v1/messages (Anthropic non-streaming with system blocks, tools, x-api-key)
    {
        std::string body = R"({
            "model": "warpgrid-dogfood",
            "max_tokens": 32,
            "system": [{"type": "text", "text": "You are terse."}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            "tools": [{"name": "get_weather", "description": "Weather", "input_schema": {"type": "object"}}]
        })";
        std::string raw = http_request(port, "POST", "/v1/messages", body, auth_anthropic);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["type"].as_str() == "message");
        CHECK(j["role"].as_str() == "assistant");
        CHECK(j["stop_reason"].as_str() == "end_turn");
        CHECK(j["content"].is_array() && !j["content"].arr.empty());
        CHECK(j["content"].arr[0]["type"].as_str() == "text");
        CHECK(j["content"].arr[0]["text"].as_str() == "Hello!");
        CHECK(j["usage"]["output_tokens"].as_int(0) >= 6);
        CHECK(j["usage"]["cache_read_input_tokens"].as_int(-1) == 0);
    }

    // 1c2. POST /v1/messages with stop_sequences -> stop_reason=="stop_sequence" & exact stop_sequence!
    {
        std::string body = R"({
            "model": "warpgrid-dogfood",
            "max_tokens": 32,
            "stop_sequences": ["llo"],
            "messages": [{"role": "user", "content": "stop test"}]
        })";
        std::string raw = http_request(port, "POST", "/v1/messages", body, auth_anthropic);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["content"].arr[0]["text"].as_str() == "He");
        CHECK(j["stop_reason"].as_str() == "stop_sequence");
        CHECK(j["stop_sequence"].as_str() == "llo");
    }

    // 1d. POST /v1/messages (Anthropic native SSE streaming!)
    {
        std::string body = R"({
            "model": "warpgrid-dogfood",
            "max_tokens": 32,
            "stream": true,
            "messages": [{"role": "user", "content": "Stream hi"}]
        })";
        std::string raw = http_request(port, "POST", "/v1/messages", body, auth_anthropic);
        CHECK(raw.find("text/event-stream") != std::string::npos);
        CHECK(raw.find("event: message_start") != std::string::npos);
        CHECK(raw.find("event: content_block_start") != std::string::npos);
        CHECK(raw.find("event: content_block_delta") != std::string::npos);
        CHECK(raw.find("\"type\":\"text_delta\"") != std::string::npos);
        CHECK(raw.find("event: content_block_stop") != std::string::npos);
        CHECK(raw.find("event: message_delta") != std::string::npos);
        CHECK(raw.find("event: message_stop") != std::string::npos);
    }

    // 1e. POST /v1/completions (sync + echo + FIM suffix + stop + stream)
    {
        std::string body = R"({"model":"warpgrid-dogfood","prompt":"def f(): ","suffix":"return 0","echo":true,"max_tokens":16})";
        std::string raw = http_request(port, "POST", "/v1/completions", body, auth_bearer);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["object"].as_str() == "text_completion");
        CHECK(j["choices"].arr[0]["text"].as_str() == "def f(): Hello!");

        std::string sbody = R"({"model":"warpgrid-dogfood","prompt":"hi","stream":true,"max_tokens":16,"stream_options":{"include_usage":false}})";
        std::string sraw = http_request(port, "POST", "/v1/completions", sbody, auth_bearer);
        CHECK(sraw.find("data: [DONE]") != std::string::npos);
        CHECK(sraw.find("\"usage\"") == std::string::npos);

        // Cycle 2: /v1/completions explicitly rejects multi-prompt array & n > 1 with HTTP 400
        std::string bad_multi = http_request(port, "POST", "/v1/completions", R"({"prompt":["a","b"],"max_tokens":4})", auth_bearer);
        CHECK(bad_multi.find("HTTP/1.1 400") != std::string::npos);
        std::string bad_n = http_request(port, "POST", "/v1/completions", R"({"prompt":"a","n":2,"max_tokens":4})", auth_bearer);
        CHECK(bad_n.find("HTTP/1.1 400") != std::string::npos);
    }

    // 1f. OpenAI /v1/chat/completions with logit_bias, frequency_penalty & logprobs/top_logprobs!
    {
        // Bias token 'Z' (ASCII 90) by +20.0 -> forces 'Z' over scripted 'H' (logit 6.0)!
        // With frequency_penalty=2.0 and max_tokens=2, first token is 'Z' (logit 18),
        // and we verify logprobs + top_logprobs array is returned with valid finite logprobs <= 0.
        std::string body = R"({
            "model": "warpgrid-dogfood",
            "messages": [{"role": "user", "content": "bias test"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "logit_bias": {"90": 20.0},
            "frequency_penalty": 0.5,
            "logprobs": true,
            "top_logprobs": 3
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth_bearer);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["choices"].arr[0]["message"]["content"].as_str() == "ZZ");
        CHECK(j["choices"].arr[0].contains("logprobs"));
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        CHECK(lpc.is_array() && lpc.arr.size() == 2);
        CHECK(lpc.arr[0]["token"].as_str() == "Z");
        CHECK(lpc.arr[0]["logprob"].as_double(1.0) <= 0.0);
        CHECK(lpc.arr[0]["top_logprobs"].arr.size() == 3);
    }

    // 1f2. Cycle 3 (H6): logprobs with stop sequence excludes buffered/matched stop tokens!
    {
        std::string body = R"({
            "model": "warpgrid-dogfood",
            "messages": [{"role": "user", "content": "stop logprob test"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stop": ["llo"],
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth_bearer);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["choices"].arr[0]["message"]["content"].as_str() == "He");
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        CHECK(lpc.is_array() && lpc.arr.size() == 2);
        CHECK(lpc.arr[0]["token"].as_str() == "H");
        CHECK(lpc.arr[1]["token"].as_str() == "e");
    }

    // 1g. stream_options.include_usage = false omits usage in final SSE chunk
    {
        std::string body = R"({
            "model": "warpgrid-dogfood",
            "messages": [{"role": "user", "content": "no usage"}],
            "stream": true,
            "stream_options": {"include_usage": false},
            "max_tokens": 4
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth_bearer);
        CHECK(raw.find("data: [DONE]") != std::string::npos);
        CHECK(raw.find("\"usage\"") == std::string::npos);
    }

    // 1h. Cycle 3: Anthropic /v1/messages session-loop stop emits native Anthropic JSON & SSE (never OpenAI)
    // (loop_stop_ defaults to true with loop_tool_threshold_ = 3)
    {
        const std::string loop_msgs = R"([
            {"role":"user","content":"start"},
            {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"read","input":{"p":"a"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"same"}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"t2","name":"read","input":{"p":"a"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t2","content":"same"}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"t3","name":"read","input":{"p":"a"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t3","content":"same"}]}
        ])";
        std::string body_sync = std::string(R"({"model":"warpgrid-dogfood","max_tokens":32,"messages":)") + loop_msgs + "}";
        std::string raw_sync = http_request(port, "POST", "/v1/messages", body_sync, auth_anthropic);
        CHECK(raw_sync.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(raw_sync.find("X-WarpGrid-Loop-Detected:") != std::string::npos);
        auto js = json::parse(http_body(raw_sync));
        CHECK(js["type"].as_str() == "message");
        CHECK(js["role"].as_str() == "assistant");
        CHECK(!js.contains("choices"));

        std::string body_sse = std::string(R"({"model":"warpgrid-dogfood","max_tokens":32,"stream":true,"messages":)") + loop_msgs + "}";
        std::string raw_sse = http_request(port, "POST", "/v1/messages", body_sse, auth_anthropic);
        CHECK(raw_sse.find("event: message_start") != std::string::npos);
        CHECK(raw_sse.find("event: content_block_delta") != std::string::npos);
        CHECK(raw_sse.find("event: message_stop") != std::string::npos);
        CHECK(raw_sse.find("[DONE]") == std::string::npos);
        CHECK(raw_sse.find("chat.completion") == std::string::npos);
    }

    srv.request_stop();
    th.join();
    printf("[PASS] test_frente1_live_http_dogfooding\n");
    ++g_passed;
}

// ---- Test 2: Frente 2 — SpecCostGovernor + Partial RAM->SSD Prefix Extension ----
static void test_frente2_spec_governor_and_hicache_partial_ssd() {
    // 2a. SpecCostGovernor detects regression (like --fast-fp8 prose: 84.3 vs 94.4 tok/s) and bypasses!
    SpecCostGovernor gov;
    gov.probe_interval = 4;
    // Simulate fast-FP8 prose: spec emits 1.2 tok in 14ms (0.085 tok/ms), baseline emits 1 tok in 10ms (0.100 tok/ms)
    CHECK(gov.recommend_k(7) == 7);
    gov.observe_spec(1, 14.0);
    gov.observe_spec(1, 14.0);
    // Cold calibration triggers baseline probe
    CHECK(gov.recommend_k(7) == 0);
    gov.observe_baseline(10.0);
    CHECK(gov.recommend_k(7) == 0);
    gov.observe_baseline(10.0);
    // Third spec sample confirms spec (0.071 tok/ms) < baseline (0.100 tok/ms) -> bypasses!
    gov.observe_spec(1, 14.0);
    CHECK(gov.bypassed == true);
    CHECK(gov.recommend_k(7) == 0);
    // After probe_interval baseline steps, governor un-bypasses to probe if workload shifted (e.g. code!)
    for (int i = 0; i < 4; ++i) gov.observe_baseline(10.0);
    CHECK(gov.bypassed == false);
    CHECK(gov.recommend_k(7) > 0);
    // Now workload shifts to code: spec emits 5 tokens in 15ms (0.333 tok/ms >> 0.100 tok/ms) -> stays active!
    for (int i = 0; i < 6; ++i) gov.observe_spec(5, 15.0);
    CHECK(gov.bypassed == false);
    CHECK(gov.recommend_k(7) == 7);

    // 2b. Live HTTP partial RAM->SSD prefix extension (Req 1 populates 64 tok in RAM;
    //     Req 2 hits 64 tok in RAM AND extends to 128 tok from SSD!)
    MockModel model;
    model.scripted_tokens = {'O', 'K', 3};
    model.mock_ssd_enabled = true;
    model.mock_ssd_hit_tokens = 0; // Req 1 runs with SSD miss so it publishes 64-tok RAM prefix
    Tokenizer tok = make_synthetic_tokenizer();
    int port = pick_free_port();

    OpenAIServer<MockModel> srv(model, tok, "warpgrid-hicache", port, "", "", 0.0f, 1.0f, false, false);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct SrvGuard2 {
        OpenAIServer<MockModel>& s;
        std::thread& t;
        ~SrvGuard2() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard2{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    // Req 1: 80-char prefix -> publishes 64-token RAM prefix checkpoint
    std::string shared_prefix(80, 'x');
    {
        std::string body1 = std::string("{\"model\":\"warpgrid-hicache\",\"messages\":[{\"role\":\"user\",\"content\":") +
                            json::escape_str(shared_prefix) + "}],\"max_tokens\":4}";
        std::string raw1 = http_request(port, "POST", "/v1/chat/completions", body1);
        CHECK(raw1.find("HTTP/1.1 200 OK") != std::string::npos);
    }
    // Now enable SSD holding 128 tokens for Req 2 (160-char prompt sharing the 80-char prefix):
    // RAM hits 64 tokens, then partial RAM->SSD extension upgrades cached_tokens from 64 -> 128!
    model.mock_ssd_hit_tokens = 128;
    std::string long_prompt = shared_prefix + std::string(80, 'y');
    std::string body = std::string("{\"model\":\"warpgrid-hicache\",\"messages\":[{\"role\":\"user\",\"content\":") +
                       json::escape_str(long_prompt) + "}],\"max_tokens\":4}";
    std::string raw = http_request(port, "POST", "/v1/chat/completions", body);
    CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
    auto j = json::parse(http_body(raw));
    CHECK(j["usage"]["prompt_tokens_details"]["cached_tokens"].as_int(0) == 128);
    CHECK(model.ssd_import_calls.load() >= 2);

    srv.request_stop();
    th.join();
    printf("[PASS] test_frente2_spec_governor_and_hicache_partial_ssd\n");
    ++g_passed;
}

// ---- Test 3: Frente 3 — Multi-Arch Device Route Profiles ----
static void test_frente3_device_route_profiles() {
    auto r_ada_small = resolve_cuda_route_profile(8, 9, 6.0);
    CHECK(r_ada_small.route_name == "ada-smallbox-hybrid");
    CHECK(r_ada_small.supports_fp8_tc == true);
    CHECK(r_ada_small.supports_nvfp4_tc == false);
    CHECK(r_ada_small.preferred_kv_format == "int4_bms");

    auto r_hopper = resolve_cuda_route_profile(9, 0, 80.0);
    CHECK(r_hopper.route_name == "hopper-fp8-wgmma");
    CHECK(r_hopper.supports_fp8_tc == true);
    CHECK(r_hopper.supports_nvfp4_tc == false);
    CHECK(r_hopper.recommended_chunk == 4096);

    auto r_gb10 = resolve_cuda_route_profile(12, 1, 121.0);
    CHECK(r_gb10.route_name == "blackwell-gb10-unified");
    CHECK(r_gb10.supports_nvfp4_tc == true);

    auto r_mi350 = resolve_rocm_route_profile("gfx950");
    CHECK(r_mi350.route_name == "cdna4-fp8-mfma");
    CHECK(r_mi350.supports_nvfp4_tc == true);

    auto r_m4_mini = resolve_metal_route_profile(4, 16.0);
    CHECK(r_m4_mini.route_name == "metal4-smallbox");
    CHECK(r_m4_mini.preferred_kv_format == "int4_bms");

    printf("[PASS] test_frente3_device_route_profiles\n");
    ++g_passed;
}

// ---- Test 4: Frente 4 — CPU MoE AVX-VNNI + Q3PairGroup64 Repack Parity & Live Benchmark + Peer-GPU Bank ----
static void test_frente4_cpu_moe_vnni_repack_and_peer_gpu() {
    printf("[INFO] cpu_moe_active_isa_name = %s\n", cpu_detail::cpu_moe_active_isa_name());
#if defined(__AVX2__)
    const int K = 2048;
    const int n_grp = K / 64;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> x(K);
    for (int i = 0; i < K; ++i) x[i] = dist(rng);
    std::vector<int16_t> xq(K);
    std::vector<float> x_sc64(n_grp), x_grp_sum(n_grp);
    cpu_detail::quantize_act_g64_i16(x.data(), K, xq.data(), x_sc64.data());
    for (int g = 0; g < n_grp; ++g) {
        float s = 0.0f;
        for (int i = 0; i < 64; ++i) s += x[g * 64 + i];
        x_grp_sum[g] = s;
    }

    // Build 1024 rows (= 512 pairs) of Q3_G64 weights
    const int N_PAIRS = 512;
    std::vector<uint8_t> lo(N_PAIRS * 2 * (K / 4));
    std::vector<uint8_t> hi(N_PAIRS * 2 * (K / 8));
    std::vector<uint16_t> sc(N_PAIRS * 2 * n_grp);
    std::vector<uint16_t> mn(N_PAIRS * 2 * n_grp);
    for (auto& b : lo) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto& b : hi) b = static_cast<uint8_t>(rng() & 0xFF);
    for (size_t i = 0; i < sc.size(); ++i) {
        sc[i] = 0x3800; // FP16 0.5
        mn[i] = 0xB400; // FP16 -0.25
    }

    std::vector<cpu_detail::Q3PairGroup64> repacked((size_t)N_PAIRS * n_grp);
    for (int p = 0; p < N_PAIRS; ++p) {
        int r0 = 2 * p, r1 = 2 * p + 1;
        cpu_detail::repack_q3_rows2(
            lo.data() + (size_t)r0 * (K / 4), hi.data() + (size_t)r0 * (K / 8),
            sc.data() + (size_t)r0 * n_grp, mn.data() + (size_t)r0 * n_grp,
            lo.data() + (size_t)r1 * (K / 4), hi.data() + (size_t)r1 * (K / 8),
            sc.data() + (size_t)r1 * n_grp, mn.data() + (size_t)r1 * n_grp,
            K, repacked.data() + (size_t)p * n_grp);
    }

    // Parity check: unpacked vs repacked must match to < 1e-4
    for (int p = 0; p < 16; ++p) {
        int r0 = 2 * p, r1 = 2 * p + 1;
        float u0 = 0, u1 = 0, rp0 = 0, rp1 = 0;
        cpu_detail::dot_q3_rows2_i16(
            lo.data() + (size_t)r0 * (K / 4), hi.data() + (size_t)r0 * (K / 8),
            sc.data() + (size_t)r0 * n_grp, mn.data() + (size_t)r0 * n_grp,
            lo.data() + (size_t)r1 * (K / 4), hi.data() + (size_t)r1 * (K / 8),
            sc.data() + (size_t)r1 * n_grp, mn.data() + (size_t)r1 * n_grp,
            x.data(), xq.data(), x_sc64.data(), x_grp_sum.data(), K, u0, u1);
        cpu_detail::dot_q3_repacked_rows2_i16(
            repacked.data() + (size_t)p * n_grp,
            x.data(), xq.data(), x_sc64.data(), x_grp_sum.data(), K, rp0, rp1);
        CHECK(std::fabs(u0 - rp0) < 1e-4f);
        CHECK(std::fabs(u1 - rp1) < 1e-4f);
    }

    // Live microbenchmark on this CPU!
    const int ITERS = 400;
    volatile float sink = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        float acc = 0.0f;
        for (int p = 0; p < N_PAIRS; ++p) {
            int r0 = 2 * p, r1 = 2 * p + 1;
            float o0, o1;
            cpu_detail::dot_q3_rows2_i16(
                lo.data() + (size_t)r0 * (K / 4), hi.data() + (size_t)r0 * (K / 8),
                sc.data() + (size_t)r0 * n_grp, mn.data() + (size_t)r0 * n_grp,
                lo.data() + (size_t)r1 * (K / 4), hi.data() + (size_t)r1 * (K / 8),
                sc.data() + (size_t)r1 * n_grp, mn.data() + (size_t)r1 * n_grp,
                x.data(), xq.data(), x_sc64.data(), x_grp_sum.data(), K, o0, o1);
            acc += o0 + o1;
        }
        sink = acc;
    }
    double ms_unpacked = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        float acc = 0.0f;
        for (int p = 0; p < N_PAIRS; ++p) {
            float o0, o1;
            cpu_detail::dot_q3_repacked_rows2_i16(
                repacked.data() + (size_t)p * n_grp,
                x.data(), xq.data(), x_sc64.data(), x_grp_sum.data(), K, o0, o1);
            acc += o0 + o1;
        }
        sink = acc;
    }
    double ms_repacked = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    (void)sink;
    printf("[BENCH] CPU Q3_G64 1024x2048 (%s, %d iters): unpacked=%.2f ms, repacked_64B=%.2f ms (%.2fx)\n",
           cpu_detail::cpu_moe_active_isa_name(), ITERS, ms_unpacked, ms_repacked, ms_unpacked / std::max(0.001, ms_repacked));

    // Cycle 2: Live CpuMoeExecutor end-to-end parity between unpacked Q3_G64 and repacked Q3PairGroup64!
    {
        const int eD = 128, eI = 64, eGD = eD / 64, eGI = eI / 64;
        std::vector<uint8_t> w13_lo((size_t)(2 * eI) * (eD / 4), 0x55);
        std::vector<uint8_t> w13_hi((size_t)(2 * eI) * (eD / 8), 0xAA);
        std::vector<uint16_t> w13_sc((size_t)(2 * eI) * eGD, 0x3800);
        std::vector<uint16_t> w13_mn((size_t)(2 * eI) * eGD, 0xB400);
        std::vector<uint8_t> w2_lo((size_t)eD * (eI / 4), 0x33);
        std::vector<uint8_t> w2_hi((size_t)eD * (eI / 8), 0xCC);
        std::vector<uint16_t> w2_sc((size_t)eD * eGI, 0x3800);
        std::vector<uint16_t> w2_mn((size_t)eD * eGI, 0xB400);

        std::vector<cpu_detail::Q3PairGroup64> w13_rp((size_t)eI * eGD);
        for (int j = 0; j < eI; ++j) {
            int rg = 2 * j, ru = rg + 1;
            cpu_detail::repack_q3_rows2(
                w13_lo.data() + rg * (eD / 4), w13_hi.data() + rg * (eD / 8), w13_sc.data() + rg * eGD, w13_mn.data() + rg * eGD,
                w13_lo.data() + ru * (eD / 4), w13_hi.data() + ru * (eD / 8), w13_sc.data() + ru * eGD, w13_mn.data() + ru * eGD,
                eD, w13_rp.data() + (size_t)j * eGD);
        }
        std::vector<cpu_detail::Q3PairGroup64> w2_rp((size_t)(eD / 2) * eGI);
        for (int p = 0; p < eD / 2; ++p) {
            int r0 = 2 * p, r1 = r0 + 1;
            cpu_detail::repack_q3_rows2(
                w2_lo.data() + r0 * (eI / 4), w2_hi.data() + r0 * (eI / 8), w2_sc.data() + r0 * eGI, w2_mn.data() + r0 * eGI,
                w2_lo.data() + r1 * (eI / 4), w2_hi.data() + r1 * (eI / 8), w2_sc.data() + r1 * eGI, w2_mn.data() + r1 * eGI,
                eI, w2_rp.data() + (size_t)p * eGI);
        }

        ExpertWeightView vw_unpacked{};
        vw_unpacked.kind = MoeQuantKind::Q3_G64;
        vw_unpacked.w13_a = w13_lo.data(); vw_unpacked.w13_b = w13_hi.data();
        vw_unpacked.w13_sc_f16 = w13_sc.data(); vw_unpacked.w13_mn_f16 = w13_mn.data();
        vw_unpacked.w2_a = w2_lo.data(); vw_unpacked.w2_b = w2_hi.data();
        vw_unpacked.w2_sc_f16 = w2_sc.data(); vw_unpacked.w2_mn_f16 = w2_mn.data();

        ExpertWeightView vw_repacked = vw_unpacked;
        vw_repacked.w13_repacked = w13_rp.data();
        vw_repacked.w2_repacked = w2_rp.data();

        std::vector<uint16_t> x_bf16((size_t)eD);
        for (int i = 0; i < eD; ++i) x_bf16[i] = cpu_detail::f32_to_bf16(0.1f * ((i % 7) - 3));
        int32_t tok_idx[1] = {0};
        float gamma[1] = {0.75f};
        std::vector<float> out_unp((size_t)eD, 0.0f), out_rep((size_t)eD, 0.0f);

        CpuMoeExecutor exec(2);
        exec.run_single_expert(vw_unpacked, x_bf16.data(), tok_idx, gamma, out_unp.data(), 1, eD, eI, 4.0f, 25.0f);
        exec.run_single_expert(vw_repacked, x_bf16.data(), tok_idx, gamma, out_rep.data(), 1, eD, eI, 4.0f, 25.0f);
        for (int i = 0; i < eD; ++i) {
            CHECK(std::fabs(out_unp[i] - out_rep[i]) < 1e-4f);
        }

        // Cycle 3: Q3RepackCache production LRU + ref-counted pin safety across eviction!
        Q3RepackCache rcache;
        rcache.init(1); // capacity 1 expert to force immediate LRU eviction
        ExpertWeightView vw_cached0 = vw_unpacked;
        auto pin0 = rcache.attach(0, 0, eD, eI, vw_cached0);
        CHECK(pin0 != nullptr);
        CHECK(vw_cached0.w13_repacked != nullptr && vw_cached0.w2_repacked != nullptr);
        CHECK(rcache.builds() == 1 && rcache.hits() == 0);
        // Cache hit on same expert
        ExpertWeightView vw_cached0_hit = vw_unpacked;
        auto pin0_hit = rcache.attach(0, 0, eD, eI, vw_cached0_hit);
        CHECK(pin0_hit == pin0 && rcache.hits() == 1);
        // Evict (0, 0) by attaching (0, 1) while pin0 is still live, then execute vw_cached0!
        ExpertWeightView vw_cached1 = vw_unpacked;
        auto pin1 = rcache.attach(0, 1, eD, eI, vw_cached1);
        CHECK(pin1 != nullptr && rcache.evictions() == 1 && rcache.size() == 1);
        std::vector<float> out_cached((size_t)eD, 0.0f);
        exec.run_single_expert(vw_cached0, x_bf16.data(), tok_idx, gamma, out_cached.data(), 1, eD, eI, 4.0f, 25.0f);
        for (int i = 0; i < eD; ++i) {
            CHECK(std::fabs(out_unp[i] - out_cached[i]) < 1e-4f);
        }
    }
#endif

    // Peer-GPU Expert Bank (Basalt-style heterogeneous multi-GPU pool)
    PeerGpuDeviceInfo peer3090;
    peer3090.device_id = 1;
    peer3090.name = "RTX 3090 Peer";
    peer3090.cc_major = 8;
    peer3090.cc_minor = 6;
    peer3090.total_vram_bytes = 24ULL << 30;
    peer3090.usable_vram_bytes = 4096; // 4 slots of 1024B for test
    peer3090.can_p2p_from_primary = true;
    peer3090.est_transfer_gbps = 25.0;

    auto d_p2p = choose_peer_expert_route(12 * 1024 * 1024, 8, false, &peer3090, 14.0, 2.5);
    CHECK(d_p2p.route == PeerExpertRoute::PeerVramP2P);
    CHECK(d_p2p.peer_device_id == 1);

    auto d_cpu = choose_peer_expert_route(12 * 1024 * 1024, 1, false, &peer3090, 14.0, 0.20);
    CHECK(d_cpu.route == PeerExpertRoute::CpuCompute);

    PeerGpuExpertBank bank;
    CHECK(bank.init(0, 1024, {peer3090}, false));
    CHECK(bank.total_slots() == 4);

    std::vector<uint8_t> blobA(1024, 0xA5), blobB(1024, 0x5A), blobC(1024, 0x3C), blobD(1024, 0xC3), blobE(1024, 0x77);
    CHECK(bank.put_from_host(0, 1, blobA.data(), 1024));
    CHECK(bank.put_from_host(0, 2, blobB.data(), 1024));
    CHECK(bank.put_from_host(0, 3, blobC.data(), 1024));
    CHECK(bank.put_from_host(0, 4, blobD.data(), 1024));
    // Touch expert 1 repeatedly so LFU keeps it hot, while expert 2 stays cold
    std::vector<uint8_t> out(1024, 0);
    for (int i = 0; i < 5; ++i) CHECK(bank.fetch_expert(0, 1, out.data(), 1024));
    CHECK(out == blobA);
    CHECK(bank.fetch_expert(0, 3, out.data(), 1024));
    CHECK(bank.fetch_expert(0, 4, out.data(), 1024));
    // Insert 5th expert -> must evict cold expert 2 (freq=1), NOT hot expert 1!
    CHECK(bank.put_from_host(0, 5, blobE.data(), 1024));
    CHECK(bank.stats().evictions == 1);
    CHECK(bank.find_peer_for_expert(0, 1) != nullptr);
    CHECK(bank.find_peer_for_expert(0, 2) == nullptr);
    CHECK(bank.fetch_expert(0, 5, out.data(), 1024));
    CHECK(out == blobE);

    // Verify valid_bytes bounds check: storing 512B rejects fetching 1024B
    std::vector<uint8_t> smallBlob(512, 0x99);
    CHECK(bank.put_from_host(1, 9, smallBlob.data(), 512));
    CHECK(!bank.fetch_expert(1, 9, out.data(), 1024));
    std::vector<uint8_t> out512(512, 0);
    CHECK(bank.fetch_expert(1, 9, out512.data(), 512));
    CHECK(out512 == smallBlob);

    printf("[PASS] test_frente4_cpu_moe_vnni_repack_and_peer_gpu\n");
    ++g_passed;
}

// ---- Test 5: Frente 5 — Jinja2 chat_template + Declarative ModelManifest (Warpfile) ----
static void test_frente5_jinja_and_model_manifest() {
    // 5a. ChatML / Qwen-style Jinja template with tools & add_generation_prompt
    const std::string tpl =
        "{% if tools is defined %}<|im_start|>system\nTools: {{ tools | tojson }}<|im_end|>\n{% endif %}"
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content | trim }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    json::Value msgs = json::parse(R"([
        {"role": "system", "content": "  Be crisp.  "},
        {"role": "user", "content": "2+2?"}
    ])");
    json::Value tools = json::parse(R"([{"name":"calc"}])");
    std::string rendered, err;
    CHECK(render_jinja_chat_template(tpl, msgs, rendered, err, true, "", "", &tools));
    CHECK(rendered.find("Tools: [{\"name\":\"calc\"}]") != std::string::npos);
    CHECK(rendered.find("<|im_start|>system\nBe crisp.<|im_end|>") != std::string::npos);
    CHECK(rendered.find("<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n") != std::string::npos);

    // 5a2. Nested object/array indexing + Jinja `or` operand fallback (ASan/UBSan self-aliasing regression)
    const std::string nested_tpl = "{{ tools[0].function.name }}|{{ messages[1].missing or 'fallback' }}";
    json::Value nested_tools = json::parse(R"([{"function":{"name":"read_file"}}])");
    std::string nested_out;
    CHECK(render_jinja_chat_template(nested_tpl, msgs, nested_out, err, false, "", "", &nested_tools));
    CHECK(nested_out == "read_file|fallback");

    // 5a3. Cycle 2 & 3: Jinja rejects trailing garbage, wires live into Tokenizer::encode_chat,
    // and never returns empty token IDs (T == 0 guard for CUDA prefill)!
    std::string bad_out;
    CHECK(!render_jinja_chat_template("{{ messages[0].role trailing_junk }}", msgs, bad_out, err));
    Tokenizer jtok = make_synthetic_tokenizer();
    jtok.set_jinja_chat_template("{% for m in messages %}[{{ m.role }}:{{ m.content | trim }}]{% endfor %}");
    json::Value jreq = json::parse(R"({"messages":[{"role":"user","content":"  hi  "}]})");
    auto jids = jtok.encode_chat(jreq);
    std::string jdec;
    for (int32_t id : jids) jdec += jtok.decode_token(id);
    CHECK(jdec == "[user:hi]");
    // Empty-output Jinja template must fall back to built-in template (never T == 0!)
    jtok.set_jinja_chat_template("{% if false %}never{% endif %}");
    auto jids_empty_fallback = jtok.encode_chat(jreq);
    CHECK(!jids_empty_fallback.empty());

    // 5b. Warpfile manifest parsing & CLI conversion
    const std::string warpfile = R"(
        # Local Qwen4 workstation recipe
        FROM ./Qwen4-35B-A3B-NVFP4
        NAME qwen4-local
        DRAFTER ./Qwen4-35B-A3B-Dflash2
        PROFILE ada-smallbox-hybrid
        PARAMETER temperature 0.7
        PARAMETER top_p 0.95
        PARAMETER max_seq_len 65536
        PARAMETER draft_k 7
        PARAMETER kv_int4 true
        PARAMETER ssd_cache ~/.cache/warpgrid-ssd
    )";
    ModelManifest mf;
    CHECK(parse_model_manifest_text(warpfile, mf, err));
    CHECK(mf.from_model == "./Qwen4-35B-A3B-NVFP4");
    CHECK(mf.name == "qwen4-local");
    CHECK(mf.drafter == "./Qwen4-35B-A3B-Dflash2");
    auto cli = mf.to_cli_args();
    bool has_kv_int4 = false, has_model = false, has_draft_k = false;
    for (size_t i = 0; i < cli.size(); ++i) {
        if (cli[i] == "--kv-int4") has_kv_int4 = true;
        if (cli[i] == "--model" && i + 1 < cli.size() && cli[i + 1] == "./Qwen4-35B-A3B-NVFP4") has_model = true;
        if (cli[i] == "--draft-k" && i + 1 < cli.size() && cli[i + 1] == "7") has_draft_k = true;
    }
    CHECK(has_kv_int4 && has_model && has_draft_k);

    // JSON roundtrip manifest
    ModelManifest mf2;
    CHECK(parse_model_manifest_text(json::dump(mf.to_json()), mf2, err));
    CHECK(mf2.from_model == mf.from_model && mf2.name == mf.name && mf2.parameters.at("draft_k") == "7");

    printf("[PASS] test_frente5_jinja_and_model_manifest\n");
    ++g_passed;
}

// ---- Test 6: Cycle 4 — DeepSeekOpenAIServer full Council parity (Anthropic /v1/messages, /v1/completions, /tokenize, /props, logprobs+stop) ----
struct MockDeepSeekBackend : public ModelBackend {
    int vocab_size = 128;
    std::vector<int32_t> scripted_tokens = {'H', 'e', 'l', 'l', 'o', '!', 3};
    std::vector<int> slot_step = std::vector<int>(8, 0);

    MockDeepSeekBackend() {
        max_slots = 4;
        max_seq_len = 2048;
        max_batch_tokens = 256;
        num_kv_blocks = 128;
        num_snapshots = 4;
        draft_k = 0;
    }

    std::string arch_name() const override { return "deepseek-mock"; }
    void load(const std::string&, int, int, int) override {}
    void reset_cache(int slot_id = 0) override {
        if (slot_id >= 0 && slot_id < (int)slot_step.size()) slot_step[slot_id] = 0;
    }

    void fill_logits(int slot, std::vector<float>& out, bool is_prefill = false) {
        out.assign((size_t)vocab_size, 0.0f);
        int step = 0;
        if (is_prefill) {
            step = 0;
            if (slot >= 0 && slot < (int)slot_step.size()) slot_step[slot] = 1;
        } else {
            step = (slot >= 0 && slot < (int)slot_step.size()) ? slot_step[slot]++ : 0;
        }
        int32_t tok = (step < (int)scripted_tokens.size()) ? scripted_tokens[step] : 3;
        out[tok] = 6.0f;
        out[(tok == 'A') ? (int)'B' : (int)'A'] = 4.5f;
        out[(tok == 'C') ? (int)'D' : (int)'C'] = 3.0f;
    }

    int32_t forward_and_greedy(const int32_t*, int, int, int slot_id = 0) override {
        std::vector<float> logits;
        fill_logits(slot_id, logits, true);
        return argmax_token(logits.data(), (int)logits.size());
    }

    void forward_batch_decode_greedy(const int32_t*, const int32_t* slots, const int32_t*, int B, int32_t* out) override {
        std::vector<float> logits;
        for (int b = 0; b < B; ++b) {
            fill_logits(slots[b], logits, false);
            out[b] = argmax_token(logits.data(), (int)logits.size());
        }
    }

    void forward_logits(const int32_t*, int T, int, std::vector<float>& h_logits, int slot_id = 0) override {
        fill_logits(slot_id, h_logits, T > 1);
    }
};

static void test_frente6_deepseek_server_parity() {
    MockDeepSeekBackend backend;
    Tokenizer tok = make_synthetic_tokenizer();
    tok.eos_id = 3;
    int port = pick_free_port();

    DeepSeekOpenAIServer srv(backend, tok, "deepseek-v4-dogfood", port, "", "ds-secret", false, "", nullptr, 0.0f, 0);
    srv.set_bind_host("127.0.0.1");
    std::thread th([&]() { srv.run(); });
    struct DsGuard {
        DeepSeekOpenAIServer& s;
        std::thread& t;
        ~DsGuard() { s.request_stop(); if (t.joinable()) t.join(); }
    } guard{srv, th};
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const std::string auth_anthropic = "x-api-key: ds-secret\r\n";
    const std::string auth_bearer = "Authorization: Bearer ds-secret\r\n";

    // 6a. GET /props
    {
        std::string raw = http_request(port, "GET", "/props", "", auth_bearer);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["model"].as_str() == "deepseek-v4-dogfood");
        CHECK(j["capabilities"]["anthropic_messages"].as_bool(false) == true);
        CHECK(j["capabilities"]["openai_logprobs"].as_bool(false) == true);
    }

    // 6b. POST /tokenize & /detokenize
    {
        std::string rt = http_request(port, "POST", "/tokenize", R"({"content":"DeepSeek"})", auth_bearer);
        CHECK(rt.find("HTTP/1.1 200 OK") != std::string::npos);
        auto jt = json::parse(http_body(rt));
        CHECK(jt["count"].as_int(0) == 8);
        std::string rd = http_request(port, "POST", "/detokenize", "{\"tokens\":" + json::dump(jt["tokens"]) + "}", auth_bearer);
        CHECK(rd.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(json::parse(http_body(rd))["content"].as_str() == "DeepSeek");
        std::string bad = http_request(port, "POST", "/detokenize", R"({"tokens":[99999]})", auth_bearer);
        CHECK(bad.find("HTTP/1.1 400") != std::string::npos);
    }

    // 6c. POST /v1/messages (sync + stop_sequences + streaming SSE)
    {
        std::string body = R"({
            "model": "deepseek-v4-dogfood",
            "max_tokens": 32,
            "stop_sequences": ["llo"],
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        std::string raw = http_request(port, "POST", "/v1/messages", body, auth_anthropic);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["type"].as_str() == "message");
        CHECK(j["content"].arr[0]["text"].as_str() == "He");
        CHECK(j["stop_reason"].as_str() == "stop_sequence");
        CHECK(j["stop_sequence"].as_str() == "llo");

        std::string sbody = R"({"model":"deepseek-v4-dogfood","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"Hi"}]})";
        std::string sraw = http_request(port, "POST", "/v1/messages", sbody, auth_anthropic);
        CHECK(sraw.find("event: message_start") != std::string::npos);
        CHECK(sraw.find("event: content_block_delta") != std::string::npos);
        CHECK(sraw.find("event: message_stop") != std::string::npos);
    }

    // 6d. POST /v1/completions (sync + echo + 400 multi-prompt)
    {
        std::string raw = http_request(port, "POST", "/v1/completions", R"({"prompt":"x=","echo":true,"max_tokens":16})", auth_bearer);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["choices"].arr[0]["text"].as_str() == "x=Hello!");
        std::string bad = http_request(port, "POST", "/v1/completions", R"({"prompt":["a","b"],"max_tokens":4})", auth_bearer);
        CHECK(bad.find("HTTP/1.1 400") != std::string::npos);
    }

    // 6e. POST /v1/chat/completions with logit_bias + logprobs + stop (H6 parity on DeepSeek!)
    {
        std::string body = R"({
            "model": "deepseek-v4-dogfood",
            "messages": [{"role": "user", "content": "stop lp"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stop": ["llo"],
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string raw = http_request(port, "POST", "/v1/chat/completions", body, auth_bearer);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        CHECK(j["choices"].arr[0]["message"]["content"].as_str() == "He");
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        CHECK(lpc.is_array() && lpc.arr.size() == 2);
        CHECK(lpc.arr[0]["token"].as_str() == "H");
        CHECK(lpc.arr[1]["token"].as_str() == "e");

        // Verify logit_bias + frequency_penalty also take effect on DeepSeekOpenAIServer
        std::string bias_body = R"({
            "model": "deepseek-v4-dogfood",
            "messages": [{"role": "user", "content": "bias"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "logit_bias": {"90": 20.0},
            "frequency_penalty": 0.5,
            "logprobs": true,
            "top_logprobs": 2
        })";
        std::string bias_raw = http_request(port, "POST", "/v1/chat/completions", bias_body, auth_bearer);
        CHECK(bias_raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto bj = json::parse(http_body(bias_raw));
        CHECK(bj["choices"].arr[0]["message"]["content"].as_str() == "ZZ");
        CHECK(bj["choices"].arr[0]["logprobs"]["content"].arr.size() == 2);
        CHECK(bj["choices"].arr[0]["logprobs"]["content"].arr[0]["token"].as_str() == "Z");

        // Verify forced tool_choice referencing an unknown tool is rejected with 400 (Anthropic & OpenAI)
        std::string bad_tc = R"({
            "model": "deepseek-v4-dogfood",
            "max_tokens": 16,
            "tools": [{"name": "tool_a", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "tool", "name": "missing_tool"},
            "messages": [{"role": "user", "content": "call"}]
        })";
        std::string bad_tc_raw = http_request(port, "POST", "/v1/messages", bad_tc, auth_anthropic);
        CHECK(bad_tc_raw.find("HTTP/1.1 400") != std::string::npos);
        CHECK(json::parse(http_body(bad_tc_raw))["type"].as_str() == "error");
    }

    srv.request_stop();
    th.join();
    printf("[PASS] test_frente6_deepseek_server_parity\n");
    ++g_passed;
}

int main() {
    test_frente1_live_http_dogfooding();
    test_frente2_spec_governor_and_hicache_partial_ssd();
    test_frente3_device_route_profiles();
    test_frente4_cpu_moe_vnni_repack_and_peer_gpu();
    test_frente5_jinja_and_model_manifest();
    test_frente6_deepseek_server_parity();
    printf("Council evolution tests: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
