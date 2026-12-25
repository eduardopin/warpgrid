// API & Runtime Parity Host Tests (PR #331)
// Included by tests/test_host.cpp so Linux, macOS, Windows, ASan, and LLVM coverage all run them.
namespace api_runtime_parity_tests {
using namespace ink;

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
    ink::socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == ink::kInvalidSocket) return "";
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    for (int attempt = 0; attempt < 40; ++attempt) {
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
        if (attempt == 39) { ink::win32::close_socket(fd); return ""; }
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
        int n = static_cast<int>(::send(fd, s.data() + sent, static_cast<int>(s.size() - sent), 0));
        if (n <= 0) break;
        sent += (size_t)n;
    }
    std::string resp;
    char buf[4096];
    while (true) {
        int n = static_cast<int>(::recv(fd, buf, static_cast<int>(sizeof(buf)), 0));
        if (n <= 0) break;
        resp.append(buf, (size_t)n);
    }
    ink::win32::close_socket(fd);
    return resp;
}

static std::string http_body(const std::string& raw) {
    size_t p = raw.find("\r\n\r\n");
    return (p == std::string::npos) ? "" : raw.substr(p + 4);
}

static int pick_free_port() {
    ink::socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    socklen_t len = sizeof(addr);
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
    int port = ntohs(addr.sin_port);
    ink::win32::close_socket(fd);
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
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["model"].as_str() == "warpgrid-dogfood");
        EXPECT_TRUE(j["capabilities"]["anthropic_messages"].as_bool(false) == true);
        EXPECT_TRUE(j["capabilities"]["partial_ssd_prefix_extension"].as_bool(false) == true);
    }

    // 1b. POST /tokenize & POST /detokenize roundtrip
    {
        std::string raw_t = http_request(port, "POST", "/tokenize", "{\"content\":\"WarpGrid!\"}", auth_bearer);
        EXPECT_TRUE(raw_t.find("HTTP/1.1 200 OK") != std::string::npos);
        auto jt = json::parse(http_body(raw_t));
        EXPECT_TRUE(jt["count"].as_int(0) == 9);

        std::string detok_body = "{\"tokens\":" + json::dump(jt["tokens"]) + "}";
        std::string raw_d = http_request(port, "POST", "/detokenize", detok_body, auth_bearer);
        EXPECT_TRUE(raw_d.find("HTTP/1.1 200 OK") != std::string::npos);
        auto jd = json::parse(http_body(raw_d));
        EXPECT_TRUE(jd["content"].as_str() == "WarpGrid!");

        // Cycle 2: /detokenize rejects non-integer and out-of-range token IDs with 400
        std::string raw_bad_f = http_request(port, "POST", "/detokenize", "{\"tokens\":[1.5]}", auth_bearer);
        EXPECT_TRUE(raw_bad_f.find("HTTP/1.1 400") != std::string::npos);
        std::string raw_bad_oob = http_request(port, "POST", "/detokenize", "{\"tokens\":[99999]}", auth_bearer);
        EXPECT_TRUE(raw_bad_oob.find("HTTP/1.1 400") != std::string::npos);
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
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["type"].as_str() == "message");
        EXPECT_TRUE(j["role"].as_str() == "assistant");
        EXPECT_TRUE(j["stop_reason"].as_str() == "end_turn");
        EXPECT_TRUE(j["content"].is_array() && !j["content"].arr.empty());
        EXPECT_TRUE(j["content"].arr[0]["type"].as_str() == "text");
        EXPECT_TRUE(j["content"].arr[0]["text"].as_str() == "Hello!");
        EXPECT_TRUE(j["usage"]["output_tokens"].as_int(0) >= 6);
        EXPECT_TRUE(j["usage"]["cache_read_input_tokens"].as_int(-1) == 0);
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
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["content"].arr[0]["text"].as_str() == "He");
        EXPECT_TRUE(j["stop_reason"].as_str() == "stop_sequence");
        EXPECT_TRUE(j["stop_sequence"].as_str() == "llo");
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
        EXPECT_TRUE(raw.find("text/event-stream") != std::string::npos);
        EXPECT_TRUE(raw.find("event: message_start") != std::string::npos);
        EXPECT_TRUE(raw.find("event: content_block_start") != std::string::npos);
        EXPECT_TRUE(raw.find("event: content_block_delta") != std::string::npos);
        EXPECT_TRUE(raw.find("\"type\":\"text_delta\"") != std::string::npos);
        EXPECT_TRUE(raw.find("event: content_block_stop") != std::string::npos);
        EXPECT_TRUE(raw.find("event: message_delta") != std::string::npos);
        EXPECT_TRUE(raw.find("event: message_stop") != std::string::npos);
    }

    // 1e. POST /v1/completions (sync + echo + FIM suffix + stop + stream)
    {
        std::string body = R"({"model":"warpgrid-dogfood","prompt":"def f(): ","suffix":"return 0","echo":true,"max_tokens":16})";
        std::string raw = http_request(port, "POST", "/v1/completions", body, auth_bearer);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["object"].as_str() == "text_completion");
        EXPECT_TRUE(j["choices"].arr[0]["text"].as_str() == "def f(): Hello!");

        std::string sbody = R"({"model":"warpgrid-dogfood","prompt":"hi","stream":true,"max_tokens":16,"stream_options":{"include_usage":false}})";
        std::string sraw = http_request(port, "POST", "/v1/completions", sbody, auth_bearer);
        EXPECT_TRUE(sraw.find("data: [DONE]") != std::string::npos);
        EXPECT_TRUE(sraw.find("\"usage\"") == std::string::npos);

        // Cycle 2: /v1/completions explicitly rejects multi-prompt array & n > 1 with HTTP 400
        std::string bad_multi = http_request(port, "POST", "/v1/completions", R"({"prompt":["a","b"],"max_tokens":4})", auth_bearer);
        EXPECT_TRUE(bad_multi.find("HTTP/1.1 400") != std::string::npos);
        std::string bad_n = http_request(port, "POST", "/v1/completions", R"({"prompt":"a","n":2,"max_tokens":4})", auth_bearer);
        EXPECT_TRUE(bad_n.find("HTTP/1.1 400") != std::string::npos);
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
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "ZZ");
        EXPECT_TRUE(j["choices"].arr[0].contains("logprobs"));
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 2);
        EXPECT_TRUE(lpc.arr[0]["token"].as_str() == "Z");
        EXPECT_TRUE(lpc.arr[0]["logprob"].as_double(1.0) <= 0.0);
        EXPECT_TRUE(lpc.arr[0]["top_logprobs"].arr.size() == 3);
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
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "He");
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 2);
        EXPECT_TRUE(lpc.arr[0]["token"].as_str() == "H");
        EXPECT_TRUE(lpc.arr[1]["token"].as_str() == "e");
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
        EXPECT_TRUE(raw.find("data: [DONE]") != std::string::npos);
        EXPECT_TRUE(raw.find("\"usage\"") == std::string::npos);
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
        EXPECT_TRUE(raw_sync.find("HTTP/1.1 200 OK") != std::string::npos);
        EXPECT_TRUE(raw_sync.find("X-WarpGrid-Loop-Detected:") != std::string::npos);
        auto js = json::parse(http_body(raw_sync));
        EXPECT_TRUE(js["type"].as_str() == "message");
        EXPECT_TRUE(js["role"].as_str() == "assistant");
        EXPECT_TRUE(!js.contains("choices"));

        std::string body_sse = std::string(R"({"model":"warpgrid-dogfood","max_tokens":32,"stream":true,"messages":)") + loop_msgs + "}";
        std::string raw_sse = http_request(port, "POST", "/v1/messages", body_sse, auth_anthropic);
        EXPECT_TRUE(raw_sse.find("event: message_start") != std::string::npos);
        EXPECT_TRUE(raw_sse.find("event: content_block_delta") != std::string::npos);
        EXPECT_TRUE(raw_sse.find("event: message_stop") != std::string::npos);
        EXPECT_TRUE(raw_sse.find("[DONE]") == std::string::npos);
        EXPECT_TRUE(raw_sse.find("chat.completion") == std::string::npos);
    }

    srv.request_stop();
    th.join();
    printf("[PASS] test_frente1_live_http_dogfooding\n");
}

// ---- Test 2: Frente 2 — SpecCostGovernor + Partial RAM->SSD Prefix Extension ----
static void test_frente2_spec_governor_and_hicache_partial_ssd() {
    // 2a. SpecCostGovernor detects regression (like --fast-fp8 prose: 84.3 vs 94.4 tok/s) and bypasses!
    SpecCostGovernor gov;
    gov.probe_interval = 4;
    // Simulate fast-FP8 prose: spec emits 1.2 tok in 14ms (0.085 tok/ms), baseline emits 1 tok in 10ms (0.100 tok/ms)
    EXPECT_TRUE(gov.recommend_k(7) == 7);
    gov.observe_spec(1, 14.0);
    gov.observe_spec(1, 14.0);
    // Cold calibration triggers baseline probe
    EXPECT_TRUE(gov.recommend_k(7) == 0);
    gov.observe_baseline(10.0);
    EXPECT_TRUE(gov.recommend_k(7) == 0);
    gov.observe_baseline(10.0);
    // Third spec sample confirms spec (0.071 tok/ms) < baseline (0.100 tok/ms) -> bypasses!
    gov.observe_spec(1, 14.0);
    EXPECT_TRUE(gov.bypassed == true);
    EXPECT_TRUE(gov.recommend_k(7) == 0);
    // After probe_interval baseline steps, governor un-bypasses to probe if workload shifted (e.g. code!)
    for (int i = 0; i < 4; ++i) gov.observe_baseline(10.0);
    EXPECT_TRUE(gov.bypassed == false);
    EXPECT_TRUE(gov.recommend_k(7) > 0);
    // Now workload shifts to code: spec emits 5 tokens in 15ms (0.333 tok/ms >> 0.100 tok/ms) -> stays active!
    for (int i = 0; i < 6; ++i) gov.observe_spec(5, 15.0);
    EXPECT_TRUE(gov.bypassed == false);
    EXPECT_TRUE(gov.recommend_k(7) == 7);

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
        EXPECT_TRUE(raw1.find("HTTP/1.1 200 OK") != std::string::npos);
    }
    // Now enable SSD holding 128 tokens for Req 2 (160-char prompt sharing the 80-char prefix):
    // RAM hits 64 tokens, then partial RAM->SSD extension upgrades cached_tokens from 64 -> 128!
    model.mock_ssd_hit_tokens = 128;
    std::string long_prompt = shared_prefix + std::string(80, 'y');
    std::string body = std::string("{\"model\":\"warpgrid-hicache\",\"messages\":[{\"role\":\"user\",\"content\":") +
                       json::escape_str(long_prompt) + "}],\"max_tokens\":4}";
    std::string raw = http_request(port, "POST", "/v1/chat/completions", body);
    EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
    auto j = json::parse(http_body(raw));
    EXPECT_TRUE(j["usage"]["prompt_tokens_details"]["cached_tokens"].as_int(0) == 128);
    EXPECT_TRUE(model.ssd_import_calls.load() >= 2);

    srv.request_stop();
    th.join();
    printf("[PASS] test_frente2_spec_governor_and_hicache_partial_ssd\n");
}

// ---- Test 3: Frente 3 — Multi-Arch Device Route Profiles ----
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
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["model"].as_str() == "deepseek-v4-dogfood");
        EXPECT_TRUE(j["capabilities"]["anthropic_messages"].as_bool(false) == true);
        EXPECT_TRUE(j["capabilities"]["openai_logprobs"].as_bool(false) == true);
    }

    // 6b. POST /tokenize & /detokenize
    {
        std::string rt = http_request(port, "POST", "/tokenize", R"({"content":"DeepSeek"})", auth_bearer);
        EXPECT_TRUE(rt.find("HTTP/1.1 200 OK") != std::string::npos);
        auto jt = json::parse(http_body(rt));
        EXPECT_TRUE(jt["count"].as_int(0) == 8);
        std::string rd = http_request(port, "POST", "/detokenize", "{\"tokens\":" + json::dump(jt["tokens"]) + "}", auth_bearer);
        EXPECT_TRUE(rd.find("HTTP/1.1 200 OK") != std::string::npos);
        EXPECT_TRUE(json::parse(http_body(rd))["content"].as_str() == "DeepSeek");
        std::string bad = http_request(port, "POST", "/detokenize", R"({"tokens":[99999]})", auth_bearer);
        EXPECT_TRUE(bad.find("HTTP/1.1 400") != std::string::npos);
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
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["type"].as_str() == "message");
        EXPECT_TRUE(j["content"].arr[0]["text"].as_str() == "He");
        EXPECT_TRUE(j["stop_reason"].as_str() == "stop_sequence");
        EXPECT_TRUE(j["stop_sequence"].as_str() == "llo");

        std::string sbody = R"({"model":"deepseek-v4-dogfood","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"Hi"}]})";
        std::string sraw = http_request(port, "POST", "/v1/messages", sbody, auth_anthropic);
        EXPECT_TRUE(sraw.find("event: message_start") != std::string::npos);
        EXPECT_TRUE(sraw.find("event: content_block_delta") != std::string::npos);
        EXPECT_TRUE(sraw.find("event: message_stop") != std::string::npos);
    }

    // 6d. POST /v1/completions (sync + echo + 400 multi-prompt)
    {
        std::string raw = http_request(port, "POST", "/v1/completions", R"({"prompt":"x=","echo":true,"max_tokens":16})", auth_bearer);
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["text"].as_str() == "x=Hello!");
        std::string bad = http_request(port, "POST", "/v1/completions", R"({"prompt":["a","b"],"max_tokens":4})", auth_bearer);
        EXPECT_TRUE(bad.find("HTTP/1.1 400") != std::string::npos);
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
        EXPECT_TRUE(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto j = json::parse(http_body(raw));
        EXPECT_TRUE(j["choices"].arr[0]["message"]["content"].as_str() == "He");
        const auto& lpc = j["choices"].arr[0]["logprobs"]["content"];
        EXPECT_TRUE(lpc.is_array() && lpc.arr.size() == 2);
        EXPECT_TRUE(lpc.arr[0]["token"].as_str() == "H");
        EXPECT_TRUE(lpc.arr[1]["token"].as_str() == "e");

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
        EXPECT_TRUE(bias_raw.find("HTTP/1.1 200 OK") != std::string::npos);
        auto bj = json::parse(http_body(bias_raw));
        EXPECT_TRUE(bj["choices"].arr[0]["message"]["content"].as_str() == "ZZ");
        EXPECT_TRUE(bj["choices"].arr[0]["logprobs"]["content"].arr.size() == 2);
        EXPECT_TRUE(bj["choices"].arr[0]["logprobs"]["content"].arr[0]["token"].as_str() == "Z");

        // Verify forced tool_choice referencing an unknown tool is rejected with 400 (Anthropic & OpenAI)
        std::string bad_tc = R"({
            "model": "deepseek-v4-dogfood",
            "max_tokens": 16,
            "tools": [{"name": "tool_a", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "tool", "name": "missing_tool"},
            "messages": [{"role": "user", "content": "call"}]
        })";
        std::string bad_tc_raw = http_request(port, "POST", "/v1/messages", bad_tc, auth_anthropic);
        EXPECT_TRUE(bad_tc_raw.find("HTTP/1.1 400") != std::string::npos);
        EXPECT_TRUE(json::parse(http_body(bad_tc_raw))["type"].as_str() == "error");
    }

    srv.request_stop();
    th.join();
    printf("[PASS] test_frente6_deepseek_server_parity\n");
}

} // namespace api_runtime_parity_tests

static void test_api_parity_live_http() {
    api_runtime_parity_tests::test_frente1_live_http_dogfooding();
}

static void test_spec_governor_and_hicache_partial_ssd() {
    api_runtime_parity_tests::test_frente2_spec_governor_and_hicache_partial_ssd();
}

static void test_deepseek_server_api_parity() {
    api_runtime_parity_tests::test_frente6_deepseek_server_parity();
}
