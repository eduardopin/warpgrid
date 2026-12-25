// Jinja2 Chat Template & Declarative Warpfile Manifest Host Tests (PR #333)
#include "../src/model_manifest.hpp"

namespace jinja_warpfile_tests {
using namespace ink;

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

} // namespace jinja_warpfile_tests

static void test_jinja_templates_and_fallback() {
    using namespace ink;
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
    EXPECT_TRUE(render_jinja_chat_template(tpl, msgs, rendered, err, true, "", "", &tools));
    EXPECT_TRUE(rendered.find("Tools: [{\"name\":\"calc\"}]") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|im_start|>system\nBe crisp.<|im_end|>") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n") != std::string::npos);

    const std::string nested_tpl = "{{ tools[0].function.name }}|{{ messages[1].missing or 'fallback' }}";
    json::Value nested_tools = json::parse(R"([{"function":{"name":"read_file"}}])");
    std::string nested_out;
    EXPECT_TRUE(render_jinja_chat_template(nested_tpl, msgs, nested_out, err, false, "", "", &nested_tools));
    EXPECT_EQ(nested_out, std::string("read_file|fallback"));

    std::string bad_out;
    EXPECT_TRUE(!render_jinja_chat_template("{{ messages[0].role trailing_junk }}", msgs, bad_out, err));

    Tokenizer jtok = jinja_warpfile_tests::make_synthetic_tokenizer();
    jtok.set_jinja_chat_template("{% for m in messages %}[{{ m.role }}:{{ m.content | trim }}]{% endfor %}");
    json::Value jreq = json::parse(R"({"messages":[{"role":"user","content":"  hi  "}]})");
    auto jids = jtok.encode_chat(jreq);
    std::string jdec;
    for (int32_t id : jids) jdec += jtok.decode_token(id);
    EXPECT_EQ(jdec, std::string("[user:hi]"));

    // Empty-output Jinja template must fall back to built-in template (never T == 0).
    jtok.set_jinja_chat_template("{% if false %}never{% endif %}");
    auto jids_empty_fallback = jtok.encode_chat(jreq);
    EXPECT_TRUE(!jids_empty_fallback.empty());
}

static void test_warpfile_manifest_and_path_guard() {
    using namespace ink;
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
    std::string err;
    EXPECT_TRUE(parse_model_manifest_text(warpfile, mf, err));
    EXPECT_EQ(mf.from_model, std::string("./Qwen4-35B-A3B-NVFP4"));
    EXPECT_EQ(mf.name, std::string("qwen4-local"));
    EXPECT_EQ(mf.drafter, std::string("./Qwen4-35B-A3B-Dflash2"));
    auto cli = mf.to_cli_args();
    bool has_kv_int4 = false, has_model = false, has_draft_k = false;
    for (size_t i = 0; i < cli.size(); ++i) {
        if (cli[i] == "--kv-int4") has_kv_int4 = true;
        if (cli[i] == "--model" && i + 1 < cli.size() && cli[i + 1] == "./Qwen4-35B-A3B-NVFP4") has_model = true;
        if (cli[i] == "--draft-k" && i + 1 < cli.size() && cli[i + 1] == "7") has_draft_k = true;
    }
    EXPECT_TRUE(has_kv_int4 && has_model && has_draft_k);

    ModelManifest mf2;
    EXPECT_TRUE(parse_model_manifest_text(json::dump(mf.to_json()), mf2, err));
    EXPECT_EQ(mf2.from_model, mf.from_model);
    EXPECT_EQ(mf2.name, mf.name);
    EXPECT_EQ(mf2.parameters.at("draft_k"), std::string("7"));

    // Path traversal must be rejected before opening any file.
    ModelManifest mf_bad;
    EXPECT_TRUE(!load_model_manifest_file("../escape.warpfile", mf_bad, err));
    EXPECT_TRUE(!load_model_manifest_file("", mf_bad, err));
}
