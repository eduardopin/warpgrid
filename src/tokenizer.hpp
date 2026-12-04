#pragma once
#include "json.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

// Native C++ Byte-Level BPE Tokenizer + Inkling Chat Template + Reasoning/Tool Parser
class Tokenizer {
    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> merges_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::unordered_map<int32_t, std::string> special_id_to_str_;

    // GPT-2 ByteLevel mapping: byte [0..255] <-> UTF-8 string
    std::string byte_to_u8_[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte_;

    void init_byte_table() {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            int cp = cs[i];
            std::string u8;
            if (cp < 0x80) u8.push_back((char)cp);
            else {
                u8.push_back((char)(0xC0 | (cp >> 6)));
                u8.push_back((char)(0x80 | (cp & 0x3F)));
            }
            byte_to_u8_[bs[i]] = u8;
            u8_to_byte_[u8] = (uint8_t)bs[i];
        }
    }

    std::string bytes_to_bpe_str(const std::string& raw) const {
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char c : raw) out += byte_to_u8_[c];
        return out;
    }

    std::string bpe_str_to_bytes(const std::string& s) const {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = (unsigned char)s[i];
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > s.size()) len = 1;
            std::string ch = s.substr(i, len);
            auto it = u8_to_byte_.find(ch);
            if (it != u8_to_byte_.end()) out.push_back((char)it->second);
            else out += ch;
            i += len;
        }
        return out;
    }

    void bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
        if (piece.empty()) return;
        std::string bpe = bytes_to_bpe_str(piece);
        // Split into UTF-8 symbols
        std::vector<std::string> syms;
        for (size_t i = 0; i < bpe.size(); ) {
            unsigned char c = (unsigned char)bpe[i];
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > bpe.size()) len = 1;
            syms.push_back(bpe.substr(i, len));
            i += len;
        }
        if (syms.size() == 1) {
            auto it = vocab_.find(syms[0]);
            if (it != vocab_.end()) out.push_back(it->second);
            return;
        }
        while (syms.size() > 1) {
            int32_t best_rank = INT32_MAX;
            size_t best_idx = SIZE_MAX;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair = syms[i] + " " + syms[i + 1];
                auto it = merges_.find(pair);
                if (it != merges_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == SIZE_MAX) break;
            std::string merged = syms[best_idx] + syms[best_idx + 1];
            syms[best_idx] = std::move(merged);
            syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
        }
        for (const auto& s : syms) {
            auto it = vocab_.find(s);
            if (it != vocab_.end()) out.push_back(it->second);
        }
    }

    // Simple GPT-4o / cl100k-style pre-tokenizer splitting ASCII words, numbers, punctuation, whitespace
    static void pretokenize_plain(const std::string& text, std::vector<std::string>& pieces) {
        size_t i = 0, n = text.size();
        auto is_letter = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; };
        auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
        auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };

        while (i < n) {
            unsigned char c = (unsigned char)text[i];
            if (c == '\r' || c == '\n') {
                size_t j = i;
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (c == ' ' && i + 1 < n && is_letter((unsigned char)text[i + 1])) {
                size_t j = i + 1;
                while (j < n && is_letter((unsigned char)text[j])) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_letter(c)) {
                size_t j = i + 1;
                while (j < n && is_letter((unsigned char)text[j])) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_digit(c)) {
                size_t j = i + 1;
                while (j < n && is_digit((unsigned char)text[j]) && (j - i) < 3) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_ws(c)) {
                size_t j = i + 1;
                while (j < n && text[j] == c && !(j + 1 < n && !is_ws((unsigned char)text[j + 1]))) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else {
                size_t j = i + 1;
                while (j < n && !is_letter((unsigned char)text[j]) && !is_digit((unsigned char)text[j]) && !is_ws((unsigned char)text[j])) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            }
        }
    }

public:
    // ChatML: Qwen2/2.5/3/3.5 (<|im_start|>...); DeepSeekR1: R1 / R1-Distill (<｜User｜>/<｜Assistant｜>);
    // Llama3: <|start_header_id|>...<|eot_id|>.
    enum class ChatTemplate { Inkling, Qwen4, ChatML, DeepSeekR1, Llama3 };
    ChatTemplate chat_template = ChatTemplate::Inkling;
    // ChatML thinking style: 0 = none (Qwen2/2.5), 1 = Qwen3 (model opens <think>), 2 = Qwen3.5 (prompt opens <think>)
    int chatml_think_mode = 0;
    int32_t bos_id = -1;      // prepended by DeepSeekR1 / Llama3 templates when >= 0
    std::string bos_text;     // textual BOS special token for those templates

    int32_t eos_id = 200006;         // <|content_model_end_sampling|> (or <|im_end|> for Qwen4)
    int32_t eos_alt_id = -1;         // <|endoftext|> for Qwen4
    int32_t end_message_id = 200008; // <|end_message|> (or <|im_end|> for Qwen4)
    int32_t thinking_id = 200007;    // <|content_thinking|> (or <think> for Qwen4)
    int32_t thinking_end_id = -1;    // </think> for Qwen4
    int32_t content_text_id = 200004;// <|content_text|>
    int32_t invoke_tool_id = 200012; // <|content_invoke_tool_json|>
    int32_t message_model_id = 200001;// <|message_model|>
    int32_t tool_call_end_id = -1;    // </tool_call> (Qwen4)
    int32_t image_token_id = 200054;

    bool is_stop_token(int32_t id) const {
        return id == eos_id || (eos_alt_id >= 0 && id == eos_alt_id);
    }

    // Templates whose assistant turns use <think>...</think> and <tool_call> tags (stream parser mode).
    bool uses_think_tags() const {
        return chat_template == ChatTemplate::Qwen4 || chat_template == ChatTemplate::ChatML ||
               chat_template == ChatTemplate::DeepSeekR1;
    }

    // True when the rendered prompt leaves a <think> block open (generation starts inside reasoning).
    bool prompt_opens_thinking(const std::vector<int32_t>& ids) const {
        if (ids.empty() || thinking_id < 0) return false;
        if (ids.back() == thinking_id) return true;
        if (ids.size() >= 2 && ids[ids.size() - 2] == thinking_id) {
            std::string tail = decode_token(ids.back(), false);
            return !tail.empty() && tail.find_first_not_of(" \t\r\n") == std::string::npos;
        }
        return false;
    }

    int32_t find_special_or_vocab(const std::string& s, int32_t fallback) const {
        for (const auto& sp : special_tokens_) {
            if (sp.first == s) return sp.second;
        }
        auto it = vocab_.find(s);
        if (it != vocab_.end()) return it->second;
        return fallback;
    }

    void set_chat_template(ChatTemplate tpl) {
        chat_template = tpl;
        if (tpl == ChatTemplate::ChatML || tpl == ChatTemplate::DeepSeekR1 || tpl == ChatTemplate::Llama3) {
            auto find_sp = [&](const std::string& s, int32_t fallback) { return find_special_or_vocab(s, fallback); };
            content_text_id = -1;
            message_model_id = -1;
            image_token_id = -1;
            thinking_id = find_sp("<think>", -1);
            thinking_end_id = find_sp("</think>", -1);
            invoke_tool_id = find_sp("<tool_call>", -1);
            tool_call_end_id = find_sp("</tool_call>", -1);
            if (tpl == ChatTemplate::ChatML) {
                eos_id = find_sp("<|im_end|>", eos_id);
                eos_alt_id = find_sp("<|endoftext|>", -1);
                bos_id = -1;
                bos_text.clear();
            } else if (tpl == ChatTemplate::DeepSeekR1) {
                const std::string bar = "\xEF\xBD\x9C"; // U+FF5C FULLWIDTH VERTICAL LINE
                const std::string sp = "\xE2\x96\x81";  // U+2581 LOWER ONE EIGHTH BLOCK
                bos_text = "<" + bar + "begin" + sp + "of" + sp + "sentence" + bar + ">";
                bos_id = find_sp(bos_text, -1);
                if (bos_id < 0) bos_text.clear();
                eos_id = find_sp("<" + bar + "end" + sp + "of" + sp + "sentence" + bar + ">", eos_id);
                eos_alt_id = find_sp("<|im_end|>", find_sp("<|eot_id|>", -1));
            } else {
                bos_text = "<|begin_of_text|>";
                bos_id = find_sp(bos_text, -1);
                if (bos_id < 0) bos_text.clear();
                eos_id = find_sp("<|eot_id|>", eos_id);
                eos_alt_id = find_sp("<|end_of_text|>", -1);
                thinking_id = -1;
                thinking_end_id = -1;
            }
            end_message_id = eos_id;
            return;
        }
        if (tpl == ChatTemplate::Qwen4) {
            auto find_sp = [&](const std::string& s, int32_t fallback) -> int32_t {
                return find_special_or_vocab(s, fallback);
            };
            eos_id = find_sp("<|im_end|>", 248046);
            eos_alt_id = find_sp("<|endoftext|>", 248044);
            end_message_id = eos_id;
            thinking_id = find_sp("<think>", -1);
            thinking_end_id = find_sp("</think>", -1);
            content_text_id = -1;
            invoke_tool_id = find_sp("<tool_call>", -1);
            tool_call_end_id = find_sp("</tool_call>", -1);
            message_model_id = -1;
        }
    }

    void load(const std::string& path) {
        init_byte_table();
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open tokenizer.json: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        auto root = json::parse(ss.str());

        const auto& vocab = root["model"]["vocab"];
        int32_t max_id = 0;
        for (const auto& kv : vocab.obj) {
            int32_t id = kv.second.as_int();
            vocab_[kv.first] = id;
            if (id > max_id) max_id = id;
        }
        const auto& added = root["added_tokens"];
        for (const auto& tok : added.arr) {
            int32_t id = tok["id"].as_int();
            std::string content = tok["content"].as_str();
            special_tokens_.push_back({content, id});
            special_id_to_str_[id] = content;
            if (id > max_id) max_id = id;
            if (content == "<|content_model_end_sampling|>") eos_id = id;
            else if (content == "<|end_message|>") end_message_id = id;
            else if (content == "<|content_thinking|>") thinking_id = id;
            else if (content == "<|content_text|>") content_text_id = id;
            else if (content == "<|content_invoke_tool_json|>") invoke_tool_id = id;
            else if (content == "<|message_model|>") message_model_id = id;
            else if (content == "<|unused_200054|>") image_token_id = id;
        }
        // Sort special tokens longest-first for greedy matching
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        id_to_token_.resize((size_t)max_id + 1);
        for (const auto& kv : vocab_) id_to_token_[kv.second] = kv.first;
        for (const auto& kv : special_id_to_str_) id_to_token_[kv.first] = kv.second;

        const auto& merges = root["model"]["merges"];
        merges_.reserve(merges.arr.size() * 2);
        for (size_t i = 0; i < merges.arr.size(); ++i) {
            if (merges.arr[i].is_string()) {
                merges_[merges.arr[i].as_str()] = (int32_t)i;
            } else if (merges.arr[i].is_array() && merges.arr[i].arr.size() == 2) {
                merges_[merges.arr[i].arr[0].as_str() + " " + merges.arr[i].arr[1].as_str()] = (int32_t)i;
            }
        }
        fprintf(stderr, "[warpgrid] Loaded tokenizer: %zu vocab, %zu merges, %zu special tokens\n",
                vocab_.size(), merges_.size(), special_tokens_.size());
    }

    // Byte-level BPE from GGUF metadata (tokenizer.ggml.model == "gpt2"): tokens[i] is id i,
    // token_types (llama.cpp: 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte) marks
    // control/user-defined tokens as specials; merges are "a b" strings in rank order.
    void load_from_vocab(const std::vector<std::string>& tokens, const std::vector<double>* token_types,
                         const std::vector<std::string>& merges, bool quiet = false) {
        init_byte_table();
        vocab_.clear();
        merges_.clear();
        special_tokens_.clear();
        special_id_to_str_.clear();
        vocab_.reserve(tokens.size() * 2);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const std::string& t = tokens[i];
            int tt = (token_types && i < token_types->size()) ? (int)(*token_types)[i] : 1;
            bool special = (tt == 3 || tt == 4);
            // Without types, treat "<|...|>" style tokens as specials (best effort).
            if (!token_types && t.size() > 4 && t.compare(0, 2, "<|") == 0 && t.compare(t.size() - 2, 2, "|>") == 0) special = true;
            if (special && !t.empty()) {
                special_tokens_.push_back({t, (int32_t)i});
                special_id_to_str_[(int32_t)i] = t;
            }
            vocab_.emplace(t, (int32_t)i);
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        id_to_token_ = tokens;
        merges_.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) merges_.emplace(merges[i], (int32_t)i);
        if (!quiet) {
            fprintf(stderr, "[warpgrid] Loaded GGUF tokenizer: %zu vocab, %zu merges, %zu special tokens\n",
                    vocab_.size(), merges_.size(), special_tokens_.size());
        }
    }

    void encode_into(const std::string& text, std::vector<int32_t>& ids, bool allow_special = true) const {
        if (text.empty()) return;
        if (!allow_special) {
            std::vector<std::string> pieces;
            pretokenize_plain(text, pieces);
            for (const auto& pc : pieces) bpe_encode_piece(pc, ids);
            return;
        }
        size_t pos = 0;
        while (pos < text.size()) {
            size_t next_pos = std::string::npos;
            int32_t next_id = -1;
            size_t next_len = 0;
            for (const auto& sp : special_tokens_) {
                size_t p = text.find(sp.first, pos);
                if (p != std::string::npos && (p < next_pos || (p == next_pos && sp.first.size() > next_len))) {
                    next_pos = p;
                    next_id = sp.second;
                    next_len = sp.first.size();
                }
            }
            std::string chunk = (next_pos == std::string::npos) ? text.substr(pos) : text.substr(pos, next_pos - pos);
            if (!chunk.empty()) {
                std::vector<std::string> pieces;
                pretokenize_plain(chunk, pieces);
                for (const auto& pc : pieces) bpe_encode_piece(pc, ids);
            }
            if (next_pos == std::string::npos) break;
            ids.push_back(next_id);
            pos = next_pos + next_len;
        }
    }

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const {
        std::vector<int32_t> ids;
        encode_into(text, ids, allow_special);
        return ids;
    }

    std::string decode_token(int32_t id, bool skip_special = false) const {
        if (id < 0 || (size_t)id >= id_to_token_.size()) return "";
        auto sit = special_id_to_str_.find(id);
        if (sit != special_id_to_str_.end()) return skip_special ? "" : sit->second;
        return bpe_str_to_bytes(id_to_token_[id]);
    }

    size_t vocab_size() const { return id_to_token_.size(); }

    std::vector<uint8_t> build_dry_breaker_table() const {
        std::vector<uint8_t> table(id_to_token_.size(), 0);
        for (size_t id = 0; id < id_to_token_.size(); ++id) {
            std::string piece = decode_token(static_cast<int32_t>(id), false);
            for (char c : piece) {
                if (c == '\n' || c == ':' || c == '"' || c == '*' || c == '{' || c == '}' || c == ';') {
                    table[id] = 1;
                    break;
                }
            }
        }
        return table;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id, skip_special);
        return out;
    }

    struct ChatSegment {
        std::string text;
        bool allow_special;
    };

    static std::vector<ChatSegment> render_chat_segments(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) {
        std::vector<ChatSegment> segs;
        auto emit_special = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, true});
        };
        auto emit_literal = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, false});
        };

        if (req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty()) {
            json::Value specs;
            specs.type = json::Value::Array;
            for (const auto& t : req["tools"].arr) {
                const auto& fn = t.contains("function") ? t["function"] : t;
                json::Value spec;
                spec["description"] = fn.contains("description") && fn["description"].is_string()
                    ? fn["description"] : json::Value{json::Value::String, false, 0, ""};
                spec["name"] = fn["name"];
                spec["parameters"] = fn.contains("parameters") ? fn["parameters"] : json::Value{json::Value::Object};
                spec["type"] = t.contains("type") && t["type"].is_string()
                    ? t["type"] : json::Value{json::Value::String, false, 0, "function"};
                specs.arr.push_back(std::move(spec));
            }
            emit_special("<|message_system|>tool_declare<|content_xml|>");
            emit_literal(json::dump(specs));
            emit_special("<|end_message|>");
        }

        auto parse_reasoning_effort = [](const json::Value& re, std::string& out) -> bool {
            if (re.is_string()) {
                const std::string& k = re.as_str();
                if (k == "none") { out = "0"; return true; }
                if (k == "minimal") { out = "0.1"; return true; }
                if (k == "low") { out = "0.2"; return true; }
                if (k == "medium") { out = "0.7"; return true; }
                if (k == "high") { out = "0.9"; return true; }
                if (k == "xhigh" || k == "max") { out = "0.99"; return true; }
            } else if (re.is_number()) {
                double v = re.as_double(0.7);
                if (v == 0.0) {
                    out = "0";
                } else {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "%.2g", v);
                    out = buf;
                }
                return true;
            }
            return false;
        };

        std::string effort_str = "0.7";
        bool effort_set = false;
        if (req.contains("reasoning_effort")) {
            effort_set = parse_reasoning_effort(req["reasoning_effort"], effort_str);
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (!effort_set && ctk.contains("reasoning_effort")) {
                parse_reasoning_effort(ctk["reasoning_effort"], effort_str);
            }
            if (ctk.contains("enable_thinking") && !ctk["enable_thinking"].as_bool(true)) {
                effort_str = "0";
            }
        }

        auto emit_effort = [&]() {
            emit_special("<|message_system|><|content_text|>Thinking effort level: " + effort_str + "<|end_message|>");
        };

        bool effort_emitted = false;
        const auto& msgs = req["messages"];
        std::unordered_map<std::string, std::string> tc_id_to_name;
        size_t img_cursor = 0;
        for (const auto& m : msgs.arr) {
            std::string role = m["role"].as_str();
            if (!effort_emitted && role != "system") {
                emit_effort();
                effort_emitted = true;
            }
            std::string role_tok;
            std::string role_name;
            if (role == "user") role_tok = "<|message_user|>";
            else if (role == "assistant") role_tok = "<|message_model|>";
            else if (role == "system") role_tok = "<|message_system|>";
            else if (role == "tool") role_tok = "<|message_tool|>";
            if (role == "tool") {
                if (m.contains("name") && m["name"].is_string() && !m["name"].as_str().empty()) {
                    role_name = m["name"].as_str();
                } else if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                    auto it = tc_id_to_name.find(m["tool_call_id"].as_str());
                    if (it != tc_id_to_name.end()) role_name = it->second;
                }
            } else if (role == "assistant" && m.contains("name") && m["name"].is_string() && !m["name"].as_str().empty()) {
                role_name = m["name"].as_str();
            }

            auto emit_role = [&]() {
                emit_special(role_tok);
                emit_literal(role_name);
            };
            auto emit_role_block = [&](const std::string& tag, const std::string& body) {
                emit_role();
                emit_special(tag);
                emit_literal(body);
                emit_special("<|end_message|>");
            };

            bool has_reasoning = (role == "assistant" && m.contains("reasoning_content") &&
                                  m["reasoning_content"].is_string() && !m["reasoning_content"].as_str().empty());
            bool has_tool_calls = (role == "assistant" && m.contains("tool_calls") &&
                                   m["tool_calls"].is_array() && !m["tool_calls"].arr.empty());

            if (has_reasoning) {
                emit_role_block("<|content_thinking|>", m["reasoning_content"].as_str());
            }
            if (m.contains("content") && m["content"].is_string()) {
                const std::string& cs = m["content"].as_str();
                if (!cs.empty() || !(role == "assistant" && (has_tool_calls || has_reasoning))) {
                    emit_role_block("<|content_text|>", cs);
                }
            } else if (m.contains("content") && m["content"].is_array()) {
                for (const auto& part : m["content"].arr) {
                    if (part.is_string()) {
                        emit_role_block("<|content_text|>", part.as_str());
                    } else if (part.is_object() && part.contains("type") && part["type"].is_string() &&
                               (part["type"].as_str() == "image_url" || part["type"].as_str() == "input_image" || part["type"].as_str() == "image")) {
                        int n_tok = 1;
                        if (image_token_counts && img_cursor < image_token_counts->size()) {
                            n_tok = std::max(1, (*image_token_counts)[img_cursor]);
                        }
                        img_cursor++;
                        emit_role();
                        std::string img_seg = "<|content_image|>";
                        for (int k = 0; k < n_tok; ++k) img_seg += "<|unused_200054|>";
                        img_seg += "<|end_message|>";
                        emit_special(img_seg);
                    } else if (part.contains("text") && part["text"].is_string()) {
                        emit_role_block("<|content_text|>", part["text"].as_str());
                    }
                }
            }
            if (has_tool_calls) {
                for (const auto& tc : m["tool_calls"].arr) {
                    const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                    if (!fn.contains("name") || !fn["name"].is_string()) continue;
                    const std::string& fname = fn["name"].as_str();
                    if (tc.contains("id") && tc["id"].is_string() && !tc["id"].as_str().empty()) {
                        tc_id_to_name[tc["id"].as_str()] = fname;
                    }
                    std::string args_json = "{}";
                    if (fn.contains("arguments")) {
                        const auto& a = fn["arguments"];
                        if (a.is_object()) {
                            args_json = json::dump(a);
                        } else if (a.is_string() && !a.as_str().empty()) {
                            try {
                                auto parsed = json::parse(a.as_str());
                                if (parsed.is_object()) args_json = json::dump(parsed);
                            } catch (...) {}
                        }
                    }
                    emit_special("<|message_model|>");
                    emit_literal(fname);
                    emit_special("<|content_invoke_tool_json|>");
                    emit_literal("{\"name\":" + json::escape_str(fname) + ",\"args\":" + args_json + "}");
                    emit_special("<|end_message|>");
                }
            }
            if (role == "assistant") emit_special("<|content_model_end_sampling|>");
        }
        if (!effort_emitted) emit_effort();
        bool has_tools = req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();
        if (effort_str == "0" && !has_tools) {
            emit_special("<|message_model|><|content_text|>");
        }
        return segs;
    }

    static std::string render_chat(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) {
        std::string out;
        for (const auto& seg : render_chat_segments(req, image_token_counts)) {
            out += seg.text;
        }
        return out;
    }

    static std::vector<ChatSegment> render_qwen4_chat_segments(const json::Value& req) {
        std::vector<ChatSegment> segs;
        auto emit_special = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, true});
        };
        auto emit_literal = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, false});
        };

        std::string effort = "high";
        if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            const std::string& re = req["reasoning_effort"].as_str();
            if (re == "none" || re == "off") effort = "off";
            else if (re == "minimal" || re == "low") effort = "low";
            else if (re == "xhigh" || re == "max") effort = "xhigh";
            else effort = "high";
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
                const std::string& re = ctk["reasoning_effort"].as_str();
                if (re == "none" || re == "off") effort = "off";
                else if (re == "minimal" || re == "low") effort = "low";
                else if (re == "xhigh" || re == "max") effort = "xhigh";
                else effort = "high";
            }
            if (ctk.contains("enable_thinking") && !ctk["enable_thinking"].as_bool(true)) {
                effort = "off";
            }
        }

        emit_special("<|im_start|>system\n");
        emit_literal("Reasoning effort is set to " + effort + ".");
        if (req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty()) {
            emit_literal("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                         "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (const auto& t : req["tools"].arr) {
                emit_literal(json::dump(t) + "\n");
            }
            emit_literal("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                         "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                         "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
        emit_special("<|im_end|>\n");

        const auto& msgs = req["messages"];
        for (size_t mi = 0; mi < msgs.arr.size(); ++mi) {
            const auto& m = msgs.arr[mi];
            std::string role = m["role"].as_str();
            if (role == "developer") role = "system";
            auto extract_text = [](const json::Value& v) -> std::string {
                if (v.is_string()) return v.as_str();
                if (v.is_array()) {
                    std::string out;
                    for (const auto& p : v.arr) {
                        if (p.is_string()) out += p.as_str();
                        else if (p.is_object() && p.contains("text") && p["text"].is_string()) out += p["text"].as_str();
                    }
                    return out;
                }
                return "";
            };
            std::string content = m.contains("content") ? extract_text(m["content"]) : "";
            if (role == "system" || role == "user") {
                emit_special("<|im_start|>" + role + "\n");
                emit_literal(content);
                emit_special("<|im_end|>\n");
            } else if (role == "assistant") {
                std::string reasoning;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    reasoning = m["reasoning_content"].as_str();
                } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    reasoning = m["reasoning"].as_str();
                }
                emit_special("<|im_start|>assistant\n<think>");
                if (!reasoning.empty()) emit_literal(reasoning);
                emit_special("</think>");
                if (!content.empty()) emit_literal(content);
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"].arr) {
                        std::string fname;
                        std::string fargs_str;
                        if (tc.contains("function") && tc["function"].is_object()) {
                            if (tc["function"].contains("name") && tc["function"]["name"].is_string())
                                fname = tc["function"]["name"].as_str();
                            if (tc["function"].contains("arguments")) {
                                fargs_str = tc["function"]["arguments"].is_string()
                                    ? tc["function"]["arguments"].as_str()
                                    : json::dump(tc["function"]["arguments"]);
                            }
                        }
                        if (fname.empty()) continue;
                        emit_literal("\n");
                        emit_special("<tool_call>");
                        emit_literal("\n<function=" + fname + ">\n");
                        try {
                            auto aobj = fargs_str.empty() ? json::Value{} : json::parse(fargs_str);
                            if (aobj.is_object()) {
                                for (const auto& kv : aobj.obj) {
                                    std::string vstr = kv.second.is_string() ? kv.second.as_str() : json::dump(kv.second);
                                    emit_literal("<parameter=" + kv.first + ">\n" + vstr + "\n</parameter>\n");
                                }
                            }
                        } catch (...) {
                            if (!fargs_str.empty()) {
                                emit_literal("<parameter=input>\n" + fargs_str + "\n</parameter>\n");
                            }
                        }
                        emit_literal("</function>\n");
                        emit_special("</tool_call>");
                    }
                }
                emit_special("<|im_end|>\n");
            } else if (role == "tool") {
                bool prev_is_tool = (mi > 0 && msgs.arr[mi - 1]["role"].as_str() == "tool");
                bool next_is_tool = (mi + 1 < msgs.arr.size() && msgs.arr[mi + 1]["role"].as_str() == "tool");
                if (!prev_is_tool) emit_special("<|im_start|>user\n");
                emit_special("<tool_response>");
                emit_literal("\n" + content + "\n");
                emit_special("</tool_response>");
                emit_literal("\n");
                if (!next_is_tool) emit_special("<|im_end|>\n");
            }
        }
        emit_special("<|im_start|>assistant\n<think>");
        if (effort == "off") {
            emit_special("</think>");
        }
        return segs;
    }

    static std::string chat_extract_text(const json::Value& v) {
        if (v.is_string()) return v.as_str();
        std::string out;
        if (v.is_array()) {
            for (const auto& p : v.arr) {
                if (p.is_string()) out += p.as_str();
                else if (p.is_object() && p.contains("text") && p["text"].is_string()) out += p["text"].as_str();
            }
        }
        return out;
    }

    // Thinking switch shared by the generic templates: reasoning_effort none/off or enable_thinking=false.
    static bool chat_thinking_enabled(const json::Value& req) {
        bool on = true;
        if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            const std::string& re = req["reasoning_effort"].as_str();
            if (re == "none" || re == "off") on = false;
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (ctk.contains("enable_thinking")) on = ctk["enable_thinking"].as_bool(true);
        }
        return on;
    }

    // Qwen2/2.5/3/3.5 ChatML. think_mode: 0 none, 1 Qwen3 (empty think block when disabled),
    // 2 Qwen3.5 (prompt opens "<think>\n" when enabled).
    static std::vector<ChatSegment> render_chatml_segments(const json::Value& req, int think_mode) {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, true}); };
        auto lit = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, false}); };
        const auto& msgs = req["messages"];
        bool has_tools = req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();
        size_t first = 0;
        std::string sys;
        if (!msgs.arr.empty() && msgs.arr[0]["role"].is_string() &&
            (msgs.arr[0]["role"].as_str() == "system" || msgs.arr[0]["role"].as_str() == "developer")) {
            sys = chat_extract_text(msgs.arr[0]["content"]);
            first = 1;
        }
        if (!sys.empty() || has_tools) {
            sp("<|im_start|>system\n");
            lit(sys);
            if (has_tools) {
                lit(std::string(sys.empty() ? "" : "\n\n") +
                    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>");
                for (const auto& t : req["tools"].arr) lit("\n" + json::dump(t));
                lit("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                    "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, "
                    "\"arguments\": <args-json-object>}\n</tool_call>");
            }
            sp("<|im_end|>\n");
        }
        for (size_t mi = first; mi < msgs.arr.size(); ++mi) {
            const auto& m = msgs.arr[mi];
            std::string role = m["role"].as_str();
            if (role == "developer") role = "system";
            std::string content = m.contains("content") ? chat_extract_text(m["content"]) : "";
            if (role == "system" || role == "user") {
                sp("<|im_start|>" + role + "\n");
                lit(content);
                sp("<|im_end|>\n");
            } else if (role == "assistant") {
                sp("<|im_start|>assistant\n");
                lit(content);
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"].arr) {
                        const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                        if (!fn.contains("name") || !fn["name"].is_string()) continue;
                        std::string args = "{}";
                        if (fn.contains("arguments")) {
                            args = fn["arguments"].is_string() ? fn["arguments"].as_str() : json::dump(fn["arguments"]);
                        }
                        lit("\n");
                        sp("<tool_call>");
                        lit("\n{\"name\": " + json::escape_str(fn["name"].as_str()) + ", \"arguments\": " + args + "}\n");
                        sp("</tool_call>");
                    }
                }
                sp("<|im_end|>\n");
            } else if (role == "tool") {
                bool prev_tool = (mi > first && msgs.arr[mi - 1]["role"].as_str() == "tool");
                bool next_tool = (mi + 1 < msgs.arr.size() && msgs.arr[mi + 1]["role"].as_str() == "tool");
                if (!prev_tool) sp("<|im_start|>user");
                lit("\n");
                sp("<tool_response>");
                lit("\n" + content + "\n");
                sp("</tool_response>");
                if (!next_tool) sp("<|im_end|>\n");
            }
        }
        sp("<|im_start|>assistant\n");
        bool think = chat_thinking_enabled(req);
        if (think_mode == 2) {
            if (think) { sp("<think>"); lit("\n"); }
            else { sp("<think>"); lit("\n\n"); sp("</think>"); lit("\n\n"); }
        } else if (think_mode == 1 && !think) {
            sp("<think>"); lit("\n\n"); sp("</think>"); lit("\n\n");
        }
        return segs;
    }

    // DeepSeek-R1 / R1-Distill: {bos}{system}<｜User｜>u<｜Assistant｜>a<｜end▁of▁sentence｜>...<｜Assistant｜><think>\n
    std::vector<ChatSegment> render_deepseek_r1_segments(const json::Value& req) const {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, true}); };
        auto lit = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, false}); };
        const std::string bar = "\xEF\xBD\x9C", us = "\xE2\x96\x81";
        const std::string user_tag = "<" + bar + "User" + bar + ">";
        const std::string asst_tag = "<" + bar + "Assistant" + bar + ">";
        const std::string eos_tag = "<" + bar + "end" + us + "of" + us + "sentence" + bar + ">";
        sp(bos_text);
        const auto& msgs = req["messages"];
        for (const auto& m : msgs.arr) {
            std::string role = m["role"].as_str();
            if (role == "system" || role == "developer") lit(chat_extract_text(m["content"]));
        }
        for (const auto& m : msgs.arr) {
            std::string role = m["role"].as_str();
            std::string content = m.contains("content") ? chat_extract_text(m["content"]) : "";
            if (role == "user" || role == "tool") {
                sp(user_tag);
                lit(content);
            } else if (role == "assistant") {
                // R1 drops prior reasoning from history (strip anything up to </think>).
                size_t te = content.find("</think>");
                if (te != std::string::npos) content = content.substr(te + 8);
                sp(asst_tag);
                lit(content);
                sp(eos_tag);
            }
        }
        sp(asst_tag);
        if (chat_thinking_enabled(req)) { sp("<think>"); lit("\n"); }
        else { sp("<think>"); lit("\n\n"); sp("</think>"); lit("\n\n"); }
        return segs;
    }

    // Llama 3.x: <|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>...
    std::vector<ChatSegment> render_llama3_segments(const json::Value& req) const {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, true}); };
        auto lit = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, false}); };
        sp(bos_text);
        for (const auto& m : req["messages"].arr) {
            std::string role = m["role"].as_str();
            if (role == "developer") role = "system";
            if (role == "tool") role = "ipython";
            sp("<|start_header_id|>");
            lit(role);
            sp("<|end_header_id|>");
            lit("\n\n" + (m.contains("content") ? chat_extract_text(m["content"]) : std::string()));
            sp("<|eot_id|>");
        }
        sp("<|start_header_id|>");
        lit("assistant");
        sp("<|end_header_id|>");
        lit("\n\n");
        return segs;
    }

    std::vector<int32_t> encode_chat(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) const {
        std::vector<int32_t> ids;
        const auto segs = (chat_template == ChatTemplate::Qwen4) ? render_qwen4_chat_segments(req)
            : (chat_template == ChatTemplate::ChatML) ? render_chatml_segments(req, chatml_think_mode)
            : (chat_template == ChatTemplate::DeepSeekR1) ? render_deepseek_r1_segments(req)
            : (chat_template == ChatTemplate::Llama3) ? render_llama3_segments(req)
            : render_chat_segments(req, image_token_counts);
        for (const auto& seg : segs) {
            encode_into(seg.text, ids, seg.allow_special);
        }
        return ids;
    }
};

inline std::string extract_complete_utf8_prefix(std::string& pending) {
    if (pending.empty()) return "";
    size_t n = pending.size();
    size_t i = n - 1;
    size_t cont = 0;
    while (i > 0 && cont < 3 && (static_cast<unsigned char>(pending[i]) & 0xC0u) == 0x80u) {
        --i;
        ++cont;
    }
    unsigned char lead = static_cast<unsigned char>(pending[i]);
    size_t expected = 1;
    if ((lead & 0x80u) == 0x00u) expected = 1;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4;
    else expected = 1;

    size_t avail = n - i;
    if (avail < expected) {
        std::string out = pending.substr(0, i);
        pending.erase(0, i);
        return out;
    }
    std::string out = std::move(pending);
    pending.clear();
    return out;
}

inline bool parse_qwen4_xml_tool(const std::string& raw, std::string& fname, std::string& fargs,
                                 const json::Value* tools = nullptr) {
    auto trim_ws = [](std::string s) -> std::string {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return "";
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };
    size_t fpos = raw.find("<function=");
    if (fpos == std::string::npos) return false;
    size_t fend = raw.find('>', fpos + 10);
    if (fend == std::string::npos) return false;
    fname = trim_ws(raw.substr(fpos + 10, fend - (fpos + 10)));
    if (fname.empty()) return false;

    const json::Value* params_root = nullptr;
    const json::Value* props = nullptr;
    if (tools && tools->is_array()) {
        for (const auto& t : tools->arr) {
            if (!t.is_object()) continue;
            const json::Value* fn = t.contains("function") && t["function"].is_object() ? &t["function"] : &t;
            if (fn->contains("name") && (*fn)["name"].is_string() && (*fn)["name"].as_str() == fname) {
                if (fn->contains("parameters") && (*fn)["parameters"].is_object()) {
                    params_root = &(*fn)["parameters"];
                    if (params_root->contains("properties") && (*params_root)["properties"].is_object()) {
                        props = &(*params_root)["properties"];
                    }
                }
                break;
            }
        }
    }

    auto is_strict_json_number = [](const std::string& s) -> bool {
        if (s.empty()) return false;
        size_t i = 0, n = s.size();
        if (s[i] == '-') {
            ++i;
            if (i == n) return false;
        }
        if (s[i] == '0') {
            ++i;
            if (i < n && s[i] >= '0' && s[i] <= '9') return false;
        } else if (s[i] >= '1' && s[i] <= '9') {
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        } else {
            return false;
        }
        if (i < n && s[i] == '.') {
            ++i;
            if (i == n || s[i] < '0' || s[i] > '9') return false;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
            if (i == n || s[i] < '0' || s[i] > '9') return false;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        return i == n;
    };

    json::Value args_obj;
    args_obj.type = json::Value::Object;
    size_t cur = fend + 1;
    bool found_fn_close = false;
    while (cur < raw.size()) {
        while (cur < raw.size() && (raw[cur] == ' ' || raw[cur] == '\t' || raw[cur] == '\r' || raw[cur] == '\n')) {
            ++cur;
        }
        if (cur >= raw.size()) break;
        if (raw.compare(cur, 11, "</function>") == 0) {
            size_t tail = cur + 11;
            while (tail < raw.size() && (raw[tail] == ' ' || raw[tail] == '\t' || raw[tail] == '\r' || raw[tail] == '\n')) {
                ++tail;
            }
            if (tail != raw.size()) return false;
            found_fn_close = true;
            break;
        }
        if (raw.compare(cur, 11, "<parameter=") != 0) {
            return false;
        }
        size_t pend = raw.find('>', cur + 11);
        if (pend == std::string::npos) return false;
        std::string pkey = trim_ws(raw.substr(cur + 11, pend - (cur + 11)));
        size_t vstart = pend + 1;
        size_t pclose = std::string::npos;
        size_t search_pos = vstart;
        while (true) {
            size_t cand = raw.find("</parameter>", search_pos);
            if (cand == std::string::npos) break;
            size_t after = cand + 12;
            while (after < raw.size() && (raw[after] == ' ' || raw[after] == '\t' || raw[after] == '\r' || raw[after] == '\n')) {
                ++after;
            }
            if (after < raw.size()) {
                if (raw.compare(after, 11, "<parameter=") == 0) {
                    pclose = cand;
                    break;
                }
                if (raw.compare(after, 11, "</function>") == 0) {
                    size_t tail = after + 11;
                    while (tail < raw.size() && (raw[tail] == ' ' || raw[tail] == '\t' || raw[tail] == '\r' || raw[tail] == '\n')) {
                        ++tail;
                    }
                    if (tail == raw.size()) {
                        pclose = cand;
                        break;
                    }
                }
            }
            search_pos = cand + 12;
        }
        if (pclose == std::string::npos) return false;
        std::string pval = raw.substr(vstart, pclose - vstart);
        if (pval.size() >= 2 && pval[0] == '\r' && pval[1] == '\n') pval.erase(0, 2);
        else if (!pval.empty() && pval[0] == '\n') pval.erase(0, 1);
        if (pval.size() >= 2 && pval[pval.size() - 2] == '\r' && pval.back() == '\n') pval.erase(pval.size() - 2);
        else if (!pval.empty() && pval.back() == '\n') pval.pop_back();

        if (!pkey.empty()) {
            bool schema_string = false;
            bool schema_nullable = false;
            if (props && props->contains(pkey) && (*props)[pkey].is_object()) {
                auto resolve_ref = [&](const std::string& ref) -> const json::Value* {
                    if (!params_root || ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return nullptr;
                    const json::Value* cur_v = params_root;
                    size_t pos = 2;
                    while (pos < ref.size()) {
                        size_t slash = ref.find('/', pos);
                        std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
                        if (!cur_v->is_object() || !cur_v->contains(seg)) return nullptr;
                        cur_v = &(*cur_v)[seg];
                        if (slash == std::string::npos) break;
                        pos = slash + 1;
                    }
                    return cur_v;
                };
                auto inspect_schema = [&](auto& self, const json::Value& sch, bool& has_str, bool& has_null, int depth) -> bool {
                    if (!sch.is_object() || depth > 8) return false;
                    if (sch.contains("$ref") && sch["$ref"].is_string()) {
                        const json::Value* target = resolve_ref(sch["$ref"].as_str());
                        return target ? self(self, *target, has_str, has_null, depth + 1) : false;
                    }
                    if (sch.contains("type")) {
                        const auto& pt = sch["type"];
                        if (pt.is_string()) {
                            if (pt.as_str() == "string") { has_str = true; return true; }
                            if (pt.as_str() == "null") { has_null = true; return true; }
                            return false;
                        }
                        if (pt.is_array() && !pt.arr.empty()) {
                            for (const auto& item : pt.arr) {
                                if (!item.is_string()) return false;
                                if (item.as_str() == "string") has_str = true;
                                else if (item.as_str() == "null") has_null = true;
                                else return false;
                            }
                            return true;
                        }
                        return false;
                    }
                    const json::Value* branches = nullptr;
                    if (sch.contains("anyOf") && sch["anyOf"].is_array()) branches = &sch["anyOf"];
                    else if (sch.contains("oneOf") && sch["oneOf"].is_array()) branches = &sch["oneOf"];
                    if (branches && !branches->arr.empty()) {
                        for (const auto& br : branches->arr) {
                            if (!self(self, br, has_str, has_null, depth + 1)) return false;
                        }
                        return true;
                    }
                    return false;
                };
                bool has_str = false, has_null = false;
                if (inspect_schema(inspect_schema, (*props)[pkey], has_str, has_null, 0) && has_str) {
                    schema_string = true;
                    schema_nullable = has_null;
                }
            }
            json::Value jv;
            bool parsed_json = false;
            std::string trimmed = trim_ws(pval);
            if (schema_string) {
                if (schema_nullable && trimmed == "null") {
                    jv = json::Value{json::Value::Null, false, 0, ""};
                    parsed_json = true;
                }
            } else {
                if (trimmed == "true") {
                    jv = json::Value{json::Value::Bool, true, 0, ""};
                    parsed_json = true;
                } else if (trimmed == "false") {
                    jv = json::Value{json::Value::Bool, false, 0, ""};
                    parsed_json = true;
                } else if (trimmed == "null") {
                    jv = json::Value{json::Value::Null, false, 0, ""};
                    parsed_json = true;
                } else if (!trimmed.empty() && (trimmed[0] == '{' || trimmed[0] == '[')) {
                    try {
                        jv = json::parse(trimmed);
                        parsed_json = true;
                    } catch (...) {}
                } else if (is_strict_json_number(trimmed)) {
                    try {
                        jv = json::parse(trimmed);
                        if (jv.is_number()) parsed_json = true;
                    } catch (...) {}
                }
            }
            if (!parsed_json) {
                jv = json::Value{json::Value::String, false, 0, pval};
            }
            args_obj.obj[pkey] = std::move(jv);
        }
        cur = pclose + 12;
    }
    if (!found_fn_close) return false;
    fargs = json::dump(args_obj);
    return true;
}

} // namespace ink
