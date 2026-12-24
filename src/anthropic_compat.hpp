#pragma once
// Native Anthropic Messages API (/v1/messages), OpenAI /v1/completions (FIM/legacy),
// and OpenAI logprobs JSON helpers for WarpGrid — zero external dependencies.
#include "json.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ink {

inline std::string map_openai_error_to_anthropic_type(const std::string& err_type, int status) {
    if (err_type == "invalid_request_error" || err_type == "authentication_error" ||
        err_type == "permission_error" || err_type == "not_found_error" ||
        err_type == "request_too_large" || err_type == "rate_limit_error" ||
        err_type == "api_error" || err_type == "overloaded_error") {
        return err_type;
    }
    if (status == 503 || status == 529) return "overloaded_error";
    if (status == 429) return "rate_limit_error";
    if (status == 401) return "authentication_error";
    if (status == 403) return "permission_error";
    if (status == 404) return "not_found_error";
    if (status == 413) return "request_too_large";
    if (status >= 500 || err_type == "server_error") return "api_error";
    return "invalid_request_error";
}

inline std::string format_anthropic_error_json(const std::string& type, const std::string& message) {
    return std::string("{\"type\":\"error\",\"error\":{\"type\":") + json::escape_str(type) +
           ",\"message\":" + json::escape_str(message) + "}}";
}

inline std::string map_openai_finish_to_anthropic_stop(const std::string& finish_reason,
                                                       bool has_tool_calls,
                                                       bool stopped_by_sequence = false) {
    if (has_tool_calls || finish_reason == "tool_calls") return "tool_use";
    if (finish_reason == "length") return "max_tokens";
    if (stopped_by_sequence) return "stop_sequence";
    return "end_turn";
}

// Flatten Anthropic system field (string or array of {type:"text", text:...} blocks).
inline std::string extract_anthropic_text_blocks(const json::Value& v) {
    if (v.is_string()) return v.as_str();
    if (!v.is_array()) return "";
    std::string out;
    for (const auto& blk : v.arr) {
        if (blk.is_string()) {
            if (!out.empty()) out += "\n";
            out += blk.as_str();
        } else if (blk.is_object() && blk.contains("text") && blk["text"].is_string()) {
            if (!out.empty()) out += "\n";
            out += blk["text"].as_str();
        }
    }
    return out;
}

// Translate an Anthropic /v1/messages JSON request into an OpenAI /v1/chat/completions
// request object consumable by WarpGrid's shared Tokenizer & OpenAIServer pipeline.
inline bool translate_anthropic_to_openai_request(const json::Value& areq,
                                                  json::Value& out_oreq,
                                                  std::string& err_out,
                                                  std::string& err_param) {
    err_out.clear();
    err_param.clear();
    out_oreq = json::Value{};
    out_oreq.type = json::Value::Object;

    if (!areq.is_object()) {
        err_out = "request body must be a JSON object";
        return false;
    }
    if (!areq.contains("messages") || !areq["messages"].is_array() || areq["messages"].arr.empty()) {
        err_out = "'messages' must be a non-empty array";
        err_param = "messages";
        return false;
    }
    if (areq.contains("max_tokens")) {
        if (!areq["max_tokens"].is_number() || areq["max_tokens"].as_double(0.0) < 1.0) {
            err_out = "'max_tokens' must be an integer >= 1";
            err_param = "max_tokens";
            return false;
        }
        out_oreq["max_tokens"] = areq["max_tokens"];
    } else {
        // Anthropic requires max_tokens; default defensively only if absent? Spec requires it.
        err_out = "'max_tokens' is required for /v1/messages";
        err_param = "max_tokens";
        return false;
    }

    if (areq.contains("model")) out_oreq["model"] = areq["model"];
    if (areq.contains("stream")) out_oreq["stream"] = areq["stream"];
    if (areq.contains("temperature")) out_oreq["temperature"] = areq["temperature"];
    if (areq.contains("top_p")) out_oreq["top_p"] = areq["top_p"];
    if (areq.contains("top_k")) out_oreq["top_k"] = areq["top_k"];
    if (areq.contains("seed")) out_oreq["seed"] = areq["seed"];

    if (areq.contains("stop_sequences") && areq["stop_sequences"].is_array()) {
        out_oreq["stop"] = areq["stop_sequences"];
    }

    if (areq.contains("thinking") && areq["thinking"].is_object()) {
        const auto& th = areq["thinking"];
        std::string th_type = th.contains("type") && th["type"].is_string() ? th["type"].as_str() : "";
        if (th_type == "enabled" || th_type == "adaptive") {
            if (th.contains("budget_tokens") && th["budget_tokens"].is_number()) {
                out_oreq["thinking_budget"] = th["budget_tokens"];
            }
        } else if (th_type == "disabled") {
            json::Value kw;
            kw.type = json::Value::Object;
            kw["enable_thinking"] = json::Value{json::Value::Bool, false, 0, ""};
            out_oreq["chat_template_kwargs"] = std::move(kw);
        }
    }

    // Translate messages
    json::Value omsgs;
    omsgs.type = json::Value::Array;

    if (areq.contains("system") && !areq["system"].is_null()) {
        std::string sys_text = extract_anthropic_text_blocks(areq["system"]);
        if (!sys_text.empty()) {
            json::Value sm;
            sm["role"] = json::Value{json::Value::String, false, 0, "system"};
            sm["content"] = json::Value{json::Value::String, false, 0, std::move(sys_text)};
            omsgs.arr.push_back(std::move(sm));
        }
    }

    for (const auto& m : areq["messages"].arr) {
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) {
            err_out = "each message must be an object with a string 'role'";
            err_param = "messages";
            return false;
        }
        const std::string& role = m["role"].as_str();
        if (!m.contains("content")) {
            json::Value om;
            om["role"] = json::Value{json::Value::String, false, 0, role};
            om["content"] = json::Value{json::Value::String, false, 0, ""};
            omsgs.arr.push_back(std::move(om));
            continue;
        }
        const auto& content = m["content"];
        if (content.is_string()) {
            json::Value om;
            om["role"] = json::Value{json::Value::String, false, 0, role};
            om["content"] = content;
            omsgs.arr.push_back(std::move(om));
            continue;
        }
        if (!content.is_array()) {
            err_out = "message 'content' must be a string or an array of content blocks";
            err_param = "messages";
            return false;
        }

        if (role == "assistant") {
            std::string text_acc;
            std::string thinking_acc;
            json::Value tcs;
            tcs.type = json::Value::Array;
            for (const auto& blk : content.arr) {
                if (!blk.is_object()) continue;
                std::string btype = blk.contains("type") && blk["type"].is_string() ? blk["type"].as_str() : "";
                if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                    text_acc += blk["text"].as_str();
                } else if (btype == "thinking" && blk.contains("thinking") && blk["thinking"].is_string()) {
                    thinking_acc += blk["thinking"].as_str();
                } else if (btype == "tool_use") {
                    json::Value tc;
                    tc["id"] = json::Value{json::Value::String, false, 0,
                        blk.contains("id") && blk["id"].is_string() ? blk["id"].as_str() : "toolu_0"};
                    tc["type"] = json::Value{json::Value::String, false, 0, "function"};
                    tc["function"]["name"] = json::Value{json::Value::String, false, 0,
                        blk.contains("name") && blk["name"].is_string() ? blk["name"].as_str() : ""};
                    std::string args_json = blk.contains("input") ? json::dump(blk["input"]) : "{}";
                    tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, std::move(args_json)};
                    tcs.arr.push_back(std::move(tc));
                }
            }
            json::Value om;
            om["role"] = json::Value{json::Value::String, false, 0, "assistant"};
            om["content"] = json::Value{json::Value::String, false, 0, std::move(text_acc)};
            if (!thinking_acc.empty()) {
                om["reasoning_content"] = json::Value{json::Value::String, false, 0, std::move(thinking_acc)};
            }
            if (!tcs.arr.empty()) {
                om["tool_calls"] = std::move(tcs);
            }
            omsgs.arr.push_back(std::move(om));
        } else {
            // user message: may contain tool_result blocks (emitted as OpenAI role="tool" messages)
            // plus text / image blocks (emitted as OpenAI role="user" message).
            json::Value user_parts;
            user_parts.type = json::Value::Array;
            bool has_image = false;
            std::string plain_text;

            for (const auto& blk : content.arr) {
                if (!blk.is_object()) continue;
                std::string btype = blk.contains("type") && blk["type"].is_string() ? blk["type"].as_str() : "";
                if (btype == "tool_result") {
                    json::Value tm;
                    tm["role"] = json::Value{json::Value::String, false, 0, "tool"};
                    if (blk.contains("tool_use_id") && blk["tool_use_id"].is_string()) {
                        tm["tool_call_id"] = blk["tool_use_id"];
                    }
                    std::string res_txt;
                    if (blk.contains("content")) {
                        res_txt = extract_anthropic_text_blocks(blk["content"]);
                        if (res_txt.empty() && !blk["content"].is_string() && !blk["content"].is_null()) {
                            res_txt = json::dump(blk["content"]);
                        }
                    }
                    tm["content"] = json::Value{json::Value::String, false, 0, std::move(res_txt)};
                    omsgs.arr.push_back(std::move(tm));
                } else if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                    const std::string& t = blk["text"].as_str();
                    if (!plain_text.empty()) plain_text += "\n";
                    plain_text += t;
                    json::Value tp;
                    tp["type"] = json::Value{json::Value::String, false, 0, "text"};
                    tp["text"] = blk["text"];
                    user_parts.arr.push_back(std::move(tp));
                } else if (btype == "image" && blk.contains("source") && blk["source"].is_object()) {
                    const auto& src = blk["source"];
                    std::string stype = src.contains("type") && src["type"].is_string() ? src["type"].as_str() : "";
                    if (stype == "base64" && src.contains("data") && src["data"].is_string()) {
                        std::string mime = src.contains("media_type") && src["media_type"].is_string()
                                           ? src["media_type"].as_str() : "image/png";
                        json::Value ip;
                        ip["type"] = json::Value{json::Value::String, false, 0, "image_url"};
                        ip["image_url"]["url"] = json::Value{json::Value::String, false, 0,
                            "data:" + mime + ";base64," + src["data"].as_str()};
                        user_parts.arr.push_back(std::move(ip));
                        has_image = true;
                    }
                }
            }

            if (has_image) {
                json::Value um;
                um["role"] = json::Value{json::Value::String, false, 0, role};
                um["content"] = std::move(user_parts);
                omsgs.arr.push_back(std::move(um));
            } else if (!plain_text.empty() || omsgs.arr.empty()) {
                json::Value um;
                um["role"] = json::Value{json::Value::String, false, 0, role};
                um["content"] = json::Value{json::Value::String, false, 0, std::move(plain_text)};
                omsgs.arr.push_back(std::move(um));
            }
        }
    }

    if (omsgs.arr.empty()) {
        err_out = "'messages' produced no valid messages";
        err_param = "messages";
        return false;
    }
    out_oreq["messages"] = std::move(omsgs);

    // Translate Anthropic tools -> OpenAI function tools
    if (areq.contains("tools") && areq["tools"].is_array() && !areq["tools"].arr.empty()) {
        json::Value otools;
        otools.type = json::Value::Array;
        for (const auto& t : areq["tools"].arr) {
            if (!t.is_object() || !t.contains("name") || !t["name"].is_string()) continue;
            json::Value ot;
            ot["type"] = json::Value{json::Value::String, false, 0, "function"};
            ot["function"]["name"] = t["name"];
            if (t.contains("description") && t["description"].is_string()) {
                ot["function"]["description"] = t["description"];
            }
            if (t.contains("input_schema")) {
                ot["function"]["parameters"] = t["input_schema"];
            }
            otools.arr.push_back(std::move(ot));
        }
        if (!otools.arr.empty()) {
            out_oreq["tools"] = std::move(otools);
        }
    }

    if (areq.contains("tool_choice") && areq["tool_choice"].is_object()) {
        const auto& tc = areq["tool_choice"];
        std::string tct = tc.contains("type") && tc["type"].is_string() ? tc["type"].as_str() : "auto";
        if (tct == "auto" || tct == "none") {
            out_oreq["tool_choice"] = json::Value{json::Value::String, false, 0, tct};
        } else if (tct == "any") {
            out_oreq["tool_choice"] = json::Value{json::Value::String, false, 0, "required"};
        } else if (tct == "tool" && tc.contains("name") && tc["name"].is_string()) {
            json::Value otc;
            otc["type"] = json::Value{json::Value::String, false, 0, "function"};
            otc["function"]["name"] = tc["name"];
            out_oreq["tool_choice"] = std::move(otc);
        }
    }

    return true;
}

// Build a spec-compliant Anthropic /v1/messages non-streaming JSON response.
inline json::Value build_anthropic_message_response(const std::string& msg_id,
                                                    const std::string& served_name,
                                                    const std::string& full_content,
                                                    const std::string& full_reasoning,
                                                    const std::vector<json::Value>& tool_calls,
                                                    const std::string& finish_reason,
                                                    int prompt_len,
                                                    int completion_tokens,
                                                    int cached_tokens,
                                                    bool stopped_by_sequence = false,
                                                    const std::string& matched_stop_seq = "") {
    json::Value content;
    content.type = json::Value::Array;

    if (!full_reasoning.empty()) {
        json::Value tb;
        tb["type"] = json::Value{json::Value::String, false, 0, "thinking"};
        tb["thinking"] = json::Value{json::Value::String, false, 0, full_reasoning};
        content.arr.push_back(std::move(tb));
    }
    if (!full_content.empty() || (full_reasoning.empty() && tool_calls.empty())) {
        json::Value tb;
        tb["type"] = json::Value{json::Value::String, false, 0, "text"};
        tb["text"] = json::Value{json::Value::String, false, 0, full_content};
        content.arr.push_back(std::move(tb));
    }
    int tu_idx = 0;
    for (const auto& tc : tool_calls) {
        json::Value tub;
        tub["type"] = json::Value{json::Value::String, false, 0, "tool_use"};
        std::string tid = (tc.contains("id") && tc["id"].is_string() && !tc["id"].as_str().empty())
                              ? tc["id"].as_str()
                              : ("toolu_wg_" + std::to_string(tu_idx));
        tub["id"] = json::Value{json::Value::String, false, 0, tid};
        std::string fname;
        std::string fargs = "{}";
        if (tc.contains("function") && tc["function"].is_object()) {
            const auto& fn = tc["function"];
            if (fn.contains("name") && fn["name"].is_string()) fname = fn["name"].as_str();
            if (fn.contains("arguments") && fn["arguments"].is_string()) fargs = fn["arguments"].as_str();
        }
        tub["name"] = json::Value{json::Value::String, false, 0, fname};
        try {
            tub["input"] = json::parse(fargs);
        } catch (...) {
            json::Value fallback;
            fallback.type = json::Value::Object;
            fallback["raw"] = json::Value{json::Value::String, false, 0, fargs};
            tub["input"] = std::move(fallback);
        }
        content.arr.push_back(std::move(tub));
        ++tu_idx;
    }

    const std::string stop_reason =
        map_openai_finish_to_anthropic_stop(finish_reason, !tool_calls.empty(), stopped_by_sequence);

    json::Value resp;
    resp["id"] = json::Value{json::Value::String, false, 0, msg_id};
    resp["type"] = json::Value{json::Value::String, false, 0, "message"};
    resp["role"] = json::Value{json::Value::String, false, 0, "assistant"};
    resp["model"] = json::Value{json::Value::String, false, 0, served_name};
    resp["content"] = std::move(content);
    const int uncached_input = std::max(0, prompt_len - std::max(0, cached_tokens));
    resp["stop_reason"] = json::Value{json::Value::String, false, 0, stop_reason};
    if (stopped_by_sequence && !matched_stop_seq.empty()) {
        resp["stop_sequence"] = json::Value{json::Value::String, false, 0, matched_stop_seq};
    } else {
        resp["stop_sequence"] = json::Value{}; // null
    }
    resp["usage"]["input_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(uncached_input)};
    resp["usage"]["output_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(completion_tokens)};
    resp["usage"]["cache_read_input_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(std::max(0, cached_tokens))};
    return resp;
}

// Native Anthropic Messages API SSE event state machine.
// Emits: message_start -> content_block_start/delta/stop -> message_delta -> message_stop.
class AnthropicSseWriter {
    std::function<bool(const std::string&)> write_fn_;
    std::string msg_id_;
    std::string model_;
    int next_block_idx_ = 0;
    int open_block_idx_ = -1;
    std::string open_block_type_;
    bool started_ = false;

    bool emit_event(const char* ev, const std::string& data_json) {
        return write_fn_(std::string("event: ") + ev + "\ndata: " + data_json + "\n\n");
    }

    bool close_open_block() {
        if (open_block_idx_ < 0) return true;
        std::string payload = "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(open_block_idx_) + "}";
        open_block_idx_ = -1;
        open_block_type_.clear();
        return emit_event("content_block_stop", payload);
    }

    bool ensure_block(const char* btype) {
        if (open_block_idx_ >= 0 && open_block_type_ == btype) return true;
        if (!close_open_block()) return false;
        int idx = next_block_idx_++;
        open_block_idx_ = idx;
        open_block_type_ = btype;
        std::string block_json;
        if (std::string(btype) == "thinking") {
            block_json = "{\"type\":\"thinking\",\"thinking\":\"\"}";
        } else {
            block_json = "{\"type\":\"text\",\"text\":\"\"}";
        }
        return emit_event("content_block_start",
                          "{\"type\":\"content_block_start\",\"index\":" + std::to_string(idx) +
                          ",\"content_block\":" + block_json + "}");
    }

public:
    AnthropicSseWriter(std::function<bool(const std::string&)> write_fn,
                       std::string msg_id,
                       std::string model)
        : write_fn_(std::move(write_fn)), msg_id_(std::move(msg_id)), model_(std::move(model)) {}

    bool send_message_start(int input_tokens, int cached_tokens) {
        if (started_) return true;
        started_ = true;
        const int uncached_input = std::max(0, input_tokens - std::max(0, cached_tokens));
        std::string payload =
            "{\"type\":\"message_start\",\"message\":{\"id\":" + json::escape_str(msg_id_) +
            ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json::escape_str(model_) +
            ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
            std::to_string(uncached_input) + ",\"output_tokens\":0,\"cache_read_input_tokens\":" +
            std::to_string(std::max(0, cached_tokens)) + "}}}";
        return emit_event("message_start", payload);
    }

    bool send_thinking_delta(const std::string& text) {
        if (text.empty()) return true;
        if (!ensure_block("thinking")) return false;
        std::string payload =
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(open_block_idx_) +
            ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":" + json::escape_str(text) + "}}";
        return emit_event("content_block_delta", payload);
    }

    bool send_text_delta(const std::string& text) {
        if (text.empty()) return true;
        if (!ensure_block("text")) return false;
        std::string payload =
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(open_block_idx_) +
            ",\"delta\":{\"type\":\"text_delta\",\"text\":" + json::escape_str(text) + "}}";
        return emit_event("content_block_delta", payload);
    }

    bool send_tool_use_block(const json::Value& tc) {
        if (!close_open_block()) return false;
        int idx = next_block_idx_++;
        std::string tid = (tc.contains("id") && tc["id"].is_string() && !tc["id"].as_str().empty())
                              ? tc["id"].as_str()
                              : ("toolu_wg_" + std::to_string(idx));
        std::string fname;
        std::string fargs = "{}";
        if (tc.contains("function") && tc["function"].is_object()) {
            const auto& fn = tc["function"];
            if (fn.contains("name") && fn["name"].is_string()) fname = fn["name"].as_str();
            if (fn.contains("arguments") && fn["arguments"].is_string()) fargs = fn["arguments"].as_str();
        }
        std::string start_payload =
            "{\"type\":\"content_block_start\",\"index\":" + std::to_string(idx) +
            ",\"content_block\":{\"type\":\"tool_use\",\"id\":" + json::escape_str(tid) +
            ",\"name\":" + json::escape_str(fname) + ",\"input\":{}}}";
        if (!emit_event("content_block_start", start_payload)) return false;
        std::string delta_payload =
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(idx) +
            ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":" + json::escape_str(fargs) + "}}";
        if (!emit_event("content_block_delta", delta_payload)) return false;
        return emit_event("content_block_stop",
                          "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(idx) + "}");
    }

    bool send_message_done(const std::string& finish_reason, bool has_tool_calls,
                           int output_tokens, bool stopped_by_sequence = false,
                           const std::string& matched_stop_seq = "") {
        if (!close_open_block()) return false;
        const std::string sr = map_openai_finish_to_anthropic_stop(finish_reason, has_tool_calls, stopped_by_sequence);
        std::string ss_json = (stopped_by_sequence && !matched_stop_seq.empty())
                                  ? json::escape_str(matched_stop_seq)
                                  : "null";
        std::string delta_payload =
            "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":" + json::escape_str(sr) +
            ",\"stop_sequence\":" + ss_json + "},\"usage\":{\"output_tokens\":" + std::to_string(output_tokens) + "}}";
        if (!emit_event("message_delta", delta_payload)) return false;
        return emit_event("message_stop", "{\"type\":\"message_stop\"}");
    }
};

// Parse OpenAI /v1/completions prompt (string or single-element string array) + optional suffix/echo.
struct CompletionRequestInfo {
    std::string prompt;
    std::string suffix;
    bool echo = false;
    bool stream = false;
    bool include_usage = true;
};

inline bool parse_completion_request(const json::Value& req,
                                     CompletionRequestInfo& out,
                                     std::string& err_out,
                                     std::string& err_param) {
    err_out.clear();
    err_param.clear();
    out = CompletionRequestInfo{};
    if (!req.is_object() || !req.contains("prompt")) {
        err_out = "'prompt' is required";
        err_param = "prompt";
        return false;
    }
    const auto& pr = req["prompt"];
    if (pr.is_string()) {
        out.prompt = pr.as_str();
    } else if (pr.is_array()) {
        if (pr.arr.size() != 1 || !pr.arr[0].is_string()) {
            err_out = "'prompt' array must contain exactly 1 string (batch prompts not supported)";
            err_param = "prompt";
            return false;
        }
        out.prompt = pr.arr[0].as_str();
    } else {
        err_out = "'prompt' must be a string or a single-element array of strings";
        err_param = "prompt";
        return false;
    }
    if (req.contains("n") && !req["n"].is_null()) {
        if (!req["n"].is_number() || req["n"].as_double(0.0) != 1.0) {
            err_out = "'n' > 1 is not supported on /v1/completions";
            err_param = "n";
            return false;
        }
    }
    if (req.contains("suffix") && req["suffix"].is_string()) {
        out.suffix = req["suffix"].as_str();
    }
    if (req.contains("echo")) out.echo = req["echo"].as_bool(false);
    if (req.contains("stream")) out.stream = req["stream"].as_bool(false);
    if (req.contains("stream_options") && req["stream_options"].is_object() &&
        req["stream_options"].contains("include_usage")) {
        out.include_usage = req["stream_options"]["include_usage"].as_bool(true);
    }
    if (req.contains("max_tokens") && !req["max_tokens"].is_null()) {
        if (!req["max_tokens"].is_number() || req["max_tokens"].as_double(0.0) < 1.0) {
            err_out = "'max_tokens' must be an integer >= 1";
            err_param = "max_tokens";
            return false;
        }
    }
    return true;
}

inline json::Value build_completion_response(const std::string& served_name,
                                             const std::string& text,
                                             const std::string& finish_reason,
                                             int prompt_len,
                                             int completion_tokens,
                                             int cached_tokens) {
    const auto created_sec = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    json::Value choice;
    choice["text"] = json::Value{json::Value::String, false, 0, text};
    choice["index"] = json::Value{json::Value::Number, false, 0};
    choice["logprobs"] = json::Value{}; // null
    choice["finish_reason"] = json::Value{json::Value::String, false, 0, finish_reason};

    json::Value resp;
    resp["id"] = json::Value{json::Value::String, false, 0, "cmpl-warpgrid"};
    resp["object"] = json::Value{json::Value::String, false, 0, "text_completion"};
    resp["created"] = json::Value{json::Value::Number, false, static_cast<double>(created_sec)};
    resp["model"] = json::Value{json::Value::String, false, 0, served_name};
    resp["choices"].type = json::Value::Array;
    resp["choices"].arr.push_back(std::move(choice));
    resp["usage"]["prompt_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(prompt_len)};
    resp["usage"]["completion_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(completion_tokens)};
    resp["usage"]["total_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(prompt_len + completion_tokens)};
    resp["usage"]["prompt_tokens_details"]["cached_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(cached_tokens)};
    return resp;
}

inline std::string format_completion_sse_delta(const std::string& served_name, const std::string& text) {
    return "data: {\"id\":\"cmpl-warpgrid\",\"object\":\"text_completion\",\"model\":" +
           json::escape_str(served_name) + ",\"choices\":[{\"text\":" + json::escape_str(text) +
           ",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
}

inline std::string format_completion_sse_done(const std::string& served_name,
                                              const std::string& finish_reason,
                                              int prompt_len,
                                              int completion_tokens,
                                              int cached_tokens,
                                              bool include_usage = true) {
    std::string s = "data: {\"id\":\"cmpl-warpgrid\",\"object\":\"text_completion\",\"model\":" +
                    json::escape_str(served_name) + ",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":" +
                    json::escape_str(finish_reason) + "}]";
    if (include_usage) {
        s += ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_len) +
             ",\"completion_tokens\":" + std::to_string(completion_tokens) +
             ",\"total_tokens\":" + std::to_string(prompt_len + completion_tokens) +
             ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) + "}}";
    }
    s += "}\n\ndata: [DONE]\n\n";
    return s;
}

// Replace any invalid UTF-8 byte sequences with U+FFFD so serialized JSON is always valid UTF-8.
inline std::string sanitize_utf8_for_json(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size() &&
                   (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 && c >= 0xC2) {
            out.append(s, i, 2);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size() &&
                   (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80) {
            out.append(s, i, 3);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size() &&
                   (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80 &&
                   (static_cast<unsigned char>(s[i + 3]) & 0xC0) == 0x80 && c <= 0xF4) {
            out.append(s, i, 4);
            i += 4;
        } else {
            out.append("\xEF\xBF\xBD"); // U+FFFD replacement char
            ++i;
        }
    }
    return out;
}

inline json::Value string_to_utf8_bytes_json(const std::string& s) {
    json::Value arr;
    arr.type = json::Value::Array;
    arr.arr.reserve(s.size());
    for (unsigned char c : s) {
        arr.arr.push_back(json::Value{json::Value::Number, false, static_cast<double>(c), ""});
    }
    return arr;
}

// Build OpenAI chat.completion `choices[0].logprobs` JSON object from collected TokenLogprobEntry list.
template <typename DecodeFn>
inline json::Value build_openai_logprobs_json(const std::vector<TokenLogprobEntry>& entries,
                                              DecodeFn&& decode_token) {
    json::Value content;
    content.type = json::Value::Array;
    for (const auto& e : entries) {
        const std::string raw_tok = decode_token(e.token_id);
        json::Value item;
        item["token"] = json::Value{json::Value::String, false, 0, sanitize_utf8_for_json(raw_tok)};
        item["logprob"] = json::Value{json::Value::Number, false, static_cast<double>(e.logprob)};
        item["bytes"] = string_to_utf8_bytes_json(raw_tok);
        json::Value top;
        top.type = json::Value::Array;
        for (const auto& kv : e.top) {
            const std::string raw_alt = decode_token(kv.first);
            json::Value t;
            t["token"] = json::Value{json::Value::String, false, 0, sanitize_utf8_for_json(raw_alt)};
            t["logprob"] = json::Value{json::Value::Number, false, static_cast<double>(kv.second)};
            t["bytes"] = string_to_utf8_bytes_json(raw_alt);
            top.arr.push_back(std::move(t));
        }
        item["top_logprobs"] = std::move(top);
        content.arr.push_back(std::move(item));
    }
    json::Value out;
    out["content"] = std::move(content);
    return out;
}

} // namespace ink
