#pragma once
// Official DeepSeek-V4 chat prompt encoder & DSML completion parser.
//
// Faithful C++20 port of `encoding/encoding_dsv4.py` from `deepseek-ai/DeepSeek-V4-Flash-0731`:
//   - Special tokens: <｜begin▁of▁sentence｜>, <｜end▁of▁sentence｜>, <｜User｜>, <｜Assistant｜>,
//     <｜latest_reminder｜>, <think>, </think>, ｜DSML｜, <tool_result>
//   - Thinking / chat modes, drop_thinking, reasoning_effort ("low", "high", "max")
//   - OpenAI tool message merging into user content_blocks & call-order sorting
//   - DSML tool call encoding & completion parsing
#include "json.hpp"
#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {
namespace dsv4_encoding {

inline constexpr const char* kBosToken            = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
inline constexpr const char* kEosToken            = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
inline constexpr const char* kThinkingStartToken  = "<think>";
inline constexpr const char* kThinkingEndToken    = "</think>";
inline constexpr const char* kDsmlToken           = "\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
inline constexpr const char* kUserSpToken         = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
inline constexpr const char* kAssistantSpToken    = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
inline constexpr const char* kLatestReminderToken = "<\xEF\xBD\x9C" "latest_reminder\xEF\xBD\x9C>";

inline std::string task_sp_token(const std::string& task) {
    if (task == "action")    return "<\xEF\xBD\x9C" "action\xEF\xBD\x9C>";
    if (task == "query")     return "<\xEF\xBD\x9C" "query\xEF\xBD\x9C>";
    if (task == "authority") return "<\xEF\xBD\x9C" "authority\xEF\xBD\x9C>";
    if (task == "domain")    return "<\xEF\xBD\x9C" "domain\xEF\xBD\x9C>";
    if (task == "title")     return "<\xEF\xBD\x9C" "title\xEF\xBD\x9C>";
    if (task == "read_url")  return "<\xEF\xBD\x9C" "read_url\xEF\xBD\x9C>";
    throw std::runtime_error("Invalid DeepSeek-V4 task: " + task);
}

inline std::string reasoning_effort_prompt(const std::string& effort) {
    if (effort.empty() || effort == "low") return "";
    if (effort == "high") {
        return "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
               "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n"
               "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";
    }
    if (effort == "max") {
        return "Reasoning Effort: Beyond maximum \xE2\x80\x94 exhaustive, relentless, and uncompromising.\n"
               "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n"
               "Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n";
    }
    throw std::runtime_error("Invalid DeepSeek-V4 reasoning_effort: " + effort);
}

inline std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

inline std::string json_dump(const json::Value& v) {
    switch (v.type) {
        case json::Value::Null: return "null";
        case json::Value::Bool: return v.b ? "true" : "false";
        case json::Value::Number: {
            if (std::isfinite(v.num) && std::floor(v.num) == v.num &&
                v.num >= -9007199254740992.0 && v.num <= 9007199254740992.0) {
                return std::to_string((int64_t)v.num);
            }
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.num);
            return buf;
        }
        case json::Value::String: return json_escape_str(v.str);
        case json::Value::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out += ", ";
                out += json_dump(v.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case json::Value::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& kv : v.obj) {
                if (!first) out += ", ";
                first = false;
                out += json_escape_str(kv.first);
                out += ": ";
                out += json_dump(kv.second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments; // JSON string
};

struct ContentBlock {
    std::string type;       // "text" | "tool_result"
    std::string text;
    std::string tool_use_id;
    std::string content;
};

struct Message {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::string task;
    bool has_task = false;
    bool wo_eos = false;
    bool has_content_blocks = false;
    std::vector<ContentBlock> content_blocks;
    std::vector<ToolCall> tool_calls;
    std::vector<std::string> tool_schemas_json; // already-serialized function JSON objects
    std::string response_format_json;
};

struct ParsedCompletion {
    std::string content;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
};

inline std::string render_tools(const std::vector<std::string>& tool_schemas_json) {
    std::string schemas;
    for (size_t i = 0; i < tool_schemas_json.size(); ++i) {
        if (i > 0) schemas.push_back('\n');
        schemas += tool_schemas_json[i];
    }
    const std::string d = kDsmlToken;
    return "## Tools\n\n"
           "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<" + d + "tool_calls>\" block like the following:\n\n"
           "<" + d + "tool_calls>\n"
           "<" + d + "invoke name=\"$TOOL_NAME\">\n"
           "<" + d + "parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</" + d + "parameter>\n"
           "...\n"
           "</" + d + "invoke>\n"
           "<" + d + "invoke name=\"$TOOL_NAME2\">\n"
           "...\n"
           "</" + d + "invoke>\n"
           "</" + d + "tool_calls>\n\n"
           "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
           "If thinking_mode is enabled (triggered by " + std::string(kThinkingStartToken) + "), you MUST output your complete reasoning inside " + std::string(kThinkingStartToken) + "..." + std::string(kThinkingEndToken) + " BEFORE any tool calls or final response.\n\n"
           "Otherwise, output directly after " + std::string(kThinkingEndToken) + " with tool calls or final response.\n\n"
           "### Available Tool Schemas\n\n" +
           schemas +
           "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
}

inline std::string encode_arguments_to_dsml(const ToolCall& tc) {
    const std::string d = kDsmlToken;
    json::Value args;
    bool parsed_obj = false;
    try {
        args = json::parse(tc.arguments);
        parsed_obj = args.is_object();
    } catch (...) {
        parsed_obj = false;
    }
    if (!parsed_obj) {
        return "<" + d + "parameter name=\"arguments\" string=\"true\">" + tc.arguments + "</" + d + "parameter>";
    }
    std::string out;
    bool first = true;
    for (const auto& kv : args.obj) {
        if (!first) out.push_back('\n');
        first = false;
        bool is_str = kv.second.is_string();
        std::string val = is_str ? kv.second.str : json_dump(kv.second);
        out += "<" + d + "parameter name=\"" + kv.first + "\" string=\"" + (is_str ? "true" : "false") + "\">" + val + "</" + d + "parameter>";
    }
    return out;
}

inline std::vector<Message> merge_tool_messages(const std::vector<Message>& messages) {
    std::vector<Message> merged;
    merged.reserve(messages.size());
    for (const auto& msg : messages) {
        if (msg.role == "tool") {
            ContentBlock tb;
            tb.type = "tool_result";
            tb.tool_use_id = msg.tool_call_id;
            tb.content = msg.content;
            if (!merged.empty() && merged.back().role == "user" && merged.back().has_content_blocks) {
                merged.back().content_blocks.push_back(std::move(tb));
            } else {
                Message u;
                u.role = "user";
                u.has_content_blocks = true;
                u.content_blocks.push_back(std::move(tb));
                merged.push_back(std::move(u));
            }
        } else if (msg.role == "user") {
            if (msg.has_content_blocks) {
                merged.push_back(msg);
            } else {
                ContentBlock tb;
                tb.type = "text";
                tb.text = msg.content;
                if (!merged.empty() && merged.back().role == "user" && merged.back().has_content_blocks && !merged.back().has_task) {
                    merged.back().content_blocks.push_back(std::move(tb));
                } else {
                    Message u = msg;
                    u.has_content_blocks = true;
                    u.content_blocks.clear();
                    u.content_blocks.push_back(std::move(tb));
                    merged.push_back(std::move(u));
                }
            }
        } else {
            merged.push_back(msg);
        }
    }
    return merged;
}

inline void sort_tool_results_by_call_order(std::vector<Message>& messages) {
    std::unordered_map<std::string, int> last_order;
    for (auto& msg : messages) {
        if (msg.role == "assistant" && !msg.tool_calls.empty()) {
            last_order.clear();
            for (size_t i = 0; i < msg.tool_calls.size(); ++i) {
                if (!msg.tool_calls[i].id.empty()) {
                    last_order[msg.tool_calls[i].id] = (int)i;
                }
            }
        } else if (msg.role == "user" && msg.has_content_blocks) {
            std::vector<ContentBlock> tblocks;
            for (const auto& b : msg.content_blocks) {
                if (b.type == "tool_result") tblocks.push_back(b);
            }
            if (tblocks.size() > 1 && !last_order.empty()) {
                std::stable_sort(tblocks.begin(), tblocks.end(), [&](const ContentBlock& a, const ContentBlock& b) {
                    auto ia = last_order.find(a.tool_use_id);
                    auto ib = last_order.find(b.tool_use_id);
                    int oa = (ia != last_order.end()) ? ia->second : 0;
                    int ob = (ib != last_order.end()) ? ib->second : 0;
                    return oa < ob;
                });
                size_t si = 0;
                for (auto& b : msg.content_blocks) {
                    if (b.type == "tool_result") b = tblocks[si++];
                }
            }
        }
    }
}

inline int find_last_user_index(const std::vector<Message>& messages) {
    for (int i = (int)messages.size() - 1; i >= 0; --i) {
        if (messages[(size_t)i].role == "user" || messages[(size_t)i].role == "developer") {
            return i;
        }
    }
    return -1;
}

inline std::vector<Message> drop_thinking_messages(const std::vector<Message>& messages) {
    const int last_user = find_last_user_index(messages);
    std::vector<Message> out;
    out.reserve(messages.size());
    for (int i = 0; i < (int)messages.size(); ++i) {
        const auto& m = messages[(size_t)i];
        bool keep = (m.role == "user" || m.role == "system" || m.role == "tool" ||
                     m.role == "latest_reminder" || m.role == "direct_search_results");
        if (keep || i >= last_user) {
            out.push_back(m);
        } else if (m.role == "assistant") {
            Message copy = m;
            copy.reasoning_content.clear();
            out.push_back(std::move(copy));
        }
    }
    return out;
}

inline std::string render_message(
    int index,
    const std::vector<Message>& messages,
    const std::string& thinking_mode,
    bool drop_thinking = true,
    const std::string& reasoning_effort = "low") {
    if (thinking_mode != "chat" && thinking_mode != "thinking") {
        throw std::runtime_error("Invalid DeepSeek-V4 thinking_mode: " + thinking_mode);
    }
    const auto& msg = messages.at((size_t)index);
    const int last_user_idx = find_last_user_index(messages);
    std::string prompt;

    if (index == 0 && thinking_mode == "thinking") {
        prompt += reasoning_effort_prompt(reasoning_effort);
    }

    if (msg.role == "system") {
        prompt += msg.content;
        if (!msg.tool_schemas_json.empty()) {
            prompt += "\n\n" + render_tools(msg.tool_schemas_json);
        }
        if (!msg.response_format_json.empty()) {
            prompt += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" + msg.response_format_json;
        }
    } else if (msg.role == "developer") {
        if (msg.content.empty()) throw std::runtime_error("Developer message requires non-empty content");
        prompt += kUserSpToken;
        prompt += msg.content;
        if (!msg.tool_schemas_json.empty()) {
            prompt += "\n\n" + render_tools(msg.tool_schemas_json);
        }
        if (!msg.response_format_json.empty()) {
            prompt += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" + msg.response_format_json;
        }
    } else if (msg.role == "user") {
        prompt += kUserSpToken;
        if (msg.has_content_blocks) {
            for (size_t i = 0; i < msg.content_blocks.size(); ++i) {
                if (i > 0) prompt += "\n\n";
                const auto& b = msg.content_blocks[i];
                if (b.type == "text") {
                    prompt += b.text;
                } else if (b.type == "tool_result") {
                    prompt += "<tool_result>" + b.content + "</tool_result>";
                } else {
                    prompt += "[Unsupported " + b.type + "]";
                }
            }
        } else {
            prompt += msg.content;
        }
    } else if (msg.role == "latest_reminder") {
        prompt += std::string(kLatestReminderToken) + msg.content;
    } else if (msg.role == "assistant") {
        std::string thinking_part;
        std::string tc_content;
        const std::string d = kDsmlToken;
        if (!msg.tool_calls.empty()) {
            std::string invokes;
            for (size_t i = 0; i < msg.tool_calls.size(); ++i) {
                if (i > 0) invokes.push_back('\n');
                invokes += "<" + d + "invoke name=\"" + msg.tool_calls[i].name + "\">\n" +
                           encode_arguments_to_dsml(msg.tool_calls[i]) + "\n</" + d + "invoke>";
            }
            tc_content = "\n\n<" + d + "tool_calls>\n" + invokes + "\n</" + d + "tool_calls>";
        }
        bool prev_has_task = (index > 0 && messages[(size_t)(index - 1)].has_task);
        if (thinking_mode == "thinking" && !prev_has_task) {
            if (!drop_thinking || index > last_user_idx) {
                thinking_part = msg.reasoning_content + kThinkingEndToken;
            }
        }
        prompt += thinking_part + msg.content + tc_content;
        if (!msg.wo_eos) prompt += kEosToken;
    } else {
        throw std::runtime_error("Unsupported DeepSeek-V4 message role: " + msg.role);
    }

    if (index + 1 < (int)messages.size()) {
        const auto& next_role = messages[(size_t)(index + 1)].role;
        if (next_role != "assistant" && next_role != "latest_reminder") {
            return prompt;
        }
    }

    if (msg.has_task) {
        std::string sp = task_sp_token(msg.task);
        if (msg.task != "action") {
            prompt += sp;
        } else {
            prompt += kAssistantSpToken;
            prompt += (thinking_mode != "thinking") ? kThinkingEndToken : kThinkingStartToken;
            prompt += sp;
        }
    } else if (msg.role == "user" || msg.role == "developer") {
        prompt += kAssistantSpToken;
        if (!drop_thinking && thinking_mode == "thinking") {
            prompt += kThinkingStartToken;
        } else if (drop_thinking && thinking_mode == "thinking" && index >= last_user_idx) {
            prompt += kThinkingStartToken;
        } else {
            prompt += kThinkingEndToken;
        }
    }
    return prompt;
}

inline std::string encode_messages(
    const std::vector<Message>& raw_messages,
    const std::string& thinking_mode = "thinking",
    bool drop_thinking = true,
    bool add_default_bos_token = true,
    const std::string& reasoning_effort = "low") {
    std::vector<Message> msgs = merge_tool_messages(raw_messages);
    sort_tool_results_by_call_order(msgs);

    bool effective_drop = drop_thinking;
    for (const auto& m : msgs) {
        if (!m.tool_schemas_json.empty()) {
            effective_drop = false;
            break;
        }
    }
    if (thinking_mode == "thinking" && effective_drop) {
        msgs = drop_thinking_messages(msgs);
    }

    std::string prompt = add_default_bos_token ? kBosToken : "";
    for (int i = 0; i < (int)msgs.size(); ++i) {
        prompt += render_message(i, msgs, thinking_mode, effective_drop, reasoning_effort);
    }
    return prompt;
}

inline ParsedCompletion parse_message_from_completion_text(
    const std::string& text,
    const std::string& thinking_mode = "thinking") {
    ParsedCompletion out;
    const std::string d = kDsmlToken;
    const std::string tc_start = "\n\n<" + d + "tool_calls";
    const std::string tc_end = "</" + d + "tool_calls>";
    const std::string invoke_open = "<" + d + "invoke";
    const std::string invoke_close = "</" + d + "invoke";
    const std::string param_open = "<" + d + "parameter";
    const std::string param_close = "/" + d + "parameter";

    auto read_until2 = [&](size_t& idx, const std::string& s0, const std::string& s1, std::string& out_stop) -> std::string {
        size_t p0 = s0.empty() ? std::string::npos : text.find(s0, idx);
        size_t p1 = s1.empty() ? std::string::npos : text.find(s1, idx);
        size_t best = std::string::npos;
        out_stop.clear();
        if (p0 != std::string::npos) { best = p0; out_stop = s0; }
        if (p1 != std::string::npos && (best == std::string::npos || p1 < best)) { best = p1; out_stop = s1; }
        if (best == std::string::npos) {
            std::string rem = text.substr(idx);
            idx = text.size();
            return rem;
        }
        std::string seg = text.substr(idx, best - idx);
        idx = best + out_stop.size();
        return seg;
    };

    size_t idx = 0;
    std::string stop;
    if (thinking_mode == "thinking") {
        out.reasoning_content = read_until2(idx, kThinkingEndToken, tc_start, stop);
        if (stop != kThinkingEndToken) {
            throw std::runtime_error("Invalid DeepSeek-V4 thinking completion: missing </think>");
        }
    }

    out.content = read_until2(idx, kEosToken, tc_start, stop);
    bool has_tc = (stop == tc_start);
    if (!has_tc && stop != kEosToken) {
        throw std::runtime_error("Invalid DeepSeek-V4 completion: missing EOS token");
    }

    if (has_tc) {
        while (idx < text.size()) {
            std::string sep = read_until2(idx, invoke_open, tc_end, stop);
            if (sep != ">\n") throw std::runtime_error("DSML tool call format error");
            if (stop == tc_end) break;
            if (stop.empty()) throw std::runtime_error("DSML missing closing tag");

            std::string name_hdr = read_until2(idx, param_open, invoke_close, stop);
            size_t q1 = name_hdr.find("name=\"");
            size_t q2 = (q1 != std::string::npos) ? name_hdr.find("\">\n", q1 + 6) : std::string::npos;
            if (q1 == std::string::npos || q2 == std::string::npos || q2 + 3 != name_hdr.size()) {
                throw std::runtime_error("DSML tool name format error");
            }
            ToolCall tc;
            tc.name = name_hdr.substr(q1 + 6, q2 - (q1 + 6));

            std::vector<std::pair<std::string, std::pair<std::string, bool>>> params;
            while (stop == param_open) {
                std::string pbody = read_until2(idx, param_close, "", stop);
                const std::string pfx = " name=\"";
                if (pbody.rfind(pfx, 0) != 0 || pbody.empty() || pbody.back() != '<') {
                    throw std::runtime_error("DSML parameter format error");
                }
                size_t mid = pbody.find("\" string=\"", pfx.size());
                if (mid == std::string::npos) throw std::runtime_error("DSML parameter missing string attr");
                std::string pname = pbody.substr(pfx.size(), mid - pfx.size());
                size_t gt = pbody.find("\">", mid + 10);
                if (gt == std::string::npos) throw std::runtime_error("DSML parameter missing >");
                std::string sflag = pbody.substr(mid + 10, gt - (mid + 10));
                if (sflag != "true" && sflag != "false") throw std::runtime_error("DSML bad string flag");
                std::string pval = pbody.substr(gt + 2, pbody.size() - (gt + 2) - 1);
                params.push_back({pname, {pval, sflag == "true"}});

                std::string tail = read_until2(idx, param_open, invoke_close, stop);
                if (tail != ">\n") throw std::runtime_error("DSML parameter tail error");
            }

            std::string args_json = "{";
            for (size_t i = 0; i < params.size(); ++i) {
                if (i > 0) args_json += ", ";
                args_json += json_escape_str(params[i].first) + ": ";
                args_json += params[i].second.second ? json_escape_str(params[i].second.first) : params[i].second.first;
            }
            args_json.push_back('}');
            tc.arguments = std::move(args_json);
            out.tool_calls.push_back(std::move(tc));
        }

        std::string trail = read_until2(idx, kEosToken, "", stop);
        if (!trail.empty() || stop != kEosToken) {
            throw std::runtime_error("Unexpected content after DSML tool calls");
        }
    }
    if (idx != text.size()) {
        throw std::runtime_error("Unexpected trailing text after DeepSeek-V4 EOS");
    }
    return out;
}

inline std::vector<ToolCall> parse_dsml_tool_calls_block(const std::string& raw) {
    std::vector<ToolCall> out;
    try {
        const std::string d = kDsmlToken;
        const std::string tc_open1 = "<" + d + "tool_calls>";
        const std::string tc_close1 = "</" + d + "tool_calls>";
        const std::string tc_open2 = "<" + d + "function_calls>";
        const std::string tc_close2 = "</" + d + "function_calls>";
        const std::string invoke_open = "<" + d + "invoke";
        const std::string invoke_close = "</" + d + "invoke>";
        const std::string param_open = "<" + d + "parameter";
        const std::string param_close = "</" + d + "parameter>";

        auto trim_ws = [](const std::string& str) -> std::string {
            size_t first = str.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) return "";
            size_t last = str.find_last_not_of(" \t\r\n");
            return str.substr(first, last - first + 1);
        };

        size_t start_pos = raw.find_first_not_of(" \t\r\n");
        if (start_pos == std::string::npos) return {};

        std::string close_tag;
        if (raw.compare(start_pos, tc_open1.size(), tc_open1) == 0) {
            start_pos += tc_open1.size();
            close_tag = tc_close1;
        } else if (raw.compare(start_pos, tc_open2.size(), tc_open2) == 0) {
            start_pos += tc_open2.size();
            close_tag = tc_close2;
        }

        size_t end_pos = raw.size();
        if (!close_tag.empty()) {
            size_t cpos = raw.rfind(close_tag);
            if (cpos == std::string::npos || cpos < start_pos) {
                return {};
            }
            size_t after_close = raw.find_first_not_of(" \t\r\n", cpos + close_tag.size());
            if (after_close != std::string::npos) {
                return {};
            }
            end_pos = cpos;
        } else {
            size_t cpos1 = raw.rfind(tc_close1);
            if (cpos1 != std::string::npos) {
                size_t after = raw.find_first_not_of(" \t\r\n", cpos1 + tc_close1.size());
                if (after == std::string::npos) {
                    end_pos = cpos1;
                }
            } else {
                size_t cpos2 = raw.rfind(tc_close2);
                if (cpos2 != std::string::npos) {
                    size_t after = raw.find_first_not_of(" \t\r\n", cpos2 + tc_close2.size());
                    if (after == std::string::npos) {
                        end_pos = cpos2;
                    }
                }
            }
        }

        size_t idx = start_pos;
        while (idx < end_pos) {
            while (idx < end_pos && (raw[idx] == ' ' || raw[idx] == '\t' || raw[idx] == '\r' || raw[idx] == '\n')) {
                ++idx;
            }
            if (idx >= end_pos) break;

            if (raw.compare(idx, invoke_open.size(), invoke_open) != 0) {
                return {};
            }
            idx += invoke_open.size();
            if (idx >= end_pos || (raw[idx] != ' ' && raw[idx] != '\t' && raw[idx] != '\r' && raw[idx] != '\n')) {
                return {};
            }
            size_t tag_end = raw.find('>', idx);
            if (tag_end == std::string::npos || tag_end >= end_pos) return {};
            std::string invoke_attr = trim_ws(raw.substr(idx, tag_end - idx));
            idx = tag_end + 1;

            if (invoke_attr.rfind("name=\"", 0) != 0 || invoke_attr.back() != '"' || invoke_attr.size() < 7) {
                return {};
            }
            std::string func_name = invoke_attr.substr(6, invoke_attr.size() - 7);
            if (func_name.empty() || func_name.find('"') != std::string::npos) return {};

            std::vector<std::pair<std::string, std::pair<std::string, bool>>> params;
            while (true) {
                while (idx < end_pos && (raw[idx] == ' ' || raw[idx] == '\t' || raw[idx] == '\r' || raw[idx] == '\n')) {
                    ++idx;
                }
                if (idx >= end_pos) return {};

                if (raw.compare(idx, invoke_close.size(), invoke_close) == 0) {
                    idx += invoke_close.size();
                    break;
                }

                if (raw.compare(idx, param_open.size(), param_open) != 0) {
                    return {};
                }
                idx += param_open.size();
                if (idx >= end_pos || (raw[idx] != ' ' && raw[idx] != '\t' && raw[idx] != '\r' && raw[idx] != '\n')) {
                    return {};
                }
                size_t p_tag_end = raw.find('>', idx);
                if (p_tag_end == std::string::npos || p_tag_end >= end_pos) return {};
                std::string p_attr = raw.substr(idx, p_tag_end - idx);
                idx = p_tag_end + 1;

                size_t n_pos = p_attr.find("name=\"");
                size_t s_pos = p_attr.find("string=\"");
                if (n_pos == std::string::npos || s_pos == std::string::npos) return {};

                size_t n_val_start = n_pos + 6;
                size_t n_val_end = p_attr.find('"', n_val_start);
                if (n_val_end == std::string::npos) return {};
                std::string pname = p_attr.substr(n_val_start, n_val_end - n_val_start);
                if (pname.empty() || pname.find('"') != std::string::npos) return {};

                size_t s_val_start = s_pos + 8;
                size_t s_val_end = p_attr.find('"', s_val_start);
                if (s_val_end == std::string::npos) return {};
                std::string sflag = p_attr.substr(s_val_start, s_val_end - s_val_start);
                if (sflag != "true" && sflag != "false") return {};

                for (size_t i = 0; i < p_attr.size(); ++i) {
                    if (i >= n_pos && i <= n_val_end) continue;
                    if (i >= s_pos && i <= s_val_end) continue;
                    if (p_attr[i] != ' ' && p_attr[i] != '\t' && p_attr[i] != '\r' && p_attr[i] != '\n') return {};
                }

                size_t p_end = raw.find(param_close, idx);
                if (p_end == std::string::npos || p_end > end_pos) return {};
                std::string pval = raw.substr(idx, p_end - idx);
                idx = p_end + param_close.size();

                bool is_str = (sflag == "true");
                if (!is_str) {
                    pval = trim_ws(pval);
                    if (pval.empty()) return {};
                }
                params.push_back({std::move(pname), {std::move(pval), is_str}});
            }

            std::string args_json = "{";
            for (size_t i = 0; i < params.size(); ++i) {
                if (i > 0) args_json += ", ";
                args_json += json_escape_str(params[i].first) + ": ";
                if (params[i].second.second) {
                    args_json += json_escape_str(params[i].second.first);
                } else {
                    args_json += params[i].second.first;
                }
            }
            args_json.push_back('}');

            ToolCall tc;
            tc.name = std::move(func_name);
            tc.arguments = std::move(args_json);
            out.push_back(std::move(tc));
        }

        while (idx < end_pos && (raw[idx] == ' ' || raw[idx] == '\t' || raw[idx] == '\r' || raw[idx] == '\n')) {
            ++idx;
        }
        if (idx != end_pos || out.empty()) return {};
    } catch (...) {
        return {};
    }
    return out;
}

struct DsmlStreamSplitter {
    struct ChunkResult {
        std::string content_out;
        std::vector<std::string> completed_tool_blocks;
    };

    DsmlStreamSplitter()
        : open1_("<" + std::string(kDsmlToken) + "tool_calls>"),
          open2_("<" + std::string(kDsmlToken) + "function_calls>"),
          close1_("</" + std::string(kDsmlToken) + "tool_calls>"),
          close2_("</" + std::string(kDsmlToken) + "function_calls>") {}

    ChunkResult feed(const std::string& piece) {
        ChunkResult res;
        if (piece.empty()) return res;

        if (in_tool_) {
            tool_buf_ += piece;
        } else {
            buf_ += piece;
        }

        while (true) {
            if (!in_tool_) {
                size_t pos1 = buf_.find(open1_);
                size_t pos2 = buf_.find(open2_);
                size_t open_pos = std::string::npos;
                size_t open_len = 0;
                if (pos1 != std::string::npos && (pos2 == std::string::npos || pos1 <= pos2)) {
                    open_pos = pos1;
                    open_len = open1_.size();
                } else if (pos2 != std::string::npos) {
                    open_pos = pos2;
                    open_len = open2_.size();
                }

                if (open_pos != std::string::npos) {
                    if (open_pos > 0) {
                        res.content_out.append(buf_, 0, open_pos);
                    }
                    in_tool_ = true;
                    std::string rem = buf_.substr(open_pos + open_len);
                    buf_.clear();
                    tool_buf_ = std::move(rem);
                    continue;
                } else {
                    size_t max_hold = 0;
                    size_t max_possible = std::min(buf_.size(), std::max(open1_.size(), open2_.size()) - 1);
                    for (size_t k = max_possible; k >= 1; --k) {
                        const char* suf = buf_.data() + (buf_.size() - k);
                        bool match1 = (k < open1_.size() && std::memcmp(suf, open1_.data(), k) == 0);
                        bool match2 = (k < open2_.size() && std::memcmp(suf, open2_.data(), k) == 0);
                        if (match1 || match2) {
                            max_hold = k;
                            break;
                        }
                    }
                    size_t emit_len = buf_.size() - max_hold;
                    if (emit_len > 0) {
                        res.content_out.append(buf_, 0, emit_len);
                        buf_.erase(0, emit_len);
                    }
                    break;
                }
            } else {
                size_t cpos1 = tool_buf_.find(close1_);
                size_t cpos2 = tool_buf_.find(close2_);
                size_t close_pos = std::string::npos;
                size_t close_len = 0;
                if (cpos1 != std::string::npos && (cpos2 == std::string::npos || cpos1 <= cpos2)) {
                    close_pos = cpos1;
                    close_len = close1_.size();
                } else if (cpos2 != std::string::npos) {
                    close_pos = cpos2;
                    close_len = close2_.size();
                }

                if (close_pos != std::string::npos) {
                    res.completed_tool_blocks.push_back(tool_buf_.substr(0, close_pos));
                    std::string rem = tool_buf_.substr(close_pos + close_len);
                    tool_buf_.clear();
                    in_tool_ = false;
                    buf_ = std::move(rem);
                    continue;
                } else {
                    break;
                }
            }
        }
        return res;
    }

    ChunkResult flush() {
        ChunkResult res;
        if (!in_tool_) {
            if (!buf_.empty()) {
                res.content_out = std::move(buf_);
                buf_.clear();
            }
        } else {
            if (!tool_buf_.empty()) {
                res.completed_tool_blocks.push_back(std::move(tool_buf_));
                tool_buf_.clear();
            }
        }
        in_tool_ = false;
        return res;
    }

    bool in_tool_block() const { return in_tool_; }

private:
    std::string open1_;
    std::string open2_;
    std::string close1_;
    std::string close2_;
    bool in_tool_ = false;
    std::string buf_;
    std::string tool_buf_;
};

} // namespace dsv4_encoding
} // namespace ink
