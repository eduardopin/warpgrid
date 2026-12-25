#pragma once
// Zero-dependency C++20 Jinja2 subset renderer for Hugging Face `chat_template` strings.
//
// Supports the core Jinja constructs used by real Hugging Face model templates
// (ChatML / Qwen, Llama 3, DeepSeek, Gemma, Mistral):
//   - Variables & member/index access: {{ msg.role }}, {{ msg['content'] }}, {{ tools[0].function.name }}
//   - Conditionals: {% if ... %}, {% elif ... %}, {% else %}, {% endif %}
//   - Loops: {% for x in seq %} ... {% endfor %} with loop.first, loop.last, loop.index, loop.index0, loop.length
//   - Assignments: {% set x = expr %}
//   - Operators: ==, !=, <, <=, >, >=, in, not in, is defined, is not defined, is none, and, or, not, +, ~
//   - Filters: | trim, | lower, | upper, | length, | tojson
//   - Whitespace control: {%-, -%}, {{-, -}}
//   - Safe bounded recursion & iteration limits (never hangs on malformed templates).
#include "json.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {

namespace jinja_detail {

inline std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

inline std::string rtrim_ws(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

inline std::string ltrim_ws(std::string s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    return s.substr(a);
}

inline bool is_truthy(const json::Value& v) {
    switch (v.type) {
        case json::Value::Null: return false;
        case json::Value::Bool: return v.b;
        case json::Value::Number: return v.num != 0.0;
        case json::Value::String: return !v.str.empty();
        case json::Value::Array: return !v.arr.empty();
        case json::Value::Object: return !v.obj.empty();
    }
    return false;
}

inline std::string value_to_str(const json::Value& v) {
    switch (v.type) {
        case json::Value::Null: return "";
        case json::Value::Bool: return v.b ? "true" : "false";
        case json::Value::Number: {
            long long iv = static_cast<long long>(v.num);
            if (static_cast<double>(iv) == v.num) return std::to_string(iv);
            std::ostringstream oss;
            oss << v.num;
            return oss.str();
        }
        case json::Value::String: return v.str;
        case json::Value::Array:
        case json::Value::Object:
            return json::dump(v);
    }
    return "";
}

inline bool values_equal(const json::Value& a, const json::Value& b) {
    if (a.type != b.type) {
        if (a.is_null() && b.is_null()) return true;
        return false;
    }
    switch (a.type) {
        case json::Value::Null: return true;
        case json::Value::Bool: return a.b == b.b;
        case json::Value::Number: return a.num == b.num;
        case json::Value::String: return a.str == b.str;
        case json::Value::Array:
        case json::Value::Object:
            return json::dump(a) == json::dump(b);
    }
    return false;
}

struct Scope {
    std::vector<std::unordered_map<std::string, json::Value>> frames;

    Scope() { frames.emplace_back(); }

    void push() { frames.emplace_back(); }
    void pop() { if (frames.size() > 1) frames.pop_back(); }

    void set(const std::string& name, json::Value val) {
        frames.back()[name] = std::move(val);
    }

    const json::Value* lookup(const std::string& name) const {
        for (int i = static_cast<int>(frames.size()) - 1; i >= 0; --i) {
            auto it = frames[static_cast<size_t>(i)].find(name);
            if (it != frames[static_cast<size_t>(i)].end()) return &it->second;
        }
        return nullptr;
    }
};

struct ExprToken {
    enum Kind { Eof, Ident, Str, Num, Op, Punct } kind = Eof;
    std::string text;
    double num = 0.0;
};

inline std::vector<ExprToken> lex_expr(std::string_view src) {
    std::vector<ExprToken> out;
    size_t i = 0;
    while (i < src.size()) {
        if (std::isspace(static_cast<unsigned char>(src[i]))) { ++i; continue; }
        char c = src[i];
        if (c == '\'' || c == '"') {
            char q = c;
            ++i;
            std::string s;
            while (i < src.size() && src[i] != q) {
                if (src[i] == '\\' && i + 1 < src.size()) {
                    char n = src[++i];
                    if (n == 'n') s.push_back('\n');
                    else if (n == 'r') s.push_back('\r');
                    else if (n == 't') s.push_back('\t');
                    else s.push_back(n);
                } else {
                    s.push_back(src[i]);
                }
                ++i;
            }
            if (i < src.size() && src[i] == q) ++i;
            out.push_back({ExprToken::Str, std::move(s), 0.0});
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c)) ||
            (c == '-' && i + 1 < src.size() && std::isdigit(static_cast<unsigned char>(src[i + 1])) &&
             (out.empty() || out.back().kind == ExprToken::Op ||
              (out.back().kind == ExprToken::Punct && (out.back().text == "(" || out.back().text == "[" || out.back().text == ","))))) {
            size_t start = i++;
            while (i < src.size() && (std::isdigit(static_cast<unsigned char>(src[i])) || src[i] == '.')) ++i;
            std::string t(src.substr(start, i - start));
            out.push_back({ExprToken::Num, t, std::stod(t)});
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t start = i++;
            while (i < src.size() && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
            std::string id(src.substr(start, i - start));
            if (id == "and" || id == "or" || id == "not" || id == "in" || id == "is") {
                out.push_back({ExprToken::Op, std::move(id), 0.0});
            } else {
                out.push_back({ExprToken::Ident, std::move(id), 0.0});
            }
            continue;
        }
        if (i + 1 < src.size()) {
            std::string two(src.substr(i, 2));
            if (two == "==" || two == "!=" || two == "<=" || two == ">=") {
                out.push_back({ExprToken::Op, std::move(two), 0.0});
                i += 2;
                continue;
            }
        }
        if (c == '<' || c == '>' || c == '+' || c == '-' || c == '~' || c == '|' || c == '=') {
            out.push_back({ExprToken::Op, std::string(1, c), 0.0});
            ++i;
            continue;
        }
        out.push_back({ExprToken::Punct, std::string(1, c), 0.0});
        ++i;
    }
    out.push_back({ExprToken::Eof, "", 0.0});
    return out;
}

class ExprEval {
    const std::vector<ExprToken>& toks_;
    const Scope& scope_;
    size_t pos_ = 0;
    int depth_ = 0;
    bool error_ = false;
    static constexpr int kMaxExprDepth = 64;

    const ExprToken& peek(size_t off = 0) const {
        return (pos_ + off < toks_.size()) ? toks_[pos_ + off] : toks_.back();
    }
    const ExprToken& consume() {
        const ExprToken& t = peek();
        if (pos_ + 1 < toks_.size()) ++pos_;
        return t;
    }
    bool match_op(const char* s) {
        if (peek().kind == ExprToken::Op && peek().text == s) { consume(); return true; }
        return false;
    }
    bool match_punct(const char* s) {
        if (peek().kind == ExprToken::Punct && peek().text == s) { consume(); return true; }
        return false;
    }

    // Jinja2 `or` returns the left operand if truthy, else evaluates and returns the right operand.
    json::Value parse_or() {
        if (++depth_ > kMaxExprDepth) { error_ = true; --depth_; return json::Value{}; }
        json::Value left = parse_and();
        while (!error_ && match_op("or")) {
            json::Value right = parse_and();
            if (!is_truthy(left)) left = std::move(right);
        }
        --depth_;
        return left;
    }

    // Jinja2 `and` returns the left operand if falsy, else evaluates and returns the right operand.
    json::Value parse_and() {
        if (++depth_ > kMaxExprDepth) { error_ = true; --depth_; return json::Value{}; }
        json::Value left = parse_not();
        while (!error_ && match_op("and")) {
            json::Value right = parse_not();
            if (is_truthy(left)) left = std::move(right);
        }
        --depth_;
        return left;
    }

    json::Value parse_not() {
        if (match_op("not")) {
            return json::Value{json::Value::Bool, !is_truthy(parse_not()), 0.0, ""};
        }
        return parse_cmp();
    }

    json::Value parse_cmp() {
        bool left_defined = true;
        json::Value left = parse_add(&left_defined);
        if (match_op("is")) {
            bool neg = match_op("not");
            std::string test_name = (peek().kind == ExprToken::Ident || peek().kind == ExprToken::Op) ? consume().text : "";
            bool res = false;
            if (test_name == "defined") res = left_defined;
            else if (test_name == "undefined") res = !left_defined;
            else if (test_name == "none") res = left.is_null();
            else if (test_name == "string") res = left.is_string();
            else if (test_name == "mapping") res = left.is_object();
            else if (test_name == "iterable") res = left.is_array() || left.is_string() || left.is_object();
            return json::Value{json::Value::Bool, neg ? !res : res, 0.0, ""};
        }
        if (match_op("in") || (peek().kind == ExprToken::Op && peek().text == "not" &&
                               peek(1).kind == ExprToken::Op && peek(1).text == "in")) {
            bool neg = false;
            if (peek().text == "not") { consume(); consume(); neg = true; }
            json::Value right = parse_add();
            bool found = false;
            if (right.is_string()) {
                found = right.str.find(value_to_str(left)) != std::string::npos;
            } else if (right.is_array()) {
                for (const auto& el : right.arr) {
                    if (values_equal(left, el)) { found = true; break; }
                }
            } else if (right.is_object()) {
                found = right.contains(value_to_str(left));
            }
            return json::Value{json::Value::Bool, neg ? !found : found, 0.0, ""};
        }
        if (peek().kind == ExprToken::Op &&
            (peek().text == "==" || peek().text == "!=" || peek().text == "<" ||
             peek().text == "<=" || peek().text == ">" || peek().text == ">=")) {
            std::string op = consume().text;
            json::Value right = parse_add();
            bool res = false;
            if (op == "==") res = values_equal(left, right);
            else if (op == "!=") res = !values_equal(left, right);
            else if (left.is_number() && right.is_number()) {
                if (op == "<") res = left.num < right.num;
                else if (op == "<=") res = left.num <= right.num;
                else if (op == ">") res = left.num > right.num;
                else if (op == ">=") res = left.num >= right.num;
            } else {
                std::string ls = value_to_str(left), rs = value_to_str(right);
                if (op == "<") res = ls < rs;
                else if (op == "<=") res = ls <= rs;
                else if (op == ">") res = ls > rs;
                else if (op == ">=") res = ls >= rs;
            }
            return json::Value{json::Value::Bool, res, 0.0, ""};
        }
        return left;
    }

    json::Value parse_add(bool* out_defined = nullptr) {
        json::Value left = parse_filter(out_defined);
        while (peek().kind == ExprToken::Op && (peek().text == "+" || peek().text == "-" || peek().text == "~")) {
            std::string op = consume().text;
            json::Value right = parse_filter();
            if (out_defined) *out_defined = true;
            if (op == "~") {
                left = json::Value{json::Value::String, false, 0.0, value_to_str(left) + value_to_str(right)};
            } else if (op == "+") {
                if (left.is_number() && right.is_number()) {
                    left = json::Value{json::Value::Number, false, left.num + right.num, ""};
                } else {
                    left = json::Value{json::Value::String, false, 0.0, value_to_str(left) + value_to_str(right)};
                }
            } else if (op == "-") {
                left = json::Value{json::Value::Number, false, left.as_double(0.0) - right.as_double(0.0), ""};
            }
        }
        return left;
    }

    json::Value parse_filter(bool* out_defined = nullptr) {
        json::Value val = parse_postfix(out_defined);
        while (match_op("|")) {
            if (out_defined) *out_defined = true;
            std::string fname = (peek().kind == ExprToken::Ident) ? consume().text : "";
            // Skip optional filter args like | tojson(indent=2)
            if (match_punct("(")) {
                int depth = 1;
                while (peek().kind != ExprToken::Eof && depth > 0) {
                    if (peek().kind == ExprToken::Punct && peek().text == "(") ++depth;
                    else if (peek().kind == ExprToken::Punct && peek().text == ")") --depth;
                    consume();
                }
            }
            if (fname == "trim") {
                val = json::Value{json::Value::String, false, 0.0, trim_ws(value_to_str(val))};
            } else if (fname == "lower") {
                std::string s = value_to_str(val);
                for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                val = json::Value{json::Value::String, false, 0.0, std::move(s)};
            } else if (fname == "upper") {
                std::string s = value_to_str(val);
                for (char& ch : s) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
                val = json::Value{json::Value::String, false, 0.0, std::move(s)};
            } else if (fname == "tojson") {
                val = json::Value{json::Value::String, false, 0.0, json::dump(val)};
            } else if (fname == "length") {
                size_t len = val.is_array() ? val.arr.size() : (val.is_object() ? val.obj.size() : value_to_str(val).size());
                val = json::Value{json::Value::Number, false, static_cast<double>(len), ""};
            } else if (fname == "string") {
                val = json::Value{json::Value::String, false, 0.0, value_to_str(val)};
            }
        }
        return val;
    }

    json::Value parse_postfix(bool* out_defined = nullptr) {
        json::Value val = parse_primary(out_defined);
        while (true) {
            if (match_punct(".")) {
                std::string field = (peek().kind == ExprToken::Ident) ? consume().text : "";
                // Handle common Python-like string/dict methods: .strip(), .get(key, default)
                if (match_punct("(")) {
                    std::vector<json::Value> args;
                    if (!match_punct(")")) {
                        args.push_back(parse_or());
                        while (match_punct(",")) args.push_back(parse_or());
                        match_punct(")");
                    }
                    if (field == "strip") {
                        val = json::Value{json::Value::String, false, 0.0, trim_ws(value_to_str(val))};
                    } else if (field == "lower") {
                        std::string s = value_to_str(val);
                        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                        val = json::Value{json::Value::String, false, 0.0, std::move(s)};
                    } else if (field == "get" && !args.empty()) {
                        std::string k = value_to_str(args[0]);
                        if (val.is_object() && val.contains(k)) {
                            json::Value tmp = val[k];
                            val = std::move(tmp);
                        } else {
                            json::Value tmp = (args.size() >= 2) ? args[1] : json::Value{};
                            val = std::move(tmp);
                        }
                    } else if (field == "startswith" && !args.empty()) {
                        std::string s = value_to_str(val), p = value_to_str(args[0]);
                        val = json::Value{json::Value::Bool, s.rfind(p, 0) == 0, 0.0, ""};
                    } else if (field == "endswith" && !args.empty()) {
                        std::string s = value_to_str(val), p = value_to_str(args[0]);
                        bool ok = (s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0);
                        val = json::Value{json::Value::Bool, ok, 0.0, ""};
                    } else {
                        val = json::Value{};
                    }
                    if (out_defined) *out_defined = true;
                } else {
                    if (val.is_object() && val.contains(field)) {
                        json::Value tmp = val[field];
                        val = std::move(tmp);
                    } else {
                        if (out_defined) *out_defined = false;
                        val = json::Value{};
                    }
                }
            } else if (match_punct("[")) {
                json::Value idx = parse_or();
                match_punct("]");
                if (val.is_object()) {
                    std::string k = value_to_str(idx);
                    if (val.contains(k)) {
                        json::Value tmp = val[k];
                        val = std::move(tmp);
                    } else {
                        if (out_defined) *out_defined = false;
                        val = json::Value{};
                    }
                } else if (val.is_array() && idx.is_number()) {
                    int i = idx.as_int(0);
                    if (i < 0) i += static_cast<int>(val.arr.size());
                    if (i >= 0 && i < static_cast<int>(val.arr.size())) {
                        json::Value tmp = val.arr[static_cast<size_t>(i)];
                        val = std::move(tmp);
                    } else {
                        if (out_defined) *out_defined = false;
                        val = json::Value{};
                    }
                } else {
                    if (out_defined) *out_defined = false;
                    val = json::Value{};
                }
            } else {
                break;
            }
        }
        return val;
    }

    json::Value parse_primary(bool* out_defined = nullptr) {
        if (match_punct("(")) {
            json::Value v = parse_or();
            match_punct(")");
            return v;
        }
        if (match_punct("[")) {
            json::Value arr;
            arr.type = json::Value::Array;
            if (!match_punct("]")) {
                arr.arr.push_back(parse_or());
                while (match_punct(",")) arr.arr.push_back(parse_or());
                match_punct("]");
            }
            return arr;
        }
        const ExprToken& t = peek();
        if (t.kind == ExprToken::Str) {
            consume();
            return json::Value{json::Value::String, false, 0.0, t.text};
        }
        if (t.kind == ExprToken::Num) {
            consume();
            return json::Value{json::Value::Number, false, t.num, ""};
        }
        if (t.kind == ExprToken::Ident) {
            consume();
            if (t.text == "true" || t.text == "True") return json::Value{json::Value::Bool, true, 0.0, ""};
            if (t.text == "false" || t.text == "False") return json::Value{json::Value::Bool, false, 0.0, ""};
            if (t.text == "none" || t.text == "None" || t.text == "null") return json::Value{};
            const json::Value* found = scope_.lookup(t.text);
            if (found) return *found;
            if (out_defined) *out_defined = false;
            return json::Value{};
        }
        return json::Value{};
    }

public:
    ExprEval(const std::vector<ExprToken>& toks, const Scope& scope) : toks_(toks), scope_(scope) {}
    json::Value eval() {
        json::Value v = parse_or();
        if (peek().kind != ExprToken::Eof) error_ = true;
        return v;
    }
    bool ok() const { return !error_; }
};

inline bool eval_expr_checked(std::string_view expr, const Scope& scope, json::Value& out_val, std::string& err) {
    auto toks = lex_expr(expr);
    ExprEval ev(toks, scope);
    out_val = ev.eval();
    if (!ev.ok()) {
        err = "invalid or too deeply nested Jinja expression: " + std::string(expr);
        return false;
    }
    return true;
}

inline json::Value eval_expr(std::string_view expr, const Scope& scope) {
    json::Value v;
    std::string ignored;
    eval_expr_checked(expr, scope, v, ignored);
    return v;
}

struct RenderBudget {
    size_t ops = 0;
    size_t max_ops = 100000;
    size_t max_output_bytes = 4u * 1024u * 1024u;
};

struct TemplateChunk {
    enum Kind { Text, Expr, Tag } kind = Text;
    std::string content;
    bool trim_left = false;
    bool trim_right = false;
};

inline bool tokenize_template(std::string_view tpl, std::vector<TemplateChunk>& out, std::string& err) {
    out.clear();
    size_t i = 0;
    while (i < tpl.size()) {
        size_t next_expr = tpl.find("{{", i);
        size_t next_tag = tpl.find("{%", i);
        size_t next_comm = tpl.find("{#", i);
        size_t next = std::min({next_expr, next_tag, next_comm});
        if (next == std::string_view::npos) {
            out.push_back({TemplateChunk::Text, std::string(tpl.substr(i)), false, false});
            break;
        }
        if (next > i) {
            out.push_back({TemplateChunk::Text, std::string(tpl.substr(i, next - i)), false, false});
        }
        if (next == next_comm) {
            size_t end = tpl.find("#}", next + 2);
            if (end == std::string_view::npos) { err = "unclosed Jinja comment {#"; return false; }
            i = end + 2;
        } else if (next == next_expr) {
            size_t end = tpl.find("}}", next + 2);
            if (end == std::string_view::npos) { err = "unclosed Jinja expression {{"; return false; }
            std::string_view inner = tpl.substr(next + 2, end - (next + 2));
            bool tl = (!inner.empty() && inner.front() == '-');
            if (tl) inner.remove_prefix(1);
            bool tr = (!inner.empty() && inner.back() == '-');
            if (tr) inner.remove_suffix(1);
            out.push_back({TemplateChunk::Expr, trim_ws(inner), tl, tr});
            i = end + 2;
        } else {
            size_t end = tpl.find("%}", next + 2);
            if (end == std::string_view::npos) { err = "unclosed Jinja tag {%"; return false; }
            std::string_view inner = tpl.substr(next + 2, end - (next + 2));
            bool tl = (!inner.empty() && inner.front() == '-');
            if (tl) inner.remove_prefix(1);
            bool tr = (!inner.empty() && inner.back() == '-');
            if (tr) inner.remove_suffix(1);
            out.push_back({TemplateChunk::Tag, trim_ws(inner), tl, tr});
            i = end + 2;
        }
    }
    // Apply whitespace trimming flags {%- / -%} / {{- / -}}
    for (size_t k = 0; k < out.size(); ++k) {
        if (out[k].kind != TemplateChunk::Text) {
            if (out[k].trim_left && k > 0 && out[k - 1].kind == TemplateChunk::Text) {
                out[k - 1].content = rtrim_ws(std::move(out[k - 1].content));
            }
            if (out[k].trim_right && k + 1 < out.size() && out[k + 1].kind == TemplateChunk::Text) {
                out[k + 1].content = ltrim_ws(std::move(out[k + 1].content));
            }
        }
    }
    return true;
}

inline bool render_range(const std::vector<TemplateChunk>& chunks,
                         size_t start,
                         size_t end,
                         Scope& scope,
                         std::string& out,
                         std::string& err,
                         RenderBudget& budget,
                         int depth = 0) {
    if (depth > 32) { err = "Jinja template nesting too deep"; return false; }
    size_t i = start;
    while (i < end) {
        if (++budget.ops > budget.max_ops) {
            err = "Jinja template exceeded operation budget";
            return false;
        }
        const auto& c = chunks[i];
        if (c.kind == TemplateChunk::Text) {
            if (out.size() + c.content.size() > budget.max_output_bytes) {
                err = "Jinja template exceeded maximum output size";
                return false;
            }
            out += c.content;
            ++i;
            continue;
        }
        if (c.kind == TemplateChunk::Expr) {
            json::Value ev_val;
            if (!eval_expr_checked(c.content, scope, ev_val, err)) return false;
            std::string s = value_to_str(ev_val);
            if (out.size() + s.size() > budget.max_output_bytes) {
                err = "Jinja template exceeded maximum output size";
                return false;
            }
            out += s;
            ++i;
            continue;
        }
        // Tag
        const std::string& tag = c.content;
        if (tag.rfind("set ", 0) == 0) {
            size_t eq = tag.find('=');
            if (eq != std::string::npos) {
                std::string var = trim_ws(std::string_view(tag).substr(4, eq - 4));
                std::string expr = trim_ws(std::string_view(tag).substr(eq + 1));
                json::Value v;
                if (!eval_expr_checked(expr, scope, v, err)) return false;
                scope.set(var, std::move(v));
            }
            ++i;
            continue;
        }
        if (tag.rfind("if ", 0) == 0) {
            // Collect branches: (cond_expr, body_start, body_end)
            struct Branch { std::string cond; bool is_else; size_t bstart; size_t bend; };
            std::vector<Branch> branches;
            branches.push_back({trim_ws(std::string_view(tag).substr(3)), false, i + 1, end});
            int nest = 0;
            size_t j = i + 1;
            size_t close_idx = end;
            while (j < end) {
                if (chunks[j].kind == TemplateChunk::Tag) {
                    const std::string& t = chunks[j].content;
                    if (t.rfind("if ", 0) == 0) {
                        ++nest;
                    } else if (t == "endif") {
                        if (nest == 0) {
                            branches.back().bend = j;
                            close_idx = j;
                            break;
                        }
                        --nest;
                    } else if (nest == 0 && t.rfind("elif ", 0) == 0) {
                        branches.back().bend = j;
                        branches.push_back({trim_ws(std::string_view(t).substr(5)), false, j + 1, end});
                    } else if (nest == 0 && t == "else") {
                        branches.back().bend = j;
                        branches.push_back({"", true, j + 1, end});
                    }
                }
                ++j;
            }
            if (close_idx == end) { err = "unclosed {% if %} block"; return false; }
            for (const auto& br : branches) {
                bool take = br.is_else;
                if (!take) {
                    json::Value cv;
                    if (!eval_expr_checked(br.cond, scope, cv, err)) return false;
                    take = is_truthy(cv);
                }
                if (take) {
                    if (!render_range(chunks, br.bstart, br.bend, scope, out, err, budget, depth + 1)) return false;
                    break;
                }
            }
            i = close_idx + 1;
            continue;
        }
        if (tag.rfind("for ", 0) == 0) {
            size_t in_pos = tag.find(" in ");
            if (in_pos == std::string::npos) { err = "invalid {% for %} syntax"; return false; }
            std::string var_name = trim_ws(std::string_view(tag).substr(4, in_pos - 4));
            std::string seq_expr = trim_ws(std::string_view(tag).substr(in_pos + 4));
            int nest = 0;
            size_t j = i + 1;
            size_t close_idx = end;
            while (j < end) {
                if (chunks[j].kind == TemplateChunk::Tag) {
                    const std::string& t = chunks[j].content;
                    if (t.rfind("for ", 0) == 0) ++nest;
                    else if (t == "endfor") {
                        if (nest == 0) { close_idx = j; break; }
                        --nest;
                    }
                }
                ++j;
            }
            if (close_idx == end) { err = "unclosed {% for %} block"; return false; }
            json::Value seq;
            if (!eval_expr_checked(seq_expr, scope, seq, err)) return false;
            if (seq.is_array()) {
                if (seq.arr.size() > 4096) {
                    err = "Jinja loop sequence exceeds maximum 4096 elements";
                    return false;
                }
                const size_t n = seq.arr.size();
                for (size_t idx = 0; idx < n; ++idx) {
                    scope.push();
                    scope.set(var_name, seq.arr[idx]);
                    json::Value loop_obj;
                    loop_obj["index0"] = json::Value{json::Value::Number, false, static_cast<double>(idx), ""};
                    loop_obj["index"] = json::Value{json::Value::Number, false, static_cast<double>(idx + 1), ""};
                    loop_obj["first"] = json::Value{json::Value::Bool, idx == 0, 0.0, ""};
                    loop_obj["last"] = json::Value{json::Value::Bool, idx + 1 == n, 0.0, ""};
                    loop_obj["length"] = json::Value{json::Value::Number, false, static_cast<double>(n), ""};
                    scope.set("loop", std::move(loop_obj));
                    bool ok = render_range(chunks, i + 1, close_idx, scope, out, err, budget, depth + 1);
                    scope.pop();
                    if (!ok) return false;
                }
            }
            i = close_idx + 1;
            continue;
        }
        ++i;
    }
    return true;
}

} // namespace jinja_detail

// Render a Hugging Face Jinja2 `chat_template` string using an OpenAI-style context object
// (messages, tools, bos_token, eos_token, add_generation_prompt).
inline bool render_jinja_chat_template(const std::string& chat_template,
                                       const json::Value& messages,
                                       std::string& out_rendered,
                                       std::string& out_err,
                                       bool add_generation_prompt = true,
                                       const std::string& bos_token = "",
                                       const std::string& eos_token = "",
                                       const json::Value* tools = nullptr) {
    out_rendered.clear();
    out_err.clear();
    if (chat_template.empty()) {
        out_err = "empty chat_template";
        return false;
    }
    std::vector<jinja_detail::TemplateChunk> chunks;
    if (!jinja_detail::tokenize_template(chat_template, chunks, out_err)) {
        return false;
    }
    jinja_detail::Scope scope;
    scope.set("messages", messages);
    scope.set("add_generation_prompt", json::Value{json::Value::Bool, add_generation_prompt, 0.0, ""});
    scope.set("bos_token", json::Value{json::Value::String, false, 0.0, bos_token});
    scope.set("eos_token", json::Value{json::Value::String, false, 0.0, eos_token});
    if (tools && !tools->is_null()) {
        scope.set("tools", *tools);
    }
    jinja_detail::RenderBudget budget;
    return jinja_detail::render_range(chunks, 0, chunks.size(), scope, out_rendered, out_err, budget);
}

} // namespace ink
