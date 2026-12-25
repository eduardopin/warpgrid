#pragma once
// Declarative Model Recipe / Manifest ("Warpfile", Ollama Modelfile-inspired) for WarpGrid.
//
// Zero-dependency C++20 parser supporting both Warpfile line syntax:
//   FROM ./Qwen4-35B-A3B-NVFP4
//   DRAFTER ./Qwen4-35B-A3B-Dflash2
//   NAME qwen4-local
//   TEMPLATE "{{ ... }}"
//   SYSTEM "You are a helpful coding assistant."
//   PARAMETER temperature 0.7
//   PARAMETER top_p 0.95
//   PARAMETER max_seq_len 65536
//   PARAMETER draft_k 7
//   PARAMETER kv_int4 true
//   PARAMETER adaptive_spec true
//   PARAMETER ssd_cache ~/.cache/warpgrid-ssd
//   PARAMETER ssd_cache_gb 16
// and equivalent JSON manifests, converting cleanly to WarpGrid CLI args.
#include "json.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {

struct ModelManifest {
    std::string name;
    std::string from_model;
    std::string drafter;
    std::string chat_template;
    std::string system_prompt;
    std::string hardware_profile;
    std::unordered_map<std::string, std::string> parameters;

    bool valid() const { return !from_model.empty(); }

    // Convert manifest into deterministic WarpGrid CLI flags for launch/daemon lifecycle.
    std::vector<std::string> to_cli_args() const {
        std::vector<std::string> args;
        if (!from_model.empty()) { args.push_back("--model"); args.push_back(from_model); }
        if (!name.empty()) { args.push_back("--served-model-name"); args.push_back(name); }
        if (!drafter.empty()) { args.push_back("--dflash2"); args.push_back(drafter); }

        auto get_param = [&](const std::string& k) -> const std::string* {
            auto it = parameters.find(k);
            return (it != parameters.end()) ? &it->second : nullptr;
        };
        auto is_true = [](const std::string& v) {
            return v == "true" || v == "1" || v == "yes" || v == "on";
        };

        const std::pair<const char*, const char*> val_flags[] = {
            {"temperature", "--default-temp"},
            {"top_p", "--default-top-p"},
            {"top_k", "--default-top-k"},
            {"min_p", "--default-min-p"},
            {"max_seq_len", "--max-seq-len"},
            {"max_slots", "--max-slots"},
            {"max_chunk", "--max-chunk"},
            {"draft_k", "--draft-k"},
            {"port", "--port"},
            {"ssd_cache", "--ssd-cache"},
            {"ssd_cache_gb", "--ssd-cache-gb"},
            {"thinking_budget", "--default-thinking-budget"},
            {"kv_budget_gb", "--kv-budget-gb"},
        };
        for (const auto& kv : val_flags) {
            if (const std::string* v = get_param(kv.first)) {
                args.push_back(kv.second);
                args.push_back(*v);
            }
        }
        const std::pair<const char*, const char*> bool_flags[] = {
            {"kv_int4", "--kv-int4"},
            {"fast_fp8", "--fast-fp8"},
            {"hybrid", "--hybrid"},
            {"low_mem", "--low-mem"},
            {"no_vision", "--no-vision"},
            {"dashboard", "--dashboard"},
            {"spec_ngram", "--spec-ngram"},
            {"dflash2_tree", "--dflash2-tree"},
        };
        for (const auto& kv : bool_flags) {
            if (const std::string* v = get_param(kv.first); v && is_true(*v)) {
                args.push_back(kv.second);
            }
        }
        return args;
    }

    json::Value to_json() const {
        json::Value root;
        root["name"] = json::Value{json::Value::String, false, 0, name};
        root["from"] = json::Value{json::Value::String, false, 0, from_model};
        if (!drafter.empty()) root["drafter"] = json::Value{json::Value::String, false, 0, drafter};
        if (!chat_template.empty()) root["template"] = json::Value{json::Value::String, false, 0, chat_template};
        if (!system_prompt.empty()) root["system"] = json::Value{json::Value::String, false, 0, system_prompt};
        if (!hardware_profile.empty()) root["profile"] = json::Value{json::Value::String, false, 0, hardware_profile};
        json::Value params;
        params.type = json::Value::Object;
        for (const auto& kv : parameters) {
            params[kv.first] = json::Value{json::Value::String, false, 0, kv.second};
        }
        root["parameters"] = std::move(params);
        return root;
    }
};

namespace manifest_detail {
inline std::string strip_quotes(std::string s) {
    auto trim = [](std::string x) {
        size_t a = 0;
        while (a < x.size() && std::isspace(static_cast<unsigned char>(x[a]))) ++a;
        size_t b = x.size();
        while (b > a && std::isspace(static_cast<unsigned char>(x[b - 1]))) --b;
        return x.substr(a, b - a);
    };
    s = trim(std::move(s));
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}
} // namespace manifest_detail

inline bool parse_model_manifest_text(const std::string& text, ModelManifest& out, std::string& err_out) {
    out = ModelManifest{};
    err_out.clear();

    // Trim leading whitespace to detect JSON vs Warpfile line syntax
    size_t first = 0;
    while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) ++first;
    if (first >= text.size()) {
        err_out = "manifest is empty";
        return false;
    }
    if (text[first] == '{') {
        try {
            json::Value root = json::parse(text);
            if (!root.is_object()) { err_out = "JSON manifest must be an object"; return false; }
            if (root.contains("from") && root["from"].is_string()) out.from_model = root["from"].as_str();
            else if (root.contains("model") && root["model"].is_string()) out.from_model = root["model"].as_str();
            if (root.contains("name") && root["name"].is_string()) out.name = root["name"].as_str();
            if (root.contains("drafter") && root["drafter"].is_string()) out.drafter = root["drafter"].as_str();
            if (root.contains("template") && root["template"].is_string()) out.chat_template = root["template"].as_str();
            if (root.contains("system") && root["system"].is_string()) out.system_prompt = root["system"].as_str();
            if (root.contains("profile") && root["profile"].is_string()) out.hardware_profile = root["profile"].as_str();
            if (root.contains("parameters") && root["parameters"].is_object()) {
                for (const auto& kv : root["parameters"].obj) {
                    if (kv.second.is_string()) out.parameters[kv.first] = kv.second.as_str();
                    else if (kv.second.type == json::Value::Bool) out.parameters[kv.first] = kv.second.b ? "true" : "false";
                    else if (kv.second.is_number()) {
                        if (!std::isfinite(kv.second.num)) {
                            err_out = "non-finite numeric parameter '" + kv.first + "'";
                            return false;
                        }
                        if (kv.second.num >= -9007199254740992.0 && kv.second.num <= 9007199254740992.0 &&
                            std::floor(kv.second.num) == kv.second.num) {
                            out.parameters[kv.first] = std::to_string(static_cast<long long>(kv.second.num));
                        } else {
                            std::ostringstream oss; oss << kv.second.num;
                            out.parameters[kv.first] = oss.str();
                        }
                    }
                }
            }
            if (!out.valid()) { err_out = "manifest missing required 'from' (or 'model') field"; return false; }
            return true;
        } catch (const std::exception& e) {
            err_out = std::string("invalid JSON manifest: ") + e.what();
            return false;
        }
    }

    std::istringstream iss(text);
    std::string line;
    int lineno = 0;
    while (std::getline(iss, line)) {
        ++lineno;
        size_t a = 0;
        while (a < line.size() && std::isspace(static_cast<unsigned char>(line[a]))) ++a;
        if (a >= line.size() || line[a] == '#') continue;
        size_t b = a;
        while (b < line.size() && !std::isspace(static_cast<unsigned char>(line[b]))) ++b;
        std::string kw = line.substr(a, b - a);
        for (char& ch : kw) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        std::string rest = (b < line.size()) ? line.substr(b) : "";

        if (kw == "FROM") {
            out.from_model = manifest_detail::strip_quotes(rest);
        } else if (kw == "NAME") {
            out.name = manifest_detail::strip_quotes(rest);
        } else if (kw == "DRAFTER") {
            out.drafter = manifest_detail::strip_quotes(rest);
        } else if (kw == "TEMPLATE") {
            out.chat_template = manifest_detail::strip_quotes(rest);
        } else if (kw == "SYSTEM") {
            out.system_prompt = manifest_detail::strip_quotes(rest);
        } else if (kw == "PROFILE") {
            out.hardware_profile = manifest_detail::strip_quotes(rest);
        } else if (kw == "PARAMETER") {
            std::istringstream pss(rest);
            std::string pkey;
            pss >> pkey;
            std::string pval;
            std::getline(pss, pval);
            pval = manifest_detail::strip_quotes(pval);
            if (pkey.empty() || pval.empty()) {
                err_out = "invalid PARAMETER syntax on line " + std::to_string(lineno);
                return false;
            }
            out.parameters[pkey] = std::move(pval);
        } else {
            err_out = "unknown directive '" + kw + "' on line " + std::to_string(lineno);
            return false;
        }
    }
    if (!out.valid()) {
        err_out = "manifest missing required FROM directive";
        return false;
    }
    return true;
}

inline bool load_model_manifest_file(const std::string& path, ModelManifest& out, std::string& err_out) {
    if (path.empty() || path.find("..") != std::string::npos || path.find('\0') != std::string::npos) {
        err_out = "manifest path must not be empty or contain '..' traversal";
        return false;
    }
    std::error_code ec;
    std::filesystem::path raw_path(path);
    for (const auto& part : raw_path) {
        if (part == "..") {
            err_out = "manifest path must not contain '..' traversal";
            return false;
        }
    }
    std::filesystem::path canon_path = std::filesystem::canonical(raw_path, ec);
    if (ec || !std::filesystem::is_regular_file(canon_path, ec) || ec) {
        err_out = "cannot open regular manifest file: " + path;
        return false;
    }
    const auto fsz = std::filesystem::file_size(canon_path, ec);
    if (ec || fsz > (1024ULL * 1024ULL)) {
        err_out = "manifest file exceeds 1 MiB limit: " + path;
        return false;
    }
    std::ifstream ifs(canon_path);
    if (!ifs.is_open()) {
        err_out = "cannot open manifest file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_model_manifest_text(oss.str(), out, err_out);
}

} // namespace ink
