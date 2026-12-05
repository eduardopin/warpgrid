#if !defined(WARPGRID_NO_CUDA)
#include "models/inkling/cuda/model.hpp"
#if defined(WARPGRID_METAL)
#include "models/qwen4/metal/model.hpp"
#elif defined(WARPGRID_ROCM)
#include "models/qwen4/rocm/model.hpp"
#else
#include "models/qwen4/cuda/model.hpp"
#endif
#endif
#include "generic_model.hpp"
#include "model_family.hpp"
#include "prefill_scout.hpp"
#include "server.hpp"
#include "tokenizer.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

template <typename ModelT>
int effective_prefill_chunk(const ModelT& m) {
    int c = m.max_batch_tokens;
    if constexpr (requires(const ModelT& x) { x.prefill_mega_chunk_size(); }) {
        c = std::max(c, m.prefill_mega_chunk_size());
    }
    return c;
}

struct GenericRunOptions {
    std::string model_path;
    std::string served_name;
    int port = 8888;
    int max_seq = 32768;
    int max_chunk = 512;
    int max_slots = 8;
    int cpu_threads = 0;
    bool kv_int4 = false;
    bool kv_q8 = false;
    bool bench_mode = false;
    bool profile_mode = false;
    int bench_tokens = 128;
    int bench_prefill = 0;
    std::string bench_prompt;
    std::string otlp_endpoint;
    std::string api_key;
    float default_temp = 0.0f, default_top_p = 0.0f, default_min_p = 0.0f;
    float default_dry_multiplier = 0.0f, default_dry_base = 0.0f;
    int default_dry_allowed_length = 0, default_dry_penalty_last_n = 0;
    int default_thinking_budget = 0;
    bool verbose = false, loop_stop = true, dashboard = false;
    std::string dashboard_cors_origin;
    bool use_vulkan = false;          // --vulkan: offload GGUF projections to a Vulkan device
    std::string vulkan_device;        // --vulkan-device <index|name substring>
    double vulkan_budget_gb = 0.0;    // --vram-budget <GB>
    double ram_budget_gb = 0.0;       // --ram-budget <GB>
    double kv_budget_gb = 0.0;        // --kv-budget-gb <GB>
    std::string ssd_cache_dir;        // --ssd-cache <dir>
    double ssd_cache_gb = 8.0;        // --ssd-cache-gb <GB>
    std::string draft_model_path;     // --draft-model <small.gguf>
    bool spec_ngram = false;          // --spec-ngram
    int draft_k = 0;                  // --draft-k <N>
};

// GGUF / non-Inkling, non-Qwen4 checkpoints: portable multi-threaded CPU engine (GenericTransformerModel).
int run_generic_model(GenericRunOptions o, const ink::ModelFamilyInfo& fam) {
    ink::GenericTransformerModel model;
    model.kv_type = o.kv_int4 ? ink::KvCacheType::Q4 : (o.kv_q8 ? ink::KvCacheType::Q8 : ink::KvCacheType::F16);
    model.n_threads = o.cpu_threads;
    model.use_vulkan = o.use_vulkan;
    model.vulkan_device = o.vulkan_device;
    model.vulkan_budget_gb = o.vulkan_budget_gb;
    model.ram_budget_gb = o.ram_budget_gb;
    model.kv_budget_gb = o.kv_budget_gb;
    model.ssd_cache_dir = o.ssd_cache_dir;
    model.ssd_cache_gb = o.ssd_cache_gb;
    model.draft_model_path = o.draft_model_path;
    model.spec_ngram = o.spec_ngram;
    model.draft_k = o.draft_k;
    model.load(o.model_path, o.max_seq, o.max_chunk, o.max_slots);

    ink::Tokenizer tok;
    ink::configure_tokenizer_from_gguf(model.gguf, model.family_info, tok);
    if (o.served_name.empty() || o.served_name == "Inkling-2-Mini") o.served_name = model.cfg.name;
    fprintf(stderr, "[warpgrid] Generic engine: family=%s (detected from %s as %s), chat template=%d\n",
            ink::model_family_name(model.family_info.family),
            fam.source == ink::ModelSource::Gguf ? "GGUF" : "config.json", ink::model_family_name(fam.family),
            (int)tok.chat_template);

    if (o.bench_prefill > 0) {
        std::vector<int32_t> ptoks(o.bench_prefill);
        int vocab = std::max(2, model.cfg.n_vocab_tokens);
        for (int i = 0; i < o.bench_prefill; ++i) ptoks[i] = (1000 + i % 5000) % vocab;
        model.reset_cache();
        if (o.profile_mode) { model.reset_profile(); model.profile_stages = true; }
        auto t0 = std::chrono::steady_clock::now();
        int pos = 0;
        while (pos < o.bench_prefill) {
            int n = std::min(model.max_batch_tokens, o.bench_prefill - pos);
            model.forward_and_greedy(ptoks.data() + pos, n, pos);
            pos += n;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (o.profile_mode) model.print_profile();
        double s = std::chrono::duration<double>(t1 - t0).count();
        printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s, KV %.1f MB\n", o.bench_prefill,
               model.max_batch_tokens, s, o.bench_prefill / s, model.kv_bytes_allocated() / 1e6);
        return 0;
    }

    if (o.bench_mode) {
        json::Value req;
        req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
        req["messages"].type = json::Value::Array;
        json::Value m;
        m["role"] = json::Value{json::Value::String, false, 0, "user"};
        m["content"] = json::Value{json::Value::String, false, 0, o.bench_prompt};
        req["messages"].arr.push_back(std::move(m));
        auto ids = tok.encode_chat(req);
        fprintf(stderr, "[bench-generic] Prompt tokens: %zu\n", ids.size());
        if ((int)ids.size() >= model.max_seq_len) throw std::runtime_error("prompt longer than --max-seq-len");

        model.reset_cache();
        if (o.profile_mode) { model.reset_profile(); model.profile_stages = true; }
        auto t0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        for (int p = 0; p < (int)ids.size();) {
            int n = std::min(model.max_batch_tokens, (int)ids.size() - p);
            next_tok = model.forward_and_greedy(ids.data() + p, n, p);
            p += n;
        }
        auto t1 = std::chrono::steady_clock::now();
        double prefill_s = std::chrono::duration<double>(t1 - t0).count();

        std::vector<int32_t> gen{next_tok};
        int pos = (int)ids.size();
        int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
        auto td0 = std::chrono::steady_clock::now();
        if (model.draft_k > 0) {
            int32_t drafts[8], verify_in[8], verify_out[8];
            while ((int)gen.size() < o.bench_tokens && pos < model.max_seq_len) {
                if (tok.is_stop_token(next_tok)) break;
                int cur_k = std::min({model.draft_k, o.bench_tokens - (int)gen.size(), model.max_seq_len - pos - 1});
                if (cur_k <= 0) {
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                    gen.push_back(next_tok);
                    break;
                }
                int n_draft = model.try_draft_tokens(next_tok, pos, cur_k, drafts, 0);
                if (n_draft <= 0) {
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                    gen.push_back(next_tok);
                    continue;
                }
                verify_in[0] = next_tok;
                for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                model.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                int acc = 0;
                for (int j = 0; j < n_draft; ++j) {
                    if (verify_out[j] == drafts[j]) ++acc;
                    else break;
                }
                int emitted = acc + 1;
                model.commit_dspark_context(emitted, pos, 0);
                spec_steps += 1;
                spec_drafted += n_draft;
                spec_accepted += acc;
                bool hit_eos = false;
                for (int j = 0; j < acc; ++j) {
                    gen.push_back(drafts[j]);
                    if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                }
                if (!hit_eos && (int)gen.size() < o.bench_tokens) {
                    next_tok = verify_out[acc];
                    gen.push_back(next_tok);
                    if (tok.is_stop_token(next_tok)) hit_eos = true;
                }
                pos += emitted;
                if (hit_eos) break;
            }
        } else {
            for (int step = 1; step < o.bench_tokens && pos < model.max_seq_len; ++step) {
                if (tok.is_stop_token(next_tok)) break;
                next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                gen.push_back(next_tok);
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        if (o.profile_mode) model.print_profile();
        double dec_s = std::chrono::duration<double>(td1 - td0).count();
        int dec_n = (int)gen.size() - 1;
        printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
        printf("=== METRICS ===\n");
        printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
        if (dec_n > 0) {
            printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n", dec_n, dec_s, dec_n / dec_s,
                   (dec_s * 1000.0) / dec_n);
        }
        if (spec_steps > 0) {
            printf("Spec   : %s k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step\n",
                   model.has_draft_model() ? "draft-gguf" : "ngram-pld", model.draft_k,
                   spec_steps, spec_accepted, spec_drafted,
                   100.0 * spec_accepted / std::max(1, spec_drafted),
                   (double)(spec_accepted + spec_steps) / spec_steps);
        }
        printf("KV     : %s, %.1f MB allocated (%.1f KB/token)\n", ink::kv_cache_type_name(model.kv_type),
               model.kv_bytes_allocated() / 1e6, model.kv_bytes_per_token() / 1024.0);
        return 0;
    }

    ink::OpenAIServer<ink::GenericTransformerModel> server(
        model, tok, o.served_name, o.port, o.otlp_endpoint, o.api_key,
        o.default_temp, o.default_top_p, o.verbose, o.loop_stop, o.default_thinking_budget,
        o.default_min_p, o.default_dry_multiplier, o.default_dry_base,
        o.default_dry_allowed_length, o.default_dry_penalty_last_n, o.dashboard,
        o.dashboard_cors_origin);
    server.run();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string served_name = "Inkling-2-Mini";
    int port = 8888;
    int max_seq = 32768;
    int max_chunk = 512;
    int max_slots = 8;
    bool max_chunk_explicit = false;
    bool max_slots_explicit = false;
    bool bench_mode = false;
    bool profile_mode = false;
    bool no_gemv = false;
    bool no_graph = false;
    bool head_nvfp4 = false;
    bool draft_nvfp4 = false;
    bool dense_nvfp4 = false;
    bool moe_nvfp4 = false;
    bool local_kv_fp8 = true;
    bool kv_int4 = false;
    bool kv_q8 = false;
    bool low_mem = false;
    bool disable_vision = false;
    bool hybrid_moe = false;
    bool no_hybrid_moe = false;
    double vram_budget_gb = 0.0;
    double ram_budget_gb = 0.0;
    bool use_vulkan = false;
    std::string vulkan_device;
    int cpu_threads = 0;
    std::string cpu_isa = "auto";
    int cpu_moe_max_m = -1;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    double kv_budget_gb = 0.0;
    int bench_tokens = 128;
    int bench_prefill = 0;
    int draft_k = 0;
    std::string draft_model_path;
    bool spec_ngram = false;
    std::string draft_vocab_file;
    std::string dflash2_dir;
    std::string dump_imatrix_path;
    std::string calib_file;
    std::string otlp_endpoint;
    std::string api_key;
    float default_temp = ink::kDefaultTemperature;
    float default_top_p = ink::kDefaultTopP;
    float default_min_p = ink::kDefaultMinP;
    float default_dry_multiplier = ink::kDefaultDryMultiplier;
    float default_dry_base = ink::kDefaultDryBase;
    int default_dry_allowed_length = ink::kDefaultDryAllowedLength;
    int default_dry_penalty_last_n = ink::kDefaultDryPenaltyLastN;
    int default_thinking_budget = 0;
    bool verbose = false;
    bool loop_stop = true;
    bool dashboard = false;
    std::string dashboard_cors_origin;
    int moe_group_thresh = 64;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    std::string prefill_mode = "exact";
    std::string bench_prompt = "What is 17 * 19? Reply with just the number.";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--served-model-name" && i + 1 < argc) served_name = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if ((a == "--max-seq-len" || a == "--max-seq") && i + 1 < argc) max_seq = std::stoi(argv[++i]);
        else if (a == "--max-chunk" && i + 1 < argc) { max_chunk = std::stoi(argv[++i]); max_chunk_explicit = true; }
        else if (a == "--max-slots" && i + 1 < argc) { max_slots = std::stoi(argv[++i]); max_slots_explicit = true; }
        else if (a == "--bench") bench_mode = true;
        else if (a == "--profile") profile_mode = true;
        else if (a == "--bench-tokens" && i + 1 < argc) bench_tokens = std::stoi(argv[++i]);
        else if (a == "--bench-prefill" && i + 1 < argc) bench_prefill = std::stoi(argv[++i]);
        else if (a == "--draft-k" && i + 1 < argc) draft_k = std::stoi(argv[++i]);
        else if (a == "--draft-model" && i + 1 < argc) draft_model_path = argv[++i];
        else if (a == "--spec-ngram") spec_ngram = true;
        else if (a == "--draft-vocab-file" && i + 1 < argc) draft_vocab_file = argv[++i];
        else if (a == "--dflash2" && i + 1 < argc) dflash2_dir = argv[++i];
        else if (a == "--dump-imatrix" && i + 1 < argc) dump_imatrix_path = argv[++i];
        else if (a == "--calib-file" && i + 1 < argc) calib_file = argv[++i];
        else if (a == "--otlp-endpoint" && i + 1 < argc) otlp_endpoint = argv[++i];
        else if (a == "--api-key") {
            if (i + 1 >= argc || std::strlen(argv[i + 1]) == 0) {
                fprintf(stderr, "Error: --api-key requires a non-empty value\n");
                return 1;
            }
            api_key = argv[++i];
        }
        else if (a == "--default-temp" && i + 1 < argc) default_temp = std::stof(argv[++i]);
        else if (a == "--default-top-p" && i + 1 < argc) default_top_p = std::stof(argv[++i]);
        else if (a == "--default-min-p" && i + 1 < argc) default_min_p = std::stof(argv[++i]);
        else if (a == "--dry-multiplier" && i + 1 < argc) default_dry_multiplier = std::stof(argv[++i]);
        else if (a == "--dry-base" && i + 1 < argc) default_dry_base = std::stof(argv[++i]);
        else if (a == "--dry-allowed-length" && i + 1 < argc) default_dry_allowed_length = std::stoi(argv[++i]);
        else if (a == "--dry-penalty-last-n" && i + 1 < argc) default_dry_penalty_last_n = std::stoi(argv[++i]);
        else if (a == "--default-thinking-budget" && i + 1 < argc) default_thinking_budget = std::stoi(argv[++i]);
        else if (a == "--verbose" || a == "-v") verbose = true;
        else if (a == "--no-loop-stop") loop_stop = false;
        else if (a == "--dashboard") dashboard = true;
        else if (a == "--dashboard-cors-origin" && i + 1 < argc) dashboard_cors_origin = argv[++i];
        else if (a == "--moe-group-thresh" && i + 1 < argc) moe_group_thresh = std::stoi(argv[++i]);
        else if (a == "--tp-size" && i + 1 < argc) tp_size = std::stoi(argv[++i]);
        else if (a == "--tp-rank" && i + 1 < argc) tp_rank = std::stoi(argv[++i]);
        else if (a == "--tp-master" && i + 1 < argc) tp_master = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) bench_prompt = argv[++i];
        else if (a == "--no-gemv") no_gemv = true;
        else if (a == "--no-graph") no_graph = true;
        else if (a == "--kv-budget-gb" && i + 1 < argc) kv_budget_gb = std::stod(argv[++i]);
        else if (a == "--head-nvfp4") head_nvfp4 = true;
        else if (a == "--draft-nvfp4") draft_nvfp4 = true;
        else if (a == "--dense-nvfp4") dense_nvfp4 = true;
        else if (a == "--moe-nvfp4") moe_nvfp4 = true;
        else if (a == "--local-kv-fp8") local_kv_fp8 = true;
        else if (a == "--no-local-kv-fp8") local_kv_fp8 = false;
        else if (a == "--kv-int4") kv_int4 = true;
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--low-mem") low_mem = true;
        else if (a == "--no-vision") disable_vision = true;
        else if (a == "--hybrid") hybrid_moe = true;
        else if (a == "--no-hybrid") no_hybrid_moe = true;
        else if (a == "--vram-budget" && i + 1 < argc) vram_budget_gb = std::stod(argv[++i]);
        else if (a == "--vulkan") use_vulkan = true;
        else if (a == "--vulkan-device" && i + 1 < argc) { vulkan_device = argv[++i]; use_vulkan = true; }
        else if (a == "--ram-budget" && i + 1 < argc) ram_budget_gb = std::stod(argv[++i]);
        else if (a == "--cpu-threads" && i + 1 < argc) cpu_threads = std::stoi(argv[++i]);
        else if (a == "--cpu-isa" && i + 1 < argc) cpu_isa = argv[++i];
        else if (a == "--cpu-moe-max-m" && i + 1 < argc) cpu_moe_max_m = std::stoi(argv[++i]);
        else if (a == "--ssd-cache" && i + 1 < argc) ssd_cache_dir = argv[++i];
        else if (a == "--ssd-cache-gb" && i + 1 < argc) ssd_cache_gb = std::stod(argv[++i]);
        else if (a == "--prefill-mode" && i + 1 < argc) prefill_mode = argv[++i];
        else if (a == "--help" || a == "-h") {
            fprintf(stderr,
                    "Usage: %s --model <snapshot_dir> [options]\n"
                    "  --port <N>             HTTP server port (default: 8888)\n"
                    "  --max-seq-len <N>      Max context length (default: 32768)\n"
                    "  --max-chunk <N>        Prefill chunk size (default: 2048 for Qwen4, 512 otherwise)\n"
                    "  --max-slots <N>        Concurrent sequence slots (default: 4)\n"
                    "  --dflash2 <dir>        DFlash2 speculative drafter directory\n"
                    "  --draft-k <N>          Speculative draft width (default: 5..7)\n"
                    "  --draft-nvfp4          Opt-in: quantize DFlash2 drafter + draft LM head to NVFP4 (keeps target lossless)\n"
                    "  --fast-fp8             Opt-in: quantize dense/HC/shared/LM-head + drafter to NVFP4 + FP8 KV\n"
                    "  --dry-multiplier <F>   Opt-in DRY repetition penalty (default: 0.0 = off; disabled at temp=0)\n"
                    "  --dry-allowed-length N Minimum repeated n-gram length before DRY triggers (default: 3; use 8 for prose)\n"
                    "  --tp-size <N> --tp-rank <R> --tp-master <host:port>  Tensor parallelism\n"
                    "  --prefill-mode <M>     Prefill quality/speed preset: exact (default, 100%% lossless), fast (top-4 MoE prefill, exact tail+decode),\n"
                    "                         or turbo (fast + Prefill Scout: lossy chunk pruning; best for long prose/RAG, not dense code)\n"
                    "  --bench [--bench-tokens N] [--bench-prefill N] [--profile]\n"
                    "  --vulkan               GGUF engine: offload projections to a Vulkan GPU (make NO_CUDA=1 VULKAN=1)\n"
                    "  --vulkan-device <D>    Vulkan device index or name/vendor substring (intel, rtx, amd, llvmpipe);\n"
                    "                         default: discrete > integrated GPU. --vram-budget <GB> caps the weights\n"
                    "  --ssd-cache <dir>      Persistent NVMe prefix cache directory (--ssd-cache-gb N sets quota)\n"
                    "  --spec-ngram           GGUF engine: zero-RAM lossless prompt-lookup N-gram speculative decoding\n"
                    "  --draft-model <gguf>   GGUF engine: lossless speculative decoding using a smaller GGUF draft model\n"
                    "  --cpu-isa <isa>        GGUF CPU ISA override: auto|scalar|avx2|vnni|avx512|sdot|i8mm|sve2|sme2\n",
                    argv[0]);
            return 0;
        }
        else if (a == "--fast-fp8") {
            head_nvfp4 = true;
            draft_nvfp4 = true;
            dense_nvfp4 = true;
            moe_nvfp4 = true;
            local_kv_fp8 = true;
        }
    }

#if !defined(WARPGRID_VULKAN)
    if (use_vulkan) {
        fprintf(stderr, "Error: --vulkan / --vulkan-device need the Vulkan backend, which this binary was built without.\n"
                        "       Rebuild with: make NO_CUDA=1 VULKAN=1\n");
        return 1;
    }
#endif

    if (api_key.empty()) {
        if (const char* env_key = std::getenv("WARPGRID_API_KEY"); env_key && env_key[0] != '\0') {
            api_key = env_key;
        }
    }
    ink::PrefillModeSettings pm;
    if (!ink::resolve_prefill_mode(prefill_mode, pm)) {
        fprintf(stderr, "Error: invalid --prefill-mode '%s' (expected: exact, fast, or turbo)\n", prefill_mode.c_str());
        return 1;
    }
    // Fine-grained env-var-only overrides
    if (const char* ev = std::getenv("WARPGRID_PREFILL_TOPK"); ev && ev[0] != '\0') {
        pm.prefill_topk = std::atoi(ev);
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_EXACT_TAIL"); ev && ev[0] != '\0') {
        pm.prefill_exact_tail = std::atoi(ev);
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_SCOUT"); ev && ev[0] != '\0') {
        pm.scout.mode = ev;
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_SCOUT_KEEP"); ev && ev[0] != '\0') {
        pm.scout.keep_ratio = static_cast<float>(std::atof(ev));
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_SCOUT_MIN_TOKENS"); ev && ev[0] != '\0') {
        pm.scout.min_tokens = std::atoi(ev);
    }
    const int prefill_topk = pm.prefill_topk;
    const int prefill_exact_tail = pm.prefill_exact_tail;
    (void)prefill_topk;
    (void)prefill_exact_tail;
    const ink::PrefillScoutConfig scout_cfg = pm.scout;
    ink::PrefillScout prefill_scout(scout_cfg);

    try {
        ink::gguf::q8_isa_override() = ink::gguf::parse_cpu_isa(cpu_isa);
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    if (model_dir.empty()) {
        fprintf(stderr, "Usage: %s --model <snapshot_dir|model.gguf> [--port 8888] [--api-key <key>] [--max-seq-len 32768] [--bench]\n"
                        "       GGUF / Qwen2-3 / DeepSeek-R1-Distill / Llama: [--kv-q8 | --kv-int4] [--cpu-threads N] [--prompt TEXT]\n", argv[0]);
        fprintf(stderr, "       [--ssd-cache <dir>[,<dir2>,...]] [--ssd-cache-gb 16]\n"
                        "       --ssd-cache: persistent NVMe prefix cache dir; a comma-separated list (e.g.\n"
                        "       /mnt/nvme0/wg,/mnt/nvme1/wg) stripes large entries across all dirs with parallel I/O.\n"
                        "       --ssd-cache-gb is the total quota across all dirs.\n");
        return 1;
    }

    try {
#if !defined(WARPGRID_NO_CUDA)
        if (ink::Qwen4Config::is_qwen4_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "Qwen4-35B-A3B";
            ink::Tokenizer tok;
            std::string tok_path = model_dir + "/tokenizer.json";
            if (!std::filesystem::exists(tok_path) && std::filesystem::exists(model_dir + "/tokenizer-compat/tokenizer.json")) {
                tok_path = model_dir + "/tokenizer-compat/tokenizer.json";
            }
            tok.load(tok_path);
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::Qwen4);

            ink::Qwen4Model qmodel;
            qmodel.use_cuda_graph = !no_graph;
            qmodel.fast_fp8 = head_nvfp4 || dense_nvfp4;
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            qmodel.draft_nvfp4 = draft_nvfp4;
            int q4_chunk = max_chunk_explicit ? max_chunk : 4096;
#elif defined(WARPGRID_METAL)
            int q4_chunk = max_chunk_explicit ? max_chunk : 2048;
            qmodel.prefill_topk = std::max(0, prefill_topk);
            qmodel.prefill_exact_tail = std::max(0, prefill_exact_tail);
            qmodel.low_mem = low_mem;
            qmodel.hybrid_moe = hybrid_moe;
            qmodel.no_hybrid_moe = no_hybrid_moe;
            qmodel.vram_budget_gb = vram_budget_gb;
#else
            int q4_chunk = max_chunk;
#endif
            qmodel.dflash2_dir = dflash2_dir;
            qmodel.draft_k = draft_k;
            qmodel.tp_size = tp_size;
            qmodel.tp_rank = tp_rank;
            qmodel.tp_master = tp_master;
            qmodel.load(model_dir, max_seq, q4_chunk, max_slots);

            if (tp_size > 1 && tp_rank > 0) {
                qmodel.run_tp_worker_loop();
                return 0;
            }

            if (bench_prefill > 0) {
                std::vector<int32_t> ptoks(bench_prefill);
                for (int i = 0; i < bench_prefill; ++i) ptoks[i] = 1000 + (i % 5000);
                int orig_bench_prefill = bench_prefill;
                if (prefill_scout.enabled()) {
                    auto sr = prefill_scout.prune(ptoks);
                    if (sr.applied) {
                        ptoks = std::move(sr.pruned_tokens);
                    }
                }
                int eff_prefill = (int)ptoks.size();
                qmodel.reset_cache();
                if (profile_mode) { qmodel.reset_profile(); qmodel.profile_stages = true; }
                auto t0 = std::chrono::steady_clock::now();
                int step_chunk = qmodel.max_batch_tokens;
#if defined(WARPGRID_METAL)
                step_chunk = std::max(step_chunk, qmodel.prefill_mega_chunk_size());
#endif
                int pos = 0;
                while (pos < eff_prefill) {
                    int n = std::min(step_chunk, eff_prefill - pos);
#if defined(WARPGRID_METAL)
                    qmodel.set_prefill_tail_remaining(eff_prefill - (pos + n));
#endif
                    qmodel.forward_and_greedy(ptoks.data() + pos, n, pos);
                    pos += n;
                }
                auto t1 = std::chrono::steady_clock::now();
                if (profile_mode) { qmodel.print_profile(); qmodel.profile_stages = false; }
                double s = std::chrono::duration<double>(t1 - t0).count();
                if (eff_prefill != orig_bench_prefill) {
                    printf("Prefill %d -> %d tokens (scout=%.2fx, chunk=%d): %.3f s -> %.1f eff tok/s (%.1f raw tok/s)\n",
                           orig_bench_prefill, eff_prefill, (double)orig_bench_prefill / (double)eff_prefill,
                           step_chunk, s, orig_bench_prefill / s, eff_prefill / s);
                } else {
                    printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s\n",
                           bench_prefill, step_chunk, s, bench_prefill / s);
                }
                qmodel.shutdown_tp_workers();
                return 0;
            }

            if (bench_mode) {
                json::Value req;
                req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
                req["messages"].type = json::Value::Array;
                json::Value m;
                m["role"] = json::Value{json::Value::String, false, 0, "user"};
                m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
                req["messages"].arr.push_back(std::move(m));

                auto ids = tok.encode_chat(req);
                fprintf(stderr, "[bench-qwen4] Prompt tokens: %zu\n", ids.size());

                qmodel.reset_cache();
                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = qmodel.forward_and_greedy(ids.data(), (int)ids.size(), 0);
                if (qmodel.draft_k > 0) qmodel.commit_dspark_context((int)ids.size(), 0);
                auto t1 = std::chrono::steady_clock::now();
                double prefill_s = std::chrono::duration<double>(t1 - t0).count();

                std::vector<int32_t> gen;
                gen.push_back(next_tok);
                int pos = (int)ids.size();

                int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
                double total_draft_ms = 0.0, total_verify_ms = 0.0;
                auto td0 = std::chrono::steady_clock::now();
                if (profile_mode) { qmodel.reset_profile(); qmodel.profile_stages = true; }
                if (qmodel.df2.loaded && qmodel.draft_k > 0) {
                    int k = std::min(qmodel.draft_k, 7);
                    int32_t drafts[8], verify_in[8], verify_out[8];
                    while ((int)gen.size() < bench_tokens) {
                        if (tok.is_stop_token(next_tok)) break;
                        int cur_k = std::min(k, bench_tokens - (int)gen.size());
                        if (cur_k <= 0) break;
                        auto s0 = std::chrono::steady_clock::now();
                        qmodel.draft_tokens(next_tok, pos, cur_k, drafts, 0);
                        auto s1 = std::chrono::steady_clock::now();
                        verify_in[0] = next_tok;
                        for (int j = 0; j < cur_k; ++j) verify_in[j + 1] = drafts[j];
                        qmodel.forward_verify_greedy(verify_in, cur_k + 1, pos, verify_out, 0);
                        auto s2 = std::chrono::steady_clock::now();
                        total_draft_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
                        total_verify_ms += std::chrono::duration<double, std::milli>(s2 - s1).count();
                        int acc = 0;
                        for (int j = 0; j < cur_k; ++j) {
                            if (verify_out[j] == drafts[j]) ++acc;
                            else break;
                        }
                        int emitted = acc + 1;
                        if (emitted < cur_k + 1) qmodel.rollback_conv_states(emitted, 0);
                        qmodel.commit_dspark_context(emitted, pos, 0);
                        spec_steps += 1; spec_drafted += cur_k; spec_accepted += acc;
                        bool hit_eos = false;
                        for (int j = 0; j < acc; ++j) {
                            gen.push_back(drafts[j]);
                            if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                        }
                        if (!hit_eos && (int)gen.size() < bench_tokens) {
                            next_tok = verify_out[acc];
                            gen.push_back(next_tok);
                            if (tok.is_stop_token(next_tok)) hit_eos = true;
                        }
                        pos += emitted;
                        if (hit_eos) break;
                    }
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++);
                        gen.push_back(next_tok);
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                if (profile_mode) { qmodel.print_profile(); qmodel.profile_stages = false; }
                double dec_s = std::chrono::duration<double>(td1 - td0).count();
                int dec_n = (int)gen.size() - 1;

                printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
                printf("=== METRICS ===\n");
                printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
                if (dec_n > 0) {
                    printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n",
                           dec_n, dec_s, dec_n / dec_s, (dec_s * 1000.0) / dec_n);
                }
                if (spec_steps > 0) {
                    printf("DFlash2: k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step, step_ms=%.2f (draft=%.2f + verify=%.2f)\n",
                           qmodel.draft_k, spec_steps, spec_accepted, spec_drafted,
                           100.0 * spec_accepted / std::max(1, spec_drafted),
                           (double)(spec_accepted + spec_steps) / spec_steps,
                           (dec_s * 1000.0) / spec_steps,
                           total_draft_ms / spec_steps, total_verify_ms / spec_steps);
                }
                qmodel.shutdown_tp_workers();
                return 0;
            }

            ink::OpenAIServer<ink::Qwen4Model> server(
                qmodel, tok, served_name, port, otlp_endpoint, api_key,
                default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                default_min_p, default_dry_multiplier, default_dry_base,
                default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                dashboard_cors_origin);
            server.set_prefill_scout(scout_cfg);
            server.run();
            return 0;
        }
#endif // !WARPGRID_NO_CUDA
        {
            const ink::ModelFamilyInfo fam = ink::detect_model_family(model_dir);
            if (ink::routes_to_generic(fam)) {
                if (tp_size > 1) throw std::runtime_error("--tp-size > 1 is not supported by the generic CPU engine");
                GenericRunOptions o;
                o.model_path = model_dir;
                o.served_name = served_name;
                o.port = port;
                o.max_seq = max_seq;
                o.max_chunk = max_chunk;
                o.max_slots = max_slots;
                o.cpu_threads = cpu_threads;
                o.kv_int4 = kv_int4;
                o.kv_q8 = kv_q8;
                o.bench_mode = bench_mode;
                o.profile_mode = profile_mode;
                o.bench_tokens = bench_tokens;
                o.bench_prefill = bench_prefill;
                o.bench_prompt = bench_prompt;
                o.otlp_endpoint = otlp_endpoint;
                o.api_key = api_key;
                o.default_temp = default_temp;
                o.default_top_p = default_top_p;
                o.default_min_p = default_min_p;
                o.default_dry_multiplier = default_dry_multiplier;
                o.default_dry_base = default_dry_base;
                o.default_dry_allowed_length = default_dry_allowed_length;
                o.default_dry_penalty_last_n = default_dry_penalty_last_n;
                o.default_thinking_budget = default_thinking_budget;
                o.verbose = verbose;
                o.loop_stop = loop_stop;
                o.dashboard = dashboard;
                o.dashboard_cors_origin = dashboard_cors_origin;
                o.use_vulkan = use_vulkan;
                o.vulkan_device = vulkan_device;
                o.vulkan_budget_gb = vram_budget_gb;
                o.ram_budget_gb = ram_budget_gb;
                o.kv_budget_gb = kv_budget_gb;
                o.ssd_cache_dir = ssd_cache_dir;
                o.ssd_cache_gb = ssd_cache_gb;
                o.draft_model_path = draft_model_path;
                o.spec_ngram = spec_ngram;
                o.draft_k = draft_k;
                return run_generic_model(std::move(o), fam);
            }
#if defined(WARPGRID_NO_CUDA)
            (void)served_name; (void)port; (void)max_chunk_explicit; (void)max_slots_explicit; (void)no_gemv;
            (void)no_graph; (void)head_nvfp4; (void)draft_nvfp4; (void)dense_nvfp4; (void)moe_nvfp4;
            (void)local_kv_fp8; (void)low_mem; (void)disable_vision; (void)hybrid_moe; (void)no_hybrid_moe;
            (void)vram_budget_gb; (void)ram_budget_gb; (void)cpu_moe_max_m; (void)ssd_cache_dir; (void)ssd_cache_gb;
            (void)kv_budget_gb; (void)draft_vocab_file; (void)dflash2_dir; (void)dump_imatrix_path; (void)calib_file;
            (void)moe_group_thresh; (void)tp_rank; (void)tp_master; (void)draft_k;
            throw std::runtime_error(
                "'" + model_dir + "' is not a GGUF / generic-engine checkpoint (detected family: " +
                ink::model_family_name(fam.family) + (fam.note.empty() ? "" : ", " + fam.note) +
                "). This is the zero-NVIDIA build (make NO_CUDA=1), which only runs GGUF models on the CPU "
                "(Qwen2/2.5/3, DeepSeek-R1-Distill, Llama, SmolLM3, ...). Inkling-2 and Qwen4 safetensors "
                "checkpoints need the CUDA build (make), Metal (macOS) or ROCm (make ROCM=1); or pass a .gguf file.");
#endif
        }
#if !defined(WARPGRID_NO_CUDA)
        ink::Tokenizer tok;
        tok.load(model_dir + "/tokenizer.json");

        ink::Inkling2Model model;
        model.use_bf16_gemv = !no_gemv;
        model.use_cuda_graph = !no_graph;
        model.head_nvfp4 = head_nvfp4;
        model.draft_nvfp4 = draft_nvfp4;
        model.dense_nvfp4 = dense_nvfp4;
        model.moe_nvfp4 = moe_nvfp4;
        model.local_kv_fp8 = local_kv_fp8;
        model.kv_int4 = kv_int4;
#if defined(WARPGRID_ROCM)
        if (kv_int4) {
            fprintf(stderr, "[warpgrid] Note: --kv-int4 is not yet supported on ROCm; falling back to FP8 KV\n");
            model.kv_int4 = false;
        }
#endif
#if !defined(WARPGRID_ROCM)
        model.low_mem = low_mem;
        model.disable_vision = disable_vision;
        model.hybrid_moe = hybrid_moe;
        model.no_hybrid_moe = no_hybrid_moe;
        model.max_slots_explicit = max_slots_explicit;
        model.max_chunk_explicit = max_chunk_explicit;
        model.vram_budget_gb = vram_budget_gb;
        model.ssd_cache_dir = ssd_cache_dir;
        model.ssd_cache_gb = ssd_cache_gb;
#if !defined(WARPGRID_METAL)
        model.ram_budget_gb = ram_budget_gb;
        model.cpu_threads = cpu_threads;
        model.cpu_moe_max_m = cpu_moe_max_m;
#else
        (void)ram_budget_gb; (void)cpu_threads; (void)cpu_moe_max_m;
#endif
#else
        (void)low_mem; (void)disable_vision; (void)hybrid_moe; (void)no_hybrid_moe;
        (void)max_slots_explicit; (void)max_chunk_explicit;
        (void)vram_budget_gb; (void)ram_budget_gb; (void)cpu_threads; (void)cpu_moe_max_m;
        (void)ssd_cache_dir; (void)ssd_cache_gb;
#endif
        model.kv_budget_gb = kv_budget_gb;
        model.draft_k = (draft_k == 0 && !dflash2_dir.empty()) ? 7 : draft_k;
        model.draft_vocab_file = draft_vocab_file;
        model.dflash2_dir = dflash2_dir;
        model.moe_group_thresh = moe_group_thresh;
        model.tp_size = tp_size;
        model.tp_rank = tp_rank;
        model.tp_master = tp_master;
#if defined(WARPGRID_METAL) || defined(WARPGRID_ROCM)
        if (tp_size > 1) {
            throw std::runtime_error("--tp-size > 1 is only supported on the CUDA backend");
        }
#endif
#if defined(WARPGRID_METAL)
        model.prefill_topk = std::max(0, prefill_topk);
        model.prefill_exact_tail = std::max(0, prefill_exact_tail);
#endif
        model.load(model_dir, max_seq, max_chunk, max_slots);

        if (tp_size > 1 && tp_rank > 0) {
            model.run_tp_worker_loop();
            return 0;
        }

        if (!dump_imatrix_path.empty()) {
#ifdef WARPGRID_METAL
            std::string ctext = bench_prompt;
            if (!calib_file.empty()) {
                std::ifstream cf(calib_file);
                if (!cf) throw std::runtime_error("Cannot open calib file: " + calib_file);
                ctext.assign((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            }
            auto cids = tok.encode(ctext);
            int max_t = std::min((int)cids.size(), model.max_seq_len);
            fprintf(stderr, "[imatrix] Calibrating on %d tokens...\n", max_t);
            model.reset_cache();
            model.enable_imatrix_capture(true);
            int pos = 0;
            while (pos < max_t) {
                int n = std::min(model.max_batch_tokens, max_t - pos);
                model.forward_and_greedy(cids.data() + pos, n, pos);
                pos += n;
            }
            model.enable_imatrix_capture(false);
            model.save_imatrix(dump_imatrix_path);
            return 0;
#else
            throw std::runtime_error("--dump-imatrix is only supported on the Metal backend");
#endif
        }

        if (bench_prefill > 0) {
            std::vector<int32_t> ptoks(bench_prefill);
            for (int i = 0; i < bench_prefill; ++i) ptoks[i] = 1000 + (i % 5000);
            int orig_bench_prefill = bench_prefill;
            if (prefill_scout.enabled()) {
                auto sr = prefill_scout.prune(ptoks);
                if (sr.applied) {
                    ptoks = std::move(sr.pruned_tokens);
                }
            }
            int eff_prefill = (int)ptoks.size();
            model.reset_cache();
            if (profile_mode) { model.reset_profile(); model.profile_stages = true; }
            auto t0 = std::chrono::steady_clock::now();
            int step_chunk = effective_prefill_chunk(model);
            int pos = 0;
            while (pos < eff_prefill) {
                int n = std::min(step_chunk, eff_prefill - pos);
#if defined(WARPGRID_METAL)
                model.set_prefill_tail_remaining(eff_prefill - (pos + n));
#endif
                model.forward_and_greedy(ptoks.data() + pos, n, pos);
                pos += n;
            }
            auto t1 = std::chrono::steady_clock::now();
            if (profile_mode) { model.print_profile(); model.profile_stages = false; }
            double s = std::chrono::duration<double>(t1 - t0).count();
            if (eff_prefill != orig_bench_prefill) {
                printf("Prefill %d -> %d tokens (scout=%.2fx, chunk=%d): %.3f s -> %.1f eff tok/s (%.1f raw tok/s)\n",
                       orig_bench_prefill, eff_prefill, (double)orig_bench_prefill / (double)eff_prefill,
                       step_chunk, s, orig_bench_prefill / s, eff_prefill / s);
            } else {
                printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s\n",
                       bench_prefill, step_chunk, s, bench_prefill / s);
            }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            if (model.tier_mgr.active()) {
                const auto& ts = model.tier_mgr.stats();
                double hp = ts.total_expert_calls ? (100.0 * (double)ts.vram_hits / (double)ts.total_expert_calls) : 0.0;
                printf("Hybrid : calls=%llu, vram_hits=%llu (%.1f%%), cpu=%llu, pcie=%llu, promo=%llu, ram_miss=%llu (slots=%d, cpu_max_m=%d)\n",
                       (unsigned long long)ts.total_expert_calls, (unsigned long long)ts.vram_hits, hp,
                       (unsigned long long)ts.cpu_executions, (unsigned long long)ts.pcie_streams,
                       (unsigned long long)ts.vram_promotions, (unsigned long long)ts.ram_lru_misses,
                       model.tier_mgr.num_vram_slots(), model.tier_mgr.cpu_pcie_threshold());
            }
#endif
            model.shutdown_tp_workers();
            return 0;
        }

        if (bench_mode) {
            json::Value req;
            req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
            req["messages"].type = json::Value::Array;
            json::Value m;
            m["role"] = json::Value{json::Value::String, false, 0, "user"};
            m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
            req["messages"].arr.push_back(std::move(m));

            auto ids = tok.encode_chat(req);
            fprintf(stderr, "[bench] Prompt tokens: %zu\n", ids.size());

            model.reset_cache();
            auto t0 = std::chrono::steady_clock::now();
            int step_chunk = effective_prefill_chunk(model);
            int32_t next_tok = 0;
            for (int p = 0; p < (int)ids.size(); ) {
                int n = std::min(step_chunk, (int)ids.size() - p);
                next_tok = model.forward_and_greedy(ids.data() + p, n, p);
                if (model.draft_k > 0) model.commit_dspark_context(n, p);
                p += n;
            }
            auto t1 = std::chrono::steady_clock::now();
            double prefill_s = std::chrono::duration<double>(t1 - t0).count();

            std::vector<int32_t> gen;
            gen.push_back(next_tok);
            int pos = (int)ids.size();

            int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
            double total_draft_ms = 0.0, total_verify_ms = 0.0;
            auto td0 = std::chrono::steady_clock::now();
            if (profile_mode) { model.reset_profile(); model.profile_stages = true; }

            if (model.draft_k > 0) {
                int k = model.draft_k;
                int32_t drafts[8];
                int32_t verify_in[8];
                int32_t verify_out[8];
                while ((int)gen.size() < bench_tokens) {
                    if (next_tok == tok.eos_id) break;
                    int cur_k = std::min(k, bench_tokens - (int)gen.size());
                    if (cur_k <= 0) break;

                    auto s0 = std::chrono::steady_clock::now();
                    model.draft_tokens(next_tok, pos, cur_k, drafts, 0);
                    auto s1 = std::chrono::steady_clock::now();
                    verify_in[0] = next_tok;
                    for (int j = 0; j < cur_k; ++j) verify_in[j + 1] = drafts[j];

                    model.forward_verify_greedy(verify_in, cur_k + 1, pos, verify_out);
                    auto s2 = std::chrono::steady_clock::now();
                    total_draft_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
                    total_verify_ms += std::chrono::duration<double, std::milli>(s2 - s1).count();

                    int acc = 0;
                    for (int j = 0; j < cur_k; ++j) {
                        if (verify_out[j] == drafts[j]) {
                            ++acc;
                        } else {
                            break;
                        }
                    }
                    int emitted = acc + 1; // acc matching drafts + 1 bonus token verify_out[acc]
                    if (emitted < cur_k + 1) {
                        model.rollback_conv_states(emitted);
                    }
                    model.commit_dspark_context(emitted, pos);

                    spec_steps += 1;
                    spec_drafted += cur_k;
                    spec_accepted += acc;

                    bool hit_eos = false;
                    for (int j = 0; j < acc; ++j) {
                        gen.push_back(drafts[j]);
                        if (drafts[j] == tok.eos_id) { hit_eos = true; break; }
                    }
                    if (!hit_eos && (int)gen.size() < bench_tokens) {
                        next_tok = verify_out[acc];
                        gen.push_back(next_tok);
                        if (next_tok == tok.eos_id) hit_eos = true;
                    }
                    pos += emitted;
                    if (hit_eos) break;
                }
            } else {
                for (int step = 1; step < bench_tokens; ++step) {
                    if (next_tok == tok.eos_id) break;
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                    gen.push_back(next_tok);
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            if (profile_mode) { model.print_profile(); model.profile_stages = false; }
            double dec_s = std::chrono::duration<double>(td1 - td0).count();
            int dec_n = (int)gen.size() - 1;

            printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
            printf("=== METRICS ===\n");
            printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
            if (dec_n > 0) {
                printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n",
                       dec_n, dec_s, dec_n / dec_s, (dec_s * 1000.0) / dec_n);
            }
            if (spec_steps > 0) {
                printf("DSpark : k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step, step_ms=%.2f (draft=%.2f + verify=%.2f)\n",
                       model.draft_k, spec_steps, spec_accepted, spec_drafted,
                       100.0 * spec_accepted / std::max(1, spec_drafted),
                       (double)(spec_accepted + spec_steps) / spec_steps,
                       (dec_s * 1000.0) / spec_steps,
                       total_draft_ms / spec_steps, total_verify_ms / spec_steps);
            }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            if (model.tier_mgr.active()) {
                const auto& ts = model.tier_mgr.stats();
                double hp = ts.total_expert_calls ? (100.0 * (double)ts.vram_hits / (double)ts.total_expert_calls) : 0.0;
                printf("Hybrid : calls=%llu, vram_hits=%llu (%.1f%%), cpu=%llu, pcie=%llu, promo=%llu, ram_miss=%llu (slots=%d, cpu_max_m=%d)\n",
                       (unsigned long long)ts.total_expert_calls, (unsigned long long)ts.vram_hits, hp,
                       (unsigned long long)ts.cpu_executions, (unsigned long long)ts.pcie_streams,
                       (unsigned long long)ts.vram_promotions, (unsigned long long)ts.ram_lru_misses,
                       model.tier_mgr.num_vram_slots(), model.tier_mgr.cpu_pcie_threshold());
            }
#endif
            model.shutdown_tp_workers();
            return 0;
        }

        ink::OpenAIServer<ink::Inkling2Model> server(model, tok, served_name, port, otlp_endpoint, api_key,
                                 default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                                 default_min_p, default_dry_multiplier, default_dry_base,
                                 default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                                 dashboard_cors_origin);
        server.set_prefill_scout(scout_cfg);
        server.run();
        model.shutdown_tp_workers();
#endif // !WARPGRID_NO_CUDA
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
