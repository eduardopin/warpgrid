#include "qwen4_model.hpp"
#include "runtime_profile.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace ink {

#define Q4_CUDA_CHECK(call)                                                                          \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +                \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(_e));      \
        }                                                                                            \
    } while (0)

#define Q4_CUBLAS_CHECK(call)                                                                        \
    do {                                                                                             \
        cublasStatus_t _s = (call);                                                                  \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                           \
            throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" +              \
                                     std::to_string(__LINE__) + ": code " + std::to_string((int)_s));\
        }                                                                                            \
    } while (0)

static void q4_bcast_cmd(TpNcclComm& tp_comm, const TpStepCmd& cmd,
                         const int32_t* toks = nullptr, int n_toks = 0,
                         const int32_t* slots = nullptr, int n_slots = 0,
                         const int32_t* pos = nullptr, int n_pos = 0) {
    std::vector<int32_t> vt(toks ? toks : nullptr, toks ? toks + n_toks : nullptr);
    std::vector<int32_t> vs(slots ? slots : nullptr, slots ? slots + n_slots : nullptr);
    std::vector<int32_t> vp(pos ? pos : nullptr, pos ? pos + n_pos : nullptr);
    tp_comm.ctrl.broadcast_cmd(cmd, vt, vs, vp);
}

__global__ static void qwen4_bf16_add_inplace_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

Qwen4Model::~Qwen4Model() {
    for (auto& g : decode_graphs) {
        if (g) cudaGraphExecDestroy(g);
    }
    decode_graphs.clear();
    for (auto& vg : verify_graphs) {
        for (auto& g : vg) {
            if (g) cudaGraphExecDestroy(g);
        }
    }
    verify_graphs.clear();
    for (void* p : owned_allocs) {
        if (p) cudaFree(p);
    }
    owned_allocs.clear();
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
}

void* Qwen4Model::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    Q4_CUDA_CHECK(cudaMalloc(&p, bytes));
    owned_allocs.push_back(p);
    return p;
}

Qwen4Nvfp4Weight Qwen4Model::quantize_nvfp4(const __nv_bfloat16* w_bf16, int N, int K) {
    Qwen4Nvfp4Weight q;
    if (!fast_fp8 || !w_bf16 || (K % 16) != 0) return q;
    q.N = N;
    q.K = K;
    q.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 2)));
    q.sc  = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 16)));
    launch_quantize_bf16_to_nvfp4(w_bf16, q.fp4, q.sc, N, K, stream);
    return q;
}

void Qwen4Model::gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C) {
    if (M == 1 && N <= 256 && (K % 8) == 0) {
        launch_qwen4_bf16_gemv(A, B, C, N, K, stream);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    Q4_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Qwen4Model::linear_proj(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B_bf16,
                             const Qwen4Nvfp4Weight& B_fp4, __nv_bfloat16* C) {
    if (fast_fp8 && B_fp4.fp4 && M <= 8) {
        launch_nvfp4_w4a16_gemm(A, B_fp4.fp4, B_fp4.sc, C, nullptr, M, N, K, stream);
    } else {
        gemm_bf16(M, N, K, A, B_bf16, C);
    }
}

void Qwen4Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = Qwen4Config::load(model_dir + "/config.json");
    max_seq_len = max_seq;
    max_slots = std::max(1, n_slots);
    max_batch_tokens = std::max(max_chunk, max_slots * 8);
    num_kv_blocks = max_slots * ((max_seq_len + 15) / 16);

    if (tp_size < 1 || tp_size > 2 || tp_rank < 0 || tp_rank >= tp_size) {
        throw std::runtime_error("Qwen4Model supports tp_size in {1, 2}");
    }
    if (tp_size > 1) {
        tp_comm.init(tp_size, tp_rank, tp_master);
        if (!tp_comm.has_gpu_rdma()) {
            use_cuda_graph = false;
        }
    }

    lin_kh_loc       = cfg.linear_num_key_heads / tp_size;
    lin_vh_loc       = cfg.linear_num_value_heads / tp_size;
    lin_conv_dim_loc = lin_kh_loc * cfg.linear_key_head_dim * 2 + lin_vh_loc * cfg.linear_value_head_dim;
    val_dim_loc      = lin_vh_loc * cfg.linear_value_head_dim;
    q_heads_loc      = cfg.num_attention_heads / tp_size;
    kv_heads_loc     = cfg.num_key_value_heads / tp_size;
    q_dim_loc        = q_heads_loc * cfg.head_dim;
    kv_dim_loc       = kv_heads_loc * cfg.head_dim;
    sh_inter_loc     = cfg.shared_expert_intermediate_size / tp_size;
    e_count_loc      = cfg.num_experts / tp_size;
    e_start_loc      = tp_rank * e_count_loc;

    fprintf(stderr, "[warpgrid-qwen4] Loading %s (rank %d/%d, layers=%d: %d linear + %d full, E=%d (%d local) top-%d, hc=%d, max_seq=%d, slots=%d)\n",
            model_dir.c_str(), tp_rank, tp_size, cfg.num_hidden_layers, cfg.num_linear_layers(), cfg.num_full_layers(),
            cfg.num_experts, e_count_loc, cfg.num_experts_per_tok, cfg.hc_count, max_seq_len, max_slots);

    Q4_CUDA_CHECK(cudaStreamCreate(&stream));
    Q4_CUBLAS_CHECK(cublasCreate(&cublas));
    Q4_CUBLAS_CHECK(cublasSetStream(cublas, stream));

    st.open(model_dir);

    std::vector<uint8_t> scratch;
    std::vector<uint8_t> shard_buf;
    auto load_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
        return reinterpret_cast<__nv_bfloat16*>(st.load_to_gpu(name, scratch));
    };
    auto load_bf16_rows = [&](const std::string& name, int row_start, int row_count, int cols) -> __nv_bfloat16* {
        if (tp_size == 1) return load_bf16(name);
        const auto& info = st.info(name);
        scratch.resize(info.nbytes);
        st.read_into(name, scratch.data(), info.nbytes);
        size_t bytes = (size_t)row_count * cols * sizeof(__nv_bfloat16);
        size_t off = (size_t)row_start * cols * sizeof(__nv_bfloat16);
        void* p = gpu_alloc(bytes);
        Q4_CUDA_CHECK(cudaMemcpy(p, scratch.data() + off, bytes, cudaMemcpyHostToDevice));
        return reinterpret_cast<__nv_bfloat16*>(p);
    };
    auto load_bf16_cols = [&](const std::string& name, int rows, int col_start, int col_count, int total_cols) -> __nv_bfloat16* {
        if (tp_size == 1) return load_bf16(name);
        const auto& info = st.info(name);
        scratch.resize(info.nbytes);
        st.read_into(name, scratch.data(), info.nbytes);
        size_t row_bytes = (size_t)col_count * sizeof(__nv_bfloat16);
        size_t tot_bytes = (size_t)rows * row_bytes;
        shard_buf.resize(tot_bytes);
        const uint8_t* src = scratch.data();
        for (int r = 0; r < rows; ++r) {
            std::memcpy(shard_buf.data() + (size_t)r * row_bytes,
                        src + ((size_t)r * total_cols + col_start) * sizeof(__nv_bfloat16),
                        row_bytes);
        }
        void* p = gpu_alloc(tot_bytes);
        Q4_CUDA_CHECK(cudaMemcpy(p, shard_buf.data(), tot_bytes, cudaMemcpyHostToDevice));
        return reinterpret_cast<__nv_bfloat16*>(p);
    };
    auto load_bf16_lin_qkv = [&](const std::string& name, int cols) -> __nv_bfloat16* {
        if (tp_size == 1) return load_bf16(name);
        const auto& info = st.info(name);
        scratch.resize(info.nbytes);
        st.read_into(name, scratch.data(), info.nbytes);
        int kd_full = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        int kd_loc  = lin_kh_loc * cfg.linear_key_head_dim;
        size_t elem_row = (size_t)cols * sizeof(__nv_bfloat16);
        shard_buf.resize((size_t)lin_conv_dim_loc * elem_row);
        uint8_t* dst = shard_buf.data();
        const uint8_t* src = scratch.data();
        // Q slice
        std::memcpy(dst, src + (size_t)(tp_rank * kd_loc) * elem_row, (size_t)kd_loc * elem_row);
        // K slice
        std::memcpy(dst + (size_t)kd_loc * elem_row,
                    src + (size_t)(kd_full + tp_rank * kd_loc) * elem_row, (size_t)kd_loc * elem_row);
        // V slice
        std::memcpy(dst + (size_t)(2 * kd_loc) * elem_row,
                    src + (size_t)(2 * kd_full + tp_rank * val_dim_loc) * elem_row, (size_t)val_dim_loc * elem_row);
        void* p = gpu_alloc(shard_buf.size());
        Q4_CUDA_CHECK(cudaMemcpy(p, shard_buf.data(), shard_buf.size(), cudaMemcpyHostToDevice));
        return reinterpret_cast<__nv_bfloat16*>(p);
    };

    embed_w = load_bf16("model.language_model.embed_tokens.weight");
    if (tp_rank == 0) {
        lm_head_w = cfg.tie_word_embeddings ? embed_w : load_bf16("lm_head.weight");
        lm_head_fp4 = quantize_nvfp4(lm_head_w, cfg.vocab_size, cfg.hidden_size);
    }

    auto load_hc = [&](const std::string& prefix, bool with_inject) -> Qwen4HCWeights {
        Qwen4HCWeights hc;
        hc.hc_norm = load_bf16(prefix + ".hc_norm.weight");
        hc.input_mix_weight_down = load_bf16(prefix + ".input_mix_weight_down.weight");
        hc.input_mix_weight_up = load_bf16(prefix + ".input_mix_weight_up.weight");
        hc.down_fp4 = quantize_nvfp4(hc.input_mix_weight_down, cfg.hc_lowrank, cfg.hc_count * cfg.hidden_size);
        hc.up_fp4 = quantize_nvfp4(hc.input_mix_weight_up, cfg.hc_count * cfg.hidden_size, cfg.hc_lowrank);
        if (with_inject) {
            hc.block_inject_weight = load_bf16(prefix + ".block_inject_weight.weight");
        }
        return hc;
    };

    final_hc = load_hc("model.language_model.hyper_connection_mixer", false);

    int lin_counter = 0;
    int full_counter = 0;
    layers.resize(cfg.num_hidden_layers);

    const int E = cfg.num_experts;
    const int Eloc = e_count_loc;
    const int D = cfg.hidden_size;
    const int inter = cfg.moe_intermediate_size;
    const size_t gate_w_one = (size_t)inter * (D / 2);
    const size_t gate_sc_one = (size_t)inter * (D / 16);
    const size_t down_w_one = (size_t)D * (inter / 2);
    const size_t down_sc_one = (size_t)D * (inter / 16);

    std::vector<uint8_t> h_wg((size_t)Eloc * gate_w_one);
    std::vector<uint8_t> h_wg_sc((size_t)Eloc * gate_sc_one);
    std::vector<float>   h_wg_gs(Eloc);
    std::vector<uint8_t> h_wu((size_t)Eloc * gate_w_one);
    std::vector<uint8_t> h_wu_sc((size_t)Eloc * gate_sc_one);
    std::vector<float>   h_wu_gs(Eloc);
    std::vector<uint8_t> h_wd((size_t)Eloc * down_w_one);
    std::vector<uint8_t> h_wd_sc((size_t)Eloc * down_sc_one);
    std::vector<float>   h_wd_gs(Eloc);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[l];
        std::string lp = "model.language_model.layers." + std::to_string(l);
        lw.is_linear = cfg.is_linear(l);
        if (lw.is_linear) lw.linear_idx = lin_counter++;
        else lw.full_idx = full_counter++;

        lw.attn_hc = load_hc(lp + ".attn_hyper_connection", true);
        lw.mlp_hc = load_hc(lp + ".mlp_hyper_connection", true);

        // PLE (layer 1 when ple_layer_ids = [2])
        int ple_idx = cfg.ple_index_for_layer(l);
        if (ple_idx >= 0) {
            lw.ple.present = true;
            lw.ple.ple_index = ple_idx;
            std::string pp = lp + ".ple";
            lw.ple.conv1d_w = load_bf16(pp + ".conv1d.weight");
            lw.ple.key_proj = load_bf16(pp + ".key_proj.weight");
            lw.ple.value_proj = load_bf16(pp + ".value_proj.weight");
            lw.ple.key_proj_fp4 = quantize_nvfp4(lw.ple.key_proj, cfg.hc_count * D, cfg.ple_embed_dim);
            lw.ple.value_proj_fp4 = quantize_nvfp4(lw.ple.value_proj, D, cfg.ple_embed_dim);
            lw.ple.norm_conv = load_bf16(pp + ".norm_conv.weight");
            lw.ple.norm_key = load_bf16(pp + ".norm_key.weight");
            lw.ple.norm_query = load_bf16(pp + ".norm_query.weight");

            std::string ep = pp + ".ple_embedding";
            lw.ple.d_layer_multipliers = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".layer_multipliers", scratch));
            lw.ple.d_head_vocab_sizes = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".ngram_heads_vocab_sizes", scratch));
            lw.ple.d_head_offsets = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".ngram_heads_offsets", scratch));

            if (st.has(ep + ".ngram_embedding.weight_scale")) {
                st.read_into(ep + ".ngram_embedding.weight_scale", &lw.ple.ngram_weight_scale, sizeof(float));
            }
            fprintf(stderr, "[warpgrid-qwen4] Loading %d FP8 PLE n-gram shards (scale=%.6f)...\n",
                    cfg.split_ngram_parts, lw.ple.ngram_weight_scale);
            lw.ple.h_shard_ptrs.resize(cfg.split_ngram_parts);
            for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                if (s == 0) {
                    const auto& m = st.info(sname);
                    lw.ple.rows_per_shard = m.shape[0];
                }
                lw.ple.h_shard_ptrs[s] = reinterpret_cast<uint8_t*>(st.load_to_gpu(sname, scratch));
            }
            lw.ple.d_shard_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(sizeof(uint8_t*) * cfg.split_ngram_parts));
            Q4_CUDA_CHECK(cudaMemcpy(lw.ple.d_shard_ptrs, lw.ple.h_shard_ptrs.data(),
                                     sizeof(uint8_t*) * cfg.split_ngram_parts, cudaMemcpyHostToDevice));
        }

        if (lw.is_linear) {
            std::string ap = lp + ".linear_attn";
            lw.lin_A_log = load_bf16_rows(ap + ".A_log", tp_rank * lin_vh_loc, lin_vh_loc, 1);
            lw.lin_dt_bias = load_bf16_rows(ap + ".dt_bias", tp_rank * lin_vh_loc, lin_vh_loc, 1);
            lw.lin_conv1d_w = load_bf16_lin_qkv(ap + ".conv1d.weight", cfg.linear_conv_kernel_dim);
            lw.lin_in_proj_qkv = load_bf16_lin_qkv(ap + ".in_proj_qkv.weight", D);
            lw.lin_in_proj_z = load_bf16_rows(ap + ".in_proj_z.weight", tp_rank * val_dim_loc, val_dim_loc, D);
            lw.lin_in_proj_a = load_bf16_rows(ap + ".in_proj_a.weight", tp_rank * lin_vh_loc, lin_vh_loc, D);
            lw.lin_in_proj_b = load_bf16_rows(ap + ".in_proj_b.weight", tp_rank * lin_vh_loc, lin_vh_loc, D);
            lw.lin_norm_w = load_bf16(ap + ".norm.weight");
            lw.lin_out_proj = load_bf16_cols(ap + ".out_proj.weight", D, tp_rank * val_dim_loc, val_dim_loc,
                                             cfg.linear_num_value_heads * cfg.linear_value_head_dim);
            lw.lin_qkv_fp4 = quantize_nvfp4(lw.lin_in_proj_qkv, lin_conv_dim_loc, D);
            lw.lin_z_fp4 = quantize_nvfp4(lw.lin_in_proj_z, val_dim_loc, D);
            lw.lin_out_fp4 = quantize_nvfp4(lw.lin_out_proj, D, val_dim_loc);
        } else {
            std::string ap = lp + ".self_attn";
            int idx_qk_dim_l = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
            lw.attn_q_proj = load_bf16_rows(ap + ".q_proj.weight", tp_rank * q_dim_loc * 2, q_dim_loc * 2, D);
            lw.attn_k_proj = load_bf16_rows(ap + ".k_proj.weight", tp_rank * kv_dim_loc, kv_dim_loc, D);
            lw.attn_v_proj = load_bf16_rows(ap + ".v_proj.weight", tp_rank * kv_dim_loc, kv_dim_loc, D);
            lw.attn_o_proj = load_bf16_cols(ap + ".o_proj.weight", D, tp_rank * q_dim_loc, q_dim_loc,
                                            cfg.num_attention_heads * cfg.head_dim);
            lw.attn_q_norm = load_bf16(ap + ".q_norm.weight");
            lw.attn_k_norm = load_bf16(ap + ".k_norm.weight");
            lw.idx_qk_proj = load_bf16(ap + ".indexer.index_qk_proj.weight");
            lw.idx_q_norm = load_bf16(ap + ".indexer.q_layernorm.weight");
            lw.idx_k_norm = load_bf16(ap + ".indexer.k_layernorm.weight");
            lw.attn_q_fp4 = quantize_nvfp4(lw.attn_q_proj, q_dim_loc * 2, D);
            lw.attn_k_fp4 = quantize_nvfp4(lw.attn_k_proj, kv_dim_loc, D);
            lw.attn_v_fp4 = quantize_nvfp4(lw.attn_v_proj, kv_dim_loc, D);
            lw.attn_o_fp4 = quantize_nvfp4(lw.attn_o_proj, D, q_dim_loc);
            lw.idx_qk_fp4 = quantize_nvfp4(lw.idx_qk_proj, idx_qk_dim_l, D);
        }

        // MoE router + sharded shared expert
        std::string mp = lp + ".mlp";
        lw.moe_gate = load_bf16(mp + ".gate.weight");
        lw.shared_gate_proj = load_bf16_rows(mp + ".shared_expert.gate_proj.weight", tp_rank * sh_inter_loc, sh_inter_loc, D);
        lw.shared_up_proj = load_bf16_rows(mp + ".shared_expert.up_proj.weight", tp_rank * sh_inter_loc, sh_inter_loc, D);
        lw.shared_down_proj = load_bf16_cols(mp + ".shared_expert.down_proj.weight", D, tp_rank * sh_inter_loc, sh_inter_loc,
                                             cfg.shared_expert_intermediate_size);
        lw.shared_expert_gate = load_bf16(mp + ".shared_expert_gate.weight");
        lw.shared_gate_fp4 = quantize_nvfp4(lw.shared_gate_proj, sh_inter_loc, D);
        lw.shared_up_fp4 = quantize_nvfp4(lw.shared_up_proj, sh_inter_loc, D);
        lw.shared_down_fp4 = quantize_nvfp4(lw.shared_down_proj, D, sh_inter_loc);

        // Pack local NVFP4 experts [e_start_loc .. e_start_loc + Eloc) contiguously
        for (int el = 0; el < Eloc; ++el) {
            int e = e_start_loc + el;
            std::string ep = mp + ".experts." + std::to_string(e);
            st.read_into(ep + ".gate_proj.weight", h_wg.data() + (size_t)el * gate_w_one, gate_w_one);
            st.read_into(ep + ".gate_proj.weight_scale", h_wg_sc.data() + (size_t)el * gate_sc_one, gate_sc_one);
            st.read_into(ep + ".gate_proj.weight_scale_2", &h_wg_gs[el], sizeof(float));

            st.read_into(ep + ".up_proj.weight", h_wu.data() + (size_t)el * gate_w_one, gate_w_one);
            st.read_into(ep + ".up_proj.weight_scale", h_wu_sc.data() + (size_t)el * gate_sc_one, gate_sc_one);
            st.read_into(ep + ".up_proj.weight_scale_2", &h_wu_gs[el], sizeof(float));

            st.read_into(ep + ".down_proj.weight", h_wd.data() + (size_t)el * down_w_one, down_w_one);
            st.read_into(ep + ".down_proj.weight_scale", h_wd_sc.data() + (size_t)el * down_sc_one, down_sc_one);
            st.read_into(ep + ".down_proj.weight_scale_2", &h_wd_gs[el], sizeof(float));
        }

        lw.w_gate    = reinterpret_cast<uint8_t*>(gpu_alloc(h_wg.size()));
        lw.w_gate_sc = reinterpret_cast<uint8_t*>(gpu_alloc(h_wg_sc.size()));
        lw.w_gate_gs = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * Eloc));
        lw.w_up      = reinterpret_cast<uint8_t*>(gpu_alloc(h_wu.size()));
        lw.w_up_sc   = reinterpret_cast<uint8_t*>(gpu_alloc(h_wu_sc.size()));
        lw.w_up_gs   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * Eloc));
        lw.w_down    = reinterpret_cast<uint8_t*>(gpu_alloc(h_wd.size()));
        lw.w_down_sc = reinterpret_cast<uint8_t*>(gpu_alloc(h_wd_sc.size()));
        lw.w_down_gs = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * Eloc));

        Q4_CUDA_CHECK(cudaMemcpy(lw.w_gate,    h_wg.data(),    h_wg.size(),    cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_gate_sc, h_wg_sc.data(), h_wg_sc.size(), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_gate_gs, h_wg_gs.data(), sizeof(float) * Eloc, cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_up,      h_wu.data(),    h_wu.size(),    cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_up_sc,   h_wu_sc.data(), h_wu_sc.size(), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_up_gs,   h_wu_gs.data(), sizeof(float) * Eloc, cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_down,    h_wd.data(),    h_wd.size(),    cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_down_sc, h_wd_sc.data(), h_wd_sc.size(), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_down_gs, h_wd_gs.data(), sizeof(float) * Eloc, cudaMemcpyHostToDevice));
    }

    // Allocate per-slot state (using per-rank sharded dimensions!)
    int n_lin = cfg.num_linear_layers();
    int n_full = cfg.num_full_layers();
    int max_groups = max_seq_len / cfg.indexer_compress_ratio + 2;
    int lin_conv_dim = lin_conv_dim_loc;
    int hc_D = cfg.hc_count * D;
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;

    slots.resize(max_slots);
    decode_graphs.assign(max_slots, nullptr);
    decode_graph_ready.assign(max_slots, false);
    verify_graphs.assign(max_slots, std::vector<cudaGraphExec_t>(9, nullptr));
    for (int s = 0; s < max_slots; ++s) {
        auto& sl = slots[s];
        sl.lin_conv_state.resize(n_lin);
        sl.lin_ssm_state.resize(n_lin);
        for (int i = 0; i < n_lin; ++i) {
            sl.lin_conv_state[i] = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim));
            sl.lin_ssm_state[i] = reinterpret_cast<float*>(
                gpu_alloc(sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim));
        }
        sl.k_cache.resize(n_full);
        sl.v_cache.resize(n_full);
        sl.idx_k_tail.resize(n_full);
        sl.idx_comp_k.resize(n_full);
        for (int i = 0; i < n_full; ++i) {
            size_t kv_bytes = sizeof(__nv_bfloat16) * (size_t)max_seq_len * kv_heads_loc * cfg.head_dim;
            sl.k_cache[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
            sl.v_cache[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
            sl.idx_k_tail[i] = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim));
            sl.idx_comp_k[i] = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_groups * cfg.indexer_head_dim));
        }
        sl.ple_tok_hist = reinterpret_cast<int64_t*>(gpu_alloc(sizeof(int64_t) * (cfg.ngram_size - 1)));
        sl.ple_conv_state = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * ple_conv_state_len * hc_D));
        // Local cache zeroing without TP broadcast (all ranks execute load() independently)
        size_t conv_bytes = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
        size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        for (int i = 0; i < n_lin; ++i) {
            Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_conv_state[i], 0, conv_bytes, stream));
            Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_ssm_state[i], 0, ssm_bytes, stream));
        }
        size_t tail_bytes = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        for (int i = 0; i < n_full; ++i) Q4_CUDA_CHECK(cudaMemsetAsync(sl.idx_k_tail[i], 0, tail_bytes, stream));
        int64_t init_hist[2] = { cfg.eos_token_id, cfg.eos_token_id };
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist, init_hist, sizeof(init_hist), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.ple_conv_state, 0, sizeof(__nv_bfloat16) * ple_conv_state_len * hc_D, stream));
    }

    // Allocate scratch buffers
    size_t T = (size_t)max_batch_tokens;
    d_tokens       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T));
    d_pos          = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_argmax       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_embed        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_hyper        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_hyper_norm   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_hc_down      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.hc_lowrank));
    d_hc_up        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_hc_inj       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.hc_count));
    d_mixed        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_sub_out      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));

    d_ple_emb      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.ple_embed_dim));
    d_ple_key      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_ple_val      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_ple_qnorm    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_ple_gv       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_ple_gv_norm  = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));

    d_lin_qkv      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * lin_conv_dim));
    d_lin_qkv_conv = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * lin_conv_dim));
    d_lin_z        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads * cfg.linear_value_head_dim));
    d_lin_a        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads));
    d_lin_b        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads));
    d_lin_out      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads * cfg.linear_value_head_dim));

    int q_dim = cfg.num_attention_heads * cfg.head_dim;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    int idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
    int grp_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;

    d_attn_qproj   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim * 2));
    d_attn_q       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim));
    d_attn_gate    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim));
    d_attn_k       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * kv_dim));
    d_attn_v       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * kv_dim));
    d_attn_out     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim));
    d_idx_qk       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * idx_qk_dim));
    d_idx_q        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * idx_q_dim));
    d_qsa_scores   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * T * max_groups));
    d_qsa_sel      = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * grp_budget));

    d_router_logits = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * E));
    d_topk_ids      = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    d_topk_weights  = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * T * cfg.num_experts_per_tok));
    d_moe_exp_counts  = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * E));
    d_moe_exp_offsets = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (E + 1)));
    d_moe_exp_cursors = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * E));
    d_moe_sorted_tk   = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    d_moe_tk_to_sorted= reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    d_moe_x_sorted    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)T * cfg.num_experts_per_tok * D));
    d_moe_down_sorted = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)T * cfg.num_experts_per_tok * D));
    max_batch_logits = std::max(8, max_slots * 8);
    d_verify_argmax = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_batch_logits));
    d_moe_act       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.num_experts_per_tok * inter));
    d_shared_gate   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.shared_expert_intermediate_size));
    d_shared_up     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.shared_expert_intermediate_size));
    d_shared_out    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_shared_glogit = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T));

    d_logits        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_batch_logits * (size_t)cfg.vocab_size));
    d_logits_f32    = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)max_batch_logits * (size_t)cfg.vocab_size));

    // Batched multi-slot pointer tables
    d_batch_pos            = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_slots));
    d_batch_conv_ptrs      = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_lin * max_slots));
    d_batch_conv_snap_ptrs = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_lin * max_slots));
    d_batch_ssm_ptrs       = reinterpret_cast<float**>(gpu_alloc(sizeof(float*) * n_lin * max_slots));
    d_batch_ssm_snap_ptrs  = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_lin * max_slots));
    d_batch_k_ptrs         = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    d_batch_v_ptrs         = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    d_batch_qsa_tail_ptrs  = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    d_batch_qsa_comp_ptrs  = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    d_batch_qsa_snap_ptrs  = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    h_batch_conv_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_conv_snap_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_ssm_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_ssm_snap_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_k_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_v_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_qsa_tail_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_qsa_comp_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_qsa_snap_ptrs.assign((size_t)n_full * max_slots, nullptr);

    if (const char* tm = std::getenv("WARPGRID_Q4_TAP_MODE")) {
        tap_mode = std::atoi(tm);
    }
    if (const char* bs = std::getenv("WARPGRID_Q4_BATCH_SPEC")) {
        batch_spec_enabled = (std::atoi(bs) != 0);
    }

    if (!dflash2_dir.empty()) {
        if (tp_rank == 0) {
            std::string tok_path = model_dir + "/tokenizer-compat/tokenizer.json";
            if (!std::filesystem::exists(tok_path)) tok_path = model_dir + "/tokenizer.json";
            df2.load(dflash2_dir, embed_w, lm_head_w, cfg.vocab_size, cublas, stream,
                     max_batch_tokens, max_slots, tok_path, fast_fp8);
            int n_taps = (int)df2.target_layer_ids.size();
            d_aux_taps = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)n_taps * T * D));
            int max_k = std::min(7, std::max(1, df2.block_size - 1));
            if (draft_k <= 0) draft_k = std::min(5, max_k);
            if (draft_k > max_k) {
                fprintf(stderr, "[warpgrid-qwen4] Clamping draft_k %d -> %d (block_size=%d)\n",
                        draft_k, max_k, df2.block_size);
                draft_k = max_k;
            }
        }
        size_t ssm_one = sizeof(__nv_bfloat16) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        size_t conv_one = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
        size_t qsa_tail_one = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        int snap_slots = batch_spec_enabled ? max_slots : 1;
        for (int s = 0; s < snap_slots; ++s) {
            auto& sl = slots[s];
            sl.verify_ssm_snaps.resize(n_lin);
            sl.verify_conv_snaps.resize(n_lin);
            for (int i = 0; i < n_lin; ++i) {
                sl.verify_ssm_snaps[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(ssm_one * 7));
                sl.verify_conv_snaps[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(conv_one * 8));
            }
            sl.verify_qsa_tail_snaps.resize(n_full);
            for (int i = 0; i < n_full; ++i) {
                sl.verify_qsa_tail_snaps[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(qsa_tail_one * 7));
            }
            sl.verify_ple_conv_snaps = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * 8 * ple_conv_state_len * hc_D));
        }
    } else if (draft_k > 0) {
        fprintf(stderr, "[warpgrid-qwen4] Ignoring --draft-k %d because --dflash2 was not provided\n", draft_k);
        draft_k = 0;
    }

    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    load_time_s = load_s;
    fprintf(stderr, "[warpgrid-qwen4] Loaded in %.2f s\n", load_s);
}

void Qwen4Model::fill_runtime_profile(RuntimeProfile& p) const {
    constexpr double kMiB = 1024.0 * 1024.0;
    // Dense per-slot BF16 K/V for every full-attention layer (no KV quantization yet).
    p.kv_format = "BF16";
    p.kv_compression_ratio = 1.0;
    p.kv_bytes_per_token = 2.0 * cfg.num_full_layers() * kv_heads_loc * cfg.head_dim * (double)sizeof(__nv_bfloat16);
    p.kv_total_mib = p.kv_bytes_per_token * (double)max_slots * (double)max_seq_len / kMiB;
    p.weight_format = !cfg.ple_layer_ids.empty() ? "NVFP4+FP8+BF16" : "NVFP4+BF16"; // FP8 PLE shards + NVFP4 MoE + BF16 dense
    p.model_load_s = load_time_s;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        p.gpu_name = prop.name;
        p.vram_total_mib = (double)prop.totalGlobalMem / kMiB;
    }
    p.prefix_snapshots = num_snapshots;
}

void Qwen4Model::reset_cache(int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ResetCache;
        cmd.slot_id = slot_id;
        q4_bcast_cmd(tp_comm, cmd);
    }
    auto& sl = slots[slot_id];
    int lin_conv_dim = lin_conv_dim_loc;
    size_t conv_bytes = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
    size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (size_t i = 0; i < sl.lin_conv_state.size(); ++i) {
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_conv_state[i], 0, conv_bytes, stream));
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_ssm_state[i], 0, ssm_bytes, stream));
    }
    size_t tail_bytes = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (size_t i = 0; i < sl.idx_k_tail.size(); ++i) {
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.idx_k_tail[i], 0, tail_bytes, stream));
    }
    int64_t init_hist[2] = { cfg.eos_token_id, cfg.eos_token_id };
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist, init_hist, sizeof(init_hist), cudaMemcpyHostToDevice, stream));
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Q4_CUDA_CHECK(cudaMemsetAsync(sl.ple_conv_state, 0,
                                  sizeof(__nv_bfloat16) * ple_conv_state_len * cfg.hc_count * cfg.hidden_size, stream));
}

void Qwen4Model::reset_profile() {
    prof = StageProfile{};
}

void Qwen4Model::print_profile() {
    if (prof.steps <= 0) return;
    double inv = 1.0 / (double)prof.steps;
    double tot = (prof.hc_ms + prof.ple_ms + prof.lin_proj_ms + prof.deltanet_ms +
                  prof.full_proj_ms + prof.full_attn_ms + prof.moe_ms + prof.shared_ms + prof.head_ms) * inv;
    fprintf(stderr,
            "[profile-qwen4] steps=%d total=%.2f ms/step | HC=%.2f PLE=%.2f LinProj=%.2f DeltaNet=%.2f "
            "FullProj=%.2f FullAttn=%.2f MoE=%.2f Shared=%.2f LMHead=%.2f\n",
            prof.steps, tot,
            prof.hc_ms * inv, prof.ple_ms * inv, prof.lin_proj_ms * inv, prof.deltanet_ms * inv,
            prof.full_proj_ms * inv, prof.full_attn_ms * inv, prof.moe_ms * inv,
            prof.shared_ms * inv, prof.head_ms * inv);
}

void Qwen4Model::forward_hidden(const int32_t* h_tokens, int T, int start_pos, int slot_id, bool save_verify_snaps) {
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int inter = cfg.moe_intermediate_size;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * T, cudaMemcpyHostToDevice, stream));
    launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
    launch_qwen4_repeat_hc(d_embed, d_hyper, T, hc, D, stream);

    auto sync_mark = [&](double& accum, cudaEvent_t ev0, cudaEvent_t ev1) {
        if (!profile_stages) return;
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        accum += ms;
    };
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (profile_stages) {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        prof.steps++;
    }
    auto mark_start = [&]() {
        if (profile_stages) cudaEventRecord(ev0, stream);
    };

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject) {
        mark_start();
        launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
        linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
        launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
        linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
        launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
        if (compute_inject) {
            gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
        }
        sync_mark(prof.hc_ms, ev0, ev1);
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];

        // 1. Optional PLE N-gram injection (layer 1)
        if (lw.ple.present) {
            mark_start();
            launch_qwen4_ple_ngram_lookup(
                d_tokens, T, cfg.eos_token_id, sl.ple_tok_hist,
                lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                d_ple_emb, stream);
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            // d_hyper += d_ple_gv + dilated_conv1d_silu(d_ple_gv_norm)
            int n_hc = T * hc_D;
            qwen4_bf16_add_inplace_kernel<<<(n_hc + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, n_hc);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, d_hyper, lw.ple.conv1d_w, sl.ple_conv_state, d_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream,
                save_verify_snaps ? sl.verify_ple_conv_snaps : nullptr);
            sync_mark(prof.ple_ms, ev0, ev1);
        }

        // 2. Attention Hyper-Connection pre-mix
        run_hc_pre(lw.attn_hc, true);
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(dst, d_mixed, sizeof(__nv_bfloat16) * (size_t)T * D,
                                                  cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        // 3. Linear Attention (Gated DeltaNet) or Full Attention (QSA)
        if (lw.is_linear) {
            mark_start();
            linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
            linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z);
            gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
            gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, d_lin_b);
            sync_mark(prof.lin_proj_ms, ev0, ev1);

            mark_start();
            launch_qwen4_causal_conv1d_silu(
                d_lin_qkv, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], d_lin_qkv_conv,
                T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream,
                save_verify_snaps ? sl.verify_conv_snaps[lw.linear_idx] : nullptr);

            launch_qwen4_gated_delta_rule(
                d_lin_qkv_conv, d_lin_a, d_lin_b, lw.lin_A_log, lw.lin_dt_bias,
                sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                T, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream,
                save_verify_snaps ? sl.verify_ssm_snaps[lw.linear_idx] : nullptr);

            bool use_sig = (cfg.output_gate_type == "sigmoid");
            launch_qwen4_rmsnorm_gated(
                d_lin_out, d_lin_z, lw.lin_norm_w, d_lin_out,
                T * lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);
            sync_mark(prof.deltanet_ms, ev0, ev1);

            mark_start();
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
            if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
            sync_mark(prof.lin_proj_ms, ev0, ev1);
        } else {
            mark_start();
            linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
            linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
            linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
            linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);
            sync_mark(prof.full_proj_ms, ev0, ev1);

            mark_start();
            launch_qwen4_attn_qk_prep_and_cache(
                d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                T, start_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);

            launch_qwen4_qsa_prep_and_compress(
                d_idx_qk, lw.idx_q_norm, lw.idx_k_norm,
                d_idx_q, sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                T, start_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, stream,
                save_verify_snaps ? sl.verify_qsa_tail_snaps[lw.full_idx] : nullptr);

            launch_qwen4_sparse_attn(
                d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel, d_attn_out,
                T, start_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                stream);
            sync_mark(prof.full_attn_ms, ev0, ev1);

            mark_start();
            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
            if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
            sync_mark(prof.full_proj_ms, ev0, ev1);
        }

        // 4. Attention Hyper-Connection inject
        mark_start();
        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
        sync_mark(prof.hc_ms, ev0, ev1);

        // 5. MLP Hyper-Connection pre-mix
        run_hc_pre(lw.mlp_hc, true);

        // 6. Sparse MoE (256 NVFP4 experts, top-8) + Gated Shared Expert
        mark_start();
        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
        if (T >= 32) {
            launch_qwen4_moe_nvfp4_prefill(
                d_mixed, d_topk_ids, d_topk_weights,
                lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                lw.w_down, lw.w_down_sc, lw.w_down_gs,
                d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                d_moe_sorted_tk, d_moe_tk_to_sorted,
                d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                d_sub_out, T, E, D, inter, K, stream, e_start_loc, e_count_loc);
        } else {
            launch_qwen4_moe_nvfp4(
                d_mixed, d_topk_ids, d_topk_weights,
                lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                lw.w_down, lw.w_down_sc, lw.w_down_gs,
                d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
        }
        sync_mark(prof.moe_ms, ev0, ev1);

        mark_start();
        linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
        linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj, lw.shared_up_fp4, d_shared_up);
        launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
        linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
        gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
        launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        sync_mark(prof.shared_ms, ev0, ev1);

        // 7. MLP Hyper-Connection inject
        mark_start();
        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
        sync_mark(prof.hc_ms, ev0, ev1);

        if (df2.loaded && d_aux_taps && tap_mode != 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    if (tap_mode == 0) {
                        launch_qwen4_hc_mean(d_hyper, dst, T, hc, D, stream);
                    } else {
                        for (int t = 0; t < T; ++t) {
                            Q4_CUDA_CHECK(cudaMemcpyAsync(dst + (size_t)t * D, d_hyper + (size_t)t * hc_D,
                                                          sizeof(__nv_bfloat16) * D, cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }
            }
        }
    }

    // Final Hyper-Connection mixer -> d_mixed [T, D]
    run_hc_pre(final_hc, false);
    if (profile_stages) {
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
}

void Qwen4Model::forward_decode_step_gpu(int slot_id) {
    const int T = 1;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int inter = cfg.moe_intermediate_size;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
    launch_qwen4_repeat_hc(d_embed, d_hyper, T, hc, D, stream);

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject) {
        launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
        linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
        launch_qwen4_hc_silu_scale(d_hc_down, cfg.hc_lowrank, 1.0f / (float)hc, stream);
        linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
        launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
        if (compute_inject) {
            gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
        }
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];
        if (lw.ple.present) {
            launch_qwen4_ple_ngram_lookup(
                d_tokens, T, cfg.eos_token_id, sl.ple_tok_hist,
                lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                d_ple_emb, stream);
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            qwen4_bf16_add_inplace_kernel<<<(hc_D + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, hc_D);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, d_hyper, lw.ple.conv1d_w, sl.ple_conv_state, d_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream, nullptr);
        }

        run_hc_pre(lw.attn_hc, true);
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(dst, d_mixed, sizeof(__nv_bfloat16) * (size_t)D,
                                                  cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        if (lw.is_linear) {
            linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
            linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z);
            gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
            gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, d_lin_b);
            launch_qwen4_causal_conv1d_silu(
                d_lin_qkv, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], d_lin_qkv_conv,
                T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream);
            launch_qwen4_gated_delta_rule(
                d_lin_qkv_conv, d_lin_a, d_lin_b, lw.lin_A_log, lw.lin_dt_bias,
                sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                T, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream);
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            launch_qwen4_rmsnorm_gated(
                d_lin_out, d_lin_z, lw.lin_norm_w, d_lin_out,
                lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
            if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        } else {
            linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
            linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
            linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
            linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);

            launch_qwen4_attn_qk_prep_decode_dpos(
                d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);

            launch_qwen4_qsa_prep_decode_dpos(
                d_idx_qk, lw.idx_q_norm, lw.idx_k_norm,
                d_idx_q, sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                d_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, stream);

            launch_qwen4_dense_attn_decode_dpos(
                d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                d_attn_out, d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim, stream);

            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
            if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        }

        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
        run_hc_pre(lw.mlp_hc, true);

        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
        launch_qwen4_moe_nvfp4(
            d_mixed, d_topk_ids, d_topk_weights,
            lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
            lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
            lw.w_down, lw.w_down_sc, lw.w_down_gs,
            d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);

        linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
        linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj, lw.shared_up_fp4, d_shared_up);
        launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, sh_inter, stream);
        linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
        gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
        launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
    }

    run_hc_pre(final_hc, false);
    if (tp_rank == 0) {
        linear_proj(1, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        launch_qwen4_argmax(d_logits, cfg.vocab_size, d_argmax, stream);
    }
}

int32_t Qwen4Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardGreedy;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = T;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks);
    }
    bool graph_ok = (T == 1 && use_cuda_graph && !profile_stages && start_pos < cfg.indexer_budget &&
                     tp_comm.can_capture_graph(1, cfg.hidden_size));
    if (graph_ok) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!decode_graph_ready[slot_id]) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_decode_step_gpu(slot_id);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs[slot_id], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            decode_graph_ready[slot_id] = true;
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(decode_graphs[slot_id], stream));
        if (tp_rank != 0) {
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            return 0;
        }
        int32_t tok = 0;
        Q4_CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return tok;
    }

    forward_hidden(h_tokens, T, start_pos, slot_id);
    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return 0;
    }
    const __nv_bfloat16* last_h = d_mixed + (size_t)(T - 1) * cfg.hidden_size;
    cudaEvent_t h0 = nullptr, h1 = nullptr;
    if (profile_stages) { cudaEventCreate(&h0); cudaEventCreate(&h1); cudaEventRecord(h0, stream); }
    linear_proj(1, cfg.vocab_size, cfg.hidden_size, last_h, lm_head_w, lm_head_fp4, d_logits);
    launch_qwen4_argmax(d_logits, cfg.vocab_size, d_argmax, stream);
    if (profile_stages) {
        cudaEventRecord(h1, stream); cudaEventSynchronize(h1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, h0, h1); prof.head_ms += ms;
        cudaEventDestroy(h0); cudaEventDestroy(h1);
    }
    int32_t tok = 0;
    Q4_CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    return tok;
}

void Qwen4Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardLogits;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = T;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks);
    }
    forward_hidden(h_tokens, T, start_pos, slot_id);
    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    const __nv_bfloat16* last_h = d_mixed + (size_t)(T - 1) * cfg.hidden_size;
    linear_proj(1, cfg.vocab_size, cfg.hidden_size, last_h, lm_head_w, lm_head_fp4, d_logits);
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, cfg.vocab_size, stream);
    h_logits.resize(cfg.vocab_size);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits_f32, sizeof(float) * cfg.vocab_size, cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Qwen4Model::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (!df2.loaded || !d_aux_taps || count <= 0) return;
    df2.store_context_kv(d_aux_taps + (size_t)aux_tok_offset * cfg.hidden_size, max_batch_tokens, count, start_pos, slot_id);
}

void Qwen4Model::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                              const DFlash2SelectParams*, DraftTokenDist* h_out_q) {
    if (!df2.loaded) return;
    df2.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
    if (h_out_q) {
        for (int j = 0; j < num_draft; ++j) {
            h_out_q[j].count = 1;
            h_out_q[j].ids[0] = h_out_drafts[j];
            h_out_q[j].probs[0] = 1.0f;
            h_out_q[j].pre_conf = 1.0f;
        }
    }
}

void Qwen4Model::forward_verify_step_gpu(int slot_id, int L) {
    const int T = L;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int inter = cfg.moe_intermediate_size;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
    launch_qwen4_repeat_hc(d_embed, d_hyper, T, hc, D, stream);

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject) {
        launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
        linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
        launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
        linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
        launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
        if (compute_inject) {
            gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
        }
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];
        if (lw.ple.present) {
            launch_qwen4_ple_ngram_lookup(
                d_tokens, T, cfg.eos_token_id, sl.ple_tok_hist,
                lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                d_ple_emb, stream);
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            int n_hc = T * hc_D;
            qwen4_bf16_add_inplace_kernel<<<(n_hc + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, n_hc);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, d_hyper, lw.ple.conv1d_w, sl.ple_conv_state, d_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream, sl.verify_ple_conv_snaps);
        }

        run_hc_pre(lw.attn_hc, true);
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(dst, d_mixed, sizeof(__nv_bfloat16) * (size_t)T * D,
                                                  cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        if (lw.is_linear) {
            linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
            linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z);
            gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
            gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, d_lin_b);
            launch_qwen4_causal_conv1d_silu(
                d_lin_qkv, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], d_lin_qkv_conv,
                T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream, sl.verify_conv_snaps[lw.linear_idx]);
            launch_qwen4_gated_delta_rule(
                d_lin_qkv_conv, d_lin_a, d_lin_b, lw.lin_A_log, lw.lin_dt_bias,
                sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                T, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream,
                sl.verify_ssm_snaps[lw.linear_idx]);
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            launch_qwen4_rmsnorm_gated(
                d_lin_out, d_lin_z, lw.lin_norm_w, d_lin_out,
                T * lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
            if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        } else {
            linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
            linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
            linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
            linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);

            launch_qwen4_attn_qk_prep_dpos(
                d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                T, d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);

            launch_qwen4_qsa_k_compress_dpos(
                d_idx_qk, lw.idx_k_norm, sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                T, d_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, stream,
                sl.verify_qsa_tail_snaps[lw.full_idx]);

            launch_qwen4_dense_attn_dpos(
                d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                d_attn_out, T, d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim, stream);

            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
            if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        }

        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
        run_hc_pre(lw.mlp_hc, true);

        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
        launch_qwen4_moe_nvfp4(
            d_mixed, d_topk_ids, d_topk_weights,
            lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
            lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
            lw.w_down, lw.w_down_sc, lw.w_down_gs,
            d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);

        linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
        linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj, lw.shared_up_fp4, d_shared_up);
        launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
        linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
        gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
        launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
    }

    run_hc_pre(final_hc, false);
    if (tp_rank == 0) {
        linear_proj(T, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        launch_qwen4_argmax_batch(d_logits, T, cfg.vocab_size, d_verify_argmax, stream);
    }
}

void Qwen4Model::forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardVerifyGreedy;
        cmd.T = L;
        cmd.L = L;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = L;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks);
    }
    auto& sl = slots[slot_id];
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.h_ple_hist_pre, sl.ple_tok_hist, sizeof(sl.h_ple_hist_pre), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    sl.last_verify_L = L;
    for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[i];

    bool graph_ok = (use_cuda_graph && !profile_stages && L >= 2 && L <= 8 &&
                     (start_pos + L) <= cfg.indexer_budget &&
                     tp_comm.can_capture_graph(L, cfg.hidden_size));
    if (graph_ok) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * L, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!verify_graphs[slot_id][L]) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_verify_step_gpu(slot_id, L);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&verify_graphs[slot_id][L], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(verify_graphs[slot_id][L], stream));
        if (tp_rank == 0) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * L, cudaMemcpyDeviceToHost, stream));
        }
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }

    forward_hidden(h_tokens, L, start_pos, slot_id, true);
    if (tp_rank == 0) {
        linear_proj(L, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        launch_qwen4_argmax_batch(d_logits, L, cfg.vocab_size, d_verify_argmax, stream);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * L, cudaMemcpyDeviceToHost, stream));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
}

SpecVerifyResult Qwen4Model::forward_verify_sampled(
    const int32_t* h_tokens, int L, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker,
    int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardVerifySampled;
        cmd.T = L;
        cmd.L = L;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = L;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks);
    }
    auto& sl = slots[slot_id];
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.h_ple_hist_pre, sl.ple_tok_hist, sizeof(sl.h_ple_hist_pre), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    sl.last_verify_L = L;
    for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[i];

    bool graph_ok = (use_cuda_graph && !profile_stages && L >= 2 && L <= 8 &&
                     (start_pos + L) <= cfg.indexer_budget &&
                     tp_comm.can_capture_graph(L, cfg.hidden_size));
    if (graph_ok) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * L, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!verify_graphs[slot_id][L]) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_verify_step_gpu(slot_id, L);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&verify_graphs[slot_id][L], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(verify_graphs[slot_id][L], stream));
    } else {
        forward_hidden(h_tokens, L, start_pos, slot_id, true);
        if (tp_rank == 0) {
            linear_proj(L, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        }
    }

    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return SpecVerifyResult{};
    }

    size_t n_logits = (size_t)L * (size_t)cfg.vocab_size;
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);
    h_verify_logits_f32.resize(n_logits);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_verify_logits_f32.data(), d_logits_f32,
                                  sizeof(float) * n_logits, cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

    return speculative_verify_sequence(
        h_verify_logits_f32.data(), L - 1, cfg.vocab_size, h_tokens + 1,
        temp, top_p, rng, 0.0f, draft_dists, think_tracker, top_k, min_p, dry_tracker);
}

void Qwen4Model::rollback_conv_states(int accepted_len, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::RollbackConv;
        cmd.slot_id = slot_id;
        cmd.extra = accepted_len;
        q4_bcast_cmd(tp_comm, cmd);
    }
    auto& sl = slots[slot_id];
    if (accepted_len <= 0 || accepted_len >= sl.last_verify_L) return;
    int idx = accepted_len - 1;
    int lin_conv_dim = lin_conv_dim_loc;
    size_t conv_one = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
    int ssm_elems = lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (size_t i = 0; i < sl.lin_conv_state.size(); ++i) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_conv_state[i], sl.verify_conv_snaps[i] + (size_t)idx * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim,
                                      conv_one, cudaMemcpyDeviceToDevice, stream));
        launch_qwen4_bf16_to_f32(sl.verify_ssm_snaps[i] + (size_t)idx * ssm_elems, sl.lin_ssm_state[i], ssm_elems, stream);
    }
    size_t qsa_tail_one = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (size_t i = 0; i < sl.idx_k_tail.size() && i < sl.verify_qsa_tail_snaps.size(); ++i) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            sl.idx_k_tail[i],
            sl.verify_qsa_tail_snaps[i] + (size_t)idx * cfg.indexer_compress_ratio * cfg.indexer_head_dim,
            qsa_tail_one, cudaMemcpyDeviceToDevice, stream));
    }
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    int hc_D = cfg.hc_count * cfg.hidden_size;
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_conv_state, sl.verify_ple_conv_snaps + (size_t)idx * ple_conv_state_len * hc_D,
                                  sizeof(__nv_bfloat16) * ple_conv_state_len * hc_D, cudaMemcpyDeviceToDevice, stream));
    // Recompute exact 2-token PLE history after `accepted_len` tokens
    int64_t new_hist[2];
    if (accepted_len >= 2) {
        new_hist[0] = sl.h_verify_tokens[accepted_len - 2];
        new_hist[1] = sl.h_verify_tokens[accepted_len - 1];
    } else {
        new_hist[0] = sl.h_ple_hist_pre[1];
        new_hist[1] = sl.h_verify_tokens[0];
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist, new_hist, sizeof(new_hist), cudaMemcpyHostToDevice, stream));
}

void Qwen4Model::forward_batch_hidden(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, bool save_verify_snaps) {
    const int T = B * L;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int inter = cfg.moe_intermediate_size;
    const int sh_inter = sh_inter_loc;
    const int n_lin = cfg.num_linear_layers();
    const int n_full = cfg.num_full_layers();
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;

    // Upload tokens, positions, and per-slot pointer tables in one shot (using pre-allocated host buffers)
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * T, cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos, h_positions, sizeof(int32_t) * B, cudaMemcpyHostToDevice, stream));

    auto& h_conv_ptrs = h_batch_conv_ptrs;
    auto& h_conv_snap_ptrs = h_batch_conv_snap_ptrs;
    auto& h_ssm_ptrs = h_batch_ssm_ptrs;
    auto& h_ssm_snap_ptrs = h_batch_ssm_snap_ptrs;
    auto& h_k_ptrs = h_batch_k_ptrs;
    auto& h_v_ptrs = h_batch_v_ptrs;
    auto& h_qsa_tail_ptrs = h_batch_qsa_tail_ptrs;
    auto& h_qsa_comp_ptrs = h_batch_qsa_comp_ptrs;
    auto& h_qsa_snap_ptrs = h_batch_qsa_snap_ptrs;

    bool all_dense_attn = true;
    for (int b = 0; b < B; ++b) {
        int sid = h_slots[b];
        auto& sl = slots[sid];
        if (h_positions[b] + L > cfg.indexer_budget) all_dense_attn = false;
        for (int i = 0; i < n_lin; ++i) {
            h_conv_ptrs[i * max_slots + b] = sl.lin_conv_state[i];
            h_ssm_ptrs[i * max_slots + b] = sl.lin_ssm_state[i];
            if (save_verify_snaps && !sl.verify_conv_snaps.empty()) {
                h_conv_snap_ptrs[i * max_slots + b] = sl.verify_conv_snaps[i];
                h_ssm_snap_ptrs[i * max_slots + b] = sl.verify_ssm_snaps[i];
            }
        }
        for (int i = 0; i < n_full; ++i) {
            h_k_ptrs[i * max_slots + b] = sl.k_cache[i];
            h_v_ptrs[i * max_slots + b] = sl.v_cache[i];
            h_qsa_tail_ptrs[i * max_slots + b] = sl.idx_k_tail[i];
            h_qsa_comp_ptrs[i * max_slots + b] = sl.idx_comp_k[i];
            if (save_verify_snaps && !sl.verify_qsa_tail_snaps.empty()) {
                h_qsa_snap_ptrs[i * max_slots + b] = sl.verify_qsa_tail_snaps[i];
            }
        }
    }

    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_conv_ptrs, h_conv_ptrs.data(), sizeof(__nv_bfloat16*) * h_conv_ptrs.size(), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ssm_ptrs, h_ssm_ptrs.data(), sizeof(float*) * h_ssm_ptrs.size(), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_ptrs, h_k_ptrs.data(), sizeof(__nv_bfloat16*) * h_k_ptrs.size(), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_ptrs, h_v_ptrs.data(), sizeof(__nv_bfloat16*) * h_v_ptrs.size(), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_tail_ptrs, h_qsa_tail_ptrs.data(), sizeof(__nv_bfloat16*) * h_qsa_tail_ptrs.size(), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_comp_ptrs, h_qsa_comp_ptrs.data(), sizeof(__nv_bfloat16*) * h_qsa_comp_ptrs.size(), cudaMemcpyHostToDevice, stream));
    if (save_verify_snaps) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_conv_snap_ptrs, h_conv_snap_ptrs.data(), sizeof(__nv_bfloat16*) * h_conv_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ssm_snap_ptrs, h_ssm_snap_ptrs.data(), sizeof(__nv_bfloat16*) * h_ssm_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_snap_ptrs, h_qsa_snap_ptrs.data(), sizeof(__nv_bfloat16*) * h_qsa_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
    }

    launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
    launch_qwen4_repeat_hc(d_embed, d_hyper, T, hc, D, stream);

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject) {
        launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
        linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
        launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
        linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
        launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
        if (compute_inject) {
            gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
        }
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];

        if (lw.ple.present) {
            for (int b = 0; b < B; ++b) {
                auto& sl = slots[h_slots[b]];
                launch_qwen4_ple_ngram_lookup(
                    d_tokens + b * L, L, cfg.eos_token_id, sl.ple_tok_hist,
                    lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                    lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                    d_ple_emb + (size_t)b * L * cfg.ple_embed_dim, stream);
            }
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            int n_hc = T * hc_D;
            qwen4_bf16_add_inplace_kernel<<<(n_hc + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, n_hc);
            for (int b = 0; b < B; ++b) {
                auto& sl = slots[h_slots[b]];
                size_t off = (size_t)b * L * hc_D;
                launch_qwen4_dilated_conv1d_silu_add(
                    d_ple_gv_norm + off, d_hyper + off, lw.ple.conv1d_w, sl.ple_conv_state, d_hyper + off,
                    L, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream,
                    save_verify_snaps ? sl.verify_ple_conv_snaps : nullptr);
            }
        }

        run_hc_pre(lw.attn_hc, true);
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(dst, d_mixed, sizeof(__nv_bfloat16) * (size_t)T * D,
                                                  cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        if (lw.is_linear) {
            linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
            linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z);
            gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
            gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, d_lin_b);
            int lbase = lw.linear_idx * max_slots;
            launch_qwen4_causal_conv1d_silu_batch(
                d_lin_qkv, lw.lin_conv1d_w, d_batch_conv_ptrs + lbase, d_lin_qkv_conv,
                B, L, lin_conv_dim, cfg.linear_conv_kernel_dim, stream,
                save_verify_snaps ? (d_batch_conv_snap_ptrs + lbase) : nullptr);
            launch_qwen4_gated_delta_rule_batch(
                d_lin_qkv_conv, d_lin_a, d_lin_b, lw.lin_A_log, lw.lin_dt_bias,
                d_batch_ssm_ptrs + lbase, d_lin_out,
                B, L, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream,
                save_verify_snaps ? (d_batch_ssm_snap_ptrs + lbase) : nullptr);
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            launch_qwen4_rmsnorm_gated(
                d_lin_out, d_lin_z, lw.lin_norm_w, d_lin_out,
                T * lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
            if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        } else {
            linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
            linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
            linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
            linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);

            int fbase = lw.full_idx * max_slots;
            launch_qwen4_attn_qk_prep_batch(
                d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                d_attn_q, d_attn_gate, d_batch_k_ptrs + fbase, d_batch_v_ptrs + fbase,
                B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);

            if (all_dense_attn) {
                launch_qwen4_qsa_k_compress_batch(
                    d_idx_qk, lw.idx_k_norm, d_batch_qsa_tail_ptrs + fbase, d_batch_qsa_comp_ptrs + fbase,
                    B, L, d_batch_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                    cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, stream,
                    save_verify_snaps ? (d_batch_qsa_snap_ptrs + fbase) : nullptr);
                launch_qwen4_dense_attn_batch(
                    d_attn_q, d_attn_gate, d_batch_k_ptrs + fbase, d_batch_v_ptrs + fbase,
                    d_attn_out, B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim, stream);
            } else {
                for (int b = 0; b < B; ++b) {
                    auto& sl = slots[h_slots[b]];
                    size_t tok_off = (size_t)b * L;
                    launch_qwen4_qsa_prep_and_compress(
                        d_idx_qk + tok_off * idx_qk_dim, lw.idx_q_norm, lw.idx_k_norm,
                        d_idx_q + tok_off * cfg.indexer_n_heads * cfg.indexer_head_dim,
                        sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                        L, h_positions[b], cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                        cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, stream,
                        save_verify_snaps ? sl.verify_qsa_tail_snaps[lw.full_idx] : nullptr);
                    launch_qwen4_sparse_attn(
                        d_attn_q + tok_off * q_dim, d_attn_gate + tok_off * q_dim,
                        sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                        d_idx_q + tok_off * cfg.indexer_n_heads * cfg.indexer_head_dim,
                        sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel,
                        d_attn_out + tok_off * q_dim,
                        L, h_positions[b], q_heads_loc, kv_heads_loc, cfg.head_dim,
                        cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                        stream);
                }
            }

            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
            if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        }

        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
        run_hc_pre(lw.mlp_hc, true);

        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
        if (T >= 32) {
            launch_qwen4_moe_nvfp4_prefill(
                d_mixed, d_topk_ids, d_topk_weights,
                lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                lw.w_down, lw.w_down_sc, lw.w_down_gs,
                d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                d_moe_sorted_tk, d_moe_tk_to_sorted,
                d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                d_sub_out, T, E, D, inter, K, stream, e_start_loc, e_count_loc);
        } else {
            launch_qwen4_moe_nvfp4(
                d_mixed, d_topk_ids, d_topk_weights,
                lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                lw.w_down, lw.w_down_sc, lw.w_down_gs,
                d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
        }

        linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
        linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj, lw.shared_up_fp4, d_shared_up);
        launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
        linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
        gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
        launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);

        if (df2.loaded && d_aux_taps && tap_mode != 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    if (tap_mode == 0) {
                        launch_qwen4_hc_mean(d_hyper, dst, T, hc, D, stream);
                    } else {
                        for (int t = 0; t < T; ++t) {
                            Q4_CUDA_CHECK(cudaMemcpyAsync(dst + (size_t)t * D, d_hyper + (size_t)t * hc_D,
                                                          sizeof(__nv_bfloat16) * D, cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }
            }
        }
    }

    run_hc_pre(final_hc, false);
}

void Qwen4Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        h_out_tokens[0] = forward_and_greedy(&h_tokens[0], 1, h_positions[0], h_slots[0]);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchDecode;
        cmd.B = B;
        cmd.n_toks = B;
        cmd.n_slots = B;
        cmd.n_pos = B;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks, h_slots, cmd.n_slots, h_positions, cmd.n_pos);
    }
    forward_batch_hidden(h_tokens, h_slots, h_positions, B, 1, false);
    if (tp_rank == 0) {
        linear_proj(B, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        launch_qwen4_argmax_batch(d_logits, B, cfg.vocab_size, d_verify_argmax, stream);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * B, cudaMemcpyDeviceToHost, stream));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Qwen4Model::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    if (B == 1) {
        forward_logits(&h_tokens[0], 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchDecode;
        cmd.B = B;
        cmd.n_toks = B;
        cmd.n_slots = B;
        cmd.n_pos = B;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks, h_slots, cmd.n_slots, h_positions, cmd.n_pos);
    }
    forward_batch_hidden(h_tokens, h_slots, h_positions, B, 1, false);
    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    linear_proj(B, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    size_t n_logits = (size_t)B * (size_t)cfg.vocab_size;
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);
    h_logits_flat.resize(n_logits);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_logits_flat.data(), d_logits_f32, sizeof(float) * n_logits, cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Qwen4Model::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    for (int b = 0; b < B; ++b) {
        commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets[b]);
    }
}

void Qwen4Model::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
    int B, int num_draft, int32_t* h_out_drafts_flat,
    const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q_flat) {
    for (int b = 0; b < B; ++b) {
        draft_tokens(
            h_anchors[b], h_pos[b], num_draft,
            h_out_drafts_flat + (size_t)b * num_draft, h_slots[b],
            h_sel_params ? &h_sel_params[b] : nullptr,
            h_out_q_flat ? (h_out_q_flat + (size_t)b * num_draft) : nullptr);
    }
}

void Qwen4Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        forward_verify_greedy(h_tokens, L, h_positions[0], h_out_tokens, h_slots[0]);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchVerify;
        cmd.B = B;
        cmd.L = L;
        cmd.n_toks = B * L;
        cmd.n_slots = B;
        cmd.n_pos = B;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks, h_slots, cmd.n_slots, h_positions, cmd.n_pos);
    }
    for (int b = 0; b < B; ++b) {
        auto& sl = slots[h_slots[b]];
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.h_ple_hist_pre, sl.ple_tok_hist, sizeof(sl.h_ple_hist_pre), cudaMemcpyDeviceToHost, stream));
        sl.last_verify_L = L;
        for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[b * L + i];
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

    int T = B * L;
    forward_batch_hidden(h_tokens, h_slots, h_positions, B, L, true);
    if (tp_rank == 0) {
        linear_proj(T, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        launch_qwen4_argmax_batch(d_logits, T, cfg.vocab_size, d_verify_argmax, stream);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * T, cudaMemcpyDeviceToHost, stream));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Qwen4Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    if (B == 1) {
        h_out_results[0] = forward_verify_sampled(
            h_tokens, L, h_positions[0], temps[0], top_ps[0], *rngs[0],
            think_trackers ? think_trackers[0] : nullptr,
            top_ks ? top_ks[0] : 0,
            draft_dists ? draft_dists[0] : nullptr,
            min_ps ? min_ps[0] : 0.0f,
            dry_trackers ? dry_trackers[0] : nullptr,
            h_slots[0]);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchVerifySampled;
        cmd.B = B;
        cmd.L = L;
        cmd.n_toks = B * L;
        cmd.n_slots = B;
        cmd.n_pos = B;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks, h_slots, cmd.n_slots, h_positions, cmd.n_pos);
    }
    for (int b = 0; b < B; ++b) {
        auto& sl = slots[h_slots[b]];
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.h_ple_hist_pre, sl.ple_tok_hist, sizeof(sl.h_ple_hist_pre), cudaMemcpyDeviceToHost, stream));
        sl.last_verify_L = L;
        for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[b * L + i];
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

    int T = B * L;
    forward_batch_hidden(h_tokens, h_slots, h_positions, B, L, true);
    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    linear_proj(T, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    size_t n_logits = (size_t)T * (size_t)cfg.vocab_size;
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);
    h_verify_logits_f32.resize(n_logits);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_verify_logits_f32.data(), d_logits_f32, sizeof(float) * n_logits, cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int b = 0; b < B; ++b) {
        const float* row_logits = h_verify_logits_f32.data() + (size_t)b * L * cfg.vocab_size;
        h_out_results[b] = speculative_verify_sequence(
            row_logits, L - 1, cfg.vocab_size, h_tokens + b * L + 1,
            temps[b], top_ps[b], *rngs[b], 0.0f,
            draft_dists ? draft_dists[b] : nullptr,
            think_trackers ? think_trackers[b] : nullptr,
            top_ks ? top_ks[b] : 0,
            min_ps ? min_ps[b] : 0.0f,
            dry_trackers ? dry_trackers[b] : nullptr);
    }
}

void Qwen4Model::rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B) {
    for (int b = 0; b < B; ++b) {
        rollback_conv_states(h_accepted_lens[b], h_slot_ids[b]);
    }
}

void Qwen4Model::shutdown_tp_workers() {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::Shutdown;
        q4_bcast_cmd(tp_comm, cmd);
    }
}

void Qwen4Model::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    fprintf(stderr, "[warpgrid-qwen4-tp] Worker rank %d/%d ready (gpu_rdma=%d, cuda_graph=%d)\n",
            tp_rank, tp_size, tp_comm.has_gpu_rdma() ? 1 : 0, use_cuda_graph ? 1 : 0);
    std::vector<int32_t> toks, s_ids, pos;
    std::vector<int32_t> dummy_out;
    std::vector<float> dummy_logits;
    std::mt19937 dummy_rng(0);
    while (true) {
        TpStepCmd cmd{};
        tp_comm.ctrl.recv_cmd(cmd, toks, s_ids, pos);
        switch (cmd.op) {
            case TpOp::Shutdown:
                fprintf(stderr, "[warpgrid-qwen4-tp] Worker rank %d shutting down\n", tp_rank);
                return;
            case TpOp::ResetCache:
                reset_cache(cmd.slot_id);
                break;
            case TpOp::ForwardGreedy:
                (void)forward_and_greedy(toks.data(), cmd.T, cmd.start_pos, cmd.slot_id);
                break;
            case TpOp::ForwardLogits:
                forward_logits(toks.data(), cmd.T, cmd.start_pos, dummy_logits, cmd.slot_id);
                break;
            case TpOp::ForwardVerifyGreedy:
                dummy_out.resize(cmd.L);
                forward_verify_greedy(toks.data(), cmd.L, cmd.start_pos, dummy_out.data(), cmd.slot_id);
                break;
            case TpOp::ForwardVerifySampled:
                (void)forward_verify_sampled(toks.data(), cmd.L, cmd.start_pos, 0.0f, 1.0f, dummy_rng,
                                             nullptr, 0, nullptr, 0.0f, nullptr, cmd.slot_id);
                break;
            case TpOp::ForwardBatchDecode:
                dummy_out.resize(cmd.B);
                forward_batch_decode_greedy(toks.data(), s_ids.data(), pos.data(), cmd.B, dummy_out.data());
                break;
            case TpOp::ForwardBatchVerify:
            case TpOp::ForwardBatchVerifySampled:
                dummy_out.resize((size_t)cmd.B * cmd.L);
                forward_batch_verify_greedy(toks.data(), s_ids.data(), pos.data(), cmd.B, cmd.L, dummy_out.data());
                break;
            case TpOp::RollbackConv:
                rollback_conv_states(cmd.extra, cmd.slot_id);
                break;
            default:
                break;
        }
    }
}

} // namespace ink
