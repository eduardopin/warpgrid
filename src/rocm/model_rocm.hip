#include "model_rocm.hpp"
#include "kernels_rocm.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#define CHECK_HIP(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        throw std::runtime_error(std::string("HIP error: ") + hipGetErrorString(_e)); \
    } \
} while (0)

#define CHECK_HIPBLAS(x) do { \
    hipblasStatus_t _s = (x); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("hipBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

namespace ink {

struct LayerWeightsRocm {
    bool is_local = true;
    bool is_loop_core = false;
    bool is_mxfp8 = false;

    __hip_bfloat16* attn_norm = nullptr;
    __hip_bfloat16* mlp_norm = nullptr;

    __hip_bfloat16* w_qrgs = nullptr;
    __hip_bfloat16* w_kv = nullptr;
    __hip_bfloat16* wq = nullptr;
    __hip_bfloat16* wk = nullptr;
    __hip_bfloat16* wv = nullptr;
    __hip_bfloat16* wr = nullptr;
    __hip_bfloat16* wo = nullptr;
    __hip_bfloat16* gate_attn = nullptr;
    __hip_bfloat16* sink_proj = nullptr;

    __hip_bfloat16* q_clip_scale = nullptr;
    __hip_bfloat16* rel_clip_scale = nullptr;
    __hip_bfloat16* rel_proj = nullptr;

    __hip_bfloat16* k_sconv_w = nullptr;
    __hip_bfloat16* k_sconv_proj = nullptr;
    __hip_bfloat16* v_sconv_w = nullptr;
    __hip_bfloat16* v_sconv_proj = nullptr;
    __hip_bfloat16* attn_sconv_w = nullptr;
    __hip_bfloat16* mlp_sconv_w = nullptr;

    __hip_bfloat16* ctrl_down[4] = {};
    __hip_bfloat16* ctrl_gain[4] = {};
    __hip_bfloat16* ctrl_forget[4] = {};

    __hip_bfloat16* gate_weight = nullptr;
    float* gate_bias = nullptr;

    uint8_t* w13_weight = nullptr;
    uint8_t* w13_scale = nullptr;
    float* w13_amax = nullptr;
    float* w13_denom = nullptr;
    uint8_t* w2_weight = nullptr;
    uint8_t* w2_scale = nullptr;
    float* w2_amax = nullptr;
    float* w2_denom = nullptr;
};

struct VisitCacheRocm {
    int cap = 0;
    bool is_local = true;
    __hip_bfloat16* k_cache = nullptr;
    __hip_bfloat16* v_cache = nullptr;
    uint8_t* k_cache_fp8 = nullptr;
    uint8_t* v_cache_fp8 = nullptr;
    float* k_scale_fp8 = nullptr;
    float* v_scale_fp8 = nullptr;

    __hip_bfloat16* k_conv_state = nullptr;
    __hip_bfloat16* v_conv_state = nullptr;
    __hip_bfloat16* attn_conv_state = nullptr;
    __hip_bfloat16* mlp_conv_state = nullptr;

    __hip_bfloat16* k_conv_snap = nullptr;
    __hip_bfloat16* v_conv_snap = nullptr;
    __hip_bfloat16* attn_conv_snap = nullptr;
    __hip_bfloat16* mlp_conv_snap = nullptr;

    __hip_bfloat16* k_snap = nullptr;
    __hip_bfloat16* v_snap = nullptr;
    uint8_t* k_snap_fp8 = nullptr;
    uint8_t* v_snap_fp8 = nullptr;
    float* k_scale_snap = nullptr;
    float* v_scale_snap = nullptr;
    __hip_bfloat16* k_cs_snap = nullptr;
    __hip_bfloat16* v_cs_snap = nullptr;
    __hip_bfloat16* attn_cs_snap = nullptr;
    __hip_bfloat16* mlp_cs_snap = nullptr;
};

struct Inkling2Model::Impl {
    hipStream_t stream = nullptr;
    hipblasHandle_t hipblas = nullptr;

    __hip_bfloat16* embed_w = nullptr;
    __hip_bfloat16* embed_norm_w = nullptr;
    __hip_bfloat16* final_norm_w = nullptr;
    __hip_bfloat16* unembed_w = nullptr;

    std::vector<float*> attn_queries;
    std::vector<float*> mlp_queries;
    float* output_query = nullptr;
    float* message_queries = nullptr;

    std::vector<LayerWeightsRocm> layers;
    std::vector<std::pair<int, int>> visits;
    std::vector<VisitCacheRocm> caches;
    DSparkDrafterRocm dspark;

    int32_t* d_tokens = nullptr;
    int32_t* d_slot_ids = nullptr;
    int32_t* d_positions = nullptr;
    int32_t* d_block_tables = nullptr;
    int32_t* d_out_tokens = nullptr;

    __hip_bfloat16* d_stack = nullptr;
    __hip_bfloat16* d_prelude_part = nullptr;
    __hip_bfloat16* d_bank = nullptr;
    float* d_prelude_dest = nullptr;
    float* d_messages = nullptr;
    float* d_fp32_mix = nullptr;
    __hip_bfloat16* d_pair_buf = nullptr;
    __hip_bfloat16* d_ctrl_h = nullptr;
    float* d_ctrl_tmp = nullptr;

    __hip_bfloat16* d_attn_in = nullptr;
    __hip_bfloat16* d_qrgs = nullptr;
    __hip_bfloat16* d_kv_out = nullptr;
    __hip_bfloat16* d_Q = nullptr;
    __hip_bfloat16* d_K = nullptr;
    __hip_bfloat16* d_V = nullptr;
    __hip_bfloat16* d_R = nullptr;
    __hip_bfloat16* d_gate = nullptr;
    __hip_bfloat16* d_sinks = nullptr;
    __hip_bfloat16* d_K_conv = nullptr;
    __hip_bfloat16* d_V_conv = nullptr;
    __hip_bfloat16* d_dyn_w = nullptr;
    __hip_bfloat16* d_rel_logits = nullptr;
    __hip_bfloat16* d_attn_raw = nullptr;
    __hip_bfloat16* d_attn_proj = nullptr;
    __hip_bfloat16* d_attn_out = nullptr;

    __hip_bfloat16* d_mlp_in = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_weights = nullptr;
    float* d_moe_act = nullptr;
    __hip_bfloat16* d_mlp_raw = nullptr;
    __hip_bfloat16* d_mlp_out = nullptr;

    __hip_bfloat16* d_moe_w13_bf16 = nullptr;
    __hip_bfloat16* d_moe_w2_bf16 = nullptr;
    __hip_bfloat16* d_moe_x_gather = nullptr;
    __hip_bfloat16* d_moe_gu = nullptr;
    __hip_bfloat16* d_moe_act_bf16 = nullptr;
    __hip_bfloat16* d_moe_y_exp = nullptr;
    float* d_moe_out_fp32 = nullptr;
    int32_t* d_moe_idx = nullptr;
    float* d_moe_gammas = nullptr;

    __hip_bfloat16* d_aux_states = nullptr;
    float* d_logits = nullptr;
    SampledRowSummary* d_sampled_summaries = nullptr;
    SampledCand* d_sampled_cands = nullptr;
    SparseDryEntry* d_dry_entries = nullptr;
    int32_t* d_dry_offsets = nullptr;

    std::vector<void*> gpu_allocs;
    bool save_conv_snaps = false;

    double prof_attn_res_ctrl_ms = 0.0;
    double prof_dense_proj_ms = 0.0;
    double prof_attn_sconv_ms = 0.0;
    double prof_router_ms = 0.0;
    double prof_moe_ms = 0.0;
    double prof_lm_head_ms = 0.0;
    int prof_steps = 0;

    ~Impl() {
        for (void* p : gpu_allocs) {
            if (p) (void)hipFree(p);
        }
        if (hipblas) (void)hipblasDestroy(hipblas);
        if (stream) (void)hipStreamDestroy(stream);
    }

    void* alloc_gpu(size_t bytes) {
        void* p = nullptr;
        CHECK_HIP(hipMalloc(&p, bytes));
        gpu_allocs.push_back(p);
        return p;
    }

    void linear_bf16(const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y, int M, int N, int K) {
        float alpha = 1.0f, beta = 0.0f;
        CHECK_HIPBLAS(hipblasGemmEx(
            hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            N, M, K, &alpha,
            W, HIP_R_16BF, K,
            X, HIP_R_16BF, K,
            &beta,
            Y, HIP_R_16BF, N,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }

    void linear_bf16_to_fp32(const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y, int M, int N, int K) {
        float alpha = 1.0f, beta = 0.0f;
        CHECK_HIPBLAS(hipblasGemmEx(
            hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            N, M, K, &alpha,
            W, HIP_R_16BF, K,
            X, HIP_R_16BF, K,
            &beta,
            Y, HIP_R_32F, N,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }

    void run_controller(
        const LayerWeightsRocm& lw, int s,
        const float* dest, const float* msg,
        const __hip_bfloat16* norm_w, __hip_bfloat16* out,
        int T, int D, int rank, float eps)
    {
        launch_pair_rms_norm(dest, msg, d_pair_buf, T, D, 1e-6f, stream);
        linear_bf16(d_pair_buf, lw.ctrl_down[s], d_ctrl_h, T, rank, 2 * D);
        launch_fused_ctrl_blend_rmsnorm(
            d_ctrl_h, lw.ctrl_gain[s], lw.ctrl_forget[s],
            dest, msg, norm_w, out, T, D, rank, eps, stream, d_ctrl_tmp);
    }

    void run_moe_grouped_prefill(
        const LayerWeightsRocm& lw, const __hip_bfloat16* x, __hip_bfloat16* out,
        int T, const InklingConfig& cfg)
    {
        int E = cfg.n_routed_experts;
        int K = cfg.num_experts_per_tok;
        int D = cfg.hidden_size;
        int inter = cfg.intermediate_size;
        int TK = T * K;

        std::vector<int32_t> h_ids(TK);
        std::vector<float> h_weights(TK);
        CHECK_HIP(hipMemcpyAsync(h_ids.data(), d_topk_ids, (size_t)TK * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        CHECK_HIP(hipMemcpyAsync(h_weights.data(), d_topk_weights, (size_t)TK * sizeof(float), hipMemcpyDeviceToHost, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<std::vector<int32_t>> exp_toks(E);
        std::vector<std::vector<float>> exp_w(E);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                int e = h_ids[t * K + k];
                if (e >= 0 && e < E) {
                    exp_toks[e].push_back(t);
                    exp_w[e].push_back(h_weights[t * K + k]);
                }
            }
        }

        CHECK_HIP(hipMemsetAsync(d_moe_out_fp32, 0, (size_t)T * D * sizeof(float), stream));

        for (int e = 0; e < E; ++e) {
            int M = (int)exp_toks[e].size();
            if (M == 0) continue;
            CHECK_HIP(hipMemcpyAsync(d_moe_idx, exp_toks[e].data(), (size_t)M * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            CHECK_HIP(hipMemcpyAsync(d_moe_gammas, exp_w[e].data(), (size_t)M * sizeof(float), hipMemcpyHostToDevice, stream));
            launch_gather_bf16(x, d_moe_idx, d_moe_x_gather, M, D, stream);

            if (lw.is_mxfp8) {
                launch_dequant_mxfp8_matrix(lw.w13_weight, lw.w13_scale, e, d_moe_w13_bf16, 2 * inter, D, stream);
            } else {
                launch_dequant_nvfp4_matrix(lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom, e, d_moe_w13_bf16, 2 * inter, D, stream);
            }
            linear_bf16(d_moe_x_gather, d_moe_w13_bf16, d_moe_gu, M, 2 * inter, D);
            launch_swiglu_softcap_bf16(d_moe_gu, d_moe_gammas, d_moe_act_bf16, M, inter, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);

            if (lw.is_mxfp8) {
                launch_dequant_mxfp8_matrix(lw.w2_weight, lw.w2_scale, e, d_moe_w2_bf16, D, inter, stream);
            } else {
                launch_dequant_nvfp4_matrix(lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom, e, d_moe_w2_bf16, D, inter, stream);
            }
            linear_bf16(d_moe_act_bf16, d_moe_w2_bf16, d_moe_y_exp, M, D, inter);
            launch_scatter_add_bf16_to_fp32(d_moe_y_exp, d_moe_idx, d_moe_out_fp32, M, D, stream);
        }
        launch_fp32_to_bf16(d_moe_out_fp32, out, T * D, stream);
    }

    void forward_single(
        const InklingConfig& cfg, int max_batch_tokens, int max_blocks_per_seq,
        int moe_group_thresh, bool profile_stages,
        const int32_t* h_tokens, int T, int start_pos, int slot_id, bool compute_all_logits)
    {
        if (T > max_batch_tokens) throw std::runtime_error("T exceeds max_batch_tokens");
        CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, stream));

        int D = cfg.hidden_size;
        int stack_stride = max_batch_tokens * D;
        int q_dim = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        int r_dim = cfg.num_attention_heads * cfg.d_rel;
        int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;

        hipEvent_t ev0 = nullptr, ev1 = nullptr;
        if (profile_stages) {
            CHECK_HIP(hipEventCreate(&ev0));
            CHECK_HIP(hipEventCreate(&ev1));
        }
        auto mark_start = [&]() { if (profile_stages) (void)hipEventRecord(ev0, stream); };
        auto mark_end = [&](double& acc) {
            if (profile_stages) {
                (void)hipEventRecord(ev1, stream);
                (void)hipEventSynchronize(ev1);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, ev0, ev1);
                acc += ms;
            }
        };

        launch_embed_norm(d_tokens, embed_w, embed_norm_w, d_stack, T, D, cfg.rms_norm_eps, stream);

        int num_blocks = 0;
        int prelude_blocks = 0;
        bool have_prelude_dest = false;

        for (size_t v = 0; v < visits.size(); ++v) {
            int i = visits[v].first;
            int pass_idx = visits[v].second;
            bool looped = (pass_idx > 0);
            const auto& lw = layers[i];
            auto& vc = caches[v];

            if (i == cfg.loop_core_start && !looped) {
                prelude_blocks = num_blocks;
                CHECK_HIP(hipMemcpyAsync(
                    d_prelude_part, d_stack + (int64_t)num_blocks * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                have_prelude_dest = false;
            } else if (i == cfg.loop_core_start && looped) {
                CHECK_HIP(hipMemcpyAsync(
                    d_bank, d_stack + (int64_t)(prelude_blocks + 1) * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(
                    d_bank + stack_stride, d_stack + (int64_t)(prelude_blocks + 2) * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                num_blocks = prelude_blocks;
                CHECK_HIP(hipMemcpyAsync(
                    d_stack + (int64_t)num_blocks * stack_stride, d_prelude_part,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                if (!have_prelude_dest) {
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride,
                        d_prelude_part, nullptr,
                        attn_queries[i - 1], 1, nullptr,
                        nullptr, d_prelude_dest,
                        T, D, cfg.rms_norm_eps, stream);
                    have_prelude_dest = true;
                }
            }

            __hip_bfloat16* partial = d_stack + (int64_t)num_blocks * stack_stride;

            if (dspark.loaded) {
                int aux_slot = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
                if (aux_slot >= 0) {
                    CHECK_HIP(hipMemcpyAsync(
                        d_aux_states + (int64_t)aux_slot * stack_stride, partial,
                        (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                }
            }

            mark_start();
            const __hip_bfloat16* q_in = nullptr;
            const __hip_bfloat16* k_in = nullptr;
            const __hip_bfloat16* v_in = nullptr;
            if (looped) {
                const float* mq = message_queries + (int64_t)(i - cfg.loop_core_start) * 4 * D;
                const __hip_bfloat16* nw_q = lw.attn_norm;
                const __hip_bfloat16* nw_k = lw.is_local ? lw.attn_norm : (lw.attn_norm + D);
                const __hip_bfloat16* nw_v = lw.is_local ? lw.attn_norm : (lw.attn_norm + 2 * D);
                launch_attn_res(
                    d_bank, 1, stack_stride,
                    d_bank + stack_stride, nullptr,
                    mq, 4, nullptr, nullptr, d_messages, T, D, cfg.rms_norm_eps, stream);

                const float* dest_q = nullptr;
                const float* dest_k = nullptr;
                const float* dest_v = nullptr;
                if (i == cfg.loop_core_start) {
                    dest_q = dest_k = dest_v = d_prelude_dest;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride,
                        partial, nullptr, attn_queries[i - 1], nq, nullptr,
                        nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream);
                    dest_q = d_fp32_mix;
                    dest_k = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)T * D);
                    dest_v = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)2 * T * D);
                }
                run_controller(lw, 0, dest_q, d_messages + (int64_t)0 * T * D, nw_q, d_attn_in + (int64_t)0 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                run_controller(lw, 1, dest_k, d_messages + (int64_t)1 * T * D, nw_k, d_attn_in + (int64_t)1 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                run_controller(lw, 2, dest_v, d_messages + (int64_t)2 * T * D, nw_v, d_attn_in + (int64_t)2 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                q_in = d_attn_in + (int64_t)0 * T * D;
                k_in = d_attn_in + (int64_t)1 * T * D;
                v_in = d_attn_in + (int64_t)2 * T * D;
            } else if (i == 0) {
                launch_rmsnorm(partial, lw.attn_norm, d_attn_in, T, D, cfg.rms_norm_eps, stream);
                q_in = k_in = v_in = d_attn_in;
            } else {
                int nq = lw.is_local ? 1 : 3;
                launch_attn_res(
                    d_stack, num_blocks, stack_stride,
                    partial, nullptr, attn_queries[i - 1], nq, lw.attn_norm,
                    d_attn_in, nullptr, T, D, cfg.rms_norm_eps, stream);
                q_in = d_attn_in;
                k_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)T * D);
                v_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)2 * T * D);
            }
            mark_end(prof_attn_res_ctrl_ms);

            mark_start();
            linear_bf16(q_in, lw.w_qrgs, d_qrgs, T, qrgs_dim, D);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
            if (k_in == v_in) {
                linear_bf16(k_in, lw.w_kv, d_kv_out, T, 2 * kv_dim, D);
                launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
            } else {
                linear_bf16(k_in, lw.wk, d_K, T, kv_dim, D);
                linear_bf16(v_in, lw.wv, d_V, T, kv_dim, D);
            }
            mark_end(prof_dense_proj_ms);

            mark_start();
            int64_t kv_slot_off = (int64_t)slot_id * vc.cap * kv_dim;
            __hip_bfloat16* slot_k_cache = vc.k_cache ? (vc.k_cache + kv_slot_off) : nullptr;
            __hip_bfloat16* slot_v_cache = vc.v_cache ? (vc.v_cache + kv_slot_off) : nullptr;
            int64_t sc_slot_off = (int64_t)slot_id * vc.cap * cfg.num_key_value_heads;
            uint8_t* slot_k_fp8 = (vc.k_cache_fp8 && lw.is_local) ? (vc.k_cache_fp8 + kv_slot_off) : vc.k_cache_fp8;
            uint8_t* slot_v_fp8 = (vc.v_cache_fp8 && lw.is_local) ? (vc.v_cache_fp8 + kv_slot_off) : vc.v_cache_fp8;
            float* slot_k_sc = (vc.k_scale_fp8 && lw.is_local) ? (vc.k_scale_fp8 + sc_slot_off) : vc.k_scale_fp8;
            float* slot_v_sc = (vc.v_scale_fp8 && lw.is_local) ? (vc.v_scale_fp8 + sc_slot_off) : vc.v_scale_fp8;
            const int32_t* slot_bt = (!lw.is_local) ? (d_block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;

            __hip_bfloat16* slot_k_cs = vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim;
            __hip_bfloat16* slot_v_cs = vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim;
            __hip_bfloat16* slot_attn_cs = vc.attn_conv_state + (int64_t)slot_id * 3 * D;
            __hip_bfloat16* slot_mlp_cs = vc.mlp_conv_state + (int64_t)slot_id * 3 * D;

            __hip_bfloat16* k_snap = save_conv_snaps ? (vc.k_conv_snap + (int64_t)slot_id * 8 * 3 * kv_dim) : nullptr;
            __hip_bfloat16* v_snap = save_conv_snaps ? (vc.v_conv_snap + (int64_t)slot_id * 8 * 3 * kv_dim) : nullptr;
            __hip_bfloat16* attn_snap = save_conv_snaps ? (vc.attn_conv_snap + (int64_t)slot_id * 8 * 3 * D) : nullptr;
            __hip_bfloat16* mlp_snap = save_conv_snaps ? (vc.mlp_conv_snap + (int64_t)slot_id * 8 * 3 * D) : nullptr;

            if (lw.is_local) {
                launch_sconv_static_kv(d_K, lw.k_sconv_w, slot_k_cs, d_K_conv,
                                       d_V, lw.v_sconv_w, slot_v_cs, d_V_conv,
                                       T, kv_dim, stream, k_snap, v_snap);
            } else {
                int dyn_dim = cfg.num_key_value_heads * 4;
                linear_bf16(k_in, lw.k_sconv_proj, d_dyn_w, T, dyn_dim, D);
                launch_sconv_dynamic(d_K, lw.k_sconv_w, d_dyn_w, slot_k_cs, d_K_conv,
                                     T, cfg.num_key_value_heads, cfg.head_dim, stream, k_snap);
                linear_bf16(v_in, lw.v_sconv_proj, d_dyn_w, T, dyn_dim, D);
                launch_sconv_dynamic(d_V, lw.v_sconv_w, d_dyn_w, slot_v_cs, d_V_conv,
                                     T, cfg.num_key_value_heads, cfg.head_dim, stream, v_snap);
            }

            launch_attn_prep(
                d_Q, d_K_conv, d_V_conv, d_R,
                lw.q_clip_scale, lw.rel_clip_scale,
                slot_k_cache, slot_v_cache,
                start_pos, nullptr, T, vc.cap, lw.is_local,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt);

            {
                float alpha = 1.0f, beta = 0.0f;
                CHECK_HIPBLAS(hipblasGemmEx(
                    hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                    cfg.rel_extent, T * cfg.num_attention_heads, cfg.d_rel,
                    &alpha,
                    lw.rel_proj, HIP_R_16BF, cfg.rel_extent,
                    d_R, HIP_R_16BF, cfg.d_rel,
                    &beta,
                    d_rel_logits, HIP_R_16BF, cfg.rel_extent,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            }

            launch_attention(
                d_Q, slot_k_cache, slot_v_cache, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                nullptr, start_pos, nullptr, T, vc.cap, lw.is_local, cfg.sliding_window_size,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt);
            mark_end(prof_attn_sconv_ms);

            mark_start();
            linear_bf16(d_attn_raw, lw.wo, d_attn_proj, T, D, q_dim);
            mark_end(prof_dense_proj_ms);

            mark_start();
            launch_sconv_static(d_attn_proj, lw.attn_sconv_w, slot_attn_cs, d_attn_out, T, D, stream, attn_snap);
            mark_end(prof_attn_sconv_ms);

            mark_start();
            bool first = (i % cfg.n_layers_per_attn_res_block == 0);
            int mlp_n_stack = num_blocks + (first ? 1 : 0);
            const __hip_bfloat16* mlp_last = first ? d_attn_out : partial;
            const __hip_bfloat16* mlp_add = first ? nullptr : d_attn_out;

            if (looped) {
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride,
                    mlp_last, mlp_add, mlp_queries[i], 1, nullptr,
                    nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream);
                run_controller(lw, 3, d_fp32_mix, d_messages + (int64_t)3 * T * D, lw.mlp_norm, d_mlp_in, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
            } else {
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride,
                    mlp_last, mlp_add, mlp_queries[i], 1, lw.mlp_norm,
                    d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);
            }
            mark_end(prof_attn_res_ctrl_ms);

            mark_start();
            launch_moe_router(
                d_mlp_in, lw.gate_weight, lw.gate_bias,
                d_router_logits, d_topk_ids, d_topk_weights,
                T, D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
            mark_end(prof_router_ms);

            mark_start();
            if (T >= moe_group_thresh) {
                run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, T, cfg);
            } else if (lw.is_mxfp8) {
                launch_moe_mxfp8(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                    d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            } else {
                launch_moe_nvfp4(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                    lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                    d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            }
            mark_end(prof_moe_ms);

            mark_start();
            if (first) {
                num_blocks += 1;
                __hip_bfloat16* new_part = d_stack + (int64_t)num_blocks * stack_stride;
                launch_sconv_static(d_mlp_raw, lw.mlp_sconv_w, slot_mlp_cs, new_part, T, D, stream, mlp_snap, d_attn_out, nullptr);
            } else {
                launch_sconv_static(d_mlp_raw, lw.mlp_sconv_w, slot_mlp_cs, partial, T, D, stream, mlp_snap, partial, d_attn_out);
            }
            mark_end(prof_attn_sconv_ms);
        }

        mark_start();
        __hip_bfloat16* final_part = d_stack + (int64_t)num_blocks * stack_stride;
        launch_attn_res(
            d_stack, num_blocks, stack_stride,
            final_part, nullptr, output_query, 1, final_norm_w,
            d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);

        if (dspark.loaded) {
            CHECK_HIP(hipMemcpyAsync(
                d_aux_states + (int64_t)3 * stack_stride, d_mlp_in,
                (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
        }

        if (compute_all_logits) {
            linear_bf16_to_fp32(d_mlp_in, unembed_w, d_logits, T, cfg.unpadded_vocab_size, D);
        } else {
            const __hip_bfloat16* last_h = d_mlp_in + (int64_t)(T - 1) * D;
            linear_bf16_to_fp32(last_h, unembed_w, d_logits, 1, cfg.unpadded_vocab_size, D);
        }
        mark_end(prof_lm_head_ms);

        if (profile_stages) {
            prof_steps += 1;
            (void)hipEventDestroy(ev0);
            (void)hipEventDestroy(ev1);
        }
    }

    void forward_batched(
        const InklingConfig& cfg, int max_batch_tokens, int max_blocks_per_seq,
        int moe_group_thresh,
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, bool save_snaps)
    {
        int T = B * L;
        if (T > max_batch_tokens) throw std::runtime_error("Batched T exceeds max_batch_tokens");
        CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        CHECK_HIP(hipMemcpyAsync(d_slot_ids, h_slots, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        CHECK_HIP(hipMemcpyAsync(d_positions, h_positions, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream));

        int D = cfg.hidden_size;
        int stack_stride = max_batch_tokens * D;
        int q_dim = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        int r_dim = cfg.num_attention_heads * cfg.d_rel;
        int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;

        launch_embed_norm(d_tokens, embed_w, embed_norm_w, d_stack, T, D, cfg.rms_norm_eps, stream);

        int num_blocks = 0;
        int prelude_blocks = 0;
        bool have_prelude_dest = false;

        for (size_t v = 0; v < visits.size(); ++v) {
            int i = visits[v].first;
            int pass_idx = visits[v].second;
            bool looped = (pass_idx > 0);
            const auto& lw = layers[i];
            auto& vc = caches[v];

            if (i == cfg.loop_core_start && !looped) {
                prelude_blocks = num_blocks;
                CHECK_HIP(hipMemcpyAsync(
                    d_prelude_part, d_stack + (int64_t)num_blocks * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                have_prelude_dest = false;
            } else if (i == cfg.loop_core_start && looped) {
                CHECK_HIP(hipMemcpyAsync(
                    d_bank, d_stack + (int64_t)(prelude_blocks + 1) * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(
                    d_bank + stack_stride, d_stack + (int64_t)(prelude_blocks + 2) * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                num_blocks = prelude_blocks;
                CHECK_HIP(hipMemcpyAsync(
                    d_stack + (int64_t)num_blocks * stack_stride, d_prelude_part,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                if (!have_prelude_dest) {
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride, d_prelude_part, nullptr,
                        attn_queries[i - 1], 1, nullptr, nullptr, d_prelude_dest,
                        T, D, cfg.rms_norm_eps, stream);
                    have_prelude_dest = true;
                }
            }

            __hip_bfloat16* partial = d_stack + (int64_t)num_blocks * stack_stride;

            if (dspark.loaded) {
                int aux_slot = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
                if (aux_slot >= 0) {
                    CHECK_HIP(hipMemcpyAsync(
                        d_aux_states + (int64_t)aux_slot * stack_stride, partial,
                        (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                }
            }

            const __hip_bfloat16* q_in = nullptr;
            const __hip_bfloat16* k_in = nullptr;
            const __hip_bfloat16* v_in = nullptr;
            if (looped) {
                const float* mq = message_queries + (int64_t)(i - cfg.loop_core_start) * 4 * D;
                const __hip_bfloat16* nw_q = lw.attn_norm;
                const __hip_bfloat16* nw_k = lw.is_local ? lw.attn_norm : (lw.attn_norm + D);
                const __hip_bfloat16* nw_v = lw.is_local ? lw.attn_norm : (lw.attn_norm + 2 * D);
                launch_attn_res(
                    d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                    mq, 4, nullptr, nullptr, d_messages, T, D, cfg.rms_norm_eps, stream);
                const float* dest_q = nullptr;
                const float* dest_k = nullptr;
                const float* dest_v = nullptr;
                if (i == cfg.loop_core_start) {
                    dest_q = dest_k = dest_v = d_prelude_dest;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride, partial, nullptr,
                        attn_queries[i - 1], nq, nullptr, nullptr, d_fp32_mix,
                        T, D, cfg.rms_norm_eps, stream);
                    dest_q = d_fp32_mix;
                    dest_k = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)T * D);
                    dest_v = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)2 * T * D);
                }
                run_controller(lw, 0, dest_q, d_messages + (int64_t)0 * T * D, nw_q, d_attn_in + (int64_t)0 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                run_controller(lw, 1, dest_k, d_messages + (int64_t)1 * T * D, nw_k, d_attn_in + (int64_t)1 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                run_controller(lw, 2, dest_v, d_messages + (int64_t)2 * T * D, nw_v, d_attn_in + (int64_t)2 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                q_in = d_attn_in + (int64_t)0 * T * D;
                k_in = d_attn_in + (int64_t)1 * T * D;
                v_in = d_attn_in + (int64_t)2 * T * D;
            } else if (i == 0) {
                launch_rmsnorm(partial, lw.attn_norm, d_attn_in, T, D, cfg.rms_norm_eps, stream);
                q_in = k_in = v_in = d_attn_in;
            } else {
                int nq = lw.is_local ? 1 : 3;
                launch_attn_res(
                    d_stack, num_blocks, stack_stride, partial, nullptr,
                    attn_queries[i - 1], nq, lw.attn_norm, d_attn_in, nullptr,
                    T, D, cfg.rms_norm_eps, stream);
                q_in = d_attn_in;
                k_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)T * D);
                v_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)2 * T * D);
            }

            linear_bf16(q_in, lw.w_qrgs, d_qrgs, T, qrgs_dim, D);
            launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
            if (k_in == v_in) {
                linear_bf16(k_in, lw.w_kv, d_kv_out, T, 2 * kv_dim, D);
                launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
            } else {
                linear_bf16(k_in, lw.wk, d_K, T, kv_dim, D);
                linear_bf16(v_in, lw.wv, d_V, T, kv_dim, D);
            }

            if (lw.is_local) {
                launch_sconv_static_batch_verify(
                    d_K, lw.k_sconv_w, vc.k_conv_state, save_snaps ? vc.k_conv_snap : nullptr,
                    d_slot_ids, d_K_conv, B, L, kv_dim, stream);
                launch_sconv_static_batch_verify(
                    d_V, lw.v_sconv_w, vc.v_conv_state, save_snaps ? vc.v_conv_snap : nullptr,
                    d_slot_ids, d_V_conv, B, L, kv_dim, stream);
            } else {
                int dyn_dim = cfg.num_key_value_heads * 4;
                linear_bf16(k_in, lw.k_sconv_proj, d_dyn_w, T, dyn_dim, D);
                launch_sconv_dynamic_batch_verify(
                    d_K, lw.k_sconv_w, d_dyn_w, vc.k_conv_state, save_snaps ? vc.k_conv_snap : nullptr,
                    d_slot_ids, d_K_conv, B, L, cfg.num_key_value_heads, cfg.head_dim, stream);
                linear_bf16(v_in, lw.v_sconv_proj, d_dyn_w, T, dyn_dim, D);
                launch_sconv_dynamic_batch_verify(
                    d_V, lw.v_sconv_w, d_dyn_w, vc.v_conv_state, save_snaps ? vc.v_conv_snap : nullptr,
                    d_slot_ids, d_V_conv, B, L, cfg.num_key_value_heads, cfg.head_dim, stream);
            }

            launch_attn_prep_batched(
                d_Q, d_K_conv, d_V_conv, d_R,
                lw.q_clip_scale, lw.rel_clip_scale,
                vc.k_cache, vc.v_cache, d_slot_ids, d_positions,
                B, L, vc.cap, lw.is_local,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                d_block_tables, max_blocks_per_seq);

            {
                float alpha = 1.0f, beta = 0.0f;
                CHECK_HIPBLAS(hipblasGemmEx(
                    hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                    cfg.rel_extent, T * cfg.num_attention_heads, cfg.d_rel,
                    &alpha,
                    lw.rel_proj, HIP_R_16BF, cfg.rel_extent,
                    d_R, HIP_R_16BF, cfg.d_rel,
                    &beta,
                    d_rel_logits, HIP_R_16BF, cfg.rel_extent,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            }

            launch_attention_batched(
                d_Q, vc.k_cache, vc.v_cache, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                d_slot_ids, d_positions, B, L, vc.cap, lw.is_local, cfg.sliding_window_size,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                d_block_tables, max_blocks_per_seq);

            linear_bf16(d_attn_raw, lw.wo, d_attn_proj, T, D, q_dim);
            launch_sconv_static_batch_verify(
                d_attn_proj, lw.attn_sconv_w, vc.attn_conv_state, save_snaps ? vc.attn_conv_snap : nullptr,
                d_slot_ids, d_attn_out, B, L, D, stream);

            bool first = (i % cfg.n_layers_per_attn_res_block == 0);
            int mlp_n_stack = num_blocks + (first ? 1 : 0);
            const __hip_bfloat16* mlp_last = first ? d_attn_out : partial;
            const __hip_bfloat16* mlp_add = first ? nullptr : d_attn_out;
            if (looped) {
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                    mlp_queries[i], 1, nullptr, nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream);
                run_controller(lw, 3, d_fp32_mix, d_messages + (int64_t)3 * T * D, lw.mlp_norm, d_mlp_in, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
            } else {
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                    mlp_queries[i], 1, lw.mlp_norm, d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);
            }

            launch_moe_router(
                d_mlp_in, lw.gate_weight, lw.gate_bias,
                d_router_logits, d_topk_ids, d_topk_weights,
                T, D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);

            if (T >= moe_group_thresh) {
                run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, T, cfg);
            } else if (lw.is_mxfp8) {
                launch_moe_mxfp8(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                    d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            } else {
                launch_moe_nvfp4(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                    lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                    d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            }

            launch_sconv_static_batch_verify(
                d_mlp_raw, lw.mlp_sconv_w, vc.mlp_conv_state, save_snaps ? vc.mlp_conv_snap : nullptr,
                d_slot_ids, d_mlp_out, B, L, D, stream);
            if (first) {
                num_blocks += 1;
                __hip_bfloat16* new_part = d_stack + (int64_t)num_blocks * stack_stride;
                launch_add_bf16(d_attn_out, d_mlp_out, new_part, T * D, stream);
            } else {
                launch_add_bf16(partial, d_attn_out, d_attn_proj, T * D, stream);
                launch_add_bf16(d_attn_proj, d_mlp_out, partial, T * D, stream);
            }
        }

        __hip_bfloat16* final_part = d_stack + (int64_t)num_blocks * stack_stride;
        launch_attn_res(
            d_stack, num_blocks, stack_stride, final_part, nullptr,
            output_query, 1, final_norm_w, d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);

        if (dspark.loaded) {
            CHECK_HIP(hipMemcpyAsync(
                d_aux_states + (int64_t)3 * stack_stride, d_mlp_in,
                (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
        }

        linear_bf16_to_fp32(d_mlp_in, unembed_w, d_logits, T, cfg.unpadded_vocab_size, D);
    }
};

Inkling2Model::Inkling2Model() : impl_(std::make_unique<Impl>()) {}
Inkling2Model::~Inkling2Model() = default;

void Inkling2Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    max_seq_len = max_seq;
    max_slots = clamp_max_slots(n_slots);
    max_batch_tokens = std::max(max_chunk, max_slots * 8);

    cfg = InklingConfig::load(model_dir + "/config.json");
    st.open_dir(model_dir);

    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    fprintf(stderr, "[warpgrid-rocm] Device: %s (%s, warpSize=%d, HBM=%.1f GiB)\n",
            prop.name, prop.gcnArchName, prop.warpSize,
            (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    CHECK_HIP(hipStreamCreate(&impl_->stream));
    CHECK_HIPBLAS(hipblasCreate(&impl_->hipblas));
    CHECK_HIPBLAS(hipblasSetStream(impl_->hipblas, impl_->stream));

    std::vector<uint8_t> scratch;
    scratch.reserve(256 * 1024 * 1024);

    int D = cfg.hidden_size;
    int q_dim = cfg.num_attention_heads * cfg.head_dim;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int r_dim = cfg.num_attention_heads * cfg.d_rel;
    int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;

    impl_->embed_w = (__hip_bfloat16*)st.load_to_gpu("model.llm.embed.weight", scratch);
    impl_->embed_norm_w = (__hip_bfloat16*)st.load_to_gpu("model.llm.embed_norm.weight", scratch);
    impl_->final_norm_w = (__hip_bfloat16*)st.load_to_gpu("model.llm.norm.weight", scratch);
    impl_->unembed_w = (__hip_bfloat16*)st.load_to_gpu("model.llm.unembed.weight", scratch);

    float inv_sqrt_d = 1.0f / std::sqrt((float)D);
    auto load_scaled_query = [&](const std::string& name) -> float* {
        std::vector<uint8_t> raw;
        st.load_to_host(name, raw);
        size_t n = raw.size() / sizeof(float);
        float* fp = reinterpret_cast<float*>(raw.data());
        for (size_t i = 0; i < n; ++i) fp[i] *= inv_sqrt_d;
        float* d_p = (float*)impl_->alloc_gpu(raw.size());
        CHECK_HIP(hipMemcpy(d_p, raw.data(), raw.size(), hipMemcpyHostToDevice));
        return d_p;
    };

    impl_->attn_queries.resize(cfg.num_hidden_layers - 1);
    for (int i = 0; i < cfg.num_hidden_layers - 1; ++i) {
        impl_->attn_queries[i] = load_scaled_query("model.llm.attn_res.attn_queries." + std::to_string(i));
    }
    impl_->mlp_queries.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        impl_->mlp_queries[i] = load_scaled_query("model.llm.attn_res.mlp_queries." + std::to_string(i));
    }
    impl_->output_query = load_scaled_query("model.llm.attn_res.output_query");

    {
        int n_core = cfg.loop_core_end - cfg.loop_core_start;
        std::vector<uint8_t> q_raw, kv_raw;
        st.load_to_host("model.llm.middle_cycle_cross_pass_queries", q_raw);
        st.load_to_host("model.llm.middle_cycle_cross_pass_kv_queries", kv_raw);
        const float* q_f = reinterpret_cast<const float*>(q_raw.data());
        const float* kv_f = reinterpret_cast<const float*>(kv_raw.data());
        std::vector<float> stacked((size_t)n_core * 4 * D);
        for (int c = 0; c < n_core; ++c) {
            const float* q_attn = q_f + (c * 2 + 0) * D;
            const float* q_mlp = q_f + (c * 2 + 1) * D;
            const float* q_k = kv_f + (c * 2 + 0) * D;
            const float* q_v = kv_f + (c * 2 + 1) * D;
            float* dst = stacked.data() + (size_t)c * 4 * D;
            for (int d = 0; d < D; ++d) {
                dst[0 * D + d] = q_attn[d] * inv_sqrt_d;
                dst[1 * D + d] = q_k[d] * inv_sqrt_d;
                dst[2 * D + d] = q_v[d] * inv_sqrt_d;
                dst[3 * D + d] = q_mlp[d] * inv_sqrt_d;
            }
        }
        impl_->message_queries = (float*)impl_->alloc_gpu(stacked.size() * sizeof(float));
        CHECK_HIP(hipMemcpy(impl_->message_queries, stacked.data(), stacked.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    impl_->layers.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        auto& lw = impl_->layers[i];
        std::string p = "model.llm.layers." + std::to_string(i) + ".";
        lw.is_local = cfg.is_local(i);
        lw.is_loop_core = cfg.is_loop_core(i);

        if (lw.is_local) {
            lw.attn_norm = (__hip_bfloat16*)st.load_to_gpu(p + "attn_norm.weight", scratch);
        } else {
            lw.attn_norm = (__hip_bfloat16*)impl_->alloc_gpu(3 * D * sizeof(__hip_bfloat16));
            const char* nnames[3] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
            for (int j = 0; j < 3; ++j) {
                std::vector<uint8_t> raw;
                st.load_to_host(p + nnames[j], raw);
                CHECK_HIP(hipMemcpy(lw.attn_norm + j * D, raw.data(), raw.size(), hipMemcpyHostToDevice));
            }
        }
        lw.mlp_norm = (__hip_bfloat16*)st.load_to_gpu(p + "mlp_norm.weight", scratch);

        lw.w_qrgs = (__hip_bfloat16*)impl_->alloc_gpu((size_t)qrgs_dim * D * sizeof(__hip_bfloat16));
        lw.wq = lw.w_qrgs;
        lw.wr = lw.w_qrgs + (int64_t)q_dim * D;
        lw.gate_attn = lw.w_qrgs + (int64_t)(q_dim + r_dim) * D;
        lw.sink_proj = lw.w_qrgs + (int64_t)(2 * q_dim + r_dim) * D;
        auto copy_tensor = [&](const std::string& name, __hip_bfloat16* dst) {
            std::vector<uint8_t> raw;
            st.load_to_host(name, raw);
            CHECK_HIP(hipMemcpy(dst, raw.data(), raw.size(), hipMemcpyHostToDevice));
        };
        copy_tensor(p + "attn.wq_du.weight", lw.wq);
        copy_tensor(p + "attn.wr_du.weight", lw.wr);
        copy_tensor(p + "attn.gate_attn.weight", lw.gate_attn);
        copy_tensor(p + "attn.attn_sink_proj.weight", lw.sink_proj);

        lw.w_kv = (__hip_bfloat16*)impl_->alloc_gpu((size_t)2 * kv_dim * D * sizeof(__hip_bfloat16));
        lw.wk = lw.w_kv;
        lw.wv = lw.w_kv + (int64_t)kv_dim * D;
        copy_tensor(p + "attn.wk_dv.weight", lw.wk);
        copy_tensor(p + "attn.wv_dv.weight", lw.wv);

        lw.wo = (__hip_bfloat16*)st.load_to_gpu(p + "attn.wo_ud.weight", scratch);
        lw.q_clip_scale = (__hip_bfloat16*)st.load_to_gpu(p + "attn.q_l2_clip.scale", scratch);
        lw.rel_clip_scale = (__hip_bfloat16*)st.load_to_gpu(p + "attn.rel_l2_clip.scale", scratch);
        lw.rel_proj = (__hip_bfloat16*)st.load_to_gpu(p + "attn.rel_logits_proj.proj", scratch);

        if (lw.is_local) {
            lw.k_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn.k_sconv.weight", scratch);
            lw.v_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn.v_sconv.weight", scratch);
        } else {
            lw.k_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn.k_sconv.static_w", scratch);
            lw.k_sconv_proj = (__hip_bfloat16*)st.load_to_gpu(p + "attn.k_sconv.weight_proj", scratch);
            lw.v_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn.v_sconv.static_w", scratch);
            lw.v_sconv_proj = (__hip_bfloat16*)st.load_to_gpu(p + "attn.v_sconv.weight_proj", scratch);
        }
        lw.attn_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn_sconv.weight", scratch);
        lw.mlp_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "mlp_sconv.weight", scratch);

        if (lw.is_loop_core) {
            const char* snames[4] = {"attn", "k", "v", "mlp"};
            for (int s = 0; s < 4; ++s) {
                std::string cp = p + "controllers." + snames[s] + ".";
                lw.ctrl_down[s] = (__hip_bfloat16*)st.load_to_gpu(cp + "down_weight", scratch);
                lw.ctrl_gain[s] = (__hip_bfloat16*)st.load_to_gpu(cp + "gain_weight", scratch);
                lw.ctrl_forget[s] = (__hip_bfloat16*)st.load_to_gpu(cp + "forget_weight", scratch);
            }
        }

        lw.gate_weight = (__hip_bfloat16*)st.load_to_gpu(p + "mlp.gate.weight", scratch);
        lw.gate_bias = (float*)st.load_to_gpu(p + "mlp.gate.bias", scratch);
        lw.is_mxfp8 = (st.info(p + "mlp.experts.w13_weight").dtype == "F8_E4M3");
        lw.w13_weight = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w13_weight", scratch);
        lw.w13_scale = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w13_weight_scale", scratch);
        lw.w2_weight = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w2_weight", scratch);
        lw.w2_scale = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w2_weight_scale", scratch);
        if (!lw.is_mxfp8) {
            lw.w13_amax = (float*)st.load_to_gpu(p + "mlp.experts.w13_weight_amax", scratch);
            lw.w13_denom = (float*)st.load_to_gpu(p + "mlp.experts.w13_weight_outer_scale_denominator", scratch);
            lw.w2_amax = (float*)st.load_to_gpu(p + "mlp.experts.w2_weight_amax", scratch);
            lw.w2_denom = (float*)st.load_to_gpu(p + "mlp.experts.w2_weight_outer_scale_denominator", scratch);
        }
    }

    impl_->visits.clear();
    for (int i = 0; i < cfg.loop_core_start; ++i) impl_->visits.push_back({i, 0});
    for (int pass = 0; pass < cfg.loop_num_passes; ++pass) {
        for (int i = cfg.loop_core_start; i < cfg.loop_core_end; ++i) impl_->visits.push_back({i, pass});
    }
    for (int i = cfg.loop_core_end; i < cfg.num_hidden_layers; ++i) impl_->visits.push_back({i, 0});

    max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    num_snapshots = std::max(8, max_slots * 2);

    int local_cap = cfg.sliding_window_size + max_batch_tokens;
    int num_global_visits = 0;
    size_t fixed_kv_bytes = 0;
    for (size_t v = 0; v < impl_->visits.size(); ++v) {
        if (impl_->layers[impl_->visits[v].first].is_local) {
            size_t kv_elem = local_kv_fp8 ? 1 : sizeof(__hip_bfloat16);
            size_t sc_bytes = local_kv_fp8 ? ((size_t)(max_slots + num_snapshots) * local_cap * cfg.num_key_value_heads * sizeof(float) * 2) : 0;
            fixed_kv_bytes += (size_t)(max_slots + num_snapshots) * local_cap * kv_dim * kv_elem * 2 + sc_bytes;
        } else {
            ++num_global_visits;
        }
    }
    size_t free_mem = 0, total_mem = 0;
    CHECK_HIP(hipMemGetInfo(&free_mem, &total_mem));
    num_kv_blocks = compute_paged_kv_blocks(
        max_slots, max_seq_len, num_global_visits,
        cfg.num_key_value_heads, cfg.head_dim,
        kv_budget_gb, fixed_kv_bytes, free_mem);
    if (num_kv_blocks < max_blocks_per_seq) num_kv_blocks = max_blocks_per_seq;

    impl_->d_block_tables = (int32_t*)impl_->alloc_gpu((size_t)max_slots * max_blocks_per_seq * sizeof(int32_t));
    {
        std::vector<int32_t> init_bt((size_t)max_slots * max_blocks_per_seq);
        for (int s = 0; s < max_slots; ++s) {
            for (int b = 0; b < max_blocks_per_seq; ++b) {
                init_bt[(size_t)s * max_blocks_per_seq + b] = (s * max_blocks_per_seq + b) % num_kv_blocks;
            }
        }
        CHECK_HIP(hipMemcpy(impl_->d_block_tables, init_bt.data(), init_bt.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    }

    impl_->caches.resize(impl_->visits.size());
    int global_total_tokens = num_kv_blocks * kKvBlockSize;
    for (size_t v = 0; v < impl_->visits.size(); ++v) {
        auto& vc = impl_->caches[v];
        vc.is_local = impl_->layers[impl_->visits[v].first].is_local;
        if (vc.is_local) {
            vc.cap = local_cap;
            if (local_kv_fp8) {
                size_t kv_bytes = (size_t)max_slots * vc.cap * kv_dim;
                size_t sc_bytes = (size_t)max_slots * vc.cap * cfg.num_key_value_heads * sizeof(float);
                vc.k_cache_fp8 = (uint8_t*)impl_->alloc_gpu(kv_bytes);
                vc.v_cache_fp8 = (uint8_t*)impl_->alloc_gpu(kv_bytes);
                vc.k_scale_fp8 = (float*)impl_->alloc_gpu(sc_bytes);
                vc.v_scale_fp8 = (float*)impl_->alloc_gpu(sc_bytes);
                vc.k_snap_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)num_snapshots * vc.cap * kv_dim);
                vc.v_snap_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)num_snapshots * vc.cap * kv_dim);
                vc.k_scale_snap = (float*)impl_->alloc_gpu((size_t)num_snapshots * vc.cap * cfg.num_key_value_heads * sizeof(float));
                vc.v_scale_snap = (float*)impl_->alloc_gpu((size_t)num_snapshots * vc.cap * cfg.num_key_value_heads * sizeof(float));
            } else {
                size_t kv_bytes = (size_t)max_slots * vc.cap * kv_dim * sizeof(__hip_bfloat16);
                vc.k_cache = (__hip_bfloat16*)impl_->alloc_gpu(kv_bytes);
                vc.v_cache = (__hip_bfloat16*)impl_->alloc_gpu(kv_bytes);
                vc.k_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)num_snapshots * vc.cap * kv_dim * sizeof(__hip_bfloat16));
                vc.v_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)num_snapshots * vc.cap * kv_dim * sizeof(__hip_bfloat16));
            }
        } else {
            vc.cap = max_seq_len;
            size_t kv_bytes = (size_t)global_total_tokens * kv_dim;
            size_t sc_bytes = (size_t)global_total_tokens * cfg.num_key_value_heads * sizeof(float);
            vc.k_cache_fp8 = (uint8_t*)impl_->alloc_gpu(kv_bytes);
            vc.v_cache_fp8 = (uint8_t*)impl_->alloc_gpu(kv_bytes);
            vc.k_scale_fp8 = (float*)impl_->alloc_gpu(sc_bytes);
            vc.v_scale_fp8 = (float*)impl_->alloc_gpu(sc_bytes);
        }

        vc.k_conv_state = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.v_conv_state = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.attn_conv_state = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 3 * D * sizeof(__hip_bfloat16));
        vc.mlp_conv_state = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 3 * D * sizeof(__hip_bfloat16));

        vc.k_conv_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 8 * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.v_conv_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 8 * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.attn_conv_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 8 * 3 * D * sizeof(__hip_bfloat16));
        vc.mlp_conv_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 8 * 3 * D * sizeof(__hip_bfloat16));

        vc.k_cs_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)num_snapshots * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.v_cs_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)num_snapshots * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.attn_cs_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)num_snapshots * 3 * D * sizeof(__hip_bfloat16));
        vc.mlp_cs_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)num_snapshots * 3 * D * sizeof(__hip_bfloat16));
    }

    int max_T = max_batch_tokens;
    int max_stack = 8;
    impl_->d_tokens = (int32_t*)impl_->alloc_gpu((size_t)max_T * sizeof(int32_t));
    impl_->d_slot_ids = (int32_t*)impl_->alloc_gpu((size_t)max_slots * sizeof(int32_t));
    impl_->d_positions = (int32_t*)impl_->alloc_gpu((size_t)max_slots * sizeof(int32_t));
    impl_->d_out_tokens = (int32_t*)impl_->alloc_gpu((size_t)max_T * sizeof(int32_t));

    impl_->d_stack = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_stack * max_T * D * sizeof(__hip_bfloat16));
    impl_->d_prelude_part = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_bank = (__hip_bfloat16*)impl_->alloc_gpu((size_t)2 * max_T * D * sizeof(__hip_bfloat16));
    impl_->d_prelude_dest = (float*)impl_->alloc_gpu((size_t)max_T * D * sizeof(float));
    impl_->d_messages = (float*)impl_->alloc_gpu((size_t)4 * max_T * D * sizeof(float));
    impl_->d_fp32_mix = (float*)impl_->alloc_gpu((size_t)3 * max_T * D * sizeof(float));
    impl_->d_pair_buf = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * 2 * D * sizeof(__hip_bfloat16));
    impl_->d_ctrl_h = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * cfg.loop_gate_rank * sizeof(__hip_bfloat16));
    impl_->d_ctrl_tmp = (float*)impl_->alloc_gpu((size_t)max_T * D * sizeof(float));

    impl_->d_attn_in = (__hip_bfloat16*)impl_->alloc_gpu((size_t)3 * max_T * D * sizeof(__hip_bfloat16));
    impl_->d_qrgs = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * qrgs_dim * sizeof(__hip_bfloat16));
    impl_->d_kv_out = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * 2 * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_Q = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * q_dim * sizeof(__hip_bfloat16));
    impl_->d_K = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_V = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_R = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * r_dim * sizeof(__hip_bfloat16));
    impl_->d_gate = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * q_dim * sizeof(__hip_bfloat16));
    impl_->d_sinks = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * cfg.num_attention_heads * sizeof(__hip_bfloat16));
    impl_->d_K_conv = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_V_conv = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_dyn_w = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * cfg.num_key_value_heads * 4 * sizeof(__hip_bfloat16));
    impl_->d_rel_logits = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * cfg.num_attention_heads * cfg.rel_extent * sizeof(__hip_bfloat16));
    impl_->d_attn_raw = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * q_dim * sizeof(__hip_bfloat16));
    impl_->d_attn_proj = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_attn_out = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));

    impl_->d_mlp_in = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_router_logits = (float*)impl_->alloc_gpu((size_t)max_T * cfg.n_routed_experts * sizeof(float));
    impl_->d_topk_ids = (int32_t*)impl_->alloc_gpu((size_t)max_T * cfg.num_experts_per_tok * sizeof(int32_t));
    impl_->d_topk_weights = (float*)impl_->alloc_gpu((size_t)max_T * cfg.num_experts_per_tok * sizeof(float));
    impl_->d_moe_act = (float*)impl_->alloc_gpu((size_t)max_T * cfg.num_experts_per_tok * cfg.intermediate_size * sizeof(float));
    impl_->d_mlp_raw = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_mlp_out = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));

    impl_->d_moe_w13_bf16 = (__hip_bfloat16*)impl_->alloc_gpu((size_t)2 * cfg.intermediate_size * D * sizeof(__hip_bfloat16));
    impl_->d_moe_w2_bf16 = (__hip_bfloat16*)impl_->alloc_gpu((size_t)D * cfg.intermediate_size * sizeof(__hip_bfloat16));
    impl_->d_moe_x_gather = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_moe_gu = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * 2 * cfg.intermediate_size * sizeof(__hip_bfloat16));
    impl_->d_moe_act_bf16 = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * cfg.intermediate_size * sizeof(__hip_bfloat16));
    impl_->d_moe_y_exp = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_moe_out_fp32 = (float*)impl_->alloc_gpu((size_t)max_T * D * sizeof(float));
    impl_->d_moe_idx = (int32_t*)impl_->alloc_gpu((size_t)max_T * sizeof(int32_t));
    impl_->d_moe_gammas = (float*)impl_->alloc_gpu((size_t)max_T * sizeof(float));

    impl_->d_aux_states = (__hip_bfloat16*)impl_->alloc_gpu((size_t)4 * max_T * D * sizeof(__hip_bfloat16));
    int max_logits_rows = std::max(max_slots * 8, 64);
    impl_->d_logits = (float*)impl_->alloc_gpu((size_t)max_logits_rows * cfg.unpadded_vocab_size * sizeof(float));
    impl_->d_sampled_summaries = (SampledRowSummary*)impl_->alloc_gpu((size_t)kSampledVerifyMaxRows * sizeof(SampledRowSummary));
    impl_->d_sampled_cands = (SampledCand*)impl_->alloc_gpu((size_t)kSampledVerifyMaxRows * kSampledVerifyMaxCand * sizeof(SampledCand));
    impl_->d_dry_entries = (SparseDryEntry*)impl_->alloc_gpu((size_t)kMaxGpuDryTotal * sizeof(SparseDryEntry));
    impl_->d_dry_offsets = (int32_t*)impl_->alloc_gpu((size_t)(kSampledVerifyMaxRows + 1) * sizeof(int32_t));

    if (!dflash2_dir.empty()) {
        int df2_slots = std::min(max_slots, kMaxDFlash2Slots);
        impl_->dspark.load_dflash2(
            dflash2_dir, impl_->embed_w, impl_->embed_norm_w, impl_->unembed_w,
            impl_->hipblas, impl_->stream, max_T, draft_vocab_file, df2_slots);
        impl_->dspark.alloc_df2_snapshots(num_snapshots);
    } else if (draft_k > 0) {
        throw std::runtime_error("--draft-k without --dflash2 is not supported on the ROCm backend; pass --dflash2 <dir>");
    }

    for (int s = 0; s < max_slots; ++s) reset_cache(s);
    CHECK_HIP(hipStreamSynchronize(impl_->stream));

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid-rocm] Loaded Inkling-2-Mini (%zu visits, max_seq=%d, slots=%d) in %.2f s\n",
            impl_->visits.size(), max_seq_len, max_slots, elapsed);
}

void Inkling2Model::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    int D = cfg.hidden_size;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (auto& vc : impl_->caches) {
        CHECK_HIP(hipMemsetAsync(vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim, 0, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), impl_->stream));
        CHECK_HIP(hipMemsetAsync(vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim, 0, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), impl_->stream));
        CHECK_HIP(hipMemsetAsync(vc.attn_conv_state + (int64_t)slot_id * 3 * D, 0, (size_t)3 * D * sizeof(__hip_bfloat16), impl_->stream));
        CHECK_HIP(hipMemsetAsync(vc.mlp_conv_state + (int64_t)slot_id * 3 * D, 0, (size_t)3 * D * sizeof(__hip_bfloat16), impl_->stream));
    }
}

void Inkling2Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;
    int D = cfg.hidden_size;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (auto& vc : impl_->caches) {
        CHECK_HIP(hipMemcpyAsync(vc.k_cs_snap + (int64_t)snap_id * 3 * kv_dim, vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.v_cs_snap + (int64_t)snap_id * 3 * kv_dim, vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.attn_cs_snap + (int64_t)snap_id * 3 * D, vc.attn_conv_state + (int64_t)slot_id * 3 * D, (size_t)3 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.mlp_cs_snap + (int64_t)snap_id * 3 * D, vc.mlp_conv_state + (int64_t)slot_id * 3 * D, (size_t)3 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        if (vc.is_local) {
            if (vc.k_cache_fp8) {
                size_t kv_b = (size_t)vc.cap * kv_dim;
                size_t sc_b = (size_t)vc.cap * cfg.num_key_value_heads * sizeof(float);
                CHECK_HIP(hipMemcpyAsync(vc.k_snap_fp8 + (int64_t)snap_id * vc.cap * kv_dim, vc.k_cache_fp8 + (int64_t)slot_id * vc.cap * kv_dim, kv_b, hipMemcpyDeviceToDevice, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_snap_fp8 + (int64_t)snap_id * vc.cap * kv_dim, vc.v_cache_fp8 + (int64_t)slot_id * vc.cap * kv_dim, kv_b, hipMemcpyDeviceToDevice, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.k_scale_snap + (int64_t)snap_id * vc.cap * cfg.num_key_value_heads, vc.k_scale_fp8 + (int64_t)slot_id * vc.cap * cfg.num_key_value_heads, sc_b, hipMemcpyDeviceToDevice, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_scale_snap + (int64_t)snap_id * vc.cap * cfg.num_key_value_heads, vc.v_scale_fp8 + (int64_t)slot_id * vc.cap * cfg.num_key_value_heads, sc_b, hipMemcpyDeviceToDevice, impl_->stream));
            } else {
                size_t kv_b = (size_t)vc.cap * kv_dim * sizeof(__hip_bfloat16);
                CHECK_HIP(hipMemcpyAsync(vc.k_snap + (int64_t)snap_id * vc.cap * kv_dim, vc.k_cache + (int64_t)slot_id * vc.cap * kv_dim, kv_b, hipMemcpyDeviceToDevice, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_snap + (int64_t)snap_id * vc.cap * kv_dim, vc.v_cache + (int64_t)slot_id * vc.cap * kv_dim, kv_b, hipMemcpyDeviceToDevice, impl_->stream));
            }
        }
    }
    impl_->dspark.save_df2_snapshot(slot_id, snap_id, impl_->stream);
}

void Inkling2Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;
    int D = cfg.hidden_size;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (auto& vc : impl_->caches) {
        CHECK_HIP(hipMemcpyAsync(vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim, vc.k_cs_snap + (int64_t)snap_id * 3 * kv_dim, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim, vc.v_cs_snap + (int64_t)snap_id * 3 * kv_dim, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.attn_conv_state + (int64_t)slot_id * 3 * D, vc.attn_cs_snap + (int64_t)snap_id * 3 * D, (size_t)3 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.mlp_conv_state + (int64_t)slot_id * 3 * D, vc.mlp_cs_snap + (int64_t)snap_id * 3 * D, (size_t)3 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        if (vc.is_local) {
            if (vc.k_cache_fp8) {
                size_t kv_b = (size_t)vc.cap * kv_dim;
                size_t sc_b = (size_t)vc.cap * cfg.num_key_value_heads * sizeof(float);
                CHECK_HIP(hipMemcpyAsync(vc.k_cache_fp8 + (int64_t)slot_id * vc.cap * kv_dim, vc.k_snap_fp8 + (int64_t)snap_id * vc.cap * kv_dim, kv_b, hipMemcpyDeviceToDevice, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_cache_fp8 + (int64_t)slot_id * vc.cap * kv_dim, vc.v_snap_fp8 + (int64_t)snap_id * vc.cap * kv_dim, kv_b, hipMemcpyDeviceToDevice, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.k_scale_fp8 + (int64_t)slot_id * vc.cap * cfg.num_key_value_heads, vc.k_scale_snap + (int64_t)snap_id * vc.cap * cfg.num_key_value_heads, sc_b, hipMemcpyDeviceToDevice, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_scale_fp8 + (int64_t)slot_id * vc.cap * cfg.num_key_value_heads, vc.v_scale_snap + (int64_t)snap_id * vc.cap * cfg.num_key_value_heads, sc_b, hipMemcpyDeviceToDevice, impl_->stream));
            } else {
                size_t kv_b = (size_t)vc.cap * kv_dim * sizeof(__hip_bfloat16);
                CHECK_HIP(hipMemcpyAsync(vc.k_cache + (int64_t)slot_id * vc.cap * kv_dim, vc.k_snap + (int64_t)snap_id * vc.cap * kv_dim, kv_b, hipMemcpyDeviceToDevice, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_cache + (int64_t)slot_id * vc.cap * kv_dim, vc.v_snap + (int64_t)snap_id * vc.cap * kv_dim, kv_b, hipMemcpyDeviceToDevice, impl_->stream));
            }
        }
    }
    impl_->dspark.restore_df2_snapshot(slot_id, snap_id, impl_->stream);
}

void Inkling2Model::save_prefill_snapshot(int slot_id) { save_boundary_snapshot(slot_id, 0); }
void Inkling2Model::restore_prefill_snapshot(int slot_id) { restore_boundary_snapshot(slot_id, 0); }

void Inkling2Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= max_slots || num_blocks <= 0) return;
    int n = std::min(num_blocks, max_blocks_per_seq);
    CHECK_HIP(hipMemcpyAsync(
        impl_->d_block_tables + (int64_t)slot_id * max_blocks_per_seq,
        blocks, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
}

int32_t Inkling2Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    impl_->save_conv_snaps = false;
    impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, profile_stages, h_tokens, T, start_pos, slot_id, false);
    launch_softcap_argmax(impl_->d_logits, impl_->d_out_tokens, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, impl_->stream);
    int32_t out_tok = 0;
    CHECK_HIP(hipMemcpyAsync(&out_tok, impl_->d_out_tokens, sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
    return out_tok;
}

void Inkling2Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    impl_->save_conv_snaps = false;
    impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, profile_stages, h_tokens, T, start_pos, slot_id, false);
    h_logits.resize(cfg.unpadded_vocab_size);
    CHECK_HIP(hipMemcpyAsync(h_logits.data(), impl_->d_logits, (size_t)cfg.unpadded_vocab_size * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens)
{
    impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, h_tokens, h_slots, h_positions, B, 1, false);
    launch_softcap_inplace(impl_->d_logits, B, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, impl_->stream);
    launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, B, cfg.unpadded_vocab_size, impl_->stream);
    CHECK_HIP(hipMemcpyAsync(h_out_tokens, impl_->d_out_tokens, (size_t)B * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits)
{
    impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, h_tokens, h_slots, h_positions, B, 1, false);
    h_logits.resize((size_t)B * cfg.unpadded_vocab_size);
    CHECK_HIP(hipMemcpyAsync(h_logits.data(), impl_->d_logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_ragged_prefill_greedy(
    const int32_t* h_tokens, const int32_t*, const int32_t* h_tok_pos,
    const int32_t* h_slots, const int32_t* h_offsets,
    int B, int, int32_t* h_out_tokens,
    const float*, const float*, const int*, std::mt19937* const*, const float*)
{
    for (int b = 0; b < B; ++b) {
        int off = h_offsets[b];
        int len = h_offsets[b + 1] - off;
        if (len <= 0) continue;
        h_out_tokens[b] = forward_and_greedy(h_tokens + off, len, h_tok_pos[off], h_slots[b]);
    }
}

void Inkling2Model::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    impl_->save_conv_snaps = true;
    impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, profile_stages, h_tokens, T, start_pos, 0, true);
    impl_->save_conv_snaps = false;
    launch_softcap_inplace(impl_->d_logits, T, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, impl_->stream);
    launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, T, cfg.unpadded_vocab_size, impl_->stream);
    CHECK_HIP(hipMemcpyAsync(h_out_tokens, impl_->d_out_tokens, (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_verify_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits) {
    impl_->save_conv_snaps = true;
    impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, profile_stages, h_tokens, T, start_pos, 0, true);
    impl_->save_conv_snaps = false;
    h_logits.resize((size_t)T * cfg.unpadded_vocab_size);
    CHECK_HIP(hipMemcpyAsync(h_logits.data(), impl_->d_logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

SpecVerifyResult Inkling2Model::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker)
{
    std::vector<float> h_logits;
    forward_verify_logits(h_tokens, T, start_pos, h_logits);
    return speculative_verify_sequence(
        h_logits.data(), T - 1, cfg.unpadded_vocab_size,
        h_tokens + 1, temp, top_p, rng, cfg.final_logit_softcapping,
        draft_dists, think_tracker, top_k, min_p, dry_tracker);
}

void Inkling2Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens)
{
    int T = B * L;
    impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, h_tokens, h_slots, h_positions, B, L, true);
    launch_softcap_inplace(impl_->d_logits, T, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, impl_->stream);
    launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, T, cfg.unpadded_vocab_size, impl_->stream);
    CHECK_HIP(hipMemcpyAsync(h_out_tokens, impl_->d_out_tokens, (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_batch_verify_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, std::vector<float>& h_logits)
{
    int T = B * L;
    impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, h_tokens, h_slots, h_positions, B, L, true);
    h_logits.resize((size_t)T * cfg.unpadded_vocab_size);
    CHECK_HIP(hipMemcpyAsync(h_logits.data(), impl_->d_logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers)
{
    std::vector<float> h_logits;
    forward_batch_verify_logits(h_tokens, h_slots, h_positions, B, L, h_logits);
    size_t V = (size_t)cfg.unpadded_vocab_size;
    for (int b = 0; b < B; ++b) {
        const float* seq_logits = h_logits.data() + (size_t)b * L * V;
        const int32_t* seq_toks = h_tokens + (size_t)b * L;
        int tk = top_ks ? top_ks[b] : 0;
        float mp = min_ps ? min_ps[b] : 0.0f;
        const auto* dd = draft_dists ? draft_dists[b] : nullptr;
        const auto* tt = think_trackers ? think_trackers[b] : nullptr;
        const auto* dt = dry_trackers ? dry_trackers[b] : nullptr;
        h_out_results[b] = speculative_verify_sequence(
            seq_logits, L - 1, cfg.unpadded_vocab_size,
            seq_toks + 1, temps[b], top_ps[b], *rngs[b], cfg.final_logit_softcapping,
            dd, tt, tk, mp, dt);
    }
}

void Inkling2Model::rollback_conv_states(int accepted_len, int slot_id) {
    if (accepted_len <= 0 || accepted_len > 8 || slot_id < 0 || slot_id >= max_slots) return;
    int idx = accepted_len - 1;
    int D = cfg.hidden_size;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (auto& vc : impl_->caches) {
        CHECK_HIP(hipMemcpyAsync(
            vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim,
            vc.k_conv_snap + ((int64_t)slot_id * 8 + idx) * 3 * kv_dim,
            (size_t)3 * kv_dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(
            vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim,
            vc.v_conv_snap + ((int64_t)slot_id * 8 + idx) * 3 * kv_dim,
            (size_t)3 * kv_dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(
            vc.attn_conv_state + (int64_t)slot_id * 3 * D,
            vc.attn_conv_snap + ((int64_t)slot_id * 8 + idx) * 3 * D,
            (size_t)3 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(
            vc.mlp_conv_state + (int64_t)slot_id * 3 * D,
            vc.mlp_conv_snap + ((int64_t)slot_id * 8 + idx) * 3 * D,
            (size_t)3 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
    }
}

void Inkling2Model::rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B) {
    for (int b = 0; b < B; ++b) rollback_conv_states(h_accepted_lens[b], h_slot_ids[b]);
}

void Inkling2Model::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (!impl_->dspark.loaded || count <= 0) return;
    int D = cfg.hidden_size;
    int stack_stride = max_batch_tokens * D;
    impl_->dspark.store_context_kv(impl_->d_aux_states + (int64_t)aux_tok_offset * D, stack_stride, count, start_pos, slot_id);
}

void Inkling2Model::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B)
{
    for (int b = 0; b < B; ++b) commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets[b]);
}

int Inkling2Model::max_dspark_slots() const {
    return impl_->dspark.loaded ? impl_->dspark.max_dspark_slots : 0;
}

void Inkling2Model::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q)
{
    impl_->dspark.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
}

void Inkling2Model::draft_tokens_batch(
    const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
    const int32_t* h_slot_ids, int B, int num_draft,
    int32_t* h_out_drafts, const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q)
{
    impl_->dspark.draft_tokens_batch(h_anchor_toks, h_anchor_pos, h_slot_ids, B, num_draft, h_out_drafts, h_sel_params, h_out_q);
}

void Inkling2Model::reset_profile() {
    impl_->prof_attn_res_ctrl_ms = 0.0;
    impl_->prof_dense_proj_ms = 0.0;
    impl_->prof_attn_sconv_ms = 0.0;
    impl_->prof_router_ms = 0.0;
    impl_->prof_moe_ms = 0.0;
    impl_->prof_lm_head_ms = 0.0;
    impl_->prof_steps = 0;
}

void Inkling2Model::print_profile() const {
    if (impl_->prof_steps <= 0) return;
    double n = (double)impl_->prof_steps;
    double tot = impl_->prof_attn_res_ctrl_ms + impl_->prof_dense_proj_ms + impl_->prof_attn_sconv_ms +
                 impl_->prof_router_ms + impl_->prof_moe_ms + impl_->prof_lm_head_ms;
    fprintf(stderr, "[profile-rocm] %d steps, avg %.2f ms/step: attn_res/ctrl=%.2f dense=%.2f attn/sconv=%.2f router=%.2f moe=%.2f lm_head=%.2f\n",
            impl_->prof_steps, tot / n,
            impl_->prof_attn_res_ctrl_ms / n, impl_->prof_dense_proj_ms / n,
            impl_->prof_attn_sconv_ms / n, impl_->prof_router_ms / n,
            impl_->prof_moe_ms / n, impl_->prof_lm_head_ms / n);
}

}
