#include "models/inkling/rocm/kernels.hpp"
#include "models/qwen4/rocm/kernels.hpp"
#include "rocm/rocm_arch.hpp"
#include "../src/sampling.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_HIP(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static int g_pass = 0;
static int g_fail = 0;

static void check_close(const char* name, const std::vector<float>& got, const std::vector<float>& ref, float atol, float rtol = 1e-2f) {
    float max_diff = 0.0f;
    float worst_limit = atol;
    size_t worst_idx = 0;
    bool failed = false;
    for (size_t i = 0; i < got.size(); ++i) {
        float d = std::fabs(got[i] - ref[i]);
        float limit = atol + rtol * std::fabs(ref[i]);
        if (std::isnan(got[i]) || std::isinf(got[i]) || d > limit) {
            if (!failed || d > max_diff) {
                max_diff = d;
                worst_limit = limit;
                worst_idx = i;
            }
            failed = true;
        } else if (!failed && d > max_diff) {
            max_diff = d;
            worst_limit = limit;
            worst_idx = i;
        }
    }
    if (failed) {
        fprintf(stderr, "FAIL %-40s max_diff=%.6g (limit=%.6g) at idx=%zu (got=%.6g ref=%.6g)\n",
                name, max_diff, worst_limit, worst_idx, got[worst_idx], ref[worst_idx]);
        ++g_fail;
    } else {
        printf("PASS %-40s max_diff=%.6g (limit=%.6g)\n", name, max_diff, worst_limit);
        ++g_pass;
    }
}

static void check_true(const char* name, bool ok) {
    if (ok) {
        printf("PASS %s\n", name);
        ++g_pass;
    } else {
        fprintf(stderr, "FAIL %s\n", name);
        ++g_fail;
    }
}

static __hip_bfloat16 h_f2bf(float x) {
    return __float2bfloat16(x);
}

static float h_bf2f(__hip_bfloat16 x) {
    return __bfloat162float(x);
}

static float cpu_e2m1(uint8_t nib) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 0xF];
}

static float cpu_e4m3(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float val;
    if (exp == 0) {
        val = std::ldexp((float)mant, -9);
    } else {
        val = std::ldexp(1.0f + (float)mant / 8.0f, exp - 7);
    }
    return sign ? -val : val;
}

static float cpu_ue8m0(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    uint32_t bits = (uint32_t)e << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static void test_rmsnorm() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int T = 7, D = 2304;
    const float eps = 1e-6f;
    std::vector<__hip_bfloat16> hx(T * D), hw(D), ho(T * D);
    for (int i = 0; i < T * D; ++i) hx[i] = h_f2bf(dist(rng));
    for (int i = 0; i < D; ++i) hw[i] = h_f2bf(0.5f + 0.5f * dist(rng));

    std::vector<float> ref(T * D);
    for (int t = 0; t < T; ++t) {
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = h_bf2f(hx[t * D + d]);
            ss += v * v;
        }
        float rstd = 1.0f / std::sqrt(ss / D + eps);
        for (int d = 0; d < D; ++d) {
            ref[t * D + d] = h_bf2f(hx[t * D + d]) * rstd * h_bf2f(hw[d]);
        }
    }

    __hip_bfloat16 *dx, *dw, *dout;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));

    ink::launch_rmsnorm(dx, dw, dout, T, D, eps, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("rmsnorm", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dout));
}

static void test_sconv_static_and_dynamic() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int T = 6, C = 1024;
    std::vector<__hip_bfloat16> hx(T * C), hw(C * 4), hs(3 * C), ho(T * C), hsnap(T * 3 * C);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hw) v = h_f2bf(dist(rng));
    for (auto& v : hs) v = h_f2bf(dist(rng));

    std::vector<float> ref(T * C);
    std::vector<float> st(3 * C);
    for (int i = 0; i < 3 * C; ++i) st[i] = h_bf2f(hs[i]);
    const float inv_sqrt5 = 0.44721359549995793f;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            float xt = h_bf2f(hx[t * C + c]);
            float y = (h_bf2f(hw[c * 4 + 0]) * st[0 * C + c] +
                       h_bf2f(hw[c * 4 + 1]) * st[1 * C + c] +
                       h_bf2f(hw[c * 4 + 2]) * st[2 * C + c] +
                       h_bf2f(hw[c * 4 + 3]) * xt + xt) * inv_sqrt5;
            ref[t * C + c] = y;
            st[0 * C + c] = st[1 * C + c];
            st[1 * C + c] = st[2 * C + c];
            st[2 * C + c] = xt;
        }
    }

    __hip_bfloat16 *dx, *dw, *ds, *dout, *dsnap;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&ds, hs.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMalloc(&dsnap, hsnap.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));

    ink::launch_sconv_static(dx, dw, ds, dout, T, C, nullptr, dsnap);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsnap.data(), dsnap, hsnap.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> got(T * C);
    for (int i = 0; i < T * C; ++i) got[i] = h_bf2f(ho[i]);
    check_close("sconv_static", got, ref, 2e-2f);

    std::vector<float> got_last_snap(3 * C);
    for (int i = 0; i < 3 * C; ++i) got_last_snap[i] = h_bf2f(hsnap[(T - 1) * 3 * C + i]);
    check_close("sconv_static_snap", got_last_snap, st, 2e-2f);

    const int n_kv_heads = 8, head_dim = 128;
    std::vector<__hip_bfloat16> hsw(4 * C), hdw(T * n_kv_heads * 4);
    for (auto& v : hsw) v = h_f2bf(dist(rng));
    for (auto& v : hdw) v = h_f2bf(dist(rng));
    for (int i = 0; i < 3 * C; ++i) st[i] = h_bf2f(hs[i]);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            int h = c / head_dim;
            float xt = h_bf2f(hx[t * C + c]);
            float tap0 = h_bf2f(hsw[0 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 0]);
            float tap1 = h_bf2f(hsw[1 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 1]);
            float tap2 = h_bf2f(hsw[2 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 2]);
            float tap3 = h_bf2f(hsw[3 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 3]);
            ref[t * C + c] = (tap0 * xt + tap1 * st[2 * C + c] + tap2 * st[1 * C + c] + tap3 * st[0 * C + c] + xt) / 3.0f;
            st[0 * C + c] = st[1 * C + c];
            st[1 * C + c] = st[2 * C + c];
            st[2 * C + c] = xt;
        }
    }

    __hip_bfloat16 *dsw, *ddw;
    CHECK_HIP(hipMalloc(&dsw, hsw.size() * 2));
    CHECK_HIP(hipMalloc(&ddw, hdw.size() * 2));
    CHECK_HIP(hipMemcpy(dsw, hsw.data(), hsw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddw, hdw.data(), hdw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));

    ink::launch_sconv_dynamic(dx, dsw, ddw, ds, dout, T, n_kv_heads, head_dim, nullptr, dsnap);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    for (int i = 0; i < T * C; ++i) got[i] = h_bf2f(ho[i]);
    check_close("sconv_dynamic", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(ds));
    CHECK_HIP(hipFree(dout));
    CHECK_HIP(hipFree(dsnap));
    CHECK_HIP(hipFree(dsw));
    CHECK_HIP(hipFree(ddw));
}

static void test_moe_nvfp4_and_mxfp8() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::uniform_int_distribution<int> scdist(48, 72);

    const int T = 2, D = 256, inter = 128, E = 4, K = 2;
    const float gate_cap = 4.0f, up_cap = 25.0f;

    std::vector<__hip_bfloat16> hx(T * D), ho(T * D);
    for (auto& v : hx) v = h_f2bf(fdist(rng));
    std::vector<int32_t> topk_ids = {0, 2, 1, 3};
    std::vector<float> topk_w = {0.6f, 0.4f, 0.3f, 0.7f};

    std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 2));
    std::vector<uint8_t> w13_sc(E * 2 * inter * (D / 16));
    std::vector<float> w13_amax = {1.2f, 0.9f, 1.5f, 1.1f};
    float w13_denom = 6.0f;

    std::vector<uint8_t> w2_u8(E * D * (inter / 2));
    std::vector<uint8_t> w2_sc(E * D * (inter / 16));
    std::vector<float> w2_amax = {0.8f, 1.3f, 0.7f, 1.0f};
    float w2_denom = 6.0f;

    for (auto& b : w13_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w13_sc) b = (uint8_t)scdist(rng);
    for (auto& b : w2_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w2_sc) b = (uint8_t)scdist(rng);

    std::vector<float> ref_nvfp4(T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = topk_ids[t * K + k];
            float gamma = topk_w[t * K + k];
            float gs13 = w13_amax[e] / w13_denom;
            float gs2 = w2_amax[e] / w2_denom;
            std::vector<float> act(inter);
            for (int j = 0; j < inter; ++j) {
                float ag = 0.0f, au = 0.0f;
                for (int blk = 0; blk < D / 16; ++blk) {
                    float bsg = cpu_e4m3(w13_sc[((e * 2 * inter) + 2 * j) * (D / 16) + blk]);
                    float bsu = cpu_e4m3(w13_sc[((e * 2 * inter) + 2 * j + 1) * (D / 16) + blk]);
                    float lg = 0.0f, lu = 0.0f;
                    for (int bi = 0; bi < 8; ++bi) {
                        uint8_t bg = w13_u8[((e * 2 * inter) + 2 * j) * (D / 2) + blk * 8 + bi];
                        uint8_t bu = w13_u8[((e * 2 * inter) + 2 * j + 1) * (D / 2) + blk * 8 + bi];
                        float x0 = h_bf2f(hx[t * D + blk * 16 + bi * 2]);
                        float x1 = h_bf2f(hx[t * D + blk * 16 + bi * 2 + 1]);
                        lg += cpu_e2m1(bg & 0xF) * x0 + cpu_e2m1(bg >> 4) * x1;
                        lu += cpu_e2m1(bu & 0xF) * x0 + cpu_e2m1(bu >> 4) * x1;
                    }
                    ag += lg * bsg;
                    au += lu * bsu;
                }
                ag *= gs13;
                au *= gs13;
                float sig = 1.0f / (1.0f + std::exp(-ag));
                float gc = std::tanh(ag / gate_cap) * gate_cap;
                float uc = std::tanh(au / up_cap) * up_cap;
                act[j] = h_bf2f(h_f2bf((gc * sig * uc) * gamma));
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int blk = 0; blk < inter / 16; ++blk) {
                    float bs = cpu_e4m3(w2_sc[(e * D + d) * (inter / 16) + blk]);
                    float loc = 0.0f;
                    for (int bi = 0; bi < 8; ++bi) {
                        uint8_t bw = w2_u8[(e * D + d) * (inter / 2) + blk * 8 + bi];
                        loc += cpu_e2m1(bw & 0xF) * act[blk * 16 + bi * 2]
                             + cpu_e2m1(bw >> 4) * act[blk * 16 + bi * 2 + 1];
                    }
                    acc += loc * bs;
                }
                ref_nvfp4[t * D + d] += acc * gs2;
            }
        }
    }

    __hip_bfloat16 *dx, *dout;
    int32_t *d_ids;
    float *d_w, *d_act, *d_a13, *d_d13, *d_a2, *d_d2;
    uint8_t *d_w13, *d_s13, *d_w2, *d_s2;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMalloc(&d_ids, topk_ids.size() * 4));
    CHECK_HIP(hipMalloc(&d_w, topk_w.size() * 4));
    CHECK_HIP(hipMalloc(&d_act, T * K * inter * 4));
    CHECK_HIP(hipMalloc(&d_w13, w13_u8.size()));
    CHECK_HIP(hipMalloc(&d_s13, w13_sc.size()));
    CHECK_HIP(hipMalloc(&d_a13, E * 4));
    CHECK_HIP(hipMalloc(&d_d13, 4));
    CHECK_HIP(hipMalloc(&d_w2, w2_u8.size()));
    CHECK_HIP(hipMalloc(&d_s2, w2_sc.size()));
    CHECK_HIP(hipMalloc(&d_a2, E * 4));
    CHECK_HIP(hipMalloc(&d_d2, 4));

    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ids, topk_ids.data(), topk_ids.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, topk_w.data(), topk_w.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w13, w13_u8.data(), w13_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s13, w13_sc.data(), w13_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a13, w13_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d13, &w13_denom, 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2, w2_u8.data(), w2_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s2, w2_sc.data(), w2_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a2, w2_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d2, &w2_denom, 4, hipMemcpyHostToDevice));

    ink::launch_moe_nvfp4(dx, d_ids, d_w, d_w13, d_s13, d_a13, d_d13,
                          d_w2, d_s2, d_a2, d_d2, d_act, dout,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("moe_nvfp4", got, ref_nvfp4, 1e-1f);

    std::vector<uint8_t> mx_w13(E * 2 * inter * D);
    std::vector<uint8_t> mx_s13(E * 2 * inter * (D / 32));
    std::vector<uint8_t> mx_w2(E * D * inter);
    std::vector<uint8_t> mx_s2(E * D * (inter / 32));
    std::uniform_int_distribution<int> e8dist(124, 129);
    for (auto& b : mx_w13) b = (uint8_t)(u8dist(rng) & 0x7F);
    for (auto& b : mx_s13) b = (uint8_t)e8dist(rng);
    for (auto& b : mx_w2) b = (uint8_t)(u8dist(rng) & 0x7F);
    for (auto& b : mx_s2) b = (uint8_t)e8dist(rng);

    std::vector<float> ref_mx(T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = topk_ids[t * K + k];
            float gamma = topk_w[t * K + k];
            std::vector<float> act(inter);
            for (int j = 0; j < inter; ++j) {
                float ag = 0.0f, au = 0.0f;
                for (int blk = 0; blk < D / 32; ++blk) {
                    float bsg = cpu_ue8m0(mx_s13[((e * 2 * inter) + 2 * j) * (D / 32) + blk]);
                    float bsu = cpu_ue8m0(mx_s13[((e * 2 * inter) + 2 * j + 1) * (D / 32) + blk]);
                    float lg = 0.0f, lu = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        float xv = h_bf2f(hx[t * D + blk * 32 + i]);
                        lg += cpu_e4m3(mx_w13[((e * 2 * inter) + 2 * j) * D + blk * 32 + i]) * xv;
                        lu += cpu_e4m3(mx_w13[((e * 2 * inter) + 2 * j + 1) * D + blk * 32 + i]) * xv;
                    }
                    ag += lg * bsg;
                    au += lu * bsu;
                }
                float sig = 1.0f / (1.0f + std::exp(-ag));
                float gc = std::tanh(ag / gate_cap) * gate_cap;
                float uc = std::tanh(au / up_cap) * up_cap;
                act[j] = h_bf2f(h_f2bf((gc * sig * uc) * gamma));
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int blk = 0; blk < inter / 32; ++blk) {
                    float bs = cpu_ue8m0(mx_s2[(e * D + d) * (inter / 32) + blk]);
                    float loc = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        loc += cpu_e4m3(mx_w2[(e * D + d) * inter + blk * 32 + i]) * act[blk * 32 + i];
                    }
                    acc += loc * bs;
                }
                ref_mx[t * D + d] += acc;
            }
        }
    }

    uint8_t *dm13, *dms13, *dm2, *dms2;
    CHECK_HIP(hipMalloc(&dm13, mx_w13.size()));
    CHECK_HIP(hipMalloc(&dms13, mx_s13.size()));
    CHECK_HIP(hipMalloc(&dm2, mx_w2.size()));
    CHECK_HIP(hipMalloc(&dms2, mx_s2.size()));
    CHECK_HIP(hipMemcpy(dm13, mx_w13.data(), mx_w13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms13, mx_s13.data(), mx_s13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dm2, mx_w2.data(), mx_w2.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms2, mx_s2.data(), mx_s2.size(), hipMemcpyHostToDevice));

    ink::launch_moe_mxfp8(dx, d_ids, d_w, dm13, dms13, dm2, dms2, d_act, dout,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("moe_mxfp8", got, ref_mx, 2e-1f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dout));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_act));
    CHECK_HIP(hipFree(d_w13));
    CHECK_HIP(hipFree(d_s13));
    CHECK_HIP(hipFree(d_a13));
    CHECK_HIP(hipFree(d_d13));
    CHECK_HIP(hipFree(d_w2));
    CHECK_HIP(hipFree(d_s2));
    CHECK_HIP(hipFree(d_a2));
    CHECK_HIP(hipFree(d_d2));
    CHECK_HIP(hipFree(dm13));
    CHECK_HIP(hipFree(dms13));
    CHECK_HIP(hipFree(dm2));
    CHECK_HIP(hipFree(dms2));
}

static void test_attention_local_and_global_paged() {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int T = 4, n_heads = 6, n_kv_heads = 2, head_dim = 128, d_rel = 16, rel_extent = 16;
    const int cache_cap = 128, window_size = 64;
    const float qk_clip = 22.62741699f, rel_clip = 8.0f, eps = 1e-6f;

    std::vector<__hip_bfloat16> hQ(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hK(T * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hV(T * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hR(T * n_heads * d_rel);
    std::vector<__hip_bfloat16> hqs(n_heads * head_dim, h_f2bf(1.0f));
    std::vector<__hip_bfloat16> hrs(n_heads * d_rel, h_f2bf(1.0f));
    std::vector<__hip_bfloat16> hrel(T * n_heads * rel_extent);
    std::vector<__hip_bfloat16> hgate(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hsinks(T * n_heads);
    std::vector<__hip_bfloat16> hout(T * n_heads * head_dim);

    for (auto& v : hQ) v = h_f2bf(dist(rng));
    for (auto& v : hK) v = h_f2bf(dist(rng));
    for (auto& v : hV) v = h_f2bf(dist(rng));
    for (auto& v : hR) v = h_f2bf(dist(rng));
    for (auto& v : hrel) v = h_f2bf(0.1f * dist(rng));
    for (auto& v : hgate) v = h_f2bf(dist(rng));
    for (auto& v : hsinks) v = h_f2bf(dist(rng));

    std::vector<float> q_ref(hQ.size()), k_ref(hK.size()), v_ref(hV.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float v = h_bf2f(hQ[(t * n_heads + h) * head_dim + d]);
                q_ref[(t * n_heads + h) * head_dim + d] = v;
                ss += v * v;
            }
            float sc = std::min(1.0f, qk_clip / (std::sqrt(ss) + 1e-6f));
            for (int d = 0; d < head_dim; ++d) q_ref[(t * n_heads + h) * head_dim + d] *= sc;
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            float kss = 0.0f, vss = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float kv = h_bf2f(hK[(t * n_kv_heads + h) * head_dim + d]);
                float vv = h_bf2f(hV[(t * n_kv_heads + h) * head_dim + d]);
                k_ref[(t * n_kv_heads + h) * head_dim + d] = kv;
                v_ref[(t * n_kv_heads + h) * head_dim + d] = vv;
                kss += kv * kv;
                vss += vv * vv;
            }
            float ksc = std::min(1.0f, qk_clip / (std::sqrt(kss) + 1e-6f));
            float vrstd = 1.0f / std::sqrt(vss / head_dim + eps);
            for (int d = 0; d < head_dim; ++d) {
                k_ref[(t * n_kv_heads + h) * head_dim + d] *= ksc;
                v_ref[(t * n_kv_heads + h) * head_dim + d] *= vrstd;
            }
        }
    }

    std::vector<float> ref(T * n_heads * head_dim, 0.0f);
    float inv_sd = 1.0f / std::sqrt((float)head_dim);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            int kvh = h / (n_heads / n_kv_heads);
            float m = h_bf2f(hsinks[t * n_heads + h]);
            float l = 1.0f;
            std::vector<float> acc(head_dim, 0.0f);
            for (int kp = 0; kp <= t; ++kp) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_ref[(t * n_heads + h) * head_dim + d] * k_ref[(kp * n_kv_heads + kvh) * head_dim + d];
                }
                dot *= inv_sd;
                int dist_k = t - kp;
                if (dist_k >= 0 && dist_k < rel_extent) dot += h_bf2f(hrel[(t * n_heads + h) * rel_extent + dist_k]);
                float mn = std::max(m, dot);
                float alpha = std::exp(m - mn);
                float p = std::exp(dot - mn);
                l = l * alpha + p;
                for (int d = 0; d < head_dim; ++d) {
                    acc[d] = acc[d] * alpha + p * v_ref[(kp * n_kv_heads + kvh) * head_dim + d];
                }
                m = mn;
            }
            for (int d = 0; d < head_dim; ++d) {
                float g = h_bf2f(hgate[(t * n_heads + h) * head_dim + d]);
                float sig = 1.0f / (1.0f + std::exp(-g));
                ref[(t * n_heads + h) * head_dim + d] = (acc[d] / l) * sig;
            }
        }
    }

    __hip_bfloat16 *dQ, *dK, *dV, *dR, *dqs, *drs, *dkc, *dvc, *drel, *dgate, *dsinks, *dout;
    uint8_t *dkf, *dvf;
    float *dks, *dvs;
    int32_t *dbt;
    std::vector<int32_t> hbt = {1, 0};

    CHECK_HIP(hipMalloc(&dQ, hQ.size() * 2));
    CHECK_HIP(hipMalloc(&dK, hK.size() * 2));
    CHECK_HIP(hipMalloc(&dV, hV.size() * 2));
    CHECK_HIP(hipMalloc(&dR, hR.size() * 2));
    CHECK_HIP(hipMalloc(&dqs, hqs.size() * 2));
    CHECK_HIP(hipMalloc(&drs, hrs.size() * 2));
    CHECK_HIP(hipMalloc(&dkc, cache_cap * n_kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dvc, cache_cap * n_kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dkf, cache_cap * n_kv_heads * head_dim));
    CHECK_HIP(hipMalloc(&dvf, cache_cap * n_kv_heads * head_dim));
    CHECK_HIP(hipMalloc(&dks, cache_cap * n_kv_heads * 4));
    CHECK_HIP(hipMalloc(&dvs, cache_cap * n_kv_heads * 4));
    CHECK_HIP(hipMalloc(&dbt, hbt.size() * 4));
    CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
    CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
    CHECK_HIP(hipMalloc(&dsinks, hsinks.size() * 2));
    CHECK_HIP(hipMalloc(&dout, hout.size() * 2));

    CHECK_HIP(hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dK, hK.data(), hK.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dV, hV.data(), hV.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dR, hR.data(), hR.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dqs, hqs.data(), hqs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drs, hrs.data(), hrs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsinks, hsinks.data(), hsinks.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbt, hbt.data(), hbt.size() * 4, hipMemcpyHostToDevice));

    ink::launch_attn_prep(dQ, dK, dV, dR, dqs, drs, dkc, dvc,
                          0, nullptr, T, cache_cap, true,
                          n_heads, n_kv_heads, head_dim, d_rel,
                          qk_clip, rel_clip, 8192.0f, 0.1f, eps, nullptr);
    ink::launch_attention(dQ, dkc, dvc, drel, dgate, dsinks, dout, nullptr,
                          0, nullptr, T, cache_cap, true, window_size,
                          n_heads, n_kv_heads, head_dim, rel_extent, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hout.data(), dout, hout.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(hout.size());
    for (size_t i = 0; i < hout.size(); ++i) got[i] = h_bf2f(hout[i]);
    check_close("attention_local_bf16", got, ref, 2e-2f);

    CHECK_HIP(hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dR, hR.data(), hR.size() * 2, hipMemcpyHostToDevice));
    ink::launch_attn_prep(dQ, dK, dV, dR, dqs, drs, nullptr, nullptr,
                          0, nullptr, T, cache_cap, false,
                          n_heads, n_kv_heads, head_dim, d_rel,
                          qk_clip, rel_clip, 8192.0f, 0.1f, eps, nullptr,
                          dkf, dvf, dks, dvs, dbt);
    ink::launch_attention(dQ, nullptr, nullptr, drel, dgate, dsinks, dout, nullptr,
                          0, nullptr, T, cache_cap, false, window_size,
                          n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
                          dkf, dvf, dks, dvs, dbt);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hout.data(), dout, hout.size() * 2, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < hout.size(); ++i) got[i] = h_bf2f(hout[i]);
    check_close("attention_global_paged_fp8", got, ref, 5e-2f);

    CHECK_HIP(hipFree(dQ));
    CHECK_HIP(hipFree(dK));
    CHECK_HIP(hipFree(dV));
    CHECK_HIP(hipFree(dR));
    CHECK_HIP(hipFree(dqs));
    CHECK_HIP(hipFree(drs));
    CHECK_HIP(hipFree(dkc));
    CHECK_HIP(hipFree(dvc));
    CHECK_HIP(hipFree(dkf));
    CHECK_HIP(hipFree(dvf));
    CHECK_HIP(hipFree(dks));
    CHECK_HIP(hipFree(dvs));
    CHECK_HIP(hipFree(dbt));
    CHECK_HIP(hipFree(drel));
    CHECK_HIP(hipFree(dgate));
    CHECK_HIP(hipFree(dsinks));
    CHECK_HIP(hipFree(dout));
}

static void test_attention_batched_splitk() {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    const int B = 2, L = 4, T = B * L;
    const int n_heads = 6, n_kv_heads = 2, head_dim = 128, rel_extent = 16;
    const int max_slots = 2, cache_cap = 128, max_blocks_per_seq = 4;
    const int kv_len = 84;
    const int total_blocks = max_slots * max_blocks_per_seq;
    const int total_paged = total_blocks * 64;

    std::vector<__hip_bfloat16> hQ(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hrel(T * n_heads * rel_extent);
    std::vector<__hip_bfloat16> hgate(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hsinks(T * n_heads);
    std::vector<__hip_bfloat16> hkc(max_slots * cache_cap * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hvc(max_slots * cache_cap * n_kv_heads * head_dim);
    std::vector<uint8_t> hkf(total_paged * n_kv_heads * head_dim);
    std::vector<uint8_t> hvf(total_paged * n_kv_heads * head_dim);
    std::vector<float> hks(total_paged * n_kv_heads, 0.01f);
    std::vector<float> hvs(total_paged * n_kv_heads, 0.01f);
    for (auto& v : hQ) v = h_f2bf(dist(rng));
    for (auto& v : hrel) v = h_f2bf(dist(rng));
    for (auto& v : hgate) v = h_f2bf(dist(rng));
    for (auto& v : hsinks) v = h_f2bf(dist(rng));
    for (auto& v : hkc) v = h_f2bf(dist(rng));
    for (auto& v : hvc) v = h_f2bf(dist(rng));
    for (size_t i = 0; i < hkf.size(); ++i) hkf[i] = (uint8_t)((i * 37) % 120);
    for (size_t i = 0; i < hvf.size(); ++i) hvf[i] = (uint8_t)((i * 53) % 120);

    std::vector<int32_t> hslots = {0, 1};
    std::vector<int32_t> hpos = {kv_len - L, 20};
    std::vector<int32_t> hbt(max_slots * max_blocks_per_seq);
    for (int i = 0; i < (int)hbt.size(); ++i) hbt[i] = (int)hbt.size() - 1 - i;

    __hip_bfloat16 *dQ, *drel, *dgate, *dsinks, *dkc, *dvc, *dout_ref, *dout_sk;
    uint8_t *dkf, *dvf;
    float *dks, *dvs, *dscratch;
    int32_t *dslots, *dpos, *dbt;
    CHECK_HIP(hipMalloc(&dQ, hQ.size() * 2));
    CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
    CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
    CHECK_HIP(hipMalloc(&dsinks, hsinks.size() * 2));
    CHECK_HIP(hipMalloc(&dkc, hkc.size() * 2));
    CHECK_HIP(hipMalloc(&dvc, hvc.size() * 2));
    CHECK_HIP(hipMalloc(&dkf, hkf.size()));
    CHECK_HIP(hipMalloc(&dvf, hvf.size()));
    CHECK_HIP(hipMalloc(&dks, hks.size() * 4));
    CHECK_HIP(hipMalloc(&dvs, hvs.size() * 4));
    CHECK_HIP(hipMalloc(&dslots, hslots.size() * 4));
    CHECK_HIP(hipMalloc(&dpos, hpos.size() * 4));
    CHECK_HIP(hipMalloc(&dbt, hbt.size() * 4));
    CHECK_HIP(hipMalloc(&dout_ref, hQ.size() * 2));
    CHECK_HIP(hipMalloc(&dout_sk, hQ.size() * 2));
    CHECK_HIP(hipMalloc(&dscratch, (size_t)T * n_heads * 32 * 130 * sizeof(float)));

    CHECK_HIP(hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsinks, hsinks.data(), hsinks.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dkc, hkc.data(), hkc.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dvc, hvc.data(), hvc.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dkf, hkf.data(), hkf.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dvf, hvf.data(), hvf.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dks, hks.data(), hks.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dvs, hvs.data(), hvs.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dslots, hslots.data(), hslots.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dpos, hpos.data(), hpos.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbt, hbt.data(), hbt.size() * 4, hipMemcpyHostToDevice));

    ink::launch_attention_batched(dQ, dkc, dvc, drel, dgate, dsinks, dout_ref, dslots, dpos,
                                  B, L, cache_cap, true, 64, n_heads, n_kv_heads, head_dim, rel_extent, nullptr);
    ink::launch_attention_batched(dQ, dkc, dvc, drel, dgate, dsinks, dout_sk, dslots, dpos,
                                  B, L, cache_cap, true, 64, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, 0, dscratch);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<__hip_bfloat16> href_bf(hQ.size()), hsk_bf(hQ.size());
    CHECK_HIP(hipMemcpy(href_bf.data(), dout_ref, href_bf.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsk_bf.data(), dout_sk, hsk_bf.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> fref(hQ.size()), fsk(hQ.size());
    for (size_t i = 0; i < hQ.size(); ++i) { fref[i] = h_bf2f(href_bf[i]); fsk[i] = h_bf2f(hsk_bf[i]); }
    check_close("attention_batched_splitk_local_bf16", fsk, fref, 1e-2f);

    ink::launch_attention_batched(dQ, nullptr, nullptr, drel, dgate, dsinks, dout_ref, dslots, dpos,
                                  B, L, cache_cap, false, 64, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
                                  dkf, dvf, dks, dvs, dbt, max_blocks_per_seq, nullptr);
    ink::launch_attention_batched(dQ, nullptr, nullptr, drel, dgate, dsinks, dout_sk, dslots, dpos,
                                  B, L, cache_cap, false, 64, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
                                  dkf, dvf, dks, dvs, dbt, max_blocks_per_seq, dscratch);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(href_bf.data(), dout_ref, href_bf.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsk_bf.data(), dout_sk, hsk_bf.size() * 2, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < hQ.size(); ++i) { fref[i] = h_bf2f(href_bf[i]); fsk[i] = h_bf2f(hsk_bf[i]); }
    check_close("attention_batched_splitk_global_fp8", fsk, fref, 1e-2f);

    CHECK_HIP(hipFree(dQ)); CHECK_HIP(hipFree(drel)); CHECK_HIP(hipFree(dgate)); CHECK_HIP(hipFree(dsinks));
    CHECK_HIP(hipFree(dkc)); CHECK_HIP(hipFree(dvc)); CHECK_HIP(hipFree(dkf)); CHECK_HIP(hipFree(dvf));
    CHECK_HIP(hipFree(dks)); CHECK_HIP(hipFree(dvs)); CHECK_HIP(hipFree(dslots)); CHECK_HIP(hipFree(dpos));
    CHECK_HIP(hipFree(dbt)); CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_sk)); CHECK_HIP(hipFree(dscratch));
}

static void test_dflash2_kernels() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int T = 4, D = 64, group_size = 16;
    const int n_groups = D / group_size;

    std::vector<__hip_bfloat16> hx(T * D), hbase(2 * D), hdyn(T * 4 * n_groups), ho(T * D);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hbase) v = h_f2bf(dist(rng));
    for (auto& v : hdyn) v = h_f2bf(dist(rng));

    const int half_idx = 1;
    std::vector<float> ref(T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < D; ++c) {
            int g = c / group_size;
            int d_base = t * 4 * n_groups + half_idx * 2 * n_groups + g;
            float w0 = h_bf2f(hbase[c]) + h_bf2f(hdyn[d_base]);
            float w1 = h_bf2f(hbase[D + c]) + h_bf2f(hdyn[d_base + n_groups]);
            float x0 = h_bf2f(hx[t * D + c]);
            float x1 = (t > 0) ? h_bf2f(hx[(t - 1) * D + c]) : 0.0f;
            ref[t * D + c] = w0 * x0 + w1 * x1;
        }
    }

    __hip_bfloat16 *dx, *dbase, *ddyn, *dout;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dbase, hbase.size() * 2));
    CHECK_HIP(hipMalloc(&ddyn, hdyn.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbase, hbase.data(), hbase.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddyn, hdyn.data(), hdyn.size() * 2, hipMemcpyHostToDevice));

    ink::launch_dflash2_grouped_dyn_conv(dx, dbase, ddyn, dout, T, D, group_size, 1, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("dflash2_grouped_dyn_conv", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dbase));
    CHECK_HIP(hipFree(ddyn));
    CHECK_HIP(hipFree(dout));
}

static void test_gpu_sparse_dry_sampled_verify() {
    const int V = 1024;
    const float softcap = 30.0f;
    std::vector<float> hlogits(V);
    for (int i = 0; i < V; ++i) hlogits[i] = -5.0f;
    hlogits[10] = 6.0f;
    hlogits[20] = 5.5f;
    hlogits[30] = 1.0f;

    std::vector<ink::SparseDryEntry> dry_entries = {{10, 4.0f}};
    std::vector<int32_t> dry_offsets = {0, 1};

    float* d_logits;
    ink::SampledRowSummary* d_sum;
    ink::SampledCand* d_cands;
    ink::SparseDryEntry* d_dry;
    int32_t* d_doff;
    CHECK_HIP(hipMalloc(&d_logits, V * 4));
    CHECK_HIP(hipMalloc(&d_sum, sizeof(ink::SampledRowSummary)));
    CHECK_HIP(hipMalloc(&d_cands, ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand)));
    CHECK_HIP(hipMalloc(&d_dry, sizeof(ink::SparseDryEntry)));
    CHECK_HIP(hipMalloc(&d_doff, 2 * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_logits, hlogits.data(), V * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_dry, dry_entries.data(), sizeof(ink::SparseDryEntry), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_doff, dry_offsets.data(), 2 * sizeof(int32_t), hipMemcpyHostToDevice));

    ink::SampledVerifyExtractArgs args{};
    args.inv_temps[0] = 1.0f;
    args.top_ps[0] = 0.95f;
    args.top_ks[0] = 0;
    args.bias_toks[0] = -1;
    args.bias_vals[0] = 0.0f;

    ink::launch_sampled_verify_extract(d_logits, d_sum, d_cands, 1, 0, V, 0, V, softcap, args, nullptr, d_dry, d_doff);
    CHECK_HIP(hipDeviceSynchronize());

    ink::SampledRowSummary hsum{};
    std::vector<ink::SampledCand> hcands(ink::kSampledVerifyMaxCand);
    CHECK_HIP(hipMemcpy(&hsum, d_sum, sizeof(hsum), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hcands.data(), d_cands, hcands.size() * sizeof(ink::SampledCand), hipMemcpyDeviceToHost));

    check_true("gpu_sparse_dry_demotes_penalized_token", hsum.count >= 1 && hcands[0].id == 20);

    CHECK_HIP(hipFree(d_logits));
    CHECK_HIP(hipFree(d_sum));
    CHECK_HIP(hipFree(d_cands));
    CHECK_HIP(hipFree(d_dry));
    CHECK_HIP(hipFree(d_doff));
}

static void test_bf16_and_nvfp4_gemv() {
    std::mt19937 rng(701);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int M = 4, N = 64, K = 256;
    std::vector<__hip_bfloat16> hx(M * K), hw(N * K), hy_bf16(M * N);
    std::vector<float> hy_fp32(M * N), ref(M * N, 0.0f);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hw) v = h_f2bf(dist(rng));
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += h_bf2f(hx[m * K + k]) * h_bf2f(hw[n * K + k]);
            ref[m * N + n] = acc;
        }
    }

    __hip_bfloat16 *dx, *dw, *dy_bf16;
    float* dy_fp32;
    uint8_t *dw_fp4, *dw_sc;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&dy_bf16, hy_bf16.size() * 2));
    CHECK_HIP(hipMalloc(&dy_fp32, hy_fp32.size() * 4));
    CHECK_HIP(hipMalloc(&dw_fp4, (size_t)N * (K >> 1)));
    CHECK_HIP(hipMalloc(&dw_sc, (size_t)N * (K >> 4)));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));

    ink::launch_bf16_gemv(dx, dw, dy_bf16, M, N, K, nullptr);
    ink::launch_bf16_gemv_fp32(dx, dw, dy_fp32, M, N, K, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hy_bf16.data(), dy_bf16, hy_bf16.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy_fp32.data(), dy_fp32, hy_fp32.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> got_bf16(M * N);
    for (int i = 0; i < M * N; ++i) got_bf16[i] = h_bf2f(hy_bf16[i]);
    check_close("bf16_gemv", got_bf16, ref, 2e-2f);
    check_close("bf16_gemv_fp32", hy_fp32, ref, 1e-2f);

    ink::launch_quantize_bf16_to_nvfp4(dw, dw_fp4, dw_sc, N, K, nullptr);
    ink::launch_nvfp4_gemv(dx, dw_fp4, dw_sc, dy_bf16, M, N, K, nullptr);
    ink::launch_nvfp4_gemv_fp32(dx, dw_fp4, dw_sc, dy_fp32, M, N, K, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hy_bf16.data(), dy_bf16, hy_bf16.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy_fp32.data(), dy_fp32, hy_fp32.size() * 4, hipMemcpyDeviceToHost));
    for (int i = 0; i < M * N; ++i) got_bf16[i] = h_bf2f(hy_bf16[i]);
    check_close("nvfp4_gemv", got_bf16, ref, 2.0f);
    check_close("nvfp4_gemv_fp32", hy_fp32, ref, 2.0f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dy_bf16));
    CHECK_HIP(hipFree(dy_fp32));
    CHECK_HIP(hipFree(dw_fp4));
    CHECK_HIP(hipFree(dw_sc));
}

static void test_moe_router_fused() {
    std::mt19937 rng(702);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    const int T = 4, D = 256, E = 64, K = 8;
    const float route_scale = 2.5f;
    std::vector<__hip_bfloat16> hx(T * D), hw(E * D);
    std::vector<float> hbias(E);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hw) v = h_f2bf(dist(rng));
    for (auto& v : hbias) v = dist(rng) * 0.2f;

    std::vector<int32_t> ref_ids(T * K);
    std::vector<float> ref_w(T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<float, int>> sc(E);
        std::vector<float> probs(E);
        for (int e = 0; e < E; ++e) {
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc += h_bf2f(hx[t * D + d]) * h_bf2f(hw[e * D + d]);
            float p = 1.0f / (1.0f + std::exp(-acc));
            probs[e] = p;
            sc[e] = {p + hbias[e], -e};
        }
        std::sort(sc.begin(), sc.end(), std::greater<std::pair<float, int>>());
        float sum_w = 0.0f;
        for (int k = 0; k < K; ++k) {
            int e = -sc[k].second;
            ref_ids[t * K + k] = e;
            ref_w[t * K + k] = probs[e];
            sum_w += probs[e];
        }
        for (int k = 0; k < K; ++k) ref_w[t * K + k] *= route_scale / sum_w;
    }

    __hip_bfloat16 *dx, *dw;
    float *dbias, *dlogits, *dtopk_w;
    int32_t* dtopk_i;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&dbias, hbias.size() * 4));
    CHECK_HIP(hipMalloc(&dlogits, T * E * 4));
    CHECK_HIP(hipMalloc(&dtopk_i, T * K * 4));
    CHECK_HIP(hipMalloc(&dtopk_w, T * K * 4));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbias, hbias.data(), hbias.size() * 4, hipMemcpyHostToDevice));

    ink::launch_moe_router(dx, dw, dbias, dlogits, dtopk_i, dtopk_w, T, D, E, K, route_scale, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> got_ids(T * K);
    std::vector<float> got_w(T * K);
    CHECK_HIP(hipMemcpy(got_ids.data(), dtopk_i, got_ids.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(got_w.data(), dtopk_w, got_w.size() * 4, hipMemcpyDeviceToHost));
    check_true("moe_router_fused_ids", got_ids == ref_ids);
    check_close("moe_router_fused_weights", got_w, ref_w, 1e-3f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dbias));
    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(dtopk_i));
    CHECK_HIP(hipFree(dtopk_w));
}

static void test_attention_fa2_mfma_prefill() {
    std::mt19937 rng(703);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    const int T = 48, H = 4, HKV = 2, D = 128, rel_ext = 32, cap = 64, win = 32;
    std::vector<__hip_bfloat16> hq(T * H * D), hk(cap * HKV * D), hv(cap * HKV * D);
    std::vector<__hip_bfloat16> hrel(T * H * rel_ext), hgate(T * H * D), hsinks(T * H);
    for (auto& v : hq) v = h_f2bf(dist(rng));
    for (auto& v : hk) v = h_f2bf(dist(rng));
    for (auto& v : hv) v = h_f2bf(dist(rng));
    for (auto& v : hrel) v = h_f2bf(dist(rng) * 0.2f);
    for (auto& v : hgate) v = h_f2bf(dist(rng));
    for (auto& v : hsinks) v = h_f2bf(dist(rng) * 0.1f);

    std::vector<float> ref(T * H * D, 0.0f);
    float inv_sqrt_d = 1.0f / std::sqrt((float)D);
    for (int t = 0; t < T; ++t) {
        int k_lo = std::max(0, t - win + 1);
        for (int h = 0; h < H; ++h) {
            int kvh = h / (H / HKV);
            float m = h_bf2f(hsinks[t * H + h]);
            std::vector<float> scores(t - k_lo + 1);
            for (int kp = k_lo; kp <= t; ++kp) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += h_bf2f(hq[(t * H + h) * D + d]) * h_bf2f(hk[(kp * HKV + kvh) * D + d]);
                }
                dot *= inv_sqrt_d;
                int dist_k = t - kp;
                if (dist_k < rel_ext) dot += h_bf2f(hrel[(t * H + h) * rel_ext + dist_k]);
                scores[kp - k_lo] = dot;
                m = std::max(m, dot);
            }
            float l = std::exp(h_bf2f(hsinks[t * H + h]) - m);
            std::vector<float> acc(D, 0.0f);
            for (int kp = k_lo; kp <= t; ++kp) {
                float p = std::exp(scores[kp - k_lo] - m);
                l += p;
                for (int d = 0; d < D; ++d) acc[d] += p * h_bf2f(hv[(kp * HKV + kvh) * D + d]);
            }
            for (int d = 0; d < D; ++d) {
                float gv = h_bf2f(hgate[(t * H + h) * D + d]);
                float sig = 1.0f / (1.0f + std::exp(-gv));
                ref[(t * H + h) * D + d] = (acc[d] / l) * sig;
            }
        }
    }

    __hip_bfloat16 *dq, *dk, *dv, *drel, *dgate, *dsinks, *dout;
    CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
    CHECK_HIP(hipMalloc(&dk, hk.size() * 2));
    CHECK_HIP(hipMalloc(&dv, hv.size() * 2));
    CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
    CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
    CHECK_HIP(hipMalloc(&dsinks, hsinks.size() * 2));
    CHECK_HIP(hipMalloc(&dout, hq.size() * 2));
    CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dv, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsinks, hsinks.data(), hsinks.size() * 2, hipMemcpyHostToDevice));

    ink::launch_attention(dq, dk, dv, drel, dgate, dsinks, dout, nullptr,
                          0, nullptr, T, cap, true, win, H, HKV, D, rel_ext, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<__hip_bfloat16> ho(hq.size());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(hq.size());
    for (size_t i = 0; i < ho.size(); ++i) got[i] = h_bf2f(ho[i]);
    check_close("attention_fa2_mfma_prefill", got, ref, 3e-2f);

    CHECK_HIP(hipFree(dq));
    CHECK_HIP(hipFree(dk));
    CHECK_HIP(hipFree(dv));
    CHECK_HIP(hipFree(drel));
    CHECK_HIP(hipFree(dgate));
    CHECK_HIP(hipFree(dsinks));
    CHECK_HIP(hipFree(dout));
}

static void test_dflash2_batched_conv_and_topk16() {
    std::mt19937 rng(704);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const int B_seq = 4, blk = 8, D = 128, group_size = 16;
    const int T = B_seq * blk;
    const int n_groups = D / group_size;
    std::vector<__hip_bfloat16> hx(T * D), hbase(2 * D), hdyn(T * 4 * n_groups), ho(T * D);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hbase) v = h_f2bf(dist(rng));
    for (auto& v : hdyn) v = h_f2bf(dist(rng));

    std::vector<float> ref(T * D, 0.0f);
    for (int b = 0; b < B_seq; ++b) {
        for (int l = 0; l < blk; ++l) {
            int row = b * blk + l;
            for (int c = 0; c < D; ++c) {
                int g = c / group_size;
                int d_base = row * 4 * n_groups + g;
                float w0 = h_bf2f(hbase[c]) + h_bf2f(hdyn[d_base]);
                float w1 = h_bf2f(hbase[D + c]) + h_bf2f(hdyn[d_base + n_groups]);
                float x0 = h_bf2f(hx[row * D + c]);
                float x1 = (l > 0) ? h_bf2f(hx[(row - 1) * D + c]) : 0.0f;
                ref[row * D + c] = w0 * x0 + w1 * x1;
            }
        }
    }

    __hip_bfloat16 *dx, *dbase, *ddyn, *dout;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dbase, hbase.size() * 2));
    CHECK_HIP(hipMalloc(&ddyn, hdyn.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbase, hbase.data(), hbase.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddyn, hdyn.data(), hdyn.size() * 2, hipMemcpyHostToDevice));

    ink::launch_dflash2_grouped_dyn_conv_batched(dx, dbase, ddyn, dout, B_seq, blk, D, group_size, 0, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("dflash2_grouped_dyn_conv_batched", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dbase));
    CHECK_HIP(hipFree(ddyn));
    CHECK_HIP(hipFree(dout));

    const int M = 4, V = 4096;
    std::vector<float> hlogits(M * V);
    for (auto& v : hlogits) v = dist(rng) * 5.0f;
    for (int m = 0; m < M; ++m) hlogits[m * V + 100 + m * 17] = 20.0f;

    float *dlogits, *dtopv;
    int32_t* dtopi;
    CHECK_HIP(hipMalloc(&dlogits, hlogits.size() * 4));
    CHECK_HIP(hipMalloc(&dtopv, M * 16 * 4));
    CHECK_HIP(hipMalloc(&dtopi, M * 16 * 4));
    CHECK_HIP(hipMemcpy(dlogits, hlogits.data(), hlogits.size() * 4, hipMemcpyHostToDevice));
    ink::launch_dflash2_topk16(dlogits, dtopv, dtopi, nullptr, M, V, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> htopi(M * 16);
    CHECK_HIP(hipMemcpy(htopi.data(), dtopi, htopi.size() * 4, hipMemcpyDeviceToHost));
    bool ok = true;
    for (int m = 0; m < M; ++m) {
        if (htopi[m * 16] != 100 + m * 17) ok = false;
    }
    check_true("dflash2_topk16_splitv", ok);
    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(dtopv));
    CHECK_HIP(hipFree(dtopi));
}

static void test_attn_res_parN() {
    std::mt19937 rng(705);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int T = 4, D = 2304, num_stack = 3, stack_stride = T * D, num_q = 2;
    const int N = num_stack + 1;
    const float eps = 1e-6f;

    std::vector<__hip_bfloat16> hstack(num_stack * stack_stride);
    std::vector<__hip_bfloat16> hlast(T * D), hadd(T * D), hnw(num_q * D);
    std::vector<float> hq(num_q * D);
    const float block_scales[4] = {0.25f, 4.0f, 16.0f, 0.5f};
    for (int n = 0; n < num_stack; ++n) {
        for (int i = 0; i < stack_stride; ++i) {
            hstack[n * stack_stride + i] = h_f2bf(dist(rng) * block_scales[n]);
        }
    }
    for (auto& v : hlast) v = h_f2bf(dist(rng) * block_scales[3]);
    for (auto& v : hadd) v = h_f2bf(dist(rng) * 0.25f);
    for (auto& v : hnw) v = h_f2bf(0.8f + 0.2f * dist(rng));
    for (auto& v : hq) v = dist(rng);

    std::vector<float> ref_bf16(num_q * T * D, 0.0f);
    std::vector<float> ref_fp32(num_q * T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<std::vector<float>> vals(N, std::vector<float>(D));
        std::vector<float> inv_rms(N);
        for (int n = 0; n < N; ++n) {
            float ss = 0.0f;
            for (int d = 0; d < D; ++d) {
                float v = (n < num_stack)
                    ? h_bf2f(hstack[n * stack_stride + t * D + d])
                    : (h_bf2f(hlast[t * D + d]) + h_bf2f(hadd[t * D + d]));
                vals[n][d] = v;
                ss += v * v;
            }
            inv_rms[n] = 1.0f / std::sqrt(ss / D + 1e-6f);
        }
        for (int qi = 0; qi < num_q; ++qi) {
            std::vector<float> scores(N);
            float max_s = -1e30f;
            for (int n = 0; n < N; ++n) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += vals[n][d] * hq[qi * D + d];
                scores[n] = dot * inv_rms[n];
                max_s = std::max(max_s, scores[n]);
            }
            float sum_e = 0.0f;
            for (int n = 0; n < N; ++n) {
                scores[n] = std::exp(scores[n] - max_s);
                sum_e += scores[n];
            }
            float out_ss = 0.0f;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int n = 0; n < N; ++n) acc += (scores[n] / sum_e) * inv_rms[n] * vals[n][d];
                ref_fp32[(qi * T + t) * D + d] = acc;
                out_ss += acc * acc;
            }
            float rstd = 1.0f / std::sqrt(out_ss / D + eps);
            for (int d = 0; d < D; ++d) {
                float v = ref_fp32[(qi * T + t) * D + d] * rstd * h_bf2f(hnw[qi * D + d]);
                ref_bf16[(qi * T + t) * D + d] = h_bf2f(h_f2bf(v));
            }
        }
    }

    __hip_bfloat16 *dstack, *dlast, *dadd, *dnw, *dout_bf16;
    float *dq, *dout_fp32;
    CHECK_HIP(hipMalloc(&dstack, hstack.size() * 2));
    CHECK_HIP(hipMalloc(&dlast, hlast.size() * 2));
    CHECK_HIP(hipMalloc(&dadd, hadd.size() * 2));
    CHECK_HIP(hipMalloc(&dnw, hnw.size() * 2));
    CHECK_HIP(hipMalloc(&dq, hq.size() * 4));
    CHECK_HIP(hipMalloc(&dout_bf16, num_q * T * D * 2));
    CHECK_HIP(hipMalloc(&dout_fp32, num_q * T * D * 4));
    CHECK_HIP(hipMemcpy(dstack, hstack.data(), hstack.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dlast, hlast.data(), hlast.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dadd, hadd.data(), hadd.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dnw, hnw.data(), hnw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));

    ink::launch_attn_res(dstack, num_stack, stack_stride, dlast, dadd, dq, num_q, dnw,
                         dout_bf16, nullptr, T, D, eps, nullptr);
    ink::launch_attn_res(dstack, num_stack, stack_stride, dlast, dadd, dq, num_q, nullptr,
                         nullptr, dout_fp32, T, D, eps, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<__hip_bfloat16> ho_bf16(num_q * T * D);
    std::vector<float> ho_fp32(num_q * T * D);
    CHECK_HIP(hipMemcpy(ho_bf16.data(), dout_bf16, ho_bf16.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(ho_fp32.data(), dout_fp32, ho_fp32.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> got_bf16(num_q * T * D);
    for (size_t i = 0; i < ho_bf16.size(); ++i) got_bf16[i] = h_bf2f(ho_bf16[i]);
    check_close("attn_res_parN_bf16", got_bf16, ref_bf16, 2e-2f);
    check_close("attn_res_parN_fp32", ho_fp32, ref_fp32, 2e-2f);

    CHECK_HIP(hipFree(dstack));
    CHECK_HIP(hipFree(dlast));
    CHECK_HIP(hipFree(dadd));
    CHECK_HIP(hipFree(dnw));
    CHECK_HIP(hipFree(dq));
    CHECK_HIP(hipFree(dout_bf16));
    CHECK_HIP(hipFree(dout_fp32));
}

static void test_attn_res_general_inv_rms() {
    auto run_case = [](const char* label, int T, int D, int num_stack) {
        std::mt19937 rng(810 + D + num_stack);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        const int stack_stride = T * D, num_q = 1;
        const int N = num_stack + 1;
        const float eps = 1e-6f;

        std::vector<__hip_bfloat16> hstack(num_stack * stack_stride);
        std::vector<__hip_bfloat16> hlast(T * D), hnw(D);
        std::vector<float> hq(D);
        for (int n = 0; n < num_stack; ++n) {
            float sc = (n % 2 == 0) ? 0.2f : (float)(2 << (n % 4));
            for (int i = 0; i < stack_stride; ++i) hstack[n * stack_stride + i] = h_f2bf(dist(rng) * sc);
        }
        for (auto& v : hlast) v = h_f2bf(dist(rng) * 12.0f);
        for (auto& v : hnw) v = h_f2bf(0.8f + 0.2f * dist(rng));
        for (auto& v : hq) v = dist(rng);

        std::vector<float> ref_bf16(T * D, 0.0f);
        std::vector<float> ref_fp32(T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            std::vector<std::vector<float>> vals(N, std::vector<float>(D));
            std::vector<float> inv_rms(N);
            for (int n = 0; n < N; ++n) {
                float ss = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float v = (n < num_stack)
                        ? h_bf2f(hstack[n * stack_stride + t * D + d])
                        : h_bf2f(hlast[t * D + d]);
                    vals[n][d] = v;
                    ss += v * v;
                }
                inv_rms[n] = 1.0f / std::sqrt(ss / D + 1e-6f);
            }
            std::vector<float> scores(N);
            float max_s = -1e30f;
            for (int n = 0; n < N; ++n) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += vals[n][d] * hq[d];
                scores[n] = dot * inv_rms[n];
                max_s = std::max(max_s, scores[n]);
            }
            float sum_e = 0.0f;
            for (int n = 0; n < N; ++n) {
                scores[n] = std::exp(scores[n] - max_s);
                sum_e += scores[n];
            }
            float out_ss = 0.0f;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int n = 0; n < N; ++n) acc += (scores[n] / sum_e) * inv_rms[n] * vals[n][d];
                ref_fp32[t * D + d] = acc;
                out_ss += acc * acc;
            }
            float rstd = 1.0f / std::sqrt(out_ss / D + eps);
            for (int d = 0; d < D; ++d) {
                ref_bf16[t * D + d] = h_bf2f(h_f2bf(ref_fp32[t * D + d] * rstd * h_bf2f(hnw[d])));
            }
        }

        __hip_bfloat16 *dstack, *dlast, *dnw, *dout_bf16;
        float *dq, *dout_fp32;
        CHECK_HIP(hipMalloc(&dstack, hstack.size() * 2));
        CHECK_HIP(hipMalloc(&dlast, hlast.size() * 2));
        CHECK_HIP(hipMalloc(&dnw, hnw.size() * 2));
        CHECK_HIP(hipMalloc(&dq, hq.size() * 4));
        CHECK_HIP(hipMalloc(&dout_bf16, T * D * 2));
        CHECK_HIP(hipMalloc(&dout_fp32, T * D * 4));
        CHECK_HIP(hipMemcpy(dstack, hstack.data(), hstack.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dlast, hlast.data(), hlast.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dnw, hnw.data(), hnw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));

        ink::launch_attn_res(dstack, num_stack, stack_stride, dlast, nullptr, dq, num_q, dnw,
                             dout_bf16, nullptr, T, D, eps, nullptr);
        ink::launch_attn_res(dstack, num_stack, stack_stride, dlast, nullptr, dq, num_q, nullptr,
                             nullptr, dout_fp32, T, D, eps, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<__hip_bfloat16> ho_bf16(T * D);
        std::vector<float> ho_fp32(T * D);
        CHECK_HIP(hipMemcpy(ho_bf16.data(), dout_bf16, ho_bf16.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(ho_fp32.data(), dout_fp32, ho_fp32.size() * 4, hipMemcpyDeviceToHost));
        std::vector<float> got_bf16(T * D);
        for (size_t i = 0; i < ho_bf16.size(); ++i) got_bf16[i] = h_bf2f(ho_bf16[i]);
        std::string bname = std::string(label) + "_bf16";
        std::string fname = std::string(label) + "_fp32";
        check_close(bname.c_str(), got_bf16, ref_bf16, 2e-2f);
        check_close(fname.c_str(), ho_fp32, ref_fp32, 2e-2f);

        CHECK_HIP(hipFree(dstack));
        CHECK_HIP(hipFree(dlast));
        CHECK_HIP(hipFree(dnw));
        CHECK_HIP(hipFree(dq));
        CHECK_HIP(hipFree(dout_bf16));
        CHECK_HIP(hipFree(dout_fp32));
    };
    run_case("attn_res_general_vec4", 2, 256, 8);
    run_case("attn_res_general_scalar", 2, 250, 3);
}

static void test_qrgs_and_kv_sconv_prep_fused() {
    std::mt19937 rng(706);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int T = 4, n_heads = 8, n_kv_heads = 2, head_dim = 128, d_rel = 16, rel_extent = 1024;
    const int cache_cap = 32;
    const int q_dim = n_heads * head_dim;
    const int r_dim = n_heads * d_rel;
    const int qrgs_stride = q_dim + r_dim + q_dim + n_heads;
    const int kv_dim = n_kv_heads * head_dim;
    const float qk_clip = 22.62741699f, rel_clip = 8.0f, eps = 1e-6f;

    std::vector<__hip_bfloat16> hqrgs(T * qrgs_stride), hqs(q_dim), hrs(r_dim);
    std::vector<__hip_bfloat16> hrel_proj(d_rel * rel_extent);
    for (auto& v : hqrgs) v = h_f2bf(dist(rng));
    for (auto& v : hqs) v = h_f2bf(0.8f + 0.2f * dist(rng));
    for (auto& v : hrs) v = h_f2bf(0.8f + 0.2f * dist(rng));
    for (auto& v : hrel_proj) v = h_f2bf(0.2f * dist(rng));

    __hip_bfloat16 *dqrgs, *dqs, *drs, *drel_proj;
    __hip_bfloat16 *dQ_f, *dG_f, *dS_f, *dRel_f;
    CHECK_HIP(hipMalloc(&dqrgs, hqrgs.size() * 2));
    CHECK_HIP(hipMalloc(&dqs, hqs.size() * 2));
    CHECK_HIP(hipMalloc(&drs, hrs.size() * 2));
    CHECK_HIP(hipMalloc(&drel_proj, hrel_proj.size() * 2));
    CHECK_HIP(hipMalloc(&dQ_f, T * q_dim * 2));
    CHECK_HIP(hipMalloc(&dG_f, T * q_dim * 2));
    CHECK_HIP(hipMalloc(&dS_f, T * n_heads * 2));
    CHECK_HIP(hipMalloc(&dRel_f, T * n_heads * rel_extent * 2));
    CHECK_HIP(hipMemcpy(dqrgs, hqrgs.data(), hqrgs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dqs, hqs.data(), hqs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drs, hrs.data(), hrs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel_proj, hrel_proj.data(), hrel_proj.size() * 2, hipMemcpyHostToDevice));

    ink::launch_qrgs_prep_rel_fused(dqrgs, dqs, drs, drel_proj,
                                    dQ_f, dG_f, dS_f, dRel_f,
                                    5, nullptr, T, true,
                                    n_heads, d_rel, rel_extent,
                                    qk_clip, rel_clip, 8192.0f, 0.1f, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<__hip_bfloat16> hQ_f(T * q_dim), hRel_f(T * n_heads * rel_extent);
    CHECK_HIP(hipMemcpy(hQ_f.data(), dQ_f, hQ_f.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hRel_f.data(), dRel_f, hRel_f.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> ref_Q(T * q_dim), ref_Rel(T * n_heads * rel_extent);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            float qss = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float v = h_bf2f(hqrgs[t * qrgs_stride + h * head_dim + d]) * h_bf2f(hqs[h * head_dim + d]);
                qss += v * v;
            }
            float qsc = std::min(1.0f, qk_clip / (std::sqrt(qss) + 1e-6f));
            for (int d = 0; d < head_dim; ++d) {
                float v = h_bf2f(hqrgs[t * qrgs_stride + h * head_dim + d]) * h_bf2f(hqs[h * head_dim + d]);
                ref_Q[(t * n_heads + h) * head_dim + d] = v * qsc;
            }
            float rss = 0.0f;
            std::vector<float> rv(d_rel);
            for (int d = 0; d < d_rel; ++d) {
                float v = h_bf2f(hqrgs[t * qrgs_stride + q_dim + h * d_rel + d]) * h_bf2f(hrs[h * d_rel + d]);
                rv[d] = v;
                rss += v * v;
            }
            float rsc = std::min(1.0f, rel_clip / (std::sqrt(rss) + 1e-6f));
            for (int d = 0; d < d_rel; ++d) rv[d] = h_bf2f(h_f2bf(rv[d] * rsc));
            for (int e = 0; e < rel_extent; ++e) {
                float dot = 0.0f;
                for (int d = 0; d < d_rel; ++d) {
                    dot += rv[d] * h_bf2f(hrel_proj[d * rel_extent + e]);
                }
                ref_Rel[(t * n_heads + h) * rel_extent + e] = dot;
            }
        }
    }
    std::vector<float> got_Q(hQ_f.size()), got_Rel(hRel_f.size());
    for (size_t i = 0; i < hQ_f.size(); ++i) got_Q[i] = h_bf2f(hQ_f[i]);
    for (size_t i = 0; i < hRel_f.size(); ++i) got_Rel[i] = h_bf2f(hRel_f[i]);
    check_close("qrgs_prep_rel_fused_Q", got_Q, ref_Q, 2e-2f);
    check_close("qrgs_prep_rel_fused_rel", got_Rel, ref_Rel, 3e-2f);

    CHECK_HIP(hipFree(dqrgs));
    CHECK_HIP(hipFree(dqs));
    CHECK_HIP(hipFree(drs));
    CHECK_HIP(hipFree(drel_proj));
    CHECK_HIP(hipFree(dQ_f));
    CHECK_HIP(hipFree(dG_f));
    CHECK_HIP(hipFree(dS_f));
    CHECK_HIP(hipFree(dRel_f));

    std::vector<__hip_bfloat16> hkv(T * 2 * kv_dim), hwk(kv_dim * 4), hwv(kv_dim * 4);
    std::vector<__hip_bfloat16> hsk(3 * kv_dim), hsv(3 * kv_dim);
    for (auto& v : hkv) v = h_f2bf(dist(rng));
    for (auto& v : hwk) v = h_f2bf(dist(rng));
    for (auto& v : hwv) v = h_f2bf(dist(rng));
    for (auto& v : hsk) v = h_f2bf(dist(rng));
    for (auto& v : hsv) v = h_f2bf(dist(rng));

    __hip_bfloat16 *dkv, *dwk, *dwv, *dsk_f, *dsv_f, *dsk_r, *dsv_r;
    __hip_bfloat16 *dk_tmp, *dv_tmp, *dok_r, *dov_r;
    __hip_bfloat16 *dkc_f, *dvc_f, *dkc_r, *dvc_r, *dsnap_k_f, *dsnap_v_f, *dsnap_k_r, *dsnap_v_r;
    CHECK_HIP(hipMalloc(&dkv, hkv.size() * 2));
    CHECK_HIP(hipMalloc(&dwk, hwk.size() * 2));
    CHECK_HIP(hipMalloc(&dwv, hwv.size() * 2));
    CHECK_HIP(hipMalloc(&dsk_f, hsk.size() * 2));
    CHECK_HIP(hipMalloc(&dsv_f, hsv.size() * 2));
    CHECK_HIP(hipMalloc(&dsk_r, hsk.size() * 2));
    CHECK_HIP(hipMalloc(&dsv_r, hsv.size() * 2));
    CHECK_HIP(hipMalloc(&dk_tmp, T * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dv_tmp, T * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dok_r, T * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dov_r, T * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dkc_f, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dvc_f, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dkc_r, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dvc_r, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dsnap_k_f, T * 3 * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dsnap_v_f, T * 3 * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dsnap_k_r, T * 3 * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dsnap_v_r, T * 3 * kv_dim * 2));

    CHECK_HIP(hipMemcpy(dkv, hkv.data(), hkv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dwk, hwk.data(), hwk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dwv, hwv.data(), hwv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsk_f, hsk.data(), hsk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsv_f, hsv.data(), hsv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsk_r, hsk.data(), hsk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsv_r, hsv.data(), hsv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dkc_f, 0, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMemset(dvc_f, 0, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMemset(dkc_r, 0, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMemset(dvc_r, 0, cache_cap * kv_dim * 2));

    ink::launch_kv_sconv_prep_fused(dkv, dwk, dsk_f, dwv, dsv_f, dkc_f, dvc_f,
                                    3, nullptr, T, cache_cap, n_kv_heads, head_dim,
                                    qk_clip, eps, nullptr, dsnap_k_f, dsnap_v_f);

    ink::launch_split_kv(dkv, dk_tmp, dv_tmp, T, kv_dim, nullptr);
    ink::launch_sconv_static_kv(dk_tmp, dwk, dsk_r, dok_r,
                                dv_tmp, dwv, dsv_r, dov_r,
                                T, kv_dim, nullptr, dsnap_k_r, dsnap_v_r);
    ink::launch_attn_prep_kv_only(dok_r, dov_r, dkc_r, dvc_r,
                                  3, nullptr, T, cache_cap, true,
                                  n_kv_heads, head_dim, qk_clip, eps, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<__hip_bfloat16> hkc_f(cache_cap * kv_dim), hkc_r(cache_cap * kv_dim);
    std::vector<__hip_bfloat16> hvc_f(cache_cap * kv_dim), hvc_r(cache_cap * kv_dim);
    std::vector<__hip_bfloat16> hsnk_f(T * 3 * kv_dim), hsnk_r(T * 3 * kv_dim);
    CHECK_HIP(hipMemcpy(hkc_f.data(), dkc_f, hkc_f.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hkc_r.data(), dkc_r, hkc_r.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hvc_f.data(), dvc_f, hvc_f.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hvc_r.data(), dvc_r, hvc_r.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsnk_f.data(), dsnap_k_f, hsnk_f.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsnk_r.data(), dsnap_k_r, hsnk_r.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> fk_f(hkc_f.size()), fk_r(hkc_r.size()), fv_f(hvc_f.size()), fv_r(hvc_r.size());
    std::vector<float> fsn_f(hsnk_f.size()), fsn_r(hsnk_r.size());
    for (size_t i = 0; i < hkc_f.size(); ++i) {
        fk_f[i] = h_bf2f(hkc_f[i]); fk_r[i] = h_bf2f(hkc_r[i]);
        fv_f[i] = h_bf2f(hvc_f[i]); fv_r[i] = h_bf2f(hvc_r[i]);
    }
    for (size_t i = 0; i < hsnk_f.size(); ++i) {
        fsn_f[i] = h_bf2f(hsnk_f[i]); fsn_r[i] = h_bf2f(hsnk_r[i]);
    }
    check_close("kv_sconv_prep_fused_K", fk_f, fk_r, 2e-2f);
    check_close("kv_sconv_prep_fused_V", fv_f, fv_r, 2e-2f);
    check_close("kv_sconv_prep_fused_snap", fsn_f, fsn_r, 1e-3f);

    CHECK_HIP(hipFree(dkv));
    CHECK_HIP(hipFree(dwk));
    CHECK_HIP(hipFree(dwv));
    CHECK_HIP(hipFree(dsk_f));
    CHECK_HIP(hipFree(dsv_f));
    CHECK_HIP(hipFree(dsk_r));
    CHECK_HIP(hipFree(dsv_r));
    CHECK_HIP(hipFree(dk_tmp));
    CHECK_HIP(hipFree(dv_tmp));
    CHECK_HIP(hipFree(dok_r));
    CHECK_HIP(hipFree(dov_r));
    CHECK_HIP(hipFree(dkc_f));
    CHECK_HIP(hipFree(dvc_f));
    CHECK_HIP(hipFree(dkc_r));
    CHECK_HIP(hipFree(dvc_r));
    CHECK_HIP(hipFree(dsnap_k_f));
    CHECK_HIP(hipFree(dsnap_v_f));
    CHECK_HIP(hipFree(dsnap_k_r));
    CHECK_HIP(hipFree(dsnap_v_r));
}

static void test_rollback_conv_states_batch() {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int num_slots = 6, B = 4, kv_dim = 256, D = 512, max_steps = 8;
    std::vector<int32_t> slot_ids = {5, 1, 3, 0};
    std::vector<int32_t> acc_lens = {1, 3, 6, 2};

    std::vector<__hip_bfloat16> hk_st(num_slots * 3 * kv_dim, h_f2bf(0.0f));
    std::vector<__hip_bfloat16> hv_st(num_slots * 3 * kv_dim, h_f2bf(0.0f));
    std::vector<__hip_bfloat16> ha_st(num_slots * 3 * D, h_f2bf(0.0f));
    std::vector<__hip_bfloat16> hm_st(num_slots * 3 * D, h_f2bf(0.0f));
    std::vector<__hip_bfloat16> hk_sn(num_slots * max_steps * 3 * kv_dim);
    std::vector<__hip_bfloat16> hv_sn(num_slots * max_steps * 3 * kv_dim);
    std::vector<__hip_bfloat16> ha_sn(num_slots * max_steps * 3 * D);
    std::vector<__hip_bfloat16> hm_sn(num_slots * max_steps * 3 * D);
    for (auto& v : hk_sn) v = h_f2bf(dist(rng));
    for (auto& v : hv_sn) v = h_f2bf(dist(rng));
    for (auto& v : ha_sn) v = h_f2bf(dist(rng));
    for (auto& v : hm_sn) v = h_f2bf(dist(rng));

    __hip_bfloat16 *dk_st, *dv_st, *da_st, *dm_st, *dk_sn, *dv_sn, *da_sn, *dm_sn;
    int32_t *d_acc, *d_slots;
    CHECK_HIP(hipMalloc(&dk_st, hk_st.size() * 2));
    CHECK_HIP(hipMalloc(&dv_st, hv_st.size() * 2));
    CHECK_HIP(hipMalloc(&da_st, ha_st.size() * 2));
    CHECK_HIP(hipMalloc(&dm_st, hm_st.size() * 2));
    CHECK_HIP(hipMalloc(&dk_sn, hk_sn.size() * 2));
    CHECK_HIP(hipMalloc(&dv_sn, hv_sn.size() * 2));
    CHECK_HIP(hipMalloc(&da_sn, ha_sn.size() * 2));
    CHECK_HIP(hipMalloc(&dm_sn, hm_sn.size() * 2));
    CHECK_HIP(hipMalloc(&d_acc, B * 4));
    CHECK_HIP(hipMalloc(&d_slots, B * 4));

    CHECK_HIP(hipMemset(dk_st, 0, hk_st.size() * 2));
    CHECK_HIP(hipMemset(dv_st, 0, hv_st.size() * 2));
    CHECK_HIP(hipMemset(da_st, 0, ha_st.size() * 2));
    CHECK_HIP(hipMemset(dm_st, 0, hm_st.size() * 2));
    CHECK_HIP(hipMemcpy(dk_sn, hk_sn.data(), hk_sn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dv_sn, hv_sn.data(), hv_sn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(da_sn, ha_sn.data(), ha_sn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dm_sn, hm_sn.data(), hm_sn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_acc, acc_lens.data(), B * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_slots, slot_ids.data(), B * 4, hipMemcpyHostToDevice));

    ink::launch_rollback_conv_states_batch(dk_st, dk_sn, dv_st, dv_sn, da_st, da_sn, dm_st, dm_sn,
                                           d_acc, d_slots, B, kv_dim, D, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    CHECK_HIP(hipMemcpy(hk_st.data(), dk_st, hk_st.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hm_st.data(), dm_st, hm_st.size() * 2, hipMemcpyDeviceToHost));

    bool ok = true;
    for (int b = 0; b < B; ++b) {
        int s = slot_ids[b];
        int step = acc_lens[b] - 1;
        for (int i = 0; i < 3 * kv_dim; ++i) {
            if (h_bf2f(hk_st[s * 3 * kv_dim + i]) != h_bf2f(hk_sn[(s * max_steps + step) * 3 * kv_dim + i])) ok = false;
        }
        for (int i = 0; i < 3 * D; ++i) {
            if (h_bf2f(hm_st[s * 3 * D + i]) != h_bf2f(hm_sn[(s * max_steps + step) * 3 * D + i])) ok = false;
        }
    }
    check_true("rollback_conv_states_batch", ok);

    CHECK_HIP(hipFree(dk_st));
    CHECK_HIP(hipFree(dv_st));
    CHECK_HIP(hipFree(da_st));
    CHECK_HIP(hipFree(dm_st));
    CHECK_HIP(hipFree(dk_sn));
    CHECK_HIP(hipFree(dv_sn));
    CHECK_HIP(hipFree(da_sn));
    CHECK_HIP(hipFree(dm_sn));
    CHECK_HIP(hipFree(d_acc));
    CHECK_HIP(hipFree(d_slots));
}

static void test_dflash2_singlepass_topk16_and_indexed() {
    std::mt19937 rng(708);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int M = 16, V = 4096;
    std::vector<float> hlogits(M * V);
    for (auto& v : hlogits) v = dist(rng);
    for (int m = 0; m < M; ++m) {
        int base = 256 + m * 31;
        for (int k = 0; k < 20; ++k) {
            hlogits[m * V + base + k] = 10.0f + (float)(20 - k) * 0.5f;
        }
    }

    float *dlogits, *dtopv;
    int32_t* dtopi;
    CHECK_HIP(hipMalloc(&dlogits, hlogits.size() * 4));
    CHECK_HIP(hipMalloc(&dtopv, M * 16 * 4));
    CHECK_HIP(hipMalloc(&dtopi, M * 16 * 4));
    CHECK_HIP(hipMemcpy(dlogits, hlogits.data(), hlogits.size() * 4, hipMemcpyHostToDevice));
    ink::launch_dflash2_topk16(dlogits, dtopv, dtopi, nullptr, M, V, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> htopi(M * 16);
    std::vector<float> htopv(M * 16);
    CHECK_HIP(hipMemcpy(htopi.data(), dtopi, htopi.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(htopv.data(), dtopv, htopv.size() * 4, hipMemcpyDeviceToHost));

    bool ok_topk = true;
    for (int m = 0; m < M; ++m) {
        int base = 256 + m * 31;
        for (int k = 0; k < 16; ++k) {
            if (htopi[m * 16 + k] != base + k) ok_topk = false;
            float exp_v = 10.0f + (float)(20 - k) * 0.5f;
            if (std::fabs(htopv[m * 16 + k] - exp_v) > 1e-4f) ok_topk = false;
        }
    }
    check_true("dflash2_topk16_singlepass_cluster", ok_topk);

    const int V_ovf = 65536;
    std::vector<float> hovf(V_ovf, -10.0f);
    for (int blk = 0; blk < V_ovf; blk += 1024) {
        for (int j = 0; j < 16; ++j) hovf[blk + j] = 5.0f + (float)(blk + j) * 1e-4f;
    }
    for (int k = 0; k < 16; ++k) hovf[V_ovf - 1024 + k] = 50.0f - (float)k;
    float* dlogits_ovf;
    CHECK_HIP(hipMalloc(&dlogits_ovf, V_ovf * 4));
    CHECK_HIP(hipMemcpy(dlogits_ovf, hovf.data(), V_ovf * 4, hipMemcpyHostToDevice));
    ink::launch_dflash2_topk16(dlogits_ovf, dtopv, dtopi, nullptr, 1, V_ovf, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> hovf_i(16);
    std::vector<float> hovf_v(16);
    CHECK_HIP(hipMemcpy(hovf_i.data(), dtopi, 16 * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hovf_v.data(), dtopv, 16 * 4, hipMemcpyDeviceToHost));
    bool ok_ovf = true;
    for (int k = 0; k < 16; ++k) {
        if (hovf_i[k] != V_ovf - 1024 + k) ok_ovf = false;
        if (std::fabs(hovf_v[k] - (50.0f - (float)k)) > 1e-4f) ok_ovf = false;
    }
    check_true("dflash2_topk16_singlepass_overflow", ok_ovf);
    CHECK_HIP(hipFree(dlogits_ovf));

    const int V_tie = 1024;
    std::vector<float> htie(V_tie, 1.0f);
    float* dlogits_tie;
    CHECK_HIP(hipMalloc(&dlogits_tie, V_tie * 4));
    CHECK_HIP(hipMemcpy(dlogits_tie, htie.data(), V_tie * 4, hipMemcpyHostToDevice));
    ink::launch_dflash2_topk16(dlogits_tie, dtopv, dtopi, nullptr, 1, V_tie, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> htie_i(16);
    CHECK_HIP(hipMemcpy(htie_i.data(), dtopi, 16 * 4, hipMemcpyDeviceToHost));
    bool ok_tie = true;
    for (int k = 0; k < 16; ++k) {
        if (htie_i[k] != k) ok_tie = false;
    }
    check_true("dflash2_topk16_singlepass_all_ties", ok_tie);
    CHECK_HIP(hipFree(dlogits_tie));

    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(dtopv));
    CHECK_HIP(hipFree(dtopi));

    const int T = 4, D = 128, max_aux_rows = 16, aux_stride = max_aux_rows * D;
    std::vector<__hip_bfloat16> haux(4 * aux_stride);
    for (auto& v : haux) v = h_f2bf(dist(rng));
    std::vector<int32_t> hidx = {7, 2, 11, 0};
    __hip_bfloat16 *daux, *dcat;
    int32_t* didx;
    CHECK_HIP(hipMalloc(&daux, haux.size() * 2));
    CHECK_HIP(hipMalloc(&dcat, T * 4 * D * 2));
    CHECK_HIP(hipMalloc(&didx, T * 4));
    CHECK_HIP(hipMemcpy(daux, haux.data(), haux.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(didx, hidx.data(), T * 4, hipMemcpyHostToDevice));

    ink::launch_dflash2_concat_taps_indexed(daux, aux_stride, didx, dcat, T, D, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<__hip_bfloat16> hcat(T * 4 * D);
    CHECK_HIP(hipMemcpy(hcat.data(), dcat, hcat.size() * 2, hipMemcpyDeviceToHost));
    bool ok_cat = true;
    for (int t = 0; t < T; ++t) {
        for (int tap = 0; tap < 4; ++tap) {
            for (int d = 0; d < D; ++d) {
                if (h_bf2f(hcat[t * 4 * D + tap * D + d]) != h_bf2f(haux[tap * aux_stride + hidx[t] * D + d])) ok_cat = false;
            }
        }
    }
    check_true("dflash2_concat_taps_indexed", ok_cat);
    CHECK_HIP(hipFree(daux));
    CHECK_HIP(hipFree(dcat));
    CHECK_HIP(hipFree(didx));

    const int kv_heads = 2, head_dim = 64, kv_cap = 16, n_slots = 4;
    std::vector<__hip_bfloat16> hK(T * kv_heads * head_dim), hV(T * kv_heads * head_dim), hkn(head_dim, h_f2bf(1.0f));
    for (auto& v : hK) v = h_f2bf(dist(rng));
    for (auto& v : hV) v = h_f2bf(dist(rng));
    std::vector<int32_t> hslots = {3, 0, 2, 1}, hpos = {4, 7, 1, 9};

    __hip_bfloat16 *dK, *dV, *dkn, *dkpool, *dvpool;
    int32_t *dslots, *dpos;
    CHECK_HIP(hipMalloc(&dK, hK.size() * 2));
    CHECK_HIP(hipMalloc(&dV, hV.size() * 2));
    CHECK_HIP(hipMalloc(&dkn, hkn.size() * 2));
    CHECK_HIP(hipMalloc(&dkpool, n_slots * kv_cap * kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dvpool, n_slots * kv_cap * kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dslots, T * 4));
    CHECK_HIP(hipMalloc(&dpos, T * 4));
    CHECK_HIP(hipMemcpy(dK, hK.data(), hK.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dV, hV.data(), hV.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dkn, hkn.data(), hkn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dslots, hslots.data(), T * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dpos, hpos.data(), T * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dkpool, 0, n_slots * kv_cap * kv_heads * head_dim * 2));
    CHECK_HIP(hipMemset(dvpool, 0, n_slots * kv_cap * kv_heads * head_dim * 2));

    ink::launch_dflash2_k_norm_rope_indexed(dK, dkn, dpos, T, kv_heads, head_dim, 10000.0f, 1e-6f, nullptr);
    ink::launch_dflash2_write_ctx_kv_indexed(dK, dV, dkpool, dvpool, dslots, dpos, T, kv_cap, kv_heads, head_dim, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<__hip_bfloat16> hK_after(hK.size()), hkpool(n_slots * kv_cap * kv_heads * head_dim), hvpool(n_slots * kv_cap * kv_heads * head_dim);
    CHECK_HIP(hipMemcpy(hK_after.data(), dK, hK_after.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hkpool.data(), dkpool, hkpool.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hvpool.data(), dvpool, hvpool.size() * 2, hipMemcpyDeviceToHost));

    bool ok_idx_kv = true;
    for (int t = 0; t < T; ++t) {
        size_t dst_off = ((size_t)hslots[t] * kv_cap + hpos[t]) * kv_heads * head_dim;
        for (int i = 0; i < kv_heads * head_dim; ++i) {
            if (h_bf2f(hkpool[dst_off + i]) != h_bf2f(hK_after[t * kv_heads * head_dim + i])) ok_idx_kv = false;
            if (h_bf2f(hvpool[dst_off + i]) != h_bf2f(hV[t * kv_heads * head_dim + i])) ok_idx_kv = false;
        }
    }
    check_true("dflash2_k_norm_rope_and_write_ctx_kv_indexed", ok_idx_kv);

    CHECK_HIP(hipFree(dK));
    CHECK_HIP(hipFree(dV));
    CHECK_HIP(hipFree(dkn));
    CHECK_HIP(hipFree(dkpool));
    CHECK_HIP(hipFree(dvpool));
    CHECK_HIP(hipFree(dslots));
    CHECK_HIP(hipFree(dpos));
}

static void test_moe_fp8_mfma_and_reduce(bool is_gfx950) {
    std::mt19937 rng(901);
    std::uniform_real_distribution<float> fdist(-0.4f, 0.4f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::uniform_int_distribution<int> scdist(52, 64);
    std::uniform_int_distribution<int> e8dist(125, 128);

    const int T = 16, D = 256, inter = 128, E = 4, K = 2;
    const int TK = T * K;
    const int m_tile = 64;
    const int max_tiles = (TK + m_tile - 1) / m_tile + E;
    const float gate_cap = 4.0f, up_cap = 25.0f;

    std::vector<__hip_bfloat16> hx(T * D);
    for (auto& v : hx) v = h_f2bf(fdist(rng));
    std::vector<int32_t> topk_ids(TK);
    std::vector<float> topk_w(TK);
    for (int t = 0; t < T; ++t) {
        topk_ids[t * K + 0] = t % E;
        topk_ids[t * K + 1] = (t + 1) % E;
        topk_w[t * K + 0] = 0.6f;
        topk_w[t * K + 1] = 0.4f;
    }

    std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 2));
    std::vector<uint8_t> w13_sc(E * 2 * inter * (D / 16));
    std::vector<float> w13_amax = {1.1f, 0.9f, 1.3f, 1.0f};
    float w13_denom = 6.0f;
    std::vector<uint8_t> w2_u8(E * D * (inter / 2));
    std::vector<uint8_t> w2_sc(E * D * (inter / 16));
    std::vector<float> w2_amax = {0.9f, 1.2f, 0.8f, 1.0f};
    float w2_denom = 6.0f;
    for (auto& b : w13_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w13_sc) b = (uint8_t)scdist(rng);
    for (auto& b : w2_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w2_sc) b = (uint8_t)scdist(rng);

    std::vector<uint8_t> mx_w13(E * 2 * inter * D);
    std::vector<uint8_t> mx_s13(E * 2 * inter * (D / 32));
    std::vector<uint8_t> mx_w2(E * D * inter);
    std::vector<uint8_t> mx_s2(E * D * (inter / 32));
    for (auto& b : mx_w13) b = (uint8_t)((u8dist(rng) & 0x3F) | ((u8dist(rng) & 1) << 7));
    for (auto& b : mx_s13) b = (uint8_t)e8dist(rng);
    for (auto& b : mx_w2) b = (uint8_t)((u8dist(rng) & 0x3F) | ((u8dist(rng) & 1) << 7));
    for (auto& b : mx_s2) b = (uint8_t)e8dist(rng);

    __hip_bfloat16 *dx, *dout_ref, *dout_got, *d_act_bf16, *d_y_exp_bf16, *d_x_perm;
    int32_t *d_ids, *d_tok_idx, *d_inv_idx, *d_tile_e, *d_tile_off, *d_tile_len, *d_num_tiles;
    float *d_w, *d_g_perm, *d_act_f32, *d_y_f32, *d_a13, *d_d13, *d_a2, *d_d2;
    uint8_t *d_w13, *d_s13, *d_w2, *d_s2, *dm13, *dms13, *dm2, *dms2;
    uint8_t *d_x_fp8, *d_x_sc, *d_act_fp8, *d_act_sc;

    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dout_ref, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dout_got, hx.size() * 2));
    CHECK_HIP(hipMalloc(&d_act_bf16, TK * inter * 2));
    CHECK_HIP(hipMalloc(&d_y_exp_bf16, TK * D * 2));
    CHECK_HIP(hipMalloc(&d_x_perm, TK * D * 2));
    CHECK_HIP(hipMalloc(&d_ids, TK * 4));
    CHECK_HIP(hipMalloc(&d_tok_idx, TK * 4));
    CHECK_HIP(hipMalloc(&d_inv_idx, TK * 4));
    CHECK_HIP(hipMalloc(&d_tile_e, max_tiles * 4));
    CHECK_HIP(hipMalloc(&d_tile_off, max_tiles * 4));
    CHECK_HIP(hipMalloc(&d_tile_len, max_tiles * 4));
    CHECK_HIP(hipMalloc(&d_num_tiles, 4));
    CHECK_HIP(hipMalloc(&d_w, TK * 4));
    CHECK_HIP(hipMalloc(&d_g_perm, TK * 4));
    CHECK_HIP(hipMalloc(&d_act_f32, TK * inter * 4));
    CHECK_HIP(hipMalloc(&d_y_f32, T * D * 4));
    CHECK_HIP(hipMalloc(&d_a13, E * 4));
    CHECK_HIP(hipMalloc(&d_d13, 4));
    CHECK_HIP(hipMalloc(&d_a2, E * 4));
    CHECK_HIP(hipMalloc(&d_d2, 4));
    CHECK_HIP(hipMalloc(&d_w13, w13_u8.size()));
    CHECK_HIP(hipMalloc(&d_s13, w13_sc.size()));
    CHECK_HIP(hipMalloc(&d_w2, w2_u8.size()));
    CHECK_HIP(hipMalloc(&d_s2, w2_sc.size()));
    CHECK_HIP(hipMalloc(&dm13, mx_w13.size()));
    CHECK_HIP(hipMalloc(&dms13, mx_s13.size()));
    CHECK_HIP(hipMalloc(&dm2, mx_w2.size()));
    CHECK_HIP(hipMalloc(&dms2, mx_s2.size()));
    CHECK_HIP(hipMalloc(&d_x_fp8, TK * D));
    CHECK_HIP(hipMalloc(&d_x_sc, TK * (D / 128)));
    CHECK_HIP(hipMalloc(&d_act_fp8, TK * inter));
    CHECK_HIP(hipMalloc(&d_act_sc, TK * (inter / 128)));

    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ids, topk_ids.data(), TK * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, topk_w.data(), TK * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w13, w13_u8.data(), w13_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s13, w13_sc.data(), w13_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a13, w13_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d13, &w13_denom, 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2, w2_u8.data(), w2_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s2, w2_sc.data(), w2_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a2, w2_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d2, &w2_denom, 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dm13, mx_w13.data(), mx_w13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms13, mx_s13.data(), mx_s13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dm2, mx_w2.data(), mx_w2.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms2, mx_s2.data(), mx_s2.size(), hipMemcpyHostToDevice));

    std::vector<__hip_bfloat16> href_bf(T * D), hgot_bf(T * D);
    if (is_gfx950) {
        ink::launch_moe_nvfp4(dx, d_ids, d_w, d_w13, d_s13, d_a13, d_d13,
                              d_w2, d_s2, d_a2, d_d2, d_act_f32, dout_ref,
                              T, D, inter, K, gate_cap, up_cap, nullptr);
        ink::launch_moe_build_tiles_gpu(d_ids, d_w, d_tok_idx, d_g_perm,
                                        d_tile_e, d_tile_off, d_tile_len, d_num_tiles,
                                        T, K, E, m_tile, nullptr, d_inv_idx);
        ink::launch_gather_bf16_to_fp8_128(dx, d_tok_idx, d_x_fp8, d_x_sc, TK, D, nullptr);
        ink::launch_moe_nvfp4_grouped_fp8_mfma(
            d_x_fp8, d_x_sc, d_g_perm,
            d_tile_e, d_tile_off, d_tile_len, d_num_tiles, max_tiles,
            d_w13, d_s13, d_a13, d_d13,
            d_w2, d_s2, d_a2, d_d2,
            d_act_bf16, d_act_fp8, d_act_sc, d_y_exp_bf16,
            TK, D, inter, gate_cap, up_cap, nullptr);
        ink::launch_moe_reduce_topk_bf16(d_y_exp_bf16, d_inv_idx, dout_got, T, D, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        CHECK_HIP(hipMemcpy(href_bf.data(), dout_ref, href_bf.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hgot_bf.data(), dout_got, hgot_bf.size() * 2, hipMemcpyDeviceToHost));
        double num_nv = 0.0, den_nv = 0.0;
        for (int i = 0; i < T * D; ++i) {
            double r = h_bf2f(href_bf[i]);
            double g = h_bf2f(hgot_bf[i]);
            num_nv += (r - g) * (r - g);
            den_nv += r * r;
        }
        double rel_nv = std::sqrt(num_nv / std::max(den_nv, 1e-12));
        check_true("moe_nvfp4_grouped_fp8_mfma_rel_err", rel_nv < 0.08);
    }

    ink::launch_moe_mxfp8(dx, d_ids, d_w, dm13, dms13, dm2, dms2, d_act_f32, dout_ref,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(href_bf.data(), dout_ref, href_bf.size() * 2, hipMemcpyDeviceToHost));
    if (is_gfx950) {
        ink::launch_moe_mxfp8_grouped_fp8_mfma(
            d_x_fp8, d_x_sc, d_g_perm,
            d_tile_e, d_tile_off, d_tile_len, d_num_tiles, max_tiles,
            dm13, dms13, dm2, dms2,
            d_act_bf16, d_act_fp8, d_act_sc, d_y_exp_bf16,
            TK, D, inter, gate_cap, up_cap, nullptr);
        ink::launch_moe_reduce_topk_bf16(d_y_exp_bf16, d_inv_idx, dout_got, T, D, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        CHECK_HIP(hipMemcpy(hgot_bf.data(), dout_got, hgot_bf.size() * 2, hipMemcpyDeviceToHost));
        double num_mx = 0.0, den_mx = 0.0;
        for (int i = 0; i < T * D; ++i) {
            double r = h_bf2f(href_bf[i]);
            double g = h_bf2f(hgot_bf[i]);
            num_mx += (r - g) * (r - g);
            den_mx += r * r;
        }
        double rel_mx = std::sqrt(num_mx / std::max(den_mx, 1e-12));
        check_true("moe_mxfp8_grouped_fp8_mfma_rel_err", rel_mx < 0.08);
    }

    const int m_tile16 = 16;
    const int max_tiles16 = (TK + m_tile16 - 1) / m_tile16 + E;
    int32_t *d_te16, *d_to16, *d_tl16;
    CHECK_HIP(hipMalloc(&d_te16, max_tiles16 * 4));
    CHECK_HIP(hipMalloc(&d_to16, max_tiles16 * 4));
    CHECK_HIP(hipMalloc(&d_tl16, max_tiles16 * 4));
    ink::launch_moe_build_tiles_gpu(d_ids, d_w, d_tok_idx, d_g_perm,
                                    d_te16, d_to16, d_tl16, d_num_tiles,
                                    T, K, E, m_tile16, nullptr);
    ink::launch_gather_bf16(dx, d_tok_idx, d_x_perm, TK, D, nullptr);
    CHECK_HIP(hipMemset(d_y_f32, 0, T * D * 4));
    ink::launch_moe_mxfp8_grouped_smallm(
        d_x_perm, d_tok_idx, d_g_perm,
        d_te16, d_to16, d_tl16, d_num_tiles, max_tiles16,
        dm13, dms13, dm2, dms2,
        d_act_bf16, d_y_f32,
        D, inter, gate_cap, up_cap, nullptr);
    ink::launch_fp32_to_bf16(d_y_f32, dout_got, T * D, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    CHECK_HIP(hipMemcpy(hgot_bf.data(), dout_got, hgot_bf.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> ref_sm(T * D), got_sm(T * D);
    for (int i = 0; i < T * D; ++i) {
        ref_sm[i] = h_bf2f(href_bf[i]);
        got_sm[i] = h_bf2f(hgot_bf[i]);
    }
    check_close("moe_mxfp8_grouped_smallm_mfma16", got_sm, ref_sm, 2e-1f);

    CHECK_HIP(hipFree(d_te16));
    CHECK_HIP(hipFree(d_to16));
    CHECK_HIP(hipFree(d_tl16));
    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dout_ref));
    CHECK_HIP(hipFree(dout_got));
    CHECK_HIP(hipFree(d_act_bf16));
    CHECK_HIP(hipFree(d_y_exp_bf16));
    CHECK_HIP(hipFree(d_x_perm));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_tok_idx));
    CHECK_HIP(hipFree(d_inv_idx));
    CHECK_HIP(hipFree(d_tile_e));
    CHECK_HIP(hipFree(d_tile_off));
    CHECK_HIP(hipFree(d_tile_len));
    CHECK_HIP(hipFree(d_num_tiles));
    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_g_perm));
    CHECK_HIP(hipFree(d_act_f32));
    CHECK_HIP(hipFree(d_y_f32));
    CHECK_HIP(hipFree(d_a13));
    CHECK_HIP(hipFree(d_d13));
    CHECK_HIP(hipFree(d_a2));
    CHECK_HIP(hipFree(d_d2));
    CHECK_HIP(hipFree(d_w13));
    CHECK_HIP(hipFree(d_s13));
    CHECK_HIP(hipFree(d_w2));
    CHECK_HIP(hipFree(d_s2));
    CHECK_HIP(hipFree(dm13));
    CHECK_HIP(hipFree(dms13));
    CHECK_HIP(hipFree(dm2));
    CHECK_HIP(hipFree(dms2));
    CHECK_HIP(hipFree(d_x_fp8));
    CHECK_HIP(hipFree(d_x_sc));
    CHECK_HIP(hipFree(d_act_fp8));
    CHECK_HIP(hipFree(d_act_sc));
}

static void test_nvfp4_gemv_dual() {
    std::mt19937 rng(902);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::uniform_int_distribution<int> scdist(48, 68);

    const int M = 4, K = 512, N1 = 192, N2 = 128;
    std::vector<__hip_bfloat16> hx(M * K);
    for (auto& v : hx) v = h_f2bf(fdist(rng));
    std::vector<uint8_t> w1(N1 * (K / 2)), s1(N1 * (K / 16));
    std::vector<uint8_t> w2(N2 * (K / 2)), s2(N2 * (K / 16));
    for (auto& b : w1) b = (uint8_t)u8dist(rng);
    for (auto& b : s1) b = (uint8_t)scdist(rng);
    for (auto& b : w2) b = (uint8_t)u8dist(rng);
    for (auto& b : s2) b = (uint8_t)scdist(rng);

    __hip_bfloat16 *dx, *dy1_ref, *dy2_ref, *dy1_got, *dy2_got;
    uint8_t *dw1, *ds1, *dw2, *ds2;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dy1_ref, M * N1 * 2));
    CHECK_HIP(hipMalloc(&dy2_ref, M * N2 * 2));
    CHECK_HIP(hipMalloc(&dy1_got, M * N1 * 2));
    CHECK_HIP(hipMalloc(&dy2_got, M * N2 * 2));
    CHECK_HIP(hipMalloc(&dw1, w1.size()));
    CHECK_HIP(hipMalloc(&ds1, s1.size()));
    CHECK_HIP(hipMalloc(&dw2, w2.size()));
    CHECK_HIP(hipMalloc(&ds2, s2.size()));

    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw1, w1.data(), w1.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds1, s1.data(), s1.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw2, w2.data(), w2.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds2, s2.data(), s2.size(), hipMemcpyHostToDevice));

    ink::launch_nvfp4_gemv(dx, dw1, ds1, dy1_ref, M, N1, K, nullptr);
    ink::launch_nvfp4_gemv(dx, dw2, ds2, dy2_ref, M, N2, K, nullptr);
    ink::launch_nvfp4_gemv_dual(dx, dw1, ds1, dy1_got, N1, dw2, ds2, dy2_got, N2, M, K, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<__hip_bfloat16> hy1r(M * N1), hy1g(M * N1), hy2r(M * N2), hy2g(M * N2);
    CHECK_HIP(hipMemcpy(hy1r.data(), dy1_ref, hy1r.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy1g.data(), dy1_got, hy1g.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy2r.data(), dy2_ref, hy2r.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy2g.data(), dy2_got, hy2g.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> f1r(M * N1), f1g(M * N1), f2r(M * N2), f2g(M * N2);
    for (int i = 0; i < M * N1; ++i) { f1r[i] = h_bf2f(hy1r[i]); f1g[i] = h_bf2f(hy1g[i]); }
    for (int i = 0; i < M * N2; ++i) { f2r[i] = h_bf2f(hy2r[i]); f2g[i] = h_bf2f(hy2g[i]); }
    check_close("nvfp4_gemv_dual_y1", f1g, f1r, 1e-2f);
    check_close("nvfp4_gemv_dual_y2", f2g, f2r, 1e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dy1_ref));
    CHECK_HIP(hipFree(dy2_ref));
    CHECK_HIP(hipFree(dy1_got));
    CHECK_HIP(hipFree(dy2_got));
    CHECK_HIP(hipFree(dw1));
    CHECK_HIP(hipFree(ds1));
    CHECK_HIP(hipFree(dw2));
    CHECK_HIP(hipFree(ds2));
}

static void test_dflash2_topk16_part_merge_large_v() {
    std::mt19937 rng(903);
    std::uniform_real_distribution<float> fdist(-5.0f, 5.0f);
    const int M = 4, V = 65536;
    std::vector<float> hlogits(M * V);
    for (int m = 0; m < M; ++m) {
        for (int v = 0; v < V; ++v) hlogits[m * V + v] = fdist(rng);
        for (int k = 0; k < 16; ++k) {
            int pos = (m * 9973 + k * 3571 + 17) % V;
            hlogits[m * V + pos] = 20.0f - (float)k * 0.5f;
        }
    }

    float* dlogits;
    int32_t* d_ids;
    float* d_vals;
    CHECK_HIP(hipMalloc(&dlogits, hlogits.size() * 4));
    CHECK_HIP(hipMalloc(&d_ids, M * 16 * 4));
    CHECK_HIP(hipMalloc(&d_vals, M * 16 * 4));
    CHECK_HIP(hipMemcpy(dlogits, hlogits.data(), hlogits.size() * 4, hipMemcpyHostToDevice));

    ink::launch_dflash2_topk16(dlogits, d_vals, d_ids, nullptr, M, V, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<int32_t> got_ids(M * 16);
    std::vector<float> got_vals(M * 16);
    CHECK_HIP(hipMemcpy(got_ids.data(), d_ids, got_ids.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(got_vals.data(), d_vals, got_vals.size() * 4, hipMemcpyDeviceToHost));

    bool ok = true;
    for (int m = 0; m < M; ++m) {
        std::vector<std::pair<float, int>> pairs(V);
        for (int v = 0; v < V; ++v) pairs[v] = {hlogits[m * V + v], v};
        std::partial_sort(pairs.begin(), pairs.begin() + 16, pairs.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        for (int k = 0; k < 16; ++k) {
            if (got_ids[m * 16 + k] != pairs[k].second ||
                std::fabs(got_vals[m * 16 + k] - pairs[k].first) > 1e-4f) {
                ok = false;
            }
        }
    }
    check_true("dflash2_topk16_part_merge_large_v", ok);

    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_vals));
}

static void test_wave4_fused_kernels() {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    {
        const int N0 = 128, N1 = 64, N2 = 64, K = 256;
        std::vector<__hip_bfloat16> hx0(K), hx1(K), hx2(K);
        std::vector<__hip_bfloat16> hw0(N0 * K), hw1(N1 * K), hw2(N2 * K);
        for (auto& v : hx0) v = h_f2bf(dist(rng));
        for (auto& v : hx1) v = h_f2bf(dist(rng));
        for (auto& v : hx2) v = h_f2bf(dist(rng));
        for (auto& v : hw0) v = h_f2bf(dist(rng));
        for (auto& v : hw1) v = h_f2bf(dist(rng));
        for (auto& v : hw2) v = h_f2bf(dist(rng));

        __hip_bfloat16 *dx0, *dx1, *dx2, *dw0, *dw1, *dw2;
        __hip_bfloat16 *dy0_a, *dy1_a, *dy2_a, *dy0_b, *dy1_b, *dy2_b;
        uint8_t *dw0_q, *dw0_s, *dw1_q, *dw1_s, *dw2_q, *dw2_s;
        CHECK_HIP(hipMalloc(&dx0, K * 2));
        CHECK_HIP(hipMalloc(&dx1, K * 2));
        CHECK_HIP(hipMalloc(&dx2, K * 2));
        CHECK_HIP(hipMalloc(&dw0, N0 * K * 2));
        CHECK_HIP(hipMalloc(&dw1, N1 * K * 2));
        CHECK_HIP(hipMalloc(&dw2, N2 * K * 2));
        CHECK_HIP(hipMalloc(&dy0_a, N0 * 2));
        CHECK_HIP(hipMalloc(&dy1_a, N1 * 2));
        CHECK_HIP(hipMalloc(&dy2_a, N2 * 2));
        CHECK_HIP(hipMalloc(&dy0_b, N0 * 2));
        CHECK_HIP(hipMalloc(&dy1_b, N1 * 2));
        CHECK_HIP(hipMalloc(&dy2_b, N2 * 2));
        CHECK_HIP(hipMalloc(&dw0_q, (size_t)N0 * (K >> 1)));
        CHECK_HIP(hipMalloc(&dw0_s, (size_t)N0 * (K >> 4)));
        CHECK_HIP(hipMalloc(&dw1_q, (size_t)N1 * (K >> 1)));
        CHECK_HIP(hipMalloc(&dw1_s, (size_t)N1 * (K >> 4)));
        CHECK_HIP(hipMalloc(&dw2_q, (size_t)N2 * (K >> 1)));
        CHECK_HIP(hipMalloc(&dw2_s, (size_t)N2 * (K >> 4)));
        CHECK_HIP(hipMemcpy(dx0, hx0.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dx1, hx1.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dx2, hx2.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw0, hw0.data(), N0 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw1, hw1.data(), N1 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw2, hw2.data(), N2 * K * 2, hipMemcpyHostToDevice));

        ink::launch_quantize_bf16_to_nvfp4(dw0, dw0_q, dw0_s, N0, K, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(dw1, dw1_q, dw1_s, N1, K, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(dw2, dw2_q, dw2_s, N2, K, nullptr);

        ink::launch_nvfp4_gemv(dx0, dw0_q, dw0_s, dy0_a, 1, N0, K, nullptr);
        ink::launch_nvfp4_gemv(dx1, dw1_q, dw1_s, dy1_a, 1, N1, K, nullptr);
        ink::launch_nvfp4_gemv(dx2, dw2_q, dw2_s, dy2_a, 1, N2, K, nullptr);
        ink::launch_nvfp4_gemv_triple(
            dx0, dw0_q, dw0_s, dy0_b, N0,
            dx1, dw1_q, dw1_s, dy1_b, N1,
            dx2, dw2_q, dw2_s, dy2_b, N2, 1, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        auto cmp_bf16 = [](const char* name, __hip_bfloat16* da, __hip_bfloat16* db, int n) {
            std::vector<__hip_bfloat16> ha(n), hb(n);
            CHECK_HIP(hipMemcpy(ha.data(), da, n * 2, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hb.data(), db, n * 2, hipMemcpyDeviceToHost));
            std::vector<float> fa(n), fb(n);
            for (int i = 0; i < n; ++i) { fa[i] = h_bf2f(ha[i]); fb[i] = h_bf2f(hb[i]); }
            check_close(name, fb, fa, 1e-3f);
        };
        cmp_bf16("nvfp4_gemv_triple_y0", dy0_a, dy0_b, N0);
        cmp_bf16("nvfp4_gemv_triple_y1", dy1_a, dy1_b, N1);
        cmp_bf16("nvfp4_gemv_triple_y2", dy2_a, dy2_b, N2);

        std::vector<__hip_bfloat16> hcw(N0 * 4), hcs(3 * N0);
        for (auto& v : hcw) v = h_f2bf(dist(rng));
        for (auto& v : hcs) v = h_f2bf(dist(rng));
        __hip_bfloat16 *dcw, *dcs_a, *dcs_b, *dout_a, *dout_b;
        CHECK_HIP(hipMalloc(&dcw, hcw.size() * 2));
        CHECK_HIP(hipMalloc(&dcs_a, hcs.size() * 2));
        CHECK_HIP(hipMalloc(&dcs_b, hcs.size() * 2));
        CHECK_HIP(hipMalloc(&dout_a, N0 * 2));
        CHECK_HIP(hipMalloc(&dout_b, N0 * 2));
        CHECK_HIP(hipMemcpy(dcw, hcw.data(), hcw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dcs_a, hcs.data(), hcs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dcs_b, hcs.data(), hcs.size() * 2, hipMemcpyHostToDevice));

        ink::launch_sconv_static(dy0_a, dcw, dcs_a, dout_a, 1, N0, nullptr, nullptr);
        ink::launch_nvfp4_gemv(dx0, dw0_q, dw0_s, dout_b, 1, N0, K, nullptr, dcw, dcs_b);
        CHECK_HIP(hipDeviceSynchronize());
        cmp_bf16("nvfp4_gemv_fused_sconv_out", dout_a, dout_b, N0);
        cmp_bf16("nvfp4_gemv_fused_sconv_state", dcs_a, dcs_b, 3 * N0);

        CHECK_HIP(hipFree(dcw));
        CHECK_HIP(hipFree(dcs_a));
        CHECK_HIP(hipFree(dcs_b));
        CHECK_HIP(hipFree(dout_a));
        CHECK_HIP(hipFree(dout_b));
        CHECK_HIP(hipFree(dx0));
        CHECK_HIP(hipFree(dx1));
        CHECK_HIP(hipFree(dx2));
        CHECK_HIP(hipFree(dw0));
        CHECK_HIP(hipFree(dw1));
        CHECK_HIP(hipFree(dw2));
        CHECK_HIP(hipFree(dy0_a));
        CHECK_HIP(hipFree(dy1_a));
        CHECK_HIP(hipFree(dy2_a));
        CHECK_HIP(hipFree(dy0_b));
        CHECK_HIP(hipFree(dy1_b));
        CHECK_HIP(hipFree(dy2_b));
        CHECK_HIP(hipFree(dw0_q));
        CHECK_HIP(hipFree(dw0_s));
        CHECK_HIP(hipFree(dw1_q));
        CHECK_HIP(hipFree(dw1_s));
        CHECK_HIP(hipFree(dw2_q));
        CHECK_HIP(hipFree(dw2_s));
    }

    {
        const int B = 4, L = 5, D = 256, T = B * L;
        std::vector<__hip_bfloat16> hx(T * D), hw(D * 4), hcs(B * 3 * D), hadd_a(T * D), hadd_b(T * D);
        std::vector<int32_t> hslots = {0, 1, 2, 3};
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hw) v = h_f2bf(dist(rng));
        for (auto& v : hcs) v = h_f2bf(dist(rng));
        for (auto& v : hadd_a) v = h_f2bf(dist(rng));
        for (auto& v : hadd_b) v = h_f2bf(dist(rng));

        __hip_bfloat16 *dx, *dw, *dcs_a, *dcs_b, *da, *db, *dout_a, *dout_b;
        int32_t* dslots;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
        CHECK_HIP(hipMalloc(&dcs_a, hcs.size() * 2));
        CHECK_HIP(hipMalloc(&dcs_b, hcs.size() * 2));
        CHECK_HIP(hipMalloc(&da, hadd_a.size() * 2));
        CHECK_HIP(hipMalloc(&db, hadd_b.size() * 2));
        CHECK_HIP(hipMalloc(&dout_a, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dout_b, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dslots, B * 4));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dcs_a, hcs.data(), hcs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dcs_b, hcs.data(), hcs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(da, hadd_a.data(), hadd_a.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(db, hadd_b.data(), hadd_b.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dslots, hslots.data(), B * 4, hipMemcpyHostToDevice));

        ink::launch_sconv_static_batch_verify(dx, dw, dcs_a, nullptr, dslots, dout_a, B, L, D, nullptr);
        ink::launch_add_bf16(dout_a, da, dout_a, T * D, nullptr);
        ink::launch_add_bf16(dout_a, db, dout_a, T * D, nullptr);
        ink::launch_sconv_static_batch_verify(dx, dw, dcs_b, nullptr, dslots, dout_b, B, L, D, nullptr, da, db);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> hoa(T * D), hob(T * D);
        CHECK_HIP(hipMemcpy(hoa.data(), dout_a, hoa.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hob.data(), dout_b, hob.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> fa(T * D), fb(T * D);
        for (int i = 0; i < T * D; ++i) { fa[i] = h_bf2f(hoa[i]); fb[i] = h_bf2f(hob[i]); }
        check_close("sconv_batch_verify_fused_add", fb, fa, 2e-2f);

        CHECK_HIP(hipFree(dx));
        CHECK_HIP(hipFree(dw));
        CHECK_HIP(hipFree(dcs_a));
        CHECK_HIP(hipFree(dcs_b));
        CHECK_HIP(hipFree(da));
        CHECK_HIP(hipFree(db));
        CHECK_HIP(hipFree(dout_a));
        CHECK_HIP(hipFree(dout_b));
        CHECK_HIP(hipFree(dslots));
    }

    {
        const int T = 4, D = 256, G = 16;
        std::vector<__hip_bfloat16> hx(T * D), hbase(4 * D), hdyn(T * 4 * (D / G)), hres(T * D);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hbase) v = h_f2bf(dist(rng));
        for (auto& v : hdyn) v = h_f2bf(dist(rng));
        for (auto& v : hres) v = h_f2bf(dist(rng));

        __hip_bfloat16 *dx, *dbase, *ddyn, *dres, *dout_a, *dout_b;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dbase, hbase.size() * 2));
        CHECK_HIP(hipMalloc(&ddyn, hdyn.size() * 2));
        CHECK_HIP(hipMalloc(&dres, hres.size() * 2));
        CHECK_HIP(hipMalloc(&dout_a, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dout_b, hx.size() * 2));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dbase, hbase.data(), hbase.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddyn, hdyn.data(), hdyn.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dres, hres.data(), hres.size() * 2, hipMemcpyHostToDevice));

        ink::launch_dflash2_grouped_dyn_conv(dx, dbase + 2 * D, ddyn, dout_a, T, D, G, 1, nullptr);
        ink::launch_add_bf16(dout_a, dres, dout_a, T * D, nullptr);
        ink::launch_dflash2_grouped_dyn_conv(dx, dbase + 2 * D, ddyn, dout_b, T, D, G, 1, nullptr, dres);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> hoa(T * D), hob(T * D);
        CHECK_HIP(hipMemcpy(hoa.data(), dout_a, hoa.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hob.data(), dout_b, hob.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> fa(T * D), fb(T * D);
        for (int i = 0; i < T * D; ++i) { fa[i] = h_bf2f(hoa[i]); fb[i] = h_bf2f(hob[i]); }
        check_close("dflash2_dyn_conv_fused_add", fb, fa, 2e-2f);

        CHECK_HIP(hipFree(dx));
        CHECK_HIP(hipFree(dbase));
        CHECK_HIP(hipFree(ddyn));
        CHECK_HIP(hipFree(dres));
        CHECK_HIP(hipFree(dout_a));
        CHECK_HIP(hipFree(dout_b));
    }
}

static void test_qwen4_rocm_kernels_parity() {
    std::mt19937 rng(4040);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::uniform_int_distribution<int> scdist(48, 72);

    auto h_silu = [](float x) { return x / (1.0f + std::exp(-x)); };
    auto h_sig  = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto h_sp   = [](float x) { return (x > 20.0f) ? x : std::log1pf(std::exp(x)); };

    // 1. Gemma (1 + w) grouped RMSNorm
    {
        const int T = 4, hc = 4, D = 256, total_dim = hc * D;
        const float eps = 1e-6f;
        std::vector<__hip_bfloat16> hx(T * total_dim), hw(total_dim), ho(T * total_dim);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hw) v = h_f2bf(dist(rng));
        std::vector<float> ref(T * total_dim);
        for (int t = 0; t < T; ++t) {
            for (int g = 0; g < hc; ++g) {
                float ss = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float v = h_bf2f(hx[(t * hc + g) * D + d]);
                    ss += v * v;
                }
                float inv = 1.0f / std::sqrt(ss / D + eps);
                for (int d = 0; d < D; ++d) {
                    float v = h_bf2f(hx[(t * hc + g) * D + d]);
                    float w = 1.0f + h_bf2f(hw[g * D + d]);
                    ref[(t * hc + g) * D + d] = v * inv * w;
                }
            }
        }
        __hip_bfloat16 *dx, *dw, *dout;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
        CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
        ink::launch_qwen4_rmsnorm(dx, dw, dout, T, total_dim, D, eps, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got(ho.size());
        for (size_t i = 0; i < ho.size(); ++i) got[i] = h_bf2f(ho[i]);
        check_close("qwen4_rmsnorm_grouped_1plusw", got, ref, 2e-2f);
        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dout));
    }

    // 2. Hyper-Connections (repeat, silu_scale, mix, inject, mean)
    {
        const int T = 3, hc = 4, D = 128, hc_D = hc * D;
        std::vector<__hip_bfloat16> h_emb(T * D), h_up(T * hc_D), h_sub(T * D), h_inj(T * hc);
        for (auto& v : h_emb) v = h_f2bf(dist(rng));
        for (auto& v : h_up)  v = h_f2bf(dist(rng));
        for (auto& v : h_sub) v = h_f2bf(dist(rng));
        for (auto& v : h_inj) v = h_f2bf(dist(rng));

        std::vector<float> ref_mix(T * D, 0.0f), ref_inj(T * hc_D, 0.0f), ref_mean(T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int s = 0; s < hc; ++s) {
                    float x = h_bf2f(h_emb[t * D + d]);
                    float u = h_bf2f(h_up[(t * hc + s) * D + d]);
                    acc += h_sig(u) * x;
                }
                ref_mix[t * D + d] = acc / (float)hc;
            }
            for (int s = 0; s < hc; ++s) {
                float w = 2.0f * h_sig(h_bf2f(h_inj[t * hc + s]) / (float)hc);
                for (int d = 0; d < D; ++d) {
                    ref_inj[(t * hc + s) * D + d] = h_bf2f(h_emb[t * D + d]) + w * h_bf2f(h_sub[t * D + d]);
                }
            }
            for (int d = 0; d < D; ++d) {
                float m = 0.0f;
                for (int s = 0; s < hc; ++s) m += ref_inj[(t * hc + s) * D + d];
                ref_mean[t * D + d] = m / (float)hc;
            }
        }

        __hip_bfloat16 *d_emb, *d_hyp, *d_up, *d_mix, *d_sub, *d_inj, *d_mean;
        CHECK_HIP(hipMalloc(&d_emb, h_emb.size() * 2));
        CHECK_HIP(hipMalloc(&d_hyp, T * hc_D * 2));
        CHECK_HIP(hipMalloc(&d_up, h_up.size() * 2));
        CHECK_HIP(hipMalloc(&d_mix, T * D * 2));
        CHECK_HIP(hipMalloc(&d_sub, h_sub.size() * 2));
        CHECK_HIP(hipMalloc(&d_inj, h_inj.size() * 2));
        CHECK_HIP(hipMalloc(&d_mean, T * D * 2));
        CHECK_HIP(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_up, h_up.data(), h_up.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sub, h_sub.data(), h_sub.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_repeat_hc(d_emb, d_hyp, T, hc, D, nullptr);
        ink::launch_qwen4_hc_mix(d_hyp, d_up, d_mix, T, hc, D, nullptr);
        ink::launch_qwen4_hc_inject(d_hyp, d_sub, d_inj, d_hyp, T, hc, D, nullptr);
        ink::launch_qwen4_hc_mean(d_hyp, d_mean, T, hc, D, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> hm(T * D), hi(T * hc_D), hmn(T * D);
        CHECK_HIP(hipMemcpy(hm.data(), d_mix, hm.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hi.data(), d_hyp, hi.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hmn.data(), d_mean, hmn.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> gm(hm.size()), gi(hi.size()), gmn(hmn.size());
        for (size_t i = 0; i < hm.size(); ++i) gm[i] = h_bf2f(hm[i]);
        for (size_t i = 0; i < hi.size(); ++i) gi[i] = h_bf2f(hi[i]);
        for (size_t i = 0; i < hmn.size(); ++i) gmn[i] = h_bf2f(hmn[i]);
        check_close("qwen4_hc_mix", gm, ref_mix, 2e-2f);
        check_close("qwen4_hc_inject", gi, ref_inj, 2e-2f);
        check_close("qwen4_hc_mean", gmn, ref_mean, 2e-2f);

        CHECK_HIP(hipFree(d_emb)); CHECK_HIP(hipFree(d_hyp)); CHECK_HIP(hipFree(d_up));
        CHECK_HIP(hipFree(d_mix)); CHECK_HIP(hipFree(d_sub)); CHECK_HIP(hipFree(d_inj));
        CHECK_HIP(hipFree(d_mean));
    }

    // 3. PLE FP8 n-gram lookup + PLE gate + dilated conv1d (k=4, d=3)
    {
        const int T = 4, eos = 999, num_shards = 4;
        const int64_t rows_per_shard = 64;
        const float w_scale = 0.25f;
        std::vector<int32_t> h_toks = {10, 20, eos, 30};
        std::vector<int64_t> h_hist = {eos, 5};
        std::vector<int64_t> h_mult = {1315423911LL, 2654435761LL, 97531LL};
        std::vector<int64_t> h_vs(16, 16);
        std::vector<int64_t> h_off(16);
        for (int h = 0; h < 16; ++h) h_off[h] = (int64_t)h * 16;

        std::vector<std::vector<uint8_t>> h_shards(num_shards, std::vector<uint8_t>(rows_per_shard * 128));
        std::vector<uint8_t*> d_shards(num_shards);
        for (int s = 0; s < num_shards; ++s) {
            for (auto& b : h_shards[s]) b = (uint8_t)scdist(rng);
            CHECK_HIP(hipMalloc(&d_shards[s], h_shards[s].size()));
            CHECK_HIP(hipMemcpy(d_shards[s], h_shards[s].data(), h_shards[s].size(), hipMemcpyHostToDevice));
        }

        std::vector<float> ref_ple(T * 2048);
        auto get_h = [&](int idx) -> int64_t { return idx < 2 ? h_hist[idx] : (int64_t)h_toks[idx - 2]; };
        for (int t = 0; t < T; ++t) {
            int ci = t + 2;
            int64_t s0 = get_h(ci), p1 = get_h(ci - 1), p2 = get_h(ci - 2);
            int64_t s1 = (p1 == eos) ? eos : p1;
            int64_t s2 = (p1 == eos || p2 == eos) ? eos : p2;
            for (int h = 0; h < 16; ++h) {
                int64_t mixed = (s0 * h_mult[0]) ^ (s1 * h_mult[1]);
                if (h >= 8) mixed ^= (s2 * h_mult[2]);
                int64_t r = mixed % h_vs[h];
                if (r < 0) r += h_vs[h];
                int64_t gr = r + h_off[h];
                int64_t sh = gr / rows_per_shard, lr = gr % rows_per_shard;
                for (int d = 0; d < 128; ++d) {
                    ref_ple[t * 2048 + h * 128 + d] = cpu_e4m3(h_shards[sh][lr * 128 + d]) * w_scale;
                }
            }
        }

        int32_t* d_toks;
        int64_t *d_hist, *d_mult, *d_vs, *d_off;
        uint8_t** d_sptr;
        __hip_bfloat16* d_ple_out;
        CHECK_HIP(hipMalloc(&d_toks, T * 4));
        CHECK_HIP(hipMalloc(&d_hist, 2 * 8));
        CHECK_HIP(hipMalloc(&d_mult, 3 * 8));
        CHECK_HIP(hipMalloc(&d_vs, 16 * 8));
        CHECK_HIP(hipMalloc(&d_off, 16 * 8));
        CHECK_HIP(hipMalloc(&d_sptr, num_shards * sizeof(uint8_t*)));
        CHECK_HIP(hipMalloc(&d_ple_out, T * 2048 * 2));
        CHECK_HIP(hipMemcpy(d_toks, h_toks.data(), T * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_hist, h_hist.data(), 2 * 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_mult, h_mult.data(), 3 * 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_vs, h_vs.data(), 16 * 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_off, h_off.data(), 16 * 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sptr, d_shards.data(), num_shards * sizeof(uint8_t*), hipMemcpyHostToDevice));

        ink::launch_qwen4_ple_ngram_lookup(d_toks, T, eos, d_hist, d_mult, d_vs, d_off, d_sptr,
                                           rows_per_shard, w_scale, d_ple_out, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<__hip_bfloat16> h_ple_out(T * 2048);
        CHECK_HIP(hipMemcpy(h_ple_out.data(), d_ple_out, h_ple_out.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got_ple(h_ple_out.size());
        for (size_t i = 0; i < h_ple_out.size(); ++i) got_ple[i] = h_bf2f(h_ple_out[i]);
        check_close("qwen4_ple_ngram_lookup", got_ple, ref_ple, 2e-2f);

        // PLE gate + dilated conv1d (K=4, dilation=3)
        const int hc = 4, D = 64, C = hc * D;
        std::vector<__hip_bfloat16> h_kn(T * C), h_qn(T * C), h_val(T * D), h_res(T * C), h_cw(C * 4), h_cs(9 * C);
        for (auto& v : h_kn) v = h_f2bf(dist(rng));
        for (auto& v : h_qn) v = h_f2bf(dist(rng));
        for (auto& v : h_val) v = h_f2bf(dist(rng));
        for (auto& v : h_res) v = h_f2bf(dist(rng));
        for (auto& v : h_cw) v = h_f2bf(dist(rng));
        for (auto& v : h_cs) v = h_f2bf(dist(rng));

        std::vector<float> ref_gv(T * C), ref_conv(T * C);
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < hc; ++s) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += h_bf2f(h_kn[(t * hc + s) * D + d]) * h_bf2f(h_qn[(t * hc + s) * D + d]);
                float g = dot / std::sqrt((float)D);
                float gs = std::copysign(std::sqrt(std::max(std::fabs(g), 1e-6f)), g);
                float gate = h_sig(gs);
                for (int d = 0; d < D; ++d) ref_gv[(t * hc + s) * D + d] = h_bf2f(h_f2bf(gate * h_bf2f(h_val[t * D + d])));
            }
        }
        std::vector<float> cs_f(9 * C);
        for (int i = 0; i < 9 * C; ++i) cs_f[i] = h_bf2f(h_cs[i]);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                float cur = ref_gv[t * C + c];
                float acc = h_bf2f(h_cw[c * 4 + 0]) * cs_f[0 * C + c]
                          + h_bf2f(h_cw[c * 4 + 1]) * cs_f[3 * C + c]
                          + h_bf2f(h_cw[c * 4 + 2]) * cs_f[6 * C + c]
                          + h_bf2f(h_cw[c * 4 + 3]) * cur;
                ref_conv[t * C + c] = h_bf2f(h_res[t * C + c]) + h_silu(acc);
                for (int i = 0; i < 8; ++i) cs_f[i * C + c] = cs_f[(i + 1) * C + c];
                cs_f[8 * C + c] = cur;
            }
        }

        __hip_bfloat16 *d_kn, *d_qn, *d_val, *d_gv, *d_res, *d_cw, *d_cs, *d_co;
        CHECK_HIP(hipMalloc(&d_kn, h_kn.size() * 2));
        CHECK_HIP(hipMalloc(&d_qn, h_qn.size() * 2));
        CHECK_HIP(hipMalloc(&d_val, h_val.size() * 2));
        CHECK_HIP(hipMalloc(&d_gv, T * C * 2));
        CHECK_HIP(hipMalloc(&d_res, h_res.size() * 2));
        CHECK_HIP(hipMalloc(&d_cw, h_cw.size() * 2));
        CHECK_HIP(hipMalloc(&d_cs, h_cs.size() * 2));
        CHECK_HIP(hipMalloc(&d_co, T * C * 2));
        CHECK_HIP(hipMemcpy(d_kn, h_kn.data(), h_kn.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qn, h_qn.data(), h_qn.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_val, h_val.data(), h_val.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_res, h_res.data(), h_res.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cs, h_cs.data(), h_cs.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_ple_gate(d_kn, d_qn, d_val, d_gv, T, hc, D, nullptr);
        ink::launch_qwen4_dilated_conv1d_silu_add(d_gv, d_res, d_cw, d_cs, d_co, T, C, 4, 3, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<__hip_bfloat16> h_co(T * C);
        CHECK_HIP(hipMemcpy(h_co.data(), d_co, h_co.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got_co(T * C);
        for (int i = 0; i < T * C; ++i) got_co[i] = h_bf2f(h_co[i]);
        check_close("qwen4_ple_gate_and_dilated_conv1d", got_co, ref_conv, 3e-2f);

        for (int s = 0; s < num_shards; ++s) CHECK_HIP(hipFree(d_shards[s]));
        CHECK_HIP(hipFree(d_toks)); CHECK_HIP(hipFree(d_hist)); CHECK_HIP(hipFree(d_mult));
        CHECK_HIP(hipFree(d_vs)); CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_sptr));
        CHECK_HIP(hipFree(d_ple_out)); CHECK_HIP(hipFree(d_kn)); CHECK_HIP(hipFree(d_qn));
        CHECK_HIP(hipFree(d_val)); CHECK_HIP(hipFree(d_gv)); CHECK_HIP(hipFree(d_res));
        CHECK_HIP(hipFree(d_cw)); CHECK_HIP(hipFree(d_cs)); CHECK_HIP(hipFree(d_co));
    }

    // 4. Gated DeltaNet (causal conv1d + FP32 recurrent state + gated RMSNorm)
    {
        const int T = 3, Hk = 2, Hv = 4, HD = 128;
        const int key_dim = Hk * HD, val_dim = Hv * HD, C = 2 * key_dim + val_dim;
        std::vector<__hip_bfloat16> h_qkv(T * C), h_cw(C * 4), h_cs(3 * C), h_a(T * Hv), h_b(T * Hv), h_A(Hv), h_dt(Hv);
        std::vector<__hip_bfloat16> h_z(T * val_dim), h_nw(HD);
        for (auto& v : h_qkv) v = h_f2bf(dist(rng));
        for (auto& v : h_cw)  v = h_f2bf(dist(rng));
        for (auto& v : h_cs)  v = h_f2bf(dist(rng));
        for (auto& v : h_a)   v = h_f2bf(dist(rng));
        for (auto& v : h_b)   v = h_f2bf(dist(rng));
        for (auto& v : h_A)   v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_dt)  v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_z)   v = h_f2bf(dist(rng));
        for (auto& v : h_nw)  v = h_f2bf(1.0f + 0.2f * dist(rng));

        // CPU reference
        std::vector<float> cs_f(3 * C);
        for (int i = 0; i < 3 * C; ++i) cs_f[i] = h_bf2f(h_cs[i]);
        std::vector<float> qkv_c(T * C);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                float cur = h_bf2f(h_qkv[t * C + c]);
                float acc = h_bf2f(h_cw[c * 4 + 0]) * cs_f[0 * C + c]
                          + h_bf2f(h_cw[c * 4 + 1]) * cs_f[1 * C + c]
                          + h_bf2f(h_cw[c * 4 + 2]) * cs_f[2 * C + c]
                          + h_bf2f(h_cw[c * 4 + 3]) * cur;
                qkv_c[t * C + c] = h_bf2f(h_f2bf(h_silu(acc)));
                cs_f[0 * C + c] = cs_f[1 * C + c];
                cs_f[1 * C + c] = cs_f[2 * C + c];
                cs_f[2 * C + c] = cur;
            }
        }
        std::vector<float> S(Hv * HD * HD, 0.0f);
        std::vector<float> ref_out(T * val_dim, 0.0f);
        for (int hv = 0; hv < Hv; ++hv) {
            int hk = hv / (Hv / Hk);
            float neg_exp_A = -std::exp(h_bf2f(h_A[hv]));
            float dtb = h_bf2f(h_dt[hv]);
            for (int t = 0; t < T; ++t) {
                float qss = 0.0f, kss = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    float qv = qkv_c[t * C + hk * HD + d];
                    float kv = qkv_c[t * C + key_dim + hk * HD + d];
                    qss += qv * qv; kss += kv * kv;
                }
                std::vector<float> qn(HD), kn(HD);
                for (int d = 0; d < HD; ++d) {
                    qn[d] = qkv_c[t * C + hk * HD + d] / std::sqrt(qss + 1e-6f) / std::sqrt((float)HD);
                    kn[d] = qkv_c[t * C + key_dim + hk * HD + d] / std::sqrt(kss + 1e-6f);
                }
                float beta = h_sig(h_bf2f(h_b[t * Hv + hv]));
                float decay = std::exp(neg_exp_A * h_sp(h_bf2f(h_a[t * Hv + hv]) + dtb));
                for (int j = 0; j < HD; ++j) {
                    float kv_mem = 0.0f;
                    for (int i = 0; i < HD; ++i) {
                        S[(hv * HD + i) * HD + j] *= decay;
                        kv_mem += S[(hv * HD + i) * HD + j] * kn[i];
                    }
                    float delta = (qkv_c[t * C + 2 * key_dim + hv * HD + j] - kv_mem) * beta;
                    float oj = 0.0f;
                    for (int i = 0; i < HD; ++i) {
                        S[(hv * HD + i) * HD + j] += kn[i] * delta;
                        oj += S[(hv * HD + i) * HD + j] * qn[i];
                    }
                    ref_out[(t * Hv + hv) * HD + j] = h_bf2f(h_f2bf(oj));
                }
            }
        }
        // Apply gated RMSNorm to ref_out
        for (int row = 0; row < T * Hv; ++row) {
            float ss = 0.0f;
            for (int d = 0; d < HD; ++d) ss += ref_out[row * HD + d] * ref_out[row * HD + d];
            float inv = 1.0f / std::sqrt(ss / HD + 1e-6f);
            for (int d = 0; d < HD; ++d) {
                float vn = h_bf2f(h_f2bf(ref_out[row * HD + d] * inv)) * h_bf2f(h_nw[d]);
                ref_out[row * HD + d] = vn * h_sig(h_bf2f(h_z[row * HD + d]));
            }
        }

        __hip_bfloat16 *d_qkv, *d_cw, *d_cs, *d_qkv_c, *d_a, *d_b, *d_A, *d_dt, *d_out, *d_z, *d_nw;
        float* d_S;
        CHECK_HIP(hipMalloc(&d_qkv, h_qkv.size() * 2));
        CHECK_HIP(hipMalloc(&d_cw, h_cw.size() * 2));
        CHECK_HIP(hipMalloc(&d_cs, h_cs.size() * 2));
        CHECK_HIP(hipMalloc(&d_qkv_c, h_qkv.size() * 2));
        CHECK_HIP(hipMalloc(&d_a, h_a.size() * 2));
        CHECK_HIP(hipMalloc(&d_b, h_b.size() * 2));
        CHECK_HIP(hipMalloc(&d_A, h_A.size() * 2));
        CHECK_HIP(hipMalloc(&d_dt, h_dt.size() * 2));
        CHECK_HIP(hipMalloc(&d_S, Hv * HD * HD * 4));
        CHECK_HIP(hipMalloc(&d_out, T * val_dim * 2));
        CHECK_HIP(hipMalloc(&d_z, h_z.size() * 2));
        CHECK_HIP(hipMalloc(&d_nw, h_nw.size() * 2));
        CHECK_HIP(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cs, h_cs.data(), h_cs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_a, h_a.data(), h_a.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_b, h_b.data(), h_b.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_A, h_A.data(), h_A.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dt, h_dt.data(), h_dt.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(d_S, 0, Hv * HD * HD * 4));
        CHECK_HIP(hipMemcpy(d_z, h_z.data(), h_z.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_causal_conv1d_silu(d_qkv, d_cw, d_cs, d_qkv_c, T, C, 4, nullptr);
        ink::launch_qwen4_gated_delta_rule(d_qkv_c, d_a, d_b, d_A, d_dt, d_S, d_out, T, Hk, Hv, HD, nullptr);
        ink::launch_qwen4_rmsnorm_gated(d_out, d_z, d_nw, d_out, T * Hv, HD, 1e-6f, true, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_out(T * val_dim);
        CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got_out(T * val_dim);
        for (int i = 0; i < T * val_dim; ++i) got_out[i] = h_bf2f(h_out[i]);
        check_close("qwen4_deltanet_conv_ssm_gated_norm", got_out, ref_out, 3e-2f);

        CHECK_HIP(hipFree(d_qkv)); CHECK_HIP(hipFree(d_cw)); CHECK_HIP(hipFree(d_cs));
        CHECK_HIP(hipFree(d_qkv_c)); CHECK_HIP(hipFree(d_a)); CHECK_HIP(hipFree(d_b));
        CHECK_HIP(hipFree(d_A)); CHECK_HIP(hipFree(d_dt)); CHECK_HIP(hipFree(d_S));
        CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_z)); CHECK_HIP(hipFree(d_nw));
    }

    // 5. Full Attention QK prep + partial RoPE + QSA compression + sparse attention (dense & sparse regimes)
    {
        const int T = 100, Hq = 4, Hkv = 2, HD = 256, rdim = 64;
        const int idx_h = 4, idx_d = 128, cr = 4, budget = 88; // T=100 > budget=88 exercises QSA top-K + ballot!
        const float theta = 1e7f, eps = 1e-6f;
        std::vector<__hip_bfloat16> h_qp(T * Hq * 2 * HD), h_k(T * Hkv * HD), h_v(T * Hkv * HD);
        std::vector<__hip_bfloat16> h_qn(HD), h_kn(HD), h_iqk(T * (idx_h + 1) * idx_d), h_iqn(idx_d), h_ikn(idx_d);
        for (auto& v : h_qp)  v = h_f2bf(dist(rng));
        for (auto& v : h_k)   v = h_f2bf(dist(rng));
        for (auto& v : h_v)   v = h_f2bf(dist(rng));
        for (auto& v : h_qn)  v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_kn)  v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_iqk) v = h_f2bf(dist(rng));
        for (auto& v : h_iqn) v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_ikn) v = h_f2bf(0.2f * dist(rng));

        __hip_bfloat16 *d_qp, *d_k, *d_v, *d_qn, *d_kn, *d_q, *d_gate, *d_kc, *d_vc;
        __hip_bfloat16 *d_iqk, *d_iqn, *d_ikn, *d_iq, *d_ktail, *d_compk, *d_out;
        float* d_scores;
        int32_t* d_sel;
        int max_grp = T / cr + 2;
        CHECK_HIP(hipMalloc(&d_qp, h_qp.size() * 2));
        CHECK_HIP(hipMalloc(&d_k, h_k.size() * 2));
        CHECK_HIP(hipMalloc(&d_v, h_v.size() * 2));
        CHECK_HIP(hipMalloc(&d_qn, HD * 2));
        CHECK_HIP(hipMalloc(&d_kn, HD * 2));
        CHECK_HIP(hipMalloc(&d_q, T * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&d_gate, T * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&d_kc, T * Hkv * HD * 2));
        CHECK_HIP(hipMalloc(&d_vc, T * Hkv * HD * 2));
        CHECK_HIP(hipMalloc(&d_iqk, h_iqk.size() * 2));
        CHECK_HIP(hipMalloc(&d_iqn, idx_d * 2));
        CHECK_HIP(hipMalloc(&d_ikn, idx_d * 2));
        CHECK_HIP(hipMalloc(&d_iq, T * idx_h * idx_d * 2));
        CHECK_HIP(hipMalloc(&d_ktail, cr * idx_d * 2));
        CHECK_HIP(hipMalloc(&d_compk, max_grp * idx_d * 2));
        CHECK_HIP(hipMalloc(&d_scores, T * max_grp * 4));
        CHECK_HIP(hipMalloc(&d_sel, T * (budget / cr) * 4));
        CHECK_HIP(hipMalloc(&d_out, T * Hq * HD * 2));

        CHECK_HIP(hipMemcpy(d_qp, h_qp.data(), h_qp.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qn, h_qn.data(), HD * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kn, h_kn.data(), HD * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqk, h_iqk.data(), h_iqk.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqn, h_iqn.data(), idx_d * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikn, h_ikn.data(), idx_d * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(d_ktail, 0, cr * idx_d * 2));

        ink::launch_qwen4_attn_qk_prep_and_cache(d_qp, d_k, d_v, d_qn, d_kn, d_q, d_gate, d_kc, d_vc,
                                                 T, 0, Hq, Hkv, HD, rdim, theta, eps, nullptr);
        ink::launch_qwen4_qsa_prep_and_compress(d_iqk, d_iqn, d_ikn, d_iq, d_ktail, d_compk,
                                                T, 0, idx_h, idx_d, rdim, cr, theta, eps, nullptr);
        ink::launch_qwen4_sparse_attn(d_q, d_gate, d_kc, d_vc, d_iq, d_compk, d_scores, d_sel, d_out,
                                      T, 0, Hq, Hkv, HD, idx_h, idx_d, cr, budget, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        // Verify dense token (t=10 <= budget) and sparse token (t=99 > budget) against CPU using selected groups
        std::vector<__hip_bfloat16> h_q_out(T * Hq * HD), h_g_out(T * Hq * HD), h_kc_out(T * Hkv * HD), h_vc_out(T * Hkv * HD), h_aout(T * Hq * HD);
        std::vector<int32_t> h_sel(T * (budget / cr));
        CHECK_HIP(hipMemcpy(h_q_out.data(), d_q, h_q_out.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_g_out.data(), d_gate, h_g_out.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_kc_out.data(), d_kc, h_kc_out.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_vc_out.data(), d_vc, h_vc_out.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_sel.data(), d_sel, h_sel.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_aout.data(), d_out, h_aout.size() * 2, hipMemcpyDeviceToHost));

        // Check selected groups for t=99 have valid unique group indices (sink 0..3 + recent + top middle = budget/cr=22)
        int gb = budget / cr;
        std::vector<int32_t> sel99(h_sel.begin() + 99 * gb, h_sel.begin() + 100 * gb);
        bool sel_valid = true;
        int valid_cnt = 0;
        for (int g : sel99) {
            if (g >= 0 && g < 25) ++valid_cnt;
            else sel_valid = false;
        }
        check_true("qwen4_qsa_topk_groups_valid", sel_valid && valid_cnt == gb);

        // CPU attention parity on t=99 (sparse)
        std::vector<float> ref_t99(Hq * HD), got_t99(Hq * HD);
        float inv_sd = 1.0f / std::sqrt((float)HD);
        for (int hq = 0; hq < Hq; ++hq) {
            int hkv = hq / (Hq / Hkv);
            float m = -FLT_MAX, l = 0.0f;
            std::vector<float> acc(HD, 0.0f);
            for (int gi = 0; gi < gb; ++gi) {
                int g = sel99[gi];
                for (int r = 0; r < cr; ++r) {
                    int kp = g * cr + r;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += h_bf2f(h_q_out[(99 * Hq + hq) * HD + d]) * h_bf2f(h_kc_out[(kp * Hkv + hkv) * HD + d]);
                    dot *= inv_sd;
                    float mn = std::max(m, dot);
                    float alpha = std::exp(m - mn), p = std::exp(dot - mn);
                    l = l * alpha + p;
                    for (int d = 0; d < HD; ++d) acc[d] = acc[d] * alpha + p * h_bf2f(h_vc_out[(kp * Hkv + hkv) * HD + d]);
                    m = mn;
                }
            }
            for (int d = 0; d < HD; ++d) {
                ref_t99[hq * HD + d] = (acc[d] / l) * h_sig(h_bf2f(h_g_out[(99 * Hq + hq) * HD + d]));
                got_t99[hq * HD + d] = h_bf2f(h_aout[(99 * Hq + hq) * HD + d]);
            }
        }
        check_close("qwen4_qsa_sparse_attn_t99", got_t99, ref_t99, 2e-2f);

        CHECK_HIP(hipFree(d_qp)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_qn)); CHECK_HIP(hipFree(d_kn)); CHECK_HIP(hipFree(d_q));
        CHECK_HIP(hipFree(d_gate)); CHECK_HIP(hipFree(d_kc)); CHECK_HIP(hipFree(d_vc));
        CHECK_HIP(hipFree(d_iqk)); CHECK_HIP(hipFree(d_iqn)); CHECK_HIP(hipFree(d_ikn));
        CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ktail)); CHECK_HIP(hipFree(d_compk));
        CHECK_HIP(hipFree(d_scores)); CHECK_HIP(hipFree(d_sel)); CHECK_HIP(hipFree(d_out));
    }

    // 6. MoE Router + NVFP4 MoE (decode & prefill parity) + SwiGLU + gated shared expert
    {
        const int T = 4, E = 16, K = 4, D = 128, inter = 64;
        std::vector<__hip_bfloat16> h_rlog(T * E), h_x(T * D), h_sh_out(T * D), h_sh_gl(T);
        for (auto& v : h_rlog) v = h_f2bf(dist(rng));
        for (auto& v : h_x)    v = h_f2bf(dist(rng));
        for (auto& v : h_sh_out) v = h_f2bf(dist(rng));
        for (auto& v : h_sh_gl)  v = h_f2bf(dist(rng));

        std::vector<uint8_t> h_wg(E * inter * (D / 2)), h_wg_sc(E * inter * (D / 16));
        std::vector<uint8_t> h_wu(E * inter * (D / 2)), h_wu_sc(E * inter * (D / 16));
        std::vector<uint8_t> h_wd(E * D * (inter / 2)), h_wd_sc(E * D * (inter / 16));
        std::vector<float> h_wg_gs(E, 0.5f), h_wu_gs(E, 0.5f), h_wd_gs(E, 0.5f);
        for (auto& b : h_wg) b = (uint8_t)u8dist(rng);
        for (auto& b : h_wu) b = (uint8_t)u8dist(rng);
        for (auto& b : h_wd) b = (uint8_t)u8dist(rng);
        for (auto& b : h_wg_sc) b = (uint8_t)scdist(rng);
        for (auto& b : h_wu_sc) b = (uint8_t)scdist(rng);
        for (auto& b : h_wd_sc) b = (uint8_t)scdist(rng);

        __hip_bfloat16 *d_rlog, *d_x, *d_act, *d_out_dec, *d_out_pre, *d_xs, *d_ds, *d_sh_out, *d_sh_gl;
        int32_t *d_ids, *d_cnt, *d_off, *d_cur, *d_stk, *d_t2s;
        float *d_w, *d_wg_gs, *d_wu_gs, *d_wd_gs;
        uint8_t *d_wg, *d_wg_sc, *d_wu, *d_wu_sc, *d_wd, *d_wd_sc;
        CHECK_HIP(hipMalloc(&d_rlog, h_rlog.size() * 2));
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * 2));
        CHECK_HIP(hipMalloc(&d_ids, T * K * 4));
        CHECK_HIP(hipMalloc(&d_w, T * K * 4));
        CHECK_HIP(hipMalloc(&d_act, T * K * inter * 2));
        CHECK_HIP(hipMalloc(&d_out_dec, T * D * 2));
        CHECK_HIP(hipMalloc(&d_out_pre, T * D * 2));
        CHECK_HIP(hipMalloc(&d_cnt, E * 4));
        CHECK_HIP(hipMalloc(&d_off, (E + 1) * 4));
        CHECK_HIP(hipMalloc(&d_cur, E * 4));
        CHECK_HIP(hipMalloc(&d_stk, T * K * 4));
        CHECK_HIP(hipMalloc(&d_t2s, T * K * 4));
        CHECK_HIP(hipMalloc(&d_xs, T * K * D * 2));
        CHECK_HIP(hipMalloc(&d_ds, T * K * D * 2));
        CHECK_HIP(hipMalloc(&d_wg, h_wg.size())); CHECK_HIP(hipMalloc(&d_wg_sc, h_wg_sc.size())); CHECK_HIP(hipMalloc(&d_wg_gs, E * 4));
        CHECK_HIP(hipMalloc(&d_wu, h_wu.size())); CHECK_HIP(hipMalloc(&d_wu_sc, h_wu_sc.size())); CHECK_HIP(hipMalloc(&d_wu_gs, E * 4));
        CHECK_HIP(hipMalloc(&d_wd, h_wd.size())); CHECK_HIP(hipMalloc(&d_wd_sc, h_wd_sc.size())); CHECK_HIP(hipMalloc(&d_wd_gs, E * 4));
        CHECK_HIP(hipMalloc(&d_sh_out, h_sh_out.size() * 2));
        CHECK_HIP(hipMalloc(&d_sh_gl, h_sh_gl.size() * 2));

        CHECK_HIP(hipMemcpy(d_rlog, h_rlog.data(), h_rlog.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wg, h_wg.data(), h_wg.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wg_sc, h_wg_sc.data(), h_wg_sc.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wg_gs, h_wg_gs.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu, h_wu.data(), h_wu.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu_sc, h_wu_sc.data(), h_wu_sc.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu_gs, h_wu_gs.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd, h_wd.data(), h_wd.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd_sc, h_wd_sc.data(), h_wd_sc.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd_gs, h_wd_gs.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sh_out, h_sh_out.data(), h_sh_out.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sh_gl, h_sh_gl.data(), h_sh_gl.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_moe_router(d_rlog, d_ids, d_w, T, E, K, true, nullptr);
        ink::launch_qwen4_moe_nvfp4(d_x, d_ids, d_w, d_wg, d_wg_sc, d_wg_gs, d_wu, d_wu_sc, d_wu_gs,
                                    d_wd, d_wd_sc, d_wd_gs, d_act, d_out_dec, T, D, inter, K, nullptr, 0, E);
        int32_t* d_tile_buf = nullptr;
        size_t max_tiles = ((size_t)T * K + 63) / 64 + E;
        CHECK_HIP(hipMalloc(&d_tile_buf, sizeof(int32_t) * (1 + 3 * max_tiles)));
        ink::launch_qwen4_moe_nvfp4_prefill(d_x, d_ids, d_w, d_wg, d_wg_sc, d_wg_gs, d_wu, d_wu_sc, d_wu_gs,
                                            d_wd, d_wd_sc, d_wd_gs, d_cnt, d_off, d_cur, d_stk, d_t2s,
                                            d_xs, d_act, d_ds, d_out_pre, T, E, D, inter, K, nullptr, 0, E, d_tile_buf);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipFree(d_tile_buf));
        ink::launch_qwen4_add_gated_shared(d_out_dec, d_sh_out, d_sh_gl, T, D, nullptr);
        ink::launch_qwen4_add_gated_shared(d_out_pre, d_sh_out, d_sh_gl, T, D, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<int32_t> h_ids(T * K);
        std::vector<float> h_w(T * K);
        std::vector<__hip_bfloat16> h_odec(T * D), h_opre(T * D);
        CHECK_HIP(hipMemcpy(h_ids.data(), d_ids, T * K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_w.data(), d_w, T * K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_odec.data(), d_out_dec, T * D * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_opre.data(), d_out_pre, T * D * 2, hipMemcpyDeviceToHost));

        // CPU reference for NVFP4 MoE + gated shared (decode accumulates FP32; prefill rounds down_sorted to BF16)
        std::vector<float> ref_moe(T * D, 0.0f);
        std::vector<float> ref_moe_pre(T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                int e = h_ids[t * K + k];
                float rw = h_w[t * K + k];
                std::vector<float> act(inter);
                for (int r = 0; r < inter; ++r) {
                    float ag = 0.0f, au = 0.0f;
                    for (int g = 0; g < D / 16; ++g) {
                        float sg = cpu_e4m3(h_wg_sc[(e * inter + r) * (D / 16) + g]);
                        float su = cpu_e4m3(h_wu_sc[(e * inter + r) * (D / 16) + g]);
                        float lg = 0.0f, lu = 0.0f;
                        for (int b = 0; b < 8; ++b) {
                            uint8_t bg = h_wg[(e * inter + r) * (D / 2) + g * 8 + b];
                            uint8_t bu = h_wu[(e * inter + r) * (D / 2) + g * 8 + b];
                            float x0 = h_bf2f(h_x[t * D + g * 16 + b * 2]);
                            float x1 = h_bf2f(h_x[t * D + g * 16 + b * 2 + 1]);
                            lg += cpu_e2m1(bg & 0xF) * x0 + cpu_e2m1(bg >> 4) * x1;
                            lu += cpu_e2m1(bu & 0xF) * x0 + cpu_e2m1(bu >> 4) * x1;
                        }
                        ag += lg * sg; au += lu * su;
                    }
                    act[r] = h_bf2f(h_f2bf(h_silu(ag * h_wg_gs[e]) * (au * h_wu_gs[e])));
                }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int g = 0; g < inter / 16; ++g) {
                        float sd = cpu_e4m3(h_wd_sc[(e * D + d) * (inter / 16) + g]);
                        float ld = 0.0f;
                        for (int b = 0; b < 8; ++b) {
                            uint8_t bd = h_wd[(e * D + d) * (inter / 2) + g * 8 + b];
                            ld += cpu_e2m1(bd & 0xF) * act[g * 16 + b * 2] + cpu_e2m1(bd >> 4) * act[g * 16 + b * 2 + 1];
                        }
                        acc += ld * sd;
                    }
                    float ed = acc * h_wd_gs[e];
                    ref_moe[t * D + d] += ed * rw;
                    ref_moe_pre[t * D + d] += h_bf2f(h_f2bf(ed)) * rw;
                }
            }
            float sg_sh = h_sig(h_bf2f(h_sh_gl[t]));
            for (int d = 0; d < D; ++d) {
                ref_moe[t * D + d] = h_bf2f(h_f2bf(ref_moe[t * D + d])) + sg_sh * h_bf2f(h_sh_out[t * D + d]);
                ref_moe_pre[t * D + d] = h_bf2f(h_f2bf(ref_moe_pre[t * D + d])) + sg_sh * h_bf2f(h_sh_out[t * D + d]);
            }
        }

        std::vector<float> gdec(T * D), gpre(T * D);
        for (int i = 0; i < T * D; ++i) { gdec[i] = h_bf2f(h_odec[i]); gpre[i] = h_bf2f(h_opre[i]); }
        check_close("qwen4_moe_nvfp4_decode_plus_shared", gdec, ref_moe, 1e-1f);
        check_close("qwen4_moe_nvfp4_prefill_plus_shared", gpre, ref_moe_pre, 1e-1f);

        CHECK_HIP(hipFree(d_rlog)); CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_ids)); CHECK_HIP(hipFree(d_w));
        CHECK_HIP(hipFree(d_act)); CHECK_HIP(hipFree(d_out_dec)); CHECK_HIP(hipFree(d_out_pre));
        CHECK_HIP(hipFree(d_cnt)); CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_cur));
        CHECK_HIP(hipFree(d_stk)); CHECK_HIP(hipFree(d_t2s)); CHECK_HIP(hipFree(d_xs)); CHECK_HIP(hipFree(d_ds));
        CHECK_HIP(hipFree(d_wg)); CHECK_HIP(hipFree(d_wg_sc)); CHECK_HIP(hipFree(d_wg_gs));
        CHECK_HIP(hipFree(d_wu)); CHECK_HIP(hipFree(d_wu_sc)); CHECK_HIP(hipFree(d_wu_gs));
        CHECK_HIP(hipFree(d_wd)); CHECK_HIP(hipFree(d_wd_sc)); CHECK_HIP(hipFree(d_wd_gs));
        CHECK_HIP(hipFree(d_sh_out)); CHECK_HIP(hipFree(d_sh_gl));
    }

    // 7. BF16 GEMV + argmax batch + BF16->F32
    {
        const int N = 16, K = 256;
        std::vector<__hip_bfloat16> hx(K), hw(N * K), ho(N);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hw) v = h_f2bf(dist(rng));
        std::vector<float> ref(N, 0.0f);
        int32_t ref_argmax = 0;
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) ref[n] += h_bf2f(hx[k]) * h_bf2f(hw[n * K + k]);
            if (ref[n] > ref[ref_argmax]) ref_argmax = n;
        }
        __hip_bfloat16 *dx, *dw, *dout;
        float* df32;
        int32_t* darg;
        CHECK_HIP(hipMalloc(&dx, K * 2));
        CHECK_HIP(hipMalloc(&dw, N * K * 2));
        CHECK_HIP(hipMalloc(&dout, N * 2));
        CHECK_HIP(hipMalloc(&df32, N * 4));
        CHECK_HIP(hipMalloc(&darg, 4));
        CHECK_HIP(hipMemcpy(dx, hx.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), N * K * 2, hipMemcpyHostToDevice));
        ink::launch_qwen4_bf16_gemv(dx, dw, dout, N, K, nullptr);
        ink::launch_qwen4_bf16_to_f32(dout, df32, N, nullptr);
        ink::launch_qwen4_argmax(dout, N, darg, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> got(N);
        int32_t got_arg = -1;
        CHECK_HIP(hipMemcpy(got.data(), df32, N * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(&got_arg, darg, 4, hipMemcpyDeviceToHost));
        check_close("qwen4_bf16_gemv_and_f32", got, ref, 3e-2f);
        check_true("qwen4_argmax", got_arg == ref_argmax);
        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dout));
        CHECK_HIP(hipFree(df32)); CHECK_HIP(hipFree(darg));
    }
}

int main() {
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    const ink::RocmArchInfo arch = ink::parse_rocm_arch(prop.gcnArchName);
    printf("=== ROCm Kernel Tests on %s (%s, family=%s, wave=%d) ===\n",
           prop.name, prop.gcnArchName, ink::rocm_arch_family_name(arch.family), prop.warpSize);
    if (arch.family != ink::RocmArchFamily::Unknown) {
        check_true("runtime_wave_matches_rocm_arch", prop.warpSize == arch.wave_size);
    }
    const bool is_rdna =
        arch.family == ink::RocmArchFamily::RDNA2 ||
        arch.family == ink::RocmArchFamily::RDNA3 ||
        arch.family == ink::RocmArchFamily::RDNA4;
    if (is_rdna) {
        check_true("rdna_uses_wave32", prop.warpSize == 32);
        check_true("rdna_never_enables_mfma", !arch.has_mfma_bf16 && !arch.has_mfma_fp8);
    }

    test_rmsnorm();
    test_sconv_static_and_dynamic();
    test_moe_nvfp4_and_mxfp8();
    test_attention_local_and_global_paged();
    test_attention_batched_splitk();
    test_dflash2_kernels();
    test_gpu_sparse_dry_sampled_verify();
    test_bf16_and_nvfp4_gemv();
    test_moe_router_fused();
    test_attention_fa2_mfma_prefill();
    test_dflash2_batched_conv_and_topk16();
    test_attn_res_parN();
    test_attn_res_general_inv_rms();
    test_qrgs_and_kv_sconv_prep_fused();
    test_rollback_conv_states_batch();
    test_dflash2_singlepass_topk16_and_indexed();
    bool is_gfx950 = arch.family == ink::RocmArchFamily::CDNA4 && arch.has_mfma_fp8;
    test_moe_fp8_mfma_and_reduce(is_gfx950);
    test_nvfp4_gemv_dual();
    test_dflash2_topk16_part_merge_large_v();
    test_wave4_fused_kernels();
    test_qwen4_rocm_kernels_parity();

    printf("=== Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
