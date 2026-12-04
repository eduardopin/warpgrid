// WarpGrid portable Vulkan backend: device probe, kernel parity vs CPU golden, bandwidth and
// single-token transformer-block benchmark on every selected Vulkan device.
//
//   make VULKAN=1 tests/test_vulkan_kernels
//   ./tests/test_vulkan_kernels --list-devices
//   ./tests/test_vulkan_kernels --device all            # every device (Intel ANV, NVIDIA, RADV, lavapipe...)
//   ./tests/test_vulkan_kernels --device intel,nvidia --shape llama-8b
//   ./tests/test_vulkan_kernels --device auto --no-bench
//
// Exit code: 0 if every host test and every kernel/block check on every selected device passed.
// With no Vulkan device at all, host tests still run; pass --require-device to make that a failure.
#include "../src/vulkan/vulkan_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace warpgrid::vulkan;

namespace {

int g_passed = 0;
int g_failed = 0;

void report(bool ok, const std::string& what) {
    (ok ? g_passed : g_failed)++;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
}

constexpr double kTol = 1e-4;  // |got - ref| / max(1, |ref|) vs double-accumulated CPU golden

void parity(const std::string& what, const std::vector<float>& got, const std::vector<float>& want, double tol = kTol) {
    size_t worst = 0;
    const double e = max_err(got.data(), want.data(), got.size(), &worst);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%-44s max_err=%.2e (tol %.0e) worst[%zu] got=%.6g ref=%.6g", what.c_str(), e, tol,
                  worst, static_cast<double>(got[worst]), static_cast<double>(want[worst]));
    report(e <= tol && got.size() == want.size(), buf);
}

// ---------------------------------------------------------------------------
// Host-only tests (no GPU needed)
// ---------------------------------------------------------------------------
void host_tests() {
    std::printf("== host tests ==\n");
    // SPIR-V table sanity
    bool ok = static_cast<uint32_t>(Kernel::count) == 7;
    for (const auto& s : spirv::kShaders)
        ok = ok && s.code[0] == 0x07230203u && s.code[1] == 0x00010000u && s.code[4] == 0 && s.words > 5 &&
             s.num_bindings >= 1 && s.num_bindings <= 4 && s.push_constant_bytes % 4 == 0 &&
             s.push_constant_bytes <= 128;  // 128 B is the guaranteed maxPushConstantsSize
    report(ok, "7 SPIR-V 1.0 modules: magic, version, schema, bindings, push <= 128 B");

    // Q4_0 round trip: |w - dq(q(w))| <= |d|/2 except the clamped side (nibble 15 instead of 16,
    // error up to |d|, same as llama.cpp), exact zero block, nibble order
    {
        Rng rng(7);
        const size_t M = 5, K = 96;
        std::vector<float> w(M * K), back(M * K);
        rng.fill(w, -2.0f, 2.0f);
        for (size_t i = 0; i < 32; ++i) w[i] = 0.0f;  // first block all-zero
        auto q = quantize_q4_0(w.data(), M, K);
        dequantize_q4_0(q.data(), M, K, back.data());
        bool rt = q.size() == M * (K / 32) * 5;
        for (size_t r = 0; r < M && rt; ++r)
            for (size_t b = 0; b < K / 32; ++b) {
                float d;
                std::memcpy(&d, &q[(r * (K / 32) + b) * 5], 4);
                for (size_t j = 0; j < 32; ++j) {
                    const size_t i = r * K + b * 32 + j;
                    const bool clamped = d != 0.0f && w[i] / d + 8.5f >= 16.0f;
                    const float bound = std::fabs(d) * (clamped ? 1.0f : 0.5f) + 1e-6f;
                    if (std::fabs(w[i] - back[i]) > bound) rt = false;
                }
            }
        for (size_t i = 0; i < 32; ++i) rt = rt && back[i] == 0.0f;
        report(rt, "Q4_0 round trip within |d|/2 (|d| on the clamped side), zero block exact");

        std::vector<float> one(32, 0.0f);
        one[0] = -8.0f;   // d = 1 -> nibble 0 at element 0 (low nibble, byte 0)
        one[16] = 7.0f;   // element 16 -> high nibble of byte 0 = 15
        auto q1 = quantize_q4_0(one.data(), 1, 32);
        float d1;
        std::memcpy(&d1, &q1[0], 4);
        report(d1 == 1.0f && (q1[1] & 0xFF) == 0xF0, "Q4_0 layout: f32 d, elem j = low nibble, elem j+16 = high nibble");
    }

    // grid_2d covers every group exactly once-or-more and respects max_x
    {
        bool g = true;
        for (uint64_t groups : {1ull, 1000ull, 65535ull, 65536ull, 200001ull}) {
            auto [x, y] = grid_2d(groups, 65535);
            g = g && x <= 65535 && uint64_t(x) * y >= groups && uint64_t(x) * (y - 1) < groups;
        }
        report(g, "grid_2d splits >65535 workgroups into (x, y) without overflow");
    }

    // --device parsing on a synthetic device list
    {
        std::vector<DeviceInfo> devs(4);
        devs[0].index = 0; devs[0].vendor = Vendor::Intel;    devs[0].type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        devs[1].index = 1; devs[1].vendor = Vendor::NVIDIA;   devs[1].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[2].index = 2; devs[2].vendor = Vendor::Software; devs[2].type = VK_PHYSICAL_DEVICE_TYPE_CPU;
        devs[3].index = 3; devs[3].vendor = Vendor::AMD;      devs[3].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[3].device_local_bytes = 16ull << 30;
        devs[1].device_local_bytes = 6ull << 30;
        bool p = select_devices(devs, "all") == std::vector<uint32_t>{0, 1, 2, 3} &&
                 select_devices(devs, "auto") == std::vector<uint32_t>{3} &&
                 select_devices(devs, "intel") == std::vector<uint32_t>{0} &&
                 select_devices(devs, "NVIDIA,intel") == std::vector<uint32_t>{1, 0} &&
                 select_devices(devs, "cpu") == std::vector<uint32_t>{2} &&
                 select_devices(devs, "2,2,0") == std::vector<uint32_t>{2, 0} &&
                 select_devices(devs, "apple").empty();
        bool threw_bad = false, threw_range = false;
        try { select_devices(devs, "geforce"); } catch (const std::invalid_argument&) { threw_bad = true; }
        try { select_devices(devs, "9"); } catch (const std::invalid_argument&) { threw_range = true; }
        report(p && threw_bad && threw_range, "--device all|auto|vendor|index parsing (auto prefers discrete, then VRAM)");
        report(classify_vendor(0x8086, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) == Vendor::Intel &&
                   classify_vendor(0x1002, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) == Vendor::AMD &&
                   classify_vendor(0x10DE, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) == Vendor::NVIDIA &&
                   classify_vendor(0x106B, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) == Vendor::Apple &&
                   classify_vendor(0x10005, VK_PHYSICAL_DEVICE_TYPE_CPU) == Vendor::Software,
               "vendor classification (Intel/AMD/NVIDIA/Apple/Software)");
    }
}

// ---------------------------------------------------------------------------
// Device kernel parity
// ---------------------------------------------------------------------------
std::vector<float> rand_vec(Rng& rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    rng.fill(v, lo, hi);
    return v;
}

void run_one(VkContext& ctx, const std::function<void(VkBatch&)>& rec) {
    VkBatch b(ctx, 16);
    b.begin();
    rec(b);
    b.end();
    b.submit_wait();
}

void kernel_parity(VkContext& ctx, const VkKernels& k) {
    Rng rng(42);

    for (auto [rows, n] : {std::pair<uint32_t, uint32_t>{3, 1000}, {2, 4096}, {1, 7}}) {
        auto x = rand_vec(rng, size_t(rows) * n, -3.0f, 3.0f), w = rand_vec(rng, n, 0.5f, 1.5f);
        std::vector<float> want(x.size());
        ref::rmsnorm(x.data(), w.data(), want.data(), rows, n, 1e-6f);
        VkBuf bx(ctx, x.size() * 4), bw(ctx, w.size() * 4), by(ctx, x.size() * 4);
        bx.upload(x);
        bw.upload(w);
        run_one(ctx, [&](VkBatch& b) { k.rmsnorm(b, bx, bw, by, rows, n, 1e-6f); });
        parity("rmsnorm_f32 rows=" + std::to_string(rows) + " n=" + std::to_string(n), by.download_vec<float>(x.size()), want);
    }

    for (uint32_t n : {1u, 1000u, 100003u}) {
        auto g = rand_vec(rng, n, -12.0f, 12.0f), u = rand_vec(rng, n, -2.0f, 2.0f);
        std::vector<float> want(n);
        ref::silu_mul(g.data(), u.data(), want.data(), n);
        VkBuf bg(ctx, n * 4), bu(ctx, n * 4), bo(ctx, n * 4);
        bg.upload(g);
        bu.upload(u);
        run_one(ctx, [&](VkBatch& b) { k.silu_mul(b, bg, bu, bo, n); });
        parity("silu_mul_f32 n=" + std::to_string(n), bo.download_vec<float>(n), want);
    }

    struct RopeCase { uint32_t pos, hd, heads; float theta; };
    for (auto c : {RopeCase{0, 64, 4, 10000.0f}, RopeCase{7, 128, 8, 10000.0f}, RopeCase{123, 64, 32, 500000.0f},
                   RopeCase{1023, 128, 8, 500000.0f}, RopeCase{32767, 128, 2, 1000000.0f},
                   RopeCase{131071, 128, 4, 10000000.0f}, RopeCase{spirv::kRopeMaxPos - 1, 64, 2, 10000.0f},
                   // fp32 floor(ph/2pi + 0.5) picks the adjacent period here (r = -3.1698 before the wrap fix)
                   RopeCase{1647492, 128, 4, 10000.0f}, RopeCase{1647492, 128, 4, 500000.0f}}) {
        auto x = rand_vec(rng, size_t(c.heads) * c.hd, -2.0f, 2.0f);
        auto want = x;
        ref::rope(want.data(), c.pos, c.hd, c.heads, c.theta);
        VkBuf bx(ctx, x.size() * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) { k.rope(b, bx, c.pos, c.hd, c.heads, c.theta); });
        char nm[96];
        std::snprintf(nm, sizeof(nm), "rope_f32 pos=%u hd=%u heads=%u theta=%.0f", c.pos, c.hd, c.heads, c.theta);
        parity(nm, bx.download_vec<float>(x.size()), want);
    }

    for (auto [M, K] : {std::pair<uint32_t, uint32_t>{513, 1024}, {64, 4096}, {3, 4}}) {
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
        auto y0 = rand_vec(rng, M, -1.0f, 1.0f);
        for (bool acc : {false, true}) {
            std::vector<float> want = y0;
            ref::gemv(W.data(), x.data(), want.data(), M, K, acc);
            VkBuf bW(ctx, W.size() * 4), bx(ctx, K * 4), by(ctx, M * 4);
            bW.upload(W);
            bx.upload(x);
            by.upload(y0);
            run_one(ctx, [&](VkBatch& b) { k.gemv_f32(b, bW, bx, by, M, K, acc); });
            parity("gemv_f32 M=" + std::to_string(M) + " K=" + std::to_string(K) + (acc ? " +=" : ""),
                   by.download_vec<float>(M), want);
        }
    }

    for (auto [M, K] : {std::pair<uint32_t, uint32_t>{513, 2048}, {128, 14336}, {1, 32}}) {
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
        auto q = quantize_q4_0(W.data(), M, K);
        dequantize_q4_0(q.data(), M, K, W.data());  // golden = exact GPU weights
        auto y0 = rand_vec(rng, M, -1.0f, 1.0f);
        for (bool acc : {false, true}) {
            std::vector<float> want = y0;
            ref::gemv(W.data(), x.data(), want.data(), M, K, acc);
            VkBuf bW(ctx, q.size() * 4), bx(ctx, K * 4), by(ctx, M * 4);
            bW.upload(q);
            bx.upload(x);
            by.upload(y0);
            run_one(ctx, [&](VkBatch& b) { k.gemv_q4_0(b, bW, bx, by, M, K, acc); });
            parity("gemv_q4_0 M=" + std::to_string(M) + " K=" + std::to_string(K) + (acc ? " +=" : ""),
                   by.download_vec<float>(M), want);
        }
    }

    for (auto [rows, n, amp] : {std::tuple<uint32_t, uint32_t, float>{4, 1000, 20.0f}, {1, 151936, 30.0f}, {2, 1, 5.0f}}) {
        auto x = rand_vec(rng, size_t(rows) * n, -amp, amp);
        std::vector<float> want(x.size());
        ref::softmax(x.data(), want.data(), rows, n);
        VkBuf bx(ctx, x.size() * 4), by(ctx, x.size() * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) { k.softmax(b, bx, by, rows, n); });
        auto got = by.download_vec<float>(x.size());
        parity("softmax_f32 rows=" + std::to_string(rows) + " n=" + std::to_string(n), got, want);
        double s = 0;
        for (uint32_t i = 0; i < n; ++i) s += got[i];
        report(std::fabs(s - 1.0) < 1e-4, "softmax_f32 row sums to 1 (n=" + std::to_string(n) + ")");
    }

    struct AttnCase { uint32_t seq, heads, kv, D; };
    for (auto c : {AttnCase{1, 8, 2, 64}, AttnCase{77, 8, 2, 64}, AttnCase{300, 32, 8, 128}, AttnCase{1024, 16, 4, 128},
                   AttnCase{129, 4, 4, 256}, AttnCase{4096, 8, 1, 64}}) {
        auto q = rand_vec(rng, size_t(c.heads) * c.D, -1.0f, 1.0f);
        auto Kc = rand_vec(rng, size_t(c.seq) * c.kv * c.D, -1.0f, 1.0f);
        auto Vc = rand_vec(rng, size_t(c.seq) * c.kv * c.D, -1.0f, 1.0f);
        // Sharpen some rows so the online-softmax rescaling path is exercised with large score gaps.
        for (size_t i = 0; i < q.size(); i += 3) q[i] *= 4.0f;
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
        std::vector<float> want(q.size());
        ref::attn_decode(q.data(), Kc.data(), Vc.data(), want.data(), c.seq, c.heads, c.kv, c.D, scale);
        VkBuf bq(ctx, q.size() * 4), bK(ctx, Kc.size() * 4), bV(ctx, Vc.size() * 4), bO(ctx, q.size() * 4);
        bq.upload(q);
        bK.upload(Kc);
        bV.upload(Vc);
        run_one(ctx, [&](VkBatch& b) { k.attn_decode(b, bq, bK, bV, bO, c.seq, c.heads, c.kv, c.D, scale); });
        char nm[96];
        std::snprintf(nm, sizeof(nm), "attn_decode_f32 seq=%u heads=%u kv=%u D=%u", c.seq, c.heads, c.kv, c.D);
        parity(nm, bO.download_vec<float>(q.size()), want);
    }
}

// ---------------------------------------------------------------------------
// Bandwidth + transformer block benchmark
// ---------------------------------------------------------------------------
struct DeviceSummary {
    std::string name;
    int passed = 0, failed = 0;
    double gemv_f32_gbps = 0, gemv_q4_gbps = 0;
    double block_f32_ms = -1, block_q4_ms = -1, block_f32_gbps = 0, block_q4_gbps = 0;
    uint32_t layers = 0;
    std::string shape;
    std::string error;
};

double gemv_bandwidth(VkContext& ctx, const VkKernels& k, bool q4, uint32_t M, uint32_t K, int iters) {
    Rng rng(99);
    const size_t wbytes = q4 ? q4_0_words(M, K) * 4 : size_t(M) * K * 4;
    VkBuf bW(ctx, wbytes), bx(ctx, K * 4), by(ctx, M * 4);
    {
        // Content does not matter for bandwidth; fill in 64 MiB chunks to bound host memory.
        std::vector<uint32_t> chunk(std::min<size_t>(wbytes / 4, 16u << 20));
        for (auto& v : chunk) v = static_cast<uint32_t>(rng.next()) & 0x3F7F7F7Fu;  // finite floats / sane Q4 scales
        for (size_t off = 0; off < wbytes; off += chunk.size() * 4)
            bW.upload(chunk.data(), std::min<size_t>(chunk.size() * 4, wbytes - off), off);
        bx.upload(rand_vec(rng, K, -1.0f, 1.0f));
    }
    const int reps = 10;
    VkBatch b(ctx, reps + 2);
    b.begin();
    for (int r = 0; r < reps; ++r) {
        if (q4) k.gemv_q4_0(b, bW, bx, by, M, K);
        else k.gemv_f32(b, bW, bx, by, M, K);
        b.barrier();
    }
    b.end();
    b.submit_wait();
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) {
        double w = b.submit_wait();
        t.push_back(b.last_gpu_ms() > 0 ? b.last_gpu_ms() : w);
    }
    std::sort(t.begin(), t.end());
    const double ms = t[t.size() / 2] / reps;
    return (static_cast<double>(wbytes) + K * 4.0 + M * 4.0) / (ms * 1e-3) / 1e9;
}

struct Options {
    std::string device = "all";
    std::string shape = "auto";
    bool list_only = false;
    bool bench = true;
    bool require_device = false;
    int iters = 10;
};

uint32_t layers_of(const std::string& shape) { return shape == "llama-8b" ? 32 : shape == "llama-1b" ? 16 : 1; }

DeviceSummary run_device(const Instance& inst, const DeviceInfo& di, const Options& opt) {
    DeviceSummary s;
    s.name = di.name;
    const int p0 = g_passed, f0 = g_failed;
    std::printf("\n== device [%u] %s (%s, %s) ==\n", di.index, di.name.c_str(), vendor_name(di.vendor),
                device_type_name(di.type));
    try {
        VkContext ctx(inst, di);
        VkKernels k(ctx);
        report(true, "7 compute pipelines created from embedded SPIR-V");
        kernel_parity(ctx, k);

        if (opt.bench) {
            const bool gpu = di.is_gpu();
            // GEMV bandwidth: 128 MiB FP32 matrix on GPUs (well above any LLC), 16 MiB on CPU devices.
            uint32_t M = gpu ? 8192 : 2048, K = 4096;
            const uint64_t maxbytes = std::min<uint64_t>(di.max_storage_buffer_range, di.device_local_bytes / 4);
            while (uint64_t(M) * K * 4 > maxbytes && M > 256) M /= 2;
            s.gemv_f32_gbps = gemv_bandwidth(ctx, k, false, M, K, opt.iters);
            s.gemv_q4_gbps = gemv_bandwidth(ctx, k, true, M, K, opt.iters);
            std::printf("  gemv_f32  %ux%u: %7.1f GB/s   gemv_q4_0 %ux%u: %7.1f GB/s (weight bytes streamed)\n", M, K,
                        s.gemv_f32_gbps, M, K, s.gemv_q4_gbps);

            std::string shape = opt.shape;
            if (shape == "auto") shape = gpu ? "llama-1b" : "tiny";
            BlockShape S = shape == "llama-8b" ? BlockShape::llama_8b() : shape == "llama-1b" ? BlockShape::llama_1b()
                                                                                           : BlockShape::tiny();
            s.shape = S.name;
            // Not a failure: e.g. lavapipe caps maxStorageBufferRange at 128 MiB, below one llama-8b FP32 matrix.
            const bool fits = S.largest_matrix_bytes() <= di.max_storage_buffer_range &&
                              S.weight_elems() * 4 <= di.device_local_bytes / 2;
            if (!fits)
                std::printf("  block %s SKIPPED: %.0f MiB matrix vs maxStorageBufferRange %.0f MiB / %.0f MiB memory\n",
                            S.name.c_str(), S.largest_matrix_bytes() / 1048576.0, di.max_storage_buffer_range / 1048576.0,
                            di.device_local_bytes / 1048576.0);
            s.layers = layers_of(S.name);
            const int block_iters = gpu ? opt.iters : 2;
            const uint32_t lps = gpu ? 8 : 1;
            for (bool q4 : {false, true}) {
                if (!fits) break;
                BlockResult r = bench_transformer_block(ctx, k, S, q4, block_iters, lps);
                // End-to-end layer (K up to 14336 reductions, 13 dispatches) vs double golden.
                char nm[128];
                std::snprintf(nm, sizeof(nm), "transformer block %s %s (13 dispatches) vs CPU golden", S.name.c_str(),
                              q4 ? "Q4_0" : "FP32");
                report(r.verified && r.max_err <= kTol, std::string(nm) + " max_err=" + [&] {
                    char e[32];
                    std::snprintf(e, sizeof(e), "%.2e (tol 1e-4)", r.max_err);
                    return std::string(e);
                }());
                const double ms = r.ms_gpu > 0 ? r.ms_gpu : r.ms_wall;
                std::printf("  block %-8s %-4s: %.3f ms/layer (gpu %s, wall %.3f) %.1f MiB/layer -> %.1f GB/s; "
                            "~%.1f tok/s for %u layers (no lm_head)\n",
                            S.name.c_str(), q4 ? "Q4_0" : "FP32", ms, r.ms_gpu > 0 ? "ts" : "n/a", r.ms_wall,
                            r.bytes / (1 << 20), r.gbps, 1000.0 / (ms * s.layers), s.layers);
                (q4 ? s.block_q4_ms : s.block_f32_ms) = ms;
                (q4 ? s.block_q4_gbps : s.block_f32_gbps) = r.gbps;
            }
        }
    } catch (const std::exception& e) {
        s.error = e.what();
        report(false, std::string("device error: ") + e.what());
    }
    s.passed = g_passed - p0;
    s.failed = g_failed - f0;
    return s;
}

void usage(const char* argv0) {
    std::printf(
        "usage: %s [--list-devices] [--device all|auto|intel|amd|nvidia|apple|cpu|<idx>[,...]]\n"
        "          [--shape auto|tiny|llama-1b|llama-8b] [--no-bench] [--iters N] [--require-device]\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage(argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--list-devices") opt.list_only = true;
        else if (a == "--device") opt.device = next();
        else if (a == "--shape") opt.shape = next();
        else if (a == "--no-bench") opt.bench = false;
        else if (a == "--iters") opt.iters = std::max(1, std::atoi(next().c_str()));
        else if (a == "--require-device") opt.require_device = true;
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { usage(argv[0]); return 2; }
    }
    if (opt.shape != "auto" && opt.shape != "tiny" && opt.shape != "llama-1b" && opt.shape != "llama-8b") {
        usage(argv[0]);
        return 2;
    }

    if (!opt.list_only) host_tests();

    std::unique_ptr<Instance> inst;
    try {
        inst = std::make_unique<Instance>();
    } catch (const std::exception& e) {
        std::printf("\nVulkan unavailable: %s\n", e.what());
    }
    const size_t ndev = inst ? inst->devices().size() : 0;
    std::printf("\n== Vulkan devices (instance api %s) ==\n",
                inst ? (std::to_string(VK_API_VERSION_MAJOR(inst->api_version())) + "." +
                        std::to_string(VK_API_VERSION_MINOR(inst->api_version()))).c_str()
                     : "n/a");
    if (inst)
        for (const auto& d : inst->devices()) print_device(d);
    if (ndev == 0) std::printf("  (none)\n");
    if (opt.list_only) return ndev ? 0 : 1;

    std::vector<DeviceSummary> sums;
    if (ndev) {
        std::vector<uint32_t> sel;
        try {
            sel = select_devices(inst->devices(), opt.device);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
        if (sel.empty()) {
            std::printf("\nno device matches --device %s\n", opt.device.c_str());
            report(!opt.require_device, "--device " + opt.device + " matched at least one device");
        }
        for (uint32_t idx : sel) sums.push_back(run_device(*inst, inst->devices()[idx], opt));
    } else {
        report(!opt.require_device, "at least one Vulkan device present (--require-device)");
    }

    std::printf("\n== summary ==\n");
    for (const auto& s : sums) {
        std::printf("  %-40s %3d pass %2d fail", s.name.c_str(), s.passed, s.failed);
        if (s.gemv_f32_gbps > 0)
            std::printf(" | gemv f32 %6.1f GB/s q4 %6.1f GB/s | %s layer f32 %.3f ms q4 %.3f ms", s.gemv_f32_gbps,
                        s.gemv_q4_gbps, s.shape.c_str(), s.block_f32_ms, s.block_q4_ms);
        std::printf("\n");
    }
    std::printf("TOTAL: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
