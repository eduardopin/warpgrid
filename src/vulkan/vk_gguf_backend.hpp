#pragma once
// VkGgufBackend: Vulkan offload of the GenericTransformerModel projections (Q/K/V, O, gate/up, down and,
// when it fits, the LM head) straight from the mmap'd GGUF bytes.
//
// - Device: --vulkan-device <index | case-insensitive substring of the device name or vendor> ("intel",
//   "rtx", "amd", "llvmpipe", ...). Default: discrete GPU > integrated GPU > virtual > other; a software
//   rasterizer (llvmpipe / lavapipe / SwiftShader) only when named explicitly.
// - Budget: vram_budget_gb when > 0, else 70% of the largest DEVICE_LOCAL heap (and at most 90% of the
//   VK_EXT_memory_budget estimate); integrated / unified-memory devices are additionally capped at 50% of
//   host RAM, so the weight copies never push Linux into OOM.
// - upload(): F32 / Q4_0 / Q4_1 / Q8_0 / Q4_K / Q6_K matrices are copied verbatim (no requantization,
//   size padded to 4 bytes) while they fit the remaining budget and maxStorageBufferRange; anything else
//   returns -1 and the caller keeps that matrix on the CPU.
// - matmul() / matmul_group(): x[T, K] is uploaded once, 1..3 batched GEMMs (T on the dispatch z grid)
//   run in ONE VkBatch submit and the outputs come back through persistent staging buffers (device-local
//   scratch + host-visible staging on discrete GPUs, direct mapped access on unified memory): no
//   vkAllocateMemory per call once the scratch reached its high-water mark. Bias is added on the host.
// Thread-safe: every public call takes the backend mutex (the model also serializes its callers).
// Only compiled with -DWARPGRID_VULKAN (make NO_CUDA=1 VULKAN=1); the plain NO_CUDA build never sees it.
#include "../gguf_loader.hpp"
#include "vulkan_kernels.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace ink {

namespace vkb {

using warpgrid::vulkan::DeviceInfo;

inline std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline bool is_software(const DeviceInfo& d) {
    return d.type == VK_PHYSICAL_DEVICE_TYPE_CPU || d.vendor == warpgrid::vulkan::Vendor::Software;
}

// discrete > integrated > virtual > other > software
inline int device_rank(const DeviceInfo& d) {
    if (is_software(d)) return 0;
    switch (d.type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
        default: return 1;
    }
}

// Resolves --vulkan-device. Empty / "auto": best hardware GPU (never a software rasterizer). An integer:
// that index. Anything else: devices whose name or vendor contains the (case-insensitive) string, best
// ranked first (a software device is fine here: it was named). Throws std::invalid_argument when nothing
// matches.
inline uint32_t pick_device(const std::vector<DeviceInfo>& devs, const std::string& spec_in) {
    if (devs.empty()) throw std::invalid_argument("no Vulkan device found");
    const std::string spec = lower(spec_in);
    auto better = [](const DeviceInfo& a, const DeviceInfo* b) {
        return !b || device_rank(a) > device_rank(*b) ||
               (device_rank(a) == device_rank(*b) && a.device_local_bytes > b->device_local_bytes);
    };
    const DeviceInfo* best = nullptr;
    if (spec.empty() || spec == "auto") {
        for (const auto& d : devs)
            if (!is_software(d) && better(d, best)) best = &d;
        if (!best)
            throw std::invalid_argument("no hardware Vulkan GPU found (only a software rasterizer); pass "
                                        "--vulkan-device llvmpipe to use it anyway");
        return best->index;
    }
    if (std::all_of(spec.begin(), spec.end(), [](unsigned char c) { return std::isdigit(c); })) {
        const unsigned long v = std::strtoul(spec.c_str(), nullptr, 10);
        for (const auto& d : devs)
            if (d.index == v) return d.index;
        throw std::invalid_argument("--vulkan-device index " + spec + " out of range (" + std::to_string(devs.size()) +
                                    " devices)");
    }
    for (const auto& d : devs) {
        const bool hit = lower(d.name).find(spec) != std::string::npos ||
                         lower(warpgrid::vulkan::vendor_name(d.vendor)).find(spec) != std::string::npos ||
                         (spec == "lavapipe" || spec == "software" || spec == "cpu" ? is_software(d) : false);
        if (hit && better(d, best)) best = &d;
    }
    if (!best) {
        std::string names;
        for (const auto& d : devs) names += (names.empty() ? "" : ", ") + std::to_string(d.index) + ":" + d.name;
        throw std::invalid_argument("--vulkan-device '" + spec_in + "' matches no device (" + names + ")");
    }
    return best->index;
}

// Weight budget in bytes coordinated with the host RAM envelope.
// host_envelope_bytes: remaining host RAM envelope (from --ram-budget or 70% of MemAvailable); 0 = uncoordinated.
inline uint64_t weight_budget_bytes(const DeviceInfo& d, double budget_gb, uint64_t host_envelope_bytes) {
    uint64_t b;
    if (budget_gb > 0.0) {
        b = static_cast<uint64_t>(budget_gb * 1e9);
    } else {
        b = d.device_local_bytes / 10 * 7;
        if (d.device_local_budget > 0) b = std::min<uint64_t>(b, d.device_local_budget / 10 * 9);
    }
    const bool shares_ram = d.unified_memory || d.type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                            d.type == VK_PHYSICAL_DEVICE_TYPE_CPU;
    if (shares_ram && host_envelope_bytes > 0) {
        // Leave headroom inside the unified host envelope for KV cache, mmap pages, and runtime scratch.
        b = std::min<uint64_t>(b, host_envelope_bytes / 2);
    }
    if (d.device_local_bytes > 0) b = std::min<uint64_t>(b, d.device_local_bytes);
    return b;
}

inline uint64_t host_ram_bytes() {
    const long pages = ::sysconf(_SC_PHYS_PAGES), psz = ::sysconf(_SC_PAGE_SIZE);
    return pages > 0 && psz > 0 ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(psz) : 0;
}

inline uint64_t host_available_ram_bytes() {
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        uint64_t avail = 0;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            char unit[16] = {};
            if (std::sscanf(line, "MemAvailable: %llu %15s", &kb, unit) == 2 && std::strcmp(unit, "kB") == 0) {
                avail = static_cast<uint64_t>(kb) * 1024ull;
                break;
            }
        }
        std::fclose(f);
        if (avail > 0) return avail;
    }
    return host_ram_bytes() / 2;
}

// Vulkan kernel for a GGUF tensor type, or false when the type / shape is not offloadable.
inline bool vk_format_of(uint32_t ggml_type, int64_t K, bool& is_f32, warpgrid::vulkan::GgufFmt& fmt) {
    using warpgrid::vulkan::GgufFmt;
    is_f32 = false;
    switch (ggml_type) {
        case gguf::GGML_F32: is_f32 = true; return K % 4 == 0;
        case gguf::GGML_Q4_0: fmt = GgufFmt::Q4_0; break;
        case gguf::GGML_Q4_1: fmt = GgufFmt::Q4_1; break;
        case gguf::GGML_Q8_0: fmt = GgufFmt::Q8_0; break;
        case gguf::GGML_Q4_K: fmt = GgufFmt::Q4_K; break;
        case gguf::GGML_Q6_K: fmt = GgufFmt::Q6_K; break;
        default: return false;
    }
    return K % warpgrid::vulkan::gguf_fmt_block_elems(fmt) == 0;
}

}  // namespace vkb

class VkGgufBackend {
public:
    VkGgufBackend() = default;
    VkGgufBackend(const VkGgufBackend&) = delete;
    VkGgufBackend& operator=(const VkGgufBackend&) = delete;

    void init(const std::string& device_spec, double budget_gb, uint64_t host_envelope_bytes = 0) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        inst_ = std::make_unique<wv::Instance>("warpgrid-generic");
        const uint32_t idx = vkb::pick_device(inst_->devices(), device_spec);
        const wv::DeviceInfo& di = inst_->devices()[idx];
        ctx_ = std::make_unique<wv::VkContext>(*inst_, di);
        k_ = std::make_unique<wv::VkKernels>(*ctx_);
        batch_ = std::make_unique<wv::VkBatch>(*ctx_, 16);
        const uint64_t env = host_envelope_bytes > 0 ? host_envelope_bytes : (vkb::host_available_ram_bytes() * 7 / 10);
        budget_ = vkb::weight_budget_bytes(di, budget_gb, env);
        // Scratch for activations comes out of the same pool; keep a small reserve for it.
        reserve_ = std::min<uint64_t>(budget_ / 16, 256ull << 20);
        used_ = 0;
        mats_.clear();
    }

    bool ready() const { return ctx_ != nullptr; }
    bool shares_host_ram() const {
        if (!ctx_) return false;
        const auto& d = ctx_->info();
        return d.unified_memory || d.type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
               d.type == VK_PHYSICAL_DEVICE_TYPE_CPU;
    }
    const std::string& device_name() const { return ctx_->info().name; }
    const warpgrid::vulkan::DeviceInfo& device_info() const { return ctx_->info(); }
    uint64_t budget_bytes() const { return budget_; }
    uint64_t resident_bytes() const { return used_; }
    int resident_matrices() const { return static_cast<int>(mats_.size()); }

    // Uploads one [N, K] GGUF matrix (row-major rows of `row_bytes`) verbatim. Returns its id (>= 0), or -1
    // when the type / shape is not supported, it does not fit the remaining budget or a single storage
    // binding, or the allocation fails: the caller then keeps the matrix on the CPU.
    int upload(uint32_t ggml_type, const uint8_t* data, int64_t K, int64_t N) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_ || !data || K <= 0 || N <= 0 || K > (int64_t(1) << 30) || N > (int64_t(1) << 30)) return -1;
        bool f32 = false;
        wv::GgufFmt fmt = wv::GgufFmt::Q4_0;
        if (!vkb::vk_format_of(ggml_type, K, f32, fmt)) return -1;
        const uint64_t raw = f32 ? uint64_t(N) * uint64_t(K) * 4 : wv::gguf_fmt_bytes(fmt, size_t(N), size_t(K));
        const uint64_t padded = wv::pad4(raw);
        if (padded > ctx_->info().max_storage_buffer_range) return -1;
        if (used_ + padded + reserve_ > budget_) return -1;
        auto m = std::make_unique<Mat>();
        try {
            m->buf = wv::VkBuf(*ctx_, padded);
            constexpr uint64_t kChunk = 64ull << 20;  // bounded staging per copy
            for (uint64_t off = 0; off < raw; off += kChunk) m->buf.upload(data + off, std::min(kChunk, raw - off), off);
        } catch (const std::exception&) {
            return -1;  // e.g. VK_ERROR_OUT_OF_DEVICE_MEMORY: this matrix stays on the CPU
        }
        m->f32 = f32;
        m->fmt = fmt;
        m->K = static_cast<uint32_t>(K);
        m->N = static_cast<uint32_t>(N);
        used_ += padded;
        mats_.push_back(std::move(m));
        return static_cast<int>(mats_.size()) - 1;
    }

    // y[t*N + n] = W[n] . x[t*K] (+ bias[n]) for t < T.
    void matmul(int id, const float* x, int T, float* y, const std::vector<float>* bias = nullptr) {
        float* ys[1] = {y};
        const std::vector<float>* bs[1] = {bias};
        matmul_group(&id, 1, x, T, ys, bs);
    }

    // n (1..3) projections of the same x[T, K] (Q/K/V or gate/up): x uploaded once, every GEMM in one submit.
    void matmul_group(const int* ids, int n, const float* x, int T, float* const* ys, const std::vector<float>* const* biases) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ctx_) throw std::runtime_error("VkGgufBackend: not initialized");
        if (n < 1 || n > kMaxGroup || T <= 0) throw std::invalid_argument("VkGgufBackend::matmul_group: bad arguments");
        const Mat* mats[kMaxGroup];
        uint32_t maxN = 0;
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= static_cast<int>(mats_.size()))
                throw std::invalid_argument("VkGgufBackend: matrix id not resident");
            mats[i] = mats_[static_cast<size_t>(ids[i])].get();
            if (mats[i]->K != mats[0]->K) throw std::invalid_argument("VkGgufBackend::matmul_group: K mismatch");
            maxN = std::max(maxN, mats[i]->N);
        }
        const uint32_t K = mats[0]->K;
        const wv::DeviceInfo& di = ctx_->info();
        // Tokens per submit: dispatch z limit and one storage binding per activation buffer.
        const uint64_t range = di.max_storage_buffer_range;
        const uint64_t per_tok = std::max<uint64_t>(uint64_t(K) * 4, uint64_t(maxN) * 4);
        const int tmax = static_cast<int>(std::max<uint64_t>(1, std::min<uint64_t>({uint64_t(di.max_wg_count[2]),
                                                                                    range / per_tok, 4096})));
        for (int t0 = 0; t0 < T; t0 += tmax) {
            const uint32_t tc = static_cast<uint32_t>(std::min(tmax, T - t0));
            const uint64_t xb = uint64_t(tc) * K * 4;
            ensure(dx_, xb, false);
            const bool x_direct = dx_.host_mapped();
            if (x_direct) {
                std::memcpy(dx_.mapped(), x + size_t(t0) * K, xb);
            } else {
                ensure(sx_, xb, true);
                std::memcpy(sx_.mapped(), x + size_t(t0) * K, xb);
            }
            for (int i = 0; i < n; ++i) {
                const uint64_t yb = uint64_t(tc) * mats[i]->N * 4;
                ensure(dy_[i], yb, false);
                if (!dy_[i].host_mapped()) ensure(sy_[i], yb, true);
            }
            batch_->begin();
            if (!x_direct) batch_->copy(sx_, dx_, xb);
            for (int i = 0; i < n; ++i) {
                const Mat& m = *mats[i];
                const wv::BufView xv(dx_, 0, xb), yv(dy_[i], 0, uint64_t(tc) * m.N * 4);
                if (m.f32) k_->gemv_f32(*batch_, m.buf, xv, yv, m.N, m.K, false, tc);
                else k_->gemv_gguf(*batch_, m.fmt, m.buf, xv, yv, m.N, m.K, false, tc);
            }
            for (int i = 0; i < n; ++i)
                if (!dy_[i].host_mapped()) batch_->copy(dy_[i], sy_[i], uint64_t(tc) * mats[i]->N * 4);
            batch_->end();
            batch_->submit_wait();
            for (int i = 0; i < n; ++i) {
                const uint32_t N = mats[i]->N;
                const float* src = static_cast<const float*>(dy_[i].host_mapped() ? dy_[i].mapped() : sy_[i].mapped());
                float* dst = ys[i] + size_t(t0) * N;
                std::memcpy(dst, src, size_t(tc) * N * 4);
                const std::vector<float>* b = biases ? biases[i] : nullptr;
                if (b && !b->empty()) {
                    if (b->size() != N) throw std::invalid_argument("VkGgufBackend: bias length != N");
                    for (uint32_t t = 0; t < tc; ++t)
                        for (uint32_t r = 0; r < N; ++r) dst[size_t(t) * N + r] += (*b)[r];
                }
            }
        }
    }

    static constexpr int kMaxGroup = 3;

private:
    struct Mat {
        warpgrid::vulkan::VkBuf buf;
        bool f32 = false;
        warpgrid::vulkan::GgufFmt fmt = warpgrid::vulkan::GgufFmt::Q4_0;
        uint32_t K = 0, N = 0;
    };

    // Grows a scratch buffer to >= bytes (power-of-two steps, >= 64 KiB): allocations only at new
    // high-water marks, never per call in steady state.
    void ensure(warpgrid::vulkan::VkBuf& b, uint64_t bytes, bool host_visible) {
        if (b.handle() && b.size() >= bytes) return;
        uint64_t sz = 64ull << 10;
        while (sz < bytes) sz <<= 1;
        b = warpgrid::vulkan::VkBuf(*ctx_, sz, host_visible);
    }

    // Declaration order = reverse destruction order: buffers and the batch go before the context, the
    // context before the instance.
    std::unique_ptr<warpgrid::vulkan::Instance> inst_;
    std::unique_ptr<warpgrid::vulkan::VkContext> ctx_;
    std::unique_ptr<warpgrid::vulkan::VkKernels> k_;
    std::unique_ptr<warpgrid::vulkan::VkBatch> batch_;
    std::vector<std::unique_ptr<Mat>> mats_;
    warpgrid::vulkan::VkBuf dx_, sx_, dy_[kMaxGroup], sy_[kMaxGroup];
    uint64_t budget_ = 0, reserve_ = 0, used_ = 0;
    std::mutex mu_;
};

}  // namespace ink
