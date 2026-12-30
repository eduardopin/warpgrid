#pragma once
// Tier-2 RAM EXL3 CPU MoE executor for DeepSeek-V4.1-Flash 3-tier architecture.
// Clean-room Apache-2.0. Mirrors src/models/qwen4/qwen4_q3_cpu_avx2.hpp design.

#include "exl3_math.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#endif

namespace ink {

// --- EXL3 AVX2 decode primitives ---

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
inline __m256 exl3_decode_mul1_avx2(__m256i idx_u32) {
    const __m256i k_mul = _mm256_set1_epi32(static_cast<int>(0x83DCD12Du));
    __m256i x = _mm256_mullo_epi32(idx_u32, k_mul);
    const __m256i mask_ff = _mm256_set1_epi32(0xFF);
    __m256i b0 = _mm256_and_si256(x, mask_ff);
    __m256i b1 = _mm256_and_si256(_mm256_srli_epi32(x, 8), mask_ff);
    __m256i b2 = _mm256_and_si256(_mm256_srli_epi32(x, 16), mask_ff);
    __m256i b3 = _mm256_srli_epi32(x, 24);
    __m256i byte_sum = _mm256_add_epi32(_mm256_add_epi32(b0, b1), _mm256_add_epi32(b2, b3));
    __m256i sum_fp16 = _mm256_add_epi32(byte_sum, _mm256_set1_epi32(0x6400));
    __m128i lo_16 = _mm256_castsi256_si128(sum_fp16);
    __m128i hi_16 = _mm256_extracti128_si256(sum_fp16, 1);
    __m128i packed = _mm_packus_epi32(lo_16, hi_16);
    __m256 fsum = _mm256_cvtph_ps(packed);
    const float k_inv_f = exl3_f16_bits_to_f32(0x1eee);
    const float k_bias_f = exl3_f16_bits_to_f32(0xc931);
    __m256 v_inv = _mm256_set1_ps(k_inv_f);
    __m256 v_bias = _mm256_set1_ps(k_bias_f);
    __m256 result_f32 = _mm256_fmadd_ps(fsum, v_inv, v_bias);
    __m128i result_f16 = _mm256_cvtps_ph(result_f32, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_cvtph_ps(result_f16);
}

inline void exl3_fwht128_cpu_avx2(float* v, size_t n) {
    const __m256 inv_sqrt128 = _mm256_set1_ps(0.08838834764831845f);
    for (size_t base = 0; base < n; base += 128) {
        for (size_t len = 1; len < 128; len <<= 1) {
            for (size_t i = 0; i < 128; i += (len << 1)) {
                for (size_t j = 0; j < len; j += 8) {
                    if (j + 8 <= len) {
                        __m256 a = _mm256_loadu_ps(&v[base + i + j]);
                        __m256 b = _mm256_loadu_ps(&v[base + i + j + len]);
                        _mm256_storeu_ps(&v[base + i + j], _mm256_add_ps(a, b));
                        _mm256_storeu_ps(&v[base + i + j + len], _mm256_sub_ps(a, b));
                    } else {
                        for (size_t jj = j; jj < len; ++jj) {
                            float a = v[base + i + jj];
                            float b = v[base + i + jj + len];
                            v[base + i + jj] = a + b;
                            v[base + i + jj + len] = a - b;
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < 128; i += 8) {
            __m256 val = _mm256_loadu_ps(&v[base + i]);
            _mm256_storeu_ps(&v[base + i], _mm256_mul_ps(val, inv_sqrt128));
        }
    }
}
#endif

inline void exl3_decode_tile_cpu_fast(const uint32_t* tile_words, int bits_x2, float out_16x16[16][16]) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    for (int lane = 0; lane < 32; ++lane) {
        int r0 = (lane % 4) * 2;
        int c0 = lane / 4;
        uint16_t states[8];
        exl3_extract_dq8_states_cpu(tile_words, static_cast<uint32_t>(lane),
                                    static_cast<uint32_t>(bits_x2), states);
        __m256i idx = _mm256_setr_epi32(states[0], states[1], states[2], states[3],
                                        states[4], states[5], states[6], states[7]);
        __m256 decoded = exl3_decode_mul1_avx2(idx);
        float vals[8];
        _mm256_storeu_ps(vals, decoded);
        int rows[8] = {r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9};
        int cols[8] = {c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8};
        for (int j = 0; j < 8; ++j) {
            out_16x16[rows[j]][cols[j]] = vals[j];
        }
    }
#else
    exl3_decode_tile_cpu(tile_words, bits_x2, out_16x16);
#endif
}

inline void exl3_gemv_cpu_avx2(const float* x, const uint32_t* trellis,
                                const uint16_t* suh, const uint16_t* svh,
                                float* y, uint32_t M, uint32_t N, uint32_t K,
                                int bits_x2, bool n_major) {
    const uint32_t tiles_k = K / 16u;
    const uint32_t tiles_n = N / 16u;
    const size_t tile_words = static_cast<size_t>(exl3_tile_words(static_cast<uint32_t>(bits_x2)));

    std::vector<float> xh(static_cast<size_t>(M) * K);
    for (uint32_t m = 0; m < M; ++m) {
        float* xhm = xh.data() + static_cast<size_t>(m) * K;
        for (uint32_t k = 0; k < K; ++k) {
            xhm[k] = x[static_cast<size_t>(m) * K + k] * exl3_f16_bits_to_f32(suh[k]);
        }
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        exl3_fwht128_cpu_avx2(xhm, K);
#else
        exl3_fwht128_cpu(xhm, K);
#endif
    }

    std::vector<float> yh(static_cast<size_t>(M) * N, 0.0f);

    float tile[16][16];
    if (n_major) {
        const uint32_t n_blocks = tiles_n / 8u;
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            for (uint32_t tk = 0; tk < tiles_k; ++tk) {
                for (uint32_t sub = 0; sub < 8u; ++sub) {
                    const uint32_t tn = nb * 8u + sub;
                    const size_t tile_idx = static_cast<size_t>(nb) * tiles_k * 8u +
                                            static_cast<size_t>(tk) * 8u + sub;
                    exl3_decode_tile_cpu_fast(trellis + tile_idx * tile_words, bits_x2, tile);
                    for (uint32_t m = 0; m < M; ++m) {
                        const float* xhm = xh.data() + static_cast<size_t>(m) * K;
                        float* yhm = yh.data() + static_cast<size_t>(m) * N;
                        for (int r = 0; r < 16; ++r) {
                            float xv = xhm[tk * 16u + static_cast<uint32_t>(r)];
                            for (int c = 0; c < 16; ++c) {
                                yhm[tn * 16u + static_cast<uint32_t>(c)] += xv * tile[r][c];
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                exl3_decode_tile_cpu_fast(trellis + (static_cast<size_t>(tk) * tiles_n + tn) * tile_words,
                                          bits_x2, tile);
                for (uint32_t m = 0; m < M; ++m) {
                    const float* xhm = xh.data() + static_cast<size_t>(m) * K;
                    float* yhm = yh.data() + static_cast<size_t>(m) * N;
                    for (int r = 0; r < 16; ++r) {
                        float xv = xhm[tk * 16u + static_cast<uint32_t>(r)];
                        for (int c = 0; c < 16; ++c) {
                            yhm[tn * 16u + static_cast<uint32_t>(c)] += xv * tile[r][c];
                        }
                    }
                }
            }
        }
    }

    for (uint32_t m = 0; m < M; ++m) {
        float* yhm = yh.data() + static_cast<size_t>(m) * N;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        exl3_fwht128_cpu_avx2(yhm, N);
#else
        exl3_fwht128_cpu(yhm, N);
#endif
        for (uint32_t n = 0; n < N; ++n) {
            y[static_cast<size_t>(m) * N + n] = yhm[n] * exl3_f16_bits_to_f32(svh[n]);
        }
    }
}

// --- Tier-2 RAM Expert Store ---

struct DsExl3RamExpertBlob {
    std::vector<uint8_t> data;
    uint32_t gate_trellis_bytes = 0;
    uint32_t up_trellis_bytes = 0;
    uint32_t down_trellis_bytes = 0;
    uint32_t gate_suh_bytes = 0;
    uint32_t gate_svh_bytes = 0;
    uint32_t up_suh_bytes = 0;
    uint32_t up_svh_bytes = 0;
    uint32_t down_suh_bytes = 0;
    uint32_t down_svh_bytes = 0;
    uint32_t hidden = 0;
    uint32_t intermediate = 0;
    uint32_t bits_x2 = 0;
    bool n_major = false;
};

struct DsExl3RamExpertView {
    const uint32_t* gate_trellis = nullptr;
    const uint16_t* gate_suh = nullptr;
    const uint16_t* gate_svh = nullptr;
    const uint32_t* up_trellis = nullptr;
    const uint16_t* up_suh = nullptr;
    const uint16_t* up_svh = nullptr;
    const uint32_t* down_trellis = nullptr;
    const uint16_t* down_suh = nullptr;
    const uint16_t* down_svh = nullptr;
    uint32_t hidden = 0;
    uint32_t intermediate = 0;
    uint32_t bits_x2 = 0;
    bool n_major = false;

    bool valid() const noexcept { return gate_trellis && up_trellis && down_trellis; }
};

class DsExl3RamExpertStore {
public:
    DsExl3RamExpertStore() = default;

    void set_budget(uint64_t budget_bytes) noexcept { budget_bytes_ = budget_bytes; }
    uint64_t budget_bytes() const noexcept { return budget_bytes_; }
    uint64_t used_bytes() const noexcept { return used_bytes_; }
    uint32_t resident_count() const noexcept { return resident_count_; }
    uint32_t spilled_to_nvme_count() const noexcept { return spilled_count_; }

    bool add(int layer, uint32_t expert_id, DsExl3RamExpertBlob&& blob) {
        uint64_t blob_size = blob.data.size();
        if (used_bytes_ + blob_size > budget_bytes_) {
            ++spilled_count_;
            return false;
        }
        uint64_t key = make_key(layer, expert_id);
        auto it = store_.find(key);
        if (it != store_.end()) {
            used_bytes_ -= it->second.data.size();
            --resident_count_;
        }
        used_bytes_ += blob_size;
        ++resident_count_;
        store_[key] = std::move(blob);
        return true;
    }

    DsExl3RamExpertView find(int layer, uint32_t expert_id) const noexcept {
        DsExl3RamExpertView view{};
        auto it = store_.find(make_key(layer, expert_id));
        if (it == store_.end()) return view;
        const auto& blob = it->second;
        const uint8_t* p = blob.data.data();
        size_t off = 0;
        view.gate_trellis = reinterpret_cast<const uint32_t*>(p + off); off += blob.gate_trellis_bytes;
        view.gate_suh = reinterpret_cast<const uint16_t*>(p + off); off += blob.gate_suh_bytes;
        view.gate_svh = reinterpret_cast<const uint16_t*>(p + off); off += blob.gate_svh_bytes;
        view.up_trellis = reinterpret_cast<const uint32_t*>(p + off); off += blob.up_trellis_bytes;
        view.up_suh = reinterpret_cast<const uint16_t*>(p + off); off += blob.up_suh_bytes;
        view.up_svh = reinterpret_cast<const uint16_t*>(p + off); off += blob.up_svh_bytes;
        view.down_trellis = reinterpret_cast<const uint32_t*>(p + off); off += blob.down_trellis_bytes;
        view.down_suh = reinterpret_cast<const uint16_t*>(p + off); off += blob.down_suh_bytes;
        view.down_svh = reinterpret_cast<const uint16_t*>(p + off);
        view.hidden = blob.hidden;
        view.intermediate = blob.intermediate;
        view.bits_x2 = blob.bits_x2;
        view.n_major = blob.n_major;
        return view;
    }

    bool contains(int layer, uint32_t expert_id) const noexcept {
        return store_.count(make_key(layer, expert_id)) > 0;
    }

    void clear() {
        store_.clear();
        used_bytes_ = 0;
        resident_count_ = 0;
        spilled_count_ = 0;
    }

private:
    static uint64_t make_key(int layer, uint32_t expert_id) noexcept {
        return (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(expert_id);
    }

    std::unordered_map<uint64_t, DsExl3RamExpertBlob> store_;
    uint64_t budget_bytes_ = 0;
    uint64_t used_bytes_ = 0;
    uint32_t resident_count_ = 0;
    uint32_t spilled_count_ = 0;
};

// --- CPU MoE Executor ---

inline float ds_exl3_silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

class DsExl3CpuMoeExecutor {
public:
    struct ExpertTask {
        DsExl3RamExpertView view;
        float route_weight = 0.0f;
        int token_idx = 0;
    };

    struct Stats {
        uint64_t experts_executed = 0;
        uint64_t tokens_batched = 0;
        uint64_t bytes_read = 0;
        uint64_t total_ns = 0;
    };

    explicit DsExl3CpuMoeExecutor(int num_threads = 0) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw <= 0) hw = 4;
        if (num_threads <= 0) num_threads = std::min(8, std::max(2, hw / 2));
        num_threads_ = std::max(1, std::min(num_threads, 64));
        if (num_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(num_threads_ - 1));
            try {
                for (int tid = 1; tid < num_threads_; ++tid) {
                    workers_.emplace_back([this, tid]() { worker_loop(tid); });
                }
            } catch (...) {
                { std::lock_guard<std::mutex> lk(mu_); stop_ = true; ++gen_; }
                cv_.notify_all();
                for (auto& t : workers_) { if (t.joinable()) t.join(); }
                workers_.clear();
                throw;
            }
        }
    }

    ~DsExl3CpuMoeExecutor() {
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; ++gen_; }
        cv_.notify_all();
        for (auto& t : workers_) { if (t.joinable()) t.join(); }
    }

    DsExl3CpuMoeExecutor(const DsExl3CpuMoeExecutor&) = delete;
    DsExl3CpuMoeExecutor& operator=(const DsExl3CpuMoeExecutor&) = delete;

    int num_threads() const noexcept { return num_threads_; }
    const Stats& stats() const noexcept { return stats_; }

    void execute(const float* x_f32, int T, int hidden,
                 const ExpertTask* tasks, int n_tasks,
                 float* out_hidden) {
        if (n_tasks <= 0 || T <= 0 || hidden <= 0) return;

        auto t0 = std::chrono::high_resolution_clock::now();

        cur_x_ = x_f32;
        cur_T_ = T;
        cur_hidden_ = hidden;
        cur_tasks_ = tasks;
        cur_n_tasks_ = n_tasks;
        cur_out_ = out_hidden;

        uint32_t max_inter = 0;
        for (int i = 0; i < n_tasks; ++i) {
            max_inter = std::max(max_inter, tasks[i].view.intermediate);
        }
        cur_max_inter_ = static_cast<int>(max_inter);
        const size_t act_need = static_cast<size_t>(n_tasks) * max_inter;
        if (act_buf_.size() < act_need) act_buf_.resize(act_need);

        run_parallel(1);
        run_parallel(2);

        auto t1 = std::chrono::high_resolution_clock::now();
        uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        stats_.experts_executed += static_cast<uint64_t>(n_tasks);
        stats_.tokens_batched += static_cast<uint64_t>(T);
        stats_.total_ns += ns;
        for (int i = 0; i < n_tasks; ++i) {
            const auto& v = tasks[i].view;
            const uint64_t trellis_per_tile = (static_cast<uint64_t>(v.bits_x2) * 16u * 16u + 63u) / 64u * 4u;
            auto tile_count = [&](uint32_t rows, uint32_t cols) -> uint64_t {
                return ((uint64_t(rows) + 15u) / 16u) * ((uint64_t(cols) + 15u) / 16u);
            };
            const uint64_t suh_svh_per_tile = 2u * 2u;
            auto mat_bytes = [&](uint32_t r, uint32_t c) -> uint64_t {
                uint64_t nt = tile_count(r, c);
                return nt * (trellis_per_tile + suh_svh_per_tile);
            };
            stats_.bytes_read += mat_bytes(v.hidden, v.intermediate) * 2u + mat_bytes(v.intermediate, v.hidden);
        }
    }

private:
    void run_phase(int phase, int tid) noexcept {
        if (phase == 1) {
            const int n = cur_n_tasks_;
            const int begin = (n * tid) / num_threads_;
            const int end = (n * (tid + 1)) / num_threads_;
            for (int t = begin; t < end; ++t) {
                const auto& task = cur_tasks_[t];
                const auto& v = task.view;
                if (!v.valid()) continue;
                const int inter = static_cast<int>(v.intermediate);
                const int K = static_cast<int>(v.hidden);
                const float* xp = cur_x_ + static_cast<size_t>(task.token_idx) * K;
                float* act = act_buf_.data() + static_cast<size_t>(t) * cur_max_inter_;

                std::vector<float> gate_out(static_cast<size_t>(inter));
                std::vector<float> up_out(static_cast<size_t>(inter));

                exl3_gemv_cpu_avx2(xp, v.gate_trellis, v.gate_suh, v.gate_svh,
                                   gate_out.data(), 1, static_cast<uint32_t>(inter),
                                   static_cast<uint32_t>(K),
                                   static_cast<int>(v.bits_x2), v.n_major);
                exl3_gemv_cpu_avx2(xp, v.up_trellis, v.up_suh, v.up_svh,
                                   up_out.data(), 1, static_cast<uint32_t>(inter),
                                   static_cast<uint32_t>(K),
                                   static_cast<int>(v.bits_x2), v.n_major);

                for (int i = 0; i < inter; ++i) {
                    act[i] = ds_exl3_silu_f32(gate_out[static_cast<size_t>(i)]) *
                             up_out[static_cast<size_t>(i)];
                }
            }
        } else {
            const int n = cur_n_tasks_;
            const int begin = (n * tid) / num_threads_;
            const int end = (n * (tid + 1)) / num_threads_;
            for (int t = begin; t < end; ++t) {
                const auto& task = cur_tasks_[t];
                const auto& v = task.view;
                if (!v.valid()) continue;
                const int inter = static_cast<int>(v.intermediate);
                const int K = static_cast<int>(v.hidden);
                const float* act = act_buf_.data() + static_cast<size_t>(t) * cur_max_inter_;
                float* out = cur_out_ + static_cast<size_t>(task.token_idx) * K;

                std::vector<float> down_out(static_cast<size_t>(K));
                exl3_gemv_cpu_avx2(act, v.down_trellis, v.down_suh, v.down_svh,
                                   down_out.data(), 1, static_cast<uint32_t>(K),
                                   static_cast<uint32_t>(inter),
                                   static_cast<int>(v.bits_x2), v.n_major);

                const float w = task.route_weight;
                for (int d = 0; d < K; ++d) {
                    out[d] += down_out[static_cast<size_t>(d)] * w;
                }
            }
        }
    }

    void run_parallel(int phase) noexcept {
        if (num_threads_ <= 1) {
            run_phase(phase, 0);
            return;
        }
        cur_phase_.store(phase, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
        gen_.store(next_gen, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            { std::lock_guard<std::mutex> lk(mu_); }
            cv_.notify_all();
        }
        run_phase(phase, 0);
        const int workers_n = num_threads_ - 1;
        uint32_t wait_spins = 0;
        while (done_count_.load(std::memory_order_acquire) < workers_n) {
            if (++wait_spins < 4000u) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
    }

    void worker_loop(int tid) noexcept {
        uint64_t my_gen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                for (int sp = 0; sp < 2000; ++sp) {
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen) break;
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
            }
            if (g == my_gen) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&]() {
                    return gen_.load(std::memory_order_seq_cst) != my_gen || stop_;
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_) return;
            my_gen = g;
            run_phase(cur_phase_.load(std::memory_order_relaxed), tid);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> cur_phase_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_workers_{0};
    bool stop_ = false;
    Stats stats_{};

    const float* cur_x_ = nullptr;
    int cur_T_ = 0;
    int cur_hidden_ = 0;
    const ExpertTask* cur_tasks_ = nullptr;
    int cur_n_tasks_ = 0;
    int cur_max_inter_ = 0;
    float* cur_out_ = nullptr;
    std::vector<float> act_buf_;
};

} // namespace ink
