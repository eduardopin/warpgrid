#pragma once
// Heterogeneous Peer-GPU Expert VRAM Pool (Basalt-inspired Tier L1.5 between primary VRAM and Host RAM).
//
// Allows workstations with asymmetric multi-GPU setups (e.g. RTX 5090 / PRO 6000 primary +
// RTX 3090 / 4090 secondary) to pool secondary GPU VRAM as an overflow bank for MoE experts
// without requiring NCCL or homogeneous Tensor Parallelism.
//
// Works on CUDA (real P2P `cudaMemcpyPeerAsync` or staged fallback) and provides a full
// deterministic host simulation backing under `WARPGRID_NO_CUDA` / unit tests.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
#include <cuda_runtime.h>
#define WARPGRID_PEER_POOL_HAS_CUDA 1
#endif

namespace ink {

enum class PeerExpertRoute : uint8_t {
    LocalVram = 0,
    PeerVramP2P = 1,
    PeerVramStaged = 2,
    HostRam = 3,
    CpuCompute = 4,
};

inline const char* peer_expert_route_name(PeerExpertRoute r) {
    switch (r) {
        case PeerExpertRoute::LocalVram: return "local_vram";
        case PeerExpertRoute::PeerVramP2P: return "peer_vram_p2p";
        case PeerExpertRoute::PeerVramStaged: return "peer_vram_staged";
        case PeerExpertRoute::HostRam: return "host_ram";
        case PeerExpertRoute::CpuCompute: return "cpu_compute";
    }
    return "unknown";
}

struct PeerGpuDeviceInfo {
    int device_id = -1;
    std::string name;
    int cc_major = 0;
    int cc_minor = 0;
    size_t total_vram_bytes = 0;
    size_t usable_vram_bytes = 0;
    bool can_p2p_from_primary = false;
    double est_transfer_gbps = 12.0; // PCIe Gen4 x8 default conservative estimate
};

struct PeerRouteDecision {
    PeerExpertRoute route = PeerExpertRoute::HostRam;
    int peer_device_id = -1;
    double est_ms = 0.0;
};

// Cost-model router choosing between primary VRAM, secondary peer GPU VRAM (P2P or staged),
// host RAM PCIe transfer, and CPU MoE execution based on measured/estimated bandwidth & expert bytes.
inline PeerRouteDecision choose_peer_expert_route(size_t expert_bytes,
                                                  int batch_tokens,
                                                  bool in_local_vram,
                                                  const PeerGpuDeviceInfo* peer_holding_expert,
                                                  double host_pcie_gbps,
                                                  double cpu_compute_ms_for_batch) {
    PeerRouteDecision d;
    if (in_local_vram) {
        d.route = PeerExpertRoute::LocalVram;
        d.est_ms = 0.0;
        return d;
    }
    const double bytes_gb = static_cast<double>(expert_bytes) / 1e9;
    double best_ms = std::numeric_limits<double>::infinity();

    // Option A: Host RAM PCIe stream
    const double h_gbps = std::max(1.0, host_pcie_gbps);
    const double host_ms = (bytes_gb / h_gbps) * 1000.0;
    d.route = PeerExpertRoute::HostRam;
    best_ms = host_ms;

    // Option B: Secondary peer GPU VRAM (faster than RAM when P2P is active or peer link > host link)
    if (peer_holding_expert && peer_holding_expert->device_id >= 0) {
        const double p_gbps = std::max(1.0, peer_holding_expert->est_transfer_gbps);
        // P2P direct DMA avoids host staging overhead; non-P2P staged incurs ~1.35x overhead
        const double factor = peer_holding_expert->can_p2p_from_primary ? 1.0 : 1.35;
        const double peer_ms = (bytes_gb / p_gbps) * 1000.0 * factor;
        if (peer_ms < best_ms) {
            best_ms = peer_ms;
            d.route = peer_holding_expert->can_p2p_from_primary
                          ? PeerExpertRoute::PeerVramP2P
                          : PeerExpertRoute::PeerVramStaged;
            d.peer_device_id = peer_holding_expert->device_id;
        }
    }

    // Option C: CPU MoE compute (typically wins at very small batch M=1..3 when expert is in RAM)
    if (cpu_compute_ms_for_batch > 0.0 && batch_tokens > 0 && cpu_compute_ms_for_batch < best_ms) {
        best_ms = cpu_compute_ms_for_batch;
        d.route = PeerExpertRoute::CpuCompute;
        d.peer_device_id = -1;
    }

    d.est_ms = best_ms;
    return d;
}

// Secondary peer-GPU expert VRAM bank with LFU-aged-LRU replacement policy.
// Stores packed ExpertBlobLayout payloads across 1+ secondary GPUs (or simulated host buffers in tests).
class PeerGpuExpertBank {
public:
    struct Stats {
        uint64_t lookups = 0;
        uint64_t hits = 0;
        uint64_t puts = 0;
        uint64_t evictions = 0;
        uint64_t p2p_transfers = 0;
        uint64_t staged_transfers = 0;
        uint64_t bytes_transferred = 0;
    };

private:
    struct SlotMeta {
        uint64_t key = 0;
        bool occupied = false;
        size_t valid_bytes = 0;
        uint32_t freq = 0;
        uint64_t last_tick = 0;
#ifdef WARPGRID_PEER_POOL_HAS_CUDA
        struct StreamDmaEvent {
            cudaStream_t stream = nullptr;
            std::thread::id owner_tid{};
            cudaEvent_t ev = nullptr;
            bool pending = false;
        };
        std::vector<StreamDmaEvent> stream_dmas;
#endif
    };

    struct PeerArena {
        PeerGpuDeviceInfo info;
        int num_slots = 0;
        size_t slot_stride = 0;
        std::vector<SlotMeta> slots;
        // Real CUDA peer buffer (when cuda_backed_ == true)
        uint8_t* d_ptr = nullptr;
        // Host simulation buffer (when cuda_backed_ == false)
        std::vector<uint8_t> sim_buf;
    };

    mutable std::mutex mu_;
    int primary_device_ = 0;
    size_t slot_stride_ = 0;
    bool cuda_backed_ = false;
    uint64_t tick_ = 0;
    std::vector<PeerArena> peers_;
    // key -> (peer_idx, slot_idx)
    std::unordered_map<uint64_t, std::pair<int, int>> index_;
    Stats stats_;

    static uint64_t make_key(int layer, int expert) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
               static_cast<uint32_t>(expert);
    }

    void maybe_decay_frequencies() {
        if ((tick_ & 4095ULL) != 0ULL) return;
        for (auto& arena : peers_) {
            for (auto& sm : arena.slots) {
                if (sm.occupied) sm.freq >>= 1;
            }
        }
    }

    std::pair<int, int> pick_victim_slot() {
        // First look for any free slot across peers (prefer highest transfer bandwidth peer first).
        int best_peer = -1;
        int best_slot = -1;
        double best_bw = -1.0;
        for (int pi = 0; pi < (int)peers_.size(); ++pi) {
            for (int si = 0; si < peers_[pi].num_slots; ++si) {
                if (!peers_[pi].slots[si].occupied) {
                    if (peers_[pi].info.est_transfer_gbps > best_bw) {
                        best_bw = peers_[pi].info.est_transfer_gbps;
                        best_peer = pi;
                        best_slot = si;
                    }
                    break;
                }
            }
        }
        if (best_peer >= 0) return {best_peer, best_slot};

        // Otherwise evict lowest (freq, last_tick) across all peer arenas.
        uint32_t min_freq = std::numeric_limits<uint32_t>::max();
        uint64_t min_tick = std::numeric_limits<uint64_t>::max();
        for (int pi = 0; pi < (int)peers_.size(); ++pi) {
            for (int si = 0; si < peers_[pi].num_slots; ++si) {
                const auto& sm = peers_[pi].slots[si];
                if (sm.freq < min_freq || (sm.freq == min_freq && sm.last_tick < min_tick)) {
                    min_freq = sm.freq;
                    min_tick = sm.last_tick;
                    best_peer = pi;
                    best_slot = si;
                }
            }
        }
        return {best_peer, best_slot};
    }

public:
    PeerGpuExpertBank() = default;
    ~PeerGpuExpertBank() { release(); }

    PeerGpuExpertBank(const PeerGpuExpertBank&) = delete;
    PeerGpuExpertBank& operator=(const PeerGpuExpertBank&) = delete;

    // Probe all secondary CUDA GPUs on this host (returns empty on single-GPU or NO_CUDA builds).
    static std::vector<PeerGpuDeviceInfo> probe_cuda_peers(int primary_device = 0,
                                                           double reserve_vram_gib = 1.0) {
        std::vector<PeerGpuDeviceInfo> out;
#ifdef WARPGRID_PEER_POOL_HAS_CUDA
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 1) return out;
        const size_t reserve_bytes = static_cast<size_t>(std::max(0.0, reserve_vram_gib) * (1024.0 * 1024.0 * 1024.0));
        for (int dev = 0; dev < count; ++dev) {
            if (dev == primary_device) continue;
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) continue;
            int can_p2p = 0;
            cudaDeviceCanAccessPeer(&can_p2p, primary_device, dev);
            size_t free_b = 0, total_b = 0;
            int prev_dev = primary_device;
            cudaGetDevice(&prev_dev);
            if (cudaSetDevice(dev) == cudaSuccess) {
                cudaMemGetInfo(&free_b, &total_b);
                cudaSetDevice(prev_dev);
            } else {
                total_b = prop.totalGlobalMem;
                free_b = total_b;
            }
            PeerGpuDeviceInfo info;
            info.device_id = dev;
            info.name = prop.name;
            info.cc_major = prop.major;
            info.cc_minor = prop.minor;
            info.total_vram_bytes = total_b;
            info.usable_vram_bytes = (free_b > reserve_bytes) ? (free_b - reserve_bytes) : 0;
            info.can_p2p_from_primary = (can_p2p != 0);
            info.est_transfer_gbps = info.can_p2p_from_primary ? 24.0 : 12.0;
            if (info.usable_vram_bytes > 0) out.push_back(std::move(info));
        }
#else
        (void)primary_device;
        (void)reserve_vram_gib;
#endif
        return out;
    }

    // Initialize bank in either real CUDA mode or host-simulated mode (for portable testing).
    bool init(int primary_device,
              size_t slot_stride_bytes,
              const std::vector<PeerGpuDeviceInfo>& peers,
              bool use_cuda_backend = false) {
        release();
        if (slot_stride_bytes == 0 || peers.empty()) return false;
        primary_device_ = primary_device;
        slot_stride_ = slot_stride_bytes;
        cuda_backed_ = use_cuda_backend;
        stats_ = Stats{};
        tick_ = 0;

        for (const auto& pinfo : peers) {
            int n_slots = static_cast<int>(pinfo.usable_vram_bytes / slot_stride_bytes);
            if (n_slots <= 0) continue;
            PeerArena arena;
            arena.info = pinfo;
            arena.num_slots = n_slots;
            arena.slot_stride = slot_stride_bytes;
            arena.slots.resize(static_cast<size_t>(n_slots));

            if (cuda_backed_) {
#ifdef WARPGRID_PEER_POOL_HAS_CUDA
                int prev_dev = primary_device_;
                cudaGetDevice(&prev_dev);
                if (cudaSetDevice(pinfo.device_id) != cudaSuccess) continue;
                void* ptr = nullptr;
                cudaError_t err = cudaMalloc(&ptr, static_cast<size_t>(n_slots) * slot_stride_bytes);
                if (err != cudaSuccess || !ptr) {
                    cudaSetDevice(prev_dev);
                    continue;
                }
                if (pinfo.can_p2p_from_primary) {
                    cudaSetDevice(primary_device_);
                    cudaError_t p2p_err = cudaDeviceEnablePeerAccess(pinfo.device_id, 0);
                    if (p2p_err != cudaSuccess && p2p_err != cudaErrorPeerAccessAlreadyEnabled) {
                        cudaGetLastError();
                        arena.info.can_p2p_from_primary = false;
                    }
                }
                cudaSetDevice(prev_dev);
                arena.d_ptr = static_cast<uint8_t*>(ptr);
#else
                return false;
#endif
            } else {
                arena.sim_buf.resize(static_cast<size_t>(n_slots) * slot_stride_bytes, 0);
            }
            peers_.push_back(std::move(arena));
        }
        return !peers_.empty();
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu_);
#ifdef WARPGRID_PEER_POOL_HAS_CUDA
        if (cuda_backed_) {
            int prev_dev = primary_device_;
            cudaGetDevice(&prev_dev);
            for (auto& arena : peers_) {
                for (auto& sm : arena.slots) {
                    for (auto& sd : sm.stream_dmas) {
                        if (sd.ev) {
                            if (sd.pending) cudaEventSynchronize(sd.ev);
                            cudaEventDestroy(sd.ev);
                            sd.ev = nullptr;
                            sd.pending = false;
                        }
                    }
                    sm.stream_dmas.clear();
                }
                if (arena.d_ptr) {
                    if (cudaSetDevice(arena.info.device_id) == cudaSuccess) {
                        cudaFree(arena.d_ptr);
                    }
                    arena.d_ptr = nullptr;
                }
            }
            cudaSetDevice(prev_dev);
        }
#endif
        peers_.clear();
        index_.clear();
        slot_stride_ = 0;
        cuda_backed_ = false;
    }

    bool enabled() const {
        std::lock_guard<std::mutex> lk(mu_);
        return !peers_.empty();
    }
    int total_slots() const {
        std::lock_guard<std::mutex> lk(mu_);
        int sum = 0;
        for (const auto& a : peers_) sum += a.num_slots;
        return sum;
    }
    size_t resident_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return index_.size();
    }
    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    const PeerGpuDeviceInfo* find_peer_for_expert(int layer, int expert) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(make_key(layer, expert));
        if (it == index_.end()) return nullptr;
        return &peers_[it->second.first].info;
    }

    // Store an expert blob from host memory into a peer GPU slot.
    // Synchronizes any in-flight async peer DMA on the target slot before overwriting,
    // and publishes metadata ONLY after the copy succeeds.
    bool put_from_host(int layer, int expert, const void* src_host, size_t nbytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (peers_.empty() || !src_host || nbytes == 0 || nbytes > slot_stride_) return false;
        const uint64_t key = make_key(layer, expert);
        ++tick_;
        maybe_decay_frequencies();

        int pi = -1, si = -1;
        bool replacing_existing = false;
        auto it = index_.find(key);
        if (it != index_.end()) {
            pi = it->second.first;
            si = it->second.second;
            replacing_existing = true;
        } else {
            auto victim = pick_victim_slot();
            pi = victim.first;
            si = victim.second;
            if (pi < 0 || si < 0) return false;
        }

        auto& arena = peers_[pi];
        auto& sm = arena.slots[si];
#ifdef WARPGRID_PEER_POOL_HAS_CUDA
        if (cuda_backed_) {
            for (auto& sd : sm.stream_dmas) {
                if (sd.pending && sd.ev) {
                    cudaEventSynchronize(sd.ev);
                    sd.pending = false;
                }
            }
        }
#endif
        // Invalidate old resident entry before mutating slot memory so a copy failure never leaves stale data exposed.
        const bool was_occupied = sm.occupied;
        const uint64_t old_key = sm.key;
        if (was_occupied && !replacing_existing) {
            index_.erase(old_key);
            sm.occupied = false;
            sm.valid_bytes = 0;
            ++stats_.evictions;
        } else if (replacing_existing) {
            index_.erase(key);
            sm.occupied = false;
            sm.valid_bytes = 0;
        }

        const size_t off = static_cast<size_t>(si) * slot_stride_;
        if (cuda_backed_) {
#ifdef WARPGRID_PEER_POOL_HAS_CUDA
            int prev_dev = primary_device_;
            cudaGetDevice(&prev_dev);
            if (cudaSetDevice(arena.info.device_id) != cudaSuccess) return false;
            cudaError_t err = cudaMemcpy(arena.d_ptr + off, src_host, nbytes, cudaMemcpyHostToDevice);
            // For pageable host buffers, cudaMemcpy H2D may return before DMA lands in peer VRAM;
            // synchronize peer default stream so subsequent non-blocking cudaMemcpyPeerAsync reads complete weights.
            if (err == cudaSuccess) {
                err = cudaStreamSynchronize(nullptr);
            }
            cudaSetDevice(prev_dev);
            if (err != cudaSuccess) return false;
#else
            return false;
#endif
        } else {
            std::memcpy(arena.sim_buf.data() + off, src_host, nbytes);
        }

        sm.key = key;
        sm.occupied = true;
        sm.valid_bytes = nbytes;
        sm.freq = replacing_existing ? std::min<uint32_t>(sm.freq + 1, 65535u) : 1u;
        sm.last_tick = tick_;
        index_[key] = {pi, si};
        ++stats_.puts;
        stats_.bytes_transferred += nbytes;
        return true;
    }

    // Fetch an expert blob into destination memory (host buffer in sim mode, primary GPU ptr in CUDA mode).
    bool fetch_expert(int layer, int expert, void* dst_primary, size_t nbytes
#ifdef WARPGRID_PEER_POOL_HAS_CUDA
                      , cudaStream_t stream = nullptr
#endif
    ) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.lookups;
        if (peers_.empty() || !dst_primary || nbytes == 0 || nbytes > slot_stride_) return false;
        auto it = index_.find(make_key(layer, expert));
        if (it == index_.end()) return false;

        const int pi = it->second.first;
        const int si = it->second.second;
        auto& arena = peers_[pi];
        auto& sm = arena.slots[si];
        if (!sm.occupied || nbytes > sm.valid_bytes) return false;

        ++tick_;
        maybe_decay_frequencies();
        sm.freq = std::min<uint32_t>(sm.freq + 1, 65535u);
        sm.last_tick = tick_;

        const size_t off = static_cast<size_t>(si) * slot_stride_;
        if (cuda_backed_) {
#ifdef WARPGRID_PEER_POOL_HAS_CUDA
            cudaError_t err = cudaMemcpyPeerAsync(
                dst_primary, primary_device_,
                arena.d_ptr + off, arena.info.device_id,
                nbytes, stream);
            if (err != cudaSuccess) return false;
            // Track per-(stream, thread) DMA completion events so concurrent fetches on distinct streams
            // (including distinct threads sharing cudaStreamPerThread handle) never overwrite in-flight events.
            const std::thread::id cur_tid = std::this_thread::get_id();
            bool recorded = false;
            for (auto& sd : sm.stream_dmas) {
                if (sd.stream == stream && sd.owner_tid == cur_tid && sd.ev) {
                    if (cudaEventRecord(sd.ev, stream) == cudaSuccess) {
                        sd.pending = true;
                        recorded = true;
                    }
                    break;
                }
            }
            if (!recorded) {
                for (auto& sd : sm.stream_dmas) {
                    if (!sd.ev) continue;
                    if (!sd.pending || cudaEventQuery(sd.ev) == cudaSuccess) {
                        sd.stream = stream;
                        sd.owner_tid = cur_tid;
                        if (cudaEventRecord(sd.ev, stream) == cudaSuccess) {
                            sd.pending = true;
                            recorded = true;
                        }
                        break;
                    }
                }
            }
            if (!recorded) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess && ev &&
                    cudaEventRecord(ev, stream) == cudaSuccess) {
                    sm.stream_dmas.push_back({stream, cur_tid, ev, true});
                } else {
                    if (ev) cudaEventDestroy(ev);
                    cudaStreamSynchronize(stream);
                }
            }
#else
            return false;
#endif
        } else {
            std::memcpy(dst_primary, arena.sim_buf.data() + off, nbytes);
        }

        ++stats_.hits;
        if (arena.info.can_p2p_from_primary) ++stats_.p2p_transfers;
        else ++stats_.staged_transfers;
        stats_.bytes_transferred += nbytes;
        return true;
    }
};

} // namespace ink
