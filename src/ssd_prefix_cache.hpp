#pragma once
#include "prefix_cache.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <cerrno>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ink {

// Persistent NVMe SSD backing store for RadixPrefixCache KV blocks + local SWA/sconv boundary snapshots.
// Designed so long contexts (16K-132K+) survive process restarts or model swaps with <1-2s reload.
//
// Safety invariants:
// - Every entry carries a 64-bit model_fingerprint (config + quant layout + tokenizer + RoPE/loop params).
//   Entries with mismatched fingerprints are ignored cleanly (never misapplied).
// - Atomic write-to-tmp + fsync + rename guarantees crash safety.
// - 64-bit payload checksum detects truncated or corrupted cache files.
static constexpr uint32_t kSsdKvFlagLocalFp8 = 1u;
static constexpr uint32_t kSsdKvFlagGlobalInt4Bms = 2u;

struct SsdKvEntryHeader {
    char magic[8] = {'W', 'G', 'K', 'V', '0', '0', '0', '1'};
    uint32_t version = 1;
    uint32_t kv_block_size = kKvBlockSize;
    uint64_t model_fingerprint = 0;
    uint64_t prefix_hash = 0;
    uint32_t num_blocks = 0;
    uint32_t num_global_visits = 0;
    uint32_t num_local_visits = 0;
    uint32_t kv_dim = 0;
    uint32_t num_kv_heads = 0;
    uint32_t hidden_size = 0;
    uint32_t local_cap = 0;
    uint32_t flags = 0;
    uint64_t global_kv_bytes = 0;
    uint64_t local_snap_bytes = 0;
    uint64_t payload_checksum = 0;
};

struct SsdKvPayload {
    SsdKvEntryHeader hdr;
    std::vector<int64_t> tokens;        // length = num_blocks * kKvBlockSize
    std::vector<uint8_t> global_kv_raw; // packed FP8 K/V + FP32 scales across all global visits & blocks
    std::vector<uint8_t> local_snap_raw; // packed local SWA BF16 K/V + sconv states across all visits
};

inline uint64_t fnv1a_64_update(uint64_t h, const void* data, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Compact stdlib-only SHA-256 for collision-resistant model fingerprinting.
struct Sha256Hasher {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void* data, size_t nbytes) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bits += static_cast<uint64_t>(nbytes) * 8ULL;
        size_t i = 0;
        if (buf_len > 0) {
            size_t take = std::min(64 - buf_len, nbytes);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            i += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (i + 64 <= nbytes) {
            compress(p + i);
            i += 64;
        }
        if (i < nbytes) {
            buf_len = nbytes - i;
            std::memcpy(buf, p + i, buf_len);
        }
    }

    std::array<uint8_t, 32> finalize() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
        return out;
    }

    uint64_t finalize_u64() {
        auto d = finalize();
        uint64_t r = 0;
        for (int i = 0; i < 8; ++i) r = (r << 8) | static_cast<uint64_t>(d[i]);
        return r;
    }
};

inline uint64_t compute_ssd_payload_checksum(const SsdKvPayload& p) {
    uint64_t h = 14695981039346656037ULL;
    // Cover all header fields prior to payload_checksum so header tampering is caught.
    h = fnv1a_64_update(h, &p.hdr, offsetof(SsdKvEntryHeader, payload_checksum));
    h = fnv1a_64_update(h, p.tokens.data(), p.tokens.size() * sizeof(int64_t));
    h = fnv1a_64_update(h, p.global_kv_raw.data(), p.global_kv_raw.size());
    h = fnv1a_64_update(h, p.local_snap_raw.data(), p.local_snap_raw.size());
    return h;
}

// Multi-NVMe striping (--ssd-cache dir0,dir1,...,dirN-1).
// An entry is serialized exactly as the single-dir .wgkv stream (entry header | tokens | global KV |
// local snapshots) and split into K <= N contiguous 4 KiB-aligned stripes. Stripe i of prefix hash H
// lives in dirs[(base(H) + i) % N] as "<H>.<i>.wgks"; small entries (< min stripe bytes) use K = 1, so
// they still spread across disks by hash. All K stripes are written/read concurrently (one thread per
// stripe, pread/pwrite straight from/into the payload vectors, no staging copy).
// Integrity: every stripe carries its own header (magic, fingerprint, prefix hash, per-save nonce,
// offset/length, header checksum) and a 64-bit FNV-1a checksum over that header and its data. Any missing,
// truncated, corrupted or mixed-save stripe makes the load a clean miss. Every stripe header and actual file
// size is checked before a single payload byte is allocated, so a forged header cannot size a buffer.
// Commits (stripe renames + stale-stripe cleanup + eviction) are serialized across threads and processes by
// flock() on "<dir0>/.wg-commit.lock"; the stripe data itself is still written in parallel, outside the lock.
static constexpr size_t kSsdMaxStripeDirs = 64;

struct SsdStripeHeader {
    char magic[8] = {'W', 'G', 'K', 'S', '0', '0', '0', '1'};
    uint32_t version = 2;
    uint32_t stripe_index = 0;
    uint32_t num_stripes = 0;
    uint32_t num_dirs = 0;
    uint64_t model_fingerprint = 0;
    uint64_t prefix_hash = 0;
    uint64_t write_nonce = 0;   // unique per save(): stripes from two different saves never mix
    uint64_t total_bytes = 0;   // serialized entry stream size (sum of all stripe_bytes)
    uint64_t stripe_offset = 0; // offset of this stripe inside the entry stream
    uint64_t stripe_bytes = 0;
    uint64_t header_checksum = 0; // FNV-1a over header bytes before this field (checked before allocating)
    uint64_t stripe_checksum = 0; // FNV-1a over header bytes before this field + stripe data
};

struct SsdCacheStats {
    int num_stripes = 0; // number of configured stripe directories
    uint64_t saves = 0;
    uint64_t loads = 0; // successful loads (cache hits served from SSD)
    uint64_t bytes_written = 0;
    uint64_t bytes_read = 0;
    uint64_t write_ns = 0; // wall time spent in successful saves (I/O + checksum + fsync)
    uint64_t read_ns = 0;  // wall time spent in successful loads
    std::vector<uint64_t> stripe_bytes_written; // per directory
    std::vector<uint64_t> stripe_bytes_read;    // per directory
    double write_gbps() const { return write_ns ? (double)bytes_written / (double)write_ns : 0.0; }
    double read_gbps() const { return read_ns ? (double)bytes_read / (double)read_ns : 0.0; }
};

// Split a --ssd-cache value into directories: comma-separated, whitespace-trimmed, empty entries
// dropped, duplicates (after lexical normalization, ignoring trailing '/') removed, order kept.
inline std::vector<std::string> parse_ssd_cache_dirs(const std::string& spec) {
    std::vector<std::string> out;
    std::vector<std::string> keys;
    size_t pos = 0;
    while (pos <= spec.size()) {
        size_t comma = spec.find(',', pos);
        if (comma == std::string::npos) comma = spec.size();
        std::string item = spec.substr(pos, comma - pos);
        size_t b = item.find_first_not_of(" \t\r\n");
        size_t e = item.find_last_not_of(" \t\r\n");
        item = (b == std::string::npos) ? std::string() : item.substr(b, e - b + 1);
        if (!item.empty()) {
            std::string key = std::filesystem::path(item).lexically_normal().string();
            while (key.size() > 1 && key.back() == '/') key.pop_back();
            if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
                keys.push_back(key);
                out.push_back(item);
            }
        }
        pos = comma + 1;
    }
    return out;
}

class SsdPrefixCacheStore {
    std::string dir_;                // first usable directory (the only one in single-dir mode)
    std::vector<std::string> dirs_;  // all usable stripe directories (size 1 = legacy single-dir mode)
    uint64_t model_fingerprint_ = 0;
    size_t max_bytes_ = 0; // 0 = unlimited
    bool enabled_ = false;
    uint64_t min_stripe_bytes_ = 1ull << 20; // entries smaller than this are not split

    struct Telemetry {
        std::atomic<uint64_t> saves{0}, loads{0}, bytes_written{0}, bytes_read{0}, write_ns{0}, read_ns{0};
        std::atomic<uint64_t> dir_written[kSsdMaxStripeDirs] = {};
        std::atomic<uint64_t> dir_read[kSsdMaxStripeDirs] = {};
    };
    std::shared_ptr<Telemetry> tel_ = std::make_shared<Telemetry>();

    static uint64_t now_ns() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void count_io(bool write, size_t dir_idx, uint64_t nbytes) const {
        auto& agg = write ? tel_->bytes_written : tel_->bytes_read;
        auto& per = write ? tel_->dir_written[dir_idx] : tel_->dir_read[dir_idx];
        agg.fetch_add(nbytes, std::memory_order_relaxed);
        per.fetch_add(nbytes, std::memory_order_relaxed);
    }

    static std::string hash_hex(uint64_t h) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    }

    std::filesystem::path entry_path(uint64_t prefix_hash) const {
        return std::filesystem::path(dir_) / (hash_hex(prefix_hash) + ".wgkv");
    }

    // ---- multi-directory striping helpers ----
    struct IoSeg {
        uint8_t* p;
        uint64_t n;
    };

    static std::vector<IoSeg> payload_segments(SsdKvPayload& p) {
        return {
            {reinterpret_cast<uint8_t*>(&p.hdr), (uint64_t)sizeof(SsdKvEntryHeader)},
            {reinterpret_cast<uint8_t*>(p.tokens.data()), (uint64_t)p.tokens.size() * sizeof(int64_t)},
            {p.global_kv_raw.data(), (uint64_t)p.global_kv_raw.size()},
            {p.local_snap_raw.data(), (uint64_t)p.local_snap_raw.size()},
        };
    }

    // Visit the pieces of entry-stream range [off, off+len) as (ptr, nbytes, offset-within-range).
    template <class Fn>
    static bool for_range(const std::vector<IoSeg>& segs, uint64_t off, uint64_t len, Fn&& fn) {
        uint64_t seg_start = 0, rel = 0;
        for (const auto& s : segs) {
            if (len == 0) break;
            const uint64_t seg_end = seg_start + s.n;
            if (s.n > 0 && off < seg_end) {
                const uint64_t in = off - seg_start;
                const uint64_t take = std::min(s.n - in, len);
                if (!fn(s.p + in, take, rel)) return false;
                off += take;
                len -= take;
                rel += take;
            }
            seg_start = seg_end;
        }
        return len == 0;
    }

    static bool pwrite_all(int fd, const uint8_t* p, uint64_t n, uint64_t off) {
        while (n > 0) {
            const size_t chunk = (size_t)std::min<uint64_t>(n, 1ull << 30);
            ssize_t w = ::pwrite(fd, p, chunk, (off_t)off);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
            p += w; n -= (uint64_t)w; off += (uint64_t)w;
        }
        return true;
    }

    static bool pread_all(int fd, uint8_t* p, uint64_t n, uint64_t off) {
        while (n > 0) {
            const size_t chunk = (size_t)std::min<uint64_t>(n, 1ull << 30);
            ssize_t r = ::pread(fd, p, chunk, (off_t)off);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false; // error or truncated stripe
            p += r; n -= (uint64_t)r; off += (uint64_t)r;
        }
        return true;
    }

    static uint64_t stripe_header_checksum(const SsdStripeHeader& sh) {
        return fnv1a_64_update(14695981039346656037ULL, &sh, offsetof(SsdStripeHeader, stripe_checksum));
    }

    static uint64_t stripe_header_only_checksum(const SsdStripeHeader& sh) {
        return fnv1a_64_update(14695981039346656037ULL, &sh, offsetof(SsdStripeHeader, header_checksum));
    }

    // Exclusive flock() on "<dir>/.wg-commit.lock". flock() locks belong to the open file description, so every
    // holder's own open() contends with every other one: threads of this process and other processes alike.
    class CommitLock {
        int fd_ = -1;
    public:
        explicit CommitLock(const std::string& dir) {
            fd_ = ::open((dir + "/.wg-commit.lock").c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (fd_ < 0) return;
            int r;
            do { r = ::flock(fd_, LOCK_EX); } while (r != 0 && errno == EINTR);
            if (r != 0) { ::close(fd_); fd_ = -1; }
        }
        ~CommitLock() { if (fd_ >= 0) ::close(fd_); } // close() releases the lock
        CommitLock(const CommitLock&) = delete;
        CommitLock& operator=(const CommitLock&) = delete;
        bool held() const { return fd_ >= 0; }
    };

    static uint64_t make_write_nonce() {
        static std::atomic<uint64_t> seq{0};
        uint64_t x = now_ns() ^ ((uint64_t)getpid() << 32) ^
                     ((seq.fetch_add(1, std::memory_order_relaxed) + 1) * 0x9E3779B97F4A7C15ULL);
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
        return x | 1ull;
    }

    size_t stripe_dir_index(uint64_t prefix_hash, uint64_t stripe) const {
        uint64_t h = prefix_hash;
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
        return (size_t)((h % dirs_.size() + stripe) % dirs_.size());
    }

    std::filesystem::path stripe_path(uint64_t prefix_hash, uint64_t stripe) const {
        return std::filesystem::path(dirs_[stripe_dir_index(prefix_hash, stripe)]) /
               (hash_hex(prefix_hash) + "." + std::to_string(stripe) + ".wgks");
    }

    // K stripes of `unit` bytes (4 KiB aligned; last one may be shorter, never empty).
    void stripe_layout(uint64_t total, uint64_t& k, uint64_t& unit) const {
        const uint64_t n = dirs_.size();
        k = std::max<uint64_t>(1, std::min<uint64_t>(n, (total + min_stripe_bytes_ - 1) / min_stripe_bytes_));
        unit = (total + k - 1) / k;
        unit = std::max<uint64_t>(4096, (unit + 4095) & ~4095ull);
        k = std::max<uint64_t>(1, (total + unit - 1) / unit);
    }

    void enforce_quota_striped() const {
        namespace fs = std::filesystem;
        struct Group {
            uint64_t size = 0;
            fs::file_time_type mtime{};
            std::vector<fs::path> files;
        };
        // All stripes of one prefix hash are accounted and evicted together (never a half entry).
        std::map<std::string, Group> groups;
        uint64_t total = 0;
        for (const auto& d : dirs_) {
            std::error_code ec;
            for (const auto& de : fs::directory_iterator(d, ec)) {
                if (!de.is_regular_file(ec)) continue;
                if (de.path().extension() != ".wgks") continue;
                const std::string stem = de.path().stem().string(); // "<hash>.<i>"
                const uint64_t sz = (uint64_t)de.file_size(ec);
                if (ec) continue;
                const auto mt = de.last_write_time(ec);
                if (ec) continue;
                Group& g = groups[stem.substr(0, stem.find('.'))];
                if (g.files.empty() || mt > g.mtime) g.mtime = mt;
                g.size += sz;
                g.files.push_back(de.path());
                total += sz;
            }
        }
        if (total <= max_bytes_) return;
        std::vector<const Group*> order;
        order.reserve(groups.size());
        for (const auto& kv : groups) order.push_back(&kv.second);
        std::sort(order.begin(), order.end(), [](const Group* a, const Group* b) { return a->mtime < b->mtime; });
        for (const Group* g : order) {
            if (total <= max_bytes_) break;
            for (const auto& f : g->files) {
                std::error_code ec;
                fs::remove(f, ec);
            }
            total = (total > g->size) ? (total - g->size) : 0;
        }
    }

    void enforce_quota() const {
        if (!enabled_ || max_bytes_ == 0) return;
        if (dirs_.size() > 1) {
            enforce_quota_striped();
            return;
        }
        namespace fs = std::filesystem;
        std::error_code ec;
        struct FileItem {
            fs::path path;
            size_t size;
            fs::file_time_type mtime;
        };
        std::vector<FileItem> files;
        size_t total = 0;
        for (const auto& de : fs::directory_iterator(dir_, ec)) {
            if (!de.is_regular_file(ec)) continue;
            if (de.path().extension() != ".wgkv") continue;
            size_t sz = (size_t)de.file_size(ec);
            auto mt = de.last_write_time(ec);
            if (!ec) {
                files.push_back({de.path(), sz, mt});
                total += sz;
            }
        }
        if (total <= max_bytes_) return;
        std::sort(files.begin(), files.end(), [](const FileItem& a, const FileItem& b) {
            return a.mtime < b.mtime;
        });
        for (const auto& f : files) {
            if (total <= max_bytes_) break;
            fs::remove(f.path, ec);
            if (!ec) total = (total > f.size) ? (total - f.size) : 0;
        }
    }

public:
    SsdPrefixCacheStore() = default;

    // cache_dir: one directory (legacy) or "dir0,dir1,..." to stripe entries across several NVMe mounts.
    // Total quota (max_gb) covers all stripe directories combined.
    void init(const std::string& cache_dir, uint64_t model_fingerprint, double max_gb = 8.0) {
        model_fingerprint_ = model_fingerprint;
        max_bytes_ = (max_gb > 0.0) ? static_cast<size_t>(max_gb * 1024.0 * 1024.0 * 1024.0) : 0;
        tel_ = std::make_shared<Telemetry>();
        dir_.clear();
        dirs_.clear();
        enabled_ = false;
        if (cache_dir.empty()) return;

        namespace fs = std::filesystem;
        std::error_code ec;
        std::vector<std::string> cand;
        // No comma, or an existing directory whose name contains commas: exact legacy single-dir path.
        if (cache_dir.find(',') == std::string::npos || fs::is_directory(cache_dir, ec)) {
            cand.push_back(cache_dir);
        } else {
            cand = parse_ssd_cache_dirs(cache_dir);
        }
        if (cand.size() > kSsdMaxStripeDirs) {
            fprintf(stderr, "[warpgrid-ssd] %zu cache dirs given; using the first %zu\n",
                    cand.size(), kSsdMaxStripeDirs);
            cand.resize(kSsdMaxStripeDirs);
        }
        std::vector<std::string> canon;
        for (const auto& d : cand) {
            ec.clear();
            fs::create_directories(d, ec);
            if (ec) {
                fprintf(stderr, "[warpgrid-ssd] Failed to create cache dir %s: %s\n", d.c_str(), ec.message().c_str());
                continue;
            }
            fs::path c = fs::weakly_canonical(d, ec);
            const std::string key = ec ? d : c.string();
            if (std::find(canon.begin(), canon.end(), key) != canon.end()) {
                fprintf(stderr, "[warpgrid-ssd] Ignoring duplicate cache dir %s\n", d.c_str());
                continue;
            }
            canon.push_back(key);
            // Restrict cache directory permissions to owner-only (protects cached prompt tokens).
            ::chmod(d.c_str(), 0700);
            dirs_.push_back(d);
        }
        if (dirs_.empty()) return;
        if (cand.size() > 1 && dirs_.size() < cand.size()) {
            fprintf(stderr, "[warpgrid-ssd] Using %zu of %zu stripe dirs\n", dirs_.size(), cand.size());
        }
        dir_ = dirs_[0];
        enabled_ = true;
    }

    bool enabled() const { return enabled_; }
    uint64_t model_fingerprint() const { return model_fingerprint_; }
    const std::string& dir() const { return dir_; }
    const std::vector<std::string>& dirs() const { return dirs_; }
    int num_stripes() const { return (int)dirs_.size(); }
    // Entries smaller than this stay in one stripe (placed by hash); larger ones split across up to N dirs.
    void set_min_stripe_bytes(uint64_t b) { min_stripe_bytes_ = std::max<uint64_t>(4096, b); }

    SsdCacheStats stats() const {
        SsdCacheStats s;
        s.num_stripes = num_stripes();
        s.saves = tel_->saves.load(std::memory_order_relaxed);
        s.loads = tel_->loads.load(std::memory_order_relaxed);
        s.bytes_written = tel_->bytes_written.load(std::memory_order_relaxed);
        s.bytes_read = tel_->bytes_read.load(std::memory_order_relaxed);
        s.write_ns = tel_->write_ns.load(std::memory_order_relaxed);
        s.read_ns = tel_->read_ns.load(std::memory_order_relaxed);
        for (size_t i = 0; i < dirs_.size(); ++i) {
            s.stripe_bytes_written.push_back(tel_->dir_written[i].load(std::memory_order_relaxed));
            s.stripe_bytes_read.push_back(tel_->dir_read[i].load(std::memory_order_relaxed));
        }
        return s;
    }

    static uint64_t hash_prefix_tokens(const std::vector<int64_t>& tokens, int num_blocks) {
        uint64_t h = 0;
        for (int b = 0; b < num_blocks; ++b) {
            h = hash_kv_block(h, tokens.data() + (size_t)b * kKvBlockSize, kKvBlockSize);
        }
        return h;
    }

    // Atomic save to NVMe SSD (write tmp -> flush/fsync -> rename).
    bool save(SsdKvPayload payload) const {
        if (!enabled_ || payload.hdr.num_blocks == 0) return false;
        if (payload.tokens.size() != (size_t)payload.hdr.num_blocks * kKvBlockSize) return false;
        const uint64_t t0 = now_ns();

        payload.hdr.version = 1;
        payload.hdr.kv_block_size = kKvBlockSize;
        payload.hdr.model_fingerprint = model_fingerprint_;
        payload.hdr.prefix_hash = hash_prefix_tokens(payload.tokens, (int)payload.hdr.num_blocks);
        payload.hdr.global_kv_bytes = payload.global_kv_raw.size();
        payload.hdr.local_snap_bytes = payload.local_snap_raw.size();
        if (dirs_.size() > 1) return save_striped(payload, t0);
        payload.hdr.payload_checksum = compute_ssd_payload_checksum(payload);

        namespace fs = std::filesystem;
        fs::path final_path = entry_path(payload.hdr.prefix_hash);
        static std::atomic<uint64_t> tmp_seq{0};
        uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
        uint64_t ns = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
        fs::path tmp_path = final_path;
        tmp_path += ".tmp." + std::to_string((int)getpid()) + "." + std::to_string(seq) + "." + std::to_string(ns);

        // O_CREAT | O_EXCL | O_NOFOLLOW + mode 0600: prevents symlink clobber and restricts prompt data to owner.
        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) return false;
        FILE* fp = ::fdopen(fd, "wb");
        if (!fp) {
            ::close(fd);
            std::error_code ec;
            fs::remove(tmp_path, ec);
            return false;
        }
        bool ok = true;
        ok = ok && (std::fwrite(&payload.hdr, sizeof(payload.hdr), 1, fp) == 1);
        if (ok && !payload.tokens.empty()) {
            ok = (std::fwrite(payload.tokens.data(), sizeof(int64_t), payload.tokens.size(), fp) == payload.tokens.size());
        }
        if (ok && !payload.global_kv_raw.empty()) {
            ok = (std::fwrite(payload.global_kv_raw.data(), 1, payload.global_kv_raw.size(), fp) == payload.global_kv_raw.size());
        }
        if (ok && !payload.local_snap_raw.empty()) {
            ok = (std::fwrite(payload.local_snap_raw.data(), 1, payload.local_snap_raw.size(), fp) == payload.local_snap_raw.size());
        }
        if (ok) {
            ok = (std::fflush(fp) == 0) && (::fsync(fileno(fp)) == 0);
        }
        if (std::fclose(fp) != 0) ok = false;
        if (!ok) {
            std::error_code ec;
            fs::remove(tmp_path, ec);
            return false;
        }
        std::error_code ec;
        fs::rename(tmp_path, final_path, ec);
        if (ec) {
            fs::remove(tmp_path, ec);
            return false;
        }
        // Fsync parent directory so the renamed entry is durable across power loss.
        int dfd = ::open(dir_.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) {
            int r = ::fsync(dfd);
            ::close(dfd);
            if (r != 0) return false;
        }
        enforce_quota();
        count_io(true, 0, sizeof(payload.hdr) + payload.tokens.size() * sizeof(int64_t) +
                              payload.global_kv_raw.size() + payload.local_snap_raw.size());
        tel_->saves.fetch_add(1, std::memory_order_relaxed);
        tel_->write_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        return true;
    }

    // Find and load the longest matching prefix block-chain on SSD strictly < tokens.size().
    bool load_longest_match(const std::vector<int64_t>& prompt_tokens, SsdKvPayload& out) const {
        if (!enabled_ || prompt_tokens.size() <= (size_t)kKvBlockSize) return false;
        int max_blocks = (int)((prompt_tokens.size() - 1) / kKvBlockSize);
        if (max_blocks <= 0) return false;

        std::vector<uint64_t> block_hashes((size_t)max_blocks);
        uint64_t h = 0;
        for (int b = 0; b < max_blocks; ++b) {
            h = hash_kv_block(h, prompt_tokens.data() + (size_t)b * kKvBlockSize, kKvBlockSize);
            block_hashes[(size_t)b] = h;
        }

        // Search from longest matching block prefix down to 1 block.
        const bool striped = dirs_.size() > 1;
        for (int b = max_blocks; b >= 1; --b) {
            const uint64_t bh = block_hashes[(size_t)(b - 1)];
            auto path = striped ? stripe_path(bh, 0) : entry_path(bh);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path, ec)) continue;
            const uint64_t t0 = now_ns();
            if (striped ? load_striped(bh, prompt_tokens, b, out) : load_exact_file(path, prompt_tokens, b, out)) {
                tel_->loads.fetch_add(1, std::memory_order_relaxed);
                tel_->read_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

private:
    // Parallel striped save: K stripe tmp files written concurrently (pwrite + fsync), then renamed.
    // Any stripe failure (e.g. ENOSPC on one NVMe) removes every tmp/renamed stripe of this save.
    bool save_striped(SsdKvPayload& payload, uint64_t t0) const {
        namespace fs = std::filesystem;
        const uint64_t h = payload.hdr.prefix_hash;
        payload.hdr.payload_checksum = 0; // striped entries are covered by per-stripe checksums
        const std::vector<IoSeg> segs = payload_segments(payload);
        uint64_t total = 0;
        for (const auto& s : segs) total += s.n;
        uint64_t k = 1, unit = total;
        stripe_layout(total, k, unit);
        const uint64_t nonce = make_write_nonce();

        static std::atomic<uint64_t> tmp_seq{0};
        const std::string tmp_suffix = ".tmp." + std::to_string((int)getpid()) + "." +
                                       std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed)) + "." +
                                       std::to_string(t0);
        std::vector<fs::path> finals(k), tmps(k);
        std::vector<char> ok(k, 0);
        for (uint64_t i = 0; i < k; ++i) {
            finals[i] = stripe_path(h, i);
            tmps[i] = finals[i];
            tmps[i] += tmp_suffix;
        }

        auto write_one = [&](uint64_t i) {
            SsdStripeHeader sh;
            sh.stripe_index = (uint32_t)i;
            sh.num_stripes = (uint32_t)k;
            sh.num_dirs = (uint32_t)dirs_.size();
            sh.model_fingerprint = model_fingerprint_;
            sh.prefix_hash = h;
            sh.write_nonce = nonce;
            sh.total_bytes = total;
            sh.stripe_offset = i * unit;
            sh.stripe_bytes = std::min(unit, total - sh.stripe_offset);
            sh.header_checksum = stripe_header_only_checksum(sh);
            uint64_t csum = stripe_header_checksum(sh);
            int fd = ::open(tmps[i].c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
            if (fd < 0) return;
            bool good = for_range(segs, sh.stripe_offset, sh.stripe_bytes,
                                  [&](const uint8_t* p, uint64_t n, uint64_t rel) {
                                      csum = fnv1a_64_update(csum, p, (size_t)n);
                                      return pwrite_all(fd, p, n, sizeof(SsdStripeHeader) + rel);
                                  });
            sh.stripe_checksum = csum;
            good = good && pwrite_all(fd, reinterpret_cast<const uint8_t*>(&sh), sizeof(sh), 0);
            good = good && (::fsync(fd) == 0);
            if (::close(fd) != 0) good = false;
            ok[i] = good ? 1 : 0;
        };

        std::vector<std::thread> workers;
        workers.reserve((size_t)k);
        for (uint64_t i = 1; i < k; ++i) {
            try {
                workers.emplace_back(write_one, i);
            } catch (...) {
                write_one(i); // thread creation failed: degrade to inline I/O
            }
        }
        write_one(0);
        for (auto& t : workers) t.join();

        auto remove_tmps = [&] {
            for (const auto& t : tmps) {
                std::error_code ec;
                fs::remove(t, ec);
            }
        };
        for (uint64_t i = 0; i < k; ++i) {
            if (!ok[i]) {
                remove_tmps(); // nothing renamed yet: an older entry of this prefix stays intact
                return false;
            }
        }
        // Commit under the store-wide lock so two saves of the same prefix (any thread or process) never
        // interleave their renames into a mixed-nonce, permanently unloadable entry.
        const CommitLock lock(dirs_[0]);
        if (!lock.held()) {
            remove_tmps();
            return false;
        }
        for (uint64_t i = 0; i < k; ++i) {
            std::error_code ec;
            fs::rename(tmps[i], finals[i], ec);
            if (ec) {
                // Partial commit: drop every stripe index of this prefix (just renamed, older or stale) and
                // the remaining temps, so no half entry, orphan stripe or quota drift is left behind.
                // unlink() never removes a directory squatting on a stripe path.
                for (uint64_t j = 0; j < dirs_.size(); ++j) ::unlink(stripe_path(h, j).c_str());
                remove_tmps();
                return false;
            }
        }
        // Drop higher-index stripes left by an older, larger save of the same prefix (keeps quota exact).
        for (uint64_t i = k; i < dirs_.size(); ++i) ::unlink(stripe_path(h, i).c_str());
        // Fsync each stripe's parent directory so the renamed entries are durable across power loss.
        std::vector<char> synced(dirs_.size(), 0);
        bool durable = true;
        for (uint64_t i = 0; i < k; ++i) {
            const size_t di = stripe_dir_index(h, i);
            count_io(true, di, sizeof(SsdStripeHeader) + std::min(unit, total - i * unit));
            if (synced[di]) continue;
            synced[di] = 1;
            int dfd = ::open(dirs_[di].c_str(), O_RDONLY | O_DIRECTORY);
            if (dfd >= 0) {
                if (::fsync(dfd) != 0) durable = false;
                ::close(dfd);
            }
        }
        if (!durable) return false;
        enforce_quota();
        tel_->saves.fetch_add(1, std::memory_order_relaxed);
        tel_->write_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        return true;
    }

    // Parallel striped load. Returns true only if every stripe is present, belongs to the same save,
    // and passes its checksum; otherwise a clean miss (out untouched). A hit refreshes the entry's mtime
    // so quota eviction is LRU, not FIFO.
    bool load_striped(uint64_t h, const std::vector<int64_t>& prompt_tokens, int expected_blocks,
                      SsdKvPayload& out) const {
        const uint64_t n_dirs = dirs_.size();
        std::vector<int> fds; // fds[i] = stripe i, kept open from validation through reading
        struct FdGuard {
            std::vector<int>& v;
            ~FdGuard() { for (int fd : v) ::close(fd); }
        } fd_guard{fds};
        std::vector<SsdStripeHeader> hdrs;
        // Opens stripe i (must be the next one) and validates its header and actual on-disk size.
        auto open_stripe = [&](uint64_t i) {
            const int fd = ::open(stripe_path(h, i).c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            if (fd < 0) return false;
            fds.push_back(fd);
            hdrs.emplace_back();
            SsdStripeHeader& sh = hdrs.back();
            struct stat st{};
            return ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && (uint64_t)st.st_size >= sizeof(sh) &&
                   pread_all(fd, reinterpret_cast<uint8_t*>(&sh), sizeof(sh), 0) &&
                   std::memcmp(sh.magic, "WGKS0001", 8) == 0 && sh.version == 2 &&
                   sh.header_checksum == stripe_header_only_checksum(sh) && sh.stripe_index == i &&
                   sh.num_dirs == n_dirs && sh.num_stripes >= 1 && sh.num_stripes <= n_dirs &&
                   sh.model_fingerprint == model_fingerprint_ && sh.prefix_hash == h &&
                   (uint64_t)st.st_size - sizeof(sh) == sh.stripe_bytes;
        };

        // Phase 1: every stripe header + real file size, then the entry header. Nothing is allocated from a
        // declared size until the stripes on disk add up to exactly that size.
        if (!open_stripe(0)) return false;
        const SsdStripeHeader sh0 = hdrs[0];
        const uint64_t k = sh0.num_stripes;
        const uint64_t unit = sh0.stripe_bytes;
        const uint64_t total = sh0.total_bytes;
        if (sh0.stripe_offset != 0 || unit < sizeof(SsdKvEntryHeader) || unit > total) return false;
        if (k == 1 ? unit != total : ((k - 1) * unit >= total || k * unit < total)) return false;
        uint64_t on_disk = unit;
        for (uint64_t i = 1; i < k; ++i) {
            const uint64_t off = i * unit;
            const uint64_t len = std::min(unit, total - off);
            if (!open_stripe(i)) return false;
            const SsdStripeHeader& sh = hdrs.back();
            if (sh.num_stripes != k || sh.write_nonce != sh0.write_nonce || sh.total_bytes != total ||
                sh.stripe_offset != off || sh.stripe_bytes != len) {
                return false;
            }
            on_disk += len;
        }
        if (on_disk != total) return false;

        SsdKvEntryHeader eh{};
        if (!pread_all(fds[0], reinterpret_cast<uint8_t*>(&eh), sizeof(eh), sizeof(SsdStripeHeader))) return false;
        if (std::memcmp(eh.magic, "WGKV0001", 8) != 0 || eh.version != 1 ||
            eh.kv_block_size != (uint32_t)kKvBlockSize || eh.model_fingerprint != model_fingerprint_ ||
            eh.prefix_hash != h || (int)eh.num_blocks != expected_blocks) {
            return false;
        }
        // Bound entry size against configured quota (or 16 GiB safety cap if unlimited) BEFORE allocating.
        const uint64_t hard_cap = (max_bytes_ > 0) ? (uint64_t)max_bytes_ : (16ULL << 30);
        const uint64_t ntok = (uint64_t)eh.num_blocks * (uint64_t)kKvBlockSize;
        const uint64_t tok_bytes = ntok * sizeof(int64_t);
        if (tok_bytes > total || eh.global_kv_bytes > total || eh.local_snap_bytes > total) return false;
        if (total > hard_cap ||
            total != sizeof(SsdKvEntryHeader) + tok_bytes + eh.global_kv_bytes + eh.local_snap_bytes) {
            return false;
        }

        SsdKvPayload tmp;
        tmp.hdr = eh;
        tmp.tokens.resize((size_t)ntok);
        tmp.global_kv_raw.resize((size_t)eh.global_kv_bytes);
        tmp.local_snap_raw.resize((size_t)eh.local_snap_bytes);
        const std::vector<IoSeg> segs = payload_segments(tmp);

        // Phase 2: read all K stripes concurrently straight into the payload vectors.
        std::vector<char> ok((size_t)k, 0);
        auto read_one = [&](uint64_t i) {
            const SsdStripeHeader& sh = hdrs[i];
            uint64_t csum = stripe_header_checksum(sh);
            const bool good = for_range(segs, sh.stripe_offset, sh.stripe_bytes,
                                        [&](uint8_t* p, uint64_t n, uint64_t rel) {
                if (!pread_all(fds[i], p, n, sizeof(SsdStripeHeader) + rel)) return false;
                csum = fnv1a_64_update(csum, p, (size_t)n);
                return true;
            });
            ok[i] = (good && csum == sh.stripe_checksum) ? 1 : 0;
        };
        std::vector<std::thread> workers;
        workers.reserve((size_t)k);
        for (uint64_t i = 1; i < k; ++i) {
            try {
                workers.emplace_back(read_one, i);
            } catch (...) {
                read_one(i);
            }
        }
        read_one(0);
        for (auto& t : workers) t.join();
        for (uint64_t i = 0; i < k; ++i) {
            if (!ok[i]) return false;
        }
        // Stripe 0 re-read the entry header; it must match what phase 1 validated.
        if (std::memcmp(&tmp.hdr, &eh, sizeof(eh)) != 0) return false;
        // Verify exact token identity (guards against any 64-bit hash collision).
        if (std::memcmp(tmp.tokens.data(), prompt_tokens.data(), (size_t)tok_bytes) != 0) return false;
        for (uint64_t i = 0; i < k; ++i) {
            count_io(false, stripe_dir_index(h, i), sizeof(SsdStripeHeader) + hdrs[i].stripe_bytes);
        }
        ::futimens(fds[0], nullptr); // LRU touch (best effort): eviction ranks a group by its newest mtime
        out = std::move(tmp);
        return true;
    }

    bool load_exact_file(const std::filesystem::path& path,
                         const std::vector<int64_t>& prompt_tokens,
                         int expected_blocks,
                         SsdKvPayload& out) const {
        int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
        if (fd < 0) return false;
        struct stat st_buf{};
        if (::fstat(fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode) || st_buf.st_size < (off_t)sizeof(SsdKvEntryHeader)) {
            ::close(fd);
            return false;
        }
        const uint64_t file_size = static_cast<uint64_t>(st_buf.st_size);
        // Bound single entry size against configured quota (or 16 GiB safety cap if unlimited)
        const uint64_t hard_cap = (max_bytes_ > 0) ? (uint64_t)max_bytes_ : (16ULL << 30);
        if (file_size > hard_cap) {
            ::close(fd);
            return false;
        }
        FILE* fp = ::fdopen(fd, "rb");
        if (!fp) { ::close(fd); return false; }

        SsdKvEntryHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) { std::fclose(fp); return false; }
        if (std::memcmp(hdr.magic, "WGKV0001", 8) != 0 || hdr.version != 1 ||
            hdr.kv_block_size != (uint32_t)kKvBlockSize ||
            hdr.model_fingerprint != model_fingerprint_ ||
            (int)hdr.num_blocks != expected_blocks) {
            std::fclose(fp);
            return false;
        }

        // Validate exact file size BEFORE allocating vectors (prevents OOM from untrusted/corrupted headers).
        const uint64_t ntok_u64 = (uint64_t)hdr.num_blocks * (uint64_t)kKvBlockSize;
        const uint64_t tok_bytes = ntok_u64 * sizeof(int64_t);
        if (hdr.global_kv_bytes > file_size || hdr.local_snap_bytes > file_size ||
            tok_bytes > file_size ||
            sizeof(SsdKvEntryHeader) + tok_bytes > file_size ||
            file_size - (sizeof(SsdKvEntryHeader) + tok_bytes) != hdr.global_kv_bytes + hdr.local_snap_bytes) {
            std::fclose(fp);
            return false;
        }

        const size_t ntok = static_cast<size_t>(ntok_u64);
        SsdKvPayload tmp;
        tmp.hdr = hdr;
        tmp.tokens.resize(ntok);
        if (std::fread(tmp.tokens.data(), sizeof(int64_t), ntok, fp) != ntok) {
            std::fclose(fp);
            return false;
        }
        // Verify exact token identity (guards against any 64-bit hash collision).
        if (std::memcmp(tmp.tokens.data(), prompt_tokens.data(), ntok * sizeof(int64_t)) != 0) {
            std::fclose(fp);
            return false;
        }
        tmp.global_kv_raw.resize((size_t)hdr.global_kv_bytes);
        if (hdr.global_kv_bytes > 0 &&
            std::fread(tmp.global_kv_raw.data(), 1, (size_t)hdr.global_kv_bytes, fp) != (size_t)hdr.global_kv_bytes) {
            std::fclose(fp);
            return false;
        }
        tmp.local_snap_raw.resize((size_t)hdr.local_snap_bytes);
        if (hdr.local_snap_bytes > 0 &&
            std::fread(tmp.local_snap_raw.data(), 1, (size_t)hdr.local_snap_bytes, fp) != (size_t)hdr.local_snap_bytes) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        if (compute_ssd_payload_checksum(tmp) != hdr.payload_checksum) {
            return false;
        }
        count_io(false, 0, file_size);
        ::utimensat(AT_FDCWD, path.c_str(), nullptr, 0); // LRU touch (best effort) so eviction is not FIFO
        out = std::move(tmp);
        return true;
    }
};

} // namespace ink
