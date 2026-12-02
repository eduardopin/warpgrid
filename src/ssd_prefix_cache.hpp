#pragma once
#include "prefix_cache.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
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

    uint64_t finalize_u64() {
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
        return (static_cast<uint64_t>(state[0]) << 32) | static_cast<uint64_t>(state[1]);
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

class SsdPrefixCacheStore {
    std::string dir_;
    uint64_t model_fingerprint_ = 0;
    size_t max_bytes_ = 0; // 0 = unlimited
    bool enabled_ = false;

    static std::string hash_hex(uint64_t h) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    }

    std::filesystem::path entry_path(uint64_t prefix_hash) const {
        return std::filesystem::path(dir_) / (hash_hex(prefix_hash) + ".wgkv");
    }

    void enforce_quota() const {
        if (!enabled_ || max_bytes_ == 0) return;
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

    void init(const std::string& cache_dir, uint64_t model_fingerprint, double max_gb = 8.0) {
        dir_ = cache_dir;
        model_fingerprint_ = model_fingerprint;
        max_bytes_ = (max_gb > 0.0) ? static_cast<size_t>(max_gb * 1024.0 * 1024.0 * 1024.0) : 0;
        enabled_ = !dir_.empty();
        if (enabled_) {
            std::error_code ec;
            std::filesystem::create_directories(dir_, ec);
            if (ec) {
                fprintf(stderr, "[warpgrid-ssd] Failed to create cache dir %s: %s\n",
                        dir_.c_str(), ec.message().c_str());
                enabled_ = false;
            } else {
                // Restrict cache directory permissions to owner-only (protects cached prompt tokens).
                ::chmod(dir_.c_str(), 0700);
            }
        }
    }

    bool enabled() const { return enabled_; }
    uint64_t model_fingerprint() const { return model_fingerprint_; }
    const std::string& dir() const { return dir_; }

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

        payload.hdr.version = 1;
        payload.hdr.kv_block_size = kKvBlockSize;
        payload.hdr.model_fingerprint = model_fingerprint_;
        payload.hdr.prefix_hash = hash_prefix_tokens(payload.tokens, (int)payload.hdr.num_blocks);
        payload.hdr.global_kv_bytes = payload.global_kv_raw.size();
        payload.hdr.local_snap_bytes = payload.local_snap_raw.size();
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
        for (int b = max_blocks; b >= 1; --b) {
            auto path = entry_path(block_hashes[(size_t)(b - 1)]);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path, ec)) continue;
            if (load_exact_file(path, prompt_tokens, b, out)) {
                return true;
            }
        }
        return false;
    }

private:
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
        out = std::move(tmp);
        return true;
    }
};

} // namespace ink
