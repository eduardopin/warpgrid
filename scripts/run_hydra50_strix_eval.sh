#!/usr/bin/env bash
# Self-contained Hydra-50 evaluation runner for real hardware (e.g. Strix Halo gfx1151 / AVX-512).
# Safe & read-only on system/models: builds only inside OUT_DIR (default: /tmp/hydra50-eval).
# Produces a sanitized JSON report (no internal IPs, hostnames, or usernames) with SHA-256 integrity.

set -euo pipefail

REPO_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_DIR="${HYDRA50_OUT_DIR:-/tmp/hydra50-eval}"
mkdir -p "$OUT_DIR"

echo "[hydra50] repo=$REPO_DIR out=$OUT_DIR"
COMMIT_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BRANCH="$(git -C "$REPO_DIR" branch --show-current 2>/dev/null || echo detached)"

# 1. Hardware probe (sanitized: CPU model, ISA, core counts, RAM, GPU arch, ROCm/CUDA version)
CPU_MODEL="$(lscpu 2>/dev/null | awk -F: '/Model name/ {gsub(/^[ \t]+/,"",$2); print $2; exit}' || echo unknown)"
CPU_CORES="$(nproc 2>/dev/null || echo 1)"
HAS_AVX2="$(grep -qw avx2 /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)"
HAS_AVX512F="$(grep -qw avx512f /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)"
HAS_AVX512_VNNI="$(grep -qw avx512_vnni /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)"
HAS_AVX512_BF16="$(grep -qw avx512_bf16 /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)"
MEM_TOTAL_GIB="$(awk '/MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo 2>/dev/null || echo 0)"
ROCM_VER="$(cat /opt/rocm/.info/version 2>/dev/null || echo none)"
GPU_NAME="none"
if command -v rocm-smi >/dev/null 2>&1; then
    GPU_NAME="$(rocm-smi --showproductname 2>/dev/null | awk -F: '/Card Series|Card Model|GFX Version/ {gsub(/^[ \t]+/,"",$2); print $2}' | paste -sd ' / ' - || echo rocm-gpu)"
elif command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1 || echo nvidia-gpu)"
fi

echo "[hydra50] CPU='$CPU_MODEL' threads=$CPU_CORES avx2=$HAS_AVX2 avx512f=$HAS_AVX512F vnni=$HAS_AVX512_VNNI bf16=$HAS_AVX512_BF16 mem=${MEM_TOTAL_GIB}GiB gpu='$GPU_NAME'"

# 2. Discover local DeepSeek/NemoChonk/Qwen4 EXL3/GGUF model directories (only count & format, no private paths)
FOUND_MODELS_FILE="$OUT_DIR/models_inventory.txt"
: > "$FOUND_MODELS_FILE"
for base in /models /data /srv /mnt /opt/models "$HOME/models" "$HOME/projects" "$HOME/.cache/huggingface/hub"; do
    [ -d "$base" ] || continue
    find "$base" -maxdepth 4 -name 'config.json' 2>/dev/null | while read -r cfg; do
        mdir="$(dirname "$cfg")"
        if grep -qiE 'deepseek|nemochonk|qwen|exl3|moe' "$cfg" 2>/dev/null; then
            sz="$(du -sh "$mdir" 2>/dev/null | awk '{print $1}')"
            arch="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("model_type","?"), "L=", d.get("num_hidden_layers","?"), "E=", d.get("n_routed_experts", d.get("num_experts","?")), "k=", d.get("num_experts_per_tok","?"))' "$cfg" 2>/dev/null || echo unknown)"
            echo "$sz | $(basename "$mdir") | $arch | $mdir" >> "$FOUND_MODELS_FILE"
        fi
    done
done
echo "[hydra50] discovered $(wc -l < "$FOUND_MODELS_FILE") MoE model dir(s)"

# 3. Compile & run Hydra-50 unit/parity tests (-O2 -march=native)
printf '#pragma once\n#define WARPGRID_VERSION "hydra50-eval"\n' > "$OUT_DIR/version_stamp.hpp"
echo "[hydra50] compiling standalone parity + kernel harness..."
cat > "$OUT_DIR/test_hydra50_runner.cpp" <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <set>
#include <string>
#include <vector>
#include <functional>

static int g_passed = 0;
static int g_failed = 0;
#define EXPECT_TRUE(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_failed; return; } } while (0)
#define EXPECT_EQ(a, b) do { auto _a=(a); auto _b=(b); if (!(_a == _b)) { fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b); ++g_failed; return; } } while (0)
#define EXPECT_NEAR(a, b, tol) do { double _a=(double)(a), _b=(double)(b); if (std::fabs(_a - _b) > (double)(tol)) { fprintf(stderr, "FAIL %s:%d: |%g - %g| > %g\n", __FILE__, __LINE__, _a, _b, (double)(tol)); ++g_failed; return; } } while (0)
#define EXPECT_LT(a, b) EXPECT_TRUE((a) < (b))
#define EXPECT_GT(a, b) EXPECT_TRUE((a) > (b))
#define EXPECT_LE(a, b) EXPECT_TRUE((a) <= (b))
#define EXPECT_GE(a, b) EXPECT_TRUE((a) >= (b))

#define WARPGRID_NO_CUDA 1
#include "exl3_math.hpp"
#include "ds_cold_moe.hpp"
#include "ds_exl3_cpu_moe.hpp"
#include "ds_q2_cpu_moe.hpp"
#include "ds_hydra_scheduler.hpp"
#include "tests/test_ds_exl3_3tier.inc"
#include "tests/test_ds_hydra50.inc"

static void run_t(const char* name, void (*fn)()) {
    int before = g_failed;
    fn();
    if (g_failed == before) { ++g_passed; printf("[PASS] %s\n", name); }
    else { printf("[FAIL] %s\n", name); }
}

int main() {
    printf("Active Q2 ISA: %s\n", ink::q2_g32_active_isa_name());
    run_t("exl3_mul1_avx2_bit_exact_all_65536", ds_exl3_3tier_tests::test_exl3_mul1_avx2_bit_exact_all_65536);
    run_t("exl3_decode_tile_avx2_bit_exact_all_bits", ds_exl3_3tier_tests::test_exl3_decode_tile_avx2_bit_exact_all_bits);
    run_t("exl3_gemv_avx2_parity_k_and_n_major_multi_m", ds_exl3_3tier_tests::test_exl3_gemv_avx2_parity_k_and_n_major_multi_m);
    run_t("ds_exl3_cpu_moe_executor_swiglu_and_verify_grouping_parity", ds_exl3_3tier_tests::test_ds_exl3_cpu_moe_executor_swiglu_and_verify_grouping_parity);
    run_t("ds_cold_moe_vram_budget_and_100pct_cold_cli", ds_exl3_3tier_tests::test_ds_cold_moe_vram_budget_and_100pct_cold_cli);
    run_t("ds_cold_vram_cache_exact_freq_admission_vs_unfiltered_zipf", ds_exl3_3tier_tests::test_ds_cold_vram_cache_exact_freq_admission_vs_unfiltered_zipf);
    run_t("ds_exl3_ram_tier2_store_budget_and_nvme_spill", ds_exl3_3tier_tests::test_ds_exl3_ram_tier2_store_budget_and_nvme_spill);
    run_t("q2_g32_avx2_matches_scalar_multi_m", ds_hydra50_tests::test_q2_g32_avx2_matches_scalar_multi_m);
    run_t("q2_g32_cpu_moe_executor_swiglu_and_grouping_parity", ds_hydra50_tests::test_q2_g32_cpu_moe_executor_swiglu_and_grouping_parity);
    run_t("q2_g32_quantization_cosine_similarity", ds_hydra50_tests::test_q2_g32_quantization_cosine_similarity);
    run_t("cold_only_mass_pruner_never_drops_vram_resident_and_preserves_mass", ds_hydra50_tests::test_cold_only_mass_pruner_never_drops_vram_resident_and_preserves_mass);
    run_t("union_cost_spec_governor_adapts_k_to_miss_cost", ds_hydra50_tests::test_union_cost_spec_governor_adapts_k_to_miss_cost);
    run_t("ghost_route_prefetcher_dedup_and_deadline_order", ds_hydra50_tests::test_ghost_route_prefetcher_dedup_and_deadline_order);
    run_t("route_trace_roundtrip", ds_hydra50_tests::test_route_trace_roundtrip);
    printf("Hydra-50 parity tests: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
CPP

g++ -O2 -std=c++20 -march=native -I"$REPO_DIR" -I"$REPO_DIR/src" -I"$OUT_DIR" -pthread \
    "$OUT_DIR/test_hydra50_runner.cpp" -o "$OUT_DIR/test_hydra50_runner"
"$OUT_DIR/test_hydra50_runner" | tee "$OUT_DIR/parity_tests.log"

# 4. Run sim_hydra50 in AVX2 mode AND in native (AVX-512 on Zen 5!) mode
echo "[hydra50] running sim_hydra50 (AVX2 baseline)..."
g++ -O3 -std=c++20 -mavx2 -mfma -mf16c -I"$REPO_DIR/src" -pthread \
    "$REPO_DIR/tests/sim_hydra50.cpp" -o "$OUT_DIR/sim_hydra50_avx2"
"$OUT_DIR/sim_hydra50_avx2" > "$OUT_DIR/sim_avx2.log"

if [ "$HAS_AVX512F" = "1" ]; then
    echo "[hydra50] running sim_hydra50 (native AVX-512F)..."
    g++ -O3 -std=c++20 -march=native -I"$REPO_DIR/src" -pthread \
        "$REPO_DIR/tests/sim_hydra50.cpp" -o "$OUT_DIR/sim_hydra50_avx512"
    "$OUT_DIR/sim_hydra50_avx512" > "$OUT_DIR/sim_avx512.log"
else
    cp "$OUT_DIR/sim_avx2.log" "$OUT_DIR/sim_avx512.log"
fi

# 5. Quick NVMe sequential read probe (256 MiB temp file in OUT_DIR, then deleted)
NVME_READ_GBPS="0.0"
if command -v dd >/dev/null 2>&1; then
    dd if=/dev/zero of="$OUT_DIR/nvme_probe.bin" bs=1M count=256 oflag=direct >/dev/null 2>&1 || true
    if [ -f "$OUT_DIR/nvme_probe.bin" ]; then
        NVME_READ_GBPS="$(python3 - "$OUT_DIR/nvme_probe.bin" <<'PY'
import os, sys, time
p = sys.argv[1]
fd = os.open(p, os.O_RDONLY)
t0 = time.perf_counter()
total = 0
while True:
    b = os.read(fd, 4 * 1024 * 1024)
    if not b: break
    total += len(b)
dt = time.perf_counter() - t0
os.close(fd)
print(f"{total / max(dt, 1e-6) / 1e9:.2f}")
PY
)"
        rm -f "$OUT_DIR/nvme_probe.bin"
    fi
fi

# 6. Build sanitized JSON report + SHA-256 checksum
python3 - "$OUT_DIR" "$COMMIT_SHA" "$BRANCH" "$CPU_MODEL" "$CPU_CORES" \
    "$HAS_AVX2" "$HAS_AVX512F" "$HAS_AVX512_VNNI" "$HAS_AVX512_BF16" \
    "$MEM_TOTAL_GIB" "$ROCM_VER" "$GPU_NAME" "$NVME_READ_GBPS" <<'PY'
import hashlib, json, pathlib, re, sys, time

out_dir = pathlib.Path(sys.argv[1])
commit_sha, branch, cpu_model = sys.argv[2], sys.argv[3], sys.argv[4]
cores = int(sys.argv[5])
avx2, avx512f, vnni, bf16 = [int(x) == 1 for x in sys.argv[6:10]]
mem_gib = float(sys.argv[10])
rocm_ver, gpu_name = sys.argv[11], sys.argv[12]
nvme_gbps = float(sys.argv[13])

def parse_sim(path):
    txt = path.read_text() if path.exists() else ""
    stream = {}
    for m in re.finditer(r'^\s*(\d+)\s+threads:\s+([0-9.]+)\s+GB/s', txt, re.M):
        stream[m.group(1)] = float(m.group(2))
    q2 = {}
    for m in re.finditer(r'^\s*Q2-\s*(\d+)t\s+M=(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)%', txt, re.M):
        q2[f"{m.group(1)}t_M{m.group(2)}"] = {
            "ms_per_expert": float(m.group(3)),
            "gweights_per_s": float(m.group(4)),
            "eff_gbps": float(m.group(5)),
            "pct_stream": float(m.group(6)),
        }
    exl3 = {}
    for m in re.finditer(r'^\s*EXL3-(\d+)t\s+M=(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)', txt, re.M):
        exl3[f"{m.group(1)}t_M{m.group(2)}"] = {
            "ms_per_expert": float(m.group(3)),
            "gweights_per_s": float(m.group(4)),
            "eff_gbps": float(m.group(5)),
        }
    return {"stream_gbps": stream, "q2_g32": q2, "exl3": exl3}

parity_txt = (out_dir / "parity_tests.log").read_text()
pm = re.search(r'Hydra-50 parity tests:\s+(\d+)\s+passed,\s+(\d+)\s+failed', parity_txt)
passed = int(pm.group(1)) if pm else 0
failed = int(pm.group(2)) if pm else -1

models = []
if (out_dir / "models_inventory.txt").exists():
    for line in (out_dir / "models_inventory.txt").read_text().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3:
            # Sanitized: omit absolute host path
            models.append({"size": parts[0], "name": parts[1], "arch": parts[2]})

report = {
    "schema_version": "hydra50-strix-report-v1",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "git": {"commit": commit_sha, "branch": branch},
    "hardware_sanitized": {
        "cpu_model": cpu_model,
        "threads": cores,
        "isa": {"avx2": avx2, "avx512f": avx512f, "avx512_vnni": vnni, "avx512_bf16": bf16},
        "os_mem_gib": mem_gib,
        "gpu": gpu_name,
        "rocm_version": rocm_ver,
        "nvme_cached_or_direct_read_gbps": nvme_gbps,
    },
    "discovered_moe_models_sanitized": models,
    "parity_tests": {"passed": passed, "failed": failed},
    "bench_avx2": parse_sim(out_dir / "sim_avx2.log"),
    "bench_avx512_native": parse_sim(out_dir / "sim_avx512.log"),
}

canonical = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
report["sha256"] = hashlib.sha256(canonical).hexdigest()

out_json = out_dir / "hydra50_strix_report.json"
out_json.write_text(json.dumps(report, indent=2) + "\n")
print(f"[hydra50] wrote {out_json} (sha256={report['sha256'][:16]})")
PY

python3 "$REPO_DIR/scripts/validate_hydra50_bundle.py" "$OUT_DIR/hydra50_strix_report.json"
echo "[hydra50] DONE. Sanitized report: $OUT_DIR/hydra50_strix_report.json"
