# Community Benchmarks — Consumer GPUs, Integrated GPUs & CPUs

This page collects `warpgrid` results from **small boxes**: 6 GB laptop GPUs, integrated GPUs, and plain x86 CPUs.
Each number here comes from a log file or a commit message, cited next to it. If a model or backend was not
run on the reference host, the table says so and gives the reason; the row is not left out.

- **Reference host (all numbers on this page):** Intel Core i5-13450HX (AVX2/FMA, 16 threads) · 37 GiB RAM ·
  NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`, 6 GiB, driver `580.178.04`) · Intel Raptor Lake-S integrated graphics
  (`Intel(R) Graphics (RPL-S)`, Mesa `26.0.8` ANV) · Linux.
- **Code:** branch `feat/phase2-integrated`, up to `ef952e8` (includes Loop 5A CUDA/Tiering median calibration & pinned-RAM snapshots, Loop 5B AVX-VNNI INT8 GEMM + multi-slot GGUF prefix cache, Loop 5C pure C++20 Vulkan `SpvBuilder` + native 18B/20B GGUF `Q4_0`/`Q4_1`, and `MADV_HUGEPAGE` removal). The commit for each step is listed in its table.
- **Raw logs:** `results/20261204-*` in the benchmark workspace. Each table cites the exact file.
- **Peak VRAM / RSS:** **not captured** in the 2026-12-04 logs. The tables report what the engine logged (KV cache
  size, VRAM expert pool, KV bytes per token). New submissions must include peak VRAM/RAM (see
  [Verification checklist](#verification-checklist)).

---

## 1. Hardware & Model Compatibility Matrix

Status values:

- **VERIFIED** — run end to end on the reference host; numbers from the cited log.
- **KERNEL-ONLY** — the backend has kernels and a synthetic block benchmark, but no end-to-end model path.
- **NOT SUPPORTED** — the code refuses or does not implement this combination yet (reason given).
- **NOT TESTED ON THIS HOST** — the code path may exist, but the hardware or checkpoint is not on the reference host.

All "131K" rows use `--max-seq-len 131072`: the KV cache is sized for 131,072 tokens, but the bench prompt is short
(21–36 tokens). The filled long-context runs are the 48,415-token and 96,833-token NIAH runs in [Section 2.2](#22-long-context-niah--striped-prefix-cache-rtx-4050).

| Model family | Backend | Status | Verified result / reason | Source |
|---|---|---|---|---|
| **Inkling-2-Mini** (`Q3_G64` MoE + DFlash 2 FP8 W8A16) | NVIDIA CUDA, RTX 4050 6 GB | **VERIFIED** | `Q3` + SealKV-INT4 KV + DFlash 2: **25.71 tok/s** decode at 131K (`k=4`, Loop 5 `ef952e8`, **7.16×** vs FP8 baseline, `1.04 s` warm load, `num_snapshots=2 +0 VRAM`), **32.87 tok/s** at 16K (`k=5`); NIAH 48,415 tokens **3/3 needles** and 96,833 tokens **3/3 needles** (peak VRAM `5,333 / 6,141 MiB`); `NVFP4` (20 GB) verified at 131K (**3.60 tok/s** no-spec, exact `323`). | `loop5-flagship-benchmarks/loop5_fixed_inkling_q3_131k_dflash2_k4.log`, `multimodel-128k-matrix/inkling_q3_16k_dflash2_k5_auto.log`, `nvfp4-20gb-phase2/nvfp4_131k_nospec.log` |
| Inkling-2-Mini | NVIDIA Vulkan, RTX 4050 | **NOT SUPPORTED** | The Vulkan backend has 7 kernels (`rmsnorm`, `silu_mul`, `rope`, `gemv_f32`, `gemv_q4_0`, `softmax`, `attn_decode`) and no MoE, `Q3_G64`, NVFP4 or SealKV kernels. `src/main.cpp` has no Vulkan model path. | `src/vulkan/`, `tests/test_vulkan_kernels.cpp` |
| Inkling-2-Mini | Intel RPL-S UHD, Mesa ANV Vulkan | **NOT SUPPORTED** | Same as NVIDIA Vulkan: kernels only, no model path. | `src/vulkan/` |
| Inkling-2-Mini | x86_64 AVX2 CPU | **NOT SUPPORTED** standalone | The generic CPU engine does not run Inkling. AVX2 runs only as a tier of the CUDA `--hybrid` path: **10,326 of 33,276** expert calls ran on CPU in the Loop 2C 131K run. | `hillclimb-loop2c-dflash2/bench_131k_dflash2_k4.log` |
| Inkling-2-Mini | AMD ROCm RDNA2/3/4 | **NOT TESTED ON THIS HOST** | No AMD GPU on the reference host. `make ROCM=1 ROCM_PROFILE=consumer` targets `gfx1030,gfx1100,gfx1201`. In ROCm builds, `--kv-int4` falls back to FP8 KV, and `--low-mem` / `--hybrid` are not wired (`src/main.cpp`), so the 6 GB tiering recipe on this page does not apply. Datacenter MI350X results are in the README. | `Makefile`, `src/main.cpp` |
| Inkling-2-Mini | Apple Metal | **NOT TESTED ON THIS HOST** | Linux/NVIDIA host. Earlier M5 Max and 16 GB M4 Mac mini results are in the README. | `README.md` |
| **DeepSeek-R1-Distill-Qwen-1.5B** (`Q4_0` GGUF) | NVIDIA CUDA, RTX 4050 | **NOT SUPPORTED** | GGUF dense families route to the generic **CPU** engine in every build. The isolated DeepSeek CUDA backend (`073e93a`) is not merged into this branch. | `src/main.cpp` (`run_generic_model`) |
| DeepSeek-R1-Distill-Qwen-1.5B | NVIDIA Vulkan, RTX 4050 | **KERNEL-ONLY** | `gemv_q4_0` and a llama-1b-shaped Q4_0 block run on Vulkan (see [2.3](#23-vulkan-loop-3a-intel-anv--rtx-4050)); there is no GGUF model runner on Vulkan. | `tests/test_vulkan_kernels.cpp` |
| DeepSeek-R1-Distill-Qwen-1.5B | Intel RPL-S UHD, Mesa ANV Vulkan | **KERNEL-ONLY** | Same as above. | `tests/test_vulkan_kernels.cpp` |
| DeepSeek-R1-Distill-Qwen-1.5B | x86_64 AVX2/AVX-VNNI CPU | **VERIFIED** | 131K capacity, Loop 5B (`AVX-VNNI` INT8 GEMM + `K=Q8_0/V=Q4_1` + Sink-16 F16): **33.03 tok/s** decode (**3.28×** vs Loop 4B `10.06`), **23.1 tok/s** prefill, 11.8 KB/token (1.59 GB @131K), exact **`\boxed{323}`**. | `loop5-flagship-benchmarks/loop5_clean_deepseek_1.5b_131k.log` |
| DeepSeek-R1-Distill-Qwen-1.5B | AMD ROCm RDNA2/3/4 | **NOT TESTED ON THIS HOST** | No AMD GPU. In a ROCm build this model would still run on the host CPU (generic engine), not on the GPU. | `src/main.cpp` |
| DeepSeek-R1-Distill-Qwen-1.5B | Apple Metal | **NOT TESTED ON THIS HOST** | No Mac. In a Metal build this model would still run on the CPU (generic engine). | `src/main.cpp` |
| **Qwen3-1.7B** (`Q4_0` GGUF) | NVIDIA CUDA, RTX 4050 | **NOT SUPPORTED** | Generic CPU engine only. | `src/main.cpp` |
| Qwen3-1.7B | NVIDIA Vulkan, RTX 4050 | **KERNEL-ONLY** | No GGUF model runner on Vulkan. | `tests/test_vulkan_kernels.cpp` |
| Qwen3-1.7B | Intel RPL-S UHD, Mesa ANV Vulkan | **KERNEL-ONLY** | No GGUF model runner on Vulkan. | `tests/test_vulkan_kernels.cpp` |
| Qwen3-1.7B | x86_64 AVX2/AVX-VNNI CPU | **VERIFIED** | 131K capacity, Loop 5B (`AVX-VNNI`): **28.77 tok/s** decode (**2.66×** vs Loop 4B `10.82`), **24.8 tok/s** prefill, exact **`323`**; live server multi-slot (`max_slots=8`) prefix cache **2,816/2,877 cached** (**25.1×** server TTFT speedup: `80.4 s -> 3.21 s`). | `loop5-flagship-benchmarks/loop5_clean_qwen3_1.7b_131k.log`, `loop5_clean_gguf_prefix_ab.txt` |
| Qwen3-1.7B | AMD ROCm RDNA2/3/4 | **NOT TESTED ON THIS HOST** | No AMD GPU; would run on CPU in a ROCm build. | `src/main.cpp` |
| Qwen3-1.7B | Apple Metal | **NOT TESTED ON THIS HOST** | No Mac; would run on CPU in a Metal build. | `src/main.cpp` |
| **SmolLM3-3B** (`Q4_0` GGUF, NoPE every 4th layer) | NVIDIA CUDA, RTX 4050 | **NOT SUPPORTED** | Generic CPU engine only. | `src/main.cpp` |
| SmolLM3-3B | NVIDIA Vulkan, RTX 4050 | **KERNEL-ONLY** | No GGUF model runner on Vulkan. | `tests/test_vulkan_kernels.cpp` |
| SmolLM3-3B | Intel RPL-S UHD, Mesa ANV Vulkan | **KERNEL-ONLY** | No GGUF model runner on Vulkan. | `tests/test_vulkan_kernels.cpp` |
| SmolLM3-3B | x86_64 AVX2/AVX-VNNI CPU | **VERIFIED** | 131K capacity, Loop 5B (`AVX-VNNI`): **17.81 tok/s** decode (**2.56×** vs Loop 4B `6.97`), **13.8 tok/s** prefill, 30.4 KB/token (4.08 GB @131K), exact **`323`**. | `loop5-flagship-benchmarks/loop5_clean_smollm3_3b_131k.log` |
| **DeepSeek-R1-Distill-Llama-8B** (`Q4_K_M` GGUF, 4.92 GB) | x86_64 AVX-VNNI CPU | **VERIFIED** | 131K native Llama-3 RoPE + `Q4_K+Q6_K` AVX-VNNI + Loop 4B KV (7.25 GB @131K): **5.62 tok/s** decode, 4.1 tok/s prefill, exact **`\boxed{323}`**. | `loop5-flagship-benchmarks/loop5_clean_deepseek_llama_8b_131k.log` |
| **Qwen3-14B** (`Q4_K_M` GGUF, 9.00 GB, 40L) | x86_64 AVX-VNNI CPU | **VERIFIED** | 131K capacity + `Q4_K+Q6_K` AVX-VNNI + Loop 4B KV (9.06 GB @131K): **2.09–2.11 tok/s** decode, 2.4–2.9 tok/s prefill, exact **`323`**. | `loop5-flagship-benchmarks/loop5_clean_qwen3_14b_131k_323.log` |
| SmolLM3-3B | AMD ROCm RDNA2/3/4 | **NOT TESTED ON THIS HOST** | No AMD GPU; would run on CPU in a ROCm build. | `src/main.cpp` |
| SmolLM3-3B | Apple Metal | **NOT TESTED ON THIS HOST** | No Mac; would run on CPU in a Metal build. | `src/main.cpp` |
| **Qwen3.5-4B** (`Q5_K_M` GGUF) | NVIDIA CUDA, RTX 4050 | **NOT SUPPORTED** | Qwen3.5 has hybrid Gated-DeltaNet linear attention. The generic engine detects it and refuses: *"hybrid Gated-DeltaNet linear attention … is detected but not yet executed by the generic CPU engine"*. `Q5_K` dequant/dot kernels already exist. | `src/model_family.hpp` |
| Qwen3.5-4B | NVIDIA Vulkan, RTX 4050 | **NOT SUPPORTED** | No DeltaNet, no `Q5_K` kernel, no model path on Vulkan. | `src/vulkan/` |
| Qwen3.5-4B | Intel RPL-S UHD, Mesa ANV Vulkan | **NOT SUPPORTED** | Same as above. | `src/vulkan/` |
| Qwen3.5-4B | x86_64 AVX2 CPU | **NOT SUPPORTED** | Same DeltaNet refusal in the generic CPU engine. The checkpoint is on the host (3,143,656,608 bytes) but was not run. | `src/model_family.hpp` |
| Qwen3.5-4B | AMD ROCm RDNA2/3/4 | **NOT SUPPORTED** | Generic engine refuses DeltaNet in every build. | `src/model_family.hpp` |
| Qwen3.5-4B | Apple Metal | **NOT SUPPORTED** | Generic engine refuses DeltaNet in every build. | `src/model_family.hpp` |
| **Qwen4-35B-A3B** (`NVFP4` MoE + Gated DeltaNet) | NVIDIA CUDA, RTX 4050 6 GB | **NOT TESTED ON THIS HOST** | The checkpoint is not on this host. The CUDA `Qwen4Model` has no VRAM+RAM+NVMe tiering (`src/qwen4_model.*`), and 35B parameters at ~4 bits/weight are ≥ 17.5 GB before scales, about 3× the 6 GB VRAM. DGX Spark (`sm_121a`) results are in `PLAN-QWEN4.md`. | `src/qwen4_model.cu`, `PLAN-QWEN4.md` |
| Qwen4-35B-A3B | NVIDIA Vulkan, RTX 4050 | **NOT SUPPORTED** | No model path on Vulkan. | `src/vulkan/` |
| Qwen4-35B-A3B | Intel RPL-S UHD, Mesa ANV Vulkan | **NOT SUPPORTED** | No model path on Vulkan. | `src/vulkan/` |
| Qwen4-35B-A3B | x86_64 AVX2 CPU | **NOT SUPPORTED** | Qwen4 routes to the CUDA `Qwen4Model`; the generic CPU engine refuses MoE and DeltaNet. | `src/main.cpp`, `src/model_family.hpp` |
| Qwen4-35B-A3B | AMD ROCm RDNA2/3/4 | **NOT SUPPORTED** | `Qwen4Model` is compiled only in CUDA builds (`#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)`). | `src/main.cpp` |
| Qwen4-35B-A3B | Apple Metal | **NOT SUPPORTED** | CUDA-only backend (same guard). | `src/main.cpp` |

---

## 2. 128K Context & Hill-Climbing Progression

### 2.1 Inkling-2-Mini `Q3` on RTX 4050 6 GB (CUDA, `--max-slots 1`, `--no-vision`, auto `--low-mem`)

Every run below loads the `Q3_G64` checkpoint (expert slot = 3.32 MiB in every log). The bench is a short
`17 × 19` prompt (31 tokens, or 36 tokens in the DFlash 2 runs), and every run reached `323` in the output.
The number of decode tokens differs between rows (63, 101, 85, 124, 127), so compare the rows as trends, not as
exact A/B pairs.

| Step | Change | Decode @ 131K | Decode @ 16K | vs FP8 baseline @ 131K | KV cache @ 131K | VRAM expert pool @ 131K | Logs |
|---|---|---:|---:|---:|---:|---|---|
| **Baseline** | FP8 KV, `head=FP8+BF16` | **3.59 tok/s** (278.89 ms/tok) | — | 1.00× | 2.26 GiB | 386/3072 experts, 1.25 GiB | `e2-sealkv-128k-rtx4050/bench_131k_kv_fp8.log` |
| **E2 SealKV** | `--kv-int4` (INT4 + 16-token BMS) | **8.76 tok/s** (114.18 ms/tok) | — | 2.44× | 1.30 GiB | 685/3072, 2.22 GiB | `e2-sealkv-128k-rtx4050/bench_131k_kv_int4.log` |
| **Loop 0** | Integrated Phase 2 merge (pinned RAM pool, `UVA=ON`) — **regression** | 5.69 tok/s (175.87 ms/tok) | 19.21 tok/s | 1.58× | 1.30 GiB | 685/3072, 2.22 GiB | `hillclimb-loop0-integrated/bench_131k_integrated.log`, `bench_16k_integrated.log` |
| **Loop 1** | `UVA=OFF` on PCIe + 3-engine async CPU+DMA (`ca5fa6d`) | **12.99 tok/s** (76.99 ms/tok) | 17.64 tok/s | 3.62× | 1.30 GiB | 685/3072, 2.22 GiB | `hillclimb-loop1-3engine-dma/bench_131k_loop1.log`, `bench_16k_loop1.log` |
| **Loop 2** | Fast-head / VRAM pass, Tier 3 = `mmap-direct` (`ram_miss=0`)¹ | **14.51 tok/s** (68.90 ms/tok) | **25.82 tok/s** | 4.04× | 1.30 GiB | 693/3072, 2.25 GiB | `hillclimb-loop2-fasthead-vram/bench_131k_nvfp4_head.log`, `bench_16k_nvfp4_head.log` |
| **Loop 2C** | DFlash 2 drafter, `k=4` (60.0% accept, `mean_a=3.40`) | **23.35 tok/s** (42.83 ms/tok) | 21.37 tok/s (`k=4`) | **6.50×** | 1.30 GiB | 368/3072, 1.19 GiB | `hillclimb-loop2c-dflash2/bench_131k_dflash2_k4.log`, `bench_16k_dflash2_k4.log` |
| **DFlash 2 `k=5`** (multimodel matrix rerun) | Rerun after Loop 2C with `k=5` | 22.14 tok/s (`k=5`, 48.8% accept) | **32.87 tok/s** (`k=5`, 65.8% accept, `mean_a=4.27`); 27.09 tok/s (`k=4`) | 6.17× | 1.30 GiB | 368/3072, 1.19 GiB | `multimodel-128k-matrix/inkling_q3_131k_dflash2_k5_auto.log`, `inkling_q3_16k_dflash2_k5_auto.log`, `inkling_q3_16k_dflash2_k4_auto.log` |
| **Loop 5** (`ef952e8`) | Median calibration + `num_snapshots=2` (+0 VRAM pinned RAM) + THP fix | **25.71 tok/s** (`k=4`, 61.5% accept, `mean_a=3.46`, `1.04 s` warm load) | 18.00 tok/s (cold OS cache) | **7.16×** | 1.30 GiB | 368/3072, 1.19 GiB | `loop5-flagship-benchmarks/loop5_fixed_inkling_q3_131k_dflash2_k4.log` |

¹ The Loop 2 log directory is named `nvfp4_head`, but on `sm_89` the engine logs *"GPU sm_89 lacks Blackwell
FP4/MXFP8 Tensor Cores; disabling NVFP4 fast paths"* and loads `head=FP8+BF16`. The Loop 2 gain does **not** come
from an NVFP4 head on this GPU.

At 16K the KV cache is 0.34 GiB, which leaves room for 983–991 experts in VRAM (3.19–3.22 GiB) without DFlash 2,
or 666–667 experts (2.16 GiB) with it.

### 2.2 Long-context NIAH + striped prefix cache (RTX 4050)

Server: `Inkling-2-Mini` `Q3`, SealKV-INT4 KV (1.30 GiB for `max_seq=131072`), `max_slots=1`, `spec=off`,
`--ssd-cache` striped over 4 directories (`cap=4.0 GiB`).

| Run | Prompt tokens | TTFT | Prefill | Decode | Result |
|---|---:|---:|---:|---:|---|
| Cold (~48K) | 48,415 | 606.47 s | **79.8 tok/s** | 8.36 tok/s | **3/3 needles** (harness count) |
| Warm prefix (48,384 cached) | 48,405 | **1.68 s** (server: 1,402.1 ms) | — | 10.12 tok/s (server) | **360.3×** TTFT speedup, prefix hit |
| Cold (~97K) | 96,833 | 1,719.92 s (server: 1,719,271.5 ms) | **56.3 tok/s** | 4.30 tok/s (server: 4.18) | **3/3 needles** (harness count); peak VRAM `5,333 / 6,141 MiB` |
| Warm prefix (~97K) | 96,823 | — | — | — | **Cache miss** (stopped after ~7 min; see boundary-snapshot note below) |

Source: `real-128k-niah-and-striped-ssd/niah_64k_120k_results.txt`, `server.log`.

Disclosures:

- The results file labels the runs `32K_NIAH` and `64K_NIAH`, but the actual tokenized prompts are **48,415** and **96,833** tokens.
- The answer field is empty in the results file because `Inkling-2-Mini` emits its answer inside the reasoning stream (`128` completion tokens, `finish=length`) and the harness checked `content + reasoning` for all 3 exact codes (`FALCON-7391-ZETA`, `ORION-4826-DELTA`, `VORTEX-9154-SIGMA`).
- The 4 stripe directories were on **`tmpfs` (RAM)**, not on 4 NVMe drives. The warm TTFT measures the striping
  code path, not NVMe read speed.
- Stripe sizes after the runs: **520 MiB** (`130 MiB × 4`, `544,733,624` bytes) for 48.4K and **936 MiB** (`234 MiB × 4`) for 96.8K, evenly balanced across `d0..d3` with `.wg-commit.lock`.
- **96.8K warm-prefix finding (fixed in Loop 5A `139c556`):** in `--low-mem --max-slots 1`, `src/model.cu` originally set `num_snapshots = 1`, so `plan_prefill_checkpoints` saved only `cp_end = 96,832` inside the question tail. Loop 5A added pinned-RAM snapshot backing (`num_snapshots = 2`, 105 MiB host RAM, **+0 VRAM**) so both `cp_prev` and `cp_end` are kept; verified live on **real NVMe ext4** (`loop5_nvme_boundary_results.txt`): follow-up hit **`2,624/2,661` cached tokens** (`98.6%` hit rate) with 2 stripes on disk.

### 2.3 Vulkan Loop 3A (Intel ANV + RTX 4050)

`gemv_q4_0` was rewritten as a row-tiled kernel (8 rows per workgroup, `x` reused across rows) in `49173e6`.
The numbers below are the commit's interleaved before/after A/B (2 runs each, `tests/test_vulkan_kernels --device all`).

| Device | Metric | Before | After (`49173e6`) | Gain |
|---|---|---:|---:|---:|
| Intel RPL-S UHD (Mesa ANV) | `gemv_q4_0` 8192×4096 | 3.1 GB/s | **13.9–14.3 GB/s** | **4.5–4.6×** |
| Intel RPL-S UHD (Mesa ANV) | llama-1b-shaped Q4_0 layer | 14.48 ms | **4.59–4.67 ms** | 3.1–3.2× |
| RTX 4050 (Vulkan) | `gemv_q4_0` 8192×4096 | 72.3 GB/s | 377.3 GB/s² | 5.2× |
| RTX 4050 (Vulkan) | llama-1b-shaped Q4_0 layer | 0.567 ms | **0.337 ms** | 1.7× |
| llvmpipe (CPU Vulkan) | `gemv_q4_0` 2048×4096 | 0.7–0.8 GB/s | 1.5–1.7 GB/s | 1.9–2.4× |

Kernel parity after Loop 5C (`7f18ea6`, pure C++20 `SpvBuilder` replacing `scripts/gen_vulkan_spirv.py` + bit-exact fp16 subnormal decode for native 18-byte GGUF `Q4_0` and 20-byte GGUF `Q4_1` + queue/pool/RoPE mutexes): **237/237 PASS**, SPIR-V codegen **`0.173–0.231 ms` cold / `0.071 ms` warm**, `390 KB` binary, **zero Python**. Intel UHD ANV peak native GGUF throughput: **`14.4 GB/s` (`Q4_0` 18B)** / **`16.1 GB/s` (`Q4_1` 20B)**; RTX 4050 Vulkan: **`0.318 ms/layer`** (`121.7 GB/s`).

² The 21 MB Q4 matrix fits in the RTX 4050's 24 MB L2 across the 10 repeats, so 377.3 GB/s is above DRAM bandwidth.

Pre-Loop-3A baseline from the full device log (`e7-vulkan-intel-nvidia/vulkan_bench.log`, **126/126 PASS**):

| Device | Driver | `gemv_f32` | `gemv_q4_0` | llama-1b layer FP32 | llama-1b layer Q4_0 |
|---|---|---:|---:|---:|---:|
| Intel(R) Graphics (RPL-S), integrated | Mesa 26.0.8 ANV | 16.9 GB/s | 2.9 GB/s | 17.490 ms | 15.265 ms |
| NVIDIA GeForce RTX 4050 Laptop GPU | NVIDIA 580.178.04 | 187.0 GB/s | 81.8 GB/s | 1.437 ms | 0.565 ms |
| llvmpipe (LLVM 21.1.8, 256 bits) | Mesa 26.0.8 | 3.2 GB/s | 0.9 GB/s | tiny layer 9.636 ms | tiny layer 10.603 ms |

The llama-1b layer is a synthetic single-token transformer block with llama-1b shapes, checked against a CPU golden.
It is not a model run, and the "~tok/s for 16 layers" lines in the log exclude the LM head.

### 2.4 Generic CPU engine Loop 4B — `K=Q8_0 / V=Q4_1` + Sink-16 F16 KV (AVX2, 6 threads)

Commit `ec6e0d5` changes `--kv-int4` in the generic engine from `Q4_0` K and V to `K=Q8_0`, `V=Q4_1`, with the first
16 positions (attention sinks) kept in F16. Same host, same `17 × 19` prompt, `--max-seq-len 131072`, weights
`Q4_0+Q4_1` (mmap).

| Model | KV before (`Q4_0` K+V) | Output before | KV after (Loop 4B) | Output after | Decode before → after |
|---|---|---|---|---|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | 7.9 KB/token · 1.06 GB @131K | **Garbled** (*"17 multiplied by 199 … 111 17 9 99"*) | 11.8 KB/token · 1.59 GB @131K | Coherent step-by-step; exact **`323`** (256-tok rerun on `f5c2729`) | 13.66 → 10.06–10.24 tok/s |
| Qwen3-1.7B | 31.5 KB/token · 4.23 GB @131K | Partly garbled, then states `17 * 19 = 323` | 47.2 KB/token · 6.34 GB @131K | Coherent reasoning; exact **`323`** (256-tok rerun on `f5c2729`) | 13.60 → 10.82 tok/s (256-tok) |
| SmolLM3-3B | 20.2 KB/token · 2.72 GB @131K | Correct, `323` | 30.4 KB/token · 4.08 GB @131K | Correct, **`323`** | 7.95 → 6.97 tok/s |

Sources: `multimodel-128k-matrix/{deepseek_r1_1.5b,qwen3_1.7b,smollm3_3b}_q4_0_128k_kvint4.log` (before),
`hillclimb-loop4b-kq8-vq4-sink16/*_loop4b.log` and `*_256tok.log` (after).

What these logs show and what they do not:

- They show that the old `Q4_0` KV broke DeepSeek-R1-Distill output and that Loop 4B KV fixes it on a short prompt.
- The commit title says "zero quality loss at 131K". These logs **do not** measure perplexity, compare against an F16
  KV baseline, or fill the 131K window: the prompts are 21–24 tokens. Read them as a sanity check, not a quality proof.
- Before runs decoded 41–47 tokens; after runs decoded 39–159 tokens. The decode speeds are not a strict A/B.
- KV memory per token grows by about 1.5× in exchange for the fix.

---

## 3. Tested Models & Quantizations

| Model | Source | Format on disk | Size on disk | Weights / KV formats tested | Contexts tested | Logged memory |
|---|---|---|---:|---|---|---|
| Inkling-2-Mini `Q3` | [`cglab-org/Inkling-2-Mini-Q3-warpgrid`](https://huggingface.co/cglab-org/Inkling-2-Mini-Q3-warpgrid) | `Q3_G64` MoE (safetensors) | 13,819,112,671 B | KV: `FP8`, `SealKV-INT4` (INT4 + 16-token BMS); head `FP8+BF16` | 16,384 · 131,072 (cap) · 48,415 & 96,833 filled (NIAH) | KV 0.34 GiB @16K, 1.30 GiB @131K INT4, 2.26 GiB @131K FP8; VRAM expert pool 1.19–3.22 GiB; peak VRAM 5,333 MiB |
| Inkling-2-Mini DFlash 2 drafter | `incoai/Inkling-2-Mini-DFlash2` | 5 layers, FP8 W8A16, draft vocab 65,536, SWA 2048 | 990,280,727 B | `k=4`, `k=5` | 16,384 · 131,072 (cap) | Not logged separately |
| Inkling-2-Mini `NVFP4` | `thinkingmachines/Inkling-2-Mini` | NVFP4 MoE + MXFP8 (safetensors) | 20,191,650,148 B | KV `SealKV-INT4`, `DFlash2` `k=4/5` & no-spec | 16,384 · 131,072 (cap) | 1.30 GiB KV @131K; 292/3072 VRAM experts (2.23 GiB); **3.60 tok/s** @131K no-spec (`323` exact) |
| DeepSeek-R1-Distill-Qwen-1.5B | [`bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF`](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF) (`DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf`) | GGUF, weights `Q4_0+Q4_1` | 1,068,807,776 B | KV `Q4_0` (old), `K=Q8_0/V=Q4_1 + Sink16` (Loop 4B/5B AVX-VNNI) | 131,072 (cap) | 1.07 GB mmap weights; KV 11.8 KB/token; **33.03 tok/s** CPU 6t |
| Qwen3-1.7B | [`unsloth/Qwen3-1.7B-GGUF`](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF) (`Qwen3-1.7B-Q4_0.gguf`) | GGUF, weights `Q4_0+Q4_1` | 1,056,782,912 B | Same as above + multi-slot prefix cache (`max_slots=8`) | 131,072 (cap; trained 40,960) | 1.06 GB mmap; KV 47.2 KB/token; **28.77 tok/s** CPU 6t |
| SmolLM3-3B | [`unsloth/SmolLM3-3B-GGUF`](https://huggingface.co/unsloth/SmolLM3-3B-GGUF) (`SmolLM3-3B-Q4_0.gguf`) | GGUF, weights `Q4_0+Q4_1`, NoPE every 4th layer | 1,811,456,544 B | Same as above | 131,072 (cap; trained 65,536) | 1.81 GB mmap; KV 30.4 KB/token; **17.81 tok/s** CPU 6t |
| DeepSeek-R1-Distill-Llama-8B | [`bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF`](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF) (`DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf`) | GGUF, weights `Q4_K+Q6_K` | 4,920,733,952 B | `K=Q8_0/V=Q4_1 + Sink16` + AVX-VNNI | 131,072 (native Llama-3 RoPE) | 4.92 GB mmap; KV 54.0 KB/token (7.25 GB @131K); **5.62 tok/s** CPU 6t (`\boxed{323}`) |
| Qwen3-14B | [`unsloth/Qwen3-14B-GGUF`](https://huggingface.co/unsloth/Qwen3-14B-GGUF) (`Qwen3-14B-Q4_K_M.gguf`) | GGUF, weights `Q4_K+Q6_K` (40 layers) | 9,001,754,624 B | `K=Q8_0/V=Q4_1 + Sink16` + AVX-VNNI | 131,072 (cap; trained 40,960) | 9.00 GB mmap; KV 67.5 KB/token (9.06 GB @131K); **2.11 tok/s** CPU 6t |
| Qwen3.5-4B | [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | GGUF `Q5_K_M` | 3,143,656,608 B | **Not run** (DeltaNet not in the generic engine) | — | — |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-NVFP4` (per `PLAN-QWEN4.md`) | NVFP4 MoE + Gated DeltaNet | Not on this host | **Not run on this host** | — | — |

The three small GGUF files were downloaded to the host on 2026-12-04 from the Hugging Face repositories listed above. Submissions should include the exact repo and revision (see the checklist).

---

## 4. How to Submit Results

### 4.1 Build

```bash
git clone https://github.com/cglab-public/warpgrid && cd warpgrid
git rev-parse HEAD                                  # record this SHA in your submission

# NVIDIA CUDA (Ada laptop GPU shown; use sm_86 for Ampere, default is sm_121a)
make -j ARCH=sm_89 && make test ARCH=sm_89

# Vulkan kernel suite + synthetic block bench (Intel ANV, NVIDIA, RADV, lavapipe)
make VULKAN=1 tests/test_vulkan_kernels && ./tests/test_vulkan_kernels --device all

# AMD ROCm consumer RDNA2/3/4 (gfx1030, gfx1100, gfx1201)
make -j ROCM=1 ROCM_PROFILE=consumer && make test ROCM=1 ROCM_PROFILE=consumer

# Apple Metal (macOS, Apple Silicon): auto-detected
make -j && make test
```

### 4.2 Inkling-2-Mini decode at 16K and 128K (CUDA, Metal, ROCm)

```bash
hf download cglab-org/Inkling-2-Mini-Q3-warpgrid --local-dir ./Inkling-2-Mini-Q3
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2
PROMPT='What is 17 * 19? Show exact integer answer first, then briefly explain why.'

for CTX in 16384 131072; do
  ./warpgrid --model ./Inkling-2-Mini-Q3 --dflash2 ./Inkling-2-Mini-DFlash2 --draft-k 5 \
    --max-slots 1 --max-seq-len "$CTX" --max-chunk 256 --kv-int4 --no-vision \
    --bench --bench-tokens 128 --prompt "$PROMPT" 2>&1 | tee "inkling_q3_${CTX}.log"
done
```

- On ROCm, `--kv-int4` falls back to FP8 KV (the engine prints a note). Report the KV type the log shows.
- On GPUs with ≤ 16 GiB VRAM the engine turns on `--low-mem` by itself. Keep the `[warpgrid]` and
  `[warpgrid-tier]` lines in the log: they show KV size, the VRAM expert pool and the Tier 3 mode.
- For a no-speculation baseline, drop `--dflash2` and `--draft-k`.

### 4.3 GGUF models on the generic CPU engine at 16K and 128K (any build)

```bash
for CTX in 16384 131072; do
  ./warpgrid --model ./DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf \
    --max-seq-len "$CTX" --kv-int4 --cpu-threads 6 \
    --bench --bench-tokens 160 --prompt "$PROMPT" 2>&1 | tee "deepseek_r1_1.5b_${CTX}.log"
done
```

Use the same command for `Qwen3-1.7B` and `SmolLM3-3B`. Set `--cpu-threads` to your physical P-core count and
report it. If the engine warns that `max_seq_len` exceeds the trained context, keep that line in the log.

### 4.4 Long context (NIAH) and prefix cache

```bash
./warpgrid --model ./Inkling-2-Mini-Q3 --max-slots 1 --max-seq-len 131072 --max-chunk 256 \
  --kv-int4 --no-vision --ssd-cache /mnt/nvme0/wg,/mnt/nvme1/wg --ssd-cache-gb 4 --port 8888 &
python3 scripts/long_ctx_130k_bench.py http://127.0.0.1:8888       # ~132K tokens, 3 needles
python3 scripts/prefix_cache_bench.py http://127.0.0.1:8888         # cold vs warm TTFT
```

State whether the `--ssd-cache` directories are on NVMe, SATA or `tmpfs`.

### 4.5 Row template

Add one row per run to your PR or issue:

```markdown
| Model & quant | Backend & hardware | Driver / toolkit | Commit | Context (cap / filled) | KV type | Decode tok/s | Prefill tok/s | Quality check | Peak VRAM / RSS | Log |
|---|---|---|---|---|---|---:|---:|---|---|---|
| Inkling-2-Mini Q3_G64 + DFlash2 k=5 | CUDA, RTX 3060 12 GB (sm_86) | NVIDIA 580.x / CUDA 13.0 | `abcdef0` | 131072 / 36 | SealKV-INT4 | 00.00 | 00.0 | 17*19=323 PASS | 0000 MiB / 0000 MiB | gist link |
```

### Verification checklist

A submission is accepted only when all of these are present:

- [ ] **Hardware and driver:** GPU or CPU model, VRAM/RAM size, driver version (`nvidia-smi`, `rocminfo`,
      `vulkaninfo --summary`, or macOS version), CUDA/ROCm toolkit version, and for Vulkan the Mesa/driver line
      from `tests/test_vulkan_kernels --device all`.
- [ ] **Exact commit SHA** (`git rev-parse HEAD`) and the full build command, including `ARCH=`, `ROCM_PROFILE=`
      or `VULKAN=1`.
- [ ] **Exact model and quant:** Hugging Face repo and revision, file name, size in bytes, and the KV type the log
      prints (`kv=FP8`, `kv=SealKV-INT4`, `K=Q8_0/V=Q4_1 + 16 sink tokens F16`, ...).
- [ ] **Quality sanity check:** the output contains `323` for the `17 * 19` prompt, **or** a NIAH score
      (`needles=N/3`) with the filled prompt length. If decode stops at the token limit before the answer, say so.
- [ ] **Peak VRAM and peak RSS** during the run (e.g. `nvidia-smi --query-gpu=memory.used --format=csv -lms 200`
      and `/usr/bin/time -v`), not just the KV size the engine prints.
- [ ] **The unedited log** (gist or attachment) with the `=== METRICS ===` block.
- [ ] **Context honesty:** state the `--max-seq-len` cap **and** the number of prompt tokens actually filled.
      A short prompt under a 131,072 cap is a capacity test, not a long-context test.
- [ ] Backend and model pairs marked **NOT SUPPORTED** above need a code change first. Open an issue instead of
      a benchmark row.
