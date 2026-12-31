UNAME_S := $(shell uname -s)
ARM_HOST_SIMD := $(shell if grep -qw i8mm /proc/cpuinfo 2>/dev/null || (test "$$(uname -s)" = Darwin && test "$$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null)" = 1); then echo -march=armv8.2-a+dotprod+i8mm; elif grep -qw asimddp /proc/cpuinfo 2>/dev/null || test "$$(uname -s)" = Darwin; then echo -march=armv8.2-a+dotprod; fi)
TARGET := warpgrid
WARPGRID_VERSION := $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
_HASH := \#
_UPDATE_VERSION_STAMP := $(shell printf '$(_HASH)pragma once\n$(_HASH)define WARPGRID_VERSION "%s"\n' "$(WARPGRID_VERSION)" > src/version_stamp.hpp.tmp && (cmp -s src/version_stamp.hpp.tmp src/version_stamp.hpp 2>/dev/null && rm -f src/version_stamp.hpp.tmp || mv src/version_stamp.hpp.tmp src/version_stamp.hpp))
NOCUDA_IS_WIN := $(if $(findstring MINGW,$(UNAME_S))$(findstring MSYS,$(UNAME_S))$(findstring CYGWIN,$(UNAME_S)),1,0)
COMMON_HDRS := src/anthropic_api.hpp src/auth.hpp src/cold_moe_cache.hpp src/models/inkling/config.hpp src/models/qwen4/config.hpp src/models/ergo/config.hpp src/models/nemochonk/config.hpp src/models/nemochonk/mtp_shortlist.hpp src/models/nemochonk/prefill_plan.hpp src/models/ergo/hicache.hpp src/models/muse_glimmer/config.hpp src/models/muse_glimmer/kvqsa.hpp src/models/glm_loop/config.hpp src/models/glm_loop/reference.hpp src/models/hy4_flash/config.hpp src/models/hy4_flash/batch_plan.hpp src/models/hy4_flash/dfly_config.hpp src/models/hy4_flash/dfly_reference.hpp src/models/hy4_flash/reference.hpp src/models/dory2/config.hpp src/models/dory2/reference.hpp src/dashboard_html.hpp src/http_server_common.hpp src/hw_affinity.hpp src/json.hpp src/json_schema_grammar.hpp src/loop_guard.hpp src/mobile_memory_policy.hpp src/plugin_abi.h src/plugin_loader.hpp src/pap_ace.hpp src/pinforge_kv.hpp src/prefill_scout.hpp src/prefix_cache.hpp src/ssd_prefix_cache.hpp src/storage_preflight.hpp src/safetensors.hpp src/sampling.hpp src/telemetry.hpp src/memory_budget.hpp src/expert_eviction.hpp src/qwen4_expert_stream.hpp src/runtime_profile.hpp src/models/inkling/cuda/model.hpp src/tokenizer.hpp src/unicode_tables.hpp src/server.hpp src/tp_comm.hpp src/vision_preprocess.hpp src/win32_compat.hpp src/gguf_loader.hpp src/gguf_arm64_tile.hpp src/gguf_sme2_stream.hpp src/simd_activation.hpp src/draft_cost_gate.hpp src/metal/gguf_metal.hpp src/model_family.hpp src/generic_model.hpp src/ngram_drafter.hpp src/edit_copy_drafter.hpp src/lifecycle.hpp src/version_stamp.hpp src/vulkan/spv_builder.hpp src/vulkan/vulkan_mobile_plan.hpp src/models/hy4_flash/fitq2_layout.hpp src/models/hy4_flash/vision.hpp src/models/muse_glimmer/vision.hpp
COMMON_HDRS += src/expert_offload.hpp src/expert_pool.hpp src/cluster_discovery.hpp src/async_io.hpp src/predictive_tier_orchestrator.hpp src/ds_cold_moe.hpp src/ds_exl3_cpu_moe.hpp src/ds_q2_cpu_moe.hpp src/ds_hydra_scheduler.hpp src/cuda/exl3_moe_det.hpp src/models/qwen4/loop_sidecar.hpp src/hicache_policy.hpp src/models/qwen4/hicache_policy.hpp src/deepseek_unicode_tables.hpp src/rank_cache.hpp src/cache_reclaim.hpp src/ds_tp_comm.hpp src/tier_policy.hpp src/auto_optimize.hpp src/csa2_indexer_tile.hpp src/reap_profile.hpp src/host_test_filter.hpp src/exl3_format.hpp src/exl3_math.hpp src/fitq_format.hpp src/fitq2_format.hpp src/fitq2_loader.hpp src/fitq_loader.hpp src/ct_int4_format.hpp src/models/qwen4/fitq_weights.hpp src/dflash2/config.hpp src/dspark_sampled_chain.hpp src/elastic_decode.hpp src/warplink_ws.hpp src/pp_comm.hpp src/pp_wan_scheduler.hpp src/ha_proxy.hpp src/dsml_stream.hpp src/chat_template_registry.hpp src/jinja_template.hpp src/model_config_loader.hpp src/speculative_driver.hpp src/model_backend.hpp src/server_runner.hpp src/config_file.hpp src/metal/metallib_decompress.hpp src/pca_lm_head.hpp src/treestack.hpp

ifeq ($(UNAME_S),Darwin)
CXX ?= clang++
CXXFLAGS := -O3 -std=c++20 -Isrc -Wall -Wno-unused-function -DWARPGRID_METAL
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS := -framework Metal -framework MetalPerformanceShaders -framework Foundation -lpthread -lz

HAS_METAL_CLI := $(shell xcrun -sdk macosx metal --version >/dev/null 2>&1 && echo 1 || echo 0)
HAS_METAL4 := $(shell echo '' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1 && echo 1 || echo 0)
METAL_STD := $(if $(filter 1,$(HAS_METAL4)),metal4.0,metal3.1)

all: $(TARGET)

ifeq ($(HAS_METAL_CLI),1)
CXXFLAGS += -DWARPGRID_METAL_PRECOMPILED
OBJCXXFLAGS += -DWARPGRID_METAL_PRECOMPILED
METAL_EMBED_HDR := src/metal/kernels_metallib_embed.hpp
METAL_EMBED_OBJ := src/metal/kernels_metallib_data.o

src/metal/inkling_kernels.air: src/models/inkling/metal/kernels.metal src/metal/kernel_primitives.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -c src/models/inkling/metal/kernels.metal -o src/metal/inkling_kernels.air

src/metal/qwen4_kernels.air: src/models/qwen4/metal/kernels.metal src/metal/kernel_primitives.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -c src/models/qwen4/metal/kernels.metal -o src/metal/qwen4_kernels.air

src/metal/exl3_kernels.air: src/metal/exl3_kernels.metal src/metal/quant_skeleton.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -Isrc/metal -c src/metal/exl3_kernels.metal -o src/metal/exl3_kernels.air

src/metal/fitq_kernels.air: src/metal/fitq_kernels.metal src/metal/quant_skeleton.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -Isrc/metal -c src/metal/fitq_kernels.metal -o src/metal/fitq_kernels.air

src/metal/gguf_kernels.air: src/metal/gguf_kernels.metal src/metal/quant_skeleton.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -Isrc/metal -c src/metal/gguf_kernels.metal -o src/metal/gguf_kernels.air

src/metal/deepseek_v41_kernels.air: src/metal/deepseek_v41_kernels.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -c src/metal/deepseek_v41_kernels.metal -o src/metal/deepseek_v41_kernels.air

src/metal/muse_glimmer_kernels.air: src/models/muse_glimmer/metal/kernels.metal src/metal/kernel_primitives.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -c src/models/muse_glimmer/metal/kernels.metal -o src/metal/muse_glimmer_kernels.air

src/metal/nemochonk_kernels.air: src/models/nemochonk/metal/kernels.metal src/metal/kernel_primitives.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -c src/models/nemochonk/metal/kernels.metal -o src/metal/nemochonk_kernels.air

src/metal/hy4_flash_kernels.air: src/models/hy4_flash/metal/kernels.metal src/metal/quant_skeleton.metal src/metal/kernel_primitives.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -Isrc/metal -c src/models/hy4_flash/metal/kernels.metal -o src/metal/hy4_flash_kernels.air

src/metal/dory2_kernels.air: src/models/dory2/metal/kernels.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -c src/models/dory2/metal/kernels.metal -o src/metal/dory2_kernels.air

src/metal/kernels.metallib: src/metal/inkling_kernels.air src/metal/qwen4_kernels.air src/metal/exl3_kernels.air src/metal/fitq_kernels.air src/metal/gguf_kernels.air src/metal/deepseek_v41_kernels.air src/metal/muse_glimmer_kernels.air src/metal/nemochonk_kernels.air src/metal/hy4_flash_kernels.air src/metal/dory2_kernels.air
	xcrun -sdk macosx metallib src/metal/inkling_kernels.air src/metal/qwen4_kernels.air src/metal/exl3_kernels.air src/metal/fitq_kernels.air src/metal/gguf_kernels.air src/metal/deepseek_v41_kernels.air src/metal/muse_glimmer_kernels.air src/metal/nemochonk_kernels.air src/metal/hy4_flash_kernels.air src/metal/dory2_kernels.air -o src/metal/kernels.metallib

src/metal/kernels_metallib_data.cpp: src/metal/kernels.metallib
	python3 -c "import zlib; raw=open('src/metal/kernels.metallib','rb').read(); comp=zlib.compress(raw,9); f=open('src/metal/kernels_metallib_data.cpp.tmp','w'); f.write('extern const unsigned char kMetalLibZlibBytes[] = {\n'); [f.write(','.join(str(b) for b in comp[i:i+24])+',\n') for i in range(0,len(comp),24)]; f.write('};\nextern const unsigned int kMetalLibZlibLen = %d;\nextern const unsigned int kMetalLibRawLen = %d;\n' % (len(comp), len(raw))); f.close()" && mv src/metal/kernels_metallib_data.cpp.tmp src/metal/kernels_metallib_data.cpp

src/metal/kernels_metallib_embed.hpp: src/metal/kernels_metallib_data.cpp
	printf '$(_HASH)pragma once\n$(_HASH)include "metal/metallib_decompress.hpp"\nextern const unsigned char kMetalLibZlibBytes[];\nextern const unsigned int kMetalLibZlibLen;\nextern const unsigned int kMetalLibRawLen;\n' > src/metal/kernels_metallib_embed.hpp

src/metal/kernels_metallib_data.o: src/metal/kernels_metallib_data.cpp
	$(CXX) $(CXXFLAGS) -c src/metal/kernels_metallib_data.cpp -o src/metal/kernels_metallib_data.o
else
METAL_EMBED_HDR := src/metal/kernels_source_embed.hpp
METAL_EMBED_OBJ :=

src/metal/kernels_source_embed.hpp: src/metal/kernel_primitives.metal src/models/inkling/metal/kernels.metal src/models/qwen4/metal/kernels.metal src/metal/quant_skeleton.metal src/metal/exl3_kernels.metal src/metal/fitq_kernels.metal src/metal/gguf_kernels.metal src/metal/deepseek_v41_kernels.metal src/models/muse_glimmer/metal/kernels.metal src/models/nemochonk/metal/kernels.metal src/models/hy4_flash/metal/kernels.metal src/models/dory2/metal/kernels.metal
	cat src/metal/kernel_primitives.metal src/models/inkling/metal/kernels.metal src/models/qwen4/metal/kernels.metal src/metal/quant_skeleton.metal src/metal/exl3_kernels.metal src/metal/fitq_kernels.metal src/metal/gguf_kernels.metal src/metal/deepseek_v41_kernels.metal src/models/muse_glimmer/metal/kernels.metal src/models/nemochonk/metal/kernels.metal src/models/hy4_flash/metal/kernels.metal src/models/dory2/metal/kernels.metal | sed -e '/^#include "quant_skeleton\.metal"$$/d' -e '/^#include "\.\.\/\.\.\/\.\.\/metal\/kernel_primitives\.metal"$$/d' | xxd -i | sed -e '1s/^/static const unsigned char kMetalSourceBytes[] = {\n/' -e '$$s/$$/\n};\nstatic const unsigned int kMetalSourceLen = sizeof(kMetalSourceBytes);/' > src/metal/kernels_source_embed.hpp
endif

src/main.o: src/main.cpp $(COMMON_HDRS) src/models/inkling/metal/model.hpp src/models/qwen4/metal/model.hpp src/models/muse_glimmer/metal/model.hpp src/models/nemochonk/metal/model.hpp src/models/hy4_flash/metal/model.hpp src/models/dory2/metal/model.hpp src/metal/deepseek_v41_metal.hpp src/deepseek_server.hpp
	$(CXX) $(CXXFLAGS) -c src/main.cpp -o src/main.o

src/models/inkling/metal/model.o: src/models/inkling/metal/model.mm src/models/inkling/metal/model.hpp src/metal/metal_smallbox.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/models/inkling/metal/model.mm -o src/models/inkling/metal/model.o

src/models/qwen4/metal/model.o: src/models/qwen4/metal/model.mm src/models/qwen4/metal/model.hpp src/metal/metal_smallbox.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/models/qwen4/metal/model.mm -o src/models/qwen4/metal/model.o

src/models/muse_glimmer/metal/model.o: src/models/muse_glimmer/metal/model.mm src/models/muse_glimmer/metal/model.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/models/muse_glimmer/metal/model.mm -o src/models/muse_glimmer/metal/model.o

src/models/hy4_flash/metal/model.o: src/models/hy4_flash/metal/model.mm src/models/hy4_flash/metal/model.hpp src/models/hy4_flash/metal/load_checks.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/models/hy4_flash/metal/model.mm -o src/models/hy4_flash/metal/model.o

src/models/nemochonk/metal/model.o: src/models/nemochonk/metal/model.mm src/models/nemochonk/metal/model.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/models/nemochonk/metal/model.mm -o src/models/nemochonk/metal/model.o

src/models/dory2/metal/model.o: src/models/dory2/metal/model.mm src/models/dory2/metal/model.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/models/dory2/metal/model.mm -o src/models/dory2/metal/model.o

src/metal/deepseek_v41_metal.o: src/metal/deepseek_v41_metal.mm src/metal/deepseek_v41_metal.hpp src/deepseek_config.hpp src/engram.hpp src/ds_cold_moe.hpp src/cuda/exl3_moe_det.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/metal/deepseek_v41_metal.mm -o src/metal/deepseek_v41_metal.o

src/metal/gguf_metal.o: src/metal/gguf_metal.mm src/metal/gguf_metal.hpp $(METAL_EMBED_HDR) src/gguf_loader.hpp src/gguf_arm64_tile.hpp src/gguf_sme2_stream.hpp src/simd_activation.hpp src/draft_cost_gate.hpp
	$(CXX) $(OBJCXXFLAGS) -c src/metal/gguf_metal.mm -o src/metal/gguf_metal.o

$(TARGET): src/main.o src/models/inkling/metal/model.o src/models/qwen4/metal/model.o src/models/muse_glimmer/metal/model.o src/models/nemochonk/metal/model.o src/models/hy4_flash/metal/model.o src/models/dory2/metal/model.o src/metal/deepseek_v41_metal.o src/metal/gguf_metal.o $(METAL_EMBED_OBJ)
	$(CXX) src/main.o src/models/inkling/metal/model.o src/models/qwen4/metal/model.o src/models/muse_glimmer/metal/model.o src/models/nemochonk/metal/model.o src/models/hy4_flash/metal/model.o src/models/dory2/metal/model.o src/metal/deepseek_v41_metal.o src/metal/gguf_metal.o $(METAL_EMBED_OBJ) -o $(TARGET) $(LDFLAGS)

tests/test_host: CXXFLAGS += $(if $(filter arm64,$(shell uname -m)),$(ARM_HOST_SIMD))
tests/test_host: tests/test_host.cpp tests/hy4_chat_golden.hpp tests/test_host_coverage.inc tests/test_openai_sampling_parity.inc tests/test_treestack_and_gumbo.inc tests/test_nemochonk_treestack.inc tests/test_nemochonk_paged_kv.inc tests/test_nemochonk_pca_and_dsa.inc tests/test_nemochonk_prefill_plan.inc tests/test_expert_offload.inc tests/test_fitq.inc tests/test_glm_loop.inc tests/test_dory2.inc tests/test_muse_glimmer_kvqsa.inc tests/test_pinforge_kv.inc tests/test_hy4_flash.inc tests/hy4_engram_golden.hpp tests/hy4_indexpool_golden.hpp tests/test_hy4_flash_dfly.inc tests/test_hy4_flash_batch.inc tests/test_hy4_flash_fitq2.inc src/models/hy4_flash/cuda/limits.hpp tests/hy4_fitq2_fixture.hpp tests/test_hy4_flash_vision.inc tests/hy4_vision_fixture.hpp tests/hy4_vision_golden.hpp $(COMMON_HDRS) src/models/muse_glimmer/metal/model.hpp src/metal/metal_smallbox.hpp src/cpu_moe.hpp src/deepseek_server.hpp src/android/warpgrid_mobile_api.h src/android/litert_npu_plugin.hpp src/models/ergo/hot_experts.hpp src/models/ergo/cuda/cpu_expert.hpp src/models/qwen4/rocm/nvfp4_gfx11.hpp src/models/qwen4/rocm/cold_moe_offload.hpp tests/test_ds_exl3_3tier.inc tests/test_ds_hydra50.inc
	$(CXX) $(CXXFLAGS) tests/test_host.cpp -o tests/test_host -lz

tests/test_metal_kernels: tests/test_metal_kernels.mm tests/test_hy4_flash_metal.inc tests/hy4_indexpool_golden.hpp tests/test_hy4_flash_vision_metal.inc tests/hy4_vision_fixture.hpp tests/hy4_vision_golden.hpp tests/test_dory2_metal.inc tests/test_muse_glimmer_kvqsa_metal.inc tests/test_pinforge_kv_metal.inc tests/test_muse_glimmer_c_gt_1_metal.inc src/models/dory2/reference.hpp src/models/hy4_flash/vision.hpp src/models/hy4_flash/fitq2_layout.hpp src/models/hy4_flash/reference.hpp src/models/hy4_flash/dfly_reference.hpp src/metal/metal_smallbox.hpp src/safetensors.hpp $(METAL_EMBED_HDR) $(METAL_EMBED_OBJ)
	$(CXX) $(OBJCXXFLAGS) tests/test_metal_kernels.mm $(METAL_EMBED_OBJ) -o tests/test_metal_kernels $(LDFLAGS)

tests/test_hy4_flash_metal_live: tests/test_hy4_flash_metal_live.mm src/models/hy4_flash/metal/model.o $(METAL_EMBED_OBJ) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) tests/test_hy4_flash_metal_live.mm src/models/hy4_flash/metal/model.o $(METAL_EMBED_OBJ) -o tests/test_hy4_flash_metal_live $(LDFLAGS)

test: tests/test_host tests/test_metal_kernels
	./tests/test_host
	./tests/test_metal_kernels

clean:
	rm -rf $(TARGET) src/main.o src/models/inkling/metal/model.o src/models/qwen4/metal/model.o src/models/muse_glimmer/metal/model.o src/models/nemochonk/metal/model.o src/models/hy4_flash/metal/model.o src/models/dory2/metal/model.o src/metal/deepseek_v41_metal.o src/metal/gguf_metal.o src/metal/inkling_kernels.air src/metal/qwen4_kernels.air src/metal/exl3_kernels.air src/metal/fitq_kernels.air src/metal/gguf_kernels.air src/metal/deepseek_v41_kernels.air src/metal/muse_glimmer_kernels.air src/metal/nemochonk_kernels.air src/metal/hy4_flash_kernels.air src/metal/dory2_kernels.air src/metal/kernels.metallib src/metal/kernels_metallib_embed.hpp src/metal/kernels_metallib_data.cpp src/metal/kernels_metallib_data.o src/metal/kernels_source_embed.hpp tests/test_host tests/test_host_asan tests/test_host_asan.dSYM tests/test_host_cov tests/test_host_cov.dSYM tests/test_host_cov.profraw tests/test_host_cov.profdata tests/test_metal_kernels tests/test_hy4_flash_metal_live

else
HAS_NVCC := $(shell command -v nvcc >/dev/null 2>&1 || test -x /usr/local/cuda/bin/nvcc && echo 1 || echo 0)
HAS_HIPCC := $(shell command -v hipcc >/dev/null 2>&1 && echo 1 || echo 0)
USE_ROCM := $(if $(filter 1,$(ROCM)),1,$(if $(and $(filter 0,$(HAS_NVCC)),$(filter 1,$(HAS_HIPCC))),1,0))

ifeq ($(USE_ROCM),1)
HIPCC ?= hipcc
comma := ,
ROCM_PATH ?= $(shell hipconfig --rocmpath 2>/dev/null)
ROCM_PATH := $(strip $(ROCM_PATH))
ifeq ($(ROCM_PATH),)
ROCM_PATH := /opt/rocm
endif
ROCM_ARCH ?= $(shell rocminfo 2>/dev/null | awk '/Name:[[:space:]]+gfx/{print $$2; exit}')
ROCM_ARCHS := $(strip $(subst ;, ,$(subst $(comma), ,$(ROCM_ARCH))))
ifeq ($(ROCM_ARCHS),)
ROCM_ARCHS := gfx950
endif
ROCM_OFFLOAD_FLAGS := $(foreach arch,$(ROCM_ARCHS),--offload-arch=$(arch))
HAS_LIBURING := $(shell printf '#include <liburing.h>\nint main(){return 0;}\n' | g++ -x c++ - -luring -o /dev/null 2>/dev/null && echo 1 || echo 0)
URING_CXXFLAGS := $(if $(filter 1,$(HAS_LIBURING)),-DWARPGRID_USE_IO_URING,)
URING_LDFLAGS := $(if $(filter 1,$(HAS_LIBURING)),-luring,)
CXXFLAGS := -O3 -std=c++20 -Isrc -I$(ROCM_PATH)/include -DWARPGRID_ROCM -DHIPBLAS_V2 -Wall -Wno-unused-function -pthread $(URING_CXXFLAGS)
HIPFLAGS := $(CXXFLAGS) $(ROCM_OFFLOAD_FLAGS)
LDFLAGS := -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lhipblas -lhipblaslt -lamdhip64 -lpthread -ldl $(URING_LDFLAGS)

ROCM_HDRS := src/rocm/kernel_primitives.hiph src/models/hy4_flash/rocm/load_checks.hpp src/models/hy4_flash/rocm/kernels.hpp src/models/hy4_flash/rocm/model.hpp src/models/dory2/rocm/kernels.hpp src/models/dory2/rocm/model.hpp src/dflash2/rocm/kernels.hpp src/dflash2/rocm/engine.hpp src/models/inkling/rocm/model.hpp src/models/inkling/rocm/kernels.hpp src/models/inkling/rocm/dspark.hpp src/models/qwen4/rocm/model.hpp src/models/qwen4/rocm/kernels.hpp src/models/qwen4/rocm/cold_moe_offload.hpp src/models/muse_glimmer/rocm/model.hpp src/models/muse_glimmer/rocm/kernels.hpp src/models/muse_glimmer/rocm/dflash2.hpp src/models/muse_glimmer/rocm/vision.hpp src/models/nemochonk/rocm/model.hpp src/models/nemochonk/rocm/kernels.hpp src/models/nemochonk/rocm/dsa_kernels.hpp src/models/nemochonk/rocm/dflash2.hpp src/rocm/kernels_exl3.hpp src/rocm/kernels_fitq.hpp src/rocm/deepseek_v41_kernels.hpp src/rocm/deepseek_v41_rocm.hpp src/deepseek_config.hpp src/deepseek_server.hpp src/engram.hpp src/gguf.hpp src/model_backend.hpp
ROCM_OBJS := src/main_rocm.o src/dflash2/rocm/kernels.o src/dflash2/rocm/engine.o src/models/inkling/rocm/model.o src/models/inkling/rocm/kernels.o src/models/inkling/rocm/dspark.o src/models/qwen4/rocm/model.o src/models/qwen4/rocm/kernels.o src/models/muse_glimmer/rocm/model.o src/models/muse_glimmer/rocm/kernels.o src/models/muse_glimmer/rocm/dflash2.o src/models/nemochonk/rocm/model.o src/models/nemochonk/rocm/kernels.o src/models/nemochonk/rocm/dsa_kernels.o src/models/nemochonk/rocm/dflash2.o src/models/hy4_flash/rocm/kernels.o src/rocm/kernels_exl3.o src/rocm/kernels_fitq.o src/rocm/deepseek_v41_kernels.o src/rocm/deepseek_v41_rocm.o src/models/hy4_flash/rocm/attn_run.o src/models/hy4_flash/rocm/fitq2.o src/models/hy4_flash/rocm/model.o src/models/hy4_flash/rocm/loader.o src/models/dory2/rocm/kernels.o src/models/dory2/rocm/model.o

all: $(TARGET)

src/main_rocm.o: src/main.cpp $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -c src/main.cpp -o src/main_rocm.o

src/models/inkling/rocm/model.o: src/models/inkling/rocm/model.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/inkling/rocm/model.hip -o src/models/inkling/rocm/model.o

src/models/inkling/rocm/kernels.o: src/models/inkling/rocm/kernels.hip src/models/inkling/rocm/kernels.hpp src/rocm/kernel_primitives.hiph src/sampling.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/inkling/rocm/kernels.hip -o src/models/inkling/rocm/kernels.o

src/models/inkling/rocm/dspark.o: src/models/inkling/rocm/dspark.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/inkling/rocm/dspark.hip -o src/models/inkling/rocm/dspark.o

src/models/qwen4/rocm/kernels.o: src/models/qwen4/rocm/attn_decode_gfx1100.hiph

src/models/qwen4/rocm/model.o: src/models/qwen4/rocm/model.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/qwen4/rocm/model.hip -o src/models/qwen4/rocm/model.o

src/models/qwen4/rocm/kernels.o: src/models/qwen4/rocm/kernels.hip src/models/qwen4/rocm/kernels.hpp src/rocm/kernel_primitives.hiph src/models/qwen4/rocm/moe_wmma_gfx11.hiph src/models/qwen4/rocm/nvfp4_gfx11.hpp src/models/qwen4/rocm/kv_fp8_kernels.hiph src/models/qwen4/rocm/moe_prefill_gfx1100.hiph src/models/qwen4/rocm/delta_prefill_gfx1100.hiph src/models/qwen4/rocm/qsa_wmma_gfx1100.hiph
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/qwen4/rocm/kernels.hip -o src/models/qwen4/rocm/kernels.o

src/models/muse_glimmer/rocm/model.o: src/models/muse_glimmer/rocm/model.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/muse_glimmer/rocm/model.hip -o src/models/muse_glimmer/rocm/model.o

src/models/muse_glimmer/rocm/kernels.o: src/models/muse_glimmer/rocm/kernels.hip src/models/muse_glimmer/rocm/kernels.hpp src/rocm/kernel_primitives.hiph src/models/muse_glimmer/config.hpp src/models/muse_glimmer/kvqsa.hpp src/models/glm_loop/config.hpp src/models/glm_loop/reference.hpp src/models/hy4_flash/config.hpp src/models/hy4_flash/dfly_config.hpp src/models/hy4_flash/dfly_reference.hpp src/models/hy4_flash/reference.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/muse_glimmer/rocm/kernels.hip -o src/models/muse_glimmer/rocm/kernels.o

src/dflash2/rocm/kernels.o: src/dflash2/rocm/kernels.hip src/dflash2/rocm/kernels.hpp src/sampling.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/dflash2/rocm/kernels.hip -o src/dflash2/rocm/kernels.o

src/dflash2/rocm/engine.o: src/dflash2/rocm/engine.hip src/dflash2/rocm/engine.hpp src/dflash2/rocm/kernels.hpp src/dflash2/config.hpp src/safetensors.hpp src/sampling.hpp src/json.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/dflash2/rocm/engine.hip -o src/dflash2/rocm/engine.o

src/models/muse_glimmer/rocm/dflash2.o: src/models/muse_glimmer/rocm/dflash2.hip src/models/muse_glimmer/rocm/dflash2.hpp src/dflash2/rocm/engine.hpp src/dflash2/rocm/kernels.hpp src/dflash2/config.hpp src/models/muse_glimmer/config.hpp src/models/muse_glimmer/kvqsa.hpp src/models/glm_loop/config.hpp src/models/glm_loop/reference.hpp src/models/hy4_flash/config.hpp src/models/hy4_flash/dfly_config.hpp src/models/hy4_flash/dfly_reference.hpp src/models/hy4_flash/reference.hpp src/models/muse_glimmer/rocm/kernels.hpp src/models/inkling/rocm/kernels.hpp src/safetensors.hpp src/sampling.hpp src/json.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/muse_glimmer/rocm/dflash2.hip -o src/models/muse_glimmer/rocm/dflash2.o

src/models/nemochonk/rocm/model.o: src/models/nemochonk/rocm/model.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/nemochonk/rocm/model.hip -o src/models/nemochonk/rocm/model.o

src/models/nemochonk/rocm/kernels.o: src/models/nemochonk/rocm/kernels.hip src/models/nemochonk/rocm/kernels.hpp src/rocm/kernel_primitives.hiph
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/nemochonk/rocm/kernels.hip -o src/models/nemochonk/rocm/kernels.o

src/models/nemochonk/rocm/dsa_kernels.o: src/models/nemochonk/rocm/dsa_kernels.hip src/models/nemochonk/rocm/dsa_kernels.hpp src/rocm/kernel_primitives.hiph
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/nemochonk/rocm/dsa_kernels.hip -o src/models/nemochonk/rocm/dsa_kernels.o

src/models/nemochonk/rocm/dflash2.o: src/models/nemochonk/rocm/dflash2.hip src/models/nemochonk/rocm/dflash2.hpp src/dflash2/rocm/engine.hpp src/dflash2/rocm/kernels.hpp src/dflash2/config.hpp src/models/nemochonk/rocm/kernels.hpp src/models/nemochonk/config.hpp src/safetensors.hpp src/sampling.hpp src/json.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/nemochonk/rocm/dflash2.hip -o src/models/nemochonk/rocm/dflash2.o
src/rocm/kernels_exl3.o: src/rocm/kernels_exl3.hip src/rocm/kernels_exl3.hpp src/rocm/quant_skeleton.hpp src/exl3_math.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/rocm/kernels_exl3.hip -o src/rocm/kernels_exl3.o

src/models/hy4_flash/rocm/model.o src/models/hy4_flash/rocm/loader.o: %.o: %.hip $(ROCM_HDRS) $(COMMON_HDRS) src/rocm/kernels_fitq.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c $< -o $@

src/models/hy4_flash/rocm/kernels.o src/models/hy4_flash/rocm/attn_run.o src/models/hy4_flash/rocm/fitq2.o: %.o: %.hip src/models/hy4_flash/rocm/kernels.hpp src/rocm/kernel_primitives.hiph src/models/hy4_flash/rocm/wmma.hpp src/models/hy4_flash/rocm/fitq2_tiles.hpp src/rocm/kernels_fitq.hpp src/rocm/quant_skeleton.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c $< -o $@

src/rocm/kernels_fitq.o: src/rocm/kernels_fitq.hip src/rocm/kernels_fitq.hpp src/rocm/quant_skeleton.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/rocm/kernels_fitq.hip -o src/rocm/kernels_fitq.o

src/rocm/deepseek_v41_kernels.o: src/rocm/deepseek_v41_kernels.hip src/rocm/deepseek_v41_kernels.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/rocm/deepseek_v41_kernels.hip -o src/rocm/deepseek_v41_kernels.o

# Enable CPU SIMD only on the host side of the DeepSeek dispatch unit.
DS_Q2_HOST_FLAGS ?= -Xarch_host -march=native
src/rocm/deepseek_v41_rocm.o: HIPFLAGS += $(DS_Q2_HOST_FLAGS)
src/rocm/deepseek_v41_rocm.o: src/memory_budget.hpp
src/rocm/deepseek_v41_rocm.o: src/rocm/deepseek_v41_rocm.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/rocm/deepseek_v41_rocm.hip -o src/rocm/deepseek_v41_rocm.o

src/models/dory2/rocm/kernels.o: src/models/dory2/rocm/kernels.hip src/models/dory2/rocm/kernels.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/dory2/rocm/kernels.hip -o src/models/dory2/rocm/kernels.o

src/models/dory2/rocm/model.o: src/models/dory2/rocm/model.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/dory2/rocm/model.hip -o src/models/dory2/rocm/model.o

$(TARGET): $(ROCM_OBJS)
	$(HIPCC) $(HIPFLAGS) $(ROCM_OBJS) -o $(TARGET) $(LDFLAGS)

tests/test_host: tests/test_host.cpp tests/hy4_chat_golden.hpp tests/test_host_coverage.inc tests/test_openai_sampling_parity.inc tests/test_treestack_and_gumbo.inc tests/test_nemochonk_treestack.inc tests/test_nemochonk_paged_kv.inc tests/test_nemochonk_pca_and_dsa.inc tests/test_nemochonk_prefill_plan.inc tests/test_expert_offload.inc tests/test_fitq.inc tests/test_glm_loop.inc tests/test_dory2.inc tests/test_muse_glimmer_kvqsa.inc tests/test_pinforge_kv.inc tests/test_hy4_flash.inc tests/hy4_engram_golden.hpp tests/hy4_indexpool_golden.hpp tests/test_hy4_flash_dfly.inc tests/test_hy4_flash_batch.inc $(COMMON_HDRS) src/models/muse_glimmer/metal/model.hpp src/metal/metal_smallbox.hpp src/cpu_moe.hpp src/deepseek_server.hpp src/android/warpgrid_mobile_api.h src/android/litert_npu_plugin.hpp src/models/ergo/hot_experts.hpp src/models/ergo/cuda/cpu_expert.hpp src/models/qwen4/rocm/nvfp4_gfx11.hpp src/models/qwen4/rocm/cold_moe_offload.hpp tests/test_hy4_flash_fitq2.inc src/models/hy4_flash/cuda/limits.hpp tests/hy4_fitq2_fixture.hpp tests/test_hy4_flash_vision.inc tests/hy4_vision_fixture.hpp tests/hy4_vision_golden.hpp tests/test_ds_exl3_3tier.inc tests/test_ds_hydra50.inc
	g++ -O3 -std=c++20 -Isrc -pthread -Wall $(if $(filter x86_64,$(shell uname -m)),-mavx2 -mfma -mf16c,) -DWARPGRID_METAL tests/test_host.cpp -o tests/test_host -ldl

tests/test_rocm_kernels: tests/test_rocm_kernels.hip src/dflash2/rocm/kernels.o src/models/inkling/rocm/kernels.o src/models/qwen4/rocm/kernels.o src/models/muse_glimmer/rocm/kernels.o src/models/nemochonk/rocm/kernels.o src/models/nemochonk/rocm/dsa_kernels.o src/rocm/kernels_exl3.o src/rocm/deepseek_v41_kernels.o src/dflash2/rocm/kernels.hpp src/models/inkling/rocm/kernels.hpp src/models/qwen4/rocm/kernels.hpp src/models/muse_glimmer/rocm/kernels.hpp src/models/muse_glimmer/config.hpp src/models/muse_glimmer/kvqsa.hpp src/models/glm_loop/config.hpp src/models/glm_loop/reference.hpp src/models/hy4_flash/config.hpp src/models/hy4_flash/dfly_config.hpp src/models/hy4_flash/dfly_reference.hpp src/models/hy4_flash/reference.hpp src/models/nemochonk/rocm/kernels.hpp src/models/nemochonk/rocm/dsa_kernels.hpp src/rocm/kernels_exl3.hpp src/rocm/deepseek_v41_kernels.hpp src/exl3_math.hpp src/sampling.hpp
	$(HIPCC) $(HIPFLAGS) -x hip tests/test_rocm_kernels.hip -x none src/dflash2/rocm/kernels.o src/models/inkling/rocm/kernels.o src/models/qwen4/rocm/kernels.o src/models/muse_glimmer/rocm/kernels.o src/models/nemochonk/rocm/kernels.o src/models/nemochonk/rocm/dsa_kernels.o src/rocm/kernels_exl3.o src/rocm/deepseek_v41_kernels.o -o tests/test_rocm_kernels $(LDFLAGS)

tests/test_rocm_quant_skeleton: tests/test_rocm_quant_skeleton.hip src/rocm/kernels_fitq.o src/rocm/kernels_fitq.hpp src/rocm/kernels_exl3.hpp src/rocm/quant_skeleton.hpp src/exl3_math.hpp src/fitq_format.hpp src/models/qwen4/fitq_weights.hpp
	$(HIPCC) $(HIPFLAGS) -x hip tests/test_rocm_quant_skeleton.hip -x none src/rocm/kernels_fitq.o -o tests/test_rocm_quant_skeleton $(LDFLAGS)

tests/test_dory2_rocm: tests/test_dory2_rocm.hip src/models/dory2/rocm/kernels.o src/models/dory2/rocm/kernels.hpp src/models/dory2/reference.hpp
	$(HIPCC) $(HIPFLAGS) -x hip tests/test_dory2_rocm.hip -x none src/models/dory2/rocm/kernels.o -o tests/test_dory2_rocm $(LDFLAGS)

tests/test_hy4_flash_rocm tests/test_hy4_flash_rocm_kv tests/test_hy4_flash_rocm_vision: %: %.hip tests/test_hy4_flash_rocm_common.hpp src/models/hy4_flash/rocm/kernels.o src/models/hy4_flash/rocm/attn_run.o src/models/hy4_flash/rocm/fitq2.o src/rocm/kernels_fitq.o src/models/hy4_flash/rocm/kernels.hpp src/models/hy4_flash/rocm/load_checks.hpp src/models/hy4_flash/config.hpp src/models/hy4_flash/dfly_config.hpp src/models/hy4_flash/dfly_reference.hpp src/models/hy4_flash/reference.hpp src/models/hy4_flash/fitq2_layout.hpp src/models/hy4_flash/vision.hpp src/models/muse_glimmer/vision.hpp tests/hy4_engram_golden.hpp tests/hy4_indexpool_golden.hpp tests/hy4_vision_fixture.hpp tests/hy4_vision_golden.hpp src/fitq2_format.hpp src/models/qwen4/fitq_weights.hpp
	$(HIPCC) $(HIPFLAGS) -Itests -x hip $< -x none $(filter %.o,$^) -o $@ $(LDFLAGS)

# Optional integration tests. Pass the Hy4.1-flash FITQ2 checkpoint at runtime; the vision test also needs a directory of upstream tower outputs.
tests/test_hy4_flash_rocm_model_weights tests/test_hy4_flash_rocm_vision_weights: %: %.hip $(filter-out src/main_rocm.o,$(ROCM_OBJS)) $(ROCM_HDRS) tests/test_hy4_flash_rocm_common.hpp
	$(HIPCC) $(HIPFLAGS) -Itests -x hip $< -x none $(filter %.o,$^) -o $@ $(LDFLAGS)

# Optional probe of the WMMA, FITQ2 decode and memory rates that bound a Hy4.1-flash prefill. It needs no checkpoint.
tests/bench_hy4_flash_rocm: tests/bench_hy4_flash_rocm.hip src/models/hy4_flash/rocm/fitq2.hip src/rocm/kernels_fitq.o src/models/hy4_flash/rocm/kernels.hpp src/models/hy4_flash/rocm/wmma.hpp src/models/hy4_flash/rocm/fitq2_tiles.hpp src/rocm/kernels_fitq.hpp src/rocm/quant_skeleton.hpp src/fitq2_format.hpp src/models/qwen4/fitq_weights.hpp
	$(HIPCC) $(HIPFLAGS) -x hip $< -x none src/rocm/kernels_fitq.o -o $@ $(LDFLAGS)

# Optional integration test. Pass the Qwen4 NVFP4 checkpoint directory at runtime.
tests/test_qwen4_rocm_prefill tests/test_qwen4_rocm_decode: %: %.hip $(filter-out src/main_rocm.o,$(ROCM_OBJS)) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip $< -x none $(filter %.o,$^) -o $@ $(LDFLAGS)

test: tests/test_host tests/test_rocm_kernels tests/test_rocm_quant_skeleton tests/test_dory2_rocm tests/test_hy4_flash_rocm tests/test_hy4_flash_rocm_kv tests/test_hy4_flash_rocm_vision
	./tests/test_host
	./tests/test_rocm_kernels
	./tests/test_rocm_quant_skeleton
	./tests/test_dory2_rocm
	./tests/test_hy4_flash_rocm
	./tests/test_hy4_flash_rocm_kv
	./tests/test_hy4_flash_rocm_vision

clean:
	rm -f $(TARGET) $(ROCM_OBJS) tests/test_host tests/test_host_asan tests/test_host_cov tests/test_host_cov.profraw tests/test_host_cov.profdata tests/test_rocm_kernels tests/test_rocm_quant_skeleton tests/test_dory2_rocm tests/test_hy4_flash_rocm tests/test_hy4_flash_rocm_kv tests/test_hy4_flash_rocm_vision tests/test_qwen4_rocm_prefill tests/test_qwen4_rocm_decode tests/bench_hy4_flash_rocm
else
UNAME_M := $(shell uname -m)
NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_121a
CUDA_ARCH ?= $(ARCH)
ARCH_NUM := $(patsubst sm_%,%,$(CUDA_ARCH))
GENCODE := -gencode arch=compute_$(ARCH_NUM),code=sm_$(ARCH_NUM)
HAS_AVX512 := $(if $(filter Linux,$(UNAME_S)),$(shell grep -qw avx512f /proc/cpuinfo 2>/dev/null && grep -qw avx512dq /proc/cpuinfo 2>/dev/null && echo 1 || echo 0),0)
HAS_AVX512_VNNI := $(if $(filter Linux,$(UNAME_S)),$(shell grep -qw avx512_vnni /proc/cpuinfo 2>/dev/null && echo 1 || echo 0),0)
HOST_VNNI_FLAG := $(if $(filter 1,$(HAS_AVX512_VNNI)),-mavx512vnni,)
NVCC_VNNI_FLAG := $(if $(filter 1,$(HAS_AVX512_VNNI)),-Xcompiler -mavx512vnni,)
HOST_SIMD_FLAGS ?= $(if $(filter x86_64,$(UNAME_M)),$(if $(filter 1,$(HAS_AVX512)),-mavx512f -mavx512dq -mavx512bw -mavx512vl $(HOST_VNNI_FLAG) -mfma -mf16c,-mavx2 -mfma -mf16c),$(if $(filter aarch64,$(UNAME_M)),$(ARM_HOST_SIMD),))
NVCC_SIMD_FLAGS ?= $(if $(filter x86_64,$(UNAME_M)),$(if $(filter 1,$(HAS_AVX512)),-Xcompiler -mavx512f -Xcompiler -mavx512dq -Xcompiler -mavx512bw -Xcompiler -mavx512vl $(NVCC_VNNI_FLAG) -Xcompiler -mfma -Xcompiler -mf16c,-Xcompiler -mavx2 -Xcompiler -mfma -Xcompiler -mf16c),$(if $(filter aarch64,$(UNAME_M)),$(addprefix -Xcompiler ,$(ARM_HOST_SIMD)),))
HAS_LIBURING := $(shell printf '#include <liburing.h>\nint main(){return 0;}\n' | g++ -x c++ - -luring -o /dev/null 2>/dev/null && echo 1 || echo 0)
URING_CXXFLAGS := $(if $(filter 1,$(HAS_LIBURING)),-DWARPGRID_USE_IO_URING,)
URING_LDFLAGS := $(if $(filter 1,$(HAS_LIBURING)),-luring,)
HAS_IBVERBS := $(shell printf '#include <infiniband/verbs.h>\nint main(){return 0;}\n' | g++ -x c++ - -libverbs -o /dev/null 2>/dev/null && echo 1 || echo 0)
USE_IBVERBS ?= $(HAS_IBVERBS)
IBVERBS_CXXFLAGS := $(if $(filter 1,$(USE_IBVERBS)),-DWARPGRID_USE_IBVERBS,)
IBVERBS_LDFLAGS := $(if $(filter 1,$(USE_IBVERBS)),-libverbs,)
CXXFLAGS := -O3 -std=c++20 -Isrc -Xcompiler -pthread -Xcompiler -Wall -Xcompiler -Wno-unused-function $(NVCC_SIMD_FLAGS) -lineinfo $(URING_CXXFLAGS) $(IBVERBS_CXXFLAGS)
CUDA_LIB_DIR ?=
CUDA_LIB_FLAGS := $(if $(CUDA_LIB_DIR),-L$(CUDA_LIB_DIR) -Xlinker -rpath -Xlinker $(CUDA_LIB_DIR),)
LDFLAGS := $(CUDA_LIB_FLAGS) -lcublas -lcublasLt -lpthread -ldl $(URING_LDFLAGS) $(IBVERBS_LDFLAGS)

DFLASH2_CUDA_SRCS := src/dflash2/cuda/kernels.cu src/dflash2/cuda/engine.cu
INKLING_CUDA_SRCS := src/models/inkling/cuda/model.cu src/models/inkling/cuda/kernels.cu src/models/inkling/cuda/quant_q3_q2.cu src/models/inkling/cuda/dspark.cu src/models/inkling/cuda/vision.cu src/sealkv.cu
QWEN4_CUDA_SRCS := src/models/qwen4/cuda/model.cu src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kv_fp8_kernels.cu src/models/qwen4/cuda/dflash2.cu
ERGO_CUDA_SRCS := src/models/ergo/cuda/model.cu src/models/ergo/cuda/kernels.cu src/models/ergo/cuda/dspark.cu
MUSE_GLIMMER_CUDA_SRCS := src/models/muse_glimmer/cuda/model.cu src/models/muse_glimmer/cuda/kernels.cu src/models/muse_glimmer/cuda/dflash2.cu
NEMOCHONK_CUDA_SRCS := src/models/nemochonk/cuda/model.cu src/models/nemochonk/cuda/kernels.cu src/models/nemochonk/cuda/dsa_kernels.cu src/models/nemochonk/cuda/dflash2.cu src/models/nemochonk/cuda/vision.cu
GLM_LOOP_CUDA_SRCS := src/models/glm_loop/cuda/model.cu
HY4_FLASH_CUDA_SRCS := src/models/hy4_flash/cuda/model.cu
DORY2_CUDA_SRCS := src/models/dory2/cuda/kernels.cu src/models/dory2/cuda/model.cu
SRCS := src/main.cpp $(DFLASH2_CUDA_SRCS) $(INKLING_CUDA_SRCS) $(QWEN4_CUDA_SRCS) $(ERGO_CUDA_SRCS) $(MUSE_GLIMMER_CUDA_SRCS) $(NEMOCHONK_CUDA_SRCS) $(GLM_LOOP_CUDA_SRCS) $(HY4_FLASH_CUDA_SRCS) $(DORY2_CUDA_SRCS)
DEEPSEEK_CUDA_SRCS := src/cuda/kernels_gguf.cu src/cuda/kernels_exl3.cu src/cuda/kernels_fitq.cu src/cuda/deepseek_v41_cuda.cu
SRCS += $(DEEPSEEK_CUDA_SRCS)

CUDA_HDRS := src/cuda/kernel_primitives.cuh src/dflash2/cuda/kernels.cuh src/dflash2/cuda/engine.cuh src/metal/metal_smallbox.hpp src/models/inkling/cuda/kernels.cuh src/models/inkling/cuda/quant_q3_q2.cuh src/sealkv.cuh src/cpu_moe.hpp src/tier_manager.hpp src/async_io.hpp src/certified_lm_head.hpp src/ngram_suffix_drafter.hpp src/predictive_tier_orchestrator.hpp src/models/inkling/cuda/dspark.hpp src/models/inkling/cuda/vision.hpp src/models/qwen4/cuda/model.hpp src/models/qwen4/cuda/kernels.cuh src/models/qwen4/cuda/kv_fp8_kernels.cuh src/models/qwen4/cuda/dflash2.hpp src/models/qwen4/cuda/tier_manager.hpp src/models/qwen4/qwen4_tier_pool.hpp src/models/ergo/hot_experts.hpp src/models/ergo/cuda/model.hpp src/models/ergo/cuda/kernels.cuh src/models/ergo/cuda/tier_pool.hpp src/models/ergo/cuda/cpu_expert.hpp src/models/ergo/cuda/dspark.hpp src/models/muse_glimmer/cuda/model.hpp src/models/muse_glimmer/cuda/kernels.cuh src/models/muse_glimmer/cuda/dflash2.hpp src/models/muse_glimmer/cuda/vision.cuh
DEEPSEEK_CUDA_HDRS := src/cuda/kernels_gguf.cuh src/cuda/kernels_exl3.cuh src/cuda/exl3_moe_det.hpp src/cuda/kernels_fitq.cuh src/cuda/deepseek_v41_cuda.hpp src/cuda/deepseek_v41_vision.cuh src/cuda/ds_slot_state_io.cuh src/deepseek_config.hpp src/deepseek_profile.hpp src/deepseek_server.hpp src/ds_tp_comm.hpp src/engram.hpp src/gguf.hpp src/gguf_iq_tables.hpp src/model_backend.hpp
NEMOCHONK_CUDA_HDRS := src/models/nemochonk/cuda/model.hpp src/models/nemochonk/cuda/kernels.cuh src/models/nemochonk/cuda/dsa_kernels.cuh src/models/nemochonk/cuda/dflash2.cuh src/models/nemochonk/cuda/vision.hpp
GLM_LOOP_CUDA_HDRS := src/models/glm_loop/cuda/model.hpp
HY4_FLASH_CUDA_HDRS := src/models/hy4_flash/cuda/model.hpp src/models/hy4_flash/cuda/kernels.cuh src/models/hy4_flash/cuda/device_arena.hpp src/models/hy4_flash/cuda/shared_attention.hpp src/models/hy4_flash/cuda/shared_attention.cuh src/models/hy4_flash/cuda/loader.cuh src/models/hy4_flash/cuda/dfly_kernels.cuh src/models/hy4_flash/cuda/dfly_loader.cuh src/models/hy4_flash/cuda/dfly.cuh src/models/hy4_flash/cuda/batch.cuh src/models/hy4_flash/cuda/fitq2_kernels.cuh src/models/hy4_flash/cuda/fitq2_banks.hpp src/models/hy4_flash/cuda/limits.hpp src/models/hy4_flash/cuda/vision_kernels.cuh src/models/hy4_flash/cuda/vision.cuh src/models/hy4_flash/vision.hpp
DORY2_CUDA_HDRS := src/models/dory2/cuda/kernels.cuh src/models/dory2/cuda/model.hpp
CUDA_HDRS += $(DEEPSEEK_CUDA_HDRS) $(NEMOCHONK_CUDA_HDRS) $(GLM_LOOP_CUDA_HDRS) $(HY4_FLASH_CUDA_HDRS) $(DORY2_CUDA_HDRS)

all: $(TARGET)

$(TARGET): $(SRCS) $(COMMON_HDRS) $(CUDA_HDRS)
	$(NVCC) $(CXXFLAGS) $(GENCODE) $(SRCS) -o $(TARGET) $(LDFLAGS)

tests/test_host: tests/test_host.cpp tests/hy4_chat_golden.hpp tests/test_host_coverage.inc tests/test_openai_sampling_parity.inc tests/test_treestack_and_gumbo.inc tests/test_nemochonk_treestack.inc tests/test_nemochonk_paged_kv.inc tests/test_nemochonk_pca_and_dsa.inc tests/test_nemochonk_prefill_plan.inc tests/test_expert_offload.inc tests/test_fitq.inc tests/test_glm_loop.inc tests/test_dory2.inc tests/test_muse_glimmer_kvqsa.inc tests/test_pinforge_kv.inc tests/test_hy4_flash.inc tests/hy4_engram_golden.hpp tests/hy4_indexpool_golden.hpp tests/test_hy4_flash_dfly.inc tests/test_hy4_flash_batch.inc tests/test_hy4_flash_fitq2.inc src/models/hy4_flash/cuda/limits.hpp tests/hy4_fitq2_fixture.hpp tests/test_hy4_flash_vision.inc tests/hy4_vision_fixture.hpp tests/hy4_vision_golden.hpp $(COMMON_HDRS) src/models/muse_glimmer/metal/model.hpp src/metal/metal_smallbox.hpp src/cpu_moe.hpp src/deepseek_server.hpp src/android/warpgrid_mobile_api.h src/android/litert_npu_plugin.hpp src/models/ergo/hot_experts.hpp src/models/ergo/cuda/cpu_expert.hpp src/models/qwen4/rocm/nvfp4_gfx11.hpp src/models/qwen4/rocm/cold_moe_offload.hpp tests/test_ds_exl3_3tier.inc tests/test_ds_hydra50.inc
	g++ -O3 -std=c++20 -Isrc -pthread -Wall $(HOST_SIMD_FLAGS) -DWARPGRID_METAL $(if $(filter 1,$(NOCUDA_IS_WIN)),-DWARPGRID_WIN32_DLOPEN_VULKAN,) tests/test_host.cpp -o tests/test_host $(if $(filter 1,$(NOCUDA_IS_WIN)),-lws2_32,-ldl)

tests/test_dflash2_cuda: tests/test_dflash2_cuda.cu $(DFLASH2_CUDA_SRCS) src/models/inkling/cuda/dspark.cu src/models/inkling/cuda/kernels.cu src/models/inkling/cuda/quant_q3_q2.cu src/models/inkling/cuda/vision.cu src/sealkv.cu src/models/qwen4/cuda/kernels.cu $(CUDA_HDRS) $(COMMON_HDRS)
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_dflash2_cuda.cu $(DFLASH2_CUDA_SRCS) src/models/inkling/cuda/dspark.cu src/models/inkling/cuda/kernels.cu src/models/inkling/cuda/quant_q3_q2.cu src/models/inkling/cuda/vision.cu src/sealkv.cu src/models/qwen4/cuda/kernels.cu -o tests/test_dflash2_cuda $(LDFLAGS)

tests/test_cuda_gguf_kernels: tests/test_cuda_gguf_kernels.cu src/cuda/kernels_gguf.cu src/cuda/kernels_gguf.cuh src/cuda/ds_slot_state_io.cuh src/dspark_sampled_chain.hpp src/gguf.hpp src/gguf_iq_tables.hpp src/csa2_indexer_tile.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_cuda_gguf_kernels.cu src/cuda/kernels_gguf.cu -o tests/test_cuda_gguf_kernels $(LDFLAGS)

tests/test_cuda_csa2_indexer: tests/test_cuda_csa2_indexer.cu src/cuda/kernels_gguf.cu src/cuda/kernels_gguf.cuh src/csa2_indexer_tile.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_cuda_csa2_indexer.cu src/cuda/kernels_gguf.cu -o tests/test_cuda_csa2_indexer $(LDFLAGS)

tests/test_cuda_exl3_kernels: tests/test_cuda_exl3_kernels.cu src/cuda/kernels_exl3.cu src/cuda/kernels_exl3.cuh src/cuda/exl3_moe_det.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_cuda_exl3_kernels.cu src/cuda/kernels_exl3.cu -o tests/test_cuda_exl3_kernels $(LDFLAGS)

tests/test_cuda_fitq2_kernels: tests/test_cuda_fitq2_kernels.cu src/cuda/kernels_fitq.cu src/cuda/kernels_fitq.cuh src/cuda/quant_skeleton.cuh src/fitq2_format.hpp src/models/qwen4/fitq_weights.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_cuda_fitq2_kernels.cu src/cuda/kernels_fitq.cu -o tests/test_cuda_fitq2_kernels $(LDFLAGS)

tests/test_cuda_deepseek_vision: tests/test_cuda_deepseek_vision.cu src/cuda/deepseek_v41_vision.cuh
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_cuda_deepseek_vision.cu -o tests/test_cuda_deepseek_vision $(LDFLAGS)

tests/test_hy4_flash_batch_cuda: tests/test_hy4_flash_batch_cuda.cu $(HY4_FLASH_CUDA_HDRS) tests/hy4_engram_golden.hpp src/models/hy4_flash/reference.hpp src/models/hy4_flash/config.hpp src/models/hy4_flash/cuda/device_arena.hpp src/models/hy4_flash/cuda/kernels.cuh src/models/hy4_flash/cuda/shared_attention.hpp src/models/hy4_flash/cuda/shared_attention.cuh src/models/hy4_flash/cuda/dfly_kernels.cuh src/cuda/quant_skeleton.cuh
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_hy4_flash_batch_cuda.cu -o tests/test_hy4_flash_batch_cuda $(LDFLAGS)

tests/test_hy4_flash_fitq2_cuda: tests/test_hy4_flash_fitq2_cuda.cu $(HY4_FLASH_CUDA_HDRS) tests/hy4_cuda_test_util.hpp tests/hy4_fitq2_fixture.hpp src/cuda/kernels_fitq.cu src/cuda/kernels_fitq.cuh src/cuda/quant_skeleton.cuh src/models/hy4_flash/cuda/fitq2_kernels.cuh src/models/hy4_flash/cuda/fitq2_banks.hpp src/models/hy4_flash/fitq2_layout.hpp src/models/hy4_flash/reference.hpp src/fitq2_format.hpp src/fitq2_loader.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_hy4_flash_fitq2_cuda.cu src/cuda/kernels_fitq.cu -o tests/test_hy4_flash_fitq2_cuda $(LDFLAGS)

tests/test_hy4_flash_model_cuda: tests/test_hy4_flash_model_cuda.cu tests/hy4_cuda_test_util.hpp src/cuda/kernels_fitq.cu src/models/nemochonk/cuda/kernels.cu $(HY4_FLASH_CUDA_SRCS) $(COMMON_HDRS) $(CUDA_HDRS)
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_hy4_flash_model_cuda.cu $(HY4_FLASH_CUDA_SRCS) src/cuda/kernels_fitq.cu src/models/nemochonk/cuda/kernels.cu -o tests/test_hy4_flash_model_cuda $(LDFLAGS)

tests/test_hy4_flash_vision_cuda: tests/test_hy4_flash_vision_cuda.cu $(HY4_FLASH_CUDA_HDRS) tests/hy4_cuda_test_util.hpp tests/hy4_fitq2_fixture.hpp tests/hy4_vision_fixture.hpp tests/hy4_vision_golden.hpp src/models/hy4_flash/cuda/vision_kernels.cuh src/models/hy4_flash/cuda/kernels.cuh src/models/hy4_flash/cuda/dfly_kernels.cuh src/cuda/quant_skeleton.cuh src/models/hy4_flash/vision.hpp src/models/hy4_flash/reference.hpp src/models/hy4_flash/fitq2_layout.hpp src/vision_preprocess.hpp src/fitq2_format.hpp src/fitq2_loader.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_hy4_flash_vision_cuda.cu -o tests/test_hy4_flash_vision_cuda $(LDFLAGS)

tests/test_nemochonk_cuda: tests/test_nemochonk_cuda.cu $(DFLASH2_CUDA_SRCS) src/models/nemochonk/cuda/kernels.cu src/models/nemochonk/cuda/dsa_kernels.cu src/models/nemochonk/cuda/dflash2.cu src/models/inkling/cuda/kernels.cu src/models/inkling/cuda/kernels.cuh src/cuda/kernels_exl3.cu src/cuda/kernels_exl3.cuh src/cuda/exl3_moe_det.hpp $(NEMOCHONK_CUDA_HDRS) src/dflash2/cuda/kernels.cuh src/dflash2/cuda/engine.cuh src/dflash2/config.hpp src/models/nemochonk/config.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_nemochonk_cuda.cu $(DFLASH2_CUDA_SRCS) src/models/nemochonk/cuda/kernels.cu src/models/nemochonk/cuda/dsa_kernels.cu src/models/nemochonk/cuda/dflash2.cu src/models/inkling/cuda/kernels.cu src/cuda/kernels_exl3.cu -o tests/test_nemochonk_cuda $(LDFLAGS)

test: tests/test_host tests/test_dflash2_cuda tests/test_cuda_gguf_kernels tests/test_cuda_fitq2_kernels tests/test_nemochonk_cuda tests/test_cuda_deepseek_vision tests/test_hy4_flash_batch_cuda tests/test_hy4_flash_fitq2_cuda tests/test_hy4_flash_vision_cuda tests/test_hy4_flash_model_cuda
	./tests/test_host
	./tests/test_dflash2_cuda
	./tests/test_cuda_gguf_kernels
	./tests/test_cuda_fitq2_kernels
	./tests/test_nemochonk_cuda
	./tests/test_cuda_deepseek_vision
	./tests/test_hy4_flash_batch_cuda
	./tests/test_hy4_flash_fitq2_cuda
	./tests/test_hy4_flash_vision_cuda
	./tests/test_hy4_flash_model_cuda

tests/test_spec10b_qwen4_3tier: tests/test_spec10b_qwen4_3tier.cpp src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kernels.cuh src/models/qwen4/qwen4_tier_pool.hpp src/expert_offload.hpp src/async_io.hpp src/predictive_tier_orchestrator.hpp src/safetensors.hpp src/json.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) -x cu tests/test_spec10b_qwen4_3tier.cpp src/models/qwen4/cuda/kernels.cu -o tests/test_spec10b_qwen4_3tier $(LDFLAGS)

test-spec10b: tests/test_spec10b_qwen4_3tier
	./tests/test_spec10b_qwen4_3tier

tests/test_spec14_unlocked_tc_moe: tests/test_spec14_unlocked_tc_moe.cpp src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kernels.cuh src/models/qwen4/qwen4_tier_pool.hpp src/expert_offload.hpp src/async_io.hpp src/predictive_tier_orchestrator.hpp src/safetensors.hpp src/json.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) -x cu tests/test_spec14_unlocked_tc_moe.cpp src/models/qwen4/cuda/kernels.cu -o tests/test_spec14_unlocked_tc_moe $(LDFLAGS)

test-spec14: tests/test_spec14_unlocked_tc_moe
	./tests/test_spec14_unlocked_tc_moe

tests/test_spec15a_l2_tc_moe: tests/test_spec15a_l2_tc_moe.cpp src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kernels.cuh src/models/qwen4/qwen4_tier_pool.hpp src/expert_offload.hpp src/async_io.hpp src/predictive_tier_orchestrator.hpp src/safetensors.hpp src/json.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) -x cu tests/test_spec15a_l2_tc_moe.cpp src/models/qwen4/cuda/kernels.cu -o tests/test_spec15a_l2_tc_moe $(LDFLAGS)

test-spec15a: tests/test_spec15a_l2_tc_moe
	./tests/test_spec15a_l2_tc_moe

tests/test_spec16_cuda: tests/test_spec16_cuda.cu src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kernels.cuh src/certified_lm_head.hpp src/ngram_suffix_drafter.hpp src/sampling.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_spec16_cuda.cu src/models/qwen4/cuda/kernels.cu -o tests/test_spec16_cuda $(LDFLAGS)

test-spec16-cuda: tests/test_spec16_cuda
	./tests/test_spec16_cuda

tests/test_spec17_cpu_miss: tests/test_spec17_cpu_miss.cu src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kernels.cuh src/models/qwen4/qwen4_q3_cpu_avx2.hpp src/models/qwen4/qwen4_tier_pool.hpp src/expert_offload.hpp src/async_io.hpp src/predictive_tier_orchestrator.hpp src/safetensors.hpp src/json.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_spec17_cpu_miss.cu src/models/qwen4/cuda/kernels.cu -o tests/test_spec17_cpu_miss $(LDFLAGS)

test-spec17-cpu-miss: tests/test_spec17_cpu_miss
	./tests/test_spec17_cpu_miss

tests/test_spec18a_subgraphs: tests/test_spec18a_subgraphs.cu src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kernels.cuh
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_spec18a_subgraphs.cu src/models/qwen4/cuda/kernels.cu -o tests/test_spec18a_subgraphs $(LDFLAGS)

test-spec18a: tests/test_spec18a_subgraphs
	./tests/test_spec18a_subgraphs

tests/test_spec18b_kv_fp8: tests/test_spec18b_kv_fp8.cu src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kernels.cuh src/models/qwen4/cuda/kv_fp8_kernels.cu src/models/qwen4/cuda/kv_fp8_kernels.cuh
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_spec18b_kv_fp8.cu src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kv_fp8_kernels.cu -o tests/test_spec18b_kv_fp8 $(LDFLAGS)

test-spec18b-kv-fp8: tests/test_spec18b_kv_fp8
	./tests/test_spec18b_kv_fp8

tests/test_spec19_verify_hybrid: tests/test_spec19_verify_hybrid.cu src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kernels.cuh src/models/qwen4/qwen4_q3_cpu_avx2.hpp src/models/qwen4/qwen4_tier_pool.hpp src/expert_offload.hpp src/async_io.hpp src/predictive_tier_orchestrator.hpp src/safetensors.hpp src/json.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_spec19_verify_hybrid.cu src/models/qwen4/cuda/kernels.cu -o tests/test_spec19_verify_hybrid $(LDFLAGS)

test-spec19: tests/test_spec19_verify_hybrid
	./tests/test_spec19_verify_hybrid

tests/test_spec20b_zerosync_avx2: tests/test_spec20b_zerosync_avx2.cu src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/kernels.cuh src/models/qwen4/qwen4_q3_cpu_avx2.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_spec20b_zerosync_avx2.cu src/models/qwen4/cuda/kernels.cu -o tests/test_spec20b_zerosync_avx2 $(LDFLAGS)

test-spec20b: tests/test_spec20b_zerosync_avx2
	./tests/test_spec20b_zerosync_avx2

clean:
	rm -f $(TARGET) tests/test_host tests/test_host_asan tests/test_host_cov tests/test_host_cov.profraw tests/test_host_cov.profdata tests/test_dflash2_cuda tests/test_cuda_gguf_kernels tests/test_spec10b_qwen4_3tier tests/test_spec14_unlocked_tc_moe tests/test_spec15a_l2_tc_moe tests/test_spec16_cuda tests/test_spec16_host tests/test_spec16_host_asan tests/test_spec17_cpu_miss tests/test_spec18a_subgraphs tests/test_spec18b_kv_fp8 tests/test_spec19_verify_hybrid tests/test_spec20b_zerosync_avx2
endif
endif

# Portable Vulkan compute backend (opt-in; needs only <vulkan/vulkan.h> and the Vulkan loader).
# SPIR-V is built at runtime in pure C++20 (src/vulkan/spv_builder.hpp); no codegen step.
# make VULKAN=1 tests/test_vulkan_kernels && ./tests/test_vulkan_kernels --device all
ifeq ($(VULKAN),1)
VULKAN_HDRS := src/vulkan/spv_builder.hpp src/vulkan/vulkan_mobile_plan.hpp src/vulkan/vulkan_win32_loader.hpp src/vulkan/vulkan_dlopen_loader.hpp src/vulkan/vulkan_runtime.hpp src/vulkan/vulkan_kernels.hpp src/vulkan/topology_probe.hpp src/vulkan/vk_gguf_backend.hpp src/vulkan/vk_device_pool.hpp
# -DWARPGRID_VULKAN: the test also runs GenericTransformerModel --vulkan vs CPU end to end.
VULKAN_CXXFLAGS := -O3 -std=c++20 -pthread -Wall -Wno-unused-function -DWARPGRID_VULKAN $(if $(filter 1,$(NOCUDA_IS_WIN)),-DWARPGRID_WIN32_DLOPEN_VULKAN,)
VULKAN_LDFLAGS := $(if $(filter 1,$(NOCUDA_IS_WIN)),-lws2_32,-lvulkan -ldl) -lpthread

tests/test_vulkan_kernels: tests/test_vulkan_kernels.cpp $(VULKAN_HDRS) src/gguf_loader.hpp src/gguf_arm64_tile.hpp src/gguf_sme2_stream.hpp src/simd_activation.hpp src/draft_cost_gate.hpp src/hw_affinity.hpp src/plugin_abi.h src/plugin_loader.hpp src/win32_compat.hpp src/generic_model.hpp src/ngram_drafter.hpp src/model_family.hpp
	g++ $(VULKAN_CXXFLAGS) tests/test_vulkan_kernels.cpp -o tests/test_vulkan_kernels $(VULKAN_LDFLAGS)

test-vulkan: tests/test_vulkan_kernels
	./tests/test_vulkan_kernels --device all

clean-vulkan:
	rm -f tests/test_vulkan_kernels

.PHONY: test-vulkan clean-vulkan
endif

# Zero-NVIDIA portable CPU build: plain C++20 compiler, no nvcc / CUDA / cuBLAS / ROCm / Metal.
# Builds only src/main.cpp (header-only GGUF GenericTransformerModel + OpenAIServer + dashboard).
#   make NO_CUDA=1            (or: make NO_CUDA=1 warpgrid-nocuda)
#   make NO_CUDA=1 test-nocuda
# x86_64: AVX2/FMA/F16C baseline; AVX-VNNI and AVX-512 VNNI kernels are picked at runtime.
# aarch64/arm64: detects dotprod, fp16, i8mm, and bf16 individually from host CPU features (Apple M*, Snapdragon X/8, RPi 5, RK3588);
# riscv64: host-tuned RVV 1.0 (-march=rv64gcv) when host supports Vector extension (SpacemiT K1, SG2044, P670), else -march=rv64gc.
# Override with NOCUDA_SIMD_FLAGS= (e.g. empty for ARMv8.0 RPi 4 or -march=rv64gc for portable scalar RISC-V builds).
ifneq ($(filter test-nocuda,$(MAKECMDGOALS)),)
NO_CUDA := 1
endif
ifeq ($(NO_CUDA),1)
NOCUDA_TARGET := warpgrid-nocuda
NOCUDA_CXX ?= g++
NOCUDA_UNAME_M := $(shell uname -m)
NOCUDA_ARM_SIMD := $(shell \
	if test "$$(uname -s)" = Darwin; then \
		f="-march=armv8.2-a+dotprod"; \
		test "$$(sysctl -n hw.optional.arm.FEAT_FP16 2>/dev/null)" = 1 && f="$$f+fp16"; \
		test "$$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null)" = 1 && f="$$f+i8mm"; \
		test "$$(sysctl -n hw.optional.arm.FEAT_BF16 2>/dev/null)" = 1 && f="$$f+bf16"; \
		echo "$$f"; \
	elif grep -qw asimddp /proc/cpuinfo 2>/dev/null; then \
		f="-march=armv8.2-a+dotprod"; \
		grep -qw fphp /proc/cpuinfo 2>/dev/null && grep -qw asimdhp /proc/cpuinfo 2>/dev/null && f="$$f+fp16"; \
		grep -qw i8mm /proc/cpuinfo 2>/dev/null && f="$$f+i8mm"; \
		grep -qw bf16 /proc/cpuinfo 2>/dev/null && f="$$f+bf16"; \
		echo "$$f"; \
	fi)
NOCUDA_RISCV_SIMD := $(shell if grep -Eq '^isa[[:space:]]*:.*(_v|rv64[a-z]*v)' /proc/cpuinfo 2>/dev/null; then echo -march=rv64gcv; else echo -march=rv64gc; fi)
NOCUDA_SIMD_FLAGS ?= $(if $(filter x86_64 amd64,$(NOCUDA_UNAME_M)),-mavx2 -mfma -mf16c,$(if $(filter aarch64 arm64,$(NOCUDA_UNAME_M)),$(NOCUDA_ARM_SIMD),$(if $(filter riscv64,$(NOCUDA_UNAME_M)),$(NOCUDA_RISCV_SIMD),)))
NOCUDA_STRIP := $(if $(filter Darwin,$(UNAME_S)),,-s)
NOCUDA_CXXFLAGS := -O3 -std=c++20 -Isrc -pthread -Wall -Wno-unused-function -DWARPGRID_NO_CUDA $(NOCUDA_SIMD_FLAGS)
NOCUDA_IS_WIN := $(if $(findstring MINGW,$(UNAME_S))$(findstring MSYS,$(UNAME_S))$(findstring CYGWIN,$(UNAME_S)),1,0)
ifeq ($(NOCUDA_IS_WIN),1)
ifneq ($(findstring -mavx2,$(NOCUDA_SIMD_FLAGS)),)
NOCUDA_SIMD_FLAGS += -Wa,-muse-unaligned-vector-move
endif
ifneq ($(findstring -mavx2,$(HOST_SIMD_FLAGS)),)
HOST_SIMD_FLAGS += -Wa,-muse-unaligned-vector-move
endif
ifneq ($(findstring -mavx2,$(VULKAN_CXXFLAGS)),)
VULKAN_CXXFLAGS += -Wa,-muse-unaligned-vector-move
endif
endif
NOCUDA_HDRS := src/anthropic_api.hpp src/auth.hpp src/config_file.hpp src/auto_optimize.hpp src/cold_moe_cache.hpp src/expert_pool.hpp src/cluster_discovery.hpp src/dashboard_html.hpp src/http_server_common.hpp src/hw_affinity.hpp src/json.hpp src/json_schema_grammar.hpp src/loop_guard.hpp src/mobile_memory_policy.hpp src/plugin_abi.h src/plugin_loader.hpp src/pap_ace.hpp src/pinforge_kv.hpp src/prefill_scout.hpp src/prefix_cache.hpp src/sampling.hpp src/ssd_prefix_cache.hpp src/storage_preflight.hpp src/telemetry.hpp src/memory_budget.hpp src/expert_eviction.hpp src/qwen4_expert_stream.hpp src/runtime_profile.hpp src/tokenizer.hpp src/unicode_tables.hpp src/deepseek_unicode_tables.hpp src/server.hpp src/vision_preprocess.hpp src/win32_compat.hpp src/gguf_loader.hpp src/gguf_arm64_tile.hpp src/gguf_sme2_stream.hpp src/simd_activation.hpp src/draft_cost_gate.hpp src/fitq_format.hpp src/fitq_loader.hpp src/models/qwen4/fitq_weights.hpp src/model_family.hpp src/generic_model.hpp src/ngram_drafter.hpp src/edit_copy_drafter.hpp src/lifecycle.hpp src/version_stamp.hpp src/chat_template_registry.hpp src/jinja_template.hpp src/model_config_loader.hpp src/speculative_driver.hpp src/model_backend.hpp src/server_runner.hpp src/reap_profile.hpp src/pca_lm_head.hpp src/ds_exl3_cpu_moe.hpp src/ds_q2_cpu_moe.hpp src/ds_hydra_scheduler.hpp
NOCUDA_LDLIBS := $(if $(filter 1,$(NOCUDA_IS_WIN)),-lws2_32,$(if $(filter Darwin,$(UNAME_S)),-lz,-ldl))
# make NO_CUDA=1 VULKAN=1: same binary + `--vulkan` GGUF projection offload (pure C++20 SPIR-V, links only
# the Vulkan loader; still no CUDA / cuBLAS). Without VULKAN=1 the build has zero Vulkan dependency.
ifeq ($(VULKAN),1)
NOCUDA_CXXFLAGS += -DWARPGRID_VULKAN $(if $(filter 1,$(NOCUDA_IS_WIN)),-DWARPGRID_WIN32_DLOPEN_VULKAN,)
NOCUDA_LDLIBS += $(if $(filter 1,$(NOCUDA_IS_WIN)),,-lvulkan)
NOCUDA_HDRS += src/vulkan/spv_builder.hpp src/vulkan/vulkan_mobile_plan.hpp src/vulkan/vulkan_win32_loader.hpp src/vulkan/vulkan_dlopen_loader.hpp src/vulkan/vulkan_runtime.hpp src/vulkan/vulkan_kernels.hpp src/vulkan/topology_probe.hpp src/vulkan/vk_gguf_backend.hpp src/vulkan/vk_device_pool.hpp
endif
.DEFAULT_GOAL := $(NOCUDA_TARGET)

$(NOCUDA_TARGET): src/main.cpp $(NOCUDA_HDRS)
	$(NOCUDA_CXX) $(NOCUDA_CXXFLAGS) src/main.cpp -o $(NOCUDA_TARGET) $(NOCUDA_STRIP) $(NOCUDA_LDLIBS)

tests/test_host tests/test_host_asan tests/test_host_cov test-nocuda: tests/test_hy4_flash_metal_load.inc src/models/hy4_flash/metal/load_checks.hpp

test-nocuda: tests/test_host.cpp tests/test_host_coverage.inc tests/test_openai_sampling_parity.inc tests/test_treestack_and_gumbo.inc tests/test_nemochonk_treestack.inc tests/test_nemochonk_paged_kv.inc tests/test_nemochonk_pca_and_dsa.inc tests/test_nemochonk_prefill_plan.inc tests/test_expert_offload.inc tests/test_fitq.inc tests/test_glm_loop.inc tests/test_hy4_flash.inc tests/hy4_engram_golden.hpp tests/hy4_indexpool_golden.hpp tests/test_hy4_flash_dfly.inc tests/test_hy4_flash_batch.inc tests/test_hy4_flash_fitq2.inc src/models/hy4_flash/cuda/limits.hpp tests/hy4_fitq2_fixture.hpp tests/test_hy4_flash_vision.inc tests/hy4_vision_fixture.hpp tests/hy4_vision_golden.hpp $(COMMON_HDRS) $(NOCUDA_HDRS) src/metal/metal_smallbox.hpp src/cpu_moe.hpp src/deepseek_server.hpp src/android/warpgrid_mobile_api.h src/android/litert_npu_plugin.hpp src/models/ergo/hot_experts.hpp src/models/ergo/cuda/cpu_expert.hpp src/models/qwen4/rocm/nvfp4_gfx11.hpp src/models/qwen4/rocm/cold_moe_offload.hpp tests/test_ds_exl3_3tier.inc tests/test_ds_hydra50.inc
	$(NOCUDA_CXX) $(NOCUDA_CXXFLAGS) -DWARPGRID_METAL tests/test_host.cpp -o tests/test_host $(NOCUDA_LDLIBS)
	./tests/test_host

clean-nocuda:
	rm -f $(NOCUDA_TARGET)

.PHONY: test-nocuda clean-nocuda
endif

# Android NDK cross-compilation (zero-CUDA, pure C++20, static libc++, optional Vulkan + JNI):
#   make ANDROID=1                             -> warpgrid-android-arm64 (safe arm64-v8a baseline -march=armv8-a)
#   make ANDROID=1 VULKAN=1                    -> warpgrid-android-arm64 (+ native Vulkan SPIR-V offload)
#   make ANDROID=1 ANDROID_JNI=1 VULKAN=1      -> libwarpgrid_android.so (JNI shared lib for Android APK)
#   make ANDROID=1 ANDROID_ABI=x86_64          -> warpgrid-android-x86_64 (Android emulator / x86_64)
#   make ANDROID=1 android-all VULKAN=1        -> both standalone CLI and libwarpgrid_android.so
# Overrides: ANDROID_NDK=/path/to/ndk, ANDROID_ABI=arm64-v8a|x86_64, ANDROID_API=28,
#   ANDROID_ARM64_MARCH=-march=armv8.2-a+dotprod+fp16 (opt-in for 2019+ ARMv8.2+ SoCs; default -march=armv8-a
#   guarantees zero SIGILL on ARMv8.0-A arm64-v8a devices).
ifeq ($(ANDROID),1)
ANDROID_API ?= 28
ANDROID_ABI ?= arm64-v8a
ANDROID_HOST_TAG := $(if $(filter Darwin,$(UNAME_S)),darwin-x86_64,linux-x86_64)
ANDROID_NDK ?= $(firstword $(ANDROID_NDK_HOME) $(ANDROID_NDK_ROOT) $(shell ls -d $(ANDROID_HOME)/ndk/* $(ANDROID_SDK_ROOT)/ndk/* /opt/homebrew/share/android-commandlinetools/ndk/* $(HOME)/Library/Android/sdk/ndk/* $(HOME)/Android/sdk/ndk/* 2>/dev/null | sort -V | tail -n 1))
ANDROID_TOOLCHAIN_BIN := $(ANDROID_NDK)/toolchains/llvm/prebuilt/$(ANDROID_HOST_TAG)/bin

ifeq ($(ANDROID_ABI),arm64-v8a)
ANDROID_TRIPLE := aarch64-linux-android
ANDROID_CLI_TARGET := warpgrid-android-arm64
ANDROID_ARM64_MARCH ?= -march=armv8-a
ANDROID_SIMD_FLAGS ?= $(ANDROID_ARM64_MARCH)
else ifeq ($(ANDROID_ABI),x86_64)
ANDROID_TRIPLE := x86_64-linux-android
ANDROID_CLI_TARGET := warpgrid-android-x86_64
ANDROID_SIMD_FLAGS ?= -msse4.2
else
$(error Unsupported ANDROID_ABI '$(ANDROID_ABI)': use arm64-v8a or x86_64)
endif

ANDROID_CXX := $(ANDROID_TOOLCHAIN_BIN)/$(ANDROID_TRIPLE)$(ANDROID_API)-clang++
ANDROID_JNI_TARGET := libwarpgrid_android.so
ANDROID_CXXFLAGS := -O3 -std=c++20 -Isrc -pthread -Wall -Wno-unused-function -DWARPGRID_NO_CUDA -DWARPGRID_ANDROID $(ANDROID_SIMD_FLAGS)
ANDROID_LDFLAGS := -static-libstdc++ -llog -ldl -s
ANDROID_HDRS := src/auth.hpp src/config_file.hpp src/auto_optimize.hpp src/expert_pool.hpp src/dashboard_html.hpp src/http_server_common.hpp src/hw_affinity.hpp src/json.hpp src/json_schema_grammar.hpp src/loop_guard.hpp src/mobile_memory_policy.hpp src/plugin_abi.h src/plugin_loader.hpp src/android/litert_npu_plugin.hpp src/pap_ace.hpp src/pinforge_kv.hpp src/prefill_scout.hpp src/prefix_cache.hpp src/sampling.hpp src/ssd_prefix_cache.hpp src/storage_preflight.hpp src/telemetry.hpp src/runtime_profile.hpp src/tokenizer.hpp src/unicode_tables.hpp src/server.hpp src/vision_preprocess.hpp src/gguf_loader.hpp src/gguf_arm64_tile.hpp src/gguf_sme2_stream.hpp src/simd_activation.hpp src/draft_cost_gate.hpp src/model_family.hpp src/generic_model.hpp src/ngram_drafter.hpp src/edit_copy_drafter.hpp src/lifecycle.hpp src/version_stamp.hpp src/chat_template_registry.hpp src/jinja_template.hpp src/model_config_loader.hpp src/speculative_driver.hpp src/model_backend.hpp src/server_runner.hpp src/reap_profile.hpp src/pca_lm_head.hpp src/ds_exl3_cpu_moe.hpp src/ds_q2_cpu_moe.hpp src/ds_hydra_scheduler.hpp

ifeq ($(VULKAN),1)
ANDROID_CXXFLAGS += -DWARPGRID_VULKAN -DWARPGRID_DLOPEN_VULKAN
ANDROID_HDRS += src/vulkan/spv_builder.hpp src/vulkan/vulkan_mobile_plan.hpp src/vulkan/vulkan_dlopen_loader.hpp src/vulkan/vulkan_runtime.hpp src/vulkan/vulkan_kernels.hpp src/vulkan/topology_probe.hpp src/vulkan/vk_gguf_backend.hpp src/vulkan/vk_device_pool.hpp
endif

ifeq ($(ANDROID_JNI),1)
.DEFAULT_GOAL := $(ANDROID_JNI_TARGET)
else
.DEFAULT_GOAL := $(ANDROID_CLI_TARGET)
endif

$(ANDROID_CLI_TARGET): src/main.cpp $(ANDROID_HDRS)
	@test -x "$(ANDROID_CXX)" || { echo "Error: Android NDK compiler not found at '$(ANDROID_CXX)'. Set ANDROID_NDK=/path/to/ndk."; exit 1; }
	$(ANDROID_CXX) $(ANDROID_CXXFLAGS) src/main.cpp -o $(ANDROID_CLI_TARGET) $(ANDROID_LDFLAGS)

$(ANDROID_JNI_TARGET): src/android/warpgrid_jni.cpp src/android/warpgrid_mobile_api.h $(ANDROID_HDRS)
	@test -x "$(ANDROID_CXX)" || { echo "Error: Android NDK compiler not found at '$(ANDROID_CXX)'. Set ANDROID_NDK=/path/to/ndk."; exit 1; }
	$(ANDROID_CXX) $(ANDROID_CXXFLAGS) -DWARPGRID_ANDROID_JNI -fPIC -fvisibility=hidden -shared -Wl,-soname,$(ANDROID_JNI_TARGET) src/android/warpgrid_jni.cpp -o $(ANDROID_JNI_TARGET) $(ANDROID_LDFLAGS)

android-all: $(ANDROID_CLI_TARGET) $(ANDROID_JNI_TARGET)

clean-android:
	rm -f warpgrid-android-arm64 warpgrid-android-x86_64 $(ANDROID_JNI_TARGET)

.PHONY: android-all clean-android
endif

tests/test_host tests/test_host_asan tests/test_host_cov test-nocuda: tests/test_hy4_flash_rocm_load.inc src/models/hy4_flash/rocm/load_checks.hpp tests/test_chat_template_registry.inc tests/test_model_config_loader.inc tests/test_speculative_driver.inc tests/test_main_dispatch.inc tests/test_v1_server_hardening.inc src/models/inkling/metal/model.hpp src/models/qwen4/metal/model.hpp src/models/nemochonk/metal/model.hpp src/models/muse_glimmer/metal/model.hpp src/models/hy4_flash/metal/model.hpp

test-host: tests/test_host
	./tests/test_host

ASAN_CXX ?= $(if $(filter Darwin,$(UNAME_S)),clang++,g++)
ASAN_SIMD_FLAGS ?= $(if $(filter x86_64,$(shell uname -m)),-mavx2 -mfma -mf16c,)
ASAN_CXXFLAGS := -O1 -g -std=c++20 -Isrc -pthread -Wall -Wno-unused-function $(ASAN_SIMD_FLAGS) -DWARPGRID_METAL -fsanitize=address,undefined -fno-omit-frame-pointer
ASAN_LDLIBS := $(if $(filter 1,$(NOCUDA_IS_WIN)),-lws2_32,$(if $(filter Darwin,$(UNAME_S)),-lz,-ldl))

tests/test_host_asan: tests/test_host.cpp tests/test_host_coverage.inc tests/test_openai_sampling_parity.inc tests/test_treestack_and_gumbo.inc tests/test_nemochonk_treestack.inc tests/test_nemochonk_paged_kv.inc tests/test_nemochonk_pca_and_dsa.inc tests/test_nemochonk_prefill_plan.inc tests/test_expert_offload.inc tests/test_fitq.inc tests/test_glm_loop.inc tests/test_hy4_flash.inc tests/hy4_engram_golden.hpp tests/hy4_indexpool_golden.hpp tests/test_hy4_flash_dfly.inc tests/test_hy4_flash_batch.inc tests/test_hy4_flash_fitq2.inc src/models/hy4_flash/cuda/limits.hpp tests/hy4_fitq2_fixture.hpp tests/test_hy4_flash_vision.inc tests/hy4_vision_fixture.hpp tests/hy4_vision_golden.hpp $(COMMON_HDRS) src/metal/metal_smallbox.hpp src/cpu_moe.hpp src/deepseek_server.hpp src/android/warpgrid_mobile_api.h src/android/litert_npu_plugin.hpp src/models/ergo/hot_experts.hpp src/models/ergo/cuda/cpu_expert.hpp src/models/qwen4/rocm/nvfp4_gfx11.hpp src/models/qwen4/rocm/cold_moe_offload.hpp
	$(ASAN_CXX) $(ASAN_CXXFLAGS) tests/test_host.cpp -o tests/test_host_asan $(ASAN_LDLIBS)

asan: tests/test_host_asan
	ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./tests/test_host_asan

COV_MIN_LINES ?= 80
COV_CXX ?= $(if $(filter Darwin,$(UNAME_S)),xcrun clang++,clang++)
COV_PROFDATA ?= $(if $(filter Darwin,$(UNAME_S)),xcrun llvm-profdata,llvm-profdata)
COV_LLVM_COV ?= $(if $(filter Darwin,$(UNAME_S)),xcrun llvm-cov,llvm-cov)
COV_SIMD_FLAGS ?= $(if $(filter x86_64,$(shell uname -m)),-mavx2 -mfma -mf16c,)
COV_CXXFLAGS := -O1 -g -std=c++20 -Isrc -pthread -Wall -Wno-unused-function $(COV_SIMD_FLAGS) $(if $(filter 1,$(NO_CUDA)),-DWARPGRID_NO_CUDA,) -DWARPGRID_METAL -fprofile-instr-generate -fcoverage-mapping
COV_LDLIBS := $(if $(filter 1,$(NOCUDA_IS_WIN)),-lws2_32,$(if $(filter Darwin,$(UNAME_S)),-lz,-ldl))

tests/test_host_cov: tests/test_host.cpp tests/test_host_coverage.inc tests/test_openai_sampling_parity.inc tests/test_treestack_and_gumbo.inc tests/test_nemochonk_treestack.inc tests/test_nemochonk_paged_kv.inc tests/test_nemochonk_pca_and_dsa.inc tests/test_nemochonk_prefill_plan.inc tests/test_expert_offload.inc tests/test_fitq.inc tests/test_glm_loop.inc tests/test_hy4_flash.inc tests/hy4_engram_golden.hpp tests/hy4_indexpool_golden.hpp tests/test_hy4_flash_dfly.inc tests/test_hy4_flash_batch.inc tests/test_hy4_flash_fitq2.inc src/models/hy4_flash/cuda/limits.hpp tests/hy4_fitq2_fixture.hpp tests/test_hy4_flash_vision.inc tests/hy4_vision_fixture.hpp tests/hy4_vision_golden.hpp $(COMMON_HDRS) src/metal/metal_smallbox.hpp src/cpu_moe.hpp src/deepseek_server.hpp src/android/warpgrid_mobile_api.h src/android/litert_npu_plugin.hpp src/models/ergo/hot_experts.hpp src/models/ergo/cuda/cpu_expert.hpp src/models/qwen4/rocm/nvfp4_gfx11.hpp src/models/qwen4/rocm/cold_moe_offload.hpp
	$(COV_CXX) $(COV_CXXFLAGS) tests/test_host.cpp -o tests/test_host_cov $(COV_LDLIBS)

coverage: tests/test_host_cov
	rm -f tests/test_host_cov.profraw tests/test_host_cov.profdata
	LLVM_PROFILE_FILE=tests/test_host_cov.profraw ./tests/test_host_cov
	$(COV_PROFDATA) merge -sparse tests/test_host_cov.profraw -o tests/test_host_cov.profdata
	$(COV_LLVM_COV) report ./tests/test_host_cov -instr-profile=tests/test_host_cov.profdata --ignore-filename-regex='tests/|third_party/'
	@$(COV_LLVM_COV) export ./tests/test_host_cov -instr-profile=tests/test_host_cov.profdata --ignore-filename-regex='tests/|third_party/' --summary-only | python3 -c "import json,sys; d=json.load(sys.stdin); pct=d['data'][0]['totals']['lines']['percent']; min_pct=float('$(COV_MIN_LINES)'); print(f'Line coverage: {pct:.2f}% (minimum required: {min_pct:.2f}%)'); sys.exit(0 if pct >= min_pct else 1)"

.PHONY: all test test-host asan coverage clean

bench-test:
	python3 -m unittest discover -s bench/tests -t .

bench-render:
	python3 -m bench.render

bench-check:
	python3 -m bench.store validate
	python3 -m bench.render --check

ci-check:
	python3 -m unittest discover -s tests -p 'test_ci_*.py' -t tests

test-host-filter: tests/test_host
	./tests/test_host $(if $(FILTER),--filter "$(FILTER)",--list)

URL ?= http://127.0.0.1:8080
PROFILE ?= quick
LABEL ?=
OUT ?=
BASELINE ?=
REGRESSION_PCT ?= $(if $(filter edge,$(PROFILE)),10.0,5.0)
REPEATS ?=
TIMEOUT ?=

bench-pr:
	python3 -m bench.pr_check --url "$(URL)" --profile "$(PROFILE)" --regression-pct "$(REGRESSION_PCT)" $(if $(LABEL),--label "$(LABEL)",) $(if $(OUT),--out "$(OUT)",) $(if $(BASELINE),--baseline "$(BASELINE)",) $(if $(REPEATS),--repeats "$(REPEATS)",) $(if $(TIMEOUT),--timeout "$(TIMEOUT)",)

test: bench-test

tests/test_spec16_host: tests/test_spec16_host.cpp src/certified_lm_head.hpp src/ngram_suffix_drafter.hpp src/sampling.hpp src/expert_offload.hpp src/async_io.hpp src/predictive_tier_orchestrator.hpp
	g++ -O3 -std=c++20 -Isrc -pthread -Wall -Wextra -Wno-unused-function -DWARPGRID_NO_CUDA tests/test_spec16_host.cpp -o tests/test_spec16_host

test-spec16-host: tests/test_spec16_host
	./tests/test_spec16_host

test-spec16-host-asan: tests/test_spec16_host.cpp src/certified_lm_head.hpp src/ngram_suffix_drafter.hpp src/sampling.hpp src/expert_offload.hpp src/async_io.hpp src/predictive_tier_orchestrator.hpp
	g++ -O1 -g -std=c++20 -Isrc -pthread -Wall -Wextra -Wno-unused-function -DWARPGRID_NO_CUDA -fsanitize=address,undefined -fno-omit-frame-pointer tests/test_spec16_host.cpp -o tests/test_spec16_host_asan
	ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./tests/test_spec16_host_asan

tests/test_spec21_ngram: tests/test_spec21_ngram.cpp src/ngram_suffix_drafter.hpp src/sampling.hpp
	g++ -O3 -std=c++20 -Isrc -pthread -Wall -Wextra -Wno-unused-function -DWARPGRID_NO_CUDA tests/test_spec21_ngram.cpp -o tests/test_spec21_ngram

test-spec21-host: tests/test_spec21_ngram
	./tests/test_spec21_ngram

test-spec21-host-asan: tests/test_spec21_ngram.cpp src/ngram_suffix_drafter.hpp src/sampling.hpp
	g++ -O1 -g -std=c++20 -Isrc -pthread -Wall -Wextra -Wno-unused-function -DWARPGRID_NO_CUDA -fsanitize=address,undefined -fno-omit-frame-pointer tests/test_spec21_ngram.cpp -o tests/test_spec21_ngram_asan
	ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./tests/test_spec21_ngram_asan

SPEC23_CXX ?= $(if $(filter Darwin,$(UNAME_S)),clang++,g++)

tests/test_spec23_hicache_host: tests/test_spec23_hicache_host.cpp src/hicache_policy.hpp src/models/ergo/config.hpp src/models/ergo/hicache.hpp src/models/qwen4/hicache_policy.hpp src/prefix_cache.hpp src/ssd_prefix_cache.hpp
	$(SPEC23_CXX) -O3 -std=c++20 -Isrc -pthread -Wall -Wextra -Wno-unused-function -DWARPGRID_NO_CUDA tests/test_spec23_hicache_host.cpp -o tests/test_spec23_hicache_host

test-spec23-host: tests/test_spec23_hicache_host
	./tests/test_spec23_hicache_host

test-spec23-hicache: test-spec23-host

test-spec23-host-asan: tests/test_spec23_hicache_host.cpp src/hicache_policy.hpp src/models/ergo/config.hpp src/models/ergo/hicache.hpp src/models/qwen4/hicache_policy.hpp src/prefix_cache.hpp src/ssd_prefix_cache.hpp
	$(SPEC23_CXX) -O1 -g -std=c++20 -Isrc -pthread -Wall -Wextra -Wno-unused-function -DWARPGRID_NO_CUDA -fsanitize=address,undefined -fno-omit-frame-pointer tests/test_spec23_hicache_host.cpp -o tests/test_spec23_hicache_host_asan
	ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./tests/test_spec23_hicache_host_asan

# Opt-in Ultralight Native Dashboards (browser src/dashboard_html.hpp remains untouched):
#   make warpgrid-tui          -> zero-dep C++20 terminal dashboard (~100 KiB, SSH/Collie/headless)
#   make warpgrid-dash         -> optional native GTK4 window (auto-falls back to warpgrid-tui when headless)
#   make test-ultralight-dash  -> unit + loopback HTTP auth/render test
DASH_CXX ?= $(if $(filter Darwin,$(UNAME_S)),clang++,g++)
DASH_CXXFLAGS := -O2 -std=c++20 -Isrc -Wall -Wextra -Wno-unused-function -pthread

warpgrid-tui: tools/warpgrid_tui.cpp src/ultralight_dash.hpp src/json.hpp
	$(DASH_CXX) $(DASH_CXXFLAGS) tools/warpgrid_tui.cpp -o warpgrid-tui $(if $(filter Darwin,$(UNAME_S)),,-s)

warpgrid-dash: warpgrid-tui tools/warpgrid_dash_gtk.cpp src/ultralight_dash.hpp src/json.hpp
	$(DASH_CXX) $(DASH_CXXFLAGS) tools/warpgrid_dash_gtk.cpp -o warpgrid-dash $$(pkg-config --cflags --libs gtk4) $(if $(filter Darwin,$(UNAME_S)),,-s)

tests/test_ultralight_dash: tests/test_ultralight_dash.cpp src/ultralight_dash.hpp src/json.hpp
	$(DASH_CXX) $(DASH_CXXFLAGS) tests/test_ultralight_dash.cpp -o tests/test_ultralight_dash

test-ultralight-dash: tests/test_ultralight_dash
	./tests/test_ultralight_dash

test-ultralight-dash-asan: tests/test_ultralight_dash.cpp src/ultralight_dash.hpp src/json.hpp
	$(DASH_CXX) -O1 -g -std=c++20 -Isrc -Wall -Wextra -Wno-unused-function -pthread -fsanitize=address,undefined -fno-omit-frame-pointer tests/test_ultralight_dash.cpp -o tests/test_ultralight_dash_asan
	ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./tests/test_ultralight_dash_asan

clean-ultralight-dash:
	rm -f warpgrid-tui warpgrid-dash tests/test_ultralight_dash tests/test_ultralight_dash_asan

e2e-hardening:
	python3 scripts/e2e_hardening_suite.py --base-url "$(or $(URL),http://127.0.0.1:8000)" $(if $(MODEL),--model "$(MODEL)",) $(if $(SKIP_VISION),--skip-vision,) $(if $(JSON_OUT),--json-out "$(JSON_OUT)",)

tests/test_host tests/test_host_asan tests/test_host_cov test-nocuda: tests/test_anthropic_api.inc tests/test_jinja_template.inc tests/test_gumbo_spec.inc tests/test_pap_ace.inc

.PHONY: bench-test bench-render bench-check ci-check test-host-filter bench-pr e2e-hardening test-spec16-host test-spec16-host-asan test-spec21-host test-spec21-host-asan test-spec23-host test-spec23-host-asan test-spec16-cuda test-spec17-cpu-miss test-spec18a test-spec18b-kv-fp8 test-spec19 test-spec20b test-ultralight-dash test-ultralight-dash-asan clean-ultralight-dash

tests/test_host tests/test_host_asan tests/test_host_cov test-nocuda: tests/test_spec_cost_governor.inc
