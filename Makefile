UNAME_S := $(shell uname -s)
TARGET := warpgrid
COMMON_HDRS := src/auth.hpp src/models/inkling/config.hpp src/models/qwen4/config.hpp src/dashboard_html.hpp src/json.hpp src/prefill_scout.hpp src/prefix_cache.hpp src/ssd_prefix_cache.hpp src/safetensors.hpp src/sampling.hpp src/telemetry.hpp src/runtime_profile.hpp src/models/inkling/cuda/model.hpp src/tokenizer.hpp src/unicode_tables.hpp src/server.hpp src/tp_comm.hpp src/vision_preprocess.hpp src/gguf_loader.hpp src/model_family.hpp src/generic_model.hpp

ifeq ($(UNAME_S),Darwin)
CXX := clang++
CXXFLAGS := -O3 -std=c++20 -Isrc -Wall -Wno-unused-function -DWARPGRID_METAL
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS := -framework Metal -framework MetalPerformanceShaders -framework Foundation -lpthread

HAS_METAL_CLI := $(shell xcrun -sdk macosx metal --version >/dev/null 2>&1 && echo 1 || echo 0)
HAS_METAL4 := $(shell echo '' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1 && echo 1 || echo 0)
METAL_STD := $(if $(filter 1,$(HAS_METAL4)),metal4.0,metal3.1)

all: $(TARGET)

ifeq ($(HAS_METAL_CLI),1)
CXXFLAGS += -DWARPGRID_METAL_PRECOMPILED
OBJCXXFLAGS += -DWARPGRID_METAL_PRECOMPILED
METAL_EMBED_HDR := src/metal/kernels_metallib_embed.hpp

src/metal/inkling_kernels.air: src/models/inkling/metal/kernels.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -c src/models/inkling/metal/kernels.metal -o src/metal/inkling_kernels.air

src/metal/qwen4_kernels.air: src/models/qwen4/metal/kernels.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -c src/models/qwen4/metal/kernels.metal -o src/metal/qwen4_kernels.air

src/metal/kernels.metallib: src/metal/inkling_kernels.air src/metal/qwen4_kernels.air
	xcrun -sdk macosx metallib src/metal/inkling_kernels.air src/metal/qwen4_kernels.air -o src/metal/kernels.metallib

src/metal/kernels_metallib_embed.hpp: src/metal/kernels.metallib
	xxd -i src/metal/kernels.metallib | sed -e 's/unsigned char .*=/static const unsigned char kMetalLibBytes[] =/' -e 's/unsigned int .*=/static const unsigned int kMetalLibLen =/' > src/metal/kernels_metallib_embed.hpp
else
METAL_EMBED_HDR := src/metal/kernels_source_embed.hpp

src/metal/kernels_source_embed.hpp: src/models/inkling/metal/kernels.metal src/models/qwen4/metal/kernels.metal
	cat src/models/inkling/metal/kernels.metal src/models/qwen4/metal/kernels.metal | xxd -i | sed -e '1s/^/static const unsigned char kMetalSourceBytes[] = {\n/' -e '$$s/$$/\n};\nstatic const unsigned int kMetalSourceLen = sizeof(kMetalSourceBytes);/' > src/metal/kernels_source_embed.hpp
endif

src/main.o: src/main.cpp $(COMMON_HDRS) src/models/inkling/metal/model.hpp src/models/qwen4/metal/model.hpp
	$(CXX) $(CXXFLAGS) -c src/main.cpp -o src/main.o

src/models/inkling/metal/model.o: src/models/inkling/metal/model.mm src/models/inkling/metal/model.hpp src/metal/metal_smallbox.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/models/inkling/metal/model.mm -o src/models/inkling/metal/model.o

src/models/qwen4/metal/model.o: src/models/qwen4/metal/model.mm src/models/qwen4/metal/model.hpp src/metal/metal_smallbox.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/models/qwen4/metal/model.mm -o src/models/qwen4/metal/model.o

$(TARGET): src/main.o src/models/inkling/metal/model.o src/models/qwen4/metal/model.o
	$(CXX) src/main.o src/models/inkling/metal/model.o src/models/qwen4/metal/model.o -o $(TARGET) $(LDFLAGS)

tests/test_host: tests/test_host.cpp $(COMMON_HDRS) src/metal/metal_smallbox.hpp src/cpu_moe.hpp src/rocm/rocm_arch.hpp
	$(CXX) $(CXXFLAGS) tests/test_host.cpp -o tests/test_host

tests/test_metal_kernels: tests/test_metal_kernels.mm src/metal/metal_smallbox.hpp src/safetensors.hpp $(METAL_EMBED_HDR)
	$(CXX) $(OBJCXXFLAGS) tests/test_metal_kernels.mm -o tests/test_metal_kernels $(LDFLAGS)

test: tests/test_host tests/test_metal_kernels
	./tests/test_host
	./tests/test_metal_kernels

clean:
	rm -f $(TARGET) src/main.o src/models/inkling/metal/model.o src/models/qwen4/metal/model.o src/metal/inkling_kernels.air src/metal/qwen4_kernels.air src/metal/kernels.metallib src/metal/kernels_metallib_embed.hpp src/metal/kernels_source_embed.hpp tests/test_host tests/test_metal_kernels

else
HAS_NVCC := $(shell command -v nvcc >/dev/null 2>&1 || test -x /usr/local/cuda/bin/nvcc && echo 1 || echo 0)
HAS_HIPCC := $(shell command -v hipcc >/dev/null 2>&1 && echo 1 || echo 0)
USE_ROCM := $(if $(filter 1,$(ROCM)),1,$(if $(and $(filter 0,$(HAS_NVCC)),$(filter 1,$(HAS_HIPCC))),1,0))

ifeq ($(USE_ROCM),1)
HIPCC ?= hipcc
# Consumer multi-target preset; override ROCM_ARCH with a comma- or
# space-separated list to build a different fat binary.
ROCM_PROFILE ?=
ifeq ($(ROCM_PROFILE),consumer)
ROCM_ARCH ?= gfx1030,gfx1100,gfx1201
else
ROCM_ARCH ?= $(shell rocminfo 2>/dev/null | awk '/Name:[[:space:]]+gfx/{arch=$$2; sub(/:.*/, "", arch); print arch; exit}')
endif
ifeq ($(strip $(ROCM_ARCH)),)
ROCM_ARCH := gfx950
endif
comma := ,
ROCM_ARCH_LIST := $(strip $(subst $(comma), ,$(ROCM_ARCH)))
CXXFLAGS := -O3 -std=c++20 -Isrc -DWARPGRID_ROCM -DHIPBLAS_V2 -Wall -Wno-unused-function -pthread
HIPFLAGS := $(CXXFLAGS) $(addprefix --offload-arch=,$(ROCM_ARCH_LIST))
LDFLAGS := -lhipblas -lhipblaslt -lamdhip64 -lpthread -ldl

ROCM_HDRS := src/models/inkling/rocm/model.hpp src/models/inkling/rocm/kernels.hpp src/models/inkling/rocm/dspark.hpp src/models/qwen4/rocm/model.hpp src/models/qwen4/rocm/kernels.hpp src/rocm/rocm_arch.hpp
ROCM_OBJS := src/main_rocm.o src/models/inkling/rocm/model.o src/models/inkling/rocm/kernels.o src/models/inkling/rocm/dspark.o src/models/qwen4/rocm/model.o src/models/qwen4/rocm/kernels.o

all: $(TARGET)

src/main_rocm.o: src/main.cpp $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(CXXFLAGS) -c src/main.cpp -o src/main_rocm.o

src/models/inkling/rocm/model.o: src/models/inkling/rocm/model.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/inkling/rocm/model.hip -o src/models/inkling/rocm/model.o

src/models/inkling/rocm/kernels.o: src/models/inkling/rocm/kernels.hip src/models/inkling/rocm/kernels.hpp src/rocm/rocm_arch.hpp src/sampling.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/inkling/rocm/kernels.hip -o src/models/inkling/rocm/kernels.o

src/models/inkling/rocm/dspark.o: src/models/inkling/rocm/dspark.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/inkling/rocm/dspark.hip -o src/models/inkling/rocm/dspark.o

src/models/qwen4/rocm/model.o: src/models/qwen4/rocm/model.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/qwen4/rocm/model.hip -o src/models/qwen4/rocm/model.o

src/models/qwen4/rocm/kernels.o: src/models/qwen4/rocm/kernels.hip src/models/qwen4/rocm/kernels.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/models/qwen4/rocm/kernels.hip -o src/models/qwen4/rocm/kernels.o

$(TARGET): $(ROCM_OBJS)
	$(HIPCC) $(HIPFLAGS) $(ROCM_OBJS) -o $(TARGET) $(LDFLAGS)

tests/test_host: tests/test_host.cpp $(COMMON_HDRS) src/metal/metal_smallbox.hpp src/cpu_moe.hpp src/rocm/rocm_arch.hpp
	g++ -O3 -std=c++20 -Isrc -pthread -Wall -DWARPGRID_METAL tests/test_host.cpp -o tests/test_host

tests/test_rocm_kernels: tests/test_rocm_kernels.hip src/models/inkling/rocm/kernels.o src/models/qwen4/rocm/kernels.o src/models/inkling/rocm/kernels.hpp src/models/qwen4/rocm/kernels.hpp src/rocm/rocm_arch.hpp src/sampling.hpp
	$(HIPCC) $(HIPFLAGS) -x hip tests/test_rocm_kernels.hip -x none src/models/inkling/rocm/kernels.o src/models/qwen4/rocm/kernels.o -o tests/test_rocm_kernels $(LDFLAGS)

test: tests/test_host tests/test_rocm_kernels
	./tests/test_host
	./tests/test_rocm_kernels

clean:
	rm -f $(TARGET) $(ROCM_OBJS) tests/test_host tests/test_rocm_kernels
else
UNAME_M := $(shell uname -m)
NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_121a
ARCH_NUM := $(patsubst sm_%,%,$(ARCH))
GENCODE := -gencode arch=compute_$(ARCH_NUM),code=sm_$(ARCH_NUM)
HOST_SIMD_FLAGS ?= $(if $(filter x86_64,$(UNAME_M)),-mavx2 -mfma -mf16c,)
NVCC_SIMD_FLAGS ?= $(if $(filter x86_64,$(UNAME_M)),-Xcompiler -mavx2 -Xcompiler -mfma -Xcompiler -mf16c,)
CXXFLAGS := -O3 -std=c++20 -Isrc -Xcompiler -pthread -Xcompiler -Wall -Xcompiler -Wno-unused-function $(NVCC_SIMD_FLAGS) -lineinfo
CUDA_LIB_DIR ?=
CUDA_LIB_FLAGS := $(if $(CUDA_LIB_DIR),-L$(CUDA_LIB_DIR) -Xlinker -rpath -Xlinker $(CUDA_LIB_DIR),)
LDFLAGS := $(CUDA_LIB_FLAGS) -lcublas -lcublasLt -lpthread -ldl

INKLING_CUDA_SRCS := src/models/inkling/cuda/model.cu src/models/inkling/cuda/kernels.cu src/models/inkling/cuda/quant_q3_q2.cu src/models/inkling/cuda/dspark.cu src/models/inkling/cuda/vision.cu src/sealkv.cu
QWEN4_CUDA_SRCS := src/models/qwen4/cuda/model.cu src/models/qwen4/cuda/kernels.cu src/models/qwen4/cuda/dflash2.cu
SRCS := src/main.cpp $(INKLING_CUDA_SRCS) $(QWEN4_CUDA_SRCS)

CUDA_HDRS := src/models/inkling/cuda/kernels.cuh src/models/inkling/cuda/quant_q3_q2.cuh src/sealkv.cuh src/cpu_moe.hpp src/tier_manager.hpp src/models/inkling/cuda/dspark.hpp src/models/inkling/cuda/vision.hpp src/models/qwen4/cuda/model.hpp src/models/qwen4/cuda/kernels.cuh src/models/qwen4/cuda/dflash2.hpp

all: $(TARGET)

$(TARGET): $(SRCS) $(COMMON_HDRS) $(CUDA_HDRS)
	$(NVCC) $(CXXFLAGS) $(GENCODE) $(SRCS) -o $(TARGET) $(LDFLAGS)

tests/test_host: tests/test_host.cpp $(COMMON_HDRS) src/metal/metal_smallbox.hpp src/rocm/rocm_arch.hpp src/cpu_moe.hpp
	g++ -O3 -std=c++20 -Isrc -pthread -Wall $(HOST_SIMD_FLAGS) -DWARPGRID_METAL tests/test_host.cpp -o tests/test_host

tests/test_dflash2_cuda: tests/test_dflash2_cuda.cu src/models/inkling/cuda/dspark.cu src/models/inkling/cuda/kernels.cu src/models/inkling/cuda/quant_q3_q2.cu src/models/inkling/cuda/vision.cu src/sealkv.cu $(CUDA_HDRS) $(COMMON_HDRS)
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_dflash2_cuda.cu src/models/inkling/cuda/dspark.cu src/models/inkling/cuda/kernels.cu src/models/inkling/cuda/quant_q3_q2.cu src/models/inkling/cuda/vision.cu src/sealkv.cu -o tests/test_dflash2_cuda $(LDFLAGS)

test: tests/test_host tests/test_dflash2_cuda
	./tests/test_host
	./tests/test_dflash2_cuda

clean:
	rm -f $(TARGET) tests/test_host tests/test_dflash2_cuda
endif
endif

# Portable Vulkan compute backend (opt-in; needs only <vulkan/vulkan.h> and the Vulkan loader).
# SPIR-V is built at runtime in pure C++20 (src/vulkan/spv_builder.hpp); no codegen step.
# make VULKAN=1 tests/test_vulkan_kernels && ./tests/test_vulkan_kernels --device all
ifeq ($(VULKAN),1)
VULKAN_HDRS := src/vulkan/spv_builder.hpp src/vulkan/vulkan_runtime.hpp src/vulkan/vulkan_kernels.hpp
VULKAN_CXXFLAGS := -O3 -std=c++20 -pthread -Wall -Wno-unused-function
VULKAN_LDFLAGS := -lvulkan -lpthread -ldl

tests/test_vulkan_kernels: tests/test_vulkan_kernels.cpp $(VULKAN_HDRS)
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
# aarch64/arm64: NEON sdot kernels when the build host has asimddp (Apple M*, Snapdragon X, RPi 5,
# RK3588, ...); override with NOCUDA_SIMD_FLAGS= (e.g. empty for an ARMv8.0 Raspberry Pi 4 build).
ifeq ($(NO_CUDA),1)
NOCUDA_TARGET := warpgrid-nocuda
NOCUDA_CXX ?= g++
NOCUDA_UNAME_M := $(shell uname -m)
NOCUDA_ARM_DOT := $(shell (grep -qw asimddp /proc/cpuinfo 2>/dev/null || test "$$(uname -s)" = Darwin) && echo -march=armv8.2-a+dotprod)
NOCUDA_SIMD_FLAGS ?= $(if $(filter x86_64 amd64,$(NOCUDA_UNAME_M)),-mavx2 -mfma -mf16c,$(if $(filter aarch64 arm64,$(NOCUDA_UNAME_M)),$(NOCUDA_ARM_DOT),))
NOCUDA_STRIP := $(if $(filter Darwin,$(UNAME_S)),,-s)
NOCUDA_CXXFLAGS := -O3 -std=c++20 -Isrc -pthread -Wall -Wno-unused-function -DWARPGRID_NO_CUDA $(NOCUDA_SIMD_FLAGS)
NOCUDA_HDRS := src/auth.hpp src/dashboard_html.hpp src/json.hpp src/prefill_scout.hpp src/prefix_cache.hpp src/sampling.hpp src/telemetry.hpp src/runtime_profile.hpp src/tokenizer.hpp src/unicode_tables.hpp src/server.hpp src/vision_preprocess.hpp src/gguf_loader.hpp src/model_family.hpp src/generic_model.hpp
.DEFAULT_GOAL := $(NOCUDA_TARGET)

$(NOCUDA_TARGET): src/main.cpp $(NOCUDA_HDRS)
	$(NOCUDA_CXX) $(NOCUDA_CXXFLAGS) src/main.cpp -o $(NOCUDA_TARGET) $(NOCUDA_STRIP)

test-nocuda: tests/test_host.cpp $(COMMON_HDRS) src/metal/metal_smallbox.hpp src/cpu_moe.hpp
	$(NOCUDA_CXX) $(NOCUDA_CXXFLAGS) -DWARPGRID_METAL tests/test_host.cpp -o tests/test_host
	./tests/test_host

clean-nocuda:
	rm -f $(NOCUDA_TARGET)

.PHONY: test-nocuda clean-nocuda
endif

.PHONY: all test clean
