UNAME_S := $(shell uname -s)
TARGET := warpgrid
COMMON_HDRS := src/auth.hpp src/config.hpp src/dashboard_html.hpp src/json.hpp src/prefix_cache.hpp src/ssd_prefix_cache.hpp src/safetensors.hpp src/sampling.hpp src/telemetry.hpp src/model.hpp src/tokenizer.hpp src/server.hpp src/tp_comm.hpp src/vision_preprocess.hpp src/gguf_loader.hpp src/model_family.hpp src/generic_model.hpp

ifeq ($(UNAME_S),Darwin)
CXX := clang++
CXXFLAGS := -O3 -std=c++20 -Wall -Wno-unused-function -DWARPGRID_METAL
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

src/metal/kernels.air: src/metal/kernels.metal
	xcrun -sdk macosx metal -std=$(METAL_STD) -O2 -fno-fast-math -c src/metal/kernels.metal -o src/metal/kernels.air

src/metal/kernels.metallib: src/metal/kernels.air
	xcrun -sdk macosx metallib src/metal/kernels.air -o src/metal/kernels.metallib

src/metal/kernels_metallib_embed.hpp: src/metal/kernels.metallib
	xxd -i src/metal/kernels.metallib | sed -e 's/unsigned char .*=/static const unsigned char kMetalLibBytes[] =/' -e 's/unsigned int .*=/static const unsigned int kMetalLibLen =/' > src/metal/kernels_metallib_embed.hpp
else
METAL_EMBED_HDR := src/metal/kernels_source_embed.hpp

src/metal/kernels_source_embed.hpp: src/metal/kernels.metal
	xxd -i src/metal/kernels.metal | sed -e 's/unsigned char .*=/static const unsigned char kMetalSourceBytes[] =/' -e 's/unsigned int .*=/static const unsigned int kMetalSourceLen =/' > src/metal/kernels_source_embed.hpp
endif

src/main.o: src/main.cpp $(COMMON_HDRS) src/metal/model_metal.hpp
	$(CXX) $(CXXFLAGS) -c src/main.cpp -o src/main.o

src/metal/model_metal.o: src/metal/model_metal.mm src/metal/model_metal.hpp src/metal/metal_smallbox.hpp $(METAL_EMBED_HDR) $(COMMON_HDRS)
	$(CXX) $(OBJCXXFLAGS) -c src/metal/model_metal.mm -o src/metal/model_metal.o

$(TARGET): src/main.o src/metal/model_metal.o
	$(CXX) src/main.o src/metal/model_metal.o -o $(TARGET) $(LDFLAGS)

tests/test_host: tests/test_host.cpp src/auth.hpp src/config.hpp src/dashboard_html.hpp src/json.hpp src/prefix_cache.hpp src/ssd_prefix_cache.hpp src/metal/metal_smallbox.hpp src/rocm/rocm_arch.hpp src/safetensors.hpp src/sampling.hpp src/telemetry.hpp src/tokenizer.hpp src/tp_comm.hpp src/cpu_moe.hpp src/gguf_loader.hpp src/model_family.hpp src/generic_model.hpp
	$(CXX) $(CXXFLAGS) tests/test_host.cpp -o tests/test_host

tests/test_metal_kernels: tests/test_metal_kernels.mm src/metal/metal_smallbox.hpp $(METAL_EMBED_HDR)
	$(CXX) $(OBJCXXFLAGS) tests/test_metal_kernels.mm -o tests/test_metal_kernels $(LDFLAGS)

test: tests/test_host tests/test_metal_kernels
	./tests/test_host
	./tests/test_metal_kernels

clean:
	rm -f $(TARGET) src/main.o src/metal/model_metal.o src/metal/kernels.air src/metal/kernels.metallib src/metal/kernels_metallib_embed.hpp src/metal/kernels_source_embed.hpp tests/test_host tests/test_metal_kernels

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
CXXFLAGS := -O3 -std=c++20 -DWARPGRID_ROCM -Wall -Wno-unused-function -pthread
HIPFLAGS := $(CXXFLAGS) $(addprefix --offload-arch=,$(ROCM_ARCH_LIST))
LDFLAGS := -lhipblas -lhipblaslt -lamdhip64 -lpthread -ldl

ROCM_HDRS := src/rocm/model_rocm.hpp src/rocm/kernels_rocm.hpp src/rocm/dspark_rocm.hpp src/rocm/rocm_arch.hpp
ROCM_OBJS := src/main_rocm.o src/rocm/model_rocm.o src/rocm/kernels_rocm.o src/rocm/dspark_rocm.o

all: $(TARGET)

src/main_rocm.o: src/main.cpp $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(CXXFLAGS) -c src/main.cpp -o src/main_rocm.o

src/rocm/model_rocm.o: src/rocm/model_rocm.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/rocm/model_rocm.hip -o src/rocm/model_rocm.o

src/rocm/kernels_rocm.o: src/rocm/kernels_rocm.hip src/rocm/kernels_rocm.hpp src/rocm/rocm_arch.hpp src/sampling.hpp
	$(HIPCC) $(HIPFLAGS) -x hip -c src/rocm/kernels_rocm.hip -o src/rocm/kernels_rocm.o

src/rocm/dspark_rocm.o: src/rocm/dspark_rocm.hip $(COMMON_HDRS) $(ROCM_HDRS)
	$(HIPCC) $(HIPFLAGS) -x hip -c src/rocm/dspark_rocm.hip -o src/rocm/dspark_rocm.o

$(TARGET): $(ROCM_OBJS)
	$(HIPCC) $(HIPFLAGS) $(ROCM_OBJS) -o $(TARGET) $(LDFLAGS)

tests/test_host: tests/test_host.cpp src/auth.hpp src/config.hpp src/dashboard_html.hpp src/json.hpp src/prefix_cache.hpp src/rocm/rocm_arch.hpp src/safetensors.hpp src/sampling.hpp src/telemetry.hpp src/tokenizer.hpp src/tp_comm.hpp src/vision_preprocess.hpp src/cpu_moe.hpp src/gguf_loader.hpp src/model_family.hpp src/generic_model.hpp
	g++ -O3 -std=c++20 -pthread -Wall -Wno-unused-function -DWARPGRID_METAL tests/test_host.cpp -o tests/test_host

tests/test_rocm_kernels: tests/test_rocm_kernels.hip src/rocm/kernels_rocm.o src/rocm/kernels_rocm.hpp src/rocm/rocm_arch.hpp src/sampling.hpp
	$(HIPCC) $(HIPFLAGS) -x hip tests/test_rocm_kernels.hip -x none src/rocm/kernels_rocm.o -o tests/test_rocm_kernels $(LDFLAGS)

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
CXXFLAGS := -O3 -std=c++20 -Xcompiler -pthread -Xcompiler -Wall -Xcompiler -Wno-unused-function $(NVCC_SIMD_FLAGS) -lineinfo
CUDA_LIB_DIR ?=
CUDA_LIB_FLAGS := $(if $(CUDA_LIB_DIR),-L$(CUDA_LIB_DIR) -Xlinker -rpath -Xlinker $(CUDA_LIB_DIR),)
LDFLAGS := $(CUDA_LIB_FLAGS) -lcublas -lcublasLt -lpthread -ldl

SRCS := src/main.cpp src/model.cu src/kernels.cu src/quant_q3_q2.cu src/dspark.cu src/vision.cu src/sealkv.cu src/qwen4_model.cu src/qwen4_kernels.cu src/qwen4_dflash2.cu

all: $(TARGET)

$(TARGET): $(SRCS) $(COMMON_HDRS) src/kernels.cuh src/quant_q3_q2.cuh src/sealkv.cuh src/cpu_moe.hpp src/tier_manager.hpp src/dspark.hpp src/vision.hpp src/qwen4_config.hpp src/qwen4_model.hpp src/qwen4_kernels.cuh src/qwen4_dflash2.hpp
	$(NVCC) $(CXXFLAGS) $(GENCODE) $(SRCS) -o $(TARGET) $(LDFLAGS)

tests/test_host: tests/test_host.cpp src/auth.hpp src/config.hpp src/dashboard_html.hpp src/json.hpp src/prefix_cache.hpp src/ssd_prefix_cache.hpp src/metal/metal_smallbox.hpp src/rocm/rocm_arch.hpp src/safetensors.hpp src/sampling.hpp src/telemetry.hpp src/tokenizer.hpp src/tp_comm.hpp src/vision_preprocess.hpp src/cpu_moe.hpp src/gguf_loader.hpp src/model_family.hpp src/generic_model.hpp
	g++ -O3 -std=c++20 -pthread -Wall -Wno-unused-function $(HOST_SIMD_FLAGS) -DWARPGRID_METAL tests/test_host.cpp -o tests/test_host

tests/test_dflash2_cuda: tests/test_dflash2_cuda.cu src/dspark.cu src/kernels.cu src/quant_q3_q2.cu src/vision.cu src/sealkv.cu src/dspark.hpp src/kernels.cuh src/quant_q3_q2.cuh src/sealkv.cuh src/cpu_moe.hpp src/tier_manager.hpp src/vision.hpp $(COMMON_HDRS)
	$(NVCC) $(CXXFLAGS) $(GENCODE) tests/test_dflash2_cuda.cu src/dspark.cu src/kernels.cu src/quant_q3_q2.cu src/vision.cu src/sealkv.cu -o tests/test_dflash2_cuda $(LDFLAGS)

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

.PHONY: all test clean
