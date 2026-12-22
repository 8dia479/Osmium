CXX ?= g++
NVCC ?= nvcc
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -pedantic -I. -pthread
LDFLAGS ?= -pthread

SRC_CORE := core/tensor.cpp core/ops.cpp core/backend.cpp core/quant.cpp core/obsidian.cpp core/low_precision.cpp
SRC_BACKEND := backend/cpu/cpu_backend.cpp backend/vulkan/vulkan_backend.cpp
SRC_MEM := memory/allocator.cpp memory/mmap.cpp
SRC_ARCH := architecture/model.cpp architecture/arch_compare.cpp
SRC_TRAIN := training/checkpoint.cpp
SRC_RUNTIME := runtime/runtime.cpp runtime/safetensors.cpp runtime/gguf.cpp
SRC_DATA := data/tokenizer.cpp
SRC_DIST := distributed/dist.cpp

SRC_ALL := $(SRC_CORE) $(SRC_BACKEND) $(SRC_MEM) $(SRC_ARCH) $(SRC_TRAIN) $(SRC_RUNTIME) $(SRC_DATA) $(SRC_DIST)

OBJ_DIR := build/obj
BIN_DIR := build/bin

OBJS := $(SRC_ALL:%.cpp=$(OBJ_DIR)/%.o)
DEPFILES := $(OBJS:.o=.d)

TEST_SRCS := $(wildcard tests/test_*.cpp)
TEST_BINS := $(TEST_SRCS:tests/%.cpp=$(BIN_DIR)/%)

EXAMPLE_SRCS := $(wildcard examples/*.cpp)
EXAMPLE_BINS := $(EXAMPLE_SRCS:examples/%.cpp=$(BIN_DIR)/%)

BENCH_SRCS := $(wildcard benchmarks/*.cpp)
BENCH_BINS := $(BENCH_SRCS:benchmarks/%.cpp=$(BIN_DIR)/%)
DEPS := $(DEPFILES) $(BIN_DIR)/osmium_train_tiny.d $(TEST_BINS:%=%.d) $(EXAMPLE_BINS:%=%.d) $(BENCH_BINS:%=%.d)

.PHONY: all dirs clean test examples benchmarks cuda cuda-test cuda-probe cuda-bench cuda-validate

all: dirs $(BIN_DIR)/osmium_train_tiny $(TEST_BINS)

dirs:
	@mkdir -p $(OBJ_DIR)/core $(OBJ_DIR)/backend/cpu $(OBJ_DIR)/backend/vulkan $(OBJ_DIR)/memory $(OBJ_DIR)/architecture $(OBJ_DIR)/training $(OBJ_DIR)/runtime $(OBJ_DIR)/tests $(OBJ_DIR)/data $(OBJ_DIR)/distributed $(BIN_DIR)

$(OBJ_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

# Example binaries
$(BIN_DIR)/osmium_train_tiny: examples/train_tiny.cpp $(OBJS) | dirs
	$(CXX) $(CXXFLAGS) -MMD -MP -MF $@.d -MT $@ $< $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/train_%: examples/train_%.cpp $(OBJS) | dirs
	$(CXX) $(CXXFLAGS) -MMD -MP -MF $@.d -MT $@ $< $(OBJS) $(LDFLAGS) -o $@

# Generic test binaries
$(BIN_DIR)/test_%: tests/test_%.cpp $(OBJS) | dirs
	$(CXX) $(CXXFLAGS) -MMD -MP -MF $@.d -MT $@ $< $(OBJS) $(LDFLAGS) -o $@

# Generic benchmark binaries
$(BIN_DIR)/bench_%: benchmarks/bench_%.cpp $(OBJS) | dirs
	$(CXX) $(CXXFLAGS) -MMD -MP -MF $@.d -MT $@ $< $(OBJS) $(LDFLAGS) -o $@

examples: dirs $(BIN_DIR)/osmium_train_tiny

benchmarks: dirs $(BENCH_BINS)

# Optional CUDA sources are deliberately excluded from default CPU builds.
# Compile/run these only on a machine with the CUDA toolkit; cuda-test also
# requires a CUDA-capable device for numerical execution (reports SKIP otherwise).
$(OBJ_DIR)/cuda/cuda_kernels.o: backend/cuda/cuda_kernels.cu backend/cuda/cuda_kernels.hpp backend/cuda/cuda_backend.hpp | dirs
	@mkdir -p $(dir $@)
	$(NVCC) -std=c++17 -O2 -I. -c $< -o $@

$(BIN_DIR)/test_cuda_backend: tests/test_cuda_backend.cu backend/cuda/cuda_reference.hpp $(OBJ_DIR)/cuda/cuda_kernels.o $(OBJ_DIR)/core/backend.o | dirs
	$(NVCC) -std=c++17 -O2 -I. tests/test_cuda_backend.cu $(OBJ_DIR)/cuda/cuda_kernels.o $(OBJ_DIR)/core/backend.o -o $@

$(BIN_DIR)/cuda_probe: backend/cuda/cuda_probe.cu | dirs
	$(NVCC) -std=c++17 -O2 $< -o $@

$(BIN_DIR)/bench_cuda: benchmarks/bench_cuda.cu $(OBJ_DIR)/cuda/cuda_kernels.o | dirs
	$(NVCC) -std=c++17 -O2 -I. $^ -o $@

cuda: $(OBJ_DIR)/cuda/cuda_kernels.o

cuda-test: $(BIN_DIR)/test_cuda_backend
	$<

cuda-probe: $(BIN_DIR)/cuda_probe
	$<

cuda-bench: $(BIN_DIR)/bench_cuda
	$<

# Compile the low-level CUDA tools and, if a device is detected, run parity and microbenchmarks.
cuda-validate:
	./scripts/cuda_validate.sh

test: all
	@set -e; \
	failed=0; total=0; \
	for t in $(BIN_DIR)/test_*; do \
		if [ -x "$$t" ]; then \
			total=$$((total+1)); \
			echo "=== RUN $$t ==="; \
			if "$$t"; then echo "=== PASS $$t ==="; else echo "=== FAIL $$t ==="; failed=$$((failed+1)); fi; \
		fi; \
	done; \
	echo ""; echo "Test summary: $$((total-failed))/$$total passed, $$failed failed"; \
	if [ $$failed -ne 0 ]; then exit 1; fi

clean:
	rm -rf build

-include $(DEPS)

print-%:
	@echo $*=$($*)
