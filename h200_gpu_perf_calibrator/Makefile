# NVIDIA H200 (sm_90a) GPU Hardware Performance Calibrator - Standalone Makefile
# Override target architecture if needed: make GPU_ARCH=sm_80

NVCC       ?= nvcc
PYTHON     ?= python3
GPU_ARCH   ?= sm_90a
DEVICE_ID  ?= 0

# Map sm_XXa -> compute_XXa
COMPUTE_ARCH := $(patsubst sm_%,compute_%,$(GPU_ARCH))

BUILD_DIR  := build
TARGET     := $(BUILD_DIR)/gpu_calibrator

NVCC_FLAGS := -O3 -std=c++17 \
              -gencode arch=$(COMPUTE_ARCH),code=$(GPU_ARCH) \
              --expt-relaxed-constexpr \
              -lineinfo \
              -Xcompiler "-Wall -Wextra -Wno-unused-parameter" \
              -Iinclude -Iprobes -Ifitters

LDFLAGS    := -ldl

CU_SOURCES := \
    runner/main.cu \
    probes/01_compute/single_isa_bench.cu \
    probes/01_compute/sfu_bench.cu \
    probes/01_compute/tensor_core_bench.cu \
    probes/01_compute/pipeline_concurrency_bench.cu \
    probes/01_compute/roofline_sweep_bench.cu \
    probes/02_memory/hierarchy_topology_bench.cu \
    probes/02_memory/access_matrix_bench.cu \
    probes/02_memory/data_hazards_bench.cu \
    probes/02_memory/special_patterns_bench.cu \
    probes/03_movement/intra_sm_movement_bench.cu \
    probes/03_movement/tma_bench.cu \
    probes/03_movement/dma_and_overlap_bench.cu \
    probes/04_interconnect_rdma/intra_and_nvlink_bench.cu \
    probes/04_interconnect_rdma/ptx_rdma_and_consistency_bench.cu \
    probes/05_consistency_atomics/fences_and_orderings_bench.cu \
    probes/05_consistency_atomics/atomics_full_suite_bench.cu

CU_OBJECTS := $(patsubst %.cu,$(BUILD_DIR)/%.o,$(CU_SOURCES))

.PHONY: all clean self-test verify-isa verify-sass run-quick run-full fit-h200-profile

all: $(TARGET)

$(TARGET): $(CU_OBJECTS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

self-test:
	$(PYTHON) scripts/verify_isa.py --self-test

verify-isa: $(TARGET)
	$(PYTHON) scripts/verify_isa.py $(TARGET) --arch $(GPU_ARCH)

verify-sass: verify-isa

run-quick: $(TARGET)
	@mkdir -p profiles
	./$(TARGET) --device $(DEVICE_ID) --suite all --quick --output profiles/h200_quick_profile.json

run-full: $(TARGET)
	@mkdir -p profiles
	./$(TARGET) --device $(DEVICE_ID) --suite all --output profiles/h200_sm90a_profile.json

fit-h200-profile:
	$(PYTHON) -m fitters.h200_profile_fitter \
		--input profiles/h200_sm90a_profile.json \
		--output profiles/h200_modeler_profile.json

clean:
	rm -rf $(BUILD_DIR)
