NVCC      := nvcc
NVCCFLAGS := -O3 -arch=sm_120 -lineinfo -std=c++17
LIBS      := -lcublas
BUILD     := build

.PHONY: all test clean

all: $(BUILD)/test_sgemm

# Rebuild when the test, the helpers, or any kernel header changes
$(BUILD)/test_sgemm: bench/test_sgemm.cu bench/common.cuh $(wildcard kernels/*.cuh) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LIBS)

$(BUILD):
	mkdir -p $@

test: $(BUILD)/test_sgemm
	./$(BUILD)/test_sgemm

clean:
	rm -rf $(BUILD)
