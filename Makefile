NVCC      := nvcc
NVCCFLAGS := -O3 -arch=sm_120 -lineinfo -std=c++17
LIBS      := -lcublas
BUILD     := build
GEN       := $(BUILD)/gen
NCHUNKS   := 64

# Generated variant sources: variants_00.cu ... variants_63.cu, registry.cu
CHUNK_IDS := $(shell seq -f '%02g' 0 $(shell expr $(NCHUNKS) - 1))
GEN_SRCS  := $(patsubst %,$(GEN)/variants_%.cu,$(CHUNK_IDS)) $(GEN)/registry.cu
GEN_OBJS  := $(GEN_SRCS:.cu=.o)
HEADERS   := bench/common.cuh bench/variants.cuh $(wildcard kernels/*.cuh)

.PHONY: all test check-variants clean

all: $(BUILD)/test_sgemm $(BUILD)/check_variants $(BUILD)/sweep

# Rebuild when the test, the helpers, or any kernel header changes
$(BUILD)/test_sgemm: bench/test_sgemm.cu $(HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LIBS)

# Generate the variant sources. The stamp file stands in for all of them,
# so the script runs once, not once per file. The script only rewrites
# files whose contents changed, so unchanged chunks aren't recompiled.
$(GEN)/.stamp: scripts/measure/gen_variants.py scripts/common/design_space.py
	python3 -m scripts.measure.gen_variants --chunks $(NCHUNKS) --out $(GEN)
	touch $@
$(GEN_SRCS): $(GEN)/.stamp ;

# Each chunk compiles separately, so make -j builds them in parallel
$(GEN)/%.o: $(GEN)/%.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -I. -c $< -o $@

$(BUILD)/check_variants: bench/check_variants.cu $(GEN_OBJS) $(HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -I. $< $(GEN_OBJS) -o $@ $(LIBS)

$(BUILD)/sweep: bench/sweep.cu $(GEN_OBJS) $(HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -I. $< $(GEN_OBJS) -o $@ $(LIBS)

$(BUILD):
	mkdir -p $@

test: $(BUILD)/test_sgemm
	./$(BUILD)/test_sgemm

check-variants: $(BUILD)/check_variants
	./$(BUILD)/check_variants

clean:
	rm -rf $(BUILD)
