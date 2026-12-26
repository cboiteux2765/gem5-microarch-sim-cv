GEM5_ROOT ?= $(HOME)/gem5
CXX_RV ?= riscv64-linux-gnu-g++
CXX_NATIVE ?= g++
CXXFLAGS_COMMON := -std=c++17 -O2 -Wall -Wextra -Werror -fno-tree-vectorize
M5LIB := $(GEM5_ROOT)/util/m5/build/riscv/out/libm5.a
.PHONY: all native test clean
all: build/bench-riscv
build/bench-riscv: workloads/bench.cpp
	@mkdir -p build
	@test -f "$(M5LIB)" || (echo "Missing $(M5LIB); follow README setup"; exit 1)
	$(CXX_RV) $(CXXFLAGS_COMMON) -march=rv64gc -mabi=lp64d -static -DGEM5_ROI -I"$(GEM5_ROOT)/include" $< "$(M5LIB)" -o $@
native: build/bench-native
build/bench-native: workloads/bench.cpp
	@mkdir -p build
	$(CXX_NATIVE) $(CXXFLAGS_COMMON) $< -o $@
test: native
	python3 -m unittest discover -s tests -v
clean:
	rm -rf build
