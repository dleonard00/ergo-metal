SDK := macosx
BREW := /opt/homebrew
METAL := xcrun -sdk $(SDK) metal -std=metal4.1 -O3 -ffast-math -I metal
METALLIB := xcrun -sdk $(SDK) metallib
CXX := xcrun -sdk $(SDK) clang++ -O3 -std=c++20 -arch arm64 -mmacosx-version-min=27.2
CC := xcrun -sdk $(SDK) clang -O3 -std=c11 -arch arm64 -mmacosx-version-min=27.2

INCLUDES := -I native -I src -I $(BREW)/include
LDFLAGS := -L $(BREW)/lib -Wl,-rpath,$(BREW)/lib \
           -lsentencepiece -labsl_status -lrdma -lpthread \
           -framework Metal -framework Foundation -framework Accelerate

all: build/ergo.metallib build/ergo-metal

build:
	mkdir -p build

build/kernels_ergo.air: metal/kernels_ergo.metal metal/common.metal | build
	$(METAL) -c metal/kernels_ergo.metal -o $@

build/kernels_prefill.air: metal/kernels_prefill.metal metal/common.metal | build
	$(METAL) -c metal/kernels_prefill.metal -o $@

build/kernels_dspark.air: metal/kernels_dspark.metal metal/common.metal | build
	$(METAL) -c metal/kernels_dspark.metal -o $@

build/kernels_r2.air: metal/kernels_r2.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r2.metal -o $@

build/kernels_r3.air: metal/kernels_r3.metal metal/common.metal | build
	$(METAL) -c metal/kernels_r3.metal -o $@

build/ergo.metallib: build/kernels_ergo.air build/kernels_prefill.air build/kernels_dspark.air build/kernels_r2.air build/kernels_r3.air
	$(METALLIB) $^ -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(CXX) -fobjc-arc -I native -c native/metal_bridge.mm -o $@

build/rdma_transport.o: native/rdma_transport.c native/rdma_transport.h | build
	$(CC) -I native -c native/rdma_transport.c -o $@

build/main.o: src/main.cpp src/engine.hpp src/dspark.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp src/tokenizer.hpp src/server.hpp native/metal_bridge.h native/rdma_transport.h | build
	$(CXX) $(INCLUDES) -c src/main.cpp -o $@

build/ergo-metal: build/main.o build/metal_bridge.o build/rdma_transport.o
	$(CXX) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build

.PHONY: all clean
