# PP26 HW4 example Makefile.
#
# The judge builds your submission with the official drivers and headers. It
# takes the value of NVFLAGS from your Makefile (if you submit one) and uses it
# to compile gemm.cu and attn.cu; other rules in your Makefile are not used.
# Only the CUDA runtime may be linked.

NVCC    ?= $(or $(shell command -v nvcc 2>/dev/null),/usr/local/cuda/bin/nvcc)
NVFLAGS  = -O3 -std=c++17 -arch=sm_120 

COMMON_DEPS = pp_gemm.h driver_common.cuh gemm_device.cuh

.PHONY: all clean
all: hw4a hw4b

hw4a: driver_gemm.cu gemm.cu $(COMMON_DEPS)
	$(NVCC) $(NVFLAGS) -o $@ driver_gemm.cu gemm.cu

hw4b: driver_attn.cu attn.cu gemm.cu pp_attn.h $(COMMON_DEPS)
	$(NVCC) $(NVFLAGS) -o $@ driver_attn.cu attn.cu gemm.cu

clean:
	rm -f hw4a hw4b
