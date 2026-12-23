# PP26 HW4 AMD HIP Makefile.

HIPCC      ?= $(or $(shell command -v hipcc 2>/dev/null),/opt/rocm/bin/hipcc)
HIPCCFLAGS  = -O3 -std=c++17 --offload-arch=gfx1201

COMMON_DEPS = pp_gemm.h driver_common.hiph gemm_device.hiph

.PHONY: all clean
all: hw4a hw4b

hw4a: driver_gemm.hip gemm.hip $(COMMON_DEPS)
	$(HIPCC) $(HIPCCFLAGS) -o $@ driver_gemm.hip gemm.hip

hw4b: driver_attn.hip attn.hip gemm.hip pp_attn.h $(COMMON_DEPS)
	$(HIPCC) $(HIPCCFLAGS) -o $@ driver_attn.hip attn.hip gemm.hip

clean:
	rm -f hw4a hw4b