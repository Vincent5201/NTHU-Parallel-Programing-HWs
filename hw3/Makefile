CC = gcc
CXX = g++
NVCC = nvcc
HIPCC = hipcc

NVFLAGS = -std=c++17 -O3 -Xptxas="-v" -arch=sm_120
HIPCCFLAGS = -std=c++17 -O3 --offload-arch=gfx1201 

LDFLAGS = -lm
EXES = hw3-1 hw3-2 hw3-1-amd hw3-2-amd

hw3-2: NVFLAGS += -Xcompiler="-fopenmp"
hw3-2-amd: HIPCCFLAGS += -fopenmp

.PHONY: all clean

all: $(EXES)

clean:
	rm -f $(EXES)

seq: seq.cc
	$(CXX) $(CXXFLAGS) -o $@ $?

hw3-1: hw3-1.cu
	$(NVCC) $(NVFLAGS) $(LDFLAGS) -o $@ $?

hw3-1-amd: hw3-1.hip
	$(HIPCC) $(HIPCCFLAGS) $(LDFLAGS) -o $@ $<

hw3-2: hw3-2.cu
	$(NVCC) $(NVFLAGS) $(LDFLAGS) -o $@ $?

hw3-2-amd: hw3-2.hip
	$(HIPCC) $(HIPCCFLAGS) $(LDFLAGS) -o $@ $<
