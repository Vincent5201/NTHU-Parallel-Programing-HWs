CXX = mpicxx
#CXXFLAGS = -O3 -Wall -Wextra -I/opt/nvidia/nsight-systems/2026.1.3/target-linux-x64/nvtx/include
CXXFLAGS = -O3
all: hw1
mpiio: hw1.cc hash.h
	$(CXX) $(CXXFLAGS) hw1.cc -o $@
clean:
	rm -f hw1
