CXX ?= g++
MPICXX ?= mpicxx
NVCC ?= nvcc
ARCH = sm_60
HOST_COMP = mpicc
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -Wpedantic
OMPFLAGS ?= -fopenmp
LDFLAGS ?=
COMMON = src/main.cpp src/common.cpp
DIST = src/main_mpi.cpp src/mpi.cpp src/common.cpp
HEADERS = src/mpi.hpp src/common.hpp
MPI_DEFS = -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1
NVFLAGS = -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) --fmad=false $(MPI_DEFS)

.PHONY: all clean
all: bin/poisson_seq bin/poisson_omp

.PHONY: mpi hybrid cuda all-mpi cpu final
mpi: bin/poisson_mpi
hybrid: bin/poisson_hybrid
cuda: bin/poisson_cuda
all-mpi: all mpi
cpu: all-mpi hybrid
final: cpu cuda

bin/poisson_mpi: $(DIST) $(HEADERS) | bin
	$(MPICXX) $(CXXFLAGS) $(MPI_DEFS) $(DIST) $(LDFLAGS) -o $@

bin/poisson_hybrid: $(DIST) $(HEADERS) | bin
	$(MPICXX) $(CXXFLAGS) $(MPI_DEFS) $(OMPFLAGS) $(DIST) $(LDFLAGS) -o $@

# Compile only the GPU translation unit with nvcc. The MPI wrapper supplies
# the MPI include and library paths for the selected installation.
bin/cuda_$(ARCH).o: src/cuda.cu src/cuda.hpp $(HEADERS) | bin
	$(NVCC) $(NVFLAGS) -c $< -o $@

bin/%_host.o: src/%.cpp src/cuda.hpp $(HEADERS) | bin
	$(MPICXX) $(CXXFLAGS) $(MPI_DEFS) -DPOISSON_CUDA -c $< -o $@

.PHONY: bin/poisson_cuda
bin/poisson_cuda: bin/main_mpi_host.o bin/mpi_host.o bin/common_host.o bin/cuda_$(ARCH).o
	$(NVCC) -arch=$(ARCH) -ccbin $(HOST_COMP) $^ $(LDFLAGS) -lstdc++ -lm -o $@

bin:
	mkdir -p bin

bin/poisson_seq: $(COMMON) src/sequential.cpp src/common.hpp | bin
	$(CXX) $(CXXFLAGS) $(COMMON) src/sequential.cpp $(LDFLAGS) -o $@

bin/poisson_omp: $(COMMON) src/openmp.cpp src/common.hpp | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(COMMON) src/openmp.cpp $(LDFLAGS) -o $@

clean:
	rm -f bin/poisson_seq bin/poisson_omp bin/poisson_mpi bin/poisson_hybrid bin/poisson_cuda
	rm -f bin/*_host.o bin/cuda_sm_*.o
