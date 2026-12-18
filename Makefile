CXX ?= g++
MPICXX ?= mpicxx
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -Wpedantic
OMPFLAGS ?= -fopenmp
LDFLAGS ?=
COMMON = src/main.cpp src/common.cpp

.PHONY: all clean
all: bin/poisson_seq bin/poisson_omp

.PHONY: mpi all-mpi
mpi: bin/poisson_mpi
all-mpi: all mpi

bin/poisson_mpi: src/main_mpi.cpp src/mpi.cpp src/mpi.hpp src/common.cpp src/common.hpp | bin
	$(MPICXX) $(CXXFLAGS) src/main_mpi.cpp src/mpi.cpp src/common.cpp $(LDFLAGS) -o $@

bin:
	mkdir -p bin

bin/poisson_seq: $(COMMON) src/sequential.cpp src/common.hpp | bin
	$(CXX) $(CXXFLAGS) $(COMMON) src/sequential.cpp $(LDFLAGS) -o $@

bin/poisson_omp: $(COMMON) src/openmp.cpp src/common.hpp | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(COMMON) src/openmp.cpp $(LDFLAGS) -o $@

clean:
	rm -f bin/poisson_seq bin/poisson_omp bin/poisson_mpi
