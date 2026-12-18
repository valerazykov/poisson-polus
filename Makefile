CXX ?= g++
MPICXX ?= mpicxx
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -Wpedantic
OMPFLAGS ?= -fopenmp
LDFLAGS ?=
COMMON = src/main.cpp src/common.cpp
DIST = src/main_mpi.cpp src/mpi.cpp src/common.cpp
HEADERS = src/mpi.hpp src/common.hpp
MPI_DEFS = -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1

.PHONY: all clean
all: bin/poisson_seq bin/poisson_omp

.PHONY: mpi hybrid all-mpi cpu
mpi: bin/poisson_mpi
hybrid: bin/poisson_hybrid
all-mpi: all mpi
cpu: all-mpi hybrid

bin/poisson_mpi: $(DIST) $(HEADERS) | bin
	$(MPICXX) $(CXXFLAGS) $(MPI_DEFS) $(DIST) $(LDFLAGS) -o $@

bin/poisson_hybrid: $(DIST) $(HEADERS) | bin
	$(MPICXX) $(CXXFLAGS) $(MPI_DEFS) $(OMPFLAGS) $(DIST) $(LDFLAGS) -o $@

bin:
	mkdir -p bin

bin/poisson_seq: $(COMMON) src/sequential.cpp src/common.hpp | bin
	$(CXX) $(CXXFLAGS) $(COMMON) src/sequential.cpp $(LDFLAGS) -o $@

bin/poisson_omp: $(COMMON) src/openmp.cpp src/common.hpp | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(COMMON) src/openmp.cpp $(LDFLAGS) -o $@

clean:
	rm -f bin/poisson_seq bin/poisson_omp bin/poisson_mpi bin/poisson_hybrid
