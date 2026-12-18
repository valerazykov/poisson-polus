CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -Wpedantic
LDFLAGS ?=
COMMON = src/main.cpp src/common.cpp

.PHONY: all clean
all: bin/poisson_seq

bin:
	mkdir -p bin

bin/poisson_seq: $(COMMON) src/sequential.cpp src/common.hpp | bin
	$(CXX) $(CXXFLAGS) $(COMMON) src/sequential.cpp $(LDFLAGS) -o $@

clean:
	rm -f bin/poisson_seq
