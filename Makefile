# cutf build
# Usage:
#   make            # build cutf
#   make test       # build and run host sieve test
#   make test-kernels
#   make all-tests
#   make clean

CXX      ?= g++
NVCC     ?= nvcc
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
#NVFLAGS  ?= -O3 -std=c++17 -arch=sm_120 --resource-usage
NVFLAGS  ?= -O3 -std=c++17 

SIEVE_OBJ := sieve.o
KERNEL_OBJ := kernels.o

.PHONY: all test test-kernels all-tests clean

all: cutf

cutf: main.o $(SIEVE_OBJ) $(KERNEL_OBJ)
	$(NVCC) $(NVFLAGS) -o $@ $^

test_sieve: test_sieve.o $(SIEVE_OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $^

test_kernels: test_kernels.o $(SIEVE_OBJ) $(KERNEL_OBJ)
	$(NVCC) $(NVFLAGS) -o $@ $^

test: test_sieve
	./test_sieve

test-kernels: test_kernels
	./test_kernels

all-tests: test test-kernels

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

%.o: %.cu
	$(NVCC) $(NVFLAGS) -c $< -o $@

clean:
	rm -f cutf test_sieve test_kernels *.o *.ckp results.txt
