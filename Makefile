CXX ?= g++
NVCC ?= nvcc
CUDA ?= 1
ARCH ?= sm_86
CXXFLAGS ?= -O3 -march=native
# Prefer a system LP64 BLAS. Some workstations only have the SciPy wheel BLAS.
ifeq ($(origin OPENBLAS),undefined)
OPENBLAS := $(shell pkg-config --libs openblas 2>/dev/null)
ifeq ($(strip $(OPENBLAS)),)
SCIPY_LIB := $(shell python3 -c "import pathlib,scipy; p=pathlib.Path(scipy.__file__).resolve().parents[1]/'scipy.libs'; print(next(p.glob('libscipy_openblas-*.so'),''))" 2>/dev/null)
ifneq ($(strip $(SCIPY_LIB)),)
OPENBLAS := $(SCIPY_LIB) -Wl,-rpath,$(dir $(SCIPY_LIB))
BLAS_CPPFLAGS := -DSCIPY_BLAS
else
OPENBLAS := -lopenblas
endif
endif
endif
COMMON = $(CXXFLAGS) -std=c++17 -fopenmp $(BLAS_CPPFLAGS)
BUILD = build
MSTM = third_party/mstm
HEADERS = src/material.hpp src/dense_layer.hpp src/special.hpp src/standing.hpp src/dense.hpp
HEX_HEADERS = src/chart_cuda.hpp src/grouped_material.hpp src/prism_normal.hpp src/interface_layer.hpp
CORE = src/hex.cpp src/dense.cpp

.PHONY: all check check-cuda
all: $(BUILD)/iitm_mesh_cpu $(if $(filter 1,$(CUDA)),$(BUILD)/iitm_mesh_cuda) $(BUILD)/compact_so3 $(BUILD)/iitm_hex_cpu $(if $(filter 1,$(CUDA)),$(BUILD)/iitm_hex_cuda)

$(BUILD):
	mkdir -p $@

$(BUILD)/compact_so3: $(MSTM)/so3_recurrences.f90 $(MSTM)/so3_average.f90 src/compact_so3.f90 | $(BUILD)
	gfortran -O3 -march=native -fopenmp -cpp -DIITM_BLAS_SO3 $(BLAS_CPPFLAGS) -ffree-line-length-none -J$(BUILD) $^ $(OPENBLAS) -o $@

$(BUILD)/iitm_hex_cpu: $(CORE) $(HEADERS) $(HEX_HEADERS) | $(BUILD)
	$(CXX) $(COMMON) $(CORE) $(OPENBLAS) -o $@

$(BUILD)/iitm_hex_cuda: $(CORE) $(HEADERS) $(HEX_HEADERS) src/fast_cuda.hpp $(BUILD)/dense_cuda.o | $(BUILD)
	$(CXX) $(COMMON) -DWITH_CUDA $(CORE) $(BUILD)/dense_cuda.o $(OPENBLAS) -lcusolver -lcublas -lcudart -ldl -o $@

$(BUILD)/iitm_mesh_cpu: src/mesh.cpp src/dense.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(COMMON) src/mesh.cpp src/dense.cpp $(OPENBLAS) -o $@

$(BUILD)/iitm_mesh_cuda: src/mesh.cpp src/dense.cpp $(HEADERS) $(BUILD)/dense_cuda.o | $(BUILD)
	$(CXX) $(COMMON) -DWITH_CUDA src/mesh.cpp src/dense.cpp $(BUILD)/dense_cuda.o $(OPENBLAS) -lcusolver -lcublas -lcudart -ldl -o $@

$(BUILD)/dense_cuda.o: src/dense_cuda.cu src/chart_cuda.inc src/chart_cuda.hpp src/fast_cuda.hpp src/dense.hpp src/mesh_cuda.hpp src/mesh_cuda_kernels.inc | $(BUILD)
	$(NVCC) -O3 -Xcompiler=-fopenmp -std=c++17 -arch=$(ARCH) -c $< -o $@

$(BUILD)/check_shifted_sphere: tests/shifted_sphere.cpp src/interface_layer.hpp $(HEADERS) src/dense.cpp | $(BUILD)
	$(CXX) $(COMMON) $< src/dense.cpp $(OPENBLAS) -o $@

$(BUILD)/check_high_order_so3: $(MSTM)/so3_recurrences.f90 $(MSTM)/so3_average.f90 tests/high_order_so3.f90 | $(BUILD)
	mkdir -p $(BUILD)/high-order-mods
	gfortran -O2 -cpp -ffree-line-length-none -ffpe-trap=overflow,invalid,zero -J$(BUILD)/high-order-mods $^ -o $@

$(BUILD)/check_scaled_waves: tests/scaled_waves.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(COMMON) $< -o $@

check: $(BUILD)/check_scaled_waves $(BUILD)/check_high_order_so3 $(BUILD)/check_shifted_sphere $(BUILD)/iitm_mesh_cpu $(BUILD)/iitm_hex_cpu $(BUILD)/compact_so3
	$(BUILD)/check_scaled_waves
	$(BUILD)/check_high_order_so3
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check.py
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check_obj.py
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check_joined.py
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check_absorption.py

check-cuda: $(BUILD)/check_scaled_waves $(BUILD)/check_shifted_sphere $(BUILD)/iitm_mesh_cuda $(BUILD)/iitm_mesh_cpu $(BUILD)/iitm_hex_cpu $(BUILD)/compact_so3 $(BUILD)/iitm_hex_cuda
	$(BUILD)/check_scaled_waves
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check.py --cuda
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check_obj.py --cuda
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check_joined.py --cuda
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check_absorption.py --cuda
