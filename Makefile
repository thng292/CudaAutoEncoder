.PHONY: all clean debug release

# Compiler and flags
NVCC := nvcc
CONFIG ?= debug
KERNEL_VERSION ?= v0

ifeq ($(CONFIG), debug)
    CXXFLAGS := -Isrc/include -std=c++20 -arch=native -MMD -MP -G -g -Xcompiler -fsanitize=address
else ifeq ($(CONFIG), release)
    CXXFLAGS := -Isrc/include -std=c++20 -arch=native -MMD -MP -O3
else
    $(error Invalid CONFIG: $(CONFIG). Use 'debug' or 'release')
endif

# --- Build Configuration ---
OUTPUT := main.out
OBJ_DIR := build/$(CONFIG)

# Source files (HPP_SOURCES removed as they are tracked via dependencies)
CPP_SOURCES := \
    src/adam.cpp \
    src/convolution.cpp \
    src/load_data.cpp \
    src/max_pool.cpp \
    src/module.cpp \
    src/tensor.cpp \
    src/upsample.cpp \
    src/main.cpp

CU_SOURCES := \
    src/kernel/$(KERNEL_VERSION)/convolution.cu \
    src/kernel/$(KERNEL_VERSION)/max_pool.cu \
    src/kernel/$(KERNEL_VERSION)/upsample.cu \
    src/kernel/$(KERNEL_VERSION)/fused_adam.cu

# Map source files to object files in the build directory
CPP_OBJS := $(patsubst src/%.cpp, $(OBJ_DIR)/%.o, $(CPP_SOURCES))
# Handle the special path for CUDA kernels
CU_OBJS := $(patsubst src/kernel/$(KERNEL_VERSION)/%.cu, $(OBJ_DIR)/kernel/$(KERNEL_VERSION)/%.o, $(CU_SOURCES))
OBJS := $(CPP_OBJS) $(CU_OBJS)

# Dependency files (created by -MMD -MP)
DEPS := $(OBJS:.o=.d)

# Default target
all: debug

debug: $(OUTPUT)

release: CONFIG := release
release: $(OUTPUT)

# ----------------- Build Rules -----------------

# Main executable depends on all object files
$(OUTPUT): $(OBJS)
	@echo "Linking $(OUTPUT)..."
	$(NVCC) $(CXXFLAGS) -o $@ $^

# Rule for compiling C++ source files into object files
# $@ is the target (.o file), $< is the first prerequisite (.cpp file)
$(OBJ_DIR)/%.o: src/%.cpp
	@echo "Compiling C++ $<"
	@mkdir -p $(dir $@)
	$(NVCC) $(CXXFLAGS) -c $< -o $@

# Rule for compiling CUDA source files into object files
$(OBJ_DIR)/kernel/$(KERNEL_VERSION)/%.o: src/kernel/$(KERNEL_VERSION)/%.cu
	@echo "Compiling CUDA $<"
	@mkdir -p $(dir $@)
	$(NVCC) $(CXXFLAGS) -c $< -o $@

# Include dependency files created by -MMD.
# If a header file changes, the corresponding .o file will be rebuilt automatically.
-include $(DEPS)

# Clean target
clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(OBJ_DIR)
	rm -f $(OUTPUT)
	@echo "Clean complete."