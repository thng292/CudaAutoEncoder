.PHONY: all clean debug release

# --- 1. Argument Parsing (Config & Version) ---

# A. Detect Configuration (debug vs release)
ifneq ($(filter release,$(MAKECMDGOALS)),)
    CONFIG := release
else
    CONFIG := debug
endif

# B. Detect Kernel Version (v1, v2, etc.)
# We explicitly list the known "real" targets. Anything else is treated as a version.
KNOWN_TARGETS := debug release clean all $(OUTPUT)
# Filter out known targets from the command line args
VERSION_ARG := $(filter-out $(KNOWN_TARGETS),$(MAKECMDGOALS))

# If we found an extra argument, use it as the version.
ifneq ($(VERSION_ARG),)
    # Take the first unknown argument as the version
    KERNEL_VERSION := $(firstword $(VERSION_ARG))
else
    # Default version if none provided
    KERNEL_VERSION := v0
endif

# --- 2. Build Paths & Flags ---
NVCC := nvcc
OUTPUT := main.out
OBJ_DIR := build/$(CONFIG)

CXXFLAGS := -Isrc/include -std=c++20 -arch=native -MMD -MP -Xcompiler "-fopenmp" -lgomp -allow-unsupported-compiler

ifeq ($(CONFIG),debug)
    CXXFLAGS += -G -g -Xcompiler "-fsanitize=address" -DNRELEASE
else
    CXXFLAGS += -O2 -DRELEASE -dlto
endif

# --- 3. Sources & Objects ---
CPP_SOURCES := \
    src/grandom.cpp \
    src/adam.cpp \
    src/convolution.cpp \
    src/load_data.cpp \
    src/max_pool.cpp \
    src/module.cpp \
    src/tensor.cpp \
    src/upsample.cpp \
    src/loss.cpp \
    src/main.cpp

CU_SOURCES := \
    src/kernel/$(KERNEL_VERSION)/convolution.cu \
    src/kernel/$(KERNEL_VERSION)/max_pool.cu \
    src/kernel/$(KERNEL_VERSION)/upsample.cu \
    src/kernel/$(KERNEL_VERSION)/loss.cu \
    src/kernel/$(KERNEL_VERSION)/tensor.cu \
    src/kernel/$(KERNEL_VERSION)/fused_adam.cu

CPP_OBJS := $(patsubst src/%.cpp, $(OBJ_DIR)/%.o, $(CPP_SOURCES))
CU_OBJS := $(patsubst src/kernel/$(KERNEL_VERSION)/%.cu, $(OBJ_DIR)/kernel/$(KERNEL_VERSION)/%.o, $(CU_SOURCES))
OBJS := $(CPP_OBJS) $(CU_OBJS)
DEPS := $(OBJS:.o=.d)

# --- 4. Targets ---

all: debug

# Phony targets that trigger the build
debug: $(OUTPUT)
release: $(OUTPUT)

# === THE TRICK ===
# We turn the version argument (e.g., "v1") into a dummy target.
# If we don't do this, Make will stop with: "No rule to make target 'v1'".
# This rule effectively says: "If the user asks for 'v1', do nothing."
ifneq ($(VERSION_ARG),)
$(VERSION_ARG):
	@:
endif
# =================

$(OUTPUT): $(OBJS)
	@echo "Linking $(CONFIG) build (Kernel: $(KERNEL_VERSION)) to $(OUTPUT)..."
	$(NVCC) $(CXXFLAGS) -o $@ $^

$(OBJ_DIR)/%.o: src/%.cpp
	@echo "Compiling C++ $< [$(CONFIG)]"
	@mkdir -p $(dir $@)
	$(NVCC) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/kernel/$(KERNEL_VERSION)/%.o: src/kernel/$(KERNEL_VERSION)/%.cu
	@echo "Compiling CUDA $< [$(CONFIG) | $(KERNEL_VERSION)]"
	@mkdir -p $(dir $@)
	$(NVCC) $(CXXFLAGS) -c $< -o $@

-include $(DEPS)

clean:
	@echo "Cleaning build artifacts..."
	rm -rf build/
	rm -f $(OUTPUT)
	@echo "Clean complete."