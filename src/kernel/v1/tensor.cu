#include <cuda_runtime.h>

#include <cstdio>

#include "logging.hpp"

namespace frien {

    float* alloc_tensor_storage(size_t numel)
    {
        float* ptr = nullptr;
        cudaError_t err = cudaMallocManaged(&ptr, numel * sizeof(float));

        if (err != cudaSuccess) {
            LogCritical(
                "cudaMallocManaged failed: {}", cudaGetErrorString(err)
            );
            exit(EXIT_FAILURE);
            return nullptr;
        }
        return ptr;
    }

    void free_tensor_storage(float* ptr)
    {
        if (ptr) {
            cudaFree(ptr);
        }
    }

}  // namespace frien