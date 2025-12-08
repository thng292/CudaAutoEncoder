#include <cstdio>
#include <cuda_runtime.h>

namespace frien {

    float* alloc_tensor_storage(size_t numel) {
        float* ptr = nullptr;
        cudaError_t err = cudaMallocManaged(&ptr, numel * sizeof(float));
        
        if (err != cudaSuccess) {
            fprintf(stderr, "[CUDA Error] alloc_tensor_storage failed: %s\n", 
                    cudaGetErrorString(err));
            return nullptr; 
        }
        return ptr;
    }

    void free_tensor_storage(float* ptr) {
        if (ptr) {
            cudaFree(ptr);
        }
    }

} // namespace frien