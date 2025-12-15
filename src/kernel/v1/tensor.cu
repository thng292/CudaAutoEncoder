#include <cuda_runtime.h>

#include <cstdio>

#include "logging.hpp"
#include "tensor.hpp"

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

    auto Tensor_::toDevice(Device device) -> void
    {
        auto loc = cudaMemLocation{};
        switch (device) {
            case Device::CPU:
                loc = {.type = cudaMemLocationTypeHost, .id = 0};
                break;
            case Device::CUDA:
                loc = {.type = cudaMemLocationTypeDevice, .id = 0};
                break;
        }
        cudaMemPrefetchAsync(this->storage.get(), this->getSize1D(), loc, 0);
        if (this->grad) {
            this->grad->toDevice(device);
        }
    }

}  // namespace frien