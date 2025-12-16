#include <cuda_runtime.h>

#include "loss.hpp"

namespace frien {

    // CUDA kernel for MSE loss computation
    __global__ void mseKernel_device(
        float* pred,
        float* target,
        float* grad_output,
        float* loss_out,
        size_t numel,
        float scale
    )
    {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx < numel) {
            float diff = pred[idx] - target[idx];
            grad_output[idx] = diff * scale;
            atomicAdd(loss_out, diff * diff);
        }
    }

    auto MSELoss::mseKernel(Tensor pred, Tensor target, Tensor grad_output)
        -> float
    {
        float* p_data = pred->storage.get();
        float* t_data = target->storage.get();
        float* g_data = grad_output->storage.get();

        size_t numel = pred->getSize1D();
        float scale = 2.0f / static_cast<float>(numel);

        // Allocate device memory for accumulating loss
        float* d_loss = nullptr;
        cudaMallocManaged(&d_loss, sizeof(float));
        *d_loss = 0.0f;

        // Configure grid and block dimensions
        int blockSize = 256;
        int gridSize = (numel + blockSize - 1) / blockSize;

        cudaDeviceSynchronize();
        // Launch kernel
        mseKernel_device<<<gridSize, blockSize>>>(
            p_data, t_data, g_data, d_loss, numel, scale
        );

        // Synchronize to ensure kernel completion
        cudaDeviceSynchronize();

        float result = *d_loss / static_cast<float>(numel);

        // Free device memory
        cudaFree(d_loss);

        return result;
    }

}  // namespace frien