#include <cuda_runtime.h>

#include <cmath>

#include "adam.hpp"
#include "tensor.hpp"

namespace frien {

    constexpr int BLOCK_SIZE = 256;

    // --- Kernels ---

    __global__ void adam_m_update_kernel(
        float* m, const float* grad, float beta_1, size_t n
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            m[idx] = beta_1 * m[idx] + (1.0f - beta_1) * grad[idx];
        }
    }

    __global__ void adam_v_update_kernel(
        float* v, const float* grad, float beta_2, size_t n
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            float g = grad[idx];
            v[idx] = beta_2 * v[idx] + (1.0f - beta_2) * (g * g);
        }
    }

    __global__ void adam_param_update_kernel(
        float* param,
        const float* m,
        const float* v,
        float lr,
        float epsilon,
        float m_hat_scale,
        float v_hat_scale,
        size_t n
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            float m_hat = m[idx] * m_hat_scale;
            float v_hat = v[idx] * v_hat_scale;

            param[idx] -= lr * m_hat / (sqrtf(v_hat) + epsilon);
        }
    }

    // --- Host Wrappers ---

    auto AdamOptimizer::fusedMUpdate(Tensor m, Tensor grad) -> void
    {
        size_t n = m->getSize1D();
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

        adam_m_update_kernel<<<blocks, BLOCK_SIZE>>>(
            m->storage.get(), grad->storage.get(), this->hyper_params.beta_1, n
        );
        cudaDeviceSynchronize();
    }

    auto AdamOptimizer::fusedVUpdate(Tensor v, Tensor grad) -> void
    {
        size_t n = v->getSize1D();
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

        adam_v_update_kernel<<<blocks, BLOCK_SIZE>>>(
            v->storage.get(), grad->storage.get(), this->hyper_params.beta_2, n
        );
        cudaDeviceSynchronize();
    }

    auto AdamOptimizer::fusedParamUpdate(ParamDict& param_dict) -> void
    {
        size_t n = param_dict.parmeter->getSize1D();
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

        float beta_1_t = std::pow(this->hyper_params.beta_1, (float)this->time);
        float beta_2_t = std::pow(this->hyper_params.beta_2, (float)this->time);

        // Pre-calculate scales for bias correction to avoid pow() inside kernel
        float m_hat_scale = 1.0f / (1.0f - beta_1_t);
        float v_hat_scale = 1.0f / (1.0f - beta_2_t);

        adam_param_update_kernel<<<blocks, BLOCK_SIZE>>>(
            param_dict.parmeter->storage.get(),
            param_dict.m->storage.get(),
            param_dict.v->storage.get(),
            this->hyper_params.lr,
            this->hyper_params.epsilon,
            m_hat_scale,
            v_hat_scale,
            n
        );
        cudaDeviceSynchronize();
    }

}  // namespace frien
