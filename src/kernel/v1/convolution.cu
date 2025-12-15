#include <cuda_runtime.h>

#include <array>
#include <cassert>

#include "convolution.hpp"

namespace frien {
    // CUDA kernel for ReLU activation
    __global__ void relu_kernel(float* output, size_t numel)
    {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < numel) {
            if (output[idx] < 0) {
                output[idx] = 0;
            }
        }
    }

    auto Convolution::relu(Tensor input, Tensor output) -> void
    {
        ASSERT_RANGE(input->getSize(), output->getSize());
        size_t numel = output->getSize1D();

        int blockSize = 256;
        int gridSize = (numel + blockSize - 1) / blockSize;

        relu_kernel<<<gridSize, blockSize>>>(output->storage.get(), numel);
        cudaDeviceSynchronize();
    }

    // CUDA kernel for ReLU backward pass
    __global__ void relu_backward_kernel(
        float* intermediate,
        float* output_grad,
        float* intermediate_grad,
        size_t numel
    )
    {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < numel) {
            if (intermediate[idx] >= 0.0f) {
                intermediate_grad[idx] = output_grad[idx];
            }
        }
    }

    auto Convolution::reluBackward() -> void
    {
        auto output_grad = this->_cached_output->grad;
        auto intermediate_grad = this->_intermediate->grad;
        ASSERT_RANGE(output_grad->getSize(), intermediate_grad->getSize());
        auto size = this->_intermediate->getSize1D();

        int blockSize = 256;
        int gridSize = (size + blockSize - 1) / blockSize;

        relu_backward_kernel<<<gridSize, blockSize>>>(
            this->_intermediate->storage.get(),
            output_grad->storage.get(),
            intermediate_grad->storage.get(),
            size
        );
        cudaDeviceSynchronize();
    }

    // CUDA kernel for bias setting
    __global__ void set_bias_kernel(
        float* input, float* bias, size_t numel, size_t num_filter
    )
    {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < numel) {
            input[idx] = bias[idx % num_filter];
        }
    }

    auto Convolution::setBias(Tensor input) -> void
    {
        assert(input->getSize().back() == this->num_filter);
        size_t numel = input->getSize1D();

        int blockSize = 256;
        int gridSize = (numel + blockSize - 1) / blockSize;

        set_bias_kernel<<<gridSize, blockSize>>>(
            input->storage.get(),
            this->bias->storage.get(),
            numel,
            this->num_filter
        );
        cudaDeviceSynchronize();
    }

    // CUDA kernel for bias backward pass
    __global__ void bias_backward_kernel(
        float* intermediate_grad,
        float* bias_grad,
        size_t size,
        size_t num_filter
    )
    {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < size) {
            atomicAdd(&bias_grad[idx % num_filter], intermediate_grad[idx]);
        }
    }

    auto Convolution::biasBackward() -> void
    {
        auto size = this->_intermediate->getSize1D();

        int blockSize = 256;
        int gridSize = (size + blockSize - 1) / blockSize;

        bias_backward_kernel<<<gridSize, blockSize>>>(
            this->_intermediate->grad->storage.get(),
            this->bias->grad->storage.get(),
            size,
            this->num_filter
        );
        cudaDeviceSynchronize();
    }

    // ========== CUDA Kernels for Implicit GEMM Convolution ==========

    __device__ __forceinline__ int compute_h(
        int p, int r, int R, int stride, int padding
    )
    {
        return p * stride + R - r - 1 + padding;
    }

    __device__ __forceinline__ int compute_w(
        int q, int s, int S, int stride, int padding
    )
    {
        return q * stride + S - s - 1 + padding;
    }

    __device__ __forceinline__ float get_image_pixel(
        float* image,
        int n,
        int h,
        int w,
        int c,
        int batch_size,
        int H,
        int W,
        int C
    )
    {
        if (h < 0 || h >= H || w < 0 || w >= W) {
            return 0.0f;
        }
        return image[((n * H + h) * W + w) * C + c];
    }

    __device__ __forceinline__ float get_filter_pixel(
        float* filters,
        int k,
        int r,
        int s,
        int c,
        int num_filter,
        int R,
        int S,
        int C
    )
    {
        if (r < 0 || r >= R || s < 0 || s >= S) {
            return 0.0f;
        }
        return filters[((k * R + r) * S + s) * C + c];
    }

    // Forward pass GEMM kernel
    // Each thread computes one element of the output matrix
    __global__ void implicit_gemm_forward_kernel(
        float* image,    // Input: (N, H, W, C)
        float* filters,  // Filters: (K, R, S, C)
        float* output,   // Output: (N*P*Q, K)
        int N,           // Batch size
        int H,
        int W,
        int C,  // Input spatial and channel dims
        int P,
        int Q,
        int K,  // Output spatial and filter dims
        int R,
        int S,  // Filter spatial dims
        int padding,
        int stride
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total_threads = gridDim.x * blockDim.x;
        int GEMM_M = N * P * Q;  // Rows of output matrix
        int GEMM_N = K;          // Cols of output matrix
        int GEMM_K = C * R * S;  // Reduction dimension

        for (int base_idx = idx; base_idx < GEMM_M * GEMM_N;
             base_idx += total_threads) {
            int gemm_m = base_idx / GEMM_N;
            int gemm_n = base_idx % GEMM_N;

            // Decode output position
            int n = gemm_m / (P * Q);
            int npq_residual = gemm_m % (P * Q);
            int p = npq_residual / Q;
            int q = npq_residual % Q;
            int k = gemm_n;

            float accum = 0.0f;

            // Dot product over K dimension
            for (int gemm_k = 0; gemm_k < GEMM_K; ++gemm_k) {
                int c = gemm_k / (R * S);
                int crs_residual = gemm_k % (R * S);
                int r = crs_residual / S;
                int s = crs_residual % S;

                int h = compute_h(p, r, R, stride, padding);
                int w = compute_w(q, s, S, stride, padding);

                float img_val = get_image_pixel(image, n, h, w, c, N, H, W, C);
                float filter_val =
                    get_filter_pixel(filters, k, r, s, c, K, R, S, C);

                accum += img_val * filter_val;
            }

            output[gemm_m * GEMM_N + gemm_n] += accum;
        }
    }

    auto Convolution::addImplicitGEMMConvolution(
        Tensor batched_image, Tensor output
    ) -> void
    {
        // C (N*P*Q, K) = A (N*H*W, R*S*C) @ B (R*S*C, K)
        // where implicit indexing handles spatial to matrix mapping

        const auto N = output->sizes[0];  // Batch size
        const auto P = output->sizes[1];  // Output height
        const auto Q = output->sizes[2];  // Output width
        const auto K = this->num_filter;  // Output channels
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;
        const auto C = batched_image->sizes[3];  // Input channels
        const auto H = batched_image->sizes[1];
        const auto W = batched_image->sizes[2];

        int GEMM_M = N * P * Q;
        int GEMM_N = K;
        int total_elements = GEMM_M * GEMM_N;

        // Launch kernel
        int blockSize = 256;
        int gridSize = (total_elements + blockSize - 1) / blockSize;

        implicit_gemm_forward_kernel<<<gridSize, blockSize>>>(
            batched_image->storage.get(),
            this->filters->storage.get(),
            output->storage.get(),
            N,
            H,
            W,
            C,
            P,
            Q,
            K,
            R,
            S,
            this->padding,
            this->stride
        );
        cudaDeviceSynchronize();
    }

    // ========== Backward Pass Kernels ==========

    // Filter gradient GEMM kernel
    __global__ void implicit_gemm_filter_backward_kernel(
        float* image,        // Input: (N, H, W, C)
        float* output_grad,  // dL/dY: (N*P*Q, K)
        float* filter_grad,  // dL/dFilters: (K, R, S, C)
        int N,               // Batch size
        int H,
        int W,
        int C,  // Input spatial and channel dims
        int P,
        int Q,
        int K,  // Output spatial and filter dims
        int R,
        int S,  // Filter spatial dims
        int padding,
        int stride
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total_threads = gridDim.x * blockDim.x;
        int GEMM_M = C * R * S;  // Rows of filter gradient matrix
        int GEMM_N = K;          // Cols of filter gradient matrix
        int GEMM_K = N * P * Q;  // Reduction dimension

        for (int base_idx = idx; base_idx < GEMM_M * GEMM_N;
             base_idx += total_threads) {
            int gemm_m = base_idx / GEMM_N;
            int gemm_n = base_idx % GEMM_N;

            // Decode filter position
            int c = gemm_m / (R * S);
            int crs_residual = gemm_m % (R * S);
            int r = crs_residual / S;
            int s = crs_residual % S;
            int k = gemm_n;

            float accum = 0.0f;

            // Dot product over output positions
            for (int gemm_k = 0; gemm_k < GEMM_K; ++gemm_k) {
                int n = gemm_k / (P * Q);
                int npq_residual = gemm_k % (P * Q);
                int p = npq_residual / Q;
                int q = npq_residual % Q;

                int h = compute_h(p, r, R, stride, padding);
                int w = compute_w(q, s, S, stride, padding);

                float img_val = get_image_pixel(image, n, h, w, c, N, H, W, C);
                float grad_val = output_grad[gemm_k * GEMM_N + gemm_n];

                accum += img_val * grad_val;
            }

            atomicAdd(&filter_grad[base_idx], accum);
        }
    }

    auto Convolution::inputBackward() -> void
    {
        const auto N = this->_cached_input->sizes[0];
        const auto H = this->_cached_input->sizes[1];
        const auto W = this->_cached_input->sizes[2];
        const auto C = this->_cached_input->sizes[3];
        const auto P = this->_intermediate->sizes[1];
        const auto Q = this->_intermediate->sizes[2];
        const auto K = this->num_filter;
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;

        int total_elements = (C * R * S) * K;
        int blockSize = 256;
        int gridSize = (total_elements + blockSize - 1) / blockSize;

        implicit_gemm_filter_backward_kernel<<<gridSize, blockSize>>>(
            this->_cached_input->storage.get(),
            this->_intermediate->grad->storage.get(),
            this->filters->grad->storage.get(),
            N,
            H,
            W,
            C,
            P,
            Q,
            K,
            R,
            S,
            this->padding,
            this->stride
        );
        cudaDeviceSynchronize();
    }

    // Input gradient GEMM kernel
    __global__ void implicit_gemm_input_backward_kernel(
        float* filters,      // Filters: (K, R, S, C)
        float* output_grad,  // dL/dY: (N*P*Q, K)
        float* input_grad,   // dL/dX: (N, H, W, C)
        int N,               // Batch size
        int H,
        int W,
        int C,  // Input spatial and channel dims
        int P,
        int Q,
        int K,  // Output spatial and filter dims
        int R,
        int S,  // Filter spatial dims
        int padding,
        int stride
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total_threads = gridDim.x * blockDim.x;
        int total_elements = N * H * W * C;

        for (int base_idx = idx; base_idx < total_elements;
             base_idx += total_threads) {
            // Decode input position
            size_t tmp = base_idx;
            int c = tmp % C;
            tmp /= C;
            int w = tmp % W;
            tmp /= W;
            int h = tmp % H;
            tmp /= H;
            int n = tmp;

            float accum = 0.0f;

            // Accumulate gradients over all filter positions that touch this
            // input
            for (int r = 0; r < R; ++r) {
                for (int s = 0; s < S; ++s) {
                    int p = (int)h - ((int)R - r - 1 + padding);
                    int q = (int)w - ((int)S - s - 1 + padding);

                    if (p >= 0 && p < (int)P && q >= 0 && q < (int)Q) {
                        for (int k = 0; k < K; ++k) {
                            int out_idx = (n * P * Q + p * Q + q) * K + k;
                            float grad_val = output_grad[out_idx];
                            float filter_val = get_filter_pixel(
                                filters, k, r, s, c, K, R, S, C
                            );

                            accum += grad_val * filter_val;
                        }
                    }
                }
            }

            input_grad[base_idx] = accum;
        }
    }

    auto Convolution::filterBackward() -> void
    {
        if (not this->_cached_input->enable_grad) {
            return;
        }

        const auto N = this->_cached_input->sizes[0];
        const auto H = this->_cached_input->sizes[1];
        const auto W = this->_cached_input->sizes[2];
        const auto C = this->_cached_input->sizes[3];
        const auto P = this->_intermediate->sizes[1];
        const auto Q = this->_intermediate->sizes[2];
        const auto K = this->num_filter;
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;

        int total_elements = N * H * W * C;
        int blockSize = 256;
        int gridSize = (total_elements + blockSize - 1) / blockSize;

        implicit_gemm_input_backward_kernel<<<gridSize, blockSize>>>(
            this->filters->storage.get(),
            this->_intermediate->grad->storage.get(),
            this->_cached_input->grad->storage.get(),
            N,
            H,
            W,
            C,
            P,
            Q,
            K,
            R,
            S,
            this->padding,
            this->stride
        );
        cudaDeviceSynchronize();
    }

    auto Convolution::implicitGEMMConvolutionBackward() -> void
    {
        // !IMPORTANT: stride = 1, padding = 1 -> PQ = HW
        // Forward pass:
        // C                   = A                  @ B
        // Y                   = X                  @ A
        // intermediate        = cached_input       @ filters
        // (NPQ, K)            = (NHW, RSC)         @ (RSC, K)
        // Backward pass
        // filters->grad       = cached_input.T     @ intermediate->grad
        // (RSC, K)            = (NHW, RSC).T         (NPQ, K)
        // (RSC, K)            = (RSC, NPQ)           (NPQ, K)
        // cached_input->grad  = intermediate->grad @ filters.T
        // (NPQ, RSC)          = (NPQ, K)             (RSC, K).T
        // (NPQ, RSC)          = (NPQ, K)             (K, RSC)

        this->inputBackward();
        this->filterBackward();
    }

}  // namespace frien