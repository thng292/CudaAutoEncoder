#include <cuda_runtime.h>

#include <array>
#include <cassert>

#include "convolution.hpp"

namespace frien {
    constexpr int TILE_W = 32;

    // CUDA kernel for ReLU activation
    __global__ void reluKernel(float* output, size_t numel)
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

        reluKernel<<<gridSize, blockSize>>>(output->storage.get(), numel);
    }

    // CUDA kernel for ReLU backward pass
    __global__ void reluBackwardKernel(
        float* intermediate,
        float* output_grad,
        float* intermediate_grad,
        size_t numel
    )
    {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < numel) {
            if (intermediate[idx] > 0.0f) {
                intermediate_grad[idx] = output_grad[idx];
            } else {
                intermediate_grad[idx] = 0;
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

        reluBackwardKernel<<<gridSize, blockSize>>>(
            this->_intermediate->storage.get(),
            output_grad->storage.get(),
            intermediate_grad->storage.get(),
            size
        );
    }

    // CUDA kernel for bias setting
    __global__ void setBiasKernel(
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

        setBiasKernel<<<gridSize, blockSize>>>(
            input->storage.get(),
            this->bias->storage.get(),
            numel,
            this->num_filter
        );
    }

    // CUDA kernel for bias backward pass
    __global__ void biasBackwardKernel(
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

        biasBackwardKernel<<<gridSize, blockSize>>>(
            this->_intermediate->grad->storage.get(),
            this->bias->grad->storage.get(),
            size,
            this->num_filter
        );
    }

    __device__ __forceinline__ int f(
        int p, int r, int R, int stride, int padding
    )
    {
        return p * stride + R - r - 1 - padding;
    }

    __device__ __forceinline__ int g(
        int q, int s, int S, int stride, int padding
    )
    {
        return q * stride + S - s - 1 - padding;
    }

    __device__ __forceinline__ float* tensor4DAt(
        float* image, int n, int h, int w, int c, int N, int H, int W, int C
    )
    {
        // assert(0 <= n and n < N);
        // assert(0 <= h and h < H);
        // assert(0 <= w and w < W);
        // assert(0 <= c and c < C);
        return &image[((n * H + h) * W + w) * C + c];
    }

    __device__ __forceinline__ float getPixel(
        float* image, int n, int h, int w, int c, int N, int H, int W, int C
    )
    {
        if (n < 0 || n >= N || h < 0 || h >= H || w < 0 || w >= W || c < 0 ||
            c >= C) {
            return 0.0f;
        }
        return *tensor4DAt(image, n, h, w, c, N, H, W, C);
    }

    // Forward pass GEMM kernel
    // Each thread computes one element of the output matrix
    __global__ void addImplicitGEMMConvolutionKernel(
        float* image,    // Input: (N, H, W, C)
        float* filters,  // Filters: (R, S, C, K)
        float* output,   // Output: (N, P, Q, K)
        int GEMM_M,
        int GEMM_N,
        int GEMM_K,
        int H,
        int W,
        int P,
        int Q,
        int R,
        int S,
        int N,
        int K,
        int C,
        int padding,
        int stride
    )
    {
        // Tiled matmul, each block is a tile, each thread calculate 1 elem
        const int gemm_m = blockIdx.y * blockDim.y + threadIdx.y;
        const int gemm_n = blockIdx.x * blockDim.x + threadIdx.x;
        __shared__ float s_A[TILE_W][TILE_W];
        __shared__ float s_B[TILE_W][TILE_W];
        float accum = 0.F;

        int n = gemm_m / (P * Q);
        int npq_residual = gemm_m % (P * Q);

        int p = npq_residual / Q;
        int q = npq_residual % Q;

        int k = gemm_n;

        for (int gemm_k_ = 0; gemm_k_ < GEMM_K; gemm_k_ += TILE_W) {
            // Copy tiles
            // Copy from A, A (GEMM_M, GEMM_K)
            {
                // s_A[ty][tx] = A[gemm_m][gemm_k_ + tx]
                int gemm_k = threadIdx.x + gemm_k_;
                int c = gemm_k / (R * S);
                int crs_residual = gemm_k % (R * S);

                int r = crs_residual / S;
                int s = crs_residual % S;

                int h = f(p, r, R, stride, padding);
                int w = g(q, s, S, stride, padding);

                s_A[threadIdx.y][threadIdx.x] =
                    getPixel(image, n, h, w, c, N, H, W, C);
            }
            {
                // s_B[ty][tx] = B[gemm_k_ + ty][gemm_n]
                int gemm_k = threadIdx.y + gemm_k_;

                int c = gemm_k / (R * S);
                int crs_residual = gemm_k % (R * S);
                int r = crs_residual / S;
                int s = crs_residual % S;

                s_B[threadIdx.y][threadIdx.x] =
                    getPixel(filters, k, r, s, c, K, R, S, C);
            }

            __syncthreads();
            for (int u = 0; u < TILE_W; u++) {
                accum += s_A[threadIdx.y][u] * s_B[u][threadIdx.x];
            }
            __syncthreads();
        }
        auto output_idx = gemm_m * GEMM_N + gemm_n;
        if (output_idx < GEMM_M * GEMM_N) {
            // assert(not isnan(output[output_idx]));
            float tmp = output[output_idx];
            float tmp2 = tmp + accum;
            output[output_idx] = tmp2;
            // if (isnan(tmp2)) {
            //     printf("tmp: %f, accum: %f\n", tmp, accum);
            // }
            // assert(not isnan(output[output_idx]));
        }
    }

    auto Convolution::addImplicitGEMMConvolution(
        Tensor batched_image, Tensor output
    ) -> void
    {
        const auto H = batched_image->sizes[1];
        const auto W = batched_image->sizes[2];
        const auto N = output->sizes[0];  // Batch size
        const auto P = output->sizes[1];  // Output height
        const auto Q = output->sizes[2];  // Output width
        const auto K = this->num_filter;  // num filter
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;
        const auto C = batched_image->sizes[3];  // Input channel

        uint32_t GEMM_M = N * P * Q;
        uint32_t GEMM_N = K;
        uint32_t GEMM_K = C * R * S;

        auto blockSize = dim3(TILE_W, TILE_W);
        auto gridSize = dim3(
            (GEMM_N - 1) / blockSize.x + 1, (GEMM_M - 1) / blockSize.y + 1
        );

        addImplicitGEMMConvolutionKernel<<<gridSize, blockSize>>>(
            batched_image->storage.get(),
            this->filters->storage.get(),
            output->storage.get(),
            GEMM_M,
            GEMM_N,
            GEMM_K,
            H,
            W,
            P,
            Q,
            R,
            S,
            N,
            K,
            C,
            this->padding,
            1
        );
    }

    __global__ void implicitGEMMFilterBackwardKernel(
        float* image,
        float* output_grad,
        float* filter_grad,
        int GEMM_M,
        int GEMM_N,
        int GEMM_K,
        int H,
        int W,
        int P,
        int Q,
        int R,
        int S,
        int N,
        int C,
        int K,
        int padding,
        int stride
    )
    {
        // Tiled matmul, each block is a tile, each thread calculate 1 elem
        const int gemm_m = blockIdx.y * blockDim.y + threadIdx.y;
        const int gemm_n = blockIdx.x * blockDim.x + threadIdx.x;
        __shared__ float s_A[TILE_W][TILE_W];
        __shared__ float s_B[TILE_W][TILE_W];
        float accum = 0.F;

        int c = gemm_m / (R * S);
        int crs_residual = gemm_m % (R * S);
        int r = crs_residual / S;
        int s = crs_residual % S;

        int k = gemm_n;

        for (int gemm_k_ = 0; gemm_k_ < GEMM_K; gemm_k_ += TILE_W) {
            // Copy tiles
            // Copy from A, A (GEMM_M, GEMM_K)
            {
                // s_A[ty][tx] = A[gemm_m][gemm_k_ + tx]
                int gemm_k = threadIdx.x + gemm_k_;

                int n = gemm_k / (P * Q);
                int npq_residual = gemm_k % (P * Q);
                int p = npq_residual / Q;
                int q = npq_residual % Q;

                int h = f(p, r, R, stride, padding);
                int w = g(q, s, S, stride, padding);

                s_A[threadIdx.y][threadIdx.x] =
                    getPixel(image, n, h, w, c, N, H, W, C);
            }
            {
                // s_B[ty][tx] = B[gemm_k_ + ty][gemm_n]
                int gemm_k = threadIdx.y + gemm_k_;

                int n = gemm_k / (P * Q);
                int npq_residual = gemm_k % (P * Q);
                int p = npq_residual / Q;
                int q = npq_residual % Q;

                s_B[threadIdx.y][threadIdx.x] =
                    getPixel(output_grad, n, p, q, k, N, P, Q, K);
            }

            __syncthreads();
            for (int u = 0; u < TILE_W; u++) {
                accum += s_A[threadIdx.y][u] * s_B[u][threadIdx.x];
            }
            __syncthreads();
        }
        auto output_idx = gemm_m * GEMM_N + gemm_n;
        if (output_idx < GEMM_M * GEMM_N) {
            // assert(not isnan(filter_grad[output_idx]));
            filter_grad[output_idx] += accum;
            // assert(not isnan(filter_grad[output_idx]));
        }
    }

    auto Convolution::filterBackward() -> void
    {
        const auto H = this->_cached_input->sizes[1];
        const auto W = this->_cached_input->sizes[2];
        const auto N = this->_intermediate->sizes[0];  // Batch size
        const auto P = this->_intermediate->sizes[1];  // Output height
        const auto Q = this->_intermediate->sizes[2];  // Output width
        const auto K = this->num_filter;               // num filter
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;
        const auto C = this->_cached_input->sizes[3];  // Input channel

        uint32_t GEMM_M = R * S * C;
        uint32_t GEMM_N = K;
        uint32_t GEMM_K = N * P * Q;

        auto blockSize = dim3(TILE_W, TILE_W);
        auto gridSize = dim3(
            (GEMM_N - 1) / blockSize.x + 1, (GEMM_M - 1) / blockSize.y + 1
        );

        implicitGEMMFilterBackwardKernel<<<gridSize, blockSize>>>(
            this->_cached_input->storage.get(),
            this->_intermediate->grad->storage.get(),
            this->filters->grad->storage.get(),
            GEMM_M,
            GEMM_N,
            GEMM_K,
            H,
            W,
            P,
            Q,
            R,
            S,
            N,
            C,
            K,
            this->padding,
            1
        );
    }

    // Input gradient GEMM kernel
    __global__ void implicitGEMMInputBackwardKernel(
        float* filters,
        float* output_grad,
        float* input_grad,
        int GEMM_M,
        int GEMM_N,
        int GEMM_K,
        int H,
        int W,
        int P,
        int Q,
        int K,
        int R,
        int S,
        int N,
        int C,
        int padding,
        int stride
    )
    {
        // Tiled matmul, each block is a tile, each thread calculate 1 elem
        const int gemm_m = blockIdx.y * blockDim.y + threadIdx.y;
        const int gemm_n = blockIdx.x * blockDim.x + threadIdx.x;
        __shared__ float s_A[TILE_W][TILE_W];
        __shared__ float s_B[TILE_W][TILE_W];
        float accum = 0.F;

        int n = gemm_m / (P * Q);
        int npq_residual = gemm_m % (P * Q);
        int p = npq_residual / Q;
        int q = npq_residual % Q;

        int c = gemm_n / (R * S);
        int crs_residual = gemm_n % (R * S);
        int r = crs_residual / S;
        int s = crs_residual % S;

        int h = f(p, r, R, stride, padding);
        int w = g(q, s, S, stride, padding);

        for (int gemm_k_ = 0; gemm_k_ < GEMM_K; gemm_k_ += TILE_W) {
            // Copy tiles
            // Copy from A, A (GEMM_M, GEMM_K)
            {
                // s_A[ty][tx] = A[gemm_m][gemm_k_ + tx]
                int gemm_k = threadIdx.x + gemm_k_;

                int k = gemm_k;

                s_A[threadIdx.y][threadIdx.x] =
                    getPixel(output_grad, n, p, q, k, N, P, Q, K);
            }
            {
                // s_B[ty][tx] = B[gemm_k_ + ty][gemm_n]
                int gemm_k = threadIdx.y + gemm_k_;

                int k = gemm_k;

                s_B[threadIdx.y][threadIdx.x] =
                    getPixel(filters, k, r, s, c, K, R, S, C);
            }

            __syncthreads();
            for (int u = 0; u < TILE_W; u++) {
                accum += s_A[threadIdx.y][u] * s_B[u][threadIdx.x];
            }
            __syncthreads();
        }
        auto output_idx = gemm_m * GEMM_N + gemm_n;
        if (output_idx < GEMM_M * GEMM_N and 0 <= h and h < H and 0 <= w and
            w < W) {
            // assert(not isnan(*tensor4DAt(input_grad, n, h, w, c, N, H, W,
            // C)));
            atomicAdd(tensor4DAt(input_grad, n, h, w, c, N, H, W, C), accum);
            // assert(not isnan(*tensor4DAt(input_grad, n, h, w, c, N, H, W,
            // C)));
        }
    }

    auto Convolution::inputBackward() -> void
    {
        if (not this->_cached_input->enable_grad) {
            return;
        }

        const auto H = this->_cached_input->sizes[1];
        const auto W = this->_cached_input->sizes[2];

        const auto N = this->_intermediate->sizes[0];
        const auto P = this->_intermediate->sizes[1];
        const auto Q = this->_intermediate->sizes[2];
        const auto K = this->_intermediate->sizes[3];

        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;
        const auto C = this->_cached_input->grad->sizes[3];

        uint32_t GEMM_M = N * P * Q;
        uint32_t GEMM_N = R * S * C;
        uint32_t GEMM_K = K;

        auto blockSize = dim3(TILE_W, TILE_W);
        auto gridSize = dim3(
            (GEMM_N - 1) / blockSize.x + 1, (GEMM_M - 1) / blockSize.y + 1
        );
        implicitGEMMInputBackwardKernel<<<gridSize, blockSize>>>(
            this->filters->storage.get(),
            // _intermediate->grad already has the ReLU mask applied by
            // reluBackward; _cached_output->grad would skip it
            this->_intermediate->grad->storage.get(),
            this->_cached_input->grad->storage.get(),
            GEMM_M,
            GEMM_N,
            GEMM_K,
            H,
            W,
            P,
            Q,
            K,
            R,
            S,
            N,
            C,
            this->padding,
            1
        );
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