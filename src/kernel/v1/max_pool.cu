#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>

#include "max_pool.hpp"

namespace frien {

    // CUDA KERNELS

    // Kernel Forward (NHWC)
    __global__ void max_pool_forward_kernel_nhwc(
        const float* __restrict__ input,
        float* __restrict__ output,
        int N,
        int H_in,
        int W_in,
        int C,
        int H_out,
        int W_out,
        int kernel_h,
        int kernel_w,
        int stride
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total_elements = N * H_out * W_out * C;

        if (idx < total_elements) {
            int c = idx % C;
            int tmp = idx / C;
            int w_out = tmp % W_out;
            tmp = tmp / W_out;
            int h_out = tmp % H_out;
            int n = tmp / H_out;

            int h_start = h_out * stride;
            int w_start = w_out * stride;

            float max_val = -FLT_MAX;

            for (int i = 0; i < kernel_h; ++i) {
                for (int j = 0; j < kernel_w; ++j) {
                    int cur_h = h_start + i;
                    int cur_w = w_start + j;

                    if (cur_h < H_in && cur_w < W_in) {
                        int in_idx =
                            ((n * H_in + cur_h) * W_in + cur_w) * C + c;
                        float val = input[in_idx];
                        if (val > max_val) {
                            max_val = val;
                        }
                    }
                }
            }
            output[idx] = max_val;
        }
    }

    // Kernel Backward (NHWC)
    __global__ void max_pool_backward_kernel_nhwc(
        const float* __restrict__ input,
        const float* __restrict__ grad_output,
        float* __restrict__ grad_input,
        int N,
        int H_in,
        int W_in,
        int C,
        int H_out,
        int W_out,
        int kernel_h,
        int kernel_w,
        int stride
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total_elements = N * H_out * W_out * C;

        if (idx < total_elements) {
            int c = idx % C;
            int tmp = idx / C;
            int w_out = tmp % W_out;
            tmp = tmp / W_out;
            int h_out = tmp % H_out;
            int n = tmp / H_out;

            int h_start = h_out * stride;
            int w_start = w_out * stride;

            float max_val = -FLT_MAX;
            int max_idx = -1;

            // Re-find the max index
            for (int i = 0; i < kernel_h; ++i) {
                for (int j = 0; j < kernel_w; ++j) {
                    int cur_h = h_start + i;
                    int cur_w = w_start + j;

                    if (cur_h < H_in && cur_w < W_in) {
                        int in_idx =
                            ((n * H_in + cur_h) * W_in + cur_w) * C + c;
                        float val = input[in_idx];
                        if (val > max_val) {
                            max_val = val;
                            max_idx = in_idx;
                        }
                    }
                }
            }

            if (max_idx != -1) {
                atomicAdd(&grad_input[max_idx], grad_output[idx]);
            }
        }
    }

    // WRAPPERS

    auto MaxPool2D::maxPoolForward(Tensor input, Tensor output) -> void
    {
        float* d_in = input->storage.get();
        float* d_out = output->storage.get();

        auto in_size = input->getSize();
        int N = (int)in_size[0];
        int H_in = (int)in_size[1];
        int W_in = (int)in_size[2];
        int C = (int)in_size[3];

        auto out_size = output->getSize();
        int H_out = (int)out_size[1];
        int W_out = (int)out_size[2];

        int total_threads = N * H_out * W_out * C;
        int blockSize = 256;
        int gridSize = (total_threads + blockSize - 1) / blockSize;

        max_pool_forward_kernel_nhwc<<<gridSize, blockSize>>>(
            d_in,
            d_out,
            N,
            H_in,
            W_in,
            C,
            H_out,
            W_out,
            (int)this->size.y,
            (int)this->size.x,
            (int)this->stride
        );

        // cudaDeviceSynchronize();
    }

    auto MaxPool2D::maxPoolBackward(Tensor grad_output, Tensor grad_input)
        -> void
    {
        float* d_in = this->_cached_input->storage.get();
        float* d_grad_out = grad_output->storage.get();
        float* d_grad_in = grad_input->storage.get();

        auto in_size = this->_cached_input->getSize();
        int N = (int)in_size[0];
        int H_in = (int)in_size[1];
        int W_in = (int)in_size[2];
        int C = (int)in_size[3];

        auto out_size = grad_output->getSize();
        int H_out = (int)out_size[1];
        int W_out = (int)out_size[2];

        int total_threads = N * H_out * W_out * C;
        int blockSize = 256;
        int gridSize = (total_threads + blockSize - 1) / blockSize;

        max_pool_backward_kernel_nhwc<<<gridSize, blockSize>>>(
            d_in,
            d_grad_out,
            d_grad_in,
            N,
            H_in,
            W_in,
            C,
            H_out,
            W_out,
            (int)this->size.y,
            (int)this->size.x,
            (int)this->stride
        );

        // cudaDeviceSynchronize();
    }

}  // namespace frien
