#include <cuda_runtime.h>

#include <cfloat>

#include "max_pool.hpp"

namespace frien {

    constexpr int BLOCK_SIZE = 256;

    __device__ inline void get_nhwc_indices(
        int idx,
        int C,
        int W_out,
        int H_out,
        int& n,
        int& h_out,
        int& w_out,
        int& c
    )
    {
        c = idx % C;
        int tmp = idx / C;
        w_out = tmp % W_out;
        tmp = tmp / W_out;
        h_out = tmp % H_out;
        n = tmp / H_out;
    }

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
            int n, h_out, w_out, c;
            get_nhwc_indices(idx, C, W_out, H_out, n, h_out, w_out, c);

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
            int n, h_out, w_out, c;
            get_nhwc_indices(idx, C, W_out, H_out, n, h_out, w_out, c);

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

    // Host Launcher Functions

    void launch_max_pool_forward(
        const float* input,
        float* output,
        int N,
        int H_in,
        int W_in,
        int C,
        int H_out,
        int W_out,
        int kernel_h,
        int kernel_w,
        int stride,
        cudaStream_t stream = 0
    )
    {
        int total_elements = N * H_out * W_out * C;
        int blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

        max_pool_forward_kernel_nhwc<<<blocks, BLOCK_SIZE, 0, stream>>>(
            input,
            output,
            N,
            H_in,
            W_in,
            C,
            H_out,
            W_out,
            kernel_h,
            kernel_w,
            stride
        );
        cudaDeviceSynchronize();
    }

    void launch_max_pool_backward(
        const float* input,
        const float* grad_output,
        float* grad_input,
        int N,
        int H_in,
        int W_in,
        int C,
        int H_out,
        int W_out,
        int kernel_h,
        int kernel_w,
        int stride,
        cudaStream_t stream = 0
    )
    {
        int total_elements = N * H_out * W_out * C;
        int blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

        max_pool_backward_kernel_nhwc<<<blocks, BLOCK_SIZE, 0, stream>>>(
            input,
            grad_output,
            grad_input,
            N,
            H_in,
            W_in,
            C,
            H_out,
            W_out,
            kernel_h,
            kernel_w,
            stride
        );
        cudaDeviceSynchronize();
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

        launch_max_pool_forward(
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

        launch_max_pool_backward(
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
    }

}  // namespace frien
