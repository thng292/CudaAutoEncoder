#include <cuda_runtime.h>
#include <cstdio>

namespace frien {

    // KERNEL: Forward (NHWC Layout)
    __global__ void upsample_forward_kernel_nhwc(
        const float* __restrict__ input,
        float* __restrict__ output,
        int N,
        int H_in,
        int W_in,
        int C,
        int H_out,
        int W_out,
        int scale_y,
        int scale_x
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total_elements = N * H_out * W_out * C;

        if (idx < total_elements) {
            // idx = ((n * H_out + h_out) * W_out + w_out) * C + c
            int c = idx % C;
            int tmp = idx / C;
            int w_out = tmp % W_out;
            tmp = tmp / W_out;
            int h_out = tmp % H_out;
            int n = tmp / H_out;

            int h_in = h_out / scale_y;
            int w_in = w_out / scale_x;

            // in_idx = ((n * H_in + h_in) * W_in + w_in) * C + c
            int in_idx = ((n * H_in + h_in) * W_in + w_in) * C + c;

            output[idx] = input[in_idx];
        }
    }

    // KERNEL: Backward (NHWC Layout)
    __global__ void upsample_backward_kernel_nhwc(
        const float* __restrict__ grad_output,
        float* __restrict__ grad_input,
        int N,
        int H_in,
        int W_in,
        int C,
        int H_out,
        int W_out,
        int scale_y,
        int scale_x
    )
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total_elements = N * H_in * W_in * C;

        if (idx < total_elements) {

            int c = idx % C;
            int tmp = idx / C;
            int w_in = tmp % W_in;
            tmp = tmp / W_in;
            int h_in = tmp % H_in;
            int n = tmp / H_in;

            float sum = 0.0f;

            int h_start = h_in * scale_y;
            int w_start = w_in * scale_x;

            for (int y = 0; y < scale_y; ++y) {
                for (int x = 0; x < scale_x; ++x) {
                    int h_out = h_start + y;
                    int w_out = w_start + x;

                    if (h_out < H_out && w_out < W_out) {
                        int out_idx =
                            ((n * H_out + h_out) * W_out + w_out) * C + c;
                        sum += grad_output[out_idx];
                    }
                }
            }

            grad_input[idx] = sum;
        }
    }

    // WRAPPER FUNCTIONS

    void launch_upsample_forward(
        const float* input,
        float* output,
        int N,
        int H_in,
        int W_in,
        int C,
        int H_out,
        int W_out,
        int scale_y,
        int scale_x
    )
    {
        int total_threads = N * H_out * W_out * C;
        int blockSize = 256;
        int gridSize = (total_threads + blockSize - 1) / blockSize;

        upsample_forward_kernel_nhwc<<<gridSize, blockSize>>>(
            input, output, N, H_in, W_in, C, H_out, W_out, scale_y, scale_x
        );

    }

    void launch_upsample_backward(
        const float* grad_output,
        float* grad_input,
        int N,
        int H_in,
        int W_in,
        int C,
        int H_out,
        int W_out,
        int scale_y,
        int scale_x
    )
    {
        int total_threads = N * H_in * W_in * C;
        int blockSize = 256;
        int gridSize = (total_threads + blockSize - 1) / blockSize;

        upsample_backward_kernel_nhwc<<<gridSize, blockSize>>>(
            grad_output, grad_input, N, H_in, W_in, C, H_out, W_out, scale_y, scale_x
        );
    }

}  // namespace frien