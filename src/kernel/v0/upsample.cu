#include <omp.h>

#include <cassert>
#include <vector>

#include "upsample.hpp"

namespace frien {

    // idx = ((n * H + h) * W + w) * C + c
    inline size_t get_nhwc_idx(int n, int h, int w, int c, int H, int W, int C)
    {
        return ((size_t)n * H * W * C) + ((size_t)h * W * C) + ((size_t)w * C) +
               c;
    }

    // WRAPPER

    auto UpSample2D::upsampleForward(Tensor input, Tensor output) -> void
    {
        float* in_data = input->storage.get();
        float* out_data = output->storage.get();

        auto in_size = input->getSize();
        int N = (int)in_size[0];
        int H_in = (int)in_size[1];
        int W_in = (int)in_size[2];
        int C = (int)in_size[3];

        auto out_size = output->getSize();
        int H_out = (int)out_size[1];
        int W_out = (int)out_size[2];

        int scale_y = (int)this->size.y;
        int scale_x = (int)this->size.x;

#pragma omp parallel for collapse(2)
        for (int n = 0; n < N; ++n) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    int h_in = h_out / scale_y;
                    int w_in = w_out / scale_x;

                    size_t out_base_idx =
                        get_nhwc_idx(n, h_out, w_out, 0, H_out, W_out, C);
                    size_t in_base_idx =
                        get_nhwc_idx(n, h_in, w_in, 0, H_in, W_in, C);

                    for (int c = 0; c < C; ++c) {
                        out_data[out_base_idx + c] = in_data[in_base_idx + c];
                    }
                }
            }
        }
    }

    auto UpSample2D::upsampleBackward(Tensor grad_output, Tensor grad_input)
        -> void
    {
        float* grad_out_data = grad_output->storage.get();
        float* grad_in_data = grad_input->storage.get();

        auto out_size = grad_output->getSize();
        int N = (int)out_size[0];
        int H_out = (int)out_size[1];
        int W_out = (int)out_size[2];
        int C = (int)out_size[3];

        auto in_size = grad_input->getSize();
        int H_in = (int)in_size[1];
        int W_in = (int)in_size[2];

        int scale_y = (int)this->size.y;
        int scale_x = (int)this->size.x;

#pragma omp parallel for collapse(2)
        for (int n = 0; n < N; ++n) {
            for (int h_in = 0; h_in < H_in; ++h_in) {
                for (int w_in = 0; w_in < W_in; ++w_in) {
                    size_t in_base_idx =
                        get_nhwc_idx(n, h_in, w_in, 0, H_in, W_in, C);

                    int h_start = h_in * scale_y;
                    int w_start = w_in * scale_x;

                    for (int c = 0; c < C; ++c) {
                        float sum = 0.0f;

                        for (int y = 0; y < scale_y; ++y) {
                            for (int x = 0; x < scale_x; ++x) {
                                int h_out = h_start + y;
                                int w_out = w_start + x;

                                if (h_out < H_out && w_out < W_out) {
                                    size_t out_idx = get_nhwc_idx(
                                        n, h_out, w_out, c, H_out, W_out, C
                                    );
                                    sum += grad_out_data[out_idx];
                                }
                            }
                        }

                        grad_in_data[in_base_idx + c] = sum;
                    }
                }
            }
        }
    }

}  // namespace frien