#include <omp.h>

#include <cassert>
#include <limits>
#include <vector>

#include "max_pool.hpp"

namespace frien {

    auto MaxPool2D::maxPoolForward(Tensor input, Tensor output) -> void
    {
        auto input_sizes = input->getSize();
        // NHWC layout
        size_t N = input_sizes[0];
        size_t H = input_sizes[1];
        size_t W = input_sizes[2];
        size_t C = input_sizes[3];

        auto output_sizes = output->getSize();
        size_t H_out = output_sizes[1];
        size_t W_out = output_sizes[2];

        auto input_data = input->getStorage();
        auto output_data = output->getStorage();

#pragma omp parallel for collapse(2)
        for (size_t n = 0; n < N; ++n) {
            for (size_t h = 0; h < H_out; ++h) {
                for (size_t w = 0; w < W_out; ++w) {
                    for (size_t c = 0; c < C; ++c) {
                        float max_val = -std::numeric_limits<float>::infinity();

                        size_t start_h = h * this->stride;
                        size_t start_w = w * this->stride;

                        for (size_t i = 0; i < this->size.y; ++i) {
                            for (size_t j = 0; j < this->size.x; ++j) {
                                size_t cur_h = start_h + i;
                                size_t cur_w = start_w + j;

                                // NHWC index: n * H * W * C + h * W * C + w * C
                                // + c
                                size_t input_idx = n * H * W * C +
                                                   cur_h * W * C + cur_w * C +
                                                   c;
                                float val = input_data[input_idx];
                                // Tie-breaking: keep first max (stable)
                                if (val > max_val) {
                                    max_val = val;
                                }
                            }
                        }

                        size_t output_idx =
                            n * H_out * W_out * C + h * W_out * C + w * C + c;
                        output_data[output_idx] = max_val;
                    }
                }
            }
        }
    }

    auto MaxPool2D::maxPoolBackward(Tensor grad_output, Tensor grad_input)
        -> void
    {
        auto input = this->_cached_input;
        auto input_sizes = input->getSize();
        // NHWC layout - (Batch, Height, Width, Channel)
        size_t N = input_sizes[0];
        size_t H = input_sizes[1];
        size_t W = input_sizes[2];
        size_t C = input_sizes[3];

        auto grad_output_sizes = grad_output->getSize();
        size_t H_out = grad_output_sizes[1];
        size_t W_out = grad_output_sizes[2];

        auto input_data = input->getStorage();
        auto grad_output_data = grad_output->getStorage();
        auto grad_input_data = grad_input->getStorage();

        // Parallelize over N and C to avoid race conditions on grad_input
        // accumulation (Different (n, c) slices touch disjoint memory in
        // grad_input)

#pragma omp parallel for collapse(2)
        for (size_t n = 0; n < N; ++n) {
            for (size_t c = 0; c < C; ++c) {
                for (size_t h = 0; h < H_out; ++h) {
                    for (size_t w = 0; w < W_out; ++w) {
                        size_t start_h = h * this->stride;
                        size_t start_w = w * this->stride;

                        float max_val = -std::numeric_limits<float>::infinity();
                        size_t max_idx = 0;
                        bool found = false;

                        for (size_t i = 0; i < this->size.y; ++i) {
                            for (size_t j = 0; j < this->size.x; ++j) {
                                size_t cur_h = start_h + i;
                                size_t cur_w = start_w + j;

                                size_t input_idx = n * H * W * C +
                                                   cur_h * W * C + cur_w * C +
                                                   c;
                                float val = input_data[input_idx];
                                // Tie-breaking: keep first max (stable)
                                if (val > max_val) {
                                    max_val = val;
                                    max_idx = input_idx;
                                    found = true;
                                }
                            }
                        }

                        if (found) {
                            size_t output_idx = n * H_out * W_out * C +
                                                h * W_out * C + w * C + c;
                            grad_input_data[max_idx] +=
                                grad_output_data[output_idx];
                        }
                    }
                }
            }
        }
    }

}  // namespace frien
