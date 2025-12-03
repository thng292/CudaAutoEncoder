#include "include/max_pool.hpp"
#include <limits>
#include <vector>

namespace frien {

auto MaxPool2D::forward(Tensor input) -> Tensor {
    this->input_cache = input;
    auto input_sizes = input->getSize();
    // NHWC layout
    size_t N = input_sizes[0];
    size_t H = input_sizes[1];
    size_t W = input_sizes[2];
    size_t C = input_sizes[3];

    // Basic validity assertions for parameters
    assert(this->size.y >= 1 && this->size.x >= 1);
    assert(this->stride >= 1);
    // Valid pooling (no padding): windows must fit
    assert(H >= this->size.y && W >= this->size.x);
    size_t H_out = (H - this->size.y) / this->stride + 1;
    size_t W_out = (W - this->size.x) / this->stride + 1;
    // Ensure output dims are positive
    assert(H_out >= 1 && W_out >= 1);

    std::vector<size_t> output_sizes = {N, H_out, W_out, C};
    Tensor output = make_tensor(output_sizes, false);
    
    auto input_data = input->getStorage();
    auto output_data = output->getStorage();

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
                            
                            // NHWC index: n * H * W * C + h * W * C + w * C + c
                            size_t input_idx = n * H * W * C + cur_h * W * C + cur_w * C + c;
                            float val = input_data[input_idx];
                            // Tie-breaking: keep first max (stable)
                            if (val > max_val) {
                                max_val = val;
                            }
                        }
                    }
                    
                    size_t output_idx = n * H_out * W_out * C + h * W_out * C + w * C + c;
                    output_data[output_idx] = max_val;
                }
            }
        }
    }

    return output;
}

auto MaxPool2D::backward(Tensor grad_output) -> Tensor {
    if (!this->input_cache) {
        return nullptr;
    }
    
    auto input = this->input_cache;
    auto input_sizes = input->getSize();
    // NHWC layout - (Batch, Height, Width, Channel)
    size_t N = input_sizes[0];
    size_t H = input_sizes[1];
    size_t W = input_sizes[2];
    size_t C = input_sizes[3];

    auto grad_output_sizes = grad_output->getSize();
    size_t H_out = grad_output_sizes[1];
    size_t W_out = grad_output_sizes[2];

    std::vector<size_t> grad_sizes = {input_sizes.begin(), input_sizes.end()};
    Tensor grad_input = make_tensor(grad_sizes, false);
    // make_tensor initializes to 0

    auto input_data = input->getStorage();
    auto grad_output_data = grad_output->getStorage();
    auto grad_input_data = grad_input->getStorage();

    for (size_t n = 0; n < N; ++n) {
        for (size_t h = 0; h < H_out; ++h) {
            for (size_t w = 0; w < W_out; ++w) {
                for (size_t c = 0; c < C; ++c) {
                    
                    size_t start_h = h * this->stride;
                    size_t start_w = w * this->stride;

                    float max_val = -std::numeric_limits<float>::infinity();
                    size_t max_idx = 0;
                    bool found = false;

                    for (size_t i = 0; i < this->size.y; ++i) {
                        for (size_t j = 0; j < this->size.x; ++j) {
                            size_t cur_h = start_h + i;
                            size_t cur_w = start_w + j;
                            
                            size_t input_idx = n * H * W * C + cur_h * W * C + cur_w * C + c;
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
                        size_t output_idx = n * H_out * W_out * C + h * W_out * C + w * C + c;
                        grad_input_data[max_idx] += grad_output_data[output_idx];
                    }
                }
            }
        }
    }
    
    return grad_input;
}

auto MaxPool2D::zeroGrad() -> void {
    // No parameters to zero grad
}

auto MaxPool2D::getPrarams() -> std::vector<Tensor> {
    return {};
}

auto MaxPool2D::save(std::ofstream& file) const -> size_t {
    (void)file;
    return 0;
}

auto MaxPool2D::load(std::ifstream& file) -> void {
    (void)file;
    // No parameters to load
}

} // namespace frien

