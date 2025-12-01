#include "upsample.hpp"
#include "tensor.hpp"
#include "utils.hpp" 

namespace frien {

    // idx = n*(H*W*C) + h*(W*C) + w*C + c
    inline size_t get_nhwc_idx(size_t n, size_t h, size_t w, size_t c, 
                               size_t H, size_t W, size_t C) {
        return ((n * H + h) * W + w) * C + c;
    }

    auto UpSample2D::forward(Tensor input) -> Tensor
    {
        auto in_shape = input->getSize();
        size_t N = in_shape[0];
        size_t H_in = in_shape[1];
        size_t W_in = in_shape[2];
        size_t C = in_shape[3];

        size_t H_out = H_in * this->size.y;
        size_t W_out = W_in * this->size.x;
        
        auto output = Tensor_::make({N, H_out, W_out, C}, input->enable_grad);

        float* in_data = input->storage.get();
        float* out_data = output->storage.get();

        for (size_t n = 0; n < N; ++n) {
            for (size_t h_out = 0; h_out < H_out; ++h_out) {
                for (size_t w_out = 0; w_out < W_out; ++w_out) {

                    size_t h_in = h_out / this->size.y;
                    size_t w_in = w_out / this->size.x;

                    size_t out_pixel_base = get_nhwc_idx(n, h_out, w_out, 0, H_out, W_out, C);
                    size_t in_pixel_base = get_nhwc_idx(n, h_in, w_in, 0, H_in, W_in, C);

                    for (size_t c = 0; c < C; ++c) {
                        out_data[out_pixel_base + c] = in_data[in_pixel_base + c];
                    }
                }
            }
        }

        return output;
    }

    auto UpSample2D::backward(Tensor grad_output) -> Tensor
    {
        auto out_shape = grad_output->getSize();
        size_t N = out_shape[0];
        size_t H_out = out_shape[1];
        size_t W_out = out_shape[2];
        size_t C = out_shape[3];

        size_t H_in = H_out / this->size.y;
        size_t W_in = W_out / this->size.x;

        auto grad_input = Tensor_::make({N, H_in, W_in, C}, false);
        grad_input->zero();

        float* grad_out_data = grad_output->storage.get();
        float* grad_in_data = grad_input->storage.get();

        for (size_t n = 0; n < N; ++n) {
            for (size_t h_out = 0; h_out < H_out; ++h_out) {
                for (size_t w_out = 0; w_out < W_out; ++w_out) {

                    size_t h_in = h_out / this->size.y;
                    size_t w_in = w_out / this->size.x;

                    size_t out_pixel_base = get_nhwc_idx(n, h_out, w_out, 0, H_out, W_out, C);
                    size_t in_pixel_base = get_nhwc_idx(n, h_in, w_in, 0, H_in, W_in, C);

                    for (size_t c = 0; c < C; ++c) {
                        // grad_in += grad_out
                        grad_in_data[in_pixel_base + c] += grad_out_data[out_pixel_base + c];
                    }
                }
            }
        }

        return grad_input;
    }

    auto UpSample2D::zeroGrad() -> void {}
    
    auto UpSample2D::getPrarams() -> std::vector<Tensor> { return {}; }
    
    auto UpSample2D::save(std::ofstream& file) const -> size_t { return 0; }
    
    void UpSample2D::load(std::ifstream& file) {}

} // namespace frien