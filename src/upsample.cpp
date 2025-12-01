#include "include/upsample.hpp"
#include "include/tensor.hpp"

namespace frien {

    auto UpSample2D::forward(Tensor input) -> Tensor
    {
        // Layout NHWC: [Batch, Height, Width, Channel]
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

        // Index = n*(H*W*C) + h*(W*C) + w*C + c
        size_t stride_n_in = H_in * W_in * C;
        size_t stride_h_in = W_in * C;
        size_t stride_w_in = C;

        size_t stride_n_out = H_out * W_out * C;
        size_t stride_h_out = W_out * C;
        size_t stride_w_out = C;

        for (size_t n = 0; n < N; ++n) {
            for (size_t h_out = 0; h_out < H_out; ++h_out) {
                for (size_t w_out = 0; w_out < W_out; ++w_out) {
                    
                    // Nearest Neighbor Mapping
                    size_t h_in = h_out / this->size.y;
                    size_t w_in = w_out / this->size.x;

                    size_t in_pixel_offset = n * stride_n_in + h_in * stride_h_in + w_in * stride_w_in;
                    size_t out_pixel_offset = n * stride_n_out + h_out * stride_h_out + w_out * stride_w_out;

                    for (size_t c = 0; c < C; ++c) {
                        out_data[out_pixel_offset + c] = in_data[in_pixel_offset + c];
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

        size_t stride_n_in = H_in * W_in * C;
        size_t stride_h_in = W_in * C;
        size_t stride_w_in = C;

        size_t stride_n_out = H_out * W_out * C;
        size_t stride_h_out = W_out * C;
        size_t stride_w_out = C;

        for (size_t n = 0; n < N; ++n) {
            for (size_t h_out = 0; h_out < H_out; ++h_out) {
                for (size_t w_out = 0; w_out < W_out; ++w_out) {
                    
                    size_t h_in = h_out / this->size.y;
                    size_t w_in = w_out / this->size.x;

                    size_t in_pixel_offset = n * stride_n_in + h_in * stride_h_in + w_in * stride_w_in;
                    size_t out_pixel_offset = n * stride_n_out + h_out * stride_h_out + w_out * stride_w_out;

                    for (size_t c = 0; c < C; ++c) {
                        grad_in_data[in_pixel_offset + c] += grad_out_data[out_pixel_offset + c];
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

}