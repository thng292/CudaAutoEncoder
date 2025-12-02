#include "upsample.hpp"
#include "tensor.hpp"
#include "utils.hpp"


#include <cassert>
#include <cstdio>
#include <string>
#include <vector>


namespace frien {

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
    );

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
    );


    auto UpSample2D::forward(Tensor input) -> Tensor
    {
        if (input->ndim != 4) {
            fprintf(stderr, "[Error] UpSample2D: Input must be 4D (NHWC), got %zuD\n", input->ndim);
            assert(input->ndim == 4);
        }

        auto in_shape = input->getSize();
        int N = static_cast<int>(in_shape[0]);
        int H_in = static_cast<int>(in_shape[1]);
        int W_in = static_cast<int>(in_shape[2]);
        int C = static_cast<int>(in_shape[3]);

        int H_out = H_in * static_cast<int>(this->size.y);
        int W_out = W_in * static_cast<int>(this->size.x);

    
        auto output = Tensor_::make(
            {static_cast<size_t>(N),
             static_cast<size_t>(H_out),
             static_cast<size_t>(W_out),
             static_cast<size_t>(C)},
            input->enable_grad
        );

       
        launch_upsample_forward(
            input->storage.get(),
            output->storage.get(),
            N, H_in, W_in, C,
            H_out, W_out,
            static_cast<int>(this->size.y),
            static_cast<int>(this->size.x)
        );

        return output;
    }

    auto UpSample2D::backward(Tensor grad_output) -> Tensor
    {
        auto out_shape = grad_output->getSize();
        int N = static_cast<int>(out_shape[0]);
        int H_out = static_cast<int>(out_shape[1]);
        int W_out = static_cast<int>(out_shape[2]);
        int C = static_cast<int>(out_shape[3]);

        int H_in = H_out / static_cast<int>(this->size.y);
        int W_in = W_out / static_cast<int>(this->size.x);

        auto grad_input = Tensor_::make(
            {static_cast<size_t>(N),
             static_cast<size_t>(H_in),
             static_cast<size_t>(W_in),
             static_cast<size_t>(C)},
            false
        );
        
        grad_input->zero(); 

        launch_upsample_backward(
            grad_output->storage.get(),
            grad_input->storage.get(),
            N, H_in, W_in, C,
            H_out, W_out,
            static_cast<int>(this->size.y),
            static_cast<int>(this->size.x)
        );

        return grad_input;
    }


    auto UpSample2D::zeroGrad() -> void {}

    auto UpSample2D::getPrarams() -> std::vector<Tensor>
    {
        return {};
    }

    auto UpSample2D::save(std::ofstream& file) const -> size_t
    {
        return 0;
    }

    void UpSample2D::load(std::ifstream& file) {}

}  // namespace frien