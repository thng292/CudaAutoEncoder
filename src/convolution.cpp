#include "convolution.hpp"

namespace frien {

    auto Convolution::zeroGrad() -> void
    {
        if (this->filters) {
            this->filters->zeroGrad();
        }
        if (this->bias) {
            this->bias->zeroGrad();
        }
        if (this->_cached_output) {
            this->_cached_output->zeroGrad();
        }
    }

    auto Convolution::save(std::ofstream& file) const -> size_t
    {
        return this->filters->save(file) + this->bias->save(file);
    }

    auto Convolution::load(std::ifstream& file) -> void
    {
        this->filters->load(file);
        this->bias->load(file);
    }

    auto Convolution::forward(Tensor input) -> Tensor
    {
        // Input (32, 32, 3) -> Conv2D(256 filters, 3x3 kernel) -> (32, 32, 256)
        // The input tensor will have size of (32, 32, 32, 3) (B, H, W, C)
        // Convolution: The usual stuff in class, but now, the 3 channel will be
        // combined into 1
        // Meaning: using + on 3 channel
        // !IMPORTANT: It is not the usual stuff! Shite
        // The channel will be determined by the number of filters.
        // !IMPORTANT: Input will be 0 padded (Yay)
        // So Input: (16,16,256) -> Conv2D(128 filters, 3x3 kernel) ->
        // (16,16,128)
        // That mean: (take the (16,16,256) and 128 filters case)
        // - Filter size: 3x3x256 (f*** this is huge), still fit in constant mem
        //   (3x3x256x4 = 9KB, constant mem is 64KB, strat = copy in and out)
        // - Each channel to through all the filters: 16x16 convolution 128
        //   filter produce a 16x16x128 tensor
        // - The result of each channel get summed together, produce the final
        //   16x16x128 output tensor
        // Filter will be stored like this (256 3x3 filters):
        // - [0][0][0][0][0][0][0][0][0][1][1][1]...[255][255][255]
        // => Already in the expected format of matmul convolution
        // Afther more digging:
        // https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html
        // We do implicit-GEMM now

        // BxHxWxC => replace Channel

        assert(input->ndim == 4);
        this->_cached_input = input;
        auto input_size = input->getSize();
        auto output_size = std::array<size_t, 4>{};

        if (!this->filters) {
            this->filters = make_tensor(
                {this->num_filter,
                 this->filter_size.height,
                 this->filter_size.width,
                 input_size[3]},
                true
            );
            this->filters->toDevice(Device::CUDA);
        }

        std::ranges::copy(input_size.subspan(0, 3), output_size.begin());
        output_size[1] = input_size[1] - this->filter_size.height / 2 * 2 +
                         this->padding * 2;
        output_size[2] =
            input_size[2] - this->filter_size.width / 2 * 2 + this->padding * 2;
        output_size[3] = this->num_filter;

        if (this->_intermediate &&
            equalRange(output_size, this->_intermediate->getSize())) {
            // DO NOTHING, set Bias will take care of this
            // this->_intermediate->zero();
        } else {
            // enable_grad = false => skip random filling
            this->_intermediate = make_tensor(output_size, false);
            this->_intermediate->toDevice(Device::CUDA);
            // Has to set grad manually as enable grad is false
            if (!this->_intermediate->grad) {
                this->_intermediate->enable_grad = true;
                this->_intermediate->grad = make_tensor(output_size, false);
                this->_intermediate->grad->toDevice(Device::CUDA);
            }
        }

        this->setBias(this->_intermediate);
        this->addImplicitGEMMConvolution(
            input, this->_intermediate
        );  // Write to _intermediate

        if (this->activation) {
            if (not this->_cached_output) {
                this->_cached_output =
                    make_tensor(this->_intermediate->getSize());
                this->_cached_output->toDevice(Device::CUDA);
                if (this->_cached_output->enable_grad == false) {
                    this->_cached_output->enable_grad = true;
                    this->_cached_output->grad =
                        make_tensor(this->_cached_output->getSize());
                    this->_cached_output->grad->toDevice(Device::CUDA);
                }
            }
            this->relu(this->_intermediate, this->_cached_output);
        } else {
            this->_cached_output = this->_intermediate;
        }
        return this->_cached_output;
    }

    auto Convolution::backward() -> void
    {
        if (this->activation) {
            this->reluBackward();
        }
        this->biasBackward();
        this->implicitGEMMConvolutionBackward();
    }

}  // namespace frien