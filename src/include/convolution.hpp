#pragma once
#include <cstddef>
#include <vector>

#include "module.hpp"
#include "tensor.hpp"
#include "utils.hpp"

namespace frien {
    class Convolution : public Module {
        // Use direct convolution
        // https://arxiv.org/pdf/1809.10170
        // Too complex :(. Fallback to matmul instead:
        // https://www.baeldung.com/cs/convolution-matrix-multiplication
        size_t num_filter;
        Vec2 filter_size;
        size_t padding;  // Zero padding
                         // https://stackoverflow.com/a/45013181/31748896
        bool activation;

        Tensor filters = nullptr;
        Tensor bias = nullptr;

       public:
        Convolution(
            size_t num_filter,
            Vec2 filter_size,
            size_t padding = 1,
            bool activation = true
        )
            : num_filter(num_filter),
              filter_size(filter_size),
              padding(padding),
              activation(activation)
        {
            this->bias = makeTensor({num_filter}, false);
            this->bias->toDevice(Device::CUDA);
            this->bias->enable_grad = true;
            this->bias->grad = makeTensor(this->bias->getSize());
            this->bias->grad->toDevice(Device::CUDA);
        }

        auto forward(Tensor input) -> Tensor override;
        auto backward() -> void override;
        auto zeroGrad() -> void override;

        auto getPrarams() const -> std::vector<Tensor> override
        {
            return {this->filters, this->bias};
        }

        auto save(std::ofstream& file) const -> size_t override;
        auto load(std::ifstream& file) -> void override;

       private:
        Tensor _intermediate = nullptr;
        Tensor _cached_input = nullptr;
        Tensor _cached_output = nullptr;

        auto addImplicitGEMMConvolution(Tensor batched_images, Tensor output)
            -> void;
        auto implicitGEMMConvolutionBackward() -> void;
        auto inputBackward() -> void;
        auto filterBackward() -> void;
        auto setBias(Tensor input) -> void;
        auto biasBackward() -> void;

        auto relu(Tensor input, Tensor output) -> void;
        auto reluBackward() -> void;
    };

};  // namespace frien
