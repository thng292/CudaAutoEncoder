#pragma once
#include <cstddef>

#include "module.hpp"
#include "tensor.hpp"
#include "utils.hpp"

namespace frien {

    class PrepareImageForMatMulConvolution : public Module {
       public:
        PrepareImageForMatMulConvolution();
        auto forward(Tensor input) -> Tensor override;
        auto backward(Tensor input) -> Tensor override;
    };

    class Convolution : public Module {
        // Use matmul to calculate Convolution
        // https://lovellbrian.github.io/2023/10/23/Convolution.html
        size_t num_filter;
        Vec2 filter_size;
        size_t padding;
        size_t stride;
        bool activation;

       public:
        Convolution(
            size_t num_filter,
            Vec2 filter_size,
            size_t padding = 1,
            size_t stride = 1,
            bool activation = true
        )
            : num_filter(num_filter),
              filter_size(filter_size),
              padding(padding),
              stride(stride),
              activation(activation)
        {
        }

        auto forward(Tensor input) -> Tensor override;
        auto backward(Tensor input) -> Tensor override;
    };

};  // namespace frien
