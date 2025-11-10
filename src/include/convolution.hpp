#pragma once
#include <cstddef>

#include "module.hpp"
#include "tensor.hpp"
#include "utils.hpp"

namespace frien {
    class Convolution : public Module {
        // Use direct convolution
        // https://arxiv.org/pdf/1809.10170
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
        auto zeroGrad() -> void override;
        auto getPrarams() -> std::vector<Tensor> override;
        auto save(std::ofstream &file) const -> size_t override;
        auto load(std::ifstream &file) -> void override;
    };

};  // namespace frien
