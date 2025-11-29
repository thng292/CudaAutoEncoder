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
        size_t num_filter;
        Vec2 filter_size;
        size_t padding;
        size_t stride;
        bool activation;

        std::vector<Tensor> filters;

       public:
        Convolution(
            size_t num_filter,
            Vec2 filter_size,
            size_t padding = 1,
            size_t stride = 1,
            bool activation = true
        );

        auto forward(Tensor input) -> Tensor override;   // TODO
        auto backward(Tensor input) -> Tensor override;  // TODO
        auto zeroGrad() -> void override;

        auto getPrarams() -> std::vector<Tensor> override
        {
            return this->filters;
        }

        auto save(std::ofstream& file) const -> size_t override;
        auto load(std::ifstream& file) -> void override;
    };

};  // namespace frien
