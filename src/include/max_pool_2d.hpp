
#pragma once
#include <fstream>

#include "module.hpp"
#include "utils.hpp"

namespace frien {
    class MaxPool2D : public Module {
        Vec2 size;
        size_t stride;

       public:
        MaxPool2D(Vec2 size, size_t stride) : size(size), stride(stride) {}

        auto forward(Tensor input) -> Tensor override;
        auto backward(Tensor input) -> Tensor override;
        auto zeroGrad() -> void override;
        auto getPrarams() -> std::vector<Tensor> override;
        auto save(std::ofstream& file) const -> size_t override;
        auto load(std::ifstream& file) -> void override;
    };
}  // namespace frien
