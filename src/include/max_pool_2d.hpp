
#pragma once
#include <fstream>

#include "module.hpp"
#include "utils.hpp"

namespace frien {
    class MaxPool2D : public Module {
        Vec2 size;
        size_t stride;
        Tensor input_cache;

       public:
        MaxPool2D(Vec2 size, size_t stride) : size(size), stride(stride) {}

        auto forward(Tensor input) -> Tensor override;            // TODO
        auto backward(Tensor input) -> Tensor override;           // TODO
        auto zeroGrad() -> void override;                         // TODO
        auto getPrarams() -> std::vector<Tensor> override;        // TODO
        auto save(std::ofstream& file) const -> size_t override;  // TODO
        auto load(std::ifstream& file) -> void override;          // TODO
    };
}  // namespace frien
