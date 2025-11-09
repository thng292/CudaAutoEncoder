
#pragma once
#include "module.hpp"
#include "utils.hpp"

namespace frien {
    class UpSample2D : public Module {
        Vec2 size;

       public:
        UpSample2D(Vec2 size) : size(size) {}

        auto forward(Tensor input) -> Tensor override;
        auto backward(Tensor input) -> Tensor override;
    };
}  // namespace frien
