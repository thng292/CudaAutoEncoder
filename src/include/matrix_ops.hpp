#pragma once

#include "tensor.hpp"

namespace frien {
    auto operator+(Tensor a, float b) -> Tensor;
    auto operator-(Tensor a, float b) -> Tensor;
    auto operator*(Tensor a, float b) -> Tensor;
    auto operator/(Tensor a, float b) -> Tensor;

    auto operator+(float a, Tensor b) -> Tensor { return b + a; }

    auto operator-(float a, Tensor b) -> Tensor { return b + -a; }

    auto operator*(float a, Tensor b) -> Tensor { return b * a; };

    auto operator+(Tensor a, Tensor b) -> Tensor;
    auto operator+=(Tensor a, Tensor b) -> Tensor;
    auto operator-(Tensor a, Tensor b) -> Tensor;
    auto operator*(Tensor a, Tensor b) -> Tensor;
    auto operator/(Tensor a, Tensor b) -> Tensor;

    auto elem_pow(Tensor a, float pow) -> Tensor;
    auto elem_sqrt_inplace(Tensor a) -> Tensor;
}  // namespace frien
