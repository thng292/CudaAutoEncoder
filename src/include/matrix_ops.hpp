#pragma once

#include "tensor.hpp"
#include "utils.hpp"

namespace frien {

    auto operator+=(Tensor a, float b) -> Tensor;
    auto operator-=(Tensor a, float b) -> Tensor;
    auto operator*=(Tensor a, float b) -> Tensor;
    auto operator/=(Tensor a, float b) -> Tensor;

    auto operator+(Tensor a, float b) -> Tensor
    {
        auto tmp = a->copy();
        a += b;
        return a;
    };

    auto operator-(Tensor a, float b) -> Tensor
    {
        auto tmp = a->copy();
        a -= b;
        return a;
    };

    auto operator*(Tensor a, float b) -> Tensor
    {
        auto tmp = a->copy();
        a *= b;
        return a;
    };

    auto operator/(Tensor a, float b) -> Tensor
    {
        auto tmp = a->copy();
        a /= b;
        return a;
    };

    auto operator+(float a, Tensor b) -> Tensor { return b + a; }

    auto operator*(float a, Tensor b) -> Tensor { return b * a; };

    auto operator+=(Tensor a, Tensor b) -> Tensor;
    auto operator-=(Tensor a, Tensor b) -> Tensor;
    auto operator*=(Tensor a, Tensor b) -> Tensor;
    auto operator/=(Tensor a, Tensor b) -> Tensor;

    auto operator+(Tensor a, Tensor b) -> Tensor { return a->copy() += b; }

    auto operator-(Tensor a, Tensor b) -> Tensor { return a->copy() -= b; }

    auto operator*(Tensor a, Tensor b) -> Tensor { return a->copy() *= b; }

    auto operator/(Tensor a, Tensor b) -> Tensor { return a->copy() /= b; }

    // auto matmul(Tensor a, Tensor b) -> Tensor;
    // auto matmulInplace(Tensor a, Tensor b) -> Tensor;
    auto elemPow(Tensor a, float pow_) -> Tensor;
    auto elemSqrtInplace(Tensor a) -> Tensor;

    auto preCheck(Tensor a, Tensor b) -> void
    {
        assert(
            std::ranges::equal(a->getSize(), b->getSize()) &&
            std::format(
                "Tensor mismatch. Expect {}, got {}",
                formatRange(a->getSize()),
                formatRange(b->getSize())
            )
                .c_str()
        );
    }
}  // namespace frien
