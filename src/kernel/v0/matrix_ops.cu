#include <cassert>
#include <cmath>
#include <format>
#include <ranges>

#include "../../include/matrix_ops.hpp"
#include "../../include/utils.hpp"

namespace frien {

    auto operator+=(Tensor a, float b) -> Tensor
    {
        for (auto& elem : a->getStorage()) {
            elem += b;
        }
        return a;
    }

    auto operator-=(Tensor a, float b) -> Tensor
    {
        for (auto& elem : a->getStorage()) {
            elem -= b;
        }
        return a;
    }

    auto operator*=(Tensor a, float b) -> Tensor
    {
        for (auto& elem : a->getStorage()) {
            elem *= b;
        }
        return a;
    }

    auto operator/=(Tensor a, float b) -> Tensor
    {
        for (auto& elem : a->getStorage()) {
            elem /= b;
        }
        return a;
    }

    auto preCheck(Tensor a, Tensor b) -> void
    {
        assert(
            std::ranges::equal(a->getSize(), b->getSize()) &&
            std::format(
                "Forward tensor mismatch. Expect {}, got {}",
                formatRange(a->getSize()),
                formatRange(b->getSize())
            )
                .c_str()
        );
    }

    auto operator+=(Tensor a, Tensor b) -> Tensor
    {
        preCheck(a, b);
        for (size_t i = 0; i < a->getSize1D(); i++) {
            a->storage[i] += b->storage[i];
        }
        return a;
    }

    auto operator-=(Tensor a, Tensor b) -> Tensor
    {
        preCheck(a, b);
        for (size_t i = 0; i < a->getSize1D(); i++) {
            a->storage[i] -= b->storage[i];
        }
        return a;
    }

    auto operator*=(Tensor a, Tensor b) -> Tensor
    {
        preCheck(a, b);
        for (size_t i = 0; i < a->getSize1D(); i++) {
            a->storage[i] *= b->storage[i];
        }
        return a;
    }

    auto operator/=(Tensor a, Tensor b) -> Tensor
    {
        preCheck(a, b);
        for (size_t i = 0; i < a->getSize1D(); i++) {
            a->storage[i] /= b->storage[i];
        }
        return a;
    }

    auto elemPow(Tensor a, float pow_) -> Tensor
    {
        Tensor res = a->copy();
        for (auto& elem : res->getStorage()) {
            elem = std::pow(elem, pow_);
        }
        return res;
    }

    auto elemSqrtInplace(Tensor a) -> Tensor
    {
        for (auto& elem : a->getStorage()) {
            elem = std::sqrt(elem);
        }
        return a;
    }

}  // namespace frien
