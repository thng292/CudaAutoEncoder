#include <cassert>
#include <cmath>
#include <format>
#include <ranges>

#include "matrix_ops.hpp"
#include "utils.hpp"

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

    auto matmul(Tensor a, Tensor b) -> Tensor
    {
        assert(a->ndim == 2);
        assert(b->ndim == 2);
        assert(a->sizes[1] == b->sizes[0]);

        constexpr size_t tile_size = 32;
        const size_t m = a->sizes[0];
        const size_t n = b->sizes[0];
        const size_t k = b->sizes[1];

        auto res = make_tensor(a->getSize());
        float* A = a->storage.get();
        float* B = b->storage.get();
        float* C = res->storage.get();

// Tiled matmul
#pragma omp parallel for
        for (size_t row = 0; row < m; row += tile_size) {  // Tile x
#pragma omp parallel for
            for (size_t col = 0; col < k; col += tile_size) {  // Tile y
                for (size_t t = 0; t < n; t += tile_size) {    // Tile pos
                    for (size_t i = 0; i < tile_size && (row + i) < m; ++i) {
                        for (size_t j = 0; j < tile_size && (col + j) < k;
                             ++j) {
                            float sum = 0.0f;
                            for (size_t l = 0; l < tile_size && (t + l) < n;
                                 ++l) {
                                size_t a_idx = (row + i) * n + (t + l);
                                size_t b_idx = (t + l) * k + (col + j);
                                sum += A[a_idx] * B[b_idx];
                            }
                            size_t c_idx = (row + i) * k + (col + j);
                            C[c_idx] += sum;
                        }
                    }
                }
            }
        }
        return res;
    }

}  // namespace frien
