#include <array>
#include <cassert>

#include "convolution.hpp"

namespace frien {
    auto Convolution::relu(Tensor input, Tensor output) -> void
    {
        output->copyFrom(input);
        assert(equalRage(input->getSize(), output->getSize()));
        for (float& elem : output->getStorage()) {
            if (elem < 0) {
                elem = 0;
            }
        }
    }

    auto f(
        uint32_t p, uint32_t r, uint32_t R, uint32_t stride, uint32_t padding
    ) -> uint32_t
    {
        return p * stride + R - r - 1 + padding;
    }

    auto g(
        uint32_t q, uint32_t s, uint32_t S, uint32_t stride, uint32_t padding
    ) -> uint32_t
    {
        return q * stride + S - s - 1 + padding;
    }

    auto Convolution::implicitGEMMConvolution(
        Tensor batched_image, Tensor output
    ) -> void
    {
        // https://docs.nvidia.com/cutlass/latest/media/docs/cpp/implicit_gemm_convolution.html#mapping-convolution-to-gemm
        const auto N = output->sizes[0];
        const auto P = output->sizes[1];
        const auto Q = output->sizes[2];
        const auto K = output->sizes[3];
        const auto C = batched_image->sizes[3];
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;
        uint32_t GEMM_M = N * P * Q;
        uint32_t GEMM_N = K;
        uint32_t GEMM_K = C * R * S;

        for (uint32_t gemm_i = 0; gemm_i < GEMM_M; ++gemm_i) {
            for (uint32_t gemm_j = 0; gemm_j < GEMM_N; ++gemm_j) {
                uint32_t n = gemm_i / (P * Q);
                uint32_t npq_residual = gemm_i % (P * Q);

                uint32_t p = npq_residual / Q;
                uint32_t q = npq_residual % Q;

                float accum = 0;

                for (uint32_t gemm_k = 0; gemm_k < GEMM_K; ++gemm_k) {
                    uint32_t k = gemm_j;

                    uint32_t c = gemm_k / (R * S);
                    uint32_t crs_residual = gemm_k % (R * S);

                    uint32_t r = crs_residual / S;
                    uint32_t s = crs_residual % S;

                    uint32_t h = f(p, r, R, 1, this->padding);
                    uint32_t w = g(q, s, S, 1, this->padding);

                    auto a_idx = std::array<size_t, 4>{n, h, w, c};
                    auto b_idx = std::array<size_t, 4>{k, r, s, c};
                    float a = batched_image
                                  ->storage[batched_image->getFlatIdx(a_idx)];
                    float b = this->filters
                                  ->storage[this->filters->getFlatIdx(b_idx)];

                    accum += a * b;
                }

                this->_intermediate->storage[gemm_i * K + gemm_j] = accum;
            }
        }
    }
}  // namespace frien