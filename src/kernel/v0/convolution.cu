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

    auto Convolution::reluBackward(Tensor input) -> void
    {
        auto size = this->_intermediate->getSize1D();
        for (size_t i = 0; i < size; i++) {
            if (this->_intermediate->storage[i] < 0) {
                this->_intermediate->grad->storage[i] = input->storage[i];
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
        // Tiled version of:
        // https://docs.nvidia.com/cutlass/latest/media/docs/cpp/implicit_gemm_convolution.html#mapping-convolution-to-gemm
        // Haven't testest, hope it works.
        const auto N = output->sizes[0];
        const auto P = output->sizes[1];
        const auto Q = output->sizes[2];
        const auto K = output->sizes[3];
        const auto C = batched_image->sizes[3];
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;
        uint32_t GEMM_M = N * P * Q;
        uint32_t GEMM_K = K;
        uint32_t GEMM_N = C * R * S;
        constexpr uint32_t tile_size = 32;

#pragma omp parallel for
        for (uint32_t tile_r = 0; tile_r < GEMM_M; tile_r++) {
#pragma omp parallel for
            for (uint32_t tile_c = 0; tile_c < GEMM_K; tile_c++) {
                for (uint32_t tile_p = 0; tile_p < GEMM_N;
                     tile_p += tile_size) {
                    // Tile row, tile col, tile pos
                    for (uint32_t gemm_m = tile_r;
                         gemm_m < GEMM_M && gemm_m < tile_r + tile_size;
                         ++gemm_m) {
                        for (uint32_t gemm_k = tile_c;
                             gemm_k < GEMM_K && gemm_k < (tile_c + tile_size);
                             ++gemm_k) {
                            uint32_t n = gemm_m / (P * Q);
                            uint32_t npq_residual = gemm_m % (P * Q);

                            uint32_t p = npq_residual / Q;
                            uint32_t q = npq_residual % Q;

                            float accum = 0;

                            for (uint32_t gemm_n = tile_p;
                                 gemm_n < GEMM_N &&
                                 gemm_n < (tile_p + tile_size);
                                 ++gemm_n) {
                                uint32_t k = gemm_k;

                                uint32_t c = gemm_n / (R * S);
                                uint32_t crs_residual = gemm_n % (R * S);

                                uint32_t r = crs_residual / S;
                                uint32_t s = crs_residual % S;

                                uint32_t h = f(p, r, R, 1, this->padding);
                                uint32_t w = g(q, s, S, 1, this->padding);

                                auto a_idx = std::array<size_t, 4>{n, h, w, c};
                                auto b_idx = std::array<size_t, 4>{k, r, s, c};
                                float a =
                                    batched_image->storage
                                        [batched_image->getFlatIdx(a_idx)];
                                float b =
                                    this->filters->storage
                                        [this->filters->getFlatIdx(b_idx)];

                                accum += a * b;
                            }

                            this->_intermediate->storage[gemm_m * K + gemm_k] +=
                                accum;
                        }
                    }
                }
            }
        }

        // for (uint32_t gemm_m = 0; gemm_m < GEMM_M; ++gemm_m) {
        //     for (uint32_t gemm_k = 0; gemm_k < GEMM_K; ++gemm_k) {
        //         uint32_t n = gemm_m / (P * Q);
        //         uint32_t npq_residual = gemm_m % (P * Q);

        //         uint32_t p = npq_residual / Q;
        //         uint32_t q = npq_residual % Q;

        //         float accum = 0;

        //         for (uint32_t gemm_n = 0; gemm_n < GEMM_N; ++gemm_n) {
        //             uint32_t k = gemm_k;

        //             uint32_t c = gemm_n / (R * S);
        //             uint32_t crs_residual = gemm_n % (R * S);

        //             uint32_t r = crs_residual / S;
        //             uint32_t s = crs_residual % S;

        //             uint32_t h = f(p, r, R, 1, this->padding);
        //             uint32_t w = g(q, s, S, 1, this->padding);

        //             auto a_idx = std::array<size_t, 4>{n, h, w, c};
        //             auto b_idx = std::array<size_t, 4>{k, r, s, c};
        //             float a = batched_image
        //                           ->storage[batched_image->getFlatIdx(a_idx)];
        //             float b = this->filters
        //                           ->storage[this->filters->getFlatIdx(b_idx)];

        //             accum += a * b;
        //         }

        //         this->_intermediate->storage[gemm_m * K + gemm_k] = accum;
        //     }
        // }
    }
}  // namespace frien