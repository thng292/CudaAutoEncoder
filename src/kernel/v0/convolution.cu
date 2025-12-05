#include <omp.h>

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
        assert(size == this->_intermediate->grad->getSize1D());
        for (size_t i = 0; i < size; i++) {
            if (this->_intermediate->storage[i] >= 0.F) {
                this->_intermediate->grad->storage[i] = input->storage[i];
            }
        }
    }

    auto Convolution::setBias(Tensor input) -> void
    {
        assert(input->getSize().back() == this->num_filter);
        for (size_t i = 0; i < input->getSize1D(); i++) {
            // NHWC, each channel is the result of 1 filter, 1 bias per filter
            // -> add & loop back
            input->storage[i] = this->bias->storage[i % this->num_filter];
        }
    }

    auto Convolution::biasBackward(Tensor input) -> void
    {
        assert(input->getSize().back() == this->num_filter);
        for (size_t i = 0; i < input->getSize1D(); i++) {
            this->bias->grad->storage[i % this->num_filter] =
                input->grad->storage[i];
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

    auto Convolution::addImplicitGEMMConvolution(
        Tensor batched_image, Tensor output
    ) -> void
    {
        // Tiled version of:
        // https://docs.nvidia.com/cutlass/latest/media/docs/cpp/implicit_gemm_convolution.html#mapping-convolution-to-gemm
        // Haven't testest, hope it works.
        // C (NPQ, K) = A (NHW, RSC) @ B (RSC, K)
        // ^output      ^input         ^weight
        const auto N = output->sizes[0];         // Batch size
        const auto P = output->sizes[1];         // Output height
        const auto Q = output->sizes[2];         // Output width
        const auto K = output->sizes[3];         // num filter
        const auto C = batched_image->sizes[3];  // Input channel
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;

        const auto for_debug = this->filters;
        uint32_t GEMM_M = N * P * Q;
        uint32_t GEMM_K = K;
        uint32_t GEMM_N = C * R * S;
        constexpr uint32_t tile_size = 32;

#pragma omp parallel for
        for (int gemm_m = 0; gemm_m < GEMM_M; ++gemm_m) {
#pragma omp parallel for
            for (int gemm_n = 0; gemm_n < GEMM_N; ++gemm_n) {
                int n = gemm_m / (P * Q);
                int npq_residual = gemm_m % (P * Q);

                int p = npq_residual / Q;
                int q = npq_residual % Q;

                float accum = 0;

                for (int gemm_k = 0; gemm_k < GEMM_K; ++gemm_k) {
                    int k = gemm_n;

                    int c = gemm_k / (R * S);
                    int crs_residual = gemm_k % (R * S);

                    int r = crs_residual / S;
                    int s = crs_residual % S;

                    uint32_t h = f(p, r, R, 1, this->padding);
                    uint32_t w = g(q, s, S, 1, this->padding);

                    auto a_idx = std::array<size_t, 4>{n, h, w, c};
                    auto b_idx = std::array<size_t, 4>{k, r, s, c};
                    auto a_flat_idx = batched_image->getFlatIdx(a_idx);
                    auto b_flat_idx = this->filters->getFlatIdx(b_idx);
                    float a = batched_image->storage[a_flat_idx];
                    float b = this->filters->storage[b_flat_idx];

                    accum += a * b;
                }

                this->_intermediate->storage[gemm_m * K + gemm_n] += accum;
            }
        }

        // #pragma omp parallel for
        //         for (uint32_t tile_r = 0; tile_r < GEMM_M; tile_r++) {
        // #pragma omp parallel for
        //             for (uint32_t tile_c = 0; tile_c < GEMM_K; tile_c++) {
        //                 for (uint32_t tile_p = 0; tile_p < GEMM_N;
        //                      tile_p += tile_size) {
        //                     // Tile row, tile col, tile pos
        //                     for (uint32_t gemm_m = tile_r;
        //                          gemm_m < GEMM_M && gemm_m < tile_r +
        //                          tile_size;
        //                          ++gemm_m) {
        //                         for (uint32_t gemm_k = tile_c;
        //                              gemm_k < GEMM_K && gemm_k < (tile_c +
        //                              tile_size);
        //                              ++gemm_k) {
        //                             uint32_t n = gemm_m / (P * Q);
        //                             uint32_t npq_residual = gemm_m % (P * Q);

        //                             uint32_t p = npq_residual / Q;
        //                             uint32_t q = npq_residual % Q;

        //                             float accum = 0;

        //                             for (uint32_t gemm_n = tile_p;
        //                                  gemm_n < GEMM_N &&
        //                                  gemm_n < (tile_p + tile_size);
        //                                  ++gemm_n) {
        //                                 uint32_t k = gemm_k;

        //                                 uint32_t c = gemm_n / (R * S);
        //                                 uint32_t crs_residual = gemm_n % (R *
        //                                 S);

        //                                 uint32_t r = crs_residual / S;
        //                                 uint32_t s = crs_residual % S;

        //                                 uint32_t h = f(p, r, R, 1,
        //                                 this->padding); uint32_t w = g(q, s,
        //                                 S, 1, this->padding);

        //                                 auto a_idx = std::array<size_t, 4>{n,
        //                                 h, w, c}; auto b_idx =
        //                                 std::array<size_t, 4>{k, r, s, c};
        //                                 auto a_flat_idx =
        //                                     batched_image->getFlatIdx(a_idx);
        //                                 auto b_flat_idx =
        //                                     this->filters->getFlatIdx(b_idx);
        //                                 float a =
        //                                 batched_image->storage[a_flat_idx];
        //                                 float b =
        //                                 this->filters->storage[b_flat_idx];

        //                                 accum += a * b;
        //                             }

        //                             this->_intermediate->storage[gemm_m * K +
        //                             gemm_k] +=
        //                                 accum;
        //                         }
        //                     }
        //                 }
        //             }
        //         }
    }

    auto Convolution::matmulBackward(Tensor output) -> void
    {
        // !IMPORTANT: stride = 1, padding = 1 -> PQ = HW
        // Forward pass:
        // C (NPQ, K) = A (NHW, RSC) @ B (RSC, K)
        // output     = cached_input @ this->filters
        // Backward pass
        // this->filters->grad = cached_input.T  @ output->grad
        // (RSC, K)            = (NHW, RSC).T      (NPQ, K)
        // (RSC, K)            = (RSC, NPQ)        (NPQ, K)
        // Swap gemm_m and gemm_k

        const auto N = output->grad->sizes[0];         // Batch size
        const auto P = output->grad->sizes[1];         // Output height
        const auto Q = output->grad->sizes[2];         // Output width
        const auto K = output->grad->sizes[3];         // num filter
        const auto C = this->_cached_input->sizes[3];  // Input channel
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;

        uint32_t GEMM_M = C * R * S;
        uint32_t GEMM_K = N * P * Q;
        uint32_t GEMM_N = K;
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
                            uint32_t n = gemm_k / (P * Q);
                            uint32_t npq_residual = gemm_k % (P * Q);

                            uint32_t p = npq_residual / Q;
                            uint32_t q = npq_residual % Q;

                            float accum = 0;

                            for (uint32_t gemm_n = tile_p;
                                 gemm_n < GEMM_N &&
                                 gemm_n < (tile_p + tile_size);
                                 ++gemm_n) {
                                uint32_t k = gemm_m;

                                uint32_t c = gemm_m / (R * S);
                                uint32_t crs_residual = gemm_n % (R * S);

                                uint32_t r = crs_residual / S;
                                uint32_t s = crs_residual % S;

                                uint32_t h = f(p, r, R, 1, this->padding);
                                uint32_t w = g(q, s, S, 1, this->padding);

                                auto a_idx = std::array<size_t, 4>{n, h, w, c};
                                auto b_idx = std::array<size_t, 4>{k, r, s, c};
                                auto a_flat_idx =
                                    this->_cached_input->getFlatIdx(a_idx);
                                auto b_flat_idx =
                                    output->grad->getFlatIdx(b_idx);
                                float a =
                                    this->_cached_input->storage[a_flat_idx];
                                float b = output->grad->storage[b_flat_idx];

                                accum += a * b;
                            }

                            this->filters->grad->storage[gemm_m * K + gemm_k] +=
                                accum;
                        }
                    }
                }
            }
        }
    }

}  // namespace frien