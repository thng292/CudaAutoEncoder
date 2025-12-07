#include <omp.h>

#include <array>
#include <cassert>

#include "convolution.hpp"

namespace frien {
    auto Convolution::relu(Tensor input, Tensor output) -> void
    {
        ASSERT_RANGE(input->getSize(), output->getSize());
#pragma omp parallel for
        for (float& elem : output->getStorage()) {
            if (elem < 0) {
                elem = 0;
            }
        }
    }

    auto Convolution::reluBackward() -> void
    {
        auto output_grad = this->_cached_output->grad;
        auto intermediate_grad = this->_intermediate->grad;
        ASSERT_RANGE(output_grad->getSize(), intermediate_grad->getSize());
        auto size = this->_intermediate->getSize1D();
#pragma omp parallel for
        for (size_t i = 0; i < size; i++) {
            if (this->_intermediate->storage[i] >= 0.F) {
                intermediate_grad->storage[i] = output_grad->storage[i];
            }
        }
    }

    auto Convolution::setBias(Tensor input) -> void
    {
        assert(input->getSize().back() == this->num_filter);
#pragma omp parallel for
        for (size_t i = 0; i < input->getSize1D(); i++) {
            // NHWC, each channel is the result of 1 filter, 1 bias per filter
            // -> add & loop back
            input->storage[i] = this->bias->storage[i % this->num_filter];
        }
    }

    auto Convolution::biasBackward() -> void
    {
        auto size = this->_intermediate->getSize1D();
#pragma omp parallel for
        for (size_t i = 0; i < size; i++) {
            this->bias->grad->storage[i % this->num_filter] =
                this->_intermediate->grad->storage[i];
        }
    }

    auto f(int p, int r, int R, int stride, int padding) -> int
    {
        return p * stride + R - r - 1 + padding;
    }

    auto g(int q, int s, int S, int stride, int padding) -> int
    {
        return q * stride + S - s - 1 + padding;
    }

    auto getPixels(Tensor nhwc_image, std::array<int, 4> idxs) -> float
    {
        auto h = nhwc_image->sizes[1];
        auto w = nhwc_image->sizes[2];

        auto wanted_h = idxs[1];
        auto wanted_w = idxs[2];

        if (wanted_h < 0 || wanted_h >= h) {
            return 0;
        }
        if (wanted_w < 0 || wanted_w >= w) {
            return 0;
        }

        auto checked_idx =
            std::array<size_t, 4>{idxs[0], idxs[1], idxs[2], idxs[3]};
        auto flat_idx = nhwc_image->getFlatIdx(checked_idx);

        return nhwc_image->storage[flat_idx];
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
        const auto N = output->sizes[0];  // Batch size
        const auto P = output->sizes[1];  // Output height
        const auto Q = output->sizes[2];  // Output width
        const auto K = this->num_filter;  // num filter
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;
        const auto C = batched_image->sizes[3];  // Input channel

        const auto for_debug = this->filters;
        uint32_t GEMM_M = N * P * Q;
        uint32_t GEMM_N = K;
        uint32_t GEMM_K = C * R * S;
        constexpr uint32_t tile_size = 32;
        const auto mat_A = batched_image->getStorage();
        const auto mat_B = this->filters->getStorage();
        const auto mat_C = this->_intermediate->getStorage();

#pragma omp parallel for collapse(2)
        for (int gemm_m = 0; gemm_m < GEMM_M; ++gemm_m) {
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

                    int h = f(p, r, R, 1, this->padding);
                    int w = g(q, s, S, 1, this->padding);

                    auto a_idx = std::array{n, h, w, c};
                    auto b_idx = std::array{k, r, s, c};

                    float a = getPixels(batched_image, a_idx);
                    float b = getPixels(this->filters, b_idx);

                    accum += a * b;
                }

                assert(gemm_m * K + gemm_n < mat_C.size());
                mat_C[gemm_m * K + gemm_n] += accum;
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

    auto Convolution::matmulBackward() -> void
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
        if (not this->_cached_input->enable_grad) {
            return;
        }
    }

}  // namespace frien