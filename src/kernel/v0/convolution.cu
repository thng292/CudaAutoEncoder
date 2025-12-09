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
        const auto final_output = this->_intermediate->getStorage();

        const auto inner = [&](int tile_r, int tile_c, int tile_p) {
            for (int gemm_m_ = 0; gemm_m_ < tile_size; ++gemm_m_) {
                int gemm_m = gemm_m_ + tile_r;
                if (gemm_m == GEMM_M) {
                    break;
                }
                for (int gemm_n_ = 0; gemm_n_ < tile_size; ++gemm_n_) {
                    int gemm_n = gemm_n_ + tile_c;
                    if (gemm_n == GEMM_N) {
                        break;
                    }
                    int n = gemm_m / (P * Q);
                    int npq_residual = gemm_m % (P * Q);

                    int p = npq_residual / Q;
                    int q = npq_residual % Q;

                    float accum = 0;

                    for (int gemm_k_ = 0; gemm_k_ < tile_size; ++gemm_k_) {
                        int gemm_k = gemm_k_ + tile_p;
                        if (gemm_k == GEMM_K) {
                            break;
                        }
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

                    assert(gemm_m * K + gemm_n < final_output.size());
                    final_output[gemm_m * K + gemm_n] += accum;
                }
            }
        };

#pragma omp parallel for collapse(2)
        for (int tile_r = 0; tile_r < GEMM_M; tile_r += tile_size) {
            for (int tile_c = 0; tile_c < GEMM_N; tile_c += tile_size) {
                for (int tile_p = 0; tile_p < GEMM_K; tile_p += tile_size) {
                    inner(tile_r, tile_c, tile_p);
                }
            }
        }
    }

    auto Convolution::filterBackward() -> void
    {
        // filters->grad = cached_input.T @ intermediate->grad
        // (RSC, K) = (NHW, RSC).T @ (NPQ, K)
        // (RSC, K) = (RSC, NHW) @ (NPQ, K)
        // We accumulate gradients across the entire batch

        const auto N = this->_cached_input->sizes[0];
        const auto H = this->_cached_input->sizes[1];
        const auto W = this->_cached_input->sizes[2];
        const auto C = this->_cached_input->sizes[3];
        const auto P = this->_intermediate->sizes[1];
        const auto Q = this->_intermediate->sizes[2];
        const auto K = this->num_filter;
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;

        constexpr uint32_t tile_size = 32;
        auto filter_grad_storage = this->filters->grad->getStorage();

        const auto inner = [&](int tile_r, int tile_c, int tile_p) {
            for (int gemm_m_ = 0; gemm_m_ < tile_size; ++gemm_m_) {
                int gemm_m = gemm_m_ + tile_r;
                if (gemm_m == (int)(C * R * S)) {
                    break;
                }
                for (int gemm_n_ = 0; gemm_n_ < tile_size; ++gemm_n_) {
                    int gemm_n = gemm_n_ + tile_c;
                    if (gemm_n == K) {
                        break;
                    }
                    float accum = 0;

                    for (int gemm_k_ = 0; gemm_k_ < tile_size; ++gemm_k_) {
                        int gemm_k = gemm_k_ + tile_p;
                        if (gemm_k == (int)(N * P * Q)) {
                            break;
                        }

                        int c = gemm_m / (R * S);
                        int crs_residual = gemm_m % (R * S);
                        int r = crs_residual / S;
                        int s = crs_residual % S;

                        int n = gemm_k / (P * Q);
                        int npq_residual = gemm_k % (P * Q);
                        int p = npq_residual / Q;
                        int q = npq_residual % Q;
                        int k = gemm_n;

                        int h = f(p, r, R, 1, this->padding);
                        int w = g(q, s, S, 1, this->padding);

                        auto a_idx = std::array{n, h, w, c};
                        float a = getPixels(this->_cached_input, a_idx);

                        size_t output_idx =
                            ((size_t)n * P * Q + (size_t)p * Q + (size_t)q) *
                                K +
                            (size_t)k;
                        float b =
                            this->_intermediate->grad->storage[output_idx];

                        accum += a * b;
                    }

                    assert(
                        (size_t)gemm_m * K + (size_t)gemm_n <
                        filter_grad_storage.size()
                    );
                    filter_grad_storage[(size_t)gemm_m * K + (size_t)gemm_n] +=
                        accum;
                }
            }
        };

#pragma omp parallel for collapse(2)
        for (int tile_r = 0; tile_r < (int)(C * R * S); tile_r += tile_size) {
            for (int tile_c = 0; tile_c < (int)K; tile_c += tile_size) {
                for (int tile_p = 0; tile_p < (int)(N * P * Q);
                     tile_p += tile_size) {
                    inner(tile_r, tile_c, tile_p);
                }
            }
        }
    }

    auto Convolution::inputBackward() -> void
    {
        if (not this->_cached_input->enable_grad) {
            return;
        }
        // cached_input->grad = intermediate->grad @ filters.T
        // (NHW, RSC) = (NPQ, K) @ (RSC, K).T
        // (NHW, RSC) = (NPQ, K) @ (K, RSC)

        const auto N = this->_cached_input->sizes[0];
        const auto H = this->_cached_input->sizes[1];
        const auto W = this->_cached_input->sizes[2];
        const auto C = this->_cached_input->sizes[3];
        const auto P = this->_intermediate->sizes[1];
        const auto Q = this->_intermediate->sizes[2];
        const auto K = this->num_filter;
        const auto R = this->filter_size.height;
        const auto S = this->filter_size.width;

        constexpr uint32_t tile_size = 32;
        auto input_grad_storage = this->_cached_input->grad->getStorage();

        const auto inner = [&](int tile_r, int tile_c, int tile_p) {
            for (int gemm_m_ = 0; gemm_m_ < tile_size; ++gemm_m_) {
                int gemm_m = gemm_m_ + tile_r;
                if (gemm_m == (int)(N * H * W)) {
                    break;
                }
                for (int gemm_n_ = 0; gemm_n_ < tile_size; ++gemm_n_) {
                    int gemm_n = gemm_n_ + tile_c;
                    if (gemm_n == (int)(C * R * S)) {
                        break;
                    }
                    float accum = 0;

                    for (int gemm_k_ = 0; gemm_k_ < tile_size; ++gemm_k_) {
                        int gemm_k = gemm_k_ + tile_p;
                        if (gemm_k == (int)K) {
                            break;
                        }

                        int n = gemm_m / (H * W);
                        int nhw_residual = gemm_m % (H * W);
                        int h = nhw_residual / W;
                        int w = nhw_residual % W;

                        int c = gemm_n / (R * S);
                        int crs_residual = gemm_n % (R * S);
                        int r = crs_residual / S;
                        int s = crs_residual % S;
                        int k = gemm_k;

                        int p = h - (R / 2) + r;
                        int q = w - (S / 2) + s;

                        if (p < 0 || p >= (int)P || q < 0 || q >= (int)Q) {
                            continue;
                        }

                        size_t output_idx =
                            ((size_t)n * P * Q + (size_t)p * Q + (size_t)q) *
                                K +
                            (size_t)k;
                        float a =
                            this->_intermediate->grad->storage[output_idx];

                        auto b_idx = std::array{k, r, s, c};
                        float b = getPixels(this->filters, b_idx);

                        accum += a * b;
                    }

                    assert(
                        (size_t)gemm_m * (C * R * S) + (size_t)gemm_n <
                        input_grad_storage.size()
                    );
                    input_grad_storage
                        [(size_t)gemm_m * (C * R * S) + (size_t)gemm_n] +=
                        accum;
                }
            }
        };

#pragma omp parallel for collapse(2)
        for (int tile_r = 0; tile_r < (int)(N * H * W); tile_r += tile_size) {
            for (int tile_c = 0; tile_c < (int)(C * R * S);
                 tile_c += tile_size) {
                for (int tile_p = 0; tile_p < (int)K; tile_p += tile_size) {
                    inner(tile_r, tile_c, tile_p);
                }
            }
        }
    }

    auto Convolution::implicitGEMMConvolutionBackward() -> void
    {
        // !IMPORTANT: stride = 1, padding = 1 -> PQ = HW
        // Forward pass:
        // C                   = A                  @ B
        // Y                   = X                  @ A
        // intermediate        = cached_input       @ filters
        // (NPQ, K)            = (NHW, RSC)         @ (RSC, K)
        // Backward pass
        // filters->grad       = cached_input.T     @ intermediate->grad
        // (RSC, K)            = (NHW, RSC).T         (NPQ, K)
        // (RSC, K)            = (RSC, NPQ)           (NPQ, K)
        // cached_input->grad  = intermediate->grad @ filters.T
        // (NPQ, RSC)          = (NPQ, K)             (RSC, K).T
        // (NPQ, RSC)          = (NPQ, K)             (K, RSC)

        // this->filterBackward();
        // this->inputBackward();
    }

}  // namespace frien