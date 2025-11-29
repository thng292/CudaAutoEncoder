#include "convolution.hpp"

namespace frien {
    Convolution::Convolution(
        size_t num_filter,
        Vec2 filter_size,
        size_t padding = 1,
        size_t stride = 1,
        bool activation = true
    )
        : num_filter(num_filter),
          filter_size(filter_size),
          padding(padding),
          stride(stride),
          activation(activation),
          filters(num_filter)
    {
        for (auto& filter : this->filters) {
            filter = make_tensor({filter_size.width, filter_size.height}, true);
        }
    }

    auto Convolution::zeroGrad() -> void
    {
        for (auto& filter : this->filters) {
            filter->zeroGrad();
        }
    }

    auto Convolution::save(std::ofstream& file) const -> size_t
    {
        size_t written = 0;
        for (const auto& filter : filters) {
            written += filter->save(file);
        }
    }

    auto Convolution::load(std::ifstream& file) -> void
    {
        for (auto& filter : filters) {
            filter->load(file);
        }
    }

    auto Convolution::forward(Tensor input) -> Tensor
    {
        // Input (32, 32, 3) -> Conv2D(256 filters, 3x3 kernel) -> (32, 32, 256)
        // The input tensor will have size of (32, 32, 32, 3) (B, H, W, C)
        // Convolution: The usual stuff in class, but now, the 3 channel will be
        // combined into 1 Meaning: using + on 3 channel It is not the usual
        // stuff! Shite The channel will be determined by the number of filters
        // So Input: (16,16,256) -> Conv2D(128 filters, 3x3 kernel) ->
        // (16,16,128)
        // That mean: (take the (16,16,256) and 128 filters case)
        // - Filter size: 3x3x256 (f*** this is huge), still fit in constant mem
        //   (3x3x256x4 = 9KB, constant mem is 64KB, strat = copy in and out)
        // - Each channel to through all the filters: 16x16 convolution 128
        //   filter
        //   produce a 16x16x128 tensor
        // - The result of each channel get summed together, produce the final
        //   16x16x128 output tensor
    }

    auto backward(Tensor input) -> Tensor override;  // TODO
}  // namespace frien