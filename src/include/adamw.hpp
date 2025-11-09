#pragma once
#include <initializer_list>
#include <ranges>
#include <vector>

#include "tensor.hpp"

namespace frien {
    class AdamOptimizer {
       public:
        struct HyperParams {
            float lr = 1e-4;
            float beta_1 = .9f;
            float beta_2 = .999f;
            float epsilon = 1e-8;
        };

        struct ParamDict {
            Tensor parmeter;
            Tensor m;
            Tensor v;
        };

        HyperParams hyper_params;
        std::vector<ParamDict> params;
        size_t time = 0;

        template <std::ranges::view Range>
        AdamOptimizer(Range parameters, HyperParams hyper_param)
            : hyper_params(hyper_param),
              params(
                  parameters | std::ranges::views::transform(
                                   [](const Tensor& tensor) -> ParamDict {
                                       const auto tensor_size =
                                           tensor->getSize();
                                       return ParamDict{
                                           .parmeter = tensor,
                                           .m = frien::make_tensor(tensor_size),
                                           .v = frien::make_tensor(tensor_size)
                                       };
                                   }
                               )
              )
        {
        }

        auto step(Tensor gradient) -> void;

    };
};  // namespace frien
