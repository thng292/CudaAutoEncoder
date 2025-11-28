#pragma once
#include <ranges>
#include <vector>

#include "tensor.hpp"
#include "utils.hpp"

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
        std::vector<ParamDict> param_dicts;
        size_t time = 0;

        AdamOptimizer(
            const RangeOf<Tensor> auto parameters, HyperParams hyper_param
        )
            : hyper_params(hyper_param),
              param_dicts(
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

        auto step() -> void;  // TODO
    private:
        auto fusedMUpdate(Tensor m, Tensor grad) -> void;
        auto fusedVUpdate(Tensor v, Tensor grad) -> void;
        auto fusedParamUpdate(ParamDict& param_dict) -> void;
    };

};  // namespace frien
