#pragma once
#include <ranges>
#include <vector>

#include "module.hpp"
#include "tensor.hpp"
#include "utils.hpp"

namespace frien {
    class AdamOptimizer {
       public:
        struct HyperParams {
            float lr = 1e-3;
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
        std::vector<std::shared_ptr<Module>> modules;
        std::vector<ParamDict> param_dicts;
        size_t time = 0;

        AdamOptimizer(
            std::vector<std::shared_ptr<Module>> modules,
            HyperParams hyper_param
        )
            : hyper_params(hyper_param),
              param_dicts(),
              modules(std::move(modules))
        {
        }

        auto step() -> void;  // TODO
       private:
        auto fusedMUpdate(Tensor m, Tensor grad) -> void;
        auto fusedVUpdate(Tensor v, Tensor grad) -> void;
        auto fusedParamUpdate(ParamDict& param_dict) -> void;
    };

};  // namespace frien
