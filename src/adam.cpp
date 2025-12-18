#include "adam.hpp"

#include <cmath>

#include "tensor.hpp"

auto frien::AdamOptimizer::step() -> void
{
    if (this->param_dicts.empty()) {
        for (const auto& module : this->modules) {
            auto params = module->getPrarams();
            for (auto param : params) {
                auto size = param->getSize();
                this->param_dicts.emplace_back(
                    param, makeTensor(size), makeTensor(size)
                );
                this->param_dicts.back().m->toDevice(Device::CUDA);
                this->param_dicts.back().v->toDevice(Device::CUDA);
            }
        }
    }
    this->time += 1;
    // Gradient is calculated outside with model.backward()

    for (auto& param_dict : this->param_dicts) {
        // param_dict.m = beta_1 * param_dict.m + (1 - beta_1) *
        // param_dict.parmeter->grad;
        fusedMUpdate(param_dict.m, param_dict.parmeter->grad);

        // param_dict.v = beta_2 * param_dict.v + (1 - beta_2) *
        // elemPow(param_dict.parmeter->grad, 2);
        fusedVUpdate(param_dict.v, param_dict.parmeter->grad);

        // auto m_hat = param_dict.m / (1.F - std::pow(beta_1,
        // float(this->time)));
        // auto v_hat = param_dict.v / (1.F - std::pow(beta_2,
        // float(this->time)));
        // param_dict.parmeter += -lr * m_hat / (elemSqrtInplace(v_hat) +
        // epsilon);
        fusedParamUpdate(param_dict);
    }
}
