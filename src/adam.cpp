#include "include/adam.hpp"

#include <cmath>

#include "include/logging.hpp"
#include "include/matrix_ops.hpp"
#include "include/tensor.hpp"

auto frien::AdamOptimizer::step() -> void
{
    this->time += 1;
    // Gradient is calculated outside with model.backward()
    // Update biased moment estimates

    const auto beta_1 = this->hyper_params.beta_1;
    const auto beta_2 = this->hyper_params.beta_2;
    const auto lr = this->hyper_params.lr;
    const auto epsilon = this->hyper_params.epsilon;

    for (auto param_dict : this->param_dicts) {
        // param_dict.m = beta_1 * param_dict.m + (1 - beta_1) *
        // param_dict.parmeter->grad;
        param_dict.m *= beta_1;
        param_dict.m += (1 - beta_1) * param_dict.parmeter->grad;
        // Can improve using fused kernel

        // param_dict.v = beta_2 * param_dict.v + (1 - beta_2) *
        // elemPow(param_dict.parmeter->grad, 2);
        param_dict.v *= beta_2;
        param_dict.v += (1 - beta_2) * elemPow(param_dict.parmeter->grad, 2);
        // Can improve using fused kernel

        auto m_hat = param_dict.m / (1.F - std::pow(beta_1, float(this->time)));
        // Can improve using fused kernel
        auto v_hat = param_dict.v / (1.F - std::pow(beta_2, float(this->time)));
        // Can improve using fused kernel

        param_dict.parmeter += -lr * m_hat / (elemSqrtInplace(v_hat) + epsilon);
        // Can improve using fused kernel
    }
}
