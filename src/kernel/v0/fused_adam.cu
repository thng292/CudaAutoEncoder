#include <omp.h>

#include <cmath>
#include <cstddef>

#include "adam.hpp"
#include "tensor.hpp"

namespace frien {
    auto AdamOptimizer::fusedMUpdate(Tensor m, Tensor grad) -> void
    {
        const auto beta_1 = this->hyper_params.beta_1;

#pragma omp parallel for
        for (size_t i = 0; i < m->getSize1D(); i++) {
            auto elem = m->storage[i];
            auto grad_i = grad->storage[i];
            m->storage[i] = beta_1 * elem + (1 - beta_1) * grad_i;
        }
    }

    auto AdamOptimizer::fusedVUpdate(Tensor v, Tensor grad) -> void
    {
        const auto beta_2 = this->hyper_params.beta_2;

#pragma omp parallel for
        for (size_t i = 0; i < v->getSize1D(); i++) {
            auto elem = v->storage[i];
            auto grad_i = grad->storage[i];
            v->storage[i] = beta_2 * elem + (1 - beta_2) * std::pow(grad_i, 2);
        }
    }

    auto AdamOptimizer::fusedParamUpdate(ParamDict& param_dict) -> void
    {
        const auto lr = this->hyper_params.lr;
        const auto epsilon = this->hyper_params.epsilon;
        const auto beta_1 = this->hyper_params.beta_1;
        const auto beta_2 = this->hyper_params.beta_2;

        const auto m_hat_under = (1.F - std::pow(beta_1, this->time));
        const auto v_hat_under = (1.F - std::pow(beta_2, this->time));

#pragma omp parallel for
        for (size_t i = 0; i < param_dict.parmeter->getSize1D(); i++) {
            const auto elem = param_dict.parmeter->storage[i];
            const auto elem_m = param_dict.m->storage[i];
            const auto elem_v = param_dict.v->storage[i];
            const auto m_hat = elem_m / m_hat_under;
            const auto v_hat = elem_v / v_hat_under;

            param_dict.parmeter->storage[i] +=
                -lr * m_hat / (std::sqrt(v_hat) + epsilon);
        }
    }
}  // namespace frien
