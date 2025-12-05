#pragma once
#include "tensor.hpp"

namespace frien {
    struct LossResult {
        float item;   // The scalar loss value (for logging)
        Tensor grad;  // The gradient dL/dPred (for backward pass)
    };

    class MSELoss {
       public:
        auto forward(Tensor pred, Tensor target) -> LossResult;

       private:
        Tensor _grad_buffer = nullptr;

        // Wrapper for kernel implementation
        // Returns the scalar loss value and writes gradient to grad_output
        auto mseKernel(Tensor pred, Tensor target, Tensor grad_output) -> float;
    };
}  // namespace frien