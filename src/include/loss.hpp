#pragma once
#include "tensor.hpp"

namespace frien {
    class MSELoss {
       public:
        auto forward(Tensor pred, Tensor target) -> float;

       private:
        Tensor _grad_buffer = nullptr;

        // Wrapper for kernel implementation
        // Returns the scalar loss value and writes gradient to grad_output
        auto mseKernel(Tensor pred, Tensor target, Tensor grad_output) -> float;
    };
}  // namespace frien