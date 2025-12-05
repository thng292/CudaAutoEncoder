#include "loss.hpp"

#include <cassert>

#include "utils.hpp"

namespace frien {
    auto MSELoss::forward(Tensor pred, Tensor target) -> LossResult
    {
        assert(equalRage(pred->getSize(), target->getSize()));

        // Allocate gradient buffer if needed or reuse existing one
        if (this->_grad_buffer &&
            equalRage(this->_grad_buffer->getSize(), pred->getSize())) {
            // Reuse
        } else {
            this->_grad_buffer = make_tensor(pred->getSize(), false);
        }

        float loss_val = this->mseKernel(pred, target, this->_grad_buffer);

        return LossResult{.item = loss_val, .grad = this->_grad_buffer};
    }
}  // namespace frien