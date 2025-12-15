#include "loss.hpp"

#include <cassert>

#include "utils.hpp"

namespace frien {
    auto MSELoss::forward(Tensor pred, Tensor target) -> float
    {
        ASSERT_RANGE(pred->getSize(), target->getSize());
        assert(pred->grad);
        ASSERT_RANGE(pred->grad->getSize(), target->getSize());

        float loss_val = this->mseKernel(pred, target, pred->grad);

        return loss_val;
    }
}  // namespace frien