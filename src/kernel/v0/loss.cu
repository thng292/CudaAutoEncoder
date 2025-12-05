#include <omp.h>

#include "loss.hpp"

namespace frien {

    auto MSELoss::mseKernel(Tensor pred, Tensor target, Tensor grad_output)
        -> float
    {
        float* p_data = pred->storage.get();
        float* t_data = target->storage.get();
        float* g_data = grad_output->storage.get();

        size_t numel = pred->getSize1D();
        double sum_sq_error = 0.0;
        float scale = 2.0f / static_cast<float>(numel);

#pragma omp parallel for reduction(+ : sum_sq_error)
        for (size_t i = 0; i < numel; ++i) {
            float diff = p_data[i] - t_data[i];
            sum_sq_error += diff * diff;
            g_data[i] = diff * scale;
        }

        return static_cast<float>(sum_sq_error / static_cast<double>(numel));
    }

}  // namespace frien