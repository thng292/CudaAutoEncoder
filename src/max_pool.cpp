#include "include/max_pool.hpp"

#include <cassert>
#include <vector>

namespace frien {

    auto MaxPool2D::zeroGrad() -> void
    {
        if (this->_cached_output) {
            this->_cached_output->zeroGrad();
        }
    }

    auto MaxPool2D::getPrarams() const -> std::vector<Tensor> { return {}; }

    auto MaxPool2D::save(std::ofstream& file) const -> size_t
    {
        (void)file;
        return 0;
    }

    auto MaxPool2D::load(std::ifstream& file) -> void
    {
        (void)file;
        // No parameters to load
    }

    auto MaxPool2D::forward(Tensor input) -> Tensor
    {
        assert(input->ndim == 4);
        this->_cached_input = input;

        auto input_sizes = input->getSize();
        size_t H = input_sizes[1];
        size_t W = input_sizes[2];

        // Basic validity assertions for parameters
        assert(this->size.y >= 1 && this->size.x >= 1);
        assert(this->stride >= 1);
        // Valid pooling (no padding): windows must fit
        assert(H >= this->size.y && W >= this->size.x);

        size_t N = input_sizes[0];
        size_t C = input_sizes[3];
        size_t H_out = (H - this->size.y) / this->stride + 1;
        size_t W_out = (W - this->size.x) / this->stride + 1;

        auto output_shape = std::array{N, H_out, W_out, C};

        if (not this->_cached_output) {
            // Skip random filling, man I should have another interface for this
            // case
            this->_cached_output = make_tensor(output_shape, false);
            this->_cached_output->toDevice(Device::CUDA);
            if (this->_cached_output->enable_grad == false) {
                this->_cached_output->enable_grad = true;
                this->_cached_output->grad =
                    make_tensor(this->_cached_output->getSize());
                this->_cached_output->grad->toDevice(Device::CUDA);
            }
        }

        this->maxPoolForward(input, this->_cached_output);

        return this->_cached_output;
    }

    auto MaxPool2D::backward() -> void
    {
        Tensor grad_output = this->_cached_output->grad;
        if (not this->_cached_input->enable_grad) {
            return;
        }

        assert(this->_cached_input->grad);

        this->maxPoolBackward(grad_output, this->_cached_input->grad);
    }

}  // namespace frien
