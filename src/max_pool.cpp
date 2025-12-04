#include "include/max_pool.hpp"

#include <cassert>
#include <vector>

namespace frien {

    auto MaxPool2D::zeroGrad() -> void
    {
        // No parameters to zero grad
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

        std::vector<size_t> output_shape = {N, H_out, W_out, C};

        if (this->_cached_output &&
            equalRage(output_shape, this->_cached_output->getSize())) {
            // Reuse existing tensor
        } else {
            this->_cached_output =
                make_tensor(output_shape, input->enable_grad);
        }

        this->maxPoolForward(input, this->_cached_output);

        return this->_cached_output;
    }

    auto MaxPool2D::backward(Tensor input) -> Tensor
    {
        Tensor grad_output = input;

        if (!this->_cached_input) {
            return nullptr;
        }

        auto input_sizes = this->_cached_input->getSize();

        if (this->_grad_input &&
            equalRage(input_sizes, this->_grad_input->getSize())) {
            this->_grad_input->zero();
        } else {
            this->_grad_input = make_tensor(input_sizes, false);
            this->_grad_input->zero();
        }

        this->maxPoolBackward(grad_output, this->_grad_input);

        return this->_grad_input;
    }

}  // namespace frien
