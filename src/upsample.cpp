#include "upsample.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

namespace frien {

    UpSample2D::UpSample2D(Vec2 size) : size(size) {}

    auto UpSample2D::zeroGrad() -> void {}

    auto UpSample2D::getPrarams() const -> std::vector<Tensor> { return {}; }

    auto UpSample2D::save(std::ofstream& file) const -> size_t { return 0; }

    void UpSample2D::load(std::ifstream& file) {}

    auto UpSample2D::forward(Tensor input) -> Tensor
    {
        assert(input->ndim == 4);

        this->_cached_input = input;

        auto in_size = input->getSize();
        size_t N = in_size[0];
        size_t H_in = in_size[1];
        size_t W_in = in_size[2];
        size_t C = in_size[3];

        size_t H_out = H_in * this->size.y;
        size_t W_out = W_in * this->size.x;

        std::vector<size_t> output_shape = {N, H_out, W_out, C};

        if (this->_cached_output &&
            equalRage(output_shape, this->_cached_output->getSize())) {
        } else {
            this->_cached_output =
                make_tensor(output_shape, input->enable_grad);
        }

        this->upsampleForward(input, this->_cached_output);

        return this->_cached_output;
    }

    auto UpSample2D::backward(Tensor input) -> Tensor
    {
        Tensor grad_output = input;

        auto out_size = grad_output->getSize();
        size_t N = out_size[0];
        size_t H_out = out_size[1];
        size_t W_out = out_size[2];
        size_t C = out_size[3];

        size_t H_in = H_out / this->size.y;
        size_t W_in = W_out / this->size.x;

        std::vector<size_t> in_shape = {N, H_in, W_in, C};

        if (this->_grad_input &&
            equalRage(in_shape, this->_grad_input->getSize())) {
            this->_grad_input->zero();
        } else {
            this->_grad_input = make_tensor(in_shape, false);
            this->_grad_input->zero();
        }

        this->upsampleBackward(grad_output, this->_grad_input);

        return this->_grad_input;
    }

}  // namespace frien