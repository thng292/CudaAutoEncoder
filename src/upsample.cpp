#include "upsample.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

namespace frien {

    UpSample2D::UpSample2D(Vec2 size) : size(size) {}

    auto UpSample2D::zeroGrad() -> void
    {
        if (this->_cached_output) {
            this->_cached_output->zeroGrad();
        }
    }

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

        auto output_shape = std::array{N, H_out, W_out, C};

        if (not this->_cached_output) {
            this->_cached_output = make_tensor(output_shape, false);
            this->_cached_output->toDevice(Device::CUDA);
            if (this->_cached_output->enable_grad == false) {
                this->_cached_output->enable_grad = true;
                this->_cached_output->grad =
                    make_tensor(this->_cached_output->getSize());
                this->_cached_output->grad->toDevice(Device::CUDA);
            }
        }

        this->upsampleForward(input, this->_cached_output);

        return this->_cached_output;
    }

    auto UpSample2D::backward() -> void
    {
        if (not this->_cached_input->enable_grad) {
            return;
        }

        this->upsampleBackward(
            this->_cached_output->grad, this->_cached_input->grad
        );
    }

}  // namespace frien