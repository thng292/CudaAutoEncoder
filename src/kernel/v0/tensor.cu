#include <cstddef>
#include <cstdio>

#include "tensor.hpp"

namespace frien {

    float* alloc_tensor_storage(size_t numel) { return new float[numel]; }

    void free_tensor_storage(float* ptr)
    {
        if (ptr) {
            delete[] ptr;
        }
    }

    auto Tensor_::toDevice(Device device) -> void { this->device = device; }

    auto Tensor_::zero() -> void
    {
        size_t numel = this->getSize1D();
        std::fill(this->storage.get(), this->storage.get() + numel, 0.0f);
    }

}  // namespace frien