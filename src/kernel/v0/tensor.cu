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

    auto Tensor_::toDevice(Device device) -> void {}

}  // namespace frien