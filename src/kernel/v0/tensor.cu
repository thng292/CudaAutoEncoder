#include <cstdio>
#include <cstddef>

namespace frien {

    float* alloc_tensor_storage(size_t numel) {
        return new float[numel];
    }

    void free_tensor_storage(float* ptr) {
        if (ptr) {
            delete[] ptr;
        }
    }

} // namespace frien