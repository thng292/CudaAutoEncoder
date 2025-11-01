
#include <cstddef>
#include <span>

class Tensor {
    std::span<float> storage;
    size_t xx = 0;
    size_t yy = 0;
    size_t zz = 0;

public:
Tensor(size_t size);
Tensor(std::span<float> storage);
~Tensor();

auto get(size_t x, size_t y = 0, size_t z = 0) -> float {
    return storage[x + y + z];
}
};
