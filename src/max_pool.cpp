#include "include/max_pool.hpp"
#include <vector>

namespace frien {

auto MaxPool2D::zeroGrad() -> void {
    // No parameters to zero grad
}

auto MaxPool2D::getPrarams() -> std::vector<Tensor> {
    return {};
}

auto MaxPool2D::save(std::ofstream& file) const -> size_t {
    (void)file;
    return 0;
}

auto MaxPool2D::load(std::ifstream& file) -> void {
    (void)file;
    // No parameters to load
}

} // namespace frien

