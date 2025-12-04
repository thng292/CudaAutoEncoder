#include "module.hpp"

namespace frien {
    ModuleList::ModuleList(Container module_list) : module_list(module_list) {}

    auto ModuleList::forward(Tensor input) -> Tensor
    {
        for (const auto& layer : this->module_list) {
            input = layer->forward(input);
        }
        return input;
    }

    auto ModuleList::backward(Tensor input) -> Tensor
    {
        for (const auto& layer : this->module_list) {
            input = layer->backward(input);
        }
        return input;
    }

    auto ModuleList::zeroGrad() -> void
    {
        for (const auto& layer : this->module_list) {
            layer->zeroGrad();
        }
    }

    auto ModuleList::getPrarams() const -> std::vector<Tensor>
    {
        auto res = std::vector<Tensor>();
        for (const auto& layer : this->module_list) {
            const auto params = layer->getPrarams();
            res.insert(res.end(), params.begin(), params.end());
        }
        return res;
    }

    auto ModuleList::save(std::ofstream& file) const -> size_t
    {
        size_t written = 0;
        for (const auto& layer : this->module_list) {
            written += layer->save(file);
        }
        return written;
    }

    void ModuleList::load(std::ifstream& file)
    {
        for (const auto& layer : this->module_list) {
            layer->load(file);
        }
    }
}  // namespace frien