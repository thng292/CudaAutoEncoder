#include "module.hpp"

namespace frien {
    ModuleList::ModuleList(Container module_list)
        : module_list(std::move(module_list))
    {
    }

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

    auto ModuleList::getPrarams() -> std::vector<Tensor>
    {
        auto res = std::vector<Tensor>();
        for (const auto& layer : this->module_list) {
            res.append_range(layer->getPrarams());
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