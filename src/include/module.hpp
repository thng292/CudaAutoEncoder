
#pragma once
#include <array>
#include <cassert>
#include <format>
#include <fstream>
#include <memory>
#include <vector>

#include "tensor.hpp"

namespace frien {
    class Module {
       public:
        Module() = default;
        Module(const Module&) = default;
        Module(Module&&) = default;
        auto operator=(const Module&) -> Module& = default;
        auto operator=(Module&&) -> Module& = default;
        virtual ~Module() = default;
        virtual auto getPrarams() -> std::vector<Tensor>;
        virtual auto forward(Tensor input) -> Tensor = 0;
        virtual auto backward(Tensor input) -> Tensor = 0;
        virtual auto zeroGrad() -> void = 0;
        virtual auto save(std::ofstream& file) const -> size_t = 0;
        virtual auto load(std::ifstream& file) -> void = 0;
    };

    class ModuleList : public Module {
       public:
        using Container = std::vector<std::shared_ptr<Module>>;
        Container module_list;

        ModuleList(Container module_list) : module_list(std::move(module_list))
        {
        }

        auto forward(Tensor input) -> Tensor override
        {
            for (const auto& layer : this->module_list) {
                input = layer->forward(input);
            }
            return input;
        }

        auto backward(Tensor input) -> Tensor override
        {
            for (const auto& layer : this->module_list) {
                input = layer->backward(input);
            }
            return input;
        }

        void zeroGrad() override
        {
            for (const auto& layer : this->module_list) {
                layer->zeroGrad();
            }
        }

        auto getPrarams() -> std::vector<Tensor> override
        {
            auto res = std::vector<Tensor>();
            for (const auto& layer : this->module_list) {
                res.append_range(layer->getPrarams());
            }
            return res;
        }

        auto save(std::ofstream& file) const -> size_t override
        {
            size_t written = 0;
            for (const auto& layer : this->module_list) {
                written += layer->save(file);
            }
            return written;
        }

        void load(std::ifstream& file) override
        {
            for (const auto& layer : this->module_list) {
                layer->load(file);
            }
        }
    };

    template <size_t NDIM>
    class AssertInputSizeModule : public Module {
       public:
        using ContainerType = std::array<size_t, NDIM>;
        ContainerType expected_size_forward;
        ContainerType expected_size_backward;

        AssertInputSizeModule(
            ContainerType expected_size_forward,
            ContainerType expected_size_backward
        )
            : expected_size_forward(expected_size_forward),
              expected_size_backward(expected_size_backward)
        {
        }

        auto forward(Tensor input) -> Tensor override
        {
            assert(
                std::ranges::equal(
                    input->getSize(), this->expected_size_forward
                ) &&
                std::format(
                    "Forward tensor mismatch. Expect {}, got {}",
                    input->getSize(),
                    expected_size_forward
                )
                    .c_str()
            );
        }

        auto backward(Tensor input) -> Tensor override
        {
            assert(
                std::ranges::equal(
                    input->getSize(), this->expected_size_backward
                ) &&
                std::format(
                    "Backward tensor mismatch. Expect {}, got {}",
                    input->getSize(),
                    expected_size_backward
                )
                    .c_str()
            );
        }

        void zeroGrad() override {}

        auto getPrarams() -> std::vector<Tensor> override { return {}; }

        auto save(std::ofstream& file) const -> size_t override { return 0; }
        void load(std::ifstream &file) override {}
    };

}  // namespace frien
