
#pragma once
#include <array>
#include <cassert>
#include <format>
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
        virtual auto forward(Tensor input) -> Tensor = 0;
        virtual auto backward(Tensor input) -> Tensor = 0;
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
                input->ndim == this->expected_size_forward.size() &&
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
                input->ndim == this->expected_size_backward.size() &&
                std::ranges::equal(
                    input->getSize(), this->expected_size_backward
                ) &&
                std::format(
                    "Backward tensor wrong dimension. Expect {}, got {}",
                    input->getSize(),
                    expected_size_backward
                )
                    .c_str()
            );
        }
    };

}  // namespace frien
