#pragma once
#include <array>
#include <cassert>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

#include "tensor.hpp"
#include "utils.hpp"

namespace frien {
    class Module {
       public:
        Module() = default;
        Module(const Module&) = default;
        Module(Module&&) = default;
        auto operator=(const Module&) -> Module& = default;
        auto operator=(Module&&) -> Module& = default;
        virtual ~Module() = default;
        virtual auto getPrarams() const -> std::vector<Tensor> = 0;
        virtual auto forward(Tensor input) -> Tensor = 0;
        virtual auto backward() -> void = 0;
        virtual auto zeroGrad() -> void = 0;
        virtual auto save(std::ofstream& file) const -> size_t = 0;
        virtual auto load(std::ifstream& file) -> void = 0;
    };

    class ModuleList : public Module {
       public:
        using Container = std::vector<std::shared_ptr<Module>>;
        Container module_list;

        ModuleList(Container module_list);

        auto forward(Tensor input) -> Tensor override;

        auto backward() -> void override;

        auto zeroGrad() -> void override;

        auto getPrarams() const -> std::vector<Tensor> override;

        auto save(std::ofstream& file) const -> size_t override;

        void load(std::ifstream& file) override;
    };

    template <size_t NDIM>
    class AssertInputSizeModule : public Module {
        Tensor _cached_input = nullptr;

       public:
        using ContainerType = std::array<size_t, NDIM>;
        ContainerType expected_size_forward;

        AssertInputSizeModule(ContainerType expected_size_forward)
            : expected_size_forward(expected_size_forward)
        {
        }

        auto forward(Tensor input) -> Tensor override
        {
            ASSERT_RANGE(input->getSize(), this->expected_size_forward);
            this->_cached_input = input;
            return input;
        }

        auto backward() -> void override
        {
            ASSERT_RANGE(
                this->_cached_input->grad->getSize(),
                this->expected_size_forward
            );
        }

        void zeroGrad() override {}

        auto getPrarams() const -> std::vector<Tensor> override { return {}; }

        auto save(std::ofstream& file) const -> size_t override { return 0; }

        void load(std::ifstream& file) override {}
    };

}  // namespace frien
