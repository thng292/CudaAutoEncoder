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
        virtual auto backward(Tensor input) -> Tensor = 0;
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

        auto backward(Tensor input) -> Tensor override;

        auto zeroGrad() -> void override;

        auto getPrarams() const -> std::vector<Tensor> override;

        auto save(std::ofstream& file) const -> size_t override;

        void load(std::ifstream& file) override;
    };

    template <size_t NDIM>
    class AssertInputSizeModule : public Module {
       public:
        using ContainerType = std::array<size_t, NDIM>;
        ContainerType expected_size_forward;

        AssertInputSizeModule(ContainerType expected_size_forward)
            : expected_size_forward(expected_size_forward)
        {
        }

        auto forward(Tensor input) -> Tensor override
        {
            if (!equalRage(input->getSize(), this->expected_size_forward)) {
                std::cerr << "Forward tensor mismatch. Expect: "
                          << formatRange(expected_size_forward)
                          << " got: " << formatRange(input->getSize()) << ".\n";
                assert(false);
            }
            return input;
        }

        auto backward(Tensor input) -> Tensor override
        {
            if (!equalRage(input->getSize(), this->expected_size_forward)) {
                std::cerr << "Backward tensor mismatch. Expect: "
                          << formatRange(expected_size_forward)
                          << " got: " << formatRange(input->getSize()) << ".\n";
                assert(false);
            }
            return input;
        }

        void zeroGrad() override {}

        auto getPrarams() const -> std::vector<Tensor> override { return {}; }

        auto save(std::ofstream& file) const -> size_t override { return 0; }

        void load(std::ifstream& file) override {}
    };

}  // namespace frien
