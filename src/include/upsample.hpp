#pragma once
#include <vector>
#include <fstream>

#include "module.hpp"
#include "tensor.hpp"
#include "utils.hpp"

namespace frien {
    class UpSample2D : public Module {
        Vec2 size; 

       public:
        UpSample2D(Vec2 size);

        auto forward(Tensor input) -> Tensor override;
        auto backward(Tensor input) -> Tensor override;
        auto zeroGrad() -> void override;
        
        auto getPrarams() -> std::vector<Tensor> override;
        
        auto save(std::ofstream& file) const -> size_t override;
        auto load(std::ifstream& file) -> void override;

       private:
        Tensor _cached_input = nullptr;
        Tensor _cached_output = nullptr;
        Tensor _grad_input = nullptr; 

        auto upsampleForward(Tensor input, Tensor output) -> void;
        auto upsampleBackward(Tensor grad_output, Tensor grad_input) -> void;
    };
}  // namespace frien