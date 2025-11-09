
#pragma once
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>

namespace frien {
    struct Tensor_;

    using Tensor = std::shared_ptr<Tensor_>;

    struct Tensor_ {
        size_t ndim;
        std::unique_ptr<float> storage;
        std::unique_ptr<size_t[]> strides;
        std::unique_ptr<size_t[]> sizes;

        [[nodiscard]] auto get(std::span<size_t> idx) const
            -> float;

        [[nodiscard]] auto getSize() const -> std::span<size_t>
        {
            return {this->sizes.get(), this->ndim};
        }

        [[nodiscard]] auto getStrides() const -> std::span<size_t>
        {
            return {this->strides.get(), this->ndim};
        }

        friend auto make_tensor(std::span<const size_t> sizes, float* storage) -> Tensor;
        friend auto make_tensor(std::initializer_list<size_t> sizes, float* storage) -> Tensor;
       private:
        // Alloc if null else copy
        Tensor_(std::span<const size_t> sizes, float* storage = nullptr);
    };

    auto make_tensor(std::span<const size_t> sizes, float* storage = nullptr)
        -> Tensor
    {
        return std::make_shared<Tensor_>(Tensor_(sizes, storage));
    }


    auto make_tensor(std::initializer_list<size_t> sizes, float* storage = nullptr)
        -> Tensor
    {
        return std::make_shared<Tensor_>(Tensor_(sizes, storage));
    }
};  // namespace frien
