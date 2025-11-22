
#pragma once
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <span>

namespace frien {
    struct Tensor_;

    using Tensor = std::shared_ptr<Tensor_>;

    struct Tensor_ {
        size_t ndim;
        std::unique_ptr<float> storage;
        Tensor grad;
        bool enable_grad;
        std::unique_ptr<size_t[]>
            strides;  // https://docs.pytorch.org/docs/stable/generated/torch.Tensor.stride.html#torch-tensor-stride
        std::unique_ptr<size_t[]> sizes;

        [[nodiscard]] auto get(std::span<size_t> idx) const -> float;  // TODO

        [[nodiscard]] auto getSize() const -> std::span<size_t>
        {
            return {this->sizes.get(), this->ndim};
        }

        [[nodiscard]] auto getStrides() const -> std::span<size_t>
        {
            return {this->strides.get(), this->ndim};
        }

        auto zero() -> void;  // TODO

        auto zeroGrad() -> void
        {
            if (this->grad != nullptr) {
                this->grad->zero();
            }
        }

        auto freeStorage(float* storage) -> void;  // TODO
        auto save(std::ofstream) const -> void;    // TODO
        auto load(std::ifstream) -> void;          // TODO

        ~Tensor_()
        {
            auto* ptr = this->storage.release();
            freeStorage(ptr);
        }

        static auto make(
            std::span<const size_t> sizes,
            bool enable_grad = false,
            float* storage = nullptr
        ) -> Tensor
        {
            return std::shared_ptr<Tensor_>(
                new Tensor_(sizes, enable_grad, storage)
            );
        }

       private:
        Tensor_(
            std::span<const size_t> sizes,
            bool enable_grad = false,
            float* storage = nullptr  // Alloc if null else copy
        );                            // TODO
    };

    auto make_tensor(
        std::span<const size_t> sizes,
        bool enable_grad = false,
        float* storage = nullptr
    ) -> Tensor
    {
        return Tensor_::make(sizes, enable_grad, storage);
    }

    auto make_tensor(
        std::initializer_list<size_t> sizes,
        bool enable_grad = false,
        float* storage = nullptr
    ) -> Tensor
    {
        return Tensor_::make(sizes, enable_grad, storage);
    }

};  // namespace frien
