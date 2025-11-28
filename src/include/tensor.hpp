
#pragma once
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <ranges>
#include <span>

namespace frien {
    struct Tensor_;

    using Tensor = std::shared_ptr<Tensor_>;

    struct Tensor_ {
        size_t ndim;
        std::unique_ptr<float[]> storage;
        Tensor grad;
        bool enable_grad;
        // std::unique_ptr<size_t[]> strides;  //
        // https://docs.pytorch.org/docs/stable/generated/torch.Tensor.stride.html#torch-tensor-stride
        std::unique_ptr<size_t[]> sizes;

        [[nodiscard]] auto get(std::span<size_t> idxs) const -> size_t
        {
            assert(idxs.size() == this->ndim);
            size_t res = 0;
            for (int i = 0; i < this->ndim; i++) {
                res += idxs[i] * this->sizes[i];
            }
            return res;
        }

        [[nodiscard]] auto getSize1D() const -> size_t
        {
            size_t size = 1;
            for (size_t i = 0; i < this->ndim; i++) {
                size *= this->sizes[i];
            }
            return size;
        }

        [[nodiscard]] auto getStorage() const -> std::span<float>
        {
            return {this->storage.get(), this->getSize1D()};
        }

        [[nodiscard]] auto getSize() const -> std::span<size_t>
        {
            return {this->sizes.get(), this->ndim};
        }

        // [[nodiscard]] auto getStrides() const -> std::span<size_t>
        // {
        //     return {this->strides.get(), this->ndim};
        // }

        [[nodiscard]] auto copy() const -> Tensor;  // TODO

        auto zero() -> void;  // TODO

        auto zeroGrad() -> void
        {
            if (this->grad != nullptr) {
                this->grad->zero();
            }
        }

        static auto freeStorage(float* storage) -> void;  // TODO
        auto save(std::ofstream) const -> void;           // TODO
        auto load(std::ifstream) -> void;                 // TODO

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
