#pragma once
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <span>
#include <vector>
#include <algorithm> // Thêm thư viện này để dùng std::fill, std::copy
#include <stdexcept> // Thêm để ném ngoại lệ nếu cần

namespace frien {
    struct Tensor_;

    using Tensor = std::shared_ptr<Tensor_>;

    struct Tensor_ {
        size_t ndim;
        std::unique_ptr<float> storage;
        Tensor grad;
        bool enable_grad;
        std::unique_ptr<size_t[]> strides;  // https://docs.pytorch.org/docs/stable/generated/torch.Tensor.stride.html#torch-tensor-stride
        std::unique_ptr<size_t[]> sizes;

        [[nodiscard]] auto get(std::span<size_t> idx) const -> float
        {
            if (idx.size() != this->ndim) {
                return 0.0f; 
            }
            
            size_t offset = 0;
            for (size_t i = 0; i < this->ndim; ++i) {
                offset += idx[i] * this->strides[i];
            }
            return this->storage.get()[offset];
        }

        [[nodiscard]] auto getSize() const -> std::span<size_t>
        {
            return {this->sizes.get(), this->ndim};
        }

        [[nodiscard]] auto getStrides() const -> std::span<size_t>
        {
            return {this->strides.get(), this->ndim};
        }

        auto zero() -> void
        {
            size_t numel = 1;
            for (size_t i = 0; i < this->ndim; ++i) numel *= this->sizes[i];
            
            std::fill(this->storage.get(), this->storage.get() + numel, 0.0f);
        }

        auto zeroGrad() -> void
        {
            if (this->grad != nullptr) {
                this->grad->zero();
            }
        }

        auto freeStorage(float* storage_ptr) -> void
        {
            if (storage_ptr != nullptr) {
                delete[] storage_ptr;
            }
        }

        auto save(std::ofstream& file) const -> void
        {
             if (!file.is_open()) return;

             file.write(reinterpret_cast<const char*>(&ndim), sizeof(ndim));
             file.write(reinterpret_cast<const char*>(sizes.get()), ndim * sizeof(size_t));
             file.write(reinterpret_cast<const char*>(&enable_grad), sizeof(enable_grad));

             size_t numel = 1;
             for(size_t i = 0; i < ndim; ++i) numel *= sizes[i];
             file.write(reinterpret_cast<const char*>(storage.get()), numel * sizeof(float));
        }

        auto load(std::ifstream& file) -> void
        {
            if (!file.is_open()) return;

            file.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));

            sizes = std::make_unique<size_t[]>(ndim);
            file.read(reinterpret_cast<char*>(sizes.get()), ndim * sizeof(size_t));

            strides = std::make_unique<size_t[]>(ndim);
            size_t numel = 1;
            size_t current_stride = 1;
            if (ndim > 0) {
                for (long i = ndim - 1; i >= 0; --i) {
                    strides[i] = current_stride;
                    current_stride *= sizes[i];
                    numel *= sizes[i];
                }
            }

            file.read(reinterpret_cast<char*>(&enable_grad), sizeof(enable_grad));

            float* new_data = new float[numel];
            file.read(reinterpret_cast<char*>(new_data), numel * sizeof(float));

            float* old_ptr = storage.release(); 
            freeStorage(old_ptr);               
            storage.reset(new_data);           

            grad = nullptr; 
        }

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
            std::span<const size_t> input_sizes,
            bool enable_grad = false,
            float* input_storage = nullptr  
        )
        {
            this->ndim = input_sizes.size();
            this->enable_grad = enable_grad;

            this->sizes = std::make_unique<size_t[]>(this->ndim);
            this->strides = std::make_unique<size_t[]>(this->ndim);

            size_t numel = 1;
            if (this->ndim > 0) {
                for (size_t i = 0; i < this->ndim; ++i) {
                    this->sizes[i] = input_sizes[i];
                }

                size_t current_stride = 1;
                for (long i = this->ndim - 1; i >= 0; --i) {
                    this->strides[i] = current_stride;
                    current_stride *= this->sizes[i];
                    numel *= this->sizes[i];
                }
            }

            float* raw_ptr = new float[numel];
            if (input_storage != nullptr) {
                std::copy(input_storage, input_storage + numel, raw_ptr);
            } else {
                std::fill(raw_ptr, raw_ptr + numel, 0.0f);
            }
            this->storage.reset(raw_ptr);

            if (enable_grad) {
                std::vector<size_t> size_vec(this->sizes.get(), this->sizes.get() + this->ndim);
                this->grad = Tensor_::make(size_vec, false, nullptr);
            } else {
                this->grad = nullptr;
            }
        }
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
        return Tensor_::make(size_vec, enable_grad, storage);
    }

