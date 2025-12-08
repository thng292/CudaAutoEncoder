#include "tensor.hpp"

#include <algorithm>  // std::copy, std::fill
#include <cstring>    // std::memcpy
#include <random>
#include <vector>

#include "utils.hpp"

namespace frien {

    float* alloc_tensor_storage(size_t numel);
    
    void free_tensor_storage(float* ptr);

    Tensor_::Tensor_(
        std::span<const size_t> input_sizes,
        bool enable_grad,
        float* input_storage
    )
    {
        this->ndim = input_sizes.size();
        this->enable_grad = enable_grad;

        this->sizes = std::make_unique<size_t[]>(this->ndim);
        size_t numel = 1;

        for (size_t i = 0; i < this->ndim; ++i) {
            this->sizes[i] = input_sizes[i];
            numel *= input_sizes[i];
        }

        float* raw_ptr = alloc_tensor_storage(numel);

        if (input_storage != nullptr) {
            std::copy(input_storage, input_storage + numel, raw_ptr);
        } else {
            if (enable_grad) {
                std::random_device rd;
                std::mt19937 mt(rd());

                std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

                for (size_t i = 0; i < numel; ++i) {
                    raw_ptr[i] = dist(mt);
                }
            } else {
                // ---> Nếu không tính grad (Input/Target/Buffer) -> Fill 0
                std::fill(raw_ptr, raw_ptr + numel, 0.0f);
            }
        }

        this->storage.reset(raw_ptr);

        if (enable_grad) {
            this->grad = Tensor_::make(this->getSize(), false, nullptr);
        } else {
            this->grad = nullptr;
        }
    }

    auto Tensor_::copy() const -> Tensor
    {
        return Tensor_::make(
            this->getSize(), this->enable_grad, this->storage.get()
        );
    }

    auto Tensor_::copyFrom(Tensor from) const -> void
    {
        assert(equalRange(this->getSize(), from->getSize()));
        std::ranges::copy(from->getStorage(), this->storage.get());
    }

    auto Tensor_::zero() -> void
    {
        size_t numel = this->getSize1D();
        std::fill(this->storage.get(), this->storage.get() + numel, 0.0f);
    }

    auto Tensor_::freeStorage(float* storage) -> void
    {
        if (storage != nullptr) {
            free_tensor_storage(storage);
        }
    }

    auto Tensor_::save(std::ofstream& file) const -> size_t
    {
        if (!file.is_open()) return 0;
        size_t written = 0;

        file.write(
            reinterpret_cast<const char*>(&this->ndim), sizeof(this->ndim)
        );
        written += sizeof(this->ndim);
        file.write(
            reinterpret_cast<const char*>(this->sizes.get()),
            this->ndim * sizeof(size_t)
        );
        written += this->ndim * sizeof(size_t);
        file.write(
            reinterpret_cast<const char*>(&this->enable_grad),
            sizeof(this->enable_grad)
        );
        written += sizeof(this->enable_grad);

        size_t numel = this->getSize1D();
        file.write(
            reinterpret_cast<const char*>(this->storage.get()),
            numel * sizeof(float)
        );

        written += numel * sizeof(float);
        return written;
    }

    auto Tensor_::load(std::ifstream& file) -> void
    {
        if (!file.is_open()) return;

        size_t loaded_ndim;
        file.read(reinterpret_cast<char*>(&loaded_ndim), sizeof(loaded_ndim));
        this->ndim = loaded_ndim;

        this->sizes = std::make_unique<size_t[]>(loaded_ndim);
        file.read(
            reinterpret_cast<char*>(this->sizes.get()),
            loaded_ndim * sizeof(size_t)
        );

        file.read(
            reinterpret_cast<char*>(&this->enable_grad),
            sizeof(this->enable_grad)
        );

        size_t numel = 1;
        for (size_t i = 0; i < this->ndim; ++i) {
            numel *= this->sizes[i];
        }

        float* old_ptr = this->storage.release();
        freeStorage(old_ptr);

        float* new_data = alloc_tensor_storage(numel);
        file.read(reinterpret_cast<char*>(new_data), numel * sizeof(float));

        this->storage.reset(new_data);

        if (this->enable_grad) {
            std::vector<size_t> sizes_vec(
                this->sizes.get(), this->sizes.get() + this->ndim
            );
            this->grad = Tensor_::make(sizes_vec, false, nullptr);
        } else {
            this->grad = nullptr;
        }
    }

}  // namespace frien
