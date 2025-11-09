#pragma once
#include <cstdint>
#include <cstddef>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

namespace frien {
    template <typename T>
    struct DatasetSplit : public std::ranges::view_interface<DatasetSplit<T>> {

        std::vector<T> rows;

        [[nodiscard]] auto begin() const -> std::vector<T>::const_iterator
        {
            return this->rows.begin();
        }

        [[nodiscard]] auto end() const -> std::vector<T>::const_iterator
        {
            return this->rows.end();
        }
    };

    class CIFAR10_Dataset {
       public:
        static constexpr size_t IMAGE_WIDTH = 32;
        static constexpr size_t IMAGE_HEIGHT = 32;
        static constexpr size_t IMAGE_SIZE = IMAGE_WIDTH * IMAGE_HEIGHT;
        static constexpr size_t NUM_LABEL = 10;

        struct Row {
            size_t label;
            std::array<uint8_t, IMAGE_SIZE> image;
        };

        std::vector<std::string> labels;

        DatasetSplit<Row> train;
        DatasetSplit<Row> test;

        CIFAR10_Dataset(std::string_view path)
        {
            // TODO
            this->train.rows.resize(64);
            this->test.rows.resize(16);
        };
    };
}  // namespace frien


// struct Batched {
//     std::span<T> dataset_split;
//     size_t batch_size;

//     struct Iterator {
//         std::span<T> batched;
//         size_t batch_size;
//         size_t pos = 0;

//         std::span<T> operator*() const
//         {
//             return batched.subspan(pos, batch_size);
//         }

//         auto operator->() -> std::span<T> { return *this; }

//         auto operator++() -> Iterator&
//         {
//             if (this->pos <= batched.size()) {
//                 this->pos += this->batch_size;
//             }
//             return *this;
//         }

//         auto operator++(int) -> Iterator
//         {
//             Iterator tmp = *this;
//             ++(*this);
//             return tmp;
//         }

//         friend auto operator==(const Iterator& a, const Iterator& b)
//             -> bool
//         {
//             return a.pos == b.pos and
//                    a.batched.data() == b.batched.data() and
//                    a.batched.size() == b.batched.size();
//         };

//         friend auto operator!=(const Iterator& a, const Iterator& b)
//             -> bool
//         {
//             return not(a == b);
//         };
//     };

//     [[nodiscard]] auto begin() const -> Iterator
//     {
//         return {
//             .batched = this->dataset_split,
//             .batch_size = this->batch_size
//         };
//     }

//     [[nodiscard]] auto end() const -> Iterator
//     {
//         return {
//             .batched = this->dataset_split,
//             .batch_size = this->batch_size,
//             .pos = (this->dataset_split.size() / this->batch_size + 1) *
//                    this->batch_size
//         };
//     }
// };
