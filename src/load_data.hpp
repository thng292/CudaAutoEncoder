#pragma once
#include <cstddef>
#include <cstdint>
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
            // TODO: Delete the below & put your implementation here
            this->train.rows.resize(64);
            this->test.rows.resize(16);
        };
    };
}  // namespace frien
