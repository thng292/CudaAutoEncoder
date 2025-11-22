#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ranges>
#include <stdexcept>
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
        static constexpr size_t NUM_CHANNELS = 3;
        static constexpr size_t TOTAL_IMAGE_BYTES =
            IMAGE_SIZE * NUM_CHANNELS;  // 3072
        static constexpr size_t NUM_LABEL = 10;
        static constexpr size_t RECORD_SIZE = 1 + TOTAL_IMAGE_BYTES;  // 3073

        struct Row {
            size_t label;
            std::array<uint8_t, TOTAL_IMAGE_BYTES> image;
        };

        std::vector<std::string> labels;

        DatasetSplit<Row> train;
        DatasetSplit<Row> test;

        CIFAR10_Dataset(std::string_view path)
        {
            // Initialize labels
            this->labels = {
                "airplane", "automobile", "bird",  "cat",  "deer",
                "dog",      "frog",       "horse", "ship", "truck"
            };

            // Load training data from 5 batch files
            for (int i = 1; i <= 5; i++) {
                auto batch_file = std::filesystem::path(path) /
                                  ("data_batch_" + std::to_string(i) + ".bin");
                loadBatch(batch_file.string(), this->train.rows);
            }

            // Load test data
            auto test_file = std::filesystem::path(path) / "test_batch.bin";
            loadBatch(test_file.string(), this->test.rows);
        };

       private:
        auto loadBatch(const std::string& filename, std::vector<Row>& target)
            -> void
        {
            std::ifstream file(filename, std::ios::binary);
            if (!file.is_open()) {
                throw std::runtime_error("Could not open file: " + filename);
            }

            // Read until end of file
            while (file.peek() != EOF) {
                Row row;

                // Read label (1 byte)
                uint8_t label_byte;
                file.read(reinterpret_cast<char*>(&label_byte), 1);
                row.label = static_cast<size_t>(label_byte);

                // Read image data (3072 bytes)
                file.read(
                    reinterpret_cast<char*>(row.image.data()),
                    TOTAL_IMAGE_BYTES
                );

                if (file.gcount() == TOTAL_IMAGE_BYTES) {
                    target.push_back(std::move(row));
                }
            }

            file.close();
        }
    };
}  // namespace frien
