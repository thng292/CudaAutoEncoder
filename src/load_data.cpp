#include "load_data.hpp"

namespace frien {

    void read_cifar10_batch(
        const std::filesystem::path& filepath,
        std::vector<CIFAR10_Dataset::Row>& rows
    )
    {
        std::ifstream file(filepath, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error(
                "Failed to open file: " + filepath.string()
            );
        }

        std::vector<uint8_t> buffer(CIFAR10_Dataset::RECORD_SIZE);

        while (file.read(
            reinterpret_cast<char*>(buffer.data()), CIFAR10_Dataset::RECORD_SIZE
        )) {
            CIFAR10_Dataset::Row row;
            row.label = static_cast<size_t>(buffer[0]);

            // Use ranges and views for cleaner copy
            auto image_data = buffer | std::views::drop(1);
            std::ranges::copy(image_data, row.image.begin());

            rows.push_back(std::move(row));
        }
    }

    CIFAR10_Dataset::CIFAR10_Dataset(std::string_view path)
    {
        std::filesystem::path base_path(path);
        std::filesystem::path data_path = base_path;

        // Logic to find the correct directory
        auto candidates = {
            base_path,
            base_path / "cifar-10-batches-bin",
            base_path / "cifar-10-binary" / "cifar-10-batches-bin"
        };

        bool found = false;
        for (const auto& p : candidates) {
            if (std::filesystem::exists(p / "data_batch_1.bin")) {
                data_path = p;
                found = true;
                break;
            }
        }

        if (!found) {
            std::cerr << "Warning: Could not find data_batch_1.bin in common "
                         "locations. Trying: "
                      << data_path << "\n";
        }

        // Read labels from batches.meta.txt
        std::filesystem::path meta_path = data_path / "batches.meta.txt";
        std::ifstream meta_file(meta_path);
        if (meta_file.is_open()) {
            std::string line;
            while (std::getline(meta_file, line)) {
                if (!line.empty()) {
                    labels.push_back(line);
                }
            }
        } else {
            std::cerr << "Warning: Could not open " << meta_path
                      << ". Using default labels.\n";
            labels = {
                "airplane",
                "automobile",
                "bird",
                "cat",
                "deer",
                "dog",
                "frog",
                "horse",
                "ship",
                "truck"
            };
        }

        // Read training batches
        // data_batch_1.bin ... data_batch_5.bin
        for (int i : std::views::iota(1, 6)) {
            std::string filename = "data_batch_" + std::to_string(i) + ".bin";
            read_cifar10_batch(data_path / filename, train.rows);
        }

        // Read test batch
        read_cifar10_batch(data_path / "test_batch.bin", test.rows);
    }

}  // namespace frien
