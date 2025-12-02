#include <fstream>
#include <iostream>

#include "../src/load_data.hpp"

void save_ppm(
    const frien::CIFAR10_Dataset::Row& row, const std::string& filename
)
{
    std::ofstream file(filename);
    if (!file) {
        std::cerr << "Could not write to " << filename << "\n";
        return;
    }

    file << "P3\n" << 32 << " " << 32 << "\n255\n";

    for (size_t y = 0; y < 32; ++y) {
        for (size_t x = 0; x < 32; ++x) {
            size_t idx = y * 32 + x;
            int r = row.image[idx];
            int g = row.image[idx + 1024];
            int b = row.image[idx + 2048];
            file << r << " " << g << " " << b << " ";
        }
        file << "\n";
    }
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path-to-cifar10-dataset>\n";
        std::cerr << "Example: " << argv[0] << " ./cifar-10-binary";
        return 1;
    }

    try {
        std::cout << "Loading CIFAR-10 dataset from: " << argv[1] << "\n";

        auto dataset = frien::CIFAR10_Dataset(argv[1]);

        // Test 1: Check dataset sizes
        std::cout << "\n=== Test 1: Dataset Sizes ===\n";
        std::cout << "Number of labels: " << dataset.labels.size()
                  << " (expected: 10)\n";
        std::cout << "Training samples: " << dataset.train.rows.size()
                  << " (expected: 50000)\n";
        std::cout << "Test samples: " << dataset.test.rows.size()
                  << " (expected: 10000)\n";

        bool size_ok =
            (dataset.labels.size() == 10 &&
             dataset.train.rows.size() == 50000 &&
             dataset.test.rows.size() == 10000);
        std::cout << "Status: " << (size_ok ? "✓ PASS" : "✗ FAIL") << "\n";

        // Test 2: Check labels
        std::cout << "\n=== Test 2: Class Labels ===\n";
        for (size_t i = 0; i < dataset.labels.size(); i++) {
            std::cout << "  " << i << ": " << dataset.labels[i] << "\n";
        }

        // Test 3: Sample data inspection
        std::cout << "\n=== Test 3: Sample Data Inspection ===\n";
        if (!dataset.train.rows.empty()) {
            const auto& first_sample = dataset.train.rows[0];
            std::cout << "First training sample:\n";
            std::cout << "  Label: " << first_sample.label << " ("
                      << dataset.labels[first_sample.label] << ")\n";
            std::cout << "  Image size: " << first_sample.image.size()
                      << " bytes\n";

            // Show first few pixel values (R channel)
            std::cout << "  First 10 pixels (R channel): ";
            for (int i = 0; i < 10; i++) {
                std::cout << static_cast<int>(first_sample.image[i]) << " ";
            }
            std::cout << "\n";
        }

        // Test 4: Label distribution
        std::cout << "\n=== Test 4: Label Distribution (Training) ===\n";
        std::vector<size_t> label_counts(10, 0);
        for (const auto& row : dataset.train.rows) {
            if (row.label < 10) {
                label_counts[row.label]++;
            }
        }

        for (size_t i = 0; i < label_counts.size(); i++) {
            std::cout << "  " << dataset.labels[i] << ": " << label_counts[i]
                      << " samples\n";
        }

        // Test 5: Dataset iteration
        std::cout << "\n=== Test 5: Dataset Iteration ===\n";
        size_t count = 0;
        for (const auto& row : dataset.train) {
            count++;
            if (count > 3) break;
            std::cout << "  Sample " << count << ": label=" << row.label << " ("
                      << dataset.labels[row.label] << ")\n";
        }

        // Test 6: Export sample images
        std::cout << "\n=== Test 6: Export Sample Images ===\n";
        for (size_t i = 0; i < 5 && i < dataset.train.rows.size(); ++i) {
            std::string filename = "sample_" + std::to_string(i) + "_" +
                                   dataset.labels[dataset.train.rows[i].label] +
                                   ".ppm";
            save_ppm(dataset.train.rows[i], filename);
            std::cout << "  Saved " << filename << "\n";
        }

        std::cout << "\n=== All Tests Completed ===\n";
        std::cout << "Dataset loaded successfully!\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
