#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <ranges>
#include <vector>

#include "adam.hpp"
#include "args_parser.hpp"
#include "convolution.hpp"
#include "load_data.hpp"
#include "logging.hpp"
#include "max_pool.hpp"
#include "module.hpp"
#include "tensor.hpp"
#include "upsample.hpp"
#include "utils.hpp"

// input_size = (32, 32, 3)
// input_image = Input(shape=input_size)
// # Encoder
// x = Conv2D(256, (3, 3), activation='relu', padding='same')(input_image)
// x = MaxPooling2D((2, 2), padding='same')(x)
// x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
// encoded = MaxPooling2D((2, 2), padding='same', name='encoded_layer')(x)
// # Decoder
// x = Conv2D(128, (3, 3), activation='relu', padding='same')(encoded)
// x = UpSampling2D((2, 2))(x)
// x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
// x = UpSampling2D((2, 2))(x)

using frien::Tensor;

class AutoEncoder : public frien::ModuleList {
   public:
    AutoEncoder()
        : frien::ModuleList(
              {std::make_shared<frien::ModuleList>(frien::ModuleList::Container{
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 32, 32, 3})
                   ),
                   std::make_shared<frien::Convolution>(256, frien::Vec2{3, 3}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 32, 32, 256})
                   ),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 16, 16, 256})
                   ),
                   std::make_shared<frien::Convolution>(128, frien::Vec2{3, 3}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 16, 16, 128})
                   ),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 8, 8, 128})
                   ),
               }),
               std::make_shared<frien::ModuleList>(frien::ModuleList::Container{
                   std::make_shared<frien::Convolution>(128, frien::Vec2{3, 3}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 8, 8, 128})
                   ),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 16, 16, 128})
                   ),
                   std::make_shared<frien::Convolution>(128, frien::Vec2{3, 3}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 16, 16, 3})
                   ),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 32, 32, 256})
                   ),
                   std::make_shared<frien::Convolution>(3, frien::Vec2{3, 3}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>({32, 32, 32, 3})
                   ),
               })}
          )
    {
    }
};

struct ProcessedBatch {
    Tensor images;
};

// auto toBatchedTensor(
//     frien::chunk_view<frien::DatasetSplit<frien::CIFAR10_Dataset::Row>>& row
// ) -> ProcessedBatch
// {
//     // TODO: Convert to tensor and normalize
//     return {};
// }

struct LossResult {
    float for_display;
    Tensor loss;
};

auto mseLoss(Tensor prediction, Tensor groundTruth) -> LossResult
{
    // TODO
    return {.for_display = 0, .loss = prediction};
}

auto main(int argc, char** argv) -> int
{
    auto arg_parser = frien::CLArgsParser{};
    arg_parser.addArg({
        .name = "data-path",
        .description = "Path to CIFAR10 dataset",
    });
    arg_parser.addOption({
        .name = "batch-size",
        .description = "Training batch size",
        .default_ = "32",
    });
    arg_parser.addOption({
        .name = "epoch",
        .description = "Num epoch",
        .default_ = "20",
    });
    arg_parser.addOption({
        .name = "checkpoint-path",
        .description = "Where to save checkpoint",
    });
    arg_parser.addOption({
        .name = "log-level",
        .description =
            "Log level: DEBUG{0}, INFO{1}, WARNING{2}, ERROR{3}, CRITICAL{4}",
        .default_ = "1",
    });

    try {
        const auto args = arg_parser.parse(argc, argv);

        Logger::SetLogLevel(
            std::vector{
                LogLevel::DEBUG,
                LogLevel::INFO,
                LogLevel::WARNING,
                LogLevel::ERROR,
                LogLevel::CRITICAL,
            }
                .at(frien::to_int<size_t>(args.at("log-level")).value())
        );

        LogInfo("Readed args:");
        for (auto arg : args) {
            LogInfo("{}: {}", arg.first, arg.second);
        }

        const auto num_epoch = frien::to_int<size_t>(args.at("epoch")).value();
        const auto batch_size =
            frien::to_int<size_t>(args.at("batch-size")).value();

        LogInfo("Reading data");
        auto dataset = frien::CIFAR10_Dataset(args.at("data-path"));
        LogInfo("Train size: {}", dataset.train.size());
        LogInfo("Test  size: {}", dataset.test.size());
        // assert(dataset.labels.size() == 10);
        // assert(dataset.train.size() == 50'000);
        // assert(dataset.test.size() == 10'000);

        auto batched_train =
            dataset.train | frien::chunk(batch_size) |
            std::views::transform([](const auto& batch) -> ProcessedBatch {
                // TODO
                // R...G...B... -> RGB RGB ... RGB
                // Normalize in range [0, 1]
                //
                return {};
            });

        LogInfo("Init: model");
        auto model = AutoEncoder();
        LogInfo("Init: optimizer");
        auto optimizer = frien::AdamOptimizer(
            {std::shared_ptr<frien::Module>(&model)}, {.lr = 1e-4}
        );

        LogInfo("Init: training");
        using Milis = std::chrono::milliseconds;
        size_t num_batches = (dataset.train.size() - 1) / batch_size + 1;
        size_t current_batches = 0;
        auto forward_time = Milis(0);
        auto backward_time = Milis(0);
        auto optimizer_time = Milis(0);
        auto elapesed_time = Milis(0);
        auto left_time = Milis(0);

        for (size_t epoch = 0; epoch < num_epoch; epoch++) {
            LogWarn("Epoch #{}", epoch);
            for (const auto& batch : batched_train) {
                frien::ScopeTimer total_timer([&](Milis milis) {
                    elapesed_time += milis;
                    LogWarn("Time: {}/{}", elapesed_time, left_time);
                    LogInfo(
                        "Breakdown: FW {}, BW {}, OP {}",
                        forward_time,
                        backward_time,
                        optimizer_time
                    );
                });
                LogWarn("Batch: {}/{}", current_batches, num_batches);
                Tensor prediction = nullptr;
                model.zeroGrad();
                {
                    LogInfo("Forwarding");
                    frien::ScopeTimer timer([&](Milis milis) {
                        forward_time = milis;
                    });
                    prediction = model.forward(batch.images);
                }
                auto loss = mseLoss(prediction, batch.images);
                {
                    LogInfo("Backwarding");
                    frien::ScopeTimer timer([&](Milis milis) {
                        backward_time = milis;
                    });
                    model.backward(loss.loss);
                }
                {
                    LogInfo("Optimizer stepping");
                    frien::ScopeTimer timer([&](Milis milis) {
                        optimizer_time = milis;
                    });
                    optimizer.step();
                }
                current_batches += 1;
            }
        }

        {
            auto checkpoint_path =
                std::filesystem::path(args.at("checkpoint-path"));
            std::filesystem::create_directories(checkpoint_path.parent_path());
            auto outfile =
                std::ofstream(checkpoint_path / "model.bin", std::ios::binary);
            model.save(outfile);
        }
    } catch (const std::exception& e) {
        LogError("{}", e.what());
        return 1;
    }

    return 0;
}
