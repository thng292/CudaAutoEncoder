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
#include "loss.hpp"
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
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 32, 32, 3})
                   //    ),
                   std::make_shared<frien::Convolution>(
                       256, frien::Vec2{3, 3}, 1
                   ),
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 32, 32, 256})
                   //    ),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 16, 16, 256})
                   //    ),
                   std::make_shared<frien::Convolution>(
                       128, frien::Vec2{3, 3}, 1
                   ),
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 16, 16, 128})
                   //    ),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 8, 8, 128})
                   //    ),
               }),
               std::make_shared<frien::ModuleList>(frien::ModuleList::Container{
                   std::make_shared<frien::Convolution>(
                       128, frien::Vec2{3, 3}, 1
                   ),
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 8, 8, 128})
                   //    ),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 16, 16, 128})
                   //    ),
                   std::make_shared<frien::Convolution>(
                       256, frien::Vec2{3, 3}, 1
                   ),
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 16, 16, 256})
                   //    ),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 32, 32, 256})
                   //    ),
                   std::make_shared<frien::Convolution>(
                       3, frien::Vec2{3, 3}, 1
                   ),
                   //    std::make_shared<frien::AssertInputSizeModule<4>>(
                   //        frien::AssertInputSizeModule<4>({32, 32, 32, 3})
                   //    ),
               })}
          )
    {
    }
};

struct ProcessedBatch {
    Tensor images;
};

struct NullDeleter {
    void operator()(void const* /*unused*/) const
    {
        // Do nothing. The object is static and will be destroyed automatically
        // when the program terminates.
    }
};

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
    arg_parser.addOption({
        .name = "max-step",
        .description = "Number of step to run, put 0 to train max.",
        .default_ = "0",
    });
    arg_parser.addOption({
        .name = "checkpoint-step",
        .description = "Number of step to save checkpoint, put 0 to train max.",
        .default_ = "0",
    });

    try {
        const auto args = arg_parser.parse(argc, argv);

        Logger::SetLogLevel(
            std::array{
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
                size_t current_batch_size = std::ranges::distance(batch);
                // Shape: B, 32, 32, 3 (NHWC)
                auto shape =
                    std::array<size_t, 4>{current_batch_size, 32, 32, 3};
                Tensor images = frien::make_tensor(shape, false);

                float* data = images->getStorage().data();

                size_t b = 0;
                for (const auto& row : batch) {
                    for (size_t h = 0; h < 32; ++h) {
                        for (size_t w = 0; w < 32; ++w) {
                            // CIFAR is CHW: R(1024) G(1024) B(1024)
                            uint8_t r = row.image[0 * 1024 + h * 32 + w];
                            uint8_t g = row.image[1 * 1024 + h * 32 + w];
                            uint8_t b_val = row.image[2 * 1024 + h * 32 + w];

                            // Target is NHWC: b * 32*32*3 + h * 32*3 + w * 3 +
                            // c
                            size_t base_idx =
                                b * 32 * 32 * 3 + h * 32 * 3 + w * 3;

                            // Normalize 0-255 -> 0.0-1.0
                            data[base_idx + 0] = static_cast<float>(r) / 255.0f;
                            data[base_idx + 1] = static_cast<float>(g) / 255.0f;
                            data[base_idx + 2] =
                                static_cast<float>(b_val) / 255.0f;
                        }
                    }
                    b++;
                }
                return ProcessedBatch{.images = images};
            });

        LogInfo("Init: model");
        auto model = AutoEncoder();
        LogInfo("Init: optimizer");
        auto optimizer = frien::AdamOptimizer(
            {std::shared_ptr<frien::Module>(&model, NullDeleter())},
            {.lr = 1e-4}
        );

        auto loss_fn = frien::MSELoss();
        auto save_checkpoint = [&]() {
            auto checkpoint_path =
                std::filesystem::path(args.at("checkpoint-path"));
            std::filesystem::create_directories(checkpoint_path);
            auto outfile =
                std::ofstream(checkpoint_path / "model.bin", std::ios::binary);
            model.save(outfile);
        };

        LogInfo("Init: training");
        size_t num_batches = (dataset.train.size() - 1) / batch_size + 1;
        size_t current_batches = 0;
        using Millis = std::chrono::milliseconds;
        auto forward_time = Millis(0);
        auto backward_time = Millis(0);
        auto optimizer_time = Millis(0);
        auto elapesed_time = Millis(0);
        auto left_time = Millis(0);
        float loss_val = 0;
        size_t num_step = 0;
        size_t max_step = frien::to_int<size_t>(args.at("max-step")).value();
        size_t checkpoint_step =
            frien::to_int<size_t>(args.at("checkpoint-step")).value();

        for (size_t epoch = 0; epoch < num_epoch; epoch++) {
            current_batches = 0;
            LogWarn("Epoch #{}", epoch);
            for (const auto& batch : batched_train) {
                frien::ScopeTimer total_timer([&](Millis milis) {
                    elapesed_time += milis;
                    left_time = Millis(
                        (elapesed_time.count() / current_batches + 1) *
                        (num_batches - current_batches - 1)
                    );
                    LogWarn(
                        "Time: {}/{}. Loss: {}",
                        std::chrono::hh_mm_ss(elapesed_time),
                        std::chrono::hh_mm_ss(left_time),
                        loss_val
                    );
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
                    frien::ScopeTimer timer([&](Millis milis) {
                        forward_time = milis;
                    });
                    prediction = model.forward(batch.images);
                }
                loss_val = loss_fn.forward(prediction, batch.images);
                {
                    LogInfo("Backwarding");
                    frien::ScopeTimer timer([&](Millis milis) {
                        backward_time = milis;
                    });
                    model.backward();
                }
                {
                    LogInfo("Optimizer stepping");
                    frien::ScopeTimer timer([&](Millis milis) {
                        optimizer_time = milis;
                    });
                    optimizer.step();
                }

                num_step += 1;
                current_batches += 1;
                if (num_step == checkpoint_step) {
                    save_checkpoint();
                }
                if (num_step == max_step) {
                    save_checkpoint();
                    return 0;
                }
            }
        }
        save_checkpoint();
    } catch (const std::exception& e) {
        LogError("{}", e.what());
        return 1;
    }

    return 0;
}
