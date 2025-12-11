#include <cuda_runtime.h>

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

struct NullDeleter {
    void operator()(void const* /*unused*/) const {}
};

auto main(int argc, char** argv) -> int
{
    frien::ScopeTimer main_timer([](auto millis) {
        LogWarn("Training done. Take: {}", std::chrono::hh_mm_ss(millis));
    });
    const auto start_time = std::chrono::system_clock::now();
    Logger::Init(std::format("train_{0:%F}T{0:%R%z}.log", start_time), true);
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

        std::string combined = "{ ";
        for (auto arg : args) {
            combined += arg.first;
            combined += ": ";
            combined += arg.second;
            combined += ", ";
        }
        combined += "}";
        LogInfo("Readed args: {}", combined);

        const auto num_epoch = frien::to_int<size_t>(args.at("epoch")).value();
        const auto batch_size =
            frien::to_int<size_t>(args.at("batch-size")).value();
        auto max_step = frien::to_int<size_t>(args.at("max-step")).value();
        const auto checkpoint_step =
            frien::to_int<size_t>(args.at("checkpoint-step")).value();

        LogInfo("Reading data");
        auto dataset = frien::CIFAR10_Dataset(args.at("data-path"), true);
        LogInfo(
            "Train size: {}. Test  size: {}.",
            dataset.train.size(),
            dataset.test.size()
        );

        auto batched_train =
            dataset.train | frien::chunk(batch_size) |
            std::views::transform([](const auto& batch) -> Tensor {
                // R...G...B... -> RGB RGB ... RGB
                // Normalize in range [0, 1]
                // Shape: B, 32, 32, 3 (NHWC)
                auto shape = std::array<size_t, 4>{batch.size(), 32, 32, 3};
                Tensor images = frien::make_tensor(shape, false);

                auto& data = images->storage;

                size_t batch_num = 0;
                for (const auto& row : batch) {
                    for (size_t h = 0; h < 32; ++h) {
                        for (size_t w = 0; w < 32; ++w) {
                            // CIFAR is CHW: R(1024) G(1024) B(1024)
                            uint8_t r = row.image[0 * 1024 + h * 32 + w];
                            uint8_t g = row.image[1 * 1024 + h * 32 + w];
                            uint8_t b = row.image[2 * 1024 + h * 32 + w];

                            // Target is NHWC:
                            // batch_num*32*32*3 + h*32*3 + w*3 + c
                            size_t base_idx =
                                batch_num * 32 * 32 * 3 + h * 32 * 3 + w * 3;

                            // Normalize 0-255 -> 0.0-1.0
                            data[base_idx + 0] = float(r) / 255.0f;
                            data[base_idx + 1] = float(g) / 255.0f;
                            data[base_idx + 2] = float(b) / 255.0f;
                        }
                    }
                    batch_num += 1;
                }
                return images;
            });

        LogInfo("Init: model");
        auto model = AutoEncoder();
        LogInfo("Init: optimizer");
        auto optimizer = frien::AdamOptimizer(
            {std::shared_ptr<frien::Module>(&model, NullDeleter())},
            {.lr = 1e-4}
        );

        auto loss_fn = frien::MSELoss();
        auto save_checkpoint = [&](size_t num_step) {
            auto checkpoint_path =
                std::filesystem::path(args.at("checkpoint-path"));
            std::filesystem::create_directories(checkpoint_path);
            auto model_path =
                checkpoint_path / std::format("model_{}.bin", num_step);
            auto outfile = std::ofstream(model_path, std::ios::binary);
            model.save(outfile);
            LogWarn("Checkpoint saved to: {}", model_path.string());
        };

        LogInfo("Init: training");
        float loss_val = 0;
        size_t num_step = 0;
        const size_t num_step_in_epoch =
            (dataset.train.size() - 1) / batch_size + 1;
        max_step = (max_step == 0) ? (num_epoch * num_step_in_epoch) : max_step;

        using Millis = std::chrono::milliseconds;
        auto forward_time = Millis(0);
        auto backward_time = Millis(0);
        auto optimizer_time = Millis(0);
        auto elapesed_time = Millis(0);
        auto left_time = Millis(0);
        constexpr auto drop_last_batch = true;

        for (size_t epoch = 0; epoch < num_epoch; epoch++) {
            if (num_step == max_step) {
                break;
            }
            LogWarn("Epoch #{}", epoch);
            for (const Tensor& batch : batched_train) {
                if (drop_last_batch and batch->getSize()[0] != batch_size) {
                    continue;
                }
                frien::ScopeTimer total_timer([&](Millis milis) {
                    elapesed_time += milis;
                    left_time = Millis(
                        elapesed_time.count() / num_step * (max_step - num_step)
                    );
                    LogWarn(
                        "Time: {}/{}. Loss: {}. FW {}, BW {}, OP {}.",
                        std::chrono::hh_mm_ss(elapesed_time),
                        std::chrono::hh_mm_ss(left_time),
                        loss_val,
                        forward_time,
                        backward_time,
                        optimizer_time
                    );
                });
                LogWarn("Step: {}/{}", num_step, max_step);
                Tensor prediction = nullptr;
                model.zeroGrad();
                {
                    LogInfo("Forwarding");
                    frien::ScopeTimer timer([&](Millis milis) {
                        forward_time = milis;
                    });
                    prediction = model.forward(batch);
                }
                loss_val = loss_fn.forward(prediction, batch);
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
                if (checkpoint_step != 0 && (num_step % checkpoint_step) == 0) {
                    save_checkpoint(num_step);
                }
                if (num_step == max_step) {
                    break;
                }
            }
        }
        save_checkpoint(num_step);
    } catch (const std::exception& e) {
        LogError("{}", e.what());
        return 1;
    }

    return 0;
}
