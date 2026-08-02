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
#include "grandom.hpp"
#include "load_data.hpp"
#include "logging.hpp"
#include "loss.hpp"
#include "max_pool.hpp"
#include "module.hpp"
#include "tensor.hpp"
#include "upsample.hpp"
#include "utils.hpp"

using frien::Tensor;

class ScopeTimer {
   private:
    cudaEvent_t start;
    cudaEvent_t stop;
    std::function<void(std::chrono::milliseconds)> callback;

   public:
    explicit ScopeTimer(std::function<void(std::chrono::milliseconds)> cb)
        : callback(cb)
    {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start, 0);
        cudaEventSynchronize(start);
    }

    ~ScopeTimer()
    {
        float elapsed = 0;
        cudaEventRecord(stop, 0);

        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&elapsed, start, stop);
        using namespace std::chrono;

        auto duration =
            duration_cast<milliseconds>(microseconds(uint64_t(elapsed * 1000)));
        callback(duration);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    // Delete copy operations
    ScopeTimer(const ScopeTimer&) = delete;
    ScopeTimer& operator=(const ScopeTimer&) = delete;
};

class AutoEncoder : public frien::ModuleList {
   public:
    AutoEncoder()
        : frien::ModuleList(
              {std::make_shared<frien::ModuleList>(frien::ModuleList::Container{
                   std::make_shared<frien::Convolution>(
                       256, frien::Vec2{3, 3}, 1
                   ),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
                   std::make_shared<frien::Convolution>(
                       128, frien::Vec2{3, 3}, 1
                   ),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
               }),
               std::make_shared<frien::ModuleList>(frien::ModuleList::Container{
                   std::make_shared<frien::Convolution>(
                       128, frien::Vec2{3, 3}, 1
                   ),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   std::make_shared<frien::Convolution>(
                       256, frien::Vec2{3, 3}, 1
                   ),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   std::make_shared<frien::Convolution>(
                       3, frien::Vec2{3, 3}, 1, false
                   ),
               })}
          )
    {
    }
};

struct NullDeleter {
    void operator()(void const* /*unused*/) const {}
};

auto toHMS(std::chrono::milliseconds millis)
    -> std::chrono::hh_mm_ss<std::chrono::seconds>
{
    return std::chrono::hh_mm_ss(
        std::chrono::round<std::chrono::seconds>(millis)
    );
}

auto main(int argc, char** argv) -> int
{
    ScopeTimer main_timer([](auto millis) {
        LogWarn("Training done. Take: {}", toHMS(millis));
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
        .default_ = "checkpoints",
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
    arg_parser.addOption({
        .name = "random-seed",
        .description = "Random seed.",
        .default_ = "42",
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
        const auto random_seed =
            frien::to_int<size_t>(args.at("random-seed")).value();

        frien::mt.seed(random_seed);

        LogInfo("Reading data");
        auto dataset = frien::CIFAR10_Dataset(args.at("data-path"), true);
        LogInfo(
            "Train size: {}. Test  size: {}.",
            dataset.train.size(),
            dataset.test.size()
        );

        Tensor batched_images = frien::makeTensor(
            {batch_size,
             dataset.IMAGE_HEIGHT,
             dataset.IMAGE_WIDTH,
             dataset.NUM_CHANNELS}
        );
        // Drop the last partial chunk: batched_images always holds batch_size
        // rows, so a partial chunk would train on stale rows from the
        // previous batch
        auto batched_train =
            dataset.train | frien::chunk(batch_size) |
            std::views::take(dataset.train.size() / batch_size) |
            std::views::transform(
                [batched_images](const auto& batch) -> Tensor {
                    // R...G...B... -> RGB RGB ... RGB
                    // Normalize in range [0, 1]
                    // Shape: B, 32, 32, 3 (NHWC)
                    // batched_images->toDevice(frien::Device::CPU);
                    auto& data = batched_images->storage;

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
                                size_t base_idx = batch_num * 32 * 32 * 3 +
                                                  h * 32 * 3 + w * 3;

                                // Normalize 0-255 -> 0.0-1.0
                                data[base_idx + 0] = float(r) / 255.0f;
                                data[base_idx + 1] = float(g) / 255.0f;
                                data[base_idx + 2] = float(b) / 255.0f;
                            }
                        }
                        batch_num += 1;
                    }
                    batched_images->toDevice(frien::Device::CUDA);
                    return batched_images;
                }
            );

        LogInfo("Init: model");
        auto model = AutoEncoder();
        LogInfo("Init: optimizer");
        auto optimizer = frien::AdamOptimizer(
            {std::shared_ptr<frien::Module>(&model, NullDeleter())},
            {.lr = 1e-3}
        );
        LogWarn("LR: {}", optimizer.hyper_params.lr);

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
        // Matches batched_train, which drops the last partial batch
        const size_t num_step_in_epoch = dataset.train.size() / batch_size;
        max_step = (max_step == 0) ? (num_epoch * num_step_in_epoch) : max_step;

        using Millis = std::chrono::milliseconds;
        auto forward_time = Millis(0);
        auto backward_time = Millis(0);
        auto optimizer_time = Millis(0);
        auto elapesed_time = Millis(0);
        auto left_time = Millis(0);

        for (size_t epoch = 0; epoch < num_epoch; epoch++) {
            if (num_step == max_step) {
                break;
            }
            LogWarn("Epoch #{}", epoch);
            for (const Tensor& batch : batched_train) {
                ScopeTimer total_timer([&](Millis milis) {
                    elapesed_time += milis;
                    left_time = Millis(
                        elapesed_time.count() / num_step * (max_step - num_step)
                    );
                    LogWarn(
                        "Time: {}/{}, Loss: {}, FW {}, BW {}, OP {}",
                        toHMS(elapesed_time),
                        toHMS(left_time),
                        loss_val,
                        forward_time,
                        backward_time,
                        optimizer_time
                    );
                });

                LogWarn("Step: {}/{}", num_step + 1, max_step);
                Tensor prediction = nullptr;

                model.zeroGrad();
                {
                    LogInfo("Forwarding");
                    ScopeTimer timer([&](Millis milis) {
                        forward_time = milis;
                    });
                    prediction = model.forward(batch);
                }

                loss_val = loss_fn.forward(prediction, batch);

                {
                    LogInfo("Backwarding");
                    ScopeTimer timer([&](Millis milis) {
                        backward_time = milis;
                    });
                    model.backward();
                }

                {
                    LogInfo("Optimizer stepping");
                    ScopeTimer timer([&](Millis milis) {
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
