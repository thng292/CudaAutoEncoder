#include <cassert>
#include <cstdint>
#include <fstream>
#include <memory>
#include <ranges>
#include <vector>

#include "args_parser.hpp"
#include "include/adam.hpp"
#include "include/convolution.hpp"
#include "include/max_pool_2d.hpp"
#include "include/module.hpp"
#include "include/tensor.hpp"
#include "include/upsample.hpp"
#include "include/utils.hpp"
#include "load_data.hpp"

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
                       frien::AssertInputSizeModule<4>(
                           {32, 32, 32, 3},  //
                           {32, 32, 32, 256}
                       )
                   ),
                   std::make_shared<frien::Convolution>(256, frien::Vec2{3, 3}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>(
                           {32, 32, 32, 256},  //
                           {32, 32, 32, 256}
                       )
                   ),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>(
                           {32, 16, 16, 256},  //
                           {32, 32, 32, 256}
                       )
                   ),
                   std::make_shared<frien::Convolution>(128, frien::Vec2{3, 3}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>(
                           {32, 16, 16, 128},  //
                           {32, 32, 32, 256}
                       )
                   ),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>(
                           {32, 8, 8, 128},  //
                           {32, 32, 32, 256}
                       )
                   ),
               }),
               std::make_shared<frien::ModuleList>(frien::ModuleList::Container{
                   std::make_shared<frien::Convolution>(128, frien::Vec2{3, 3}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>(
                           {32, 8, 8, 128},  //
                           {32, 32, 32, 256}
                       )
                   ),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>(
                           {32, 16, 16, 128},  //
                           {32, 32, 32, 256}
                       )
                   ),
                   std::make_shared<frien::Convolution>(128, frien::Vec2{3, 3}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>(
                           {32, 16, 16, 3},  //
                           {32, 32, 32, 256}
                       )
                   ),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>(
                           {32, 32, 32, 256},  //
                           {32, 32, 32, 256}
                       )
                   ),
                   std::make_shared<frien::Convolution>(
                       3, frien::Vec2{3, 3}, 1, 1, false
                   ),
                   std::make_shared<frien::AssertInputSizeModule<4>>(
                       frien::AssertInputSizeModule<4>(
                           {32, 32, 32, 3},  //
                           {32, 32, 32, 256}
                       )
                   ),
               })}
          )
    {
    }
};

struct ProcessedBatch {
    Tensor images;
};

auto toBatchedTensor(
    frien::chunk_view<frien::DatasetSplit<frien::CIFAR10_Dataset::Row>>& row
) -> ProcessedBatch
{
    // TODO: Convert to tensor and normalize
    return {};
}

struct LossResult {
    float for_display;
    Tensor loss;
};

auto mseLoss(Tensor prediction, Tensor groundTruth) -> LossResult
{
    // TODO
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

    const auto args = arg_parser.parse(argc, argv);

    auto dataset = frien::CIFAR10_Dataset(args.at("data-path"));
    assert(dataset.labels.size() == 10);
    assert(dataset.train.size() == 50'000);
    assert(dataset.test.size() == 10'000);

    const auto batch_size =
        frien::to_int<size_t>(args.at("batch-size")).value();
    auto batched_train =
        dataset.train | frien::chunk(batch_size) |
        std::views::transform([](const auto& batch) -> ProcessedBatch {
            // TODO
            return {};
        });

    auto model = AutoEncoder();
    auto optimizer = frien::AdamOptimizer(model.getPrarams(), {.lr = 1e-4});

    const auto num_epoch = frien::to_int<size_t>(args.at("epoch")).value();
    for (size_t epoch = 0; epoch < num_epoch; epoch++) {
        for (const auto& batch : batched_train) {
            Tensor prediction = model.forward(batch.images);
            auto loss = mseLoss(prediction, batch.images);
            model.backward(loss.loss);
            optimizer.step();
        }
    }

    {
        auto outfile = std::ofstream(
            std::string(args.at("checkpoint-path")), std::ios::binary
        );
        model.save(outfile);
    }

    return 0;
}
