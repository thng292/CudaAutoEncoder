#include <cassert>
#include <cstdint>
#include <memory>
#include <vector>

#include "args_parser.hpp"
#include "include/adamw.hpp"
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

class AutoEncoder : frien::ModuleList {
    AutoEncoder()
        : frien::ModuleList(
              {std::make_shared<frien::ModuleList>(frien::ModuleList::Container{
                   std::make_shared<frien::PrepareImageForMatMulConvolution>(),
                   std::make_shared<frien::Convolution>(256, frien::Vec2{3, 3}),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
                   std::make_shared<frien::Convolution>(128, frien::Vec2{3, 3}),
                   std::make_shared<frien::MaxPool2D>(frien::Vec2{2, 2}, 2),
               }),
               std::make_shared<frien::ModuleList>(frien::ModuleList::Container{
                   std::make_shared<frien::Convolution>(128, frien::Vec2{3, 3}),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   std::make_shared<frien::Convolution>(128, frien::Vec2{3, 3}),
                   std::make_shared<frien::UpSample2D>(frien::Vec2{2, 2}),
                   std::make_shared<frien::Convolution>(
                       3, frien::Vec2{3, 3}, 1, 1, false
                   ),
               })}
          )
    {
    }
};

struct ProcessedRow {
    frien::Tensor image;
    uint8_t label;
};

auto imageToTensor(const frien::CIFAR10_Dataset::Row& row) -> ProcessedRow
{
    // TODO: Convert to tensor and normalize
}

auto main(int argc, char** argv) -> int
{
    auto arg_parser = frien::CLArgsParser{};
    arg_parser.addArg(
        {.name = "data-path", .description = "Path to CIFAR10 dataset"}
    );
    arg_parser.addOption(
        {.name = "batch-size",
         .description = "Training batch size",
         .default_ = "32"}
    );
    const auto args = arg_parser.parse(argc, argv);

    auto dataset = frien::CIFAR10_Dataset(args.at("data-path"));
    const auto batch_size =
        frien::to_int<size_t>(args.at("batch-size")).value();
    auto batched_train = dataset.train | std::views::transform(imageToTensor) |
                         frien::chunk(batch_size);


    for (const auto& batch : batched_train) {
        for (const auto& row : batch) {
        }
    }

    // const auto model = AutoEncoder();
}
