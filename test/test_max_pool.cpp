#include <cassert>
#include <iostream>
#include <vector>

#include "include/max_pool.hpp"
#include "include/tensor.hpp"

using namespace frien;

void test_max_pool_2d_nhwc_forward()
{
    std::cout << "Testing MaxPool2D NHWC Forward..." << std::endl;

    std::vector<size_t> input_shape = {1, 4, 4, 1};
    Tensor input = make_tensor(input_shape);
    auto in = input->getStorage();
    for (int i = 0; i < 16; ++i) in[i] = static_cast<float>(i + 1);

    MaxPool2D pool(Vec2{2, 2}, 2);
    Tensor output = pool.forward(input);

    auto out_shape = output->getSize();
    assert(
        out_shape[0] == 1 && out_shape[1] == 2 && out_shape[2] == 2 &&
        out_shape[3] == 1
    );

    auto out = output->getStorage();
    assert(out[0] == 6.0f);
    assert(out[1] == 8.0f);
    assert(out[2] == 14.0f);
    assert(out[3] == 16.0f);

    std::cout << "MaxPool2D NHWC Forward Passed!" << std::endl;
}

void test_max_pool_2d_nhwc_backward()
{
    std::cout << "Testing MaxPool2D NHWC Backward..." << std::endl;

    // Input: 1x4x4x1, values 1..16 laid out NHWC
    std::vector<size_t> input_shape = {1, 4, 4, 1};
    Tensor input = make_tensor(input_shape);
    auto in = input->getStorage();
    for (int i = 0; i < 16; ++i) in[i] = static_cast<float>(i + 1);

    MaxPool2D pool(Vec2{2, 2}, 2);
    Tensor output = pool.forward(input);

    // Upstream gradient: ones for each pooled output element (2x2)
    Tensor grad_out = make_tensor(output->getSize());
    auto go = grad_out->getStorage();
    for (size_t i = 0; i < go.size(); ++i) go[i] = 1.0f;

    // Expect gradient routed to max positions only:
    // Windows:
    // [ (0,0)-(1,1) ] -> max 6 at index (1,1)
    // [ (0,2)-(1,3) ] -> max 8 at index (1,3)
    // [ (2,0)-(3,1) ] -> max 14 at index (3,1)
    // [ (2,2)-(3,3) ] -> max 16 at index (3,3)
    // NHWC flat index = (h * 4 + w)
    Tensor grad_in = pool.backward(grad_out);
    auto gi = grad_in->getStorage();

    // All zeros except four max positions
    for (int i = 0; i < 16; ++i) {
        float expected = 0.0f;
        if (i == (1 * 4 + 1)) expected = 1.0f;  // 6
        if (i == (1 * 4 + 3)) expected = 1.0f;  // 8
        if (i == (3 * 4 + 1)) expected = 1.0f;  // 14
        if (i == (3 * 4 + 3)) expected = 1.0f;  // 16

        if (gi[i] != expected) {
            std::cout << "Mismatch at index " << i << ": expected " << expected
                      << ", got " << gi[i] << std::endl;
        }
        assert(gi[i] == expected);
    }

    std::cout << "MaxPool2D NHWC Backward Passed!" << std::endl;
}

int main()
{
    test_max_pool_2d_nhwc_forward();
    test_max_pool_2d_nhwc_backward();
    return 0;
}