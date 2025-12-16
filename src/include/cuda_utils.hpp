#include "utils.hpp"

#define CHECK(call) CHECK_CUDA(call, __FILE__, __LINE__)

auto CHECK_CUDA(cudaError_t error, const char* file, int line)
{
    if (error != cudaSuccess) {
        LogError(
            "CUDA error at {}:{}. Code {}, reason: {}",
            file,
            line,
            (int)error,
            cudaGetErrorString(error)
        );
        exit(EXIT_FAILURE);
    }
}