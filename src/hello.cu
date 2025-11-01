#include <stdio.h>
#define CHECK(call)                                                \
    {                                                              \
        const cudaError_t error = call;                            \
        if (error != cudaSuccess) {                                \
            fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__); \
            fprintf(                                               \
                stderr,                                            \
                "code: %d, reason: %s\n",                          \
                error,                                             \
                cudaGetErrorString(error)                          \
            );                                                     \
            exit(EXIT_FAILURE);                                    \
        }                                                          \
    }

__global__ void printHello() {
    printf("Hello from %d\n", threadIdx.x);
}

void printHelloFromDev() {
    printHello<<<1, 32>>>();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaGetLastError());
}
