#include "cuda.h"

extern "C" __global__
__global__ void extractZChannelKernel(
    const float* __restrict__ src, 
    uint8_t* __restrict__ dest, 
    const int width,
    const int height,
    const int channels,
    const bool convertToCm
) {
    int i = blockDim.y * blockIdx.y + threadIdx.y;
    int j = blockDim.x * blockIdx.x + threadIdx.x;

    if (i >= height || j >= width) {
        return;
    }

    float zChannel = src[i * width * channels + j * channels + 2];
    if (convertToCm) {
        zChannel /= 10.0f;
    }
    dest[i * width + j] = static_cast<uint8_t>(zChannel);
}