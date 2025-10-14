#include "cuda.h"

extern "C" __global__
void convertToGrayAndResize(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dest,
    const int pitch,
    const int width,
    const int height,
    const int channels,
    const int desiredWidth,
    const int desiredHeight,
    const float rWeight,
    const float gWeight,
    const float bWeight
) {
    int outY = blockDim.y * blockIdx.y + threadIdx.y;
    int outX = blockDim.x * blockIdx.x + threadIdx.x;

    if (outX >= desiredWidth || outY >= desiredHeight) {
        return;
    }

    float scaleX = static_cast<float>(width) / desiredWidth;
    float scaleY = static_cast<float>(height) / desiredHeight;

    int inX = static_cast<int>(outX * scaleX);
    int inY = static_cast<int>(outY * scaleY);

    const uint8_t* srcPixel = &src[inY * pitch + inX * channels];

    float r = static_cast<float>(srcPixel[0]);
    float g = static_cast<float>(srcPixel[1]);
    float b = static_cast<float>(srcPixel[2]);

    float gray = fminf(255.0f, rWeight * r + gWeight * g + bWeight * b);
    dest[outY * desiredWidth + outX] = static_cast<uint8_t>(gray);
}