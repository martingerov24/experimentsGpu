#include <cuda.h>
#include <cmath>

#define KERNEL_X (4) 
#define KERNEL_Y (4)

__device__ void setToZero(
    float* __restrict__ dest, 
    const int channels
) {
    for (int c = 0; c < channels; c++) {
        dest[c] = 0.0f;
    }
}

__device__ inline float Min(float a, float b) { return a < b ? a : b; }
__device__ inline float Max(float a, float b) { return a > b ? a : b; }
__device__ inline float clamp(float val, float minVal, float maxVal) { return Min(Max(val, minVal), maxVal); }

extern "C" __global__
void kernelDisparityToDepth(
    const uint16_t* __restrict__ src, 
    float* __restrict__ dest, 
    const float* __restrict__ qMatrix,
    const int width, 
    const int height,
    const int channels,
    const float scaleFactor
) {
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    int x = blockDim.x * blockIdx.x + threadIdx.x;

    if (x >= width || y >= height) {
        return;
    }
    int idx = y * width + x;

    float disparity = static_cast<float>(src[idx]) * scaleFactor;
    float* currentDest = &dest[channels * idx];

    if (disparity <= 0.0f || isinf(disparity) || isnan(disparity)) {
        setToZero(currentDest, channels);
        return;
    }

    const float Q03 = qMatrix[KERNEL_Y * 0 + 3];
    const float Q13 = qMatrix[KERNEL_Y * 1 + 3];
    const float Q23 = qMatrix[KERNEL_Y * 2 + 3];
    const float Q32 = qMatrix[KERNEL_Y * 3 + 2];
    const float Q33 = qMatrix[KERNEL_Y * 3 + 3];

    const float pw = 1.0f / (disparity * Q32 + Q33);
    
    float currentColor[4];
    currentColor[0] = (static_cast<float>(x) + Q03) * pw;
    currentColor[1] = (static_cast<float>(y) + Q13) * pw;
    currentColor[2] = Q23 * pw;
    currentColor[3] = 255.0f;

    if(channels == 1) {
        currentDest[0] = currentColor[2];
    } else {
        for (int c = 0; c < channels; c++) {
            currentDest[c] = currentColor[c];
        }
    }
}
