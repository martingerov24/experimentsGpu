#include "cuda.h"

extern "C"
__global__ void kernelApplyTheshold(
    const float* __restrict__ src,
    uint8_t* __restrict__ dest,
    const size_t size,
    const float threshold
) {
    int dst = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst >= size) {
        return;
    }

    uint8_t value = static_cast<uint8_t>(src[dst] * 255.0f);
    if (value < threshold) {
        value = 0;
    } else {
        value = 255;
    }
    dest[dst] = value;
}
