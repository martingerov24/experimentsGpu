#include "cuda.h"

// extern "C" __global__
// void cropNormalizeResize(
//     const uint8_t* __restrict__ src,
//     float* __restrict__ dest,
//     const int pitch,
//     const int width,
//     const int height,
//     const int channels,
//     const int cropX,
//     const int cropY,
//     const int cropWidth,
//     const int cropHeight,
//     const int desiredWidth,
//     const int desiredHeight
// ) {
//     int out_i = blockIdx.y * blockDim.y + threadIdx.y;
//     int out_j = blockIdx.x * blockDim.x + threadIdx.x;
//     if (out_i >= desiredHeight || out_j >= desiredWidth) {
//         return;
//     }

//     const float scaleX = static_cast<float>(cropWidth) / desiredWidth;
//     const float scaleY = static_cast<float>(cropHeight) / desiredHeight;

//     float startX = cropX + out_j * scaleX;
//     float startY = cropY + out_i * scaleY;
//     float endX = fminf(cropX + (out_j + 1) * scaleX, static_cast<float>(width));
//     float endY = fminf(cropY + (out_i + 1) * scaleY, static_cast<float>(height));

//     int x1 = static_cast<int>(startX);
//     int y1 = static_cast<int>(startY);
//     int x2 = static_cast<int>(endX);
//     int y2 = static_cast<int>(endY);

//     x1 = max(0, x1);
//     y1 = max(0, y1);
//     x2 = min(width - 1, x2);
//     y2 = min(height - 1, y2);

//     float sumR = 0, sumG = 0, sumB = 0;
//     int count = 0;

//     for (int i = y1; i <= y2; i++) {
//         for (int j = x1; j <= x2; j++) {
//             int idx = (i * pitch) + (j * channels);
//             sumR += src[idx + 0];
//             sumG += src[idx + 1];
//             sumB += src[idx + 2];
//             count++;
//         }
//     }

//     float avgR = sumR / count;
//     float avgG = sumG / count;
//     float avgB = sumB / count;

//     int outIndex = (out_i * desiredWidth + out_j) * 3;
//     dest[outIndex + (0 * desiredHeight * desiredWidth)] = avgR / 255.0f;
//     dest[outIndex + (1 * desiredHeight * desiredWidth)] = avgG / 255.0f;
//     dest[outIndex + (2 * desiredHeight * desiredWidth)] = avgB / 255.0f;
// }

extern "C" __global__
void cropNormalizeResize(
    const uint8_t* __restrict__ src,
    float* __restrict__ dest,
    const int pitch,
    const int width,
    const int height,
    const int channels,
    const int cropX,
    const int cropY,
    const int cropWidth,
    const int cropHeight,
    const int desiredWidth,
    const int desiredHeight
) {
    const int out_i = blockIdx.y * blockDim.y + threadIdx.y;
    const int out_j = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_i >= desiredHeight || out_j >= desiredWidth) {
        return;
    }

    const float scale = fminf(
        static_cast<float>(desiredWidth) / cropWidth,
        static_cast<float>(desiredHeight) / cropHeight
    );
    const int resizedWidth = static_cast<int>(cropWidth * scale);
    const int resizedHeight = static_cast<int>(cropHeight * scale);
    const int padX = (desiredWidth - resizedWidth) / 2;
    const int padY = (desiredHeight - resizedHeight) / 2;

    const int outIndex = out_i * desiredWidth + out_j;

    if (out_j < padX || out_j >= (padX + resizedWidth) || out_i < padY || out_i >= (padY + resizedHeight)) {
        dest[outIndex + 0 * desiredWidth * desiredHeight] = 0.5f;
        dest[outIndex + 1 * desiredWidth * desiredHeight] = 0.5f;
        dest[outIndex + 2 * desiredWidth * desiredHeight] = 0.5f;
        return;
    }

    const float inX = cropX + (out_j - padX) / scale;
    const float inY = cropY + (out_i - padY) / scale;

    const float endX = fminf(cropX + (out_j - padX + 1) / scale, static_cast<float>(width));
    const float endY = fminf(cropY + (out_i - padY + 1) / scale, static_cast<float>(height));

    int x1 = static_cast<int>(floorf(inX));
    int y1 = static_cast<int>(floorf(inY));
    int x2 = static_cast<int>(ceilf(endX));
    int y2 = static_cast<int>(ceilf(endY));

    x1 = max(0, min(x1, width - 1));
    y1 = max(0, min(y1, height - 1));
    x2 = max(0, min(x2, width - 1));
    y2 = max(0, min(y2, height - 1));

    float sumR = 0.f, sumG = 0.f, sumB = 0.f;
    int count = 0;

    for (int iy = y1; iy <= y2; ++iy) {
        for (int ix = x1; ix <= x2; ++ix) {
            const int base = iy * pitch + ix * channels;
            if (base + 2 >= height * pitch) {
                continue;
            }
            sumR += static_cast<float>(src[base + 0]);
            sumG += static_cast<float>(src[base + 1]);
            sumB += static_cast<float>(src[base + 2]);
            ++count;
        }
    }

    float avgR = 0.5f, avgG = 0.5f, avgB = 0.5f;
    if (count > 0) {
        avgR = sumR / (255.0f * count);
        avgG = sumG / (255.0f * count);
        avgB = sumB / (255.0f * count);
    }

    dest[outIndex + 0 * desiredWidth * desiredHeight] = avgR;
    dest[outIndex + 1 * desiredWidth * desiredHeight] = avgG;
    dest[outIndex + 2 * desiredWidth * desiredHeight] = avgB;
}