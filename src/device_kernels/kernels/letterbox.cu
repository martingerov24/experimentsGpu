#include "cuda.h"

extern "C" 
__global__ void letterboxDev2Dev(
    const uint8_t* __restrict__ src, 
    uint8_t* __restrict__ dest, 
    const int channels,
    const int srcW, 
    const int srcH, 
    const int dstW, 
    const int dstH
) {
    int dstX = blockIdx.x * blockDim.x + threadIdx.x;
    int dstY = blockIdx.y * blockDim.y + threadIdx.y;
    if (dstX >= dstW || dstY >= dstH) {
        return;  
    }

    int padding = (dstH - srcH * dstW / srcW) / 2;

    float scaleX = static_cast<float>(srcW) / dstW;
    float scaleY = static_cast<float>(srcH) / (dstH - 2 * padding); 

    if (dstY < padding || dstY >= padding + (dstH - 2 * padding)) {
        for (int c = 0; c < channels; ++c) {
            dest[(dstY * dstW + dstX) * channels + c] = 128;
        }
        return;
    } 
    int srcX = min(static_cast<int>(dstX * scaleX), srcW - 1);
    int srcY = min(static_cast<int>((dstY - padding) * scaleY), srcH - 1);

    for (int c = 0; c < channels; ++c) {
        dest[(dstY * dstW + dstX) * channels + c] = src[(srcY * srcW + srcX) * channels + c];
    }
}

extern "C" 
__global__ void letterboxSurf2Surf(
    CUsurfObject srcSurf,
    CUsurfObject destSurf,
    const int channels,
    const int srcW, 
    const int srcH, 
    const int dstW, 
    const int dstH
) {
    int dstX = blockIdx.x * blockDim.x + threadIdx.x;
    int dstY = blockIdx.y * blockDim.y + threadIdx.y;
    if (dstX >= dstW || dstY >= dstH) {
        return;  
    }

    int padding = (dstH - srcH * dstW / srcW) / 2;

    float scaleX = static_cast<float>(srcW) / dstW;
    float scaleY = static_cast<float>(srcH) / (dstH - 2 * padding); 

    if (dstY < padding || dstY >= padding + (dstH - 2 * padding)) {
        uchar4 grayColor = make_uchar4(128, 128, 128, 255);
        surf2Dwrite(grayColor, destSurf, dstX * sizeof(uchar4), dstY);
        return;
    } 
    int srcX = min(static_cast<int>(dstX * scaleX), srcW - 1);
    int srcY = min(static_cast<int>((dstY - padding) * scaleY), srcH - 1);

    uchar4 srcPixel;
    surf2Dread(&srcPixel, srcSurf, srcX * sizeof(uchar4), srcY);
    surf2Dwrite(srcPixel, destSurf, dstX * sizeof(uchar4), dstY);
}

extern "C" 
__global__ void letterboxDev2Surf(
    const uint8_t* __restrict__ src, 
    CUsurfObject destSurf,
    const int channels,
    const int srcW, 
    const int srcH, 
    const int dstW, 
    const int dstH
) {
    int dstX = blockIdx.x * blockDim.x + threadIdx.x;
    int dstY = blockIdx.y * blockDim.y + threadIdx.y;
    if (dstX >= dstW || dstY >= dstH) {
        return;  
    }

    int padding = (dstH - srcH * dstW / srcW) / 2;

    float scaleX = static_cast<float>(srcW) / dstW;
    float scaleY = static_cast<float>(srcH) / (dstH - 2 * padding); 

    if (dstY < padding || dstY >= padding + (dstH - 2 * padding)) {
        uchar4 grayColor = make_uchar4(128, 128, 128, 255);
        surf2Dwrite(grayColor, destSurf, dstX * sizeof(uchar4), dstY);
        return;
    } 
    int srcX = min(static_cast<int>(dstX * scaleX), srcW - 1);
    int srcY = min(static_cast<int>((dstY - padding) * scaleY), srcH - 1);

    uchar4 srcPixel;
    // This is done because uchar4 does not have operator []
    unsigned char* pixelPtr = reinterpret_cast<unsigned char*>(&srcPixel);

    for (int c = 0; c < channels; c++) {
        pixelPtr[c] = src[(srcY * srcW + srcX) * channels + c];
    }
    
    surf2Dwrite(srcPixel, destSurf, dstX * sizeof(uchar4), dstY);
}