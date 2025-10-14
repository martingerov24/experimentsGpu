#pragma once
#include "cuda_implementation.h"
#include "device_manager.h"
#include "device_buffer.h"
#include "cuda.h"

namespace cuda {
    struct ParamsNormalizeAndResize {
        ParamsNormalizeAndResize(
            const int inputWidth,
            const int inputHeight,
            const int outputWidth,
            const int outputHeight,
            const int xCropDest,
            const int yCropDest,
            const int widthCropDest,
            const int heightCropDest,
            const int channels
        );
        ParamsNormalizeAndResize(
            const int inputWidth,
            const int inputHeight,
            const int outputWidth,
            const int outputHeight,
            const int channels
        );
        int inputWidth;
        int inputHeight;
        int outputWidth;
        int outputHeight;
        int xCropDest;
        int yCropDest;
        int widthCropDest;
        int heightCropDest;
        int channels;
    };

    struct NormalizeAndResize : public CudaImplementation {
    public:
        NormalizeAndResize(const char* kernelFile) noexcept; ///< Path to the CUDA kernel file that contains the functions to be executed.(should be a ptx file)
        NormalizeAndResize(NormalizeAndResize&& other) = default;
        int run(
            const void* eglImage,
            supreme::cuda::DeviceBuffer& output,
            ParamsNormalizeAndResize& params,
            CUstream& cuStream
        );
        int freeMem() override;
    private:
        DeviceProgram program;
    };
} // namespace cuda
