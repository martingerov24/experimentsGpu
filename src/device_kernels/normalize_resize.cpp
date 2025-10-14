
#include "normalize_resize.h"
#include "trace.h"

#include <spdlog/spdlog.h>
#include "error_checking.h"
#include "constants.h"

#define THREADS_PER_BLOCK_X 16
#define THREADS_PER_BLOCK_Y 16

using namespace cuda;

ParamsNormalizeAndResize::ParamsNormalizeAndResize(
    const int inputWidth,
    const int inputHeight,
    const int outputWidth,
    const int outputHeight,
    const int xCropDest,
    const int yCropDest,
    const int widthCropDest,
    const int heightCropDest,
    const int channels
) : inputWidth(inputWidth)
, inputHeight(inputHeight)
, outputWidth(outputWidth)
, outputHeight(outputHeight)
, xCropDest(xCropDest)
, yCropDest(yCropDest)
, widthCropDest(widthCropDest)
, heightCropDest(heightCropDest)
, channels(channels) {}

ParamsNormalizeAndResize::ParamsNormalizeAndResize(
    const int inputWidth,
    const int inputHeight,
    const int outputWidth,
    const int outputHeight,
    const int channels
) : inputWidth(inputWidth)
, inputHeight(inputHeight)
, outputWidth(outputWidth)
, outputHeight(outputHeight)
, xCropDest(0)
, yCropDest(0)
, widthCropDest(inputWidth)
, heightCropDest(inputHeight)
, channels(channels) {}

NormalizeAndResize::NormalizeAndResize(const char* kernelFile) noexcept
: CudaImplementation() {
    makeCurrent();
    int err = program.init(device, kernelFile, "cropNormalizeResize");
    SUPREME_CHECK_NO_RET(SupremeErrorType::DEFAULT, err, "Could not init program: CropNormalizeAndResize");
}

int NormalizeAndResize::run(
    const void* eglImage,
    supreme::cuda::DeviceBuffer& output,
    ParamsNormalizeAndResize& params,
    CUstream& cuStream
) {
    CPUPROF_SCOPE("vpi", "CropNormalizeAndResize");
    void* dest = output.get();
    const size_t expectedSize = supreme::RGB_CHANNEL_COUNT * params.outputWidth * params.outputHeight * sizeof(float);
    if (output.getSize() != expectedSize) {
        spdlog::error("Output buffer is not allocated with the expected size");
        return SUPREME_FAILURE;
    }
    const int blocksPerGridX = (params.outputWidth + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    const int blocksPerGridY = (params.outputHeight + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;

    int resultDef = device.makeCurrent();
    SUPREME_CHECK(SupremeErrorType::DEFAULT, resultDef, "makeCurrent");

    EglCudaInteropRaii eglInterop;
    resultDef = eglInterop.init(eglImage);
    SUPREME_CHECK(SupremeErrorType::DEFAULT, resultDef, "Could not init EglCudaInteropRaii");

    void* args[] = {
        &eglInterop.devicePtr,
        &dest,
        &eglInterop.pitch,
        &params.inputWidth,
        &params.inputHeight,
        &params.channels,
        &params.xCropDest,
        &params.yCropDest,
        &params.widthCropDest,
        &params.heightCropDest,
        &params.outputWidth,
        &params.outputHeight
    };

    CUresult cudaStatus = cuLaunchKernel(program.getFunction(), blocksPerGridX, blocksPerGridY, 1, THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y, 1, 0, cuStream, args, nullptr);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "Could not launch program: CropNormalizeAndResize");

    cudaStatus = cuStreamSynchronize(cuStream);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "Could not synchronize stream: CropNormalizeAndResize");
    return cudaStatus;
}

int NormalizeAndResize::freeMem() {
    return program.freeMem();
}
