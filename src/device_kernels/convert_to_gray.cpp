#include "convert_to_gray.h"
#include "error_checking.h"

#include "trace.h"
#include <cstring>

#define THREADS_PER_BLOCK_X 16
#define THREADS_PER_BLOCK_Y 16

using namespace supreme;
using namespace supreme::cuda;

OptionsConvertToGray::OptionsConvertToGray(
    const char* kernelFile,
    const float rWeight,
    const float gWeight,
    const float bWeight
) : OptionsCuda(kernelFile)
, rWeight(rWeight)
, gWeight(gWeight)
, bWeight(bWeight) {}

ConvertToGray::ConvertToGray(OptionsConvertToGray& options)
: CudaImplementation()
, options(std::move(options)) {
    int err = program.init(device, this->options.kernelFile, "convertToGrayAndResize");
    SUPREME_CHECK_NO_RET(SupremeErrorType::DEFAULT, err, "Could not init program: convertToGrayAndResize");
}

int ConvertToGray::run(
    const supreme::image::ImageCuda& input,
    supreme::image::ImageCuda& output,
    CUstream& cuStream
) {
    CPUPROF_SCOPE("vpi", "ConvertToGray");
    int width = input.getWidth();
    int height = input.getHeight();
    int channels = input.getChannels();
    int pitch = width * channels;
    int desiredWidth = output.getWidth();
    int desiredHeight = output.getHeight();
    const int blocksPerGridX = (width + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    const int blocksPerGridY = (height + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;

    const supreme::cuda::DeviceBuffer& deviceInput = input.getBuffer();
    supreme::cuda::DeviceBuffer& deviceOutput = output.getBuffer();

    const void* src = deviceInput.get();
    void* dest = deviceOutput.get();

    void* args[] = {
        &src,
        &dest,
        &pitch,
        &width,
        &height,
        &channels,
        &desiredWidth,
        &desiredHeight,
        &options.rWeight,
        &options.gWeight,
        &options.bWeight
    };

    CUresult cudaStatus = cuLaunchKernel(program.getFunction(), blocksPerGridX, blocksPerGridY, 1, THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y, 1, 0, cuStream, args, nullptr);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "Could not launch program: convertToGray");

    return cudaStatus;
}

int ConvertToGray::run(
    const supreme::image::ImageSurface& input,
    supreme::image::ImageCuda& output,
    CUstream& cuStream
) {
    CPUPROF_SCOPE("vpi", "ConvertToGray");
    int width = input.getWidth();
    int height = input.getHeight();
    int channels = input.getChannels();
    int desiredWidth = output.getWidth();
    int desiredHeight = output.getHeight();
    supreme::cuda::DeviceBuffer& deviceOutput = output.getBuffer();
    void* dest = deviceOutput.get();

    const int blocksPerGridX = (desiredWidth + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    const int blocksPerGridY = (desiredHeight + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;

    int resultDef = device.makeCurrent();
    SUPREME_CHECK(SupremeErrorType::DEFAULT, resultDef, "makeCurrent");

    EglCudaInteropRaii eglInterop;
    resultDef = eglInterop.init(input.getEgl());
    SUPREME_CHECK(SupremeErrorType::DEFAULT, resultDef, "Could not init EglCudaInteropRaii");

    void* args[] = {
        &eglInterop.devicePtr,
        &dest,
        &eglInterop.pitch,
        &width,
        &height,
        &channels,
        &desiredWidth,
        &desiredHeight,
        &options.rWeight,
        &options.gWeight,
        &options.bWeight
    };

    CUresult cudaStatus = cuLaunchKernel(program.getFunction(), blocksPerGridX, blocksPerGridY, 1, THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y, 1, 0, cuStream, args, nullptr);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "Could not launch program: convertToGray");
    // Here we synchronize, because once EglCudaInteropRaii is out of scope, the EGL image is destroyed.
    cudaStatus = cuStreamSynchronize(cuStream);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "Could not synchronize stream: convertToGray");

    return cudaStatus;
}

int ConvertToGray::freeMem() {
    return program.freeMem();
}
