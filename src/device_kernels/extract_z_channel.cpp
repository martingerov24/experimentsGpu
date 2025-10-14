#include "extract_z_channel.h"
#include "error_checking.h"
#include "cuda_image.h"
#include "trace.h"
#include <cstring>

#define THREADS_PER_BLOCK_X 16
#define THREADS_PER_BLOCK_Y 16

using namespace supreme;
using namespace supreme::cuda;

OptionsExtractZChannel::OptionsExtractZChannel(
    const char* kernelFile,
    const bool convertToCm
) : OptionsCuda(kernelFile)
, convertToCm(convertToCm) {}

ExtractZChannel::ExtractZChannel(OptionsExtractZChannel& options)
: CudaImplementation()
, options(options) {
    int err = program.init(device, this->options.kernelFile, "extractZChannelKernel");
    SUPREME_CHECK_NO_RET(SupremeErrorType::DEFAULT, err, "Could not init program: extractZChannelKernel");
}

int ExtractZChannel::run(
    const supreme::image::ImageCuda& input,
    supreme::image::ImageCuda& output,
    CUstream& cuStream
) {
    CPUPROF_SCOPE("vpi", "ExtractZChannel");

    const supreme::cuda::DeviceBuffer& deviceInput = input.getBuffer();
    supreme::cuda::DeviceBuffer& deviceOutput = output.getBuffer();

    int width = input.getWidth();
    int height = input.getHeight();
    int channels = input.getChannels();

    const int blocksPerGridX = (width + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    const int blocksPerGridY = (height + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;

    const void* src = deviceInput.get();
    void* dest = deviceOutput.get();
    void* args[] = { &src, &dest, &width, &height, &channels, &options.convertToCm };

    CUresult cudaStatus = cuLaunchKernel(program.getFunction(), blocksPerGridX, blocksPerGridY, 1, THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y, 1, 0, cuStream, args, nullptr);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "Could not launch program: extractZChannelKernel");
    return cudaStatus;
}

int ExtractZChannel::freeMem() {
    return program.freeMem();
}
