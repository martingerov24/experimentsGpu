#include "disparity_to_depth.h"
#include "cuda_runtime.h"
#include "error_checking.h"
#include "cuda_image.h"
#include "trace.h"
#include <cstring>
#define THREADS_PER_BLOCK_X 16
#define THREADS_PER_BLOCK_Y 16

using namespace supreme;
using namespace supreme::cuda;

OptionsDisparityToDepth::OptionsDisparityToDepth(
    const char* kernelFile,
    const float scaleFactor
) : OptionsCuda(kernelFile)
, scaleFactor(scaleFactor) {}

DisparityToDepth::DisparityToDepth(OptionsDisparityToDepth& options)
: CudaImplementation()
, options(std::move(options)) {
    int err = program.init(device, this->options.kernelFile, "kernelDisparityToDepth");
    SUPREME_CHECK_NO_RET(SupremeErrorType::DEFAULT, err, "Could not init program: kernelDisparityToDepth");
}

int DisparityToDepth::run(
    const supreme::image::ImageCuda& input,
    supreme::image::ImageCuda& output,
    const supreme::cuda::DeviceBuffer& qMatrix,
    CUstream& cuStream
) {
    CPUPROF_SCOPE("Depth", "ConvertToZChannel");
    const int blocksPerGridX = (input.getWidth() + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    const int blocksPerGridY = (input.getHeight() + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;

    const supreme::cuda::DeviceBuffer& deviceInput = input.getBuffer();
    supreme::cuda::DeviceBuffer& deviceOutput = output.getBuffer();

    const void* src = deviceInput.get();
    const void* qMat = qMatrix.get();
    void* dest = deviceOutput.get();
    int width = output.getWidth();
    int height = output.getHeight();
    int channels = output.getChannels();

    void* args[] = { &src, &dest, &qMat, &width, &height, &channels, &options.scaleFactor };
    CUresult cudaStatus = cuLaunchKernel(program.getFunction(), blocksPerGridX, blocksPerGridY, 1, THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y, 1, 0, cuStream, args, nullptr);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "Could not launch program: kernelDisparityToDepth");
    return cudaStatus;
}

int DisparityToDepth::freeMem() {
    return program.freeMem();
}

