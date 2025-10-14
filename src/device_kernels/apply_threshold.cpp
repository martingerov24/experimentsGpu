#include "apply_threshold.h"
#include "error_checking.h"
#include "trace.h"
#include <cstring>
#define THREADS_PER_BLOCK 256
using namespace supreme;
using namespace supreme::cuda;

ApplyThreshold::ApplyThreshold(OptionsCuda options)
: CudaImplementation()
, options(std::move(options)) {
    int err = program.init(device, this->options.kernelFile, "kernelApplyTheshold");
    SUPREME_CHECK_NO_RET(SupremeErrorType::DEFAULT, err, "Could not init program: kernelApplyTheshold");
}

int ApplyThreshold::run(
    const supreme::cuda::DeviceBuffer& input,
    supreme::cuda::DeviceBuffer& output,
    float threshold,
    CUstream& cuStream
) {
    CPUPROF_SCOPE("cuda", "ApplyThreshold");
    const int blocksPerGrid = ((input.getSize() / sizeof(float)) + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    const void* src = input.get();
    void* dest = output.get();
    size_t size = input.getSize();
    void* args[] = { &src, &dest, &size, &threshold };
    CUresult cudaStatus = cuLaunchKernel(program.getFunction(), blocksPerGrid, 1, 1, THREADS_PER_BLOCK, 1, 1, 0, cuStream, args, nullptr);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "Could not launch program: kernelApplyTheshold");
    return cudaStatus;
}

int ApplyThreshold::freeMem() {
    return program.freeMem();
}

