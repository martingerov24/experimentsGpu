#include "cuda_implementation.h"
#include <cassert>
#include <stdexcept>
#include "error_checking.h"

using namespace supreme;
using namespace supreme::cuda;

OptionsCuda::OptionsCuda(const char* kernelFile) {
    if (kernelFile == nullptr) {
        SUPREME_CHECK_NO_RET(SupremeErrorType::DEFAULT, SUPREME_FAILURE, "Kernel fil cannot be null");
        assert(kernelFile != nullptr);
    }
    this->kernelFile = kernelFile;
}

CudaImplementation::CudaImplementation()
: device(getDevice()) {
    makeCurrent();
}

int CudaImplementation::makeCurrent() {
    return device.makeCurrent();
}
