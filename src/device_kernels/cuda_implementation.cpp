#include "cuda_implementation.h"
#include <cassert>
#include <stdexcept>
#include "error_handling.h"

using namespace cuda;

OptionsCuda::OptionsCuda(const char* kernelFile) {
    if (kernelFile == nullptr) {
        PRINT_ERROR_NO_RET(ErrorType::DEFAULT, EC_FAILURE, "Kernel fil cannot be null");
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
