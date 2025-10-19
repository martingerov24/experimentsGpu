
#include "device_buffer.h"
#include "error_handling.h"
#include <cassert>

using namespace cuda;

DeviceBuffer::DeviceBuffer()
: buffer(NULL)
, size(0)
, ownMemory(true) {} // Default constructor initializes an empty buffer that owns its memory

DeviceBuffer::DeviceBuffer(
    void* buffer,
    size_t size
): buffer(buffer)
, size(size)
, ownMemory(false) {} // Note: We are intentionally not owning the memory here

DeviceBuffer::~DeviceBuffer() {
    int result = freeMem();
    PRINT_ERROR_NO_RET(ErrorType::DEFAULT, result, "freeMem in ~DeviceBuffer");
}

DeviceBuffer::DeviceBuffer(const DeviceBuffer& other) noexcept {
    buffer = other.buffer;
    size = other.size;
    ownMemory = other.ownMemory;
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
: buffer(other.buffer)
, size(other.size)
, ownMemory(other.ownMemory) {
    other.buffer = nullptr;
    other.size = 0;
    other.ownMemory = true;
}

DeviceBuffer& DeviceBuffer::operator=(const DeviceBuffer& other) noexcept {
    if (this != &other) {
        buffer = other.buffer;
        size = other.size;
        ownMemory = other.ownMemory;
    }
    return *this;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        int result = freeMem();
        if (result != EC_SUCCESS) {
            // If we fail to free memory, we should not proceed with the move
            return *this;
        }

        buffer = other.buffer;
        size = other.size;
        ownMemory = other.ownMemory;

        other.buffer = nullptr;
        other.size = 0;
        other.ownMemory = true; // Reset the other buffer to own its memory
    }
    return *this;
}

int DeviceBuffer::alloc(size_t size) {
    if (ownMemory == false) {
        RETURN_IF_ERROR(ErrorType::DEFAULT, EC_FAILURE, "Cannot allocate memory for a DeviceBuffer that does not own its memory");
    }
    CUresult err = CUDA_SUCCESS;
    if (buffer) {
        int result = freeMem();
        RETURN_IF_ERROR(ErrorType::DEFAULT, result, "freeMem");
    }
    if (size != 0) {
        err = cuMemAlloc((CUdeviceptr*)&buffer, size);
        RETURN_IF_ERROR(ErrorType::CUDA, err, "cuMemAlloc");
    }
    this->size = size;
    return EC_SUCCESS;
}

int DeviceBuffer::upload(void* host, size_t size) {
    return uploadAsync(host, size, nullptr);
}

int DeviceBuffer::uploadAsync(void* host, size_t size, CUstream stream) {
    if (!buffer) return CUDA_ERROR_NOT_INITIALIZED;
    if (size > this->size) return CUDA_ERROR_OUT_OF_MEMORY;

    CUresult err = CUDA_SUCCESS;
    if(stream == nullptr) {
        err = cuMemcpyHtoD((CUdeviceptr)buffer, host, size);
    } else {
        err = cuMemcpyHtoDAsync((CUdeviceptr)buffer, host, size, stream);
    }

    RETURN_IF_ERROR(ErrorType::CUDA, err, "cuMemcpyHtoD");
    return EC_SUCCESS;
}

int DeviceBuffer::download(void* host) const {
    return downloadAsync(host, nullptr);
}

int DeviceBuffer::downloadAsync(void* host, CUstream stream) const {
    assert(host != nullptr);
    CUresult err;
    if (stream == nullptr) {
        err = cuMemcpyDtoH(host, (CUdeviceptr)buffer, size);
    } else {
        err = cuMemcpyDtoHAsync(host, (CUdeviceptr)buffer, size, stream);
    }

    RETURN_IF_ERROR(ErrorType::CUDA, err, "cuMemcpyDtoH");
    return EC_SUCCESS;
}

int DeviceBuffer::freeMem() {
    if (ownMemory == false) {
        return EC_SUCCESS; // If we don't own the memory, we don't free it
    }
    CUresult err = CUDA_SUCCESS;
    if (buffer) {
        err = cuMemFree((CUdeviceptr)buffer);
        RETURN_IF_ERROR(ErrorType::CUDA, err, "cuMemFree");
        buffer = NULL;
        size = 0;
    }
    return EC_SUCCESS;
}
