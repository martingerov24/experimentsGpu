#pragma once
#include <cuda.h>
#include <string>
#include <vector>
#include <mutex>

namespace cuda {
    // A structure managing host-to-device buffer transfers
    // Buffers are just a means to transfer data back and forth device and host
    // The buffer is in no way responsible for managing what goes where.
    // The programmer is responsible for managing device contexts and setting the right
    // context on the CUDA stack prior to every buffer invocation
    struct DeviceBuffer {
    public:
        friend struct Device;
        friend struct ThreadData;

        DeviceBuffer(const DeviceBuffer& other) noexcept;
        DeviceBuffer& operator=(const DeviceBuffer& other) noexcept;

        DeviceBuffer(DeviceBuffer&& other) noexcept;
        DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

        DeviceBuffer(void* buffer, size_t size);
        DeviceBuffer();
        ~DeviceBuffer();
        // Allocate a device buffer of given size
        [[nodiscard]] int alloc(size_t size);
        // Free any resources owned
        [[nodiscard]] int freeMem();
        // Synchronously upload a given host buffer to the device
        [[nodiscard]] int upload(void* host, size_t size);
        // Upload a given host buffer to the device ASYNCHRONOUSLY
        [[nodiscard]] int uploadAsync(void* host, size_t size, CUstream stream);
        //Download a device buffer into the given host pointer. Pointer MUST point to a large enough buffer!
        [[nodiscard]] int download(void* host) const;
        // Download buffer from the device ASYNCHRONOUSLY
        [[nodiscard]] int downloadAsync(void* host, CUstream stream) const;
        // Returns the device pointer associated with this DeviceBuffer
        const void* get() const { return buffer; }
        // Returns the device pointer associated with this DeviceBuffer not const
        void* get() { return buffer; }
        // Returns the size of the buffer allocated on the device
        size_t getSize() const { return size; }
    private:
        void* buffer = nullptr; // Pointer to the buffer on the device
        size_t size = 0; // Size of the buffer in bytes
        bool ownMemory = true;
    };
} // namespace cuda
