#pragma once
#include "device_buffer.h"
#include "image.h"

namespace image {
    template<typename T>
    struct CudaImage : protected Image<T> {
    public:
        CudaImage();
        ~CudaImage();
        CudaImage(const CudaImage& rhs);
        explicit CudaImage(const std::string& fileName);
        CudaImage& operator=(const CudaImage& rhs);

        [[nodiscard]] int load(const std::string& fileName) override;
        [[nodiscard]] int save_jpg(const std::string& fileName) const override;

        [[nodiscard]] int alloc(
            const int width,
            const int height,
            const int channels = constants::RGBA_CHANNEL_COUNT
        ) override;
        [[nodiscard]] int freeMem() override;

        const void* getData() const override;
        uint64_t getMemUsage() const;
        bool isMemoryOwned() const;
    private:
        cuda::DeviceBuffer deviceBuffer;
    };
} // namespace image
