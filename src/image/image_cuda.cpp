#include "image_cuda.h"
#include "stb_read.hpp"
#include "stb_write.hpp"
#include "error_handling.h"

#include "spdlog/spdlog.h"
#include <algorithm>
#include <cstring>
#include <cassert>

using namespace image;

template <typename T>
CudaImage<T>::CudaImage()
: Image<T>()
, deviceBuffer() {
    static_assert(std::is_same<T, uint8_t>::value || std::is_same<T, float>::value, "CudaImage<T> only supports uint8_t or float.");
}

template <typename T>
CudaImage<T>::~CudaImage() {
    int result = freeMem();
    if (result != EC_SUCCESS) {
        spdlog::error("Could not free CudaImage resources in destructor");
    }
}

template <typename T>
CudaImage<T>::CudaImage(const std::string& fileName) {
    int result = load(fileName);
    PRINT_ERROR_NO_RET(ErrorType::DEFAULT, result, "Failed to load image from file");
}

template <typename T>
[[nodiscard]] int CudaImage<T>::freeMem() {
    int result = deviceBuffer.freeMem();
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to free device buffer memory");
    result = Image<T>::freeMem();
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to free image memory");
    return EC_SUCCESS;
}

template <typename T>
[[nodiscard]] int CudaImage<T>::alloc(const int w, const int h, const int c) {
    int result = freeMem();
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to free existing image memory");
    if (w <= 0 || h <= 0) {
        return EC_FAILURE;
    }
    this->width = w;
    this->height = h;
    this->channels = c;
    result = deviceBuffer.alloc(static_cast<size_t>(this->width) * this->height * this->channels * sizeof(T));
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to allocate device memory for image");
    this->ownMemory = true;
    return EC_SUCCESS;
}

template <typename T>
[[nodiscard]] int CudaImage<T>::load(const std::string& fileName) {
    int result = freeMem();
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to free existing image memory");
    unsigned char* img = stbi_load(fileName.c_str(), &this->width, &this->height, &this->channels, constants::RGBA_CHANNEL_COUNT);
    if (img == nullptr) {
        return EC_FAILURE;
    }

    const size_t expectedSize = static_cast<size_t>(this->width) * this->height * this->channels;
    result = deviceBuffer.alloc(expectedSize * sizeof(T));
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to allocate device memory for image");

    if constexpr (std::is_same<T, uint8_t>::value) {
        result = deviceBuffer.upload((void*)img, expectedSize * sizeof(uint8_t));
        RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to upload image data to device");
    } else if constexpr (std::is_same<T, float>::value) {
        const float scalar = constants::SCALAR;
        std::vector<float> tempData(expectedSize);
        for (size_t i = 0; i < expectedSize; ++i) {
            tempData[i] = static_cast<float>(img[i]) * scalar;
        }
        result = deviceBuffer.upload((void*)tempData.data(), expectedSize * sizeof(float));
        RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to upload image data to device");
    }

    stbi_image_free(img);
    this->ownMemory = true;
    this->name = fileName;
    return EC_SUCCESS;
}

template <typename T>
[[nodiscard]] int CudaImage<T>::save_jpg(const std::string& fileName) const {
    if (!this->ownMemory) {
        return EC_FAILURE;
    }

    std::vector<T> devData(this->width * this->height * this->channels);
    int result = deviceBuffer.download(devData.data());
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to download image data from device");

    if constexpr (std::is_same<T, float>::value) {
        std::vector<uint8_t> out(devData.size());
        for (size_t i = 0; i < devData.size(); ++i) {
            float v = clamp<float>(devData[i], 0.0f, 1.0f) * 255.0f + 0.5f;
            out[i] = static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
        }
        return stbi_write_jpg(fileName.c_str(), this->width, this->height, this->channels, reinterpret_cast<const void*>(out.data()), 90);
    } else {
        return stbi_write_jpg(fileName.c_str(), this->width, this->height, this->channels, reinterpret_cast<const void*>(devData.data()), 90);
    }
}

template <typename T>
const void* CudaImage<T>::getData() const { return deviceBuffer.get(); }

template <typename T>
uint64_t CudaImage<T>::getMemUsage() const {
    return deviceBuffer.getSize();
}

template struct image::CudaImage<uint8_t>;
template struct image::CudaImage<float>;