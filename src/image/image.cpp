#include "image.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_read.hpp"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_write.hpp"
#include "error_handling.h"

#include "spdlog/spdlog.h"
#include <algorithm>
#include <cstring>
#include <cassert>

using namespace image;

template <typename T>
Image<T>::Image()
: width(0)
, height(0)
, channels(0)
, ownMemory(false)
, name("unnamed") {
    static_assert(std::is_same<T, uint8_t>::value || std::is_same<T, float>::value, "Image<T> only supports uint8_t or float.");
};

template <typename T>
Image<T>::~Image() {
    int result = freeMem();
    if (result != EC_SUCCESS) {
        spdlog::error("Could not free Image resources in destructor");
    }
}

template <typename T>
Image<T>::Image(const std::string& fileName) {
    int result = load(fileName);
    PRINT_ERROR_NO_RET(ErrorType::DEFAULT, result, "Failed to load image from file");
}

template <typename T>
[[nodiscard]] int Image<T>::freeMem() {
    data.clear();
    data.shrink_to_fit();
    width = height = 0;
    ownMemory = false;
    return EC_SUCCESS;
}

template <typename T>
[[nodiscard]] int Image<T>::alloc(const int w, const int h, const int ch) {
    int result = freeMem();
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to free existing image memory");
    if (w <= 0 || h <= 0) {
        return EC_FAILURE;
    }
    width = w;
    height = h;
    channels = ch;
    data.resize(static_cast<size_t>(width) * height * channels);
    ownMemory = true;
    return EC_SUCCESS;
}

template <typename T>
[[nodiscard]] int Image<T>::load(const std::string& fileName) {
    int result = freeMem();
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "Failed to free existing image memory");
    unsigned char* img = stbi_load(fileName.c_str(), &width, &height, &channels, constants::RGBA_CHANNEL_COUNT);
    if (img == nullptr) {
        return EC_FAILURE;
    }

    data.resize(static_cast<size_t>(width) * height * channels);
    const size_t N = data.size();

    if constexpr (std::is_same<T, uint8_t>::value) {
        std::memcpy(data.data(), img, N * sizeof(uint8_t));
    } else if constexpr (std::is_same<T, float>::value) {
        const float scalar = constants::SCALAR;
        for (size_t i = 0; i < N; ++i) {
            data[i] = static_cast<float>(img[i]) * scalar;
        }
    }

    stbi_image_free(img);
    ownMemory = true;
    name = fileName;
    return EC_SUCCESS;
}

template <typename T>
[[nodiscard]] int Image<T>::save_jpg(const std::string& fileName) const {
    if (ownMemory == false) {
        return EC_FAILURE;
    }

    if constexpr (std::is_same<T, uint8_t>::value) {
        return stbi_write_jpg(fileName.c_str(), width, height, channels, reinterpret_cast<const void*>(data.data()), 90);
    } else {
        std::vector<uint8_t> buf(data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            buf[i] = static_cast<uint8_t>(clamp(data[i], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
        return stbi_write_jpg(fileName.c_str(), width, height, channels, reinterpret_cast<const void*>(buf.data()), 90);
    }
}

template <typename T>
const void* Image<T>::getData() const { return data.data(); }

template <typename T>
int Image<T>::getWidth() const { return width; }

template <typename T>
int Image<T>::getHeight() const { return height; }

template <typename T>
int Image<T>::getChannels() const { return channels; }

template <typename T>
std::string Image<T>::getName() const { return name; }

template <typename T>
uint64_t Image<T>::getMemUsage() const {
    return static_cast<uint64_t>(data.size()) * sizeof(T);
}

template <typename T>
bool Image<T>::isMemoryOwned() const { return ownMemory; }

template <typename T>
void Image<T>::rename(const std::string& fileName) { name = fileName; }

template struct image::Image<uint8_t>;
template struct image::Image<float>;

template <typename T>
T clamp(const T& v, const T& minV, const T& maxV) {
    return std::min(std::max(v, minV), maxV);
}

template float clamp<float>(const float&, const float&, const float&);
template int clamp<int>(const int&, const int&, const int&);