#include "image.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_read.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_write.h"
#include <assert.h>
#include <algorithm>
#include "error_handling.h"

using namespace image;

template<typename T>
inline T clamp(const T& val, const T& minVal, const T& maxVal) { return std::min(std::max(val, minVal), maxVal); }

Image::~Image() {
    freeImage();
}

Image::Image(const std::string & fileName) {
    size_t pos = fileName.find_last_of('/');
    if (pos != std::string::npos) {
        name = fileName.substr(pos+1);
    }
    load(fileName);
}

inline void Image::freeImage() {
    data.clear();
    valid = 0;
    width = height = 0;
}

int Image::allocate(const int width, const int height) {
    freeImage();
    data.resize(width*height*constants::CHANNEL_COUNT);
    width = newWidth;
    height = newHeight;
    return EC_SUCCESS;
}

Image& Image::operator=(const Image &rhs) {
    if (this == &rhs) {
        return;
    }
    freeImage();
    valid = rhs.isValid();
    width = rhs.getWidth();
    height = rhs.getHeight();
    name = rhs.name;
    data.resize(width*height*constants::CHANNEL_COUNT);
    memcpy(data.data(), rhs.getData(), data.size());
    return *this;
}

Pixel Image::getPixel(const int x, const int y) const {
    return data[y*width+x];
}

Pixel Image::getPixel(const float u, const float v) const {
    int w = int(u * (width-1));
    int h = int(v * (height-1));
    w = clamp(w, 0, width-1);
    h = clamp(h, 0, height-1);
    return data[h*width+w];
}

const T* Image::getLine(const int idx) const {
    if (idx < 0 || idx >= height) {
        return nullptr;
    }
    return data.data() + idx*width;
}

template <typename T>
int Image<T>::load(const std::string & fileName) {
    freeImage();
    uint8_t* img = stbi_load(fileName.c_str(), &width, &height, &channels, 4);
    if(img == nullptr) {
        data.clear();
        return EC_FAILURE;
    }
    static_assert(constants::CHANNEL_COUNT == 4, "This code assumes 4 channels!");

    data.resize(width*height*constants::CHANNEL_COUNT);
    size_t stride = constants::CHANNEL_COUNT * width;
    if constexpr (std::is_same<T, uint8_t>::value) {
        std::memcpy(data.data(), img, data.size());
    } else if constexpr (std::is_same<T, float>::value) {
        for (int i = 0; i < height; ++i) {
            const uint8_t* line = &img[stride*i];
            for (int j = 0; j < width; ++j) {
                float r = line[constants::CHANNEL_COUNT * j + 0] * constants::SCALAR;
                float g = line[constants::CHANNEL_COUNT * j + 1] * constants::SCALAR;
                float b = line[constants::CHANNEL_COUNT * j + 2] * constants::SCALAR;
                data[i*width + j] = Color(r, g, b);
            }
        }
    } else {
        assert(false && "Unsupported pixel type");
        stbi_image_free(img);
        freeImage();
        return EC_FAILURE;
    }
    stbi_image_free(img);
    return EC_SUCCESS;
}

template <typename T>
int Image<T>::save_jpg(const std::string & fileName) const {
    std::vector<uint32_t> castedData = getDataInInt();
    return stbi_write_jpg(fileName.c_str(), width, height, 4, reinterpret_cast<uint8_t*>(castedData.data()), 85);
}


template <typename T> void        Image<T>::rename(const std::string& fName) { name = fName; }
template <typename T> int         Image<T>::getWidth()      const            { return width; }
template <typename T> int         Image<T>::getHeight()     const            { return height; }
template <typename T> int         Image<T>::getChannels()   const            { return channels; }
template <typename T> bool        Image<T>::isMemoryOwned() const            { return valid; }
template <typename T> const T*    Image<T>::getData()       const            { return data.data(); }
template <typename T> uint64_t    Image<T>::getMemUsage()   const            { return width*height*sizeof(Pixel); }
template <typename T> std::string Image<T>::getName()       const            { return name; }


template int errorCheck<SupremeErrorType::CUDA, CUresult>(CUresult status, const char* file, int line, const char* func, const char* msg);
template int errorCheck<ErrorType::DEFAULT, int>(int status, const char* file, int line, const char* func, const char* msg);
