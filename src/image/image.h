#pragma once
#include <string>
#include <vector>
#include "constants.h"

namespace image {
    using Pixel = T[constants::CHANNEL_COUNT];
    /// Struct performing basic operations with images
    /// Allows loading and storing of images from and to disk,
    /// image allocation with given width and height and access to the buffer where the image is stored.
    template<typename T>
    struct Image {
    private:
        /// Helper function that deallocates all memory used by this class
        void freeImage();
    public:
        ///Structors...
        Image();
        ~Image();
        Image(const Image& rhs);
        Image(const std::string & fileName);
        Image & operator=(const Image& rhs);

        const T*    getData() const;
        const T*    getLine(const int idx) const;
        Pixel       getPixel(const int w, const int h) const;
        Pixel       getPixel(const float u, const float v) const;
        int         getWidth() const;
        int         getHeight() const;
        int         getChannels() const;
        std::string getName() const;

        /// Returns the memory used by the image in bytes.
        uint64_t getMemUsage() const;

        /// Loads an image from disk
        /// @param fileName Location on disk to load the image from
        int load(const std::string& fileName);

        /// Saves this image to disk
        /// @param fileName Where to store the image
        int save_jpg(const std::string& fileName) const;

        /// Allocates memory to store an image of size width x height
        int allocate(const int width, const int height);

        /// Renames the image with the name provided
        void rename(const std::string& fileName);

        /// True if this class holds a valid image and false otherwise
        bool isMemoryOwned() const;
    private:
        std::vector<T> data; ///< Pointer to the colors buffer
        std::string name;    ///< Name of the image. If loaded from file this is the name of the file. Defaults to "unnamed"
        int width;           ///< Width of the image loaded
        int height;          ///< Height of the image loaded
        int channels;        ///< Channels of the image loaded
        bool ownMemory;      ///< If the memory is owned or not
    };
}