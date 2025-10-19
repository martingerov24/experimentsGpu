#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include "constants.h"

template <typename T>
inline T clamp(
    const T& v,
    const T& minV,
    const T& maxV
);

namespace image {
    /// Struct performing basic operations with images
    /// Allows loading and storing of images from and to disk,
    /// image allocation with given width and height and access to the buffer where the image is stored.
    template <typename T>
    struct Image {
    public:
        Image();
        ~Image();
        Image(const Image& rhs) = delete;
        explicit Image(const std::string& fileName);
        Image& operator=(const Image& rhs) = delete;
        int getWidth() const;
        int getHeight() const;
        int getChannels() const;
        std::string getName() const;

        virtual const void* getData() const;
        /// Returns the memory used by the image in bytes.
        virtual uint64_t getMemUsage() const;

        /// Loads an image from disk
        /// @param fileName Location on disk to load the image from
        [[nodiscard]] virtual int load(const std::string& fileName);

        /// Saves this image to disk
        /// @param fileName Where to store the image
        [[nodiscard]] virtual int save_jpg(const std::string& fileName) const;

        /// Allocates memory to store an image of size width x height
        [[nodiscard]] virtual int alloc(
            const int width,
            const int height,
            const int channels = constants::RGBA_CHANNEL_COUNT
        );

        /// Helper function that deallocates all memory used by this class
        [[nodiscard]] virtual int freeMem();

        /// Renames the image with the name provided
        void rename(const std::string& fileName);

        /// True if this class holds a valid image and false otherwise
        bool isMemoryOwned() const;
    private:
        std::vector<T> data;///< Pointer to the colors buffer
    protected:
        std::string name; ///< Name of the image. If loaded from file this is the name of the file. Defaults to "unnamed"
        int width; ///< Width of the image loaded
        int height; ///< Height of the image loaded
        int channels; ///< Channels of the image loaded
        bool ownMemory; ///< If the memory is owned or not
    };
} // namespace image
