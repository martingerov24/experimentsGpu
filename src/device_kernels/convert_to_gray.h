#pragma once
#include "cuda_implementation.h"
#include <cudaEGL.h>
#include "cuda_image.h"
#include "surface_image.h"

namespace supreme { namespace cuda {
    /// @struct OptionsConvertToGray
    /// @brief Configuration options for converting color images to grayscale using CUDA.
    /// Inherits from OptionsCuda and includes parameters for setting the weights of the RGB channels.
    struct OptionsConvertToGray :  OptionsCuda {
        OptionsConvertToGray(
            const char* kernelFile,
            const float rWeight,
            const float gWeight,
            const float bWeight
        );
        float rWeight; ///< Weight for the red channel.
        float gWeight; ///< Weight for the green channel.
        float bWeight; ///< Weight for the blue channel.
    };

    struct ConvertToGray : public CudaImplementation {
    public:
        ConvertToGray(OptionsConvertToGray& options);

        int run(
            const supreme::image::ImageSurface& input,
            supreme::image::ImageCuda& output,
            CUstream& cuStream
        );

        int run(
            const supreme::image::ImageCuda& input,
            supreme::image::ImageCuda& output,
            CUstream& cuStream
        );

        int freeMem() override;
    private:
        CUgraphicsResource pResource = nullptr;
        DeviceProgram program;
        OptionsConvertToGray options;
    };
} // namespace cuda
} // namespace supreme
