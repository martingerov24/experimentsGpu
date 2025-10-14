#pragma once
#include "cuda_implementation.h"
#include "cuda_image.h"

namespace supreme { namespace cuda {
    /// @struct ExtractZChannel
    /// @brief Configuration options for extracting the Z-channel from a depth image using CUDA.
    /// Inherits from OptionsCuda and includes parameters for specifying the input image dimensions,
    /// number of channels, and whether to convert the depth values to centimeters.
    struct OptionsExtractZChannel : OptionsCuda {
        OptionsExtractZChannel(const char* kernelFile, const bool convertToCm);
        bool convertToCm; ///< Flag indicating whether to convert the depth values to centimeters.
    };

    struct ExtractZChannel : public CudaImplementation {
    public:
        ExtractZChannel(OptionsExtractZChannel& options);

        int run(
            const supreme::image::ImageCuda& input,
            supreme::image::ImageCuda& output,
            CUstream& cuStream
        );

        int freeMem() override;
    private:
        DeviceProgram program;
        OptionsExtractZChannel options;
    };
} // namespace cuda
} // namespace supreme
