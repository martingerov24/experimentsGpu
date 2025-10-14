#pragma once
#include "cuda_implementation.h"
#include "cuda_image.h"

namespace supreme { namespace cuda {
    /// @struct OptionsDisparityToDepth
    /// @brief Configuration options for converting disparity images to depth maps using CUDA.
    /// Inherits from OptionsCuda and includes parameters for setting the conversion matrix, scaling factors,
    /// and units for depth conversion.
    struct OptionsDisparityToDepth : OptionsCuda {
        OptionsDisparityToDepth(
            const char* kernelFile,
            const float scaleFactor
        );
        float scaleFactor; ///< Scaling factor applied to the depth values.
    };

    struct DisparityToDepth : public CudaImplementation {
    public:
        DisparityToDepth(OptionsDisparityToDepth& options);

        int run(
            const supreme::image::ImageCuda& input,
            supreme::image::ImageCuda& output,
            const supreme::cuda::DeviceBuffer& qMatrix,
            CUstream& cuStream
        );

        int freeMem() override;
    protected:
        DeviceProgram program;
        OptionsDisparityToDepth options;
    };
} // namespace cuda
} // namespace supreme
