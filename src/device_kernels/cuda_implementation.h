#pragma once
#include <memory>
#include <string>
#include <vector>
#include "cuda_image.h"
#include "device_manager.h"
#include "device_buffer.h"
#include <memory>
#include "cuda.h"

namespace supreme { namespace cuda {
    /// OptionsCuda is a struct that contains the configuration options for creating BaseCuda structures.
    /// OptionsCuda itsef is not used anywhere, It is used as a base class for Options Letterbox, OptionsDisparityToDepth etc.

    /// @struct OptionsCuda
    /// @brief Configuration options for creating BaseCuda structures.
    /// This structure defines configuration settings for running CUDA kernels, including the backend
    /// processing mode, file paths for the CUDA kernels, function names within those kernels, and any
    /// specific processing modes needed for input/output data handling.
    struct OptionsCuda {
        OptionsCuda(const char* kernelFile);
        const char* kernelFile; ///< Path to the CUDA kernel file that contains the functions to be executed.(should be a ptx file)
    };


    struct CudaImplementation {
    public:
        CudaImplementation();
        /// @brief Frees any allocated GPU memory associated with CUDA operations.
        /// This method should be called to clean up GPU resources when they are no longer needed.
        virtual int freeMem() = 0;

        /// @brief Sets or creates the current CUDA context for the calling thread.
        /// Ensures that the correct CUDA context is active, allowing CUDA operations to be executed in the appropriate device environment.
        int makeCurrent();
    protected:
        Device& device; ///< Reference to the CUDA device used for operations.
    };
} // namespace cuda
} // namespace supreme
