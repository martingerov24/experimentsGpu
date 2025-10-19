#pragma once
#include "cuda_implementation.h"

namespace cuda {
    struct ApplyThreshold : public CudaImplementation {
    public:
        ApplyThreshold(OptionsCuda options);

        int run(
            const cuda::DeviceBuffer& input,
            cuda::DeviceBuffer& output,
            float threshold,
            CUstream& cuStream
        );

        int freeMem() override;
    protected:
        DeviceProgram program;
        OptionsCuda options;
    };
} // namespace cuda
