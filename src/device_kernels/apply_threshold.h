#include "cuda_implementation.h"
#include "cuda_image.h"

namespace supreme { namespace cuda {
    struct ApplyThreshold : public CudaImplementation {
    public:
        ApplyThreshold(OptionsCuda options);

        int run(
            const supreme::cuda::DeviceBuffer& input,
            supreme::cuda::DeviceBuffer& output,
            float threshold,
            CUstream& cuStream
        );

        int freeMem() override;
    protected:
        DeviceProgram program;
        OptionsCuda options;
    };
} // namespace cuda
} // namespace supreme
