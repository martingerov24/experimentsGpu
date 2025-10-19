#include "image_cuda.h"
#include "error_handling.h"
#include <cstdint>

int main() {
    image::Image<std::uint8_t> img;
    int result = img.alloc(640, 640);
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "img.alloc");

    result = img.freeMem();
    RETURN_IF_ERROR(ErrorType::DEFAULT, result, "img.freeMem");
    return 0;
}