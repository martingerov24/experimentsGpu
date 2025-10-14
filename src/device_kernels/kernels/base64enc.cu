#include "cuda.h"

__constant__ char base64_table[65] =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

extern "C" __global__
void base64EncodeKernel(const uint8_t* __restrict__ src, char* __restrict__ out, const size_t len, const size_t output_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int input_idx = idx * 3;
    int output_idx = idx * 4;

    if (input_idx >= len || idx < 0 || output_idx >= output_len) {
        return;
    }

    char output_data[4];
    output_data[0] = '=';
    output_data[1] = '=';
    output_data[2] = '=';
    output_data[3] = '=';

    if (input_idx + 2 < len) {
        output_data[0] = base64_table[src[input_idx] >> 2];
        output_data[1] = base64_table[((src[input_idx] & 0x03) << 4) | (src[input_idx + 1] >> 4)];
        output_data[2] = base64_table[((src[input_idx + 1] & 0x0f) << 2) | (src[input_idx + 2] >> 6)];
        output_data[3] = base64_table[src[input_idx + 2] & 0x3f];
    } else { //Unlikely
        int paddingNeeded = len - input_idx;
        if (!paddingNeeded) {
            return;
        }

        output_data[0] = base64_table[src[input_idx] >> 2];
        int getIdx = ((src[input_idx] & 0x03) << 4);
        if(paddingNeeded == 2) {
            getIdx |= (src[input_idx + 1] >> 4);
            output_data[2]  = base64_table[(src[input_idx + 1] & 0x0f) << 2];
        }
        output_data[1] = base64_table[getIdx];
    }

    out[output_idx]   = output_data[0];
    out[output_idx+1] = output_data[1];
    out[output_idx+2] = output_data[2];
    out[output_idx+3] = output_data[3];
}