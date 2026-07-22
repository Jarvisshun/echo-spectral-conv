#pragma once

#include <supa.h>

// Test kernel that writes constant values
extern "C" suError_t launch_test_kernel(
    float* out_ft_real,
    float* out_ft_imag,
    int total_elements,
    suStream_t stream
);

// Complex matrix multiplication for spectral convolution
extern "C" suError_t launch_complex_matmul(
    const float* in_ft_real, const float* in_ft_imag,
    const float* weights_real, const float* weights_imag,
    float* out_ft_real, float* out_ft_imag,
    int B, int C_in, int C_out,
    int in_H, int in_W,
    int out_H, int out_W,
    int modes1, int modes2,
    int out_offset_i, int out_offset_j,
    suStream_t stream
);
