#include <torch/extension.h>
#include <supa.h>
#include <vector>

// Forward declaration of SUPA kernel launch function
extern "C" suError_t launch_complex_matmul(
    const float* in_ft_real, const float* in_ft_imag,
    const float* weights_real, const float* weights_imag,
    float* out_ft_real, float* out_ft_imag,
    int B, int C_in, int C_out, int H, int W,
    int modes1, int modes2,
    suStream_t stream
);

static void check_status(suError_t status, const char* what) {
    TORCH_CHECK(status == suSuccess, what, " failed with SUPA status ",
                static_cast<int>(status));
}

torch::Tensor spectral_conv_forward(
    torch::Tensor x,
    torch::Tensor weights1,
    torch::Tensor weights2,
    int modes1,
    int modes2
) {
    // Input validation
    TORCH_CHECK(x.dim() == 4, "x must have shape [B, C_in, H, W]");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    const int B = x.size(0);
    const int C_in = x.size(1);
    const int H = x.size(2);
    const int W = x.size(3);

    TORCH_CHECK(weights1.dim() == 4, "weights1 must have shape [C_in, C_out, modes1, modes2]");
    TORCH_CHECK(weights1.dtype() == torch::kComplexFloat, "weights1 must be complex64");

    const int C_out = weights1.size(1);

    // Step 1: FFT (using PyTorch's FFT)
    auto x_ft = torch::fft_rfft2(x);  // [B, C_in, H, W/2+1] complex

    // Step 2: Initialize output
    auto out_ft = torch::zeros({B, C_out, H, W/2+1},
                               torch::TensorOptions().dtype(torch::kComplexFloat).device(x.device()));

    // Step 3: Complex matrix multiplication for positive frequencies
    // Extract real and imaginary parts
    auto x_ft_real = x_ft.real();
    auto x_ft_imag = x_ft.imag();
    auto w1_real = weights1.real();
    auto w1_imag = weights1.imag();
    auto out_ft_real = out_ft.real();
    auto out_ft_imag = out_ft.imag();

    // Launch SUPA kernel for positive frequencies
    check_status(launch_complex_matmul(
        x_ft_real.data_ptr<float>(),
        x_ft_imag.data_ptr<float>(),
        w1_real.data_ptr<float>(),
        w1_imag.data_ptr<float>(),
        out_ft_real.data_ptr<float>(),
        out_ft_imag.data_ptr<float>(),
        B, C_in, C_out, H, W,
        modes1, modes2,
        nullptr  // stream
    ), "launch_complex_matmul positive");

    // Step 4: Complex matrix multiplication for negative frequencies
    // For negative frequencies: [-modes1:, :modes2]
    auto x_ft_neg = x_ft.slice(2, H - modes1, H);  // [B, C_in, modes1, W/2+1]
    auto w2_real = weights2.real();
    auto w2_imag = weights2.imag();

    // Create temporary tensors for negative frequencies
    auto x_ft_neg_real = x_ft_neg.real();
    auto x_ft_neg_imag = x_ft_neg.imag();

    // Launch SUPA kernel for negative frequencies
    check_status(launch_complex_matmul(
        x_ft_neg_real.data_ptr<float>(),
        x_ft_neg_imag.data_ptr<float>(),
        w2_real.data_ptr<float>(),
        w2_imag.data_ptr<float>(),
        out_ft_real.data_ptr<float>(),
        out_ft_imag.data_ptr<float>(),
        B, C_in, C_out, modes1, W,
        modes1, modes2,
        nullptr  // stream
    ), "launch_complex_matmul negative");

    // Step 5: IFFT
    auto result = torch::fft_irfft2(out_ft, {H, W});

    return result;
}

PYBIND11_MODULE(spectral_conv_ext, m) {
    m.def("forward", &spectral_conv_forward,
          "Spectral Convolution forward pass using SUPA kernels");
}
