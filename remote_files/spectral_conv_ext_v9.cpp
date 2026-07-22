#include <torch/extension.h>
#include <supa.h>
#include <vector>

// Forward declarations
extern "C" suError_t launch_test_kernel(
    float* out_ft_real,
    float* out_ft_imag,
    int total_elements,
    suStream_t stream
);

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
    const int W_half = W / 2 + 1;

    // Create output tensors
    auto out_ft_real = torch::zeros({B, C_out, H, W_half}, x.options());
    auto out_ft_imag = torch::zeros({B, C_out, H, W_half}, x.options());

    // Test: use test kernel to write constant values
    int total_elements = B * C_out * H * W_half;
    printf("DEBUG: Testing with total_elements=%d\n", total_elements);

    suError_t err = launch_test_kernel(
        out_ft_real.data_ptr<float>(),
        out_ft_imag.data_ptr<float>(),
        total_elements,
        nullptr
    );
    printf("DEBUG: Test kernel returned %d\n", (int)err);

    // Check output
    printf("DEBUG: out_ft_real[0,0,0,0]=%f\n", out_ft_real[0][0][0][0].item<float>());
    printf("DEBUG: out_ft_imag[0,0,0,0]=%f\n", out_ft_imag[0][0][0][0].item<float>());
    printf("DEBUG: out_ft_real sum=%f\n", out_ft_real.sum().item<float>());

    check_status(err, "launch_test_kernel");

    // Combine real and imag into complex tensor
    auto out_ft = torch::complex(out_ft_real, out_ft_imag);

    // IFFT
    auto result = torch::fft_irfft2(out_ft, {H, W});

    return result;
}

PYBIND11_MODULE(spectral_conv_ext, m) {
    m.def("forward", &spectral_conv_forward,
          "Spectral Convolution forward pass using SUPA kernels");
}
