#include <torch/extension.h>
#include <supa.h>
#include <vector>

// Forward declaration of SUPA kernel launch function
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

    // Step 1: FFT (using PyTorch's FFT)
    auto x_ft = torch::fft_rfft2(x);  // [B, C_in, H, W/2+1] complex

    // Step 2: Extract real and imaginary parts using view_as_real
    auto x_ft_ri = torch::view_as_real(x_ft);  // [B, C_in, H, W/2+1, 2]
    // Create contiguous copies
    auto x_ft_real = x_ft_ri.index({"...", 0}).contiguous();
    auto x_ft_imag = x_ft_ri.index({"...", 1}).contiguous();

    // Step 3: Extract real and imaginary parts of weights
    auto w1_ri = torch::view_as_real(weights1);
    auto w1_real = w1_ri.index({"...", 0}).contiguous();
    auto w1_imag = w1_ri.index({"...", 1}).contiguous();
    auto w2_ri = torch::view_as_real(weights2);
    auto w2_real = w2_ri.index({"...", 0}).contiguous();
    auto w2_imag = w2_ri.index({"...", 1}).contiguous();

    // Step 4: Create separate real and imag output tensors
    // Use the same device and memory format as input
    auto out_ft_real = torch::zeros({B, C_out, H, W_half}, x.options());
    auto out_ft_imag = torch::zeros({B, C_out, H, W_half}, x.options());

    // Debug: print first few values of input
    printf("DEBUG: x[0,0,0,0]=%f, x[0,0,0,1]=%f\n", x[0][0][0][0].item<float>(), x[0][0][0][1].item<float>());
    printf("DEBUG: x_ft_real[0,0,0,0]=%f, x_ft_real[0,0,0,1]=%f\n", x_ft_real[0][0][0][0].item<float>(), x_ft_real[0][0][0][1].item<float>());
    printf("DEBUG: w1_real[0,0,0,0]=%f, w1_imag[0,0,0,0]=%f\n", w1_real[0][0][0][0].item<float>(), w1_imag[0][0][0][0].item<float>());

    // Step 5: Launch SUPA kernel for positive frequencies [:modes1, :modes2]
    suError_t err = launch_complex_matmul(
        x_ft_real.data_ptr<float>(),
        x_ft_imag.data_ptr<float>(),
        w1_real.data_ptr<float>(),
        w1_imag.data_ptr<float>(),
        out_ft_real.data_ptr<float>(),
        out_ft_imag.data_ptr<float>(),
        B, C_in, C_out,
        H, W_half,
        H, W_half,
        modes1, modes2,
        0, 0,
        nullptr
    );
    printf("DEBUG: Positive kernel returned %d\n", (int)err);

    // Debug: check output after positive kernel
    printf("DEBUG: out_ft_real[0,0,0,0]=%f\n", out_ft_real[0][0][0][0].item<float>());
    printf("DEBUG: out_ft_real sum=%f\n", out_ft_real.sum().item<float>());

    check_status(err, "launch_complex_matmul positive");

    // Step 6: Extract negative frequency part
    auto x_ft_neg = x_ft.slice(2, H - modes1, H);
    auto x_ft_neg_ri = torch::view_as_real(x_ft_neg);
    auto x_ft_neg_real = x_ft_neg_ri.index({"...", 0}).contiguous();
    auto x_ft_neg_imag = x_ft_neg_ri.index({"...", 1}).contiguous();

    // Step 7: Launch SUPA kernel for negative frequencies
    err = launch_complex_matmul(
        x_ft_neg_real.data_ptr<float>(),
        x_ft_neg_imag.data_ptr<float>(),
        w2_real.data_ptr<float>(),
        w2_imag.data_ptr<float>(),
        out_ft_real.data_ptr<float>(),
        out_ft_imag.data_ptr<float>(),
        B, C_in, C_out,
        modes1, W_half,
        H, W_half,
        modes1, modes2,
        H - modes1, 0,
        nullptr
    );
    printf("DEBUG: Negative kernel returned %d\n", (int)err);
    check_status(err, "launch_complex_matmul negative");

    // Step 8: Combine real and imag into complex tensor
    auto out_ft = torch::complex(out_ft_real, out_ft_imag);

    // Step 9: IFFT
    auto result = torch::fft_irfft2(out_ft, {H, W});

    return result;
}

PYBIND11_MODULE(spectral_conv_ext, m) {
    m.def("forward", &spectral_conv_forward,
          "Spectral Convolution forward pass using SUPA kernels");
}
