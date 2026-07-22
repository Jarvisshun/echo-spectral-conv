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

    // Step 1: FFT (using PyTorch's FFT)
    auto x_ft = torch::fft_rfft2(x);  // [B, C_in, H, W/2+1] complex

    // Step 2: Initialize output
    auto out_ft = torch::zeros({B, C_out, H, W / 2 + 1},
                               torch::TensorOptions().dtype(torch::kComplexFloat).device(x.device()));

    // Step 3: Positive frequencies [:modes1, :modes2]
    // Use PyTorch einsum for correctness
    auto x_ft_pos = x_ft.index({torch::indexing::Slice(), torch::indexing::Slice(),
                                torch::indexing::Slice(0, modes1), torch::indexing::Slice(0, modes2)});
    auto out_pos = torch::einsum("bixy,ioxy->boxy", {x_ft_pos, weights1});
    out_ft.index_put_({torch::indexing::Slice(), torch::indexing::Slice(),
                       torch::indexing::Slice(0, modes1), torch::indexing::Slice(0, modes2)}, out_pos);

    // Step 4: Negative frequencies [-modes1:, :modes2]
    auto x_ft_neg = x_ft.index({torch::indexing::Slice(), torch::indexing::Slice(),
                                torch::indexing::Slice(H - modes1, H), torch::indexing::Slice(0, modes2)});
    auto out_neg = torch::einsum("bixy,ioxy->boxy", {x_ft_neg, weights2});
    out_ft.index_put_({torch::indexing::Slice(), torch::indexing::Slice(),
                       torch::indexing::Slice(H - modes1, H), torch::indexing::Slice(0, modes2)}, out_neg);

    // Step 5: IFFT
    auto result = torch::fft_irfft2(out_ft, {H, W});

    return result;
}

PYBIND11_MODULE(spectral_conv_ext, m) {
    m.def("forward", &spectral_conv_forward,
          "Spectral Convolution forward pass (hybrid implementation)");
}
