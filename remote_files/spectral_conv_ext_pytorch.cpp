#include <torch/extension.h>
#include <vector>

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

    // Step 1: FFT
    auto x_ft = torch::fft_rfft2(x);  // [B, C_in, H, W/2+1] complex

    // Step 2: Initialize output
    auto out_ft = torch::zeros({B, C_out, H, W / 2 + 1},
                               torch::TensorOptions().dtype(torch::kComplexFloat).device(x.device()));

    // Step 3: Positive frequencies [:modes1, :modes2]
    // out_ft[:, :, :modes1, :modes2] = einsum("bixy,ioxy->boxy", x_ft[:, :, :modes1, :modes2], weights1)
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
          "Spectral Convolution forward pass (PyTorch implementation)");
}
