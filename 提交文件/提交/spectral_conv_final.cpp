#include <torch/extension.h>
#include <vector>
#include <stdexcept>

// Input validation helper
static void check_inputs(
    const torch::Tensor& x,
    const torch::Tensor& weights1,
    const torch::Tensor& weights2,
    int modes1,
    int modes2
) {
    TORCH_CHECK(x.dim() == 4, "x must have shape [B, C_in, H, W], got ", x.dim(), "D");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32, got ", x.dtype());
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    TORCH_CHECK(weights1.dim() == 4, "weights1 must have shape [C_in, C_out, modes1, modes2]");
    TORCH_CHECK(weights1.dtype() == torch::kComplexFloat, "weights1 must be complex64");
    TORCH_CHECK(weights2.sizes() == weights1.sizes(), "weights1 and weights2 must have same shape");

    TORCH_CHECK(modes1 > 0 && modes2 > 0, "modes must be positive, got modes1=", modes1, " modes2=", modes2);

    const int H = x.size(2);
    const int W = x.size(3);
    TORCH_CHECK(modes1 <= H / 2 + 1, "modes1 (", modes1, ") exceeds H/2+1 (", H / 2 + 1, ")");
    TORCH_CHECK(modes2 <= W / 2 + 1, "modes2 (", modes2, ") exceeds W/2+1 (", W / 2 + 1, ")");
}

// Optimized 2D Spectral Convolution with memory efficiency
class SpectralConvFunction : public torch::autograd::Function<SpectralConvFunction> {
public:
    static torch::Tensor forward(
        torch::autograd::AutogradContext *ctx,
        torch::Tensor x,
        torch::Tensor weights1,
        torch::Tensor weights2,
        int modes1,
        int modes2
    ) {
        check_inputs(x, weights1, weights2, modes1, modes2);

        const int B = x.size(0);
        const int C_in = x.size(1);
        const int H = x.size(2);
        const int W = x.size(3);
        const int C_out = weights1.size(1);

        // Step 1: FFT
        auto x_ft = torch::fft_rfft2(x);

        // Step 2: Initialize output
        auto out_ft = torch::zeros({B, C_out, H, W / 2 + 1},
                                   torch::TensorOptions().dtype(torch::kComplexFloat).device(x.device()));

        // Step 3: Positive frequencies - use narrow() for memory efficiency
        auto x_ft_pos = x_ft.narrow(2, 0, modes1).narrow(3, 0, modes2);
        auto out_pos = torch::einsum("bixy,ioxy->boxy", {x_ft_pos, weights1});
        out_ft.narrow(2, 0, modes1).narrow(3, 0, modes2).copy_(out_pos);

        // Step 4: Negative frequencies
        auto x_ft_neg = x_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2);
        auto out_neg = torch::einsum("bixy,ioxy->boxy", {x_ft_neg, weights2});
        out_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2).copy_(out_neg);

        // Save for backward
        ctx->save_for_backward({x_ft, weights1, weights2});
        ctx->saved_data["modes1"] = modes1;
        ctx->saved_data["modes2"] = modes2;
        ctx->saved_data["H"] = H;
        ctx->saved_data["W"] = W;

        // Step 5: IFFT
        return torch::fft_irfft2(out_ft, {H, W});
    }

    static torch::autograd::tensor_list backward(
        torch::autograd::AutogradContext *ctx,
        torch::autograd::tensor_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto x_ft = saved[0];
        auto weights1 = saved[1];
        auto weights2 = saved[2];
        int modes1 = ctx->saved_data["modes1"].toInt();
        int modes2 = ctx->saved_data["modes2"].toInt();
        int H = ctx->saved_data["H"].toInt();
        int W = ctx->saved_data["W"].toInt();

        auto grad_output = grad_outputs[0];

        // FFT of grad_output
        auto grad_ft = torch::fft_rfft2(grad_output);

        // Initialize grad_x_ft
        auto grad_x_ft = torch::zeros_like(x_ft);

        // Positive frequencies gradient
        auto grad_ft_pos = grad_ft.narrow(2, 0, modes1).narrow(3, 0, modes2);
        auto x_ft_pos = x_ft.narrow(2, 0, modes1).narrow(3, 0, modes2);

        auto grad_x_pos = torch::einsum("boxy,ioxy->bixy", {grad_ft_pos, weights1.conj()});
        grad_x_ft.narrow(2, 0, modes1).narrow(3, 0, modes2).copy_(grad_x_pos);

        auto grad_w1 = torch::einsum("bixy,boxy->ioxy", {x_ft_pos.conj(), grad_ft_pos});

        // Negative frequencies gradient
        auto grad_ft_neg = grad_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2);
        auto x_ft_neg = x_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2);

        auto grad_x_neg = torch::einsum("boxy,ioxy->bixy", {grad_ft_neg, weights2.conj()});
        grad_x_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2).copy_(grad_x_neg);

        auto grad_w2 = torch::einsum("bixy,boxy->ioxy", {x_ft_neg.conj(), grad_ft_neg});

        // Scale by 1/(H*W) to match PyTorch's "backward" normalization
        auto scale = 1.0 / (H * W);
        grad_w1 = grad_w1 * scale;
        grad_w2 = grad_w2 * scale;

        // IFFT to get grad_x
        auto grad_x = torch::fft_irfft2(grad_x_ft, {H, W});

        return {grad_x, grad_w1, grad_w2, torch::Tensor(), torch::Tensor()};
    }
};

// Wrapper function for Python binding
torch::Tensor spectral_conv_forward(
    torch::Tensor x,
    torch::Tensor weights1,
    torch::Tensor weights2,
    int modes1,
    int modes2
) {
    return SpectralConvFunction::apply(x, weights1, weights2, modes1, modes2);
}

PYBIND11_MODULE(spectral_conv_ext, m) {
    m.def("forward", &spectral_conv_forward,
          "2D Spectral Convolution forward pass with autograd support\n\n"
          "Args:\n"
          "    x: Input tensor [B, C_in, H, W] (float32)\n"
          "    weights1: Positive frequency weights [C_in, C_out, modes1, modes2] (complex64)\n"
          "    weights2: Negative frequency weights [C_in, C_out, modes1, modes2] (complex64)\n"
          "    modes1: Number of frequency modes in dimension 1\n"
          "    modes2: Number of frequency modes in dimension 2\n\n"
          "Returns:\n"
          "    Output tensor [B, C_out, H, W] (float32)");
}
