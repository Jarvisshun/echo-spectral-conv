#include <torch/extension.h>
#include <vector>

// Forward pass implementation
torch::Tensor spectral_conv_forward_impl(
    torch::Tensor x,
    torch::Tensor weights1,
    torch::Tensor weights2,
    int modes1,
    int modes2
) {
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

    // Step 3: Positive frequencies [:modes1, :modes2]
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
    return torch::fft_irfft2(out_ft, {H, W});
}

// Custom autograd Function for Spectral Convolution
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
        // Save for backward
        ctx->save_for_backward({x, weights1, weights2});
        ctx->saved_data["modes1"] = modes1;
        ctx->saved_data["modes2"] = modes2;

        return spectral_conv_forward_impl(x, weights1, weights2, modes1, modes2);
    }

    static torch::autograd::tensor_list backward(
        torch::autograd::AutogradContext *ctx,
        torch::autograd::tensor_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto x = saved[0];
        auto weights1 = saved[1];
        auto weights2 = saved[2];
        int modes1 = ctx->saved_data["modes1"].toInt();
        int modes2 = ctx->saved_data["modes2"].toInt();

        auto grad_output = grad_outputs[0];
        const int B = x.size(0);
        const int C_in = x.size(1);
        const int H = x.size(2);
        const int W = x.size(3);
        const int C_out = weights1.size(1);

        // FFT of input
        auto x_ft = torch::fft_rfft2(x);

        // FFT of grad_output
        auto grad_ft = torch::fft_rfft2(grad_output);

        // Initialize grad_x_ft
        auto grad_x_ft = torch::zeros({B, C_in, H, W / 2 + 1},
                                       torch::TensorOptions().dtype(torch::kComplexFloat).device(x.device()));

        // Initialize grad_weights
        auto grad_w1 = torch::zeros_like(weights1);
        auto grad_w2 = torch::zeros_like(weights2);

        // Positive frequencies gradient
        // grad_x_ft[:, :, :modes1, :modes2] = einsum("boxy,ioxy->bixy", grad_ft[:, :, :modes1, :modes2], weights1.conj())
        auto grad_ft_pos = grad_ft.index({torch::indexing::Slice(), torch::indexing::Slice(),
                                          torch::indexing::Slice(0, modes1), torch::indexing::Slice(0, modes2)});
        auto grad_x_pos = torch::einsum("boxy,ioxy->bixy", {grad_ft_pos, weights1.conj()});
        grad_x_ft.index_put_({torch::indexing::Slice(), torch::indexing::Slice(),
                              torch::indexing::Slice(0, modes1), torch::indexing::Slice(0, modes2)}, grad_x_pos);

        // grad_w1 = einsum("bixy,boxy->ioxy", x_ft[:, :, :modes1, :modes2].conj(), grad_ft[:, :, :modes1, :modes2]) / B
        auto x_ft_pos = x_ft.index({torch::indexing::Slice(), torch::indexing::Slice(),
                                    torch::indexing::Slice(0, modes1), torch::indexing::Slice(0, modes2)});
        grad_w1.index_put_({torch::indexing::Slice(), torch::indexing::Slice(),
                            torch::indexing::Slice(), torch::indexing::Slice()},
                           torch::einsum("bixy,boxy->ioxy", {x_ft_pos.conj(), grad_ft_pos}) / B);

        // Negative frequencies gradient
        auto grad_ft_neg = grad_ft.index({torch::indexing::Slice(), torch::indexing::Slice(),
                                          torch::indexing::Slice(H - modes1, H), torch::indexing::Slice(0, modes2)});
        auto grad_x_neg = torch::einsum("boxy,ioxy->bixy", {grad_ft_neg, weights2.conj()});
        grad_x_ft.index_put_({torch::indexing::Slice(), torch::indexing::Slice(),
                              torch::indexing::Slice(H - modes1, H), torch::indexing::Slice(0, modes2)}, grad_x_neg);

        auto x_ft_neg = x_ft.index({torch::indexing::Slice(), torch::indexing::Slice(),
                                    torch::indexing::Slice(H - modes1, H), torch::indexing::Slice(0, modes2)});
        grad_w2.index_put_({torch::indexing::Slice(), torch::indexing::Slice(),
                            torch::indexing::Slice(), torch::indexing::Slice()},
                           torch::einsum("bixy,boxy->ioxy", {x_ft_neg.conj(), grad_ft_neg}) / B);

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
          "Spectral Convolution forward pass with autograd support");
}
