#include <torch/extension.h>
#include <vector>

// Optimized Spectral Convolution with memory efficiency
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
        const int B = x.size(0);
        const int C_in = x.size(1);
        const int H = x.size(2);
        const int W = x.size(3);
        const int C_out = weights1.size(1);

        // Step 1: FFT
        auto x_ft = torch::fft_rfft2(x);

        // Step 2: Initialize output (only allocate what we need)
        auto out_ft = torch::zeros({B, C_out, H, W / 2 + 1},
                                   torch::TensorOptions().dtype(torch::kComplexFloat).device(x.device()));

        // Step 3: Positive frequencies - fuse indexing and einsum
        // Use narrow() for memory-efficient slicing
        auto x_ft_pos = x_ft.narrow(2, 0, modes1).narrow(3, 0, modes2);
        auto out_pos = torch::einsum("bixy,ioxy->boxy", {x_ft_pos, weights1});
        out_ft.narrow(2, 0, modes1).narrow(3, 0, modes2).copy_(out_pos);

        // Step 4: Negative frequencies
        auto x_ft_neg = x_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2);
        auto out_neg = torch::einsum("bixy,ioxy->boxy", {x_ft_neg, weights2});
        out_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2).copy_(out_neg);

        // Save for backward (only save what's needed)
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
        const int B = x_ft.size(0);
        const int C_in = x_ft.size(1);
        const int C_out = weights1.size(1);

        // FFT of grad_output
        auto grad_ft = torch::fft_rfft2(grad_output);

        // Initialize grad_x_ft
        auto grad_x_ft = torch::zeros_like(x_ft);

        // Positive frequencies gradient
        auto grad_ft_pos = grad_ft.narrow(2, 0, modes1).narrow(3, 0, modes2);
        auto x_ft_pos = x_ft.narrow(2, 0, modes1).narrow(3, 0, modes2);

        // grad_x_ft[:, :, :modes1, :modes2]
        auto grad_x_pos = torch::einsum("boxy,ioxy->bixy", {grad_ft_pos, weights1.conj()});
        grad_x_ft.narrow(2, 0, modes1).narrow(3, 0, modes2).copy_(grad_x_pos);

        // grad_w1
        auto grad_w1 = torch::einsum("bixy,boxy->ioxy", {x_ft_pos.conj(), grad_ft_pos});

        // Negative frequencies gradient
        auto grad_ft_neg = grad_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2);
        auto x_ft_neg = x_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2);

        // grad_x_ft[:, :, -modes1:, :modes2]
        auto grad_x_neg = torch::einsum("boxy,ioxy->bixy", {grad_ft_neg, weights2.conj()});
        grad_x_ft.narrow(2, H - modes1, modes1).narrow(3, 0, modes2).copy_(grad_x_neg);

        // grad_w2
        auto grad_w2 = torch::einsum("bixy,boxy->ioxy", {x_ft_neg.conj(), grad_ft_neg});

        // Scale by 1/(H*W) to match PyTorch's convention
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

// 3D Spectral Convolution
class SpectralConv3dFunction : public torch::autograd::Function<SpectralConv3dFunction> {
public:
    static torch::Tensor forward(
        torch::autograd::AutogradContext *ctx,
        torch::Tensor x,
        torch::Tensor weights1,
        torch::Tensor weights2,
        torch::Tensor weights3,
        torch::Tensor weights4,
        int modes1,
        int modes2,
        int modes3
    ) {
        const int B = x.size(0);
        const int C_in = x.size(1);
        const int D = x.size(2);
        const int H = x.size(3);
        const int W = x.size(4);
        const int C_out = weights1.size(1);

        // Step 1: 3D FFT (last 3 dimensions)
        auto x_ft = torch::fft_rfftn(x, {}, /*norm=*/"backward");

        // Step 2: Initialize output
        auto out_ft = torch::zeros({B, C_out, D, H, W / 2 + 1},
                                   torch::TensorOptions().dtype(torch::kComplexFloat).device(x.device()));

        // Step 3: 8 frequency regions
        // +++
        out_ft.narrow(2, 0, modes1).narrow(3, 0, modes2).narrow(4, 0, modes3).copy_(
            torch::einsum("bixyz,ioxyz->boxyz", {
                x_ft.narrow(2, 0, modes1).narrow(3, 0, modes2).narrow(4, 0, modes3),
                weights1
            })
        );

        // -++
        out_ft.narrow(2, D - modes1, modes1).narrow(3, 0, modes2).narrow(4, 0, modes3).copy_(
            torch::einsum("bixyz,ioxyz->boxyz", {
                x_ft.narrow(2, D - modes1, modes1).narrow(3, 0, modes2).narrow(4, 0, modes3),
                weights2
            })
        );

        // +-+
        out_ft.narrow(2, 0, modes1).narrow(3, H - modes2, modes2).narrow(4, 0, modes3).copy_(
            torch::einsum("bixyz,ioxyz->boxyz", {
                x_ft.narrow(2, 0, modes1).narrow(3, H - modes2, modes2).narrow(4, 0, modes3),
                weights3
            })
        );

        // --+
        out_ft.narrow(2, D - modes1, modes1).narrow(3, H - modes2, modes2).narrow(4, 0, modes3).copy_(
            torch::einsum("bixyz,ioxyz->boxyz", {
                x_ft.narrow(2, D - modes1, modes1).narrow(3, H - modes2, modes2).narrow(4, 0, modes3),
                weights4
            })
        );

        // Save for backward
        ctx->save_for_backward({x_ft, weights1, weights2, weights3, weights4});
        ctx->saved_data["modes1"] = modes1;
        ctx->saved_data["modes2"] = modes2;
        ctx->saved_data["modes3"] = modes3;
        ctx->saved_data["D"] = D;
        ctx->saved_data["H"] = H;
        ctx->saved_data["W"] = W;

        // Step 4: IFFT
        return torch::fft_irfftn(out_ft, {D, H, W});
    }

    static torch::autograd::tensor_list backward(
        torch::autograd::AutogradContext *ctx,
        torch::autograd::tensor_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto x_ft = saved[0];
        auto w1 = saved[1], w2 = saved[2], w3 = saved[3], w4 = saved[4];
        int m1 = ctx->saved_data["modes1"].toInt();
        int m2 = ctx->saved_data["modes2"].toInt();
        int m3 = ctx->saved_data["modes3"].toInt();
        int D = ctx->saved_data["D"].toInt();
        int H = ctx->saved_data["H"].toInt();
        int W = ctx->saved_data["W"].toInt();

        auto grad_output = grad_outputs[0];
        auto grad_ft = torch::fft_rfftn(grad_output, {}, /*norm=*/"backward");
        auto grad_x_ft = torch::zeros_like(x_ft);

        // +++
        auto gf_pos = grad_ft.narrow(2, 0, m1).narrow(3, 0, m2).narrow(4, 0, m3);
        auto xf_pos = x_ft.narrow(2, 0, m1).narrow(3, 0, m2).narrow(4, 0, m3);
        grad_x_ft.narrow(2, 0, m1).narrow(3, 0, m2).narrow(4, 0, m3).copy_(
            torch::einsum("boxyz,ioxyz->bixyz", {gf_pos, w1.conj()})
        );
        auto gw1 = torch::einsum("bixyz,boxyz->ioxyz", {xf_pos.conj(), gf_pos});

        // -++
        auto gf_neg1 = grad_ft.narrow(2, D - m1, m1).narrow(3, 0, m2).narrow(4, 0, m3);
        auto xf_neg1 = x_ft.narrow(2, D - m1, m1).narrow(3, 0, m2).narrow(4, 0, m3);
        grad_x_ft.narrow(2, D - m1, m1).narrow(3, 0, m2).narrow(4, 0, m3).copy_(
            torch::einsum("boxyz,ioxyz->bixyz", {gf_neg1, w2.conj()})
        );
        auto gw2 = torch::einsum("bixyz,boxyz->ioxyz", {xf_neg1.conj(), gf_neg1});

        // +-+
        auto gf_neg2 = grad_ft.narrow(2, 0, m1).narrow(3, H - m2, m2).narrow(4, 0, m3);
        auto xf_neg2 = x_ft.narrow(2, 0, m1).narrow(3, H - m2, m2).narrow(4, 0, m3);
        grad_x_ft.narrow(2, 0, m1).narrow(3, H - m2, m2).narrow(4, 0, m3).copy_(
            torch::einsum("boxyz,ioxyz->bixyz", {gf_neg2, w3.conj()})
        );
        auto gw3 = torch::einsum("bixyz,boxyz->ioxyz", {xf_neg2.conj(), gf_neg2});

        // --+
        auto gf_neg3 = grad_ft.narrow(2, D - m1, m1).narrow(3, H - m2, m2).narrow(4, 0, m3);
        auto xf_neg3 = x_ft.narrow(2, D - m1, m1).narrow(3, H - m2, m2).narrow(4, 0, m3);
        grad_x_ft.narrow(2, D - m1, m1).narrow(3, H - m2, m2).narrow(4, 0, m3).copy_(
            torch::einsum("boxyz,ioxyz->bixyz", {gf_neg3, w4.conj()})
        );
        auto gw4 = torch::einsum("bixyz,boxyz->ioxyz", {xf_neg3.conj(), gf_neg3});

        auto scale = 1.0 / (D * H * W);
        auto grad_x = torch::fft_irfftn(grad_x_ft, {D, H, W});

        return {grad_x, gw1 * scale, gw2 * scale, gw3 * scale, gw4 * scale,
                torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

// 3D wrapper
torch::Tensor spectral_conv3d_forward(
    torch::Tensor x,
    torch::Tensor weights1,
    torch::Tensor weights2,
    torch::Tensor weights3,
    torch::Tensor weights4,
    int modes1,
    int modes2,
    int modes3
) {
    return SpectralConv3dFunction::apply(x, weights1, weights2, weights3, weights4, modes1, modes2, modes3);
}

PYBIND11_MODULE(spectral_conv_ext, m) {
    m.def("forward", &spectral_conv_forward,
          "2D Spectral Convolution forward pass with autograd support");
    m.def("forward3d", &spectral_conv3d_forward,
          "3D Spectral Convolution forward pass with autograd support");
}
