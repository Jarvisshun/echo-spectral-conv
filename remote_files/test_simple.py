#!/usr/bin/env python3
import torch
import spectral_conv_ext

B, C_in, C_out, H, W = 1, 2, 4, 4, 4
modes1, modes2 = 2, 2

torch.manual_seed(42)
x = torch.randn(B, C_in, H, W)
scale = 1.0 / (C_in * C_out)
w1 = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)
w2 = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)

print("Input:", x.shape)
print("W1:", w1.shape)

result = spectral_conv_ext.forward(x, w1, w2, modes1, modes2)
print("Result shape:", result.shape)
print("Non-zero:", (result != 0).any().item())
print("Result[0,0]:", result[0,0])

# Compare with reference
x_ft = torch.fft.rfft2(x)
out_ft = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.cfloat)
out_ft[:, :, :modes1, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :modes1, :modes2], w1)
out_ft[:, :, -modes1:, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -modes1:, :modes2], w2)
ref = torch.fft.irfft2(out_ft, s=(H, W))
print("Ref[0,0]:", ref[0,0])
print("Match:", torch.allclose(result, ref, atol=1e-5))
