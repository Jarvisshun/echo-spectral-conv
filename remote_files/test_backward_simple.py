#!/usr/bin/env python3
"""Simple backward test for Spectral Convolution"""

import torch
import torch.fft

try:
    import spectral_conv_ext
    print("Custom spectral_conv_ext loaded successfully")
except ImportError as e:
    print(f"Custom extension not available: {e}")
    exit(1)

print("=== Simple Backward Test ===")

# Parameters
B, C_in, C_out, H, W = 1, 2, 4, 4, 4
modes1, modes2 = 2, 2

# Create input
torch.manual_seed(42)
x = torch.randn(B, C_in, H, W, requires_grad=True)
w1 = torch.randn(C_in, C_out, modes1, modes2, dtype=torch.cfloat, requires_grad=True)
w2 = torch.randn(C_in, C_out, modes1, modes2, dtype=torch.cfloat, requires_grad=True)

# Custom forward
result = spectral_conv_ext.forward(x, w1, w2, modes1, modes2)
loss = result.sum()
loss.backward()

# Reference forward
x_ref = x.detach().clone().requires_grad_(True)
w1_ref = w1.detach().clone().requires_grad_(True)
w2_ref = w2.detach().clone().requires_grad_(True)

x_ft = torch.fft.rfft2(x_ref)
out_ft = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.cfloat)
out_ft[:, :, :modes1, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :modes1, :modes2], w1_ref)
out_ft[:, :, -modes1:, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -modes1:, :modes2], w2_ref)
ref = torch.fft.irfft2(out_ft, s=(H, W))

ref_loss = ref.sum()
ref_loss.backward()

# Compare
print(f"\nCustom w1.grad:\n{w1.grad}")
print(f"\nRef w1.grad:\n{w1_ref.grad}")
print(f"\nDiff:\n{torch.abs(w1.grad - w1_ref.grad)}")
