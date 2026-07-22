#!/usr/bin/env python3
"""Debug test for SUPA kernel"""

import torch
import torch.fft
import torch_br

import spectral_conv_ext

print("=== SUPA Debug Test ===")

# Parameters
B, C_in, C_out, H, W = 1, 2, 4, 4, 4
modes1, modes2 = 2, 2

# Create input
torch.manual_seed(42)
x_cpu = torch.randn(B, C_in, H, W)
scale = 1.0 / (C_in * C_out)
w1_cpu = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)
w2_cpu = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)

# Move to SUPA
x = x_cpu.to('supa').contiguous()
w1 = w1_cpu.to('supa').contiguous()
w2 = w2_cpu.to('supa').contiguous()

print(f"Input shape: {x.shape}, device: {x.device}")
print(f"Weights1 shape: {w1.shape}, device: {w1.device}")

# Step 1: FFT on SUPA
x_ft = torch.fft.rfft2(x)
print(f"\nFFT output shape: {x_ft.shape}")
print(f"FFT output device: {x_ft.device}")

# Step 2: Check view_as_real
x_ft_ri = torch.view_as_real(x_ft)
print(f"view_as_real shape: {x_ft_ri.shape}")

x_ft_real = x_ft_ri[..., 0].contiguous()
x_ft_imag = x_ft_ri[..., 1].contiguous()
print(f"x_ft_real shape: {x_ft_real.shape}, device: {x_ft_real.device}")
print(f"x_ft_real[0,0,0,:3]: {x_ft_real[0,0,0,:3].cpu()}")

# Step 3: Check weights
w1_ri = torch.view_as_real(w1)
w1_real = w1_ri[..., 0].contiguous()
w1_imag = w1_ri[..., 1].contiguous()
print(f"\nw1_real shape: {w1_real.shape}, device: {w1_real.device}")
print(f"w1_real[0,0,0,0]: {w1_real[0,0,0,0].cpu()}")

# Step 4: Run custom kernel
print("\n=== Running custom kernel ===")
result = spectral_conv_ext.forward(x, w1, w2, modes1, modes2)
torch_br.supa.synchronize()
result_cpu = result.cpu()

# Step 5: Run reference on CPU
print("\n=== Running reference on CPU ===")
x_ft_ref = torch.fft.rfft2(x_cpu)
out_ft_ref = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.cfloat)
out_ft_ref[:, :, :modes1, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft_ref[:, :, :modes1, :modes2], w1_cpu)
out_ft_ref[:, :, -modes1:, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft_ref[:, :, -modes1:, :modes2], w2_cpu)
ref = torch.fft.irfft2(out_ft_ref, s=(H, W))

print(f"\nResult[0,0]:\n{result_cpu[0,0]}")
print(f"\nRef[0,0]:\n{ref[0,0]}")

# Compare
abs_diff = torch.abs(result_cpu - ref)
max_abs = abs_diff.max().item()
print(f"\nMax absolute error: {max_abs:.6e}")
