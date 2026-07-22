#!/usr/bin/env python3
"""Debug test script for Spectral Convolution implementation"""

import torch
import torch.fft
import numpy as np

# Try to import the custom extension
try:
    import spectral_conv_ext
    HAS_CUSTOM_EXT = True
    print("Custom spectral_conv_ext loaded successfully")
except ImportError as e:
    HAS_CUSTOM_EXT = False
    print(f"Custom extension not available: {e}")
    print("Using PyTorch reference implementation")


def debug_test():
    """Debug test"""
    print("\n=== Debug Test ===")

    # Parameters
    B, C_in, C_out = 2, 4, 8
    H, W = 8, 8
    modes1, modes2 = 2, 2

    # Create input
    torch.manual_seed(42)
    x = torch.randn(B, C_in, H, W)

    # Create weights
    scale = 1.0 / (C_in * C_out)
    weights1 = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)
    weights2 = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)

    print(f"Input shape: {x.shape}")
    print(f"Weights1 shape: {weights1.shape}")
    print(f"Weights2 shape: {weights2.shape}")

    # Step 1: FFT
    x_ft = torch.fft.rfft2(x)
    print(f"\nFFT output shape: {x_ft.shape}")
    print(f"FFT output dtype: {x_ft.dtype}")

    # Step 2: Check different ways to extract real and imaginary parts
    print("\n=== Checking different ways to extract real and imaginary parts ===")

    # Method 1: .real() and .imag()
    try:
        x_ft_real_1 = x_ft.real()
        x_ft_imag_1 = x_ft.imag()
        print(f"Method 1 (.real()/.imag()):")
        print(f"  Real shape: {x_ft_real_1.shape}")
        print(f"  Imag shape: {x_ft_imag_1.shape}")
        print(f"  Real is contiguous: {x_ft_real_1.is_contiguous()}")
        print(f"  Imag is contiguous: {x_ft_imag_1.is_contiguous()}")
    except Exception as e:
        print(f"Method 1 failed: {e}")

    # Method 2: torch.real() and torch.imag()
    try:
        x_ft_real_2 = torch.real(x_ft)
        x_ft_imag_2 = torch.imag(x_ft)
        print(f"\nMethod 2 (torch.real()/torch.imag()):")
        print(f"  Real shape: {x_ft_real_2.shape}")
        print(f"  Imag shape: {x_ft_imag_2.shape}")
        print(f"  Real is contiguous: {x_ft_real_2.is_contiguous()}")
        print(f"  Imag is contiguous: {x_ft_imag_2.is_contiguous()}")
    except Exception as e:
        print(f"Method 2 failed: {e}")

    # Method 3: view_as_real
    try:
        x_ft_real_3 = torch.view_as_real(x_ft)
        print(f"\nMethod 3 (view_as_real):")
        print(f"  Shape: {x_ft_real_3.shape}")
        print(f"  Real part shape: {x_ft_real_3[..., 0].shape}")
        print(f"  Imag part shape: {x_ft_real_3[..., 1].shape}")
        print(f"  Real part is contiguous: {x_ft_real_3[..., 0].is_contiguous()}")
        print(f"  Imag part is contiguous: {x_ft_real_3[..., 1].is_contiguous()}")
    except Exception as e:
        print(f"Method 3 failed: {e}")

    # Step 3: Check if we can write to the output using different methods
    print("\n=== Checking if we can write to the output ===")

    W_half = W // 2 + 1
    out_ft = torch.zeros(B, C_out, H, W_half, dtype=torch.cfloat)

    # Method 1: Using .real() and .imag()
    try:
        out_ft_real_1 = out_ft.real()
        out_ft_imag_1 = out_ft.imag()
        print(f"\nMethod 1 (.real()/.imag()):")
        print(f"  Before writing - out_ft[0,0,0,0]: {out_ft[0,0,0,0]}")
        out_ft_real_1[0,0,0,0] = 1.0
        out_ft_imag_1[0,0,0,0] = 2.0
        print(f"  After writing - out_ft[0,0,0,0]: {out_ft[0,0,0,0]}")
    except Exception as e:
        print(f"Method 1 failed: {e}")

    # Method 2: Using torch.real() and torch.imag()
    try:
        out_ft_real_2 = torch.real(out_ft)
        out_ft_imag_2 = torch.imag(out_ft)
        print(f"\nMethod 2 (torch.real()/torch.imag()):")
        print(f"  Before writing - out_ft[0,0,0,0]: {out_ft[0,0,0,0]}")
        out_ft_real_2[0,0,0,0] = 3.0
        out_ft_imag_2[0,0,0,0] = 4.0
        print(f"  After writing - out_ft[0,0,0,0]: {out_ft[0,0,0,0]}")
    except Exception as e:
        print(f"Method 2 failed: {e}")

    # Method 3: Using view_as_real
    try:
        out_ft_real_3 = torch.view_as_real(out_ft)
        print(f"\nMethod 3 (view_as_real):")
        print(f"  Before writing - out_ft[0,0,0,0]: {out_ft[0,0,0,0]}")
        out_ft_real_3[0,0,0,0,0] = 5.0
        out_ft_real_3[0,0,0,0,1] = 6.0
        print(f"  After writing - out_ft[0,0,0,0]: {out_ft[0,0,0,0]}")
    except Exception as e:
        print(f"Method 3 failed: {e}")


if __name__ == "__main__":
    debug_test()
