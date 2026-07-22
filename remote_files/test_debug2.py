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

    # Step 2: Extract real and imaginary parts
    x_ft_real = torch.view_as_real(x_ft)
    print(f"\nview_as_real output shape: {x_ft_real.shape}")

    x_ft_real_part = x_ft_real[..., 0].contiguous()
    x_ft_imag_part = x_ft_real[..., 1].contiguous()

    print(f"Real part shape: {x_ft_real_part.shape}")
    print(f"Imag part shape: {x_ft_imag_part.shape}")
    print(f"Real part is contiguous: {x_ft_real_part.is_contiguous()}")
    print(f"Imag part is contiguous: {x_ft_imag_part.is_contiguous()}")

    # Step 3: Initialize output
    W_half = W // 2 + 1
    out_ft = torch.zeros(B, C_out, H, W_half, dtype=torch.cfloat)
    print(f"\nOutput shape: {out_ft.shape}")

    # Extract real and imaginary parts of output
    out_ft_real = torch.view_as_real(out_ft)
    out_ft_real_part = out_ft_real[..., 0].contiguous()
    out_ft_imag_part = out_ft_real[..., 1].contiguous()

    print(f"Output real part shape: {out_ft_real_part.shape}")
    print(f"Output imag part shape: {out_ft_imag_part.shape}")
    print(f"Output real part is contiguous: {out_ft_real_part.is_contiguous()}")
    print(f"Output imag part is contiguous: {out_ft_imag_part.is_contiguous()}")

    # Step 4: Check if we can write to the output
    print(f"\nBefore writing - out_ft[0,0,0,0]: {out_ft[0,0,0,0]}")
    out_ft_real_part[0,0,0,0] = 1.0
    out_ft_imag_part[0,0,0,0] = 2.0
    print(f"After writing - out_ft[0,0,0,0]: {out_ft[0,0,0,0]}")

    # Step 5: Check if the kernel is being called
    print(f"\nCalling custom kernel...")
    try:
        result = spectral_conv_ext.forward(x, weights1, weights2, modes1, modes2)
        print(f"Result shape: {result.shape}")
        print(f"Result[0,0,:4,:4]:\n{result[0,0,:4,:4]}")
    except Exception as e:
        print(f"Error calling kernel: {e}")


if __name__ == "__main__":
    debug_test()
