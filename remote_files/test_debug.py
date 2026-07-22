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


class SpectralConv2dReference(torch.nn.Module):
    """PyTorch reference implementation"""
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = torch.nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = torch.nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        B, C_in, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)
        x_out = torch.fft.irfft2(out_ft, s=(H, W))
        return x_out


class SpectralConv2dCustom(torch.nn.Module):
    """Custom implementation using SUPA kernels"""
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = torch.nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = torch.nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def forward(self, x):
        if HAS_CUSTOM_EXT:
            return spectral_conv_ext.forward(x, self.weights1, self.weights2,
                                            self.modes1, self.modes2)
        else:
            # Fallback to reference implementation
            B, C_in, H, W = x.shape
            x_ft = torch.fft.rfft2(x)
            out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1,
                                 dtype=torch.cfloat, device=x.device)
            out_ft[:, :, :self.modes1, :self.modes2] = \
                torch.einsum("bixy,ioxy->boxy",
                            x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
            out_ft[:, :, -self.modes1:, :self.modes2] = \
                torch.einsum("bixy,ioxy->boxy",
                            x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)
            x_out = torch.fft.irfft2(out_ft, s=(H, W))
            return x_out


def debug_test():
    """Debug test"""
    print("\n=== Debug Test ===")

    # Parameters
    B, C_in, C_out = 2, 4, 8
    H, W = 8, 8
    modes1, modes2 = 2, 2

    # Create models
    torch.manual_seed(42)
    model_ref = SpectralConv2dReference(C_in, C_out, modes1, modes2)
    model_custom = SpectralConv2dCustom(C_in, C_out, modes1, modes2)

    # Copy weights
    model_custom.weights1.data.copy_(model_ref.weights1.data)
    model_custom.weights2.data.copy_(model_ref.weights2.data)

    # Create input
    x = torch.randn(B, C_in, H, W)

    # Forward pass
    with torch.no_grad():
        y_ref = model_ref(x)
        y_custom = model_custom(x)

    print(f"Input shape: {x.shape}")
    print(f"Reference output shape: {y_ref.shape}")
    print(f"Custom output shape: {y_custom.shape}")

    print(f"\nReference output[0,0,:4,:4]:\n{y_ref[0,0,:4,:4]}")
    print(f"\nCustom output[0,0,:4,:4]:\n{y_custom[0,0,:4,:4]}")

    # Compare
    abs_diff = torch.abs(y_custom - y_ref)
    rel_error = abs_diff / (torch.abs(y_ref) + 1e-8)
    max_rel_error = rel_error.max().item()
    mean_rel_error = rel_error.mean().item()

    print(f"\nMax relative error: {max_rel_error:.2e}")
    print(f"Mean relative error: {mean_rel_error:.2e}")

    # Check if outputs are close
    if max_rel_error < 1e-4:
        print("[PASS] Outputs are close")
    else:
        print("[FAIL] Outputs differ significantly")

        # Find the location of max error
        max_idx = torch.argmax(rel_error)
        b, c, i, j = torch.unravel_index(max_idx, rel_error.shape)
        print(f"Max error at [{b}, {c}, {i}, {j}]")
        print(f"  Reference: {y_ref[b, c, i, j]}")
        print(f"  Custom:    {y_custom[b, c, i, j]}")
        print(f"  Abs diff:  {abs_diff[b, c, i, j]}")
        print(f"  Rel error: {rel_error[b, c, i, j]}")


if __name__ == "__main__":
    debug_test()
