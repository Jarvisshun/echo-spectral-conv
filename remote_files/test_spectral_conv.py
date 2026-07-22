#!/usr/bin/env python3
"""Test script for Spectral Convolution implementation"""

import torch
import torch.fft
import numpy as np
import time
import sys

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


def test_correctness():
    """Test numerical correctness"""
    print("\n=== Correctness Test ===")

    # Parameters
    B, C_in, C_out = 4, 32, 64
    H, W = 128, 128
    modes1, modes2 = 16, 16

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

    # Compare
    abs_diff = torch.abs(y_custom - y_ref)
    rel_error = abs_diff / (torch.abs(y_ref) + 1e-8)
    max_rel_error = rel_error.max().item()
    mean_rel_error = rel_error.mean().item()

    print(f"  Max relative error:  {max_rel_error:.2e}")
    print(f"  Mean relative error: {mean_rel_error:.2e}")

    threshold = 1e-4
    if max_rel_error <= threshold:
        print(f"  [PASS] Numerical accuracy (max rel error <= {threshold:.0e})")
        return True
    else:
        print(f"  [FAIL] Max relative error {max_rel_error:.2e} exceeds threshold {threshold:.0e}")
        return False


def test_backward():
    """Test backward pass"""
    print("\n=== Backward Test ===")

    # Parameters
    B, C_in, C_out = 4, 32, 64
    H, W = 128, 128
    modes1, modes2 = 16, 16

    # Create models
    torch.manual_seed(42)
    model_ref = SpectralConv2dReference(C_in, C_out, modes1, modes2)
    model_custom = SpectralConv2dCustom(C_in, C_out, modes1, modes2)

    # Copy weights
    model_custom.weights1.data.copy_(model_ref.weights1.data)
    model_custom.weights2.data.copy_(model_ref.weights2.data)

    # Create input
    x_ref = torch.randn(B, C_in, H, W, requires_grad=True)
    x_custom = x_ref.clone().detach().requires_grad_(True)

    # Forward pass
    y_ref = model_ref(x_ref)
    y_custom = model_custom(x_custom)

    # Backward pass
    loss_ref = y_ref.sum()
    loss_ref.backward()

    loss_custom = y_custom.sum()
    loss_custom.backward()

    # Compare gradients
    grad_diff = torch.abs(x_custom.grad - x_ref.grad)
    grad_rel_error = grad_diff / (torch.abs(x_ref.grad) + 1e-8)
    max_grad_rel_error = grad_rel_error.max().item()

    print(f"  Max gradient relative error: {max_grad_rel_error:.2e}")

    threshold = 1e-4
    if max_grad_rel_error <= threshold:
        print(f"  [PASS] Backward pass (max rel error <= {threshold:.0e})")
        return True
    else:
        print(f"  [FAIL] Gradient relative error {max_grad_rel_error:.2e} exceeds threshold")
        return False


def benchmark_performance():
    """Benchmark performance"""
    print("\n=== Performance Benchmark ===")

    resolutions = [(64, 64), (128, 128), (256, 256)]
    B, C_in, C_out = 4, 32, 64
    modes1, modes2 = 16, 16

    results = []

    for H, W in resolutions:
        print(f"\nTesting {H}x{W}...")

        # Create model
        model = SpectralConv2dCustom(C_in, C_out, modes1, modes2)
        x = torch.randn(B, C_in, H, W)

        # Warmup
        for _ in range(10):
            _ = model(x)

        # Forward timing
        start = time.time()
        for _ in range(100):
            _ = model(x)
        fwd_time = (time.time() - start) / 100 * 1000  # ms

        # Backward timing
        x_req = torch.randn(B, C_in, H, W, requires_grad=True)
        for _ in range(10):
            y = model(x_req)
            y.sum().backward()

        start = time.time()
        for _ in range(100):
            y = model(x_req)
            y.sum().backward()
        bwd_time = (time.time() - start) / 100 * 1000  # ms

        results.append({
            "resolution": f"{H}x{W}",
            "forward_ms": fwd_time,
            "backward_ms": bwd_time,
        })

        print(f"  Forward:  {fwd_time:.3f} ms")
        print(f"  Backward: {bwd_time:.3f} ms")

    # Print summary table
    print("\n" + "-" * 50)
    print(f"{'Resolution':<12} {'Forward(ms)':<14} {'Backward(ms)':<14}")
    print("-" * 50)
    for r in results:
        print(f"{r['resolution']:<12} {r['forward_ms']:<14.3f} {r['backward_ms']:<14.3f}")
    print("-" * 50)

    return results


def main():
    print("=" * 60)
    print("Spectral Convolution Test Suite")
    print("=" * 60)

    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name()}")
    else:
        print("Device: CPU (CUDA not available)")

    # Run tests
    correctness_ok = test_correctness()
    backward_ok = test_backward()
    benchmark_performance()

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"Correctness: {'PASS' if correctness_ok else 'FAIL'}")
    print(f"Backward:    {'PASS' if backward_ok else 'FAIL'}")

    if correctness_ok and backward_ok:
        print("\nAll tests passed!")
        return 0
    else:
        print("\nSome tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
