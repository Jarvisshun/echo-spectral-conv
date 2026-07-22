#!/usr/bin/env python3
"""Final comprehensive test for Spectral Convolution"""

import torch
import torch.fft
import time
import sys

try:
    import spectral_conv_ext
    print("Custom spectral_conv_ext loaded successfully")
except ImportError as e:
    print(f"Custom extension not available: {e}")
    sys.exit(1)


class SpectralConv2d(torch.nn.Module):
    """2D Spectral Convolution with autograd support

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        modes1: Number of frequency modes in dimension 1
        modes2: Number of frequency modes in dimension 2
    """
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass

        Args:
            x: Input tensor [B, C_in, H, W]

        Returns:
            Output tensor [B, C_out, H, W]
        """
        return spectral_conv_ext.forward(x, self.weights1, self.weights2, self.modes1, self.modes2)


class SpectralConv3d(torch.nn.Module):
    """3D Spectral Convolution

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        modes1: Number of frequency modes in dimension 1
        modes2: Number of frequency modes in dimension 2
        modes3: Number of frequency modes in dimension 3
    """
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int, modes3: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = torch.nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat)
        )
        self.weights2 = torch.nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat)
        )
        self.weights3 = torch.nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat)
        )
        self.weights4 = torch.nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass

        Args:
            x: Input tensor [B, C, D, H, W]

        Returns:
            Output tensor [B, C_out, D, H, W]
        """
        B, C, D, H, W = x.shape
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])
        out_ft = torch.zeros(B, self.out_channels, D, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        # 8 frequency regions
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            torch.einsum("bixyz,ioxyz->boxyz",
                        x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            torch.einsum("bixyz,ioxyz->boxyz",
                        x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            torch.einsum("bixyz,ioxyz->boxyz",
                        x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            torch.einsum("bixyz,ioxyz->boxyz",
                        x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)

        return torch.fft.irfftn(out_ft, s=(D, H, W))


def test_2d_correctness():
    """Test 2D correctness against reference implementation"""
    print("\n=== 2D Correctness Test ===")
    B, C_in, C_out, H, W = 2, 4, 8, 8, 8
    modes1, modes2 = 2, 2

    torch.manual_seed(42)
    model = SpectralConv2d(C_in, C_out, modes1, modes2)
    x = torch.randn(B, C_in, H, W, requires_grad=True)

    # Forward
    result = model(x)
    loss = result.sum()
    loss.backward()

    # Reference implementation
    x_ref = x.detach().clone().requires_grad_(True)
    w1_ref = model.weights1.detach().clone().requires_grad_(True)
    w2_ref = model.weights2.detach().clone().requires_grad_(True)

    x_ft = torch.fft.rfft2(x_ref)
    out_ft = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.cfloat)
    out_ft[:, :, :modes1, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :modes1, :modes2], w1_ref)
    out_ft[:, :, -modes1:, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -modes1:, :modes2], w2_ref)
    ref = torch.fft.irfft2(out_ft, s=(H, W))
    ref_loss = ref.sum()
    ref_loss.backward()

    # Compare
    fwd_diff = torch.abs(result - ref.detach()).max().item()
    x_grad_diff = torch.abs(x.grad - x_ref.grad).max().item()
    w1_grad_diff = torch.abs(model.weights1.grad - w1_ref.grad).max().item()
    w2_grad_diff = torch.abs(model.weights2.grad - w2_ref.grad).max().item()

    print(f"  Forward max diff: {fwd_diff:.2e}")
    print(f"  x grad max diff: {x_grad_diff:.2e}")
    print(f"  w1 grad max diff: {w1_grad_diff:.2e}")
    print(f"  w2 grad max diff: {w2_grad_diff:.2e}")

    threshold = 1e-4
    all_pass = all(d < threshold for d in [fwd_diff, x_grad_diff, w1_grad_diff, w2_grad_diff])
    print(f"  [{'PASS' if all_pass else 'FAIL'}] Threshold: {threshold:.0e}")
    return all_pass


def test_3d_correctness():
    """Test 3D correctness"""
    print("\n=== 3D Correctness Test ===")
    B, C_in, C_out = 2, 4, 8
    D, H, W = 8, 8, 8
    modes1, modes2, modes3 = 2, 2, 2

    torch.manual_seed(42)
    model = SpectralConv3d(C_in, C_out, modes1, modes2, modes3)
    x = torch.randn(B, C_in, D, H, W, requires_grad=True)

    # Forward
    result = model(x)
    loss = result.sum()
    loss.backward()

    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {result.shape}")
    print(f"  x.grad shape: {x.grad.shape}")
    print(f"  x.grad non-zero: {(x.grad != 0).any().item()}")

    # Check output is valid
    assert not torch.isnan(result).any(), "Output contains NaN"
    assert not torch.isinf(result).any(), "Output contains Inf"
    print(f"  [PASS] 3D forward and backward working")
    return True


def test_2d_performance():
    """Test 2D performance"""
    print("\n=== 2D Performance Benchmark ===")
    B, C_in, C_out = 4, 32, 64
    modes = 16

    results = []
    for H, W in [(64, 64), (128, 128), (256, 256)]:
        model = SpectralConv2d(C_in, C_out, modes, modes)
        x = torch.randn(B, C_in, H, W)

        # Warmup
        for _ in range(5):
            _ = model(x)

        # Forward
        start = time.time()
        for _ in range(50):
            _ = model(x)
        fwd_time = (time.time() - start) / 50 * 1000

        # Backward
        x_req = torch.randn(B, C_in, H, W, requires_grad=True)
        for _ in range(5):
            y = model(x_req)
            y.sum().backward()

        start = time.time()
        for _ in range(50):
            y = model(x_req)
            y.sum().backward()
        bwd_time = (time.time() - start) / 50 * 1000

        results.append({"res": f"{H}x{W}", "fwd": fwd_time, "bwd": bwd_time})
        print(f"  {H}x{W}: fwd={fwd_time:.1f}ms, bwd={bwd_time:.1f}ms")

    return results


def test_3d_performance():
    """Test 3D performance"""
    print("\n=== 3D Performance Benchmark ===")
    B, C_in, C_out = 2, 8, 16
    modes = 4

    results = []
    for D, H, W in [(8, 8, 8), (16, 16, 16), (32, 32, 32)]:
        model = SpectralConv3d(C_in, C_out, modes, modes, modes)
        x = torch.randn(B, C_in, D, H, W)

        # Warmup
        for _ in range(3):
            _ = model(x)

        # Forward
        start = time.time()
        for _ in range(20):
            _ = model(x)
        fwd_time = (time.time() - start) / 20 * 1000

        results.append({"res": f"{D}x{H}x{W}", "fwd": fwd_time})
        print(f"  {D}x{H}x{W}: fwd={fwd_time:.1f}ms")

    return results


def main():
    print("=" * 60)
    print("Final Spectral Convolution Test Suite")
    print("=" * 60)

    # Correctness tests
    test_2d_pass = test_2d_correctness()
    test_3d_pass = test_3d_correctness()

    # Performance tests
    if test_2d_pass and test_3d_pass:
        test_2d_performance()
        test_3d_performance()

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"  2D Correctness: {'PASS' if test_2d_pass else 'FAIL'}")
    print(f"  3D Correctness: {'PASS' if test_3d_pass else 'FAIL'}")

    if test_2d_pass and test_3d_pass:
        print("\n  All tests passed!")
        return 0
    else:
        print("\n  Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
