#!/usr/bin/env python3
"""Test backward pass for Spectral Convolution"""

import torch
import torch.fft
import sys

try:
    import spectral_conv_ext
    print("Custom spectral_conv_ext loaded successfully")
except ImportError as e:
    print(f"Custom extension not available: {e}")
    sys.exit(1)


def test_backward():
    """Test backward pass"""
    print("\n=== Backward Pass Test ===")

    # Parameters
    B, C_in, C_out, H, W = 2, 4, 8, 8, 8
    modes1, modes2 = 2, 2

    # Create input with gradient tracking
    torch.manual_seed(42)
    x = torch.randn(B, C_in, H, W, requires_grad=True)
    scale = 1.0 / (C_in * C_out)
    w1 = (scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)).requires_grad_(True)
    w2 = (scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)).requires_grad_(True)

    # Forward pass
    result = spectral_conv_ext.forward(x, w1, w2, modes1, modes2)

    # Compute loss and backward
    loss = result.sum()
    loss.backward()

    # Check gradients
    print(f"Input shape: {x.shape}")
    print(f"Result shape: {result.shape}")
    print(f"x.grad shape: {x.grad.shape}")
    print(f"w1.grad shape: {w1.grad.shape}")
    print(f"w2.grad shape: {w2.grad.shape}")

    # Verify gradients are non-zero
    print(f"\nx.grad non-zero: {(x.grad != 0).any().item()}")
    print(f"w1.grad non-zero: {(w1.grad != 0).any().item()}")
    print(f"w2.grad non-zero: {(w2.grad != 0).any().item()}")

    # Compare with reference implementation
    print("\n=== Comparing with reference ===")
    x_ref = x.detach().clone().requires_grad_(True)
    w1_ref = w1.detach().clone().requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)

    # Reference forward
    x_ft = torch.fft.rfft2(x_ref)
    out_ft = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.cfloat)
    out_ft[:, :, :modes1, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :modes1, :modes2], w1_ref)
    out_ft[:, :, -modes1:, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -modes1:, :modes2], w2_ref)
    ref = torch.fft.irfft2(out_ft, s=(H, W))

    # Reference backward
    ref_loss = ref.sum()
    ref_loss.backward()

    # Compare gradients
    x_grad_diff = torch.abs(x.grad - x_ref.grad).max().item()
    w1_grad_diff = torch.abs(w1.grad - w1_ref.grad).max().item()
    w2_grad_diff = torch.abs(w2.grad - w2_ref.grad).max().item()

    print(f"x grad max diff: {x_grad_diff:.2e}")
    print(f"w1 grad max diff: {w1_grad_diff:.2e}")
    print(f"w2 grad max diff: {w2_grad_diff:.2e}")

    threshold = 1e-4
    all_pass = x_grad_diff < threshold and w1_grad_diff < threshold and w2_grad_diff < threshold

    if all_pass:
        print(f"\n[PASS] All gradients match (max diff < {threshold:.0e})")
    else:
        print(f"\n[FAIL] Some gradients differ")

    return all_pass


if __name__ == "__main__":
    success = test_backward()
    sys.exit(0 if success else 1)
