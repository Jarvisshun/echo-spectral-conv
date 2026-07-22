#!/usr/bin/env python3
"""Test script for Spectral Convolution with SUPA device support"""

import torch
import torch.fft
import torch_br

try:
    import spectral_conv_ext
    HAS_CUSTOM_EXT = True
    print("Custom spectral_conv_ext loaded successfully")
except ImportError as e:
    HAS_CUSTOM_EXT = False
    print(f"Custom extension not available: {e}")
    exit(1)


def test_supa():
    """Test with SUPA device"""
    print("\n=== SUPA Device Test ===")

    # Check if SUPA device is available
    try:
        test_tensor = torch.empty((1,), device='supa')
        print(f"SUPA device available: {test_tensor.device}")
    except Exception as e:
        print(f"SUPA device not available: {e}")
        return False

    # Parameters
    B, C_in, C_out, H, W = 2, 4, 8, 8, 8
    modes1, modes2 = 2, 2

    # Create input on CPU first, then move to SUPA
    torch.manual_seed(42)
    x_cpu = torch.randn(B, C_in, H, W)
    scale = 1.0 / (C_in * C_out)
    w1_cpu = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)
    w2_cpu = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)

    # Move to SUPA device
    x = x_cpu.to('supa').contiguous()
    w1 = w1_cpu.to('supa').contiguous()
    w2 = w2_cpu.to('supa').contiguous()

    print(f"Input device: {x.device}")
    print(f"Weights1 device: {w1.device}")

    # Run custom implementation
    result = spectral_conv_ext.forward(x, w1, w2, modes1, modes2)
    torch_br.supa.synchronize()

    # Move result back to CPU for comparison
    result_cpu = result.cpu()

    # Run reference implementation on CPU
    x_ft = torch.fft.rfft2(x_cpu)
    out_ft = torch.zeros(B, C_out, H, W // 2 + 1, dtype=torch.cfloat)
    out_ft[:, :, :modes1, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :modes1, :modes2], w1_cpu)
    out_ft[:, :, -modes1:, :modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -modes1:, :modes2], w2_cpu)
    ref = torch.fft.irfft2(out_ft, s=(H, W))

    # Compare
    abs_diff = torch.abs(result_cpu - ref)
    rel_error = abs_diff / (torch.abs(ref) + 1e-8)
    max_rel_error = rel_error.max().item()

    print(f"\nMax relative error: {max_rel_error:.2e}")
    print(f"Result[0,0,:4,:4]:\n{result_cpu[0,0,:4,:4]}")
    print(f"Ref[0,0,:4,:4]:\n{ref[0,0,:4,:4]}")

    threshold = 1e-4
    if max_rel_error <= threshold:
        print(f"\n[PASS] Numerical accuracy (max rel error <= {threshold:.0e})")
        return True
    else:
        print(f"\n[FAIL] Max relative error {max_rel_error:.2e} exceeds threshold")
        return False


def benchmark_supa():
    """Benchmark with SUPA device"""
    print("\n=== SUPA Performance Benchmark ===")

    resolutions = [(64, 64), (128, 128), (256, 256)]
    B, C_in, C_out = 4, 32, 64
    modes1, modes2 = 16, 16

    results = []

    for H, W in resolutions:
        print(f"\nTesting {H}x{W}...")

        # Create input on CPU then move to SUPA
        x_cpu = torch.randn(B, C_in, H, W)
        scale = 1.0 / (C_in * C_out)
        w1_cpu = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)
        w2_cpu = scale * torch.rand(C_in, C_out, modes1, modes2, dtype=torch.cfloat)

        x = x_cpu.to('supa').contiguous()
        w1 = w1_cpu.to('supa').contiguous()
        w2 = w2_cpu.to('supa').contiguous()

        # Warmup
        for _ in range(5):
            _ = spectral_conv_ext.forward(x, w1, w2, modes1, modes2)
        torch_br.supa.synchronize()

        # Forward timing
        import time
        start = time.time()
        for _ in range(100):
            _ = spectral_conv_ext.forward(x, w1, w2, modes1, modes2)
        torch_br.supa.synchronize()
        fwd_time = (time.time() - start) / 100 * 1000  # ms

        results.append({
            "resolution": f"{H}x{W}",
            "forward_ms": fwd_time,
        })

        print(f"  Forward:  {fwd_time:.3f} ms")

    # Print summary table
    print("\n" + "-" * 50)
    print(f"{'Resolution':<12} {'Forward(ms)':<14}")
    print("-" * 50)
    for r in results:
        print(f"{r['resolution']:<12} {r['forward_ms']:<14.3f}")
    print("-" * 50)

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("Spectral Convolution SUPA Test Suite")
    print("=" * 60)

    correctness_ok = test_supa()

    if correctness_ok:
        benchmark_supa()

    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"Correctness: {'PASS' if correctness_ok else 'FAIL'}")
