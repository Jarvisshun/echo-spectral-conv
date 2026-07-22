#!/usr/bin/env python3
"""Final performance benchmark for Spectral Convolution"""

import torch
import torch.fft
import time
import sys

try:
    import spectral_conv_ext
    HAS_CUSTOM_EXT = True
    print("Custom spectral_conv_ext loaded successfully")
except ImportError as e:
    HAS_CUSTOM_EXT = False
    print(f"Custom extension not available: {e}")
    sys.exit(1)


class SpectralConv2dCustom(torch.nn.Module):
    """Custom implementation"""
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
        return spectral_conv_ext.forward(x, self.weights1, self.weights2,
                                        self.modes1, self.modes2)


def benchmark_resolution(H, W, B=4, C_in=32, C_out=64, modes=16, warmup=10, repeats=100):
    """Single resolution performance test"""
    model = SpectralConv2dCustom(C_in, C_out, modes, modes)
    x = torch.randn(B, C_in, H, W)

    # Warmup
    for _ in range(warmup):
        _ = model(x)

    # Forward timing
    start = time.time()
    for _ in range(repeats):
        _ = model(x)
    fwd_time = (time.time() - start) / repeats * 1000  # ms

    # Backward timing
    x_req = torch.randn(B, C_in, H, W, requires_grad=True)
    for _ in range(warmup):
        y = model(x_req)
        y.sum().backward()

    start = time.time()
    for _ in range(repeats):
        y = model(x_req)
        y.sum().backward()
    bwd_time = (time.time() - start) / repeats * 1000  # ms

    return {
        "resolution": f"{H}x{W}",
        "forward_ms": fwd_time,
        "backward_ms": bwd_time,
    }


def run_benchmark():
    """Run all resolutions"""
    print("=" * 70)
    print("Spectral Convolution Performance Benchmark")
    print("=" * 70)

    device = "CPU"
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print()

    # Test configurations
    configs = [
        {"H": 64, "W": 64, "B": 4, "C_in": 32, "C_out": 64, "modes": 16},
        {"H": 128, "W": 128, "B": 4, "C_in": 32, "C_out": 64, "modes": 16},
        {"H": 256, "W": 256, "B": 4, "C_in": 32, "C_out": 64, "modes": 16},
    ]

    results = []

    for cfg in configs:
        print(f"Testing {cfg['H']}x{cfg['W']} (B={cfg['B']}, C_in={cfg['C_in']}, C_out={cfg['C_out']}, modes={cfg['modes']})...")
        result = benchmark_resolution(**cfg)
        results.append(result)
        print(f"  Forward:  {result['forward_ms']:.3f} ms")
        print(f"  Backward: {result['backward_ms']:.3f} ms")
        print()

    # Print summary table
    print("-" * 70)
    print(f"{'Resolution':<12} {'Forward(ms)':<14} {'Backward(ms)':<14} {'Total(ms)':<14}")
    print("-" * 70)
    for r in results:
        total = r['forward_ms'] + r['backward_ms']
        print(f"{r['resolution']:<12} {r['forward_ms']:<14.3f} {r['backward_ms']:<14.3f} {total:<14.3f}")
    print("-" * 70)

    # Memory usage estimation
    print("\n=== Memory Usage Estimation ===")
    for cfg in configs:
        B, C_in, C_out, H, W, modes = cfg['B'], cfg['C_in'], cfg['C_out'], cfg['H'], cfg['W'], cfg['modes']
        # Input: B * C_in * H * W * 4 bytes
        input_mem = B * C_in * H * W * 4 / 1024 / 1024  # MB
        # Output: B * C_out * H * W * 4 bytes
        output_mem = B * C_out * H * W * 4 / 1024 / 1024  # MB
        # FFT: B * C * H * (W/2+1) * 8 bytes (complex)
        fft_mem = B * C_in * H * (W // 2 + 1) * 8 / 1024 / 1024  # MB
        # Weights: C_in * C_out * modes * modes * 8 bytes (complex)
        weight_mem = C_in * C_out * modes * modes * 8 / 1024 / 1024  # MB

        total_mem = input_mem + output_mem + fft_mem + weight_mem
        print(f"  {H}x{W}: ~{total_mem:.1f} MB (input={input_mem:.1f}, output={output_mem:.1f}, fft={fft_mem:.1f}, weights={weight_mem:.1f})")

    return results


if __name__ == "__main__":
    results = run_benchmark()
