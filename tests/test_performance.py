"""性能基准测试: 不同分辨率下的执行时间和显存占用

测试分辨率: 64x64, 128x128, 256x256 (均为 2 的幂次)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

import torch
import time
from spectral_conv import SpectralConv2d


def benchmark_resolution(H, W, B=4, C_in=32, C_out=64, modes=16, warmup=10, repeats=100):
    """单分辨率性能测试"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SpectralConv2d(C_in, C_out, modes, modes).to(device)
    x = torch.randn(B, C_in, H, W, device=device)

    # Warmup
    for _ in range(warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 前向计时
    start = time.time()
    for _ in range(repeats):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    fwd_time = (time.time() - start) / repeats * 1000  # ms

    # 反向计时
    x_req = torch.randn(B, C_in, H, W, device=device, requires_grad=True)
    for _ in range(warmup):
        y = model(x_req)
        y.sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.time()
    for _ in range(repeats):
        y = model(x_req)
        y.sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    bwd_time = (time.time() - start) / repeats * 1000  # ms

    # 显存统计
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        _ = model(x)
        mem = torch.cuda.max_memory_allocated() / 1024**2  # MB
    else:
        mem = 0

    return {
        "resolution": f"{H}x{W}",
        "forward_ms": fwd_time,
        "backward_ms": bwd_time,
        "memory_MB": mem,
    }


def run_benchmark():
    """运行所有分辨率的性能测试"""
    print("=" * 60)
    print("Spectral Convolution 性能基准测试")
    print("=" * 60)

    device = "CUDA" if torch.cuda.is_available() else "CPU"
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
    print()

    resolutions = [(64, 64), (128, 128), (256, 256)]
    results = []

    for H, W in resolutions:
        print(f"Testing {H}x{W}...")
        result = benchmark_resolution(H, W)
        results.append(result)
        print(f"  Forward:  {result['forward_ms']:.3f} ms")
        print(f"  Backward: {result['backward_ms']:.3f} ms")
        print(f"  Memory:   {result['memory_MB']:.1f} MB")
        print()

    # 汇总表格
    print("-" * 60)
    print(f"{'Resolution':<12} {'Forward(ms)':<14} {'Backward(ms)':<14} {'Memory(MB)':<12}")
    print("-" * 60)
    for r in results:
        print(f"{r['resolution']:<12} {r['forward_ms']:<14.3f} {r['backward_ms']:<14.3f} {r['memory_MB']:<12.1f}")
    print("-" * 60)

    return results


if __name__ == "__main__":
    run_benchmark()
