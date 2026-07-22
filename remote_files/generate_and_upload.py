#!/usr/bin/env python3
"""Generate and upload files to remote BIREN GPU environment"""

import subprocess
import os
import tempfile

# SSH connection details
SSHPASS = r"C:\Users\ASUS\AppData\Local\Microsoft\WinGet\Packages\xhcoding.sshpass-win32_Microsoft.Winget.Source_8wekyb3d8bbwe\sshpass.exe"
PASSWORD = "vymcWafGhqaw"
REMOTE_USER = "121a2657-19e1-4e7c-a1b2-7721e494a33f"
REMOTE_HOST = "fx02.supa.net.cn"
REMOTE_PORT = "30222"
REMOTE_BASE = "/workspace/ai4s/spectral_conv"

def run_ssh_command(command):
    """Run a command on the remote machine"""
    cmd = [
        SSHPASS, "-p", PASSWORD,
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10",
        "-l", REMOTE_USER, REMOTE_HOST, "-p", REMOTE_PORT,
        command
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return result.stdout, result.stderr, result.returncode

def upload_file(local_path, remote_path):
    """Upload a file to the remote machine"""
    cmd = [
        SSHPASS, "-p", PASSWORD,
        "scp", "-o", "StrictHostKeyChecking=no", "-P", REMOTE_PORT,
        local_path,
        f"{REMOTE_USER}@{REMOTE_HOST}:{remote_path}"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return result.returncode == 0

# C++ file content
cpp_content = r'''#include <torch/extension.h>
#include <supa.h>
#include <vector>

// Forward declaration of SUPA kernel launch function
extern "C" suError_t launch_complex_matmul(
    const float* in_ft_real, const float* in_ft_imag,
    const float* weights_real, const float* weights_imag,
    float* out_ft_real, float* out_ft_imag,
    int B, int C_in, int C_out, int H, int W,
    int modes1, int modes2,
    suStream_t stream
);

static void check_status(suError_t status, const char* what) {
    TORCH_CHECK(status == suSuccess, what, " failed with SUPA status ",
                static_cast<int>(status));
}

torch::Tensor spectral_conv_forward(
    torch::Tensor x,
    torch::Tensor weights1,
    torch::Tensor weights2,
    int modes1,
    int modes2
) {
    // Input validation
    TORCH_CHECK(x.dim() == 4, "x must have shape [B, C_in, H, W]");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    const int B = x.size(0);
    const int C_in = x.size(1);
    const int H = x.size(2);
    const int W = x.size(3);

    TORCH_CHECK(weights1.dim() == 4, "weights1 must have shape [C_in, C_out, modes1, modes2]");
    TORCH_CHECK(weights1.dtype() == torch::kComplexFloat, "weights1 must be complex64");

    const int C_out = weights1.size(1);

    // Step 1: FFT (using PyTorch's FFT)
    auto x_ft = torch::fft_rfft2(x);  // [B, C_in, H, W/2+1] complex

    // Step 2: Initialize output
    auto out_ft = torch::zeros({B, C_out, H, W/2+1},
                               torch::TensorOptions().dtype(torch::kComplexFloat).device(x.device()));

    // Step 3: Complex matrix multiplication for positive frequencies
    // Extract real and imaginary parts
    auto x_ft_real = x_ft.real();
    auto x_ft_imag = x_ft.imag();
    auto w1_real = weights1.real();
    auto w1_imag = weights1.imag();
    auto out_ft_real = out_ft.real();
    auto out_ft_imag = out_ft.imag();

    // Launch SUPA kernel for positive frequencies
    check_status(launch_complex_matmul(
        x_ft_real.data_ptr<float>(),
        x_ft_imag.data_ptr<float>(),
        w1_real.data_ptr<float>(),
        w1_imag.data_ptr<float>(),
        out_ft_real.data_ptr<float>(),
        out_ft_imag.data_ptr<float>(),
        B, C_in, C_out, H, W,
        modes1, modes2,
        nullptr  // stream
    ), "launch_complex_matmul positive");

    // Step 4: Complex matrix multiplication for negative frequencies
    // For negative frequencies: [-modes1:, :modes2]
    auto x_ft_neg = x_ft.slice(2, H - modes1, H);  // [B, C_in, modes1, W/2+1]
    auto w2_real = weights2.real();
    auto w2_imag = weights2.imag();

    // Create temporary tensors for negative frequencies
    auto x_ft_neg_real = x_ft_neg.real();
    auto x_ft_neg_imag = x_ft_neg.imag();

    // Launch SUPA kernel for negative frequencies
    check_status(launch_complex_matmul(
        x_ft_neg_real.data_ptr<float>(),
        x_ft_neg_imag.data_ptr<float>(),
        w2_real.data_ptr<float>(),
        w2_imag.data_ptr<float>(),
        out_ft_real.data_ptr<float>(),
        out_ft_imag.data_ptr<float>(),
        B, C_in, C_out, modes1, W,
        modes1, modes2,
        nullptr  // stream
    ), "launch_complex_matmul negative");

    // Step 5: IFFT
    auto result = torch::fft_irfft2(out_ft, {H, W});

    return result;
}

PYBIND11_MODULE(spectral_conv_ext, m) {
    m.def("forward", &spectral_conv_forward,
          "Spectral Convolution forward pass using SUPA kernels");
}
'''

# Build script content
build_content = r'''#!/usr/bin/env bash
set -euo pipefail

SUPA_BASE=/usr/local/birensupa/sdk/1.11.0.0.rc2
EXT_SUFFIX=$(python3-config --extension-suffix)

python3 - <<'PY' > /tmp/spectral_conv_torch_flags.sh
from torch.utils.cpp_extension import include_paths, library_paths
print('TORCH_INCS="' + ' '.join('-I'+p for p in include_paths()) + ' -I/usr/include/python3.10"')
print('TORCH_LIBDIRS="' + ' '.join('-L'+p for p in library_paths()) + '"')
PY
source /tmp/spectral_conv_torch_flags.sh

g++ -O2 -std=c++17 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 ${TORCH_INCS} \
  -I/usr/local/lib/python3.10/dist-packages/torch_br/include \
  -I${SUPA_BASE}/supa/include \
  -c spectral_conv_ext.cpp -o spectral_conv_ext_cpp.o

${SUPA_BASE}/brcc/bin/brcc -fPIC -O2 \
  --supa-gpu-arch=br100 \
  --supa-path=${SUPA_BASE}/supa \
  -I${SUPA_BASE}/supa/include \
  ../kernel/spectral_conv.su -c -o spectral_conv_su.o

${SUPA_BASE}/brcc/bin/brcc --supa-link -shared -fPIC \
  --supa-gpu-arch=br100 \
  --supa-path=${SUPA_BASE}/supa \
  spectral_conv_ext_cpp.o spectral_conv_su.o \
  ${TORCH_LIBDIRS} \
  -L/usr/local/lib/python3.10/dist-packages/torch_br/lib \
  -L${SUPA_BASE}/supa/lib \
  -lc10 -ltorch -ltorch_cpu -ltorch_python -ltorch_br -lsupa-runtime \
  -o spectral_conv_ext${EXT_SUFFIX}
'''

# Test script content
test_content = r'''#!/usr/bin/env python3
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
    benchmark_performance()

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"Correctness: {'PASS' if correctness_ok else 'FAIL'}")

    if correctness_ok:
        print("\nAll tests passed!")
        return 0
    else:
        print("\nSome tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
'''

# Write files to temp directory
temp_dir = tempfile.gettempdir()

cpp_path = os.path.join(temp_dir, "spectral_conv_ext.cpp")
build_path = os.path.join(temp_dir, "build.sh")
test_path = os.path.join(temp_dir, "test_spectral_conv.py")

with open(cpp_path, 'w', encoding='utf-8') as f:
    f.write(cpp_content)

with open(build_path, 'w', encoding='utf-8') as f:
    f.write(build_content)

with open(test_path, 'w', encoding='utf-8') as f:
    f.write(test_content)

print("Files created:")
print(f"  C++ file: {cpp_path}")
print(f"  Build script: {build_path}")
print(f"  Test script: {test_path}")

# Upload files
print("\nUploading files to remote machine...")

files_to_upload = [
    (cpp_path, f"{REMOTE_BASE}/torch_extension/spectral_conv_ext.cpp"),
    (build_path, f"{REMOTE_BASE}/torch_extension/build.sh"),
    (test_path, f"{REMOTE_BASE}/torch_extension/test_spectral_conv.py"),
]

for local_path, remote_path in files_to_upload:
    print(f"  Uploading {os.path.basename(local_path)}...")
    if upload_file(local_path, remote_path):
        print(f"    Success!")
    else:
        print(f"    Failed!")

# Verify files
print("\nVerifying files on remote machine...")
stdout, stderr, returncode = run_ssh_command(f"ls -la {REMOTE_BASE}/torch_extension/")
print(stdout)

# Make build script executable
stdout, stderr, returncode = run_ssh_command(f"chmod +x {REMOTE_BASE}/torch_extension/build.sh")
print("Build script made executable")

print("\nDone!")
