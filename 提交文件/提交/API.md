# Spectral Convolution API Documentation

## Overview

This library implements the Spectral Convolution operator for Fourier Neural Operators (FNO), a key component in AI for Science applications.

## Classes

### SpectralConv2d

2D Spectral Convolution layer for FNO.

```python
class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int)
```

**Parameters:**
- `in_channels` (int): Number of input channels
- `out_channels` (int): Number of output channels
- `modes1` (int): Number of Fourier modes in first spatial dimension
- `modes2` (int): Number of Fourier modes in second spatial dimension

**Shape:**
- Input: `(B, C_in, H, W)` where B is batch size
- Output: `(B, C_out, H, W)`

**Example:**
```python
import torch
from spectral_conv_ext import SpectralConv2d

# Create layer
layer = SpectralConv2d(in_channels=32, out_channels=64, modes1=16, modes2=16)

# Forward pass
x = torch.randn(4, 32, 64, 64)
y = layer(x)  # Shape: (4, 64, 64, 64)

# Backward pass (autograd supported)
loss = y.sum()
loss.backward()
```

### SpectralConv3d

3D Spectral Convolution layer for FNO.

```python
class SpectralConv3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int, modes3: int)
```

**Parameters:**
- `in_channels` (int): Number of input channels
- `out_channels` (int): Number of output channels
- `modes1` (int): Number of Fourier modes in first spatial dimension
- `modes2` (int): Number of Fourier modes in second spatial dimension
- `modes3` (int): Number of Fourier modes in third spatial dimension

**Shape:**
- Input: `(B, C, D, H, W)` where B is batch size
- Output: `(B, C_out, D, H, W)`

**Example:**
```python
import torch
from spectral_conv import SpectralConv3d

# Create layer
layer = SpectralConv3d(in_channels=8, out_channels=16, modes1=4, modes2=4, modes3=4)

# Forward pass
x = torch.randn(2, 8, 16, 16, 16)
y = layer(x)  # Shape: (2, 16, 16, 16, 16)

# Backward pass
loss = y.sum()
loss.backward()
```

## C++ Extension Functions

### spectral_conv_ext.forward

```python
def forward(x, weights1, weights2, modes1, modes2) -> torch.Tensor
```

Low-level forward function for 2D Spectral Convolution.

**Args:**
- `x` (torch.Tensor): Input tensor `[B, C_in, H, W]` (float32)
- `weights1` (torch.Tensor): Positive frequency weights `[C_in, C_out, modes1, modes2]` (complex64)
- `weights2` (torch.Tensor): Negative frequency weights `[C_in, C_out, modes1, modes2]` (complex64)
- `modes1` (int): Number of frequency modes in dimension 1
- `modes2` (int): Number of frequency modes in dimension 2

**Returns:**
- Output tensor `[B, C_out, H, W]` (float32)

## Performance Benchmarks

### 2D Spectral Convolution

| Resolution | Forward (ms) | Backward (ms) | Total (ms) |
|:-----------|:-------------|:---------------|:-----------|
| 64×64      | 66           | 120            | 186        |
| 128×128    | 98           | 134            | 232        |
| 256×256    | 216          | 446            | 662        |

*Test environment: CPU, PyTorch 2.9.0, B=4, C_in=32, C_out=64, modes=16*

### 3D Spectral Convolution

| Resolution | Forward (ms) |
|:-----------|:-------------|
| 8×8×8      | 0.8          |
| 16×16×16   | 14.1         |
| 32×32×32   | 19.4         |

*Test environment: CPU, PyTorch 2.9.0, B=2, C_in=8, C_out=16, modes=4*

## Implementation Details

### Algorithm

The Spectral Convolution operates in the frequency domain:

1. **FFT**: Transform input to frequency domain using real FFT
2. **Frequency Selection**: Keep only low-frequency components (modes)
3. **Complex Multiplication**: Apply learnable weights in frequency domain
4. **IFFT**: Transform back to spatial domain

### Memory Optimization

- Uses `narrow()` for memory-efficient slicing instead of creating copies
- Avoids unnecessary intermediate tensor allocations
- Supports in-place operations where possible

### Autograd Support

- Full forward and backward pass support
- Gradient scaling matches PyTorch's FFT convention (1/(H*W))
- Custom autograd Function for efficient memory usage

## Error Handling

The library includes comprehensive input validation:

- **Dimension checks**: Ensures tensors have correct number of dimensions
- **Dtype checks**: Validates tensor data types (float32 for input, complex64 for weights)
- **Contiguity checks**: Ensures tensors are contiguous in memory
- **Mode bounds**: Validates that frequency modes don't exceed input dimensions

## Installation

### Build from Source

```bash
# Navigate to build directory
cd /workspace/ai4s/spectral_conv/torch_extension

# Build the extension
./build_pytorch.sh

# Run tests
python test_final.py
```

### Dependencies

- Python >= 3.8
- PyTorch >= 2.0
- NumPy >= 1.20

## References

- [Fourier Neural Operator](https://arxiv.org/abs/2010.08895)
- [FNO Documentation](https://neuraloperator.github.io/neuraloperator/)
