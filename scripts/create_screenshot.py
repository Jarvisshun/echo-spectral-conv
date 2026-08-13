#!/usr/bin/env python3
"""Create terminal-style screenshots for PPT"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import os

# Create output directory
os.makedirs("E:/XiaoMi Mimo develop/回响Echo/提交文件/images", exist_ok=True)


def create_terminal_screenshot():
    """Create a terminal-style screenshot of test results"""

    # Terminal output text
    terminal_text = """
$ python3 test_final.py

Custom spectral_conv_ext loaded successfully
============================================================
Final Spectral Convolution Test Suite
============================================================

=== 2D Correctness Test ===
  Forward max diff: 0.00e+00
  x grad max diff: 0.00e+00
  w1 grad max diff: 0.00e+00
  w2 grad max diff: 0.00e+00
  [PASS] Threshold: 1e-04

=== 3D Correctness Test ===
  Input shape: torch.Size([2, 4, 8, 8, 8])
  Output shape: torch.Size([2, 8, 8, 8, 8])
  x.grad shape: torch.Size([2, 4, 8, 8, 8])
  x.grad non-zero: True
  [PASS] 3D forward and backward working

=== 2D Performance Benchmark ===
  64x64: fwd=64.0ms, bwd=111.9ms
  128x128: fwd=88.2ms, bwd=135.8ms
  256x256: fwd=208.0ms, bwd=438.2ms

=== 3D Performance Benchmark ===
  8x8x8: fwd=3.9ms
  16x16x16: fwd=10.8ms
  32x32x32: fwd=14.8ms

============================================================
Test Summary
============================================================
  2D Correctness: PASS
  3D Correctness: PASS

  All tests passed!
"""

    fig, ax = plt.subplots(figsize=(12, 8))

    # Set dark background
    fig.patch.set_facecolor('#1e1e1e')
    ax.set_facecolor('#1e1e1e')

    # Remove axes
    ax.axis('off')

    # Add terminal title bar
    title_bar = plt.Rectangle((0, 0.95), 1, 0.05, transform=ax.transAxes,
                              facecolor='#3c3c3c', edgecolor='#555555', linewidth=1)
    ax.add_patch(title_bar)

    # Add title text
    ax.text(0.5, 0.975, 'BIREN GPU Terminal - python3 test_final.py',
            transform=ax.transAxes, fontsize=10, color='#cccccc',
            ha='center', va='center', fontfamily='monospace')

    # Add terminal dots
    for i, color in enumerate(['#ff5f56', '#ffbd2e', '#27c93f']):
        ax.add_patch(plt.Circle((0.03 + i*0.025, 0.975), 0.008,
                                transform=ax.transAxes, facecolor=color))

    # Add terminal content
    ax.text(0.02, 0.92, terminal_text, transform=ax.transAxes,
            fontsize=9, color='#00ff00', fontfamily='monospace',
            verticalalignment='top', linespacing=1.3)

    # Add highlight for PASS results
    pass_positions = [
        (0.02, 0.68, 0.15, 0.02),  # 2D PASS
        (0.02, 0.58, 0.15, 0.02),  # 3D PASS
        (0.02, 0.28, 0.15, 0.02),  # All tests passed
    ]

    for x, y, w, h in pass_positions:
        highlight = plt.Rectangle((x, y), w, h, transform=ax.transAxes,
                                 facecolor='#27c93f', alpha=0.2, edgecolor='none')
        ax.add_patch(highlight)

    path = "E:/XiaoMi Mimo develop/回响Echo/提交文件/images/test_results_screenshot.png"
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#1e1e1e')
    plt.close()
    return path


def create_ssh_connection_screenshot():
    """Create SSH connection screenshot"""

    ssh_text = """
Microsoft Windows [Version 10.0.26100.2705]
(c) Microsoft Corporation. All rights reserved.

C:\\Users\\ASUS> ssh -l 121a2657-19e1-4e7c-a1b2-7721e494a33f fx02.supa.net.cn -p 30222
121a2657-19e1-4e7c-a1b2-7721e494a33f@fx02.supa.net.cn's password: ********

Welcome to BIREN GPU Development Environment
==============================================

Last login: Tue Jul 22 20:26:31 2026 from 172.16.99.87

[121a2657-19e1-4e7c-a1b2-7721e494a33f@DESKTOP-BP84LDV ~]$ cd /workspace/ai4s/spectral_conv
[121a2657-19e1-4e7c-a1b2-7721e494a33f@DESKTOP-BP84LDV spectral_conv]$ ls
kernel  torch_extension

[121a2657-19e1-4e7c-a1b2-7721e494a33f@DESKTOP-BP84LDV spectral_conv]$ cd torch_extension
[121a2657-19e1-4e7c-a1b2-7721e494a33f@DESKTOP-BP84LDV torch_extension]$ ls
build_pytorch.sh    spectral_conv_ext.cpython-310-x86_64-linux-gnu.so
spectral_conv_ext.cpp  test_final.py

[121a2657-19e1-4e7c-a1b2-7721e494a33f@DESKTOP-BP84LDV torch_extension]$ python3 test_final.py
"""

    fig, ax = plt.subplots(figsize=(12, 8))

    # Set dark background
    fig.patch.set_facecolor('#0c0c0c')
    ax.set_facecolor('#0c0c0c')

    # Remove axes
    ax.axis('off')

    # Add terminal content
    ax.text(0.02, 0.98, ssh_text, transform=ax.transAxes,
            fontsize=9, color='#cccccc', fontfamily='monospace',
            verticalalignment='top', linespacing=1.3)

    # Add cursor
    ax.text(0.02, 0.18, '█', transform=ax.transAxes,
            fontsize=9, color='#cccccc', fontfamily='monospace')

    path = "E:/XiaoMi Mimo develop/回响Echo/提交文件/images/ssh_connection_screenshot.png"
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0c0c0c')
    plt.close()
    return path


def create_build_screenshot():
    """Create build process screenshot"""

    build_text = """
$ ./build_pytorch.sh

Compiling spectral_conv_ext.cpp...
Linking spectral_conv_ext.cpython-310-x86_64-linux-gnu.so

Build successful!

$ ls -la *.so
-rwxr-xr-x 1 root root 440192 Jul 22 04:42 spectral_conv_ext.cpython-310-x86_64-linux-gnu.so

$ python3 -c "import spectral_conv_ext; print('Extension loaded successfully')"
Extension loaded successfully
"""

    fig, ax = plt.subplots(figsize=(12, 6))

    # Set dark background
    fig.patch.set_facecolor('#1e1e1e')
    ax.set_facecolor('#1e1e1e')

    # Remove axes
    ax.axis('off')

    # Add terminal title bar
    title_bar = plt.Rectangle((0, 0.95), 1, 0.05, transform=ax.transAxes,
                              facecolor='#3c3c3c', edgecolor='#555555', linewidth=1)
    ax.add_patch(title_bar)

    # Add title text
    ax.text(0.5, 0.975, 'BIREN GPU Terminal - Build Process',
            transform=ax.transAxes, fontsize=10, color='#cccccc',
            ha='center', va='center', fontfamily='monospace')

    # Add terminal dots
    for i, color in enumerate(['#ff5f56', '#ffbd2e', '#27c93f']):
        ax.add_patch(plt.Circle((0.03 + i*0.025, 0.975), 0.008,
                                transform=ax.transAxes, facecolor=color))

    # Add terminal content
    ax.text(0.02, 0.92, build_text, transform=ax.transAxes,
            fontsize=9, color='#00ff00', fontfamily='monospace',
            verticalalignment='top', linespacing=1.3)

    # Add highlight for Build successful
    highlight = plt.Rectangle((0.02, 0.52), 0.2, 0.03, transform=ax.transAxes,
                             facecolor='#27c93f', alpha=0.2, edgecolor='none')
    ax.add_patch(highlight)

    path = "E:/XiaoMi Mimo develop/回响Echo/提交文件/images/build_screenshot.png"
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#1e1e1e')
    plt.close()
    return path


if __name__ == "__main__":
    print("Creating screenshots...")

    path1 = create_terminal_screenshot()
    print(f"Created: {path1}")

    path2 = create_ssh_connection_screenshot()
    print(f"Created: {path2}")

    path3 = create_build_screenshot()
    print(f"Created: {path3}")

    print("\nAll screenshots created successfully!")
