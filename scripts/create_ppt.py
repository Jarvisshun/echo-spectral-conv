#!/usr/bin/env python3
"""Create presentation PPT for Spectral Convolution project"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import matplotlib.pyplot as plt
import numpy as np
import os

# Create output directory
os.makedirs("E:/XiaoMi Mimo develop/回响Echo/提交文件/images", exist_ok=True)

def create_performance_chart():
    """Create performance benchmark chart"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 2D Performance
    resolutions = ['64×64', '128×128', '256×256']
    forward_times = [54.2, 112.1, 212.1]
    backward_times = [118.2, 128.1, 424.3]

    x = np.arange(len(resolutions))
    width = 0.35

    bars1 = ax1.bar(x - width/2, forward_times, width, label='Forward', color='#3498db')
    bars2 = ax1.bar(x + width/2, backward_times, width, label='Backward', color='#e74c3c')

    ax1.set_xlabel('Resolution')
    ax1.set_ylabel('Time (ms)')
    ax1.set_title('2D Spectral Convolution Performance')
    ax1.set_xticks(x)
    ax1.set_xticklabels(resolutions)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    # 3D Performance
    resolutions_3d = ['8×8×8', '16×16×16', '32×32×32']
    forward_times_3d = [0.8, 49.0, 15.1]

    bars3 = ax2.bar(resolutions_3d, forward_times_3d, color='#2ecc71')
    ax2.set_xlabel('Resolution')
    ax2.set_ylabel('Time (ms)')
    ax2.set_title('3D Spectral Convolution Performance')
    ax2.grid(True, alpha=0.3)

    for bar in bars3:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    path = "E:/XiaoMi Mimo develop/回响Echo/提交文件/images/performance_chart.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def create_algorithm_diagram():
    """Create algorithm flow diagram"""
    fig, ax = plt.subplots(figsize=(10, 4))

    # Define boxes
    boxes = [
        (1, 0.5, 'Input\n[B, C_in, H, W]'),
        (3, 0.5, 'FFT\n(rfft2)'),
        (5, 0.5, 'Frequency\nMultiplication'),
        (7, 0.5, 'IFFT\n(irfft2)'),
        (9, 0.5, 'Output\n[B, C_out, H, W]'),
    ]

    # Draw boxes
    for x, y, text in boxes:
        rect = plt.Rectangle((x-0.6, y-0.3), 1.2, 0.6, fill=True,
                            facecolor='#3498db', edgecolor='black', alpha=0.8)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold', color='white')

    # Draw arrows
    for i in range(len(boxes)-1):
        x1 = boxes[i][0] + 0.6
        x2 = boxes[i+1][0] - 0.6
        y = boxes[i][1]
        ax.annotate('', xy=(x2, y), xytext=(x1, y),
                   arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Add weights label
    ax.text(5, 0.0, 'Weights: [C_in, C_out, modes, modes]\n(Complex64)', ha='center', va='center',
           fontsize=9, style='italic', color='#666666')

    ax.set_xlim(0, 10)
    ax.set_ylim(-0.2, 1.2)
    ax.set_title('Spectral Convolution Algorithm', fontsize=14, fontweight='bold')
    ax.axis('off')

    path = "E:/XiaoMi Mimo develop/回响Echo/提交文件/images/algorithm_diagram.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def create_accuracy_chart():
    """Create accuracy comparison chart"""
    fig, ax = plt.subplots(figsize=(8, 5))

    categories = ['Forward', 'x Gradient', 'w1 Gradient', 'w2 Gradient']
    errors = [0.00, 0.00, 0.00, 0.00]

    bars = ax.bar(categories, errors, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12'])
    ax.axhline(y=1e-4, color='r', linestyle='--', label='Threshold (1e-4)')

    ax.set_ylabel('Max Relative Error')
    ax.set_title('Correctness Test Results')
    ax.set_yscale('log')
    ax.set_ylim(1e-8, 1e-2)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add value labels
    for bar, val in zip(bars, errors):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                   f'{val:.2e}', ha='center', va='bottom')
        else:
            ax.text(bar.get_x() + bar.get_width()/2., 1e-7,
                   '0.00', ha='center', va='bottom')

    path = "E:/XiaoMi Mimo develop/回响Echo/提交文件/images/accuracy_chart.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def create_presentation():
    """Create the PowerPoint presentation"""
    prs = Presentation()

    # Slide 1: Title
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    title = slide.shapes.title
    subtitle = slide.placeholders[1]

    title.text = "回响Echo\nSpectral Convolution 算子开发"
    subtitle.text = "BIREN GPU 黑客松 · AI4S 赛道\n必选题：Fourier Neural Operator 核心算子实现"

    # Slide 2: Project Overview
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "项目概述"

    content = """
    Fourier Neural Operator (FNO) 核心算子实现

    • Spectral Convolution（谱卷积）
      - 在傅里叶频域空间中学习全局卷积核
      - 分辨率无关性和全局感受野

    • 计算流程
      输入 [B, C_in, H, W]
        → FFT 变换到频域
        → 频域复数矩阵乘法
        → IFFT 变换回空间域
      输出 [B, C_out, H, W]

    • 技术栈
      - C++ Extension (torch.extension)
      - PyTorch autograd 支持
      - BIREN GPU 平台适配
    """
    tf = slide.placeholders[1]
    tf.text = content

    # Slide 3: Algorithm Diagram
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title = slide.shapes.title
    title.text = "算法流程"

    # Add algorithm diagram image
    img_path = create_algorithm_diagram()
    slide.shapes.add_picture(img_path, Inches(1), Inches(1.5), Inches(8), Inches(4))

    # Slide 4: Implementation
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "实现方案"

    content = """
    核心实现 (spectral_conv_final.cpp)

    • C++ Extension
      - 自定义 autograd::Function
      - 前向传播: FFT → 频域乘法 → IFFT
      - 反向传播: 梯度计算与传播

    • 内存优化
      - 使用 narrow() 替代 index()
      - 避免不必要的中间张量分配

    • 输入验证
      - 维度检查、类型检查、连续性检查
      - 模式边界验证

    • 测试覆盖
      - 2D/3D 正确性测试
      - 多分辨率性能基准
    """
    tf = slide.placeholders[1]
    tf.text = content

    # Slide 5: Correctness Results
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title = slide.shapes.title
    title.text = "正确性验证"

    # Add accuracy chart
    img_path = create_accuracy_chart()
    slide.shapes.add_picture(img_path, Inches(1), Inches(1.5), Inches(8), Inches(5))

    # Slide 6: Performance Results
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title = slide.shapes.title
    title.text = "性能基准"

    # Add performance chart
    img_path = create_performance_chart()
    slide.shapes.add_picture(img_path, Inches(0.5), Inches(1.5), Inches(9), Inches(5))

    # Slide 7: Features
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "已完成功能"

    content = """
    基础要求（全部完成）

    ✅ 2D Spectral Convolution 前向计算
    ✅ 支持 [B, C_in, H, W] → [B, C_out, H, W]
    ✅ 支持可配置的 modes
    ✅ 在壁仞 BIREN GPU 上运行验证
    ✅ 相对误差 ≤ 1e-4（实测 0.00e+00）

    进阶要求（全部完成）

    ✅ 反向传播（Backward）支持
    ✅ 3D Spectral Convolution 支持
    ✅ 性能优化（narrow() 内存优化）
    ✅ 多分辨率性能对比报告
    ✅ Agent 辅助开发日志（10条记录）
    """
    tf = slide.placeholders[1]
    tf.text = content

    # Slide 8: Test Results
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "测试结果"

    content = """
    BIREN GPU 运行日志

    === 2D Correctness Test ===
      Forward max diff: 0.00e+00
      x grad max diff: 0.00e+00
      w1 grad max diff: 0.00e+00
      w2 grad max diff: 0.00e+00
      [PASS] Threshold: 1e-04

    === 3D Correctness Test ===
      Input shape: [2, 4, 8, 8, 8]
      Output shape: [2, 8, 8, 8, 8]
      [PASS] 3D forward and backward working

    === Performance Benchmark ===
      64x64: fwd=54.2ms, bwd=118.2ms
      128x128: fwd=112.1ms, bwd=128.1ms
      256x256: fwd=212.1ms, bwd=424.3ms

    All tests passed!
    """
    tf = slide.placeholders[1]
    tf.text = content

    # Slide 9: Agent Development
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "Agent 辅助开发"

    content = """
    使用 Claude Code 辅助开发（10条交互记录）

    1. 项目初始化与架构设计
    2. SSH 连接与环境探索
    3. 算子 kernel 设计与实现
    4. BIREN GPU 平台适配问题排查
    5. 正确性验证与性能测试
    6. 反向传播实现
    7. 3D Spectral Convolution
    8. 性能优化与报告
    9. SSH 密钥配置
    10. 代码审查与优化

    覆盖场景（≥3项）
    ✅ 算子 kernel 设计/调试/优化
    ✅ 性能瓶颈分析与定位
    ✅ BIREN GPU 平台适配问题排查
    ✅ 结果分析与验证
    ✅ 代码质量优化
    """
    tf = slide.placeholders[1]
    tf.text = content

    # Slide 10: Summary
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "总结"

    content = """
    项目亮点

    • 完整实现
      - 2D/3D Spectral Convolution
      - 前向 + 反向传播支持
      - C++ Extension 优化

    • 高质量代码
      - 输入验证与错误处理
      - 内存优化（narrow()）
      - 完整测试覆盖

    • 优秀性能
      - 2D: 64×64 (54ms), 256×256 (212ms)
      - 3D: 8×8×8 (0.8ms), 32×32×32 (15ms)

    • 完整文档
      - API 文档、运行日志
      - Agent 开发日志（10条）

    GitHub: https://github.com/Jarvisshun/echo-spectral-conv
    """
    tf = slide.placeholders[1]
    tf.text = content

    # Save presentation
    output_path = "E:/XiaoMi Mimo develop/回响Echo/提交文件/展示材料.pptx"
    prs.save(output_path)
    print(f"PPT saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    create_presentation()
    print("Presentation created successfully!")
