"""
正确性验证套件: QM9 GNN 分子性质预测 (进阶题 B)

覆盖:
  1. C++ scatter extension vs PyTorch 参考实现 数值一致性 (前向 + 梯度)
  2. scatter extension 不可用时回退路径
  3. 统一 shape padding collate 正确性 (mask 有效性 / shape 一致性 / 无污染)
  4. MPNN 前向/反向自检 (梯度存在且有限)
  5. 端到端冒烟: 小规模训练一个 batch, 验证 loss 下降 + 无 NaN

用法:
    python3 test_correctness.py            # 自动检测设备 (supa/cuda/cpu)
    python3 test_correctness.py --device cpu   # 强制 CPU
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL = __import__('model')
from dataset import (QM9Dataset, collate_padded, create_dataloaders,
                     MAX_ATOMS, MAX_EDGES)

PASS, FAIL = 0, 0


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {name} {detail}")
    else:
        FAIL += 1
        print(f"  ❌ {name} {detail}")


def test_scatter_extension(device):
    """1. C++ extension vs PyTorch 原生: 前向 + 梯度一致性"""
    print("\n[1] C++ scatter extension 数值一致性")
    torch.manual_seed(42)
    if MODEL.HAS_SCATTER_EXT:
        print(f"  (使用自定义 extension: {MODEL.scatter_ext.__file__})")
    else:
        print("  (extension 不可用, 当前测试仅验证回退路径)")

    # 多组随机 shape
    ok = True
    for n_edges, n_nodes, dim in [(250, 100, 32), (100, 40, 128), (30, 15, 64)]:
        src = torch.randn(n_edges, dim, device=device, requires_grad=True)
        index = torch.randint(0, n_nodes, (n_edges,), device=device)

        # 自定义实现 (extension 或回退)
        out_custom = MODEL.scatter_add(src, index, n_nodes)
        loss_custom = out_custom.pow(2).sum()
        loss_custom.backward()
        grad_custom = src.grad.clone()
        src.grad = None

        # PyTorch 参考实现 (独立图, 不共享 src 的梯度路径)
        src_ref = src.detach().clone().requires_grad_(True)
        out_ref = torch.zeros(n_nodes, dim, device=device)
        out_ref.scatter_add_(0, index.unsqueeze(1).expand_as(src_ref), src_ref)
        grad_ref = torch.autograd.grad(out_ref.pow(2).sum(), src_ref)[0]

        fwd_diff = (out_custom.detach() - out_ref).abs().max().item()
        grad_diff = (grad_custom - grad_ref).abs().max().item()
        if fwd_diff > 1e-5 or grad_diff > 1e-5:
            ok = False
            print(f"    shape (E={n_edges},N={n_nodes},D={dim}): "
                  f"fwd_diff={fwd_diff:.2e} grad_diff={grad_diff:.2e}")
    check("scatter_add 前向+梯度与参考一致 (3 组随机 shape)",
          ok, "(rel err ≤1e-5)")


def test_fallback(device):
    """2. 回退路径: 禁用 extension 后仍正确"""
    print("\n[2] PyTorch 原生回退路径")
    torch.manual_seed(7)
    src = torch.randn(200, 32, device=device)
    index = torch.randint(0, 80, (200,), device=device)

    save = MODEL.HAS_SCATTER_EXT
    MODEL.HAS_SCATTER_EXT = False  # 强制回退
    out_fb = MODEL.scatter_add(src, index, 80)
    MODEL.HAS_SCATTER_EXT = save  # 恢复

    out_ref = torch.zeros(80, 32, device=device)
    out_ref.scatter_add_(0, index.unsqueeze(1).expand_as(src), src)
    check("回退路径输出与参考一致",
          torch.allclose(out_fb, out_ref, atol=1e-6))


def test_padding_collate(device):
    """3. 统一 shape padding collate 正确性"""
    print("\n[3] 统一 shape padding collate")
    # 构造 4 个不同大小的分子
    mols = []
    for na, n_bonds in [(4, 3), (8, 7), (15, 14), (29, 28)]:
        x = torch.randn(na, 11)
        ei = torch.cat([torch.arange(1, n_bonds + 1).unsqueeze(0),
                        torch.arange(0, n_bonds).unsqueeze(0)], dim=0)
        ea = torch.randn(n_bonds, 5)
        mols.append({'x': x, 'edge_index': ei.long(), 'edge_attr': ea,
                     'y': torch.tensor(0.3), 'n_atoms': na})
        # 补充反向边
    mols_full = []
    for m in mols:
        m2 = dict(m)
        m2['edge_index'] = torch.cat([m['edge_index'], m['edge_index'].flip(0)], dim=1)
        m2['edge_attr'] = torch.cat([m['edge_attr'], m['edge_attr']], dim=0)
        mols_full.append(m2)

    B = len(mols_full)
    out = collate_padded(mols_full)

    # shape 一致性
    check("x shape [B*30, 11]", out['x'].shape == (B * MAX_ATOMS, 11),
          str(tuple(out['x'].shape)))
    check("edge_index shape [2, B*56]",
          out['edge_index'].shape == (2, B * MAX_EDGES),
          str(tuple(out['edge_index'].shape)))
    check("edge_attr shape [B*56, 5]",
          out['edge_attr'].shape == (B * MAX_EDGES, 5),
          str(tuple(out['edge_attr'].shape)))

    # mask: 每分子前 n_atoms 个为 1, 其余为 0
    mask_ref = torch.zeros(B * MAX_ATOMS)
    for i, m in enumerate(mols_full):
        mask_ref[i * MAX_ATOMS: i * MAX_ATOMS + m['n_atoms']] = 1.0
    check("mask 标记真实原子/padding", torch.equal(out['mask'], mask_ref))

    # 无污染: padding 边只连接虚拟节点 (base+29), 不触碰真实原子
    virtual = (torch.arange(B) * MAX_ATOMS + (MAX_ATOMS - 1)).unsqueeze(0)
    e_starts = torch.arange(B) * MAX_EDGES
    for i, m in enumerate(mols_full):
        n_real = m['edge_index'].shape[1]
        pad_mask = torch.zeros(MAX_EDGES, dtype=torch.bool)
        pad_mask[n_real:] = True
        pad_ei = out['edge_index'][:, e_starts[i]: e_starts[i] + MAX_EDGES]
        # 真实边端点都在该分子真实节点范围内
        real_ei = pad_ei[:, :n_real]
        base = i * MAX_ATOMS
        check(f"分子{i} 真实边端点有效",
              (real_ei >= base).all().item() and
              (real_ei < base + m['n_atoms']).all().item())
        # padding 边端点 == 虚拟节点
        pad_ei_p = pad_ei[:, n_real:]
        check(f"分子{i} padding 边只连虚拟节点",
              (pad_ei_p == base + MAX_ATOMS - 1).all().item())
    # 真实边内容保持 (特征/端点偏移)
    m0 = mols_full[0]
    check("分子0 前 2*3 条边与输入一致 (端点+offset)",
          torch.equal(out['edge_index'][:, :m0['edge_index'].shape[1]],
                      m0['edge_index']))


def test_model_smoke(device):
    """4. MPNN 前向/反向自检"""
    print("\n[4] MPNN 前向/反向自检")
    torch.manual_seed(42)
    model = MODEL.create_model(MODEL.DEFAULT_CONFIG).to(device)
    n_params = model.count_parameters()
    check("模型参数量 372,737", n_params == 372737, f"({n_params:,})")

    # 前向
    x = torch.randn(4 * 30, 11, device=device)
    ei = torch.randint(0, 4 * 30, (2, 4 * 56), device=device)
    ea = torch.randn(4 * 56, 5, device=device)
    bi = torch.repeat_interleave(torch.arange(4, device=device), 30)
    na = torch.tensor([8, 12, 15, 29], device=device)
    mask = torch.rand(4 * 30, device=device) > 0  # 全 1 便于自检

    out = model(x, ei, ea, bi, na, mask)
    check("前向输出 [4, 1]", out.shape == (4, 1), str(tuple(out.shape)))
    check("输出有限 (无 NaN/Inf)", torch.isfinite(out).all().item())

    # 反向
    loss = out.pow(2).sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    all_finite = all(torch.isfinite(g).all().item() for g in grads)
    has_grad = len(grads) == sum(p.requires_grad for p in model.parameters())
    check("全部参数获得有限梯度", all_finite and has_grad,
          f"({len(grads)}/{sum(p.requires_grad for p in model.parameters())})")

    # 带真实 padding 的完整前向
    out2 = model(x, ei, ea, bi, na, mask)
    check("二次前向 shape 稳定", out2.shape == (4, 1))


def test_training_smoke(device):
    """5. 端到端冒烟: 单 batch 训练, loss 下降 + 无 NaN"""
    print("\n[5] 端到端训练冒烟")
    torch.manual_seed(0)
    model = MODEL.create_model(MODEL.DEFAULT_CONFIG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.randn(32 * 30, 11, device=device)
    ei = torch.randint(0, 32 * 30, (2, 32 * 56), device=device)
    ea = torch.randn(32 * 56, 5, device=device)
    bi = torch.repeat_interleave(torch.arange(32, device=device), 30)
    na = torch.randint(5, 29, (32,), device=device)
    mask = torch.zeros(32 * 30, device=device)
    for i in range(32):
        mask[i * 30: i * 30 + int(na[i])] = 1.0
    y = torch.randn(32, device=device)

    losses = []
    for step in range(5):
        opt.zero_grad()
        pred = model(x, ei, ea, bi, na, mask).squeeze(-1)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    check("5 step 训练 loss 有限",
          all(np.isfinite(l) for l in losses), f"{losses}")
    check("loss 下降 (smoke)", losses[-1] < losses[0],
          f"{losses[0]:.4f} -> {losses[-1]:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default=None,
                        help='cpu / cuda / supa (默认自动检测)')
    args = parser.parse_args()

    from train import get_device
    device = torch.device(args.device) if args.device else get_device()
    print(f"测试设备: {device}")
    if str(device) == 'supa':
        print("BIREN GPU (SUPA) 已就绪")

    # 数据加载 (验证真实数据可用)
    print("\n[0] QM9 真实数据缓存加载")
    cfg = {'data_dir': 'data', 'cache_file': 'data/qm9_processed.npz',
           'batch_size': 32}
    if os.path.exists('data/qm9_processed.npz'):
        tr, va, te = create_dataloaders(cfg)
        check("数据划分 110k/10k/13,885",
              (len(tr.dataset), len(va.dataset), len(te.dataset)) ==
              (110000, 10000, 13885),
              f"{len(tr.dataset)}/{len(va.dataset)}/{len(te.dataset)}")
        b = next(iter(tr))
        check("batch shape 统一 [B*30, 11]",
              b['x'].shape == (32 * MAX_ATOMS, 11))
    else:
        print("  ⚠️  缓存不存在, 跳过 (首次运行请先 preprocess.py)")

    test_scatter_extension(device)
    test_fallback(device)
    test_padding_collate(device)
    test_model_smoke(device)
    test_training_smoke(device)

    print(f"\n{'='*50}")
    print(f"结果: {PASS} 通过 / {FAIL} 失败")
    if FAIL == 0:
        print("✅ 全部正确性验证通过!")
        return 0
    print("❌ 存在失败项")
    return 1


if __name__ == '__main__':
    sys.exit(main())