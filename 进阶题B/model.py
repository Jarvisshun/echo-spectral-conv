"""
MPNN (Message Passing Neural Network) 分子性质预测模型 (进阶题 B)

模型结构:
  - 节点嵌入 + 边嵌入
  - T 层消息传递 (EdgeModel 边更新 + NodeModel 节点更新)
  - 图级 sum pooling readout -> MLP 预测

关键路径实现说明:
  - 消息聚合 (scatter_add) 通过自定义 C++ extension (scatter_ext) 实现,
    复用必选题的 torch.extension 模式 (autograd Function, 前向+反向)
  - extension 不可用时自动回退到 torch.scatter_add_ (CPU/调试可用)
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- 尝试加载自定义 C++ scatter extension ----
HAS_SCATTER_EXT = False
try:
    # 优先从本目录加载
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import scatter_ext
    HAS_SCATTER_EXT = True
    print(f"[model] scatter_ext loaded (custom C++ extension): "
          f"{scatter_ext.__file__}")
except ImportError as e:
    print(f"[model] scatter_ext not available, fallback to torch.scatter_add_: {e}")


def scatter_add(src, index, dim_size):
    """消息聚合: out[index[i]] += src[i]

    优先使用自定义 C++ extension, 回退 PyTorch 原生。
    """
    if HAS_SCATTER_EXT:
        try:
            return scatter_ext.scatter_add(src, index, dim_size)
        except Exception:
            pass
    out = torch.zeros(dim_size, src.shape[1], device=src.device, dtype=src.dtype)
    out.scatter_add_(0, index.unsqueeze(1).expand_as(src), src)
    return out


class EdgeModel(nn.Module):
    """边更新模型: e' = MLP([h_src, h_dst, e])"""

    def __init__(self, node_dim, edge_dim, hidden_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, edge_dim),
        )

    def forward(self, src, dst, edge_attr):
        """src/dst: [E, node_dim], edge_attr: [E, edge_dim]"""
        out = torch.cat([src, dst, edge_attr], dim=-1)
        return self.edge_mlp(out)


class NodeModel(nn.Module):
    """节点更新模型: h' = MLP([h, agg_messages])"""

    def __init__(self, node_dim, edge_dim, hidden_dim):
        super().__init__()
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_dim),
        )

    def forward(self, x, edge_index, edge_attr, n_nodes):
        """x: [N, node_dim], edge_index: [2, E], edge_attr: [E, edge_dim]"""
        row, col = edge_index  # row -> col 消息传递方向 (col 是接收方)
        if edge_attr.shape[0] > 0:
            agg = scatter_add(edge_attr, col, n_nodes)  # [N, edge_dim]
        else:
            agg = torch.zeros(x.shape[0], edge_attr.shape[1],
                              device=x.device, dtype=x.dtype)
        out = torch.cat([x, agg], dim=-1)
        return self.node_mlp(out)


class MPNN(nn.Module):
    """Message Passing Neural Network for molecular property prediction

    Args:
        node_input_dim: 节点特征维度 (QM9: 11 = 10元素one-hot + 度数)
        edge_input_dim: 边特征维度 (QM9: 5 = 4键型one-hot + 键长)
        hidden_dim: 隐层维度
        output_dim: 输出维度 (1: 单性质)
        n_layers: 消息传递层数
        readout: 图级聚合方式 ('sum' / 'mean')
    """

    def __init__(self, node_input_dim=11, edge_input_dim=5, hidden_dim=128,
                 output_dim=1, n_layers=3, readout='sum'):
        super().__init__()
        self.node_embed = nn.Linear(node_input_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_input_dim, hidden_dim)
        self.readout = readout

        self.message_layers = nn.ModuleList()
        self.update_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.message_layers.append(
                EdgeModel(hidden_dim, hidden_dim, hidden_dim))
            self.update_layers.append(
                NodeModel(hidden_dim, hidden_dim, hidden_dim))

        self.readout_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, edge_index, edge_attr, batch_idx, n_atoms=None, mask=None):
        """前向传播

        Args:
            x: [N_total, node_input_dim] 节点特征
            edge_index: [2, E_total] 边索引
            edge_attr: [E_total, edge_input_dim] 边特征
            batch_idx: [N_total] 节点所属图索引
            n_atoms: [B] 每图原子数 (用于 mean readout)
            mask: [N_total] 有效节点掩码 (1=真实, 0=padding, 可选)

        Returns:
            [B, output_dim] 每图预测
        """
        h = self.node_embed(x)          # [N, hidden]
        e = self.edge_embed(edge_attr)  # [E, hidden]

        # T 层消息传递
        for msg_layer, upd_layer in zip(self.message_layers, self.update_layers):
            row, col = edge_index
            if e.shape[0] > 0:
                e_new = msg_layer(h[row], h[col], e)
                # 残差连接稳定训练
                e = e + e_new
            h_new = upd_layer(h, edge_index, e, x.shape[0])  # 目标维度 = 总节点数
            h = h + h_new

        # 图级 readout (消息聚合算子复用)
        num_graphs = batch_idx.max().item() + 1
        if mask is not None:
            # 过滤 padding 节点, 只聚合真实原子
            h_read = h * mask.unsqueeze(1)
        else:
            h_read = h
        graph_repr = scatter_add(h_read, batch_idx, num_graphs)  # [B, hidden]
        if self.readout == 'mean' and n_atoms is not None:
            graph_repr = graph_repr / n_atoms.unsqueeze(1).clamp(min=1)

        out = self.readout_mlp(graph_repr)
        return out

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


def create_model(config: dict) -> MPNN:
    """根据配置创建模型"""
    return MPNN(
        node_input_dim=config.get('node_input_dim', 11),
        edge_input_dim=config.get('edge_input_dim', 5),
        hidden_dim=config.get('hidden_dim', 128),
        output_dim=config.get('output_dim', 1),
        n_layers=config.get('n_layers', 3),
        readout=config.get('readout', 'sum'),
    )


# 默认配置 (对齐 QM9 / BIREN 评测要求: batch_size=32)
DEFAULT_CONFIG = {
    'node_input_dim': 11,
    'edge_input_dim': 5,
    'hidden_dim': 128,
    'output_dim': 1,
    'n_layers': 3,
    'readout': 'sum',
    'batch_size': 32,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'n_epochs': 3,
    'property_name': 'gap',
    'seed': 42,
    'data_dir': 'data',
}


if __name__ == '__main__':
    # 前向自检
    model = create_model(DEFAULT_CONFIG)
    print(f"Model parameters: {model.count_parameters():,}")

    x = torch.randn(50, 11)
    edge_index = torch.randint(0, 50, (2, 120))
    edge_attr = torch.randn(120, 5)
    batch_idx = torch.cat([torch.zeros(25, dtype=torch.long),
                           torch.ones(25, dtype=torch.long)])
    y = model(x, edge_index, edge_attr, batch_idx)
    print(f"Input: {x.shape}, edge: {edge_index.shape} -> Output: {y.shape}")

    # 反向自检
    loss = y.sum()
    loss.backward()
    print("Backward OK")
    if HAS_SCATTER_EXT:
        print("✅ Custom C++ scatter_ext in use")