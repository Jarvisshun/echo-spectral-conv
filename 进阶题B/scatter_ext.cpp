// scatter_add C++ 扩展 (进阶题 B: GNN 分子性质预测)
//
// 复用必选题的 torch.extension 开发路线:
//   - 自定义 autograd Function (torch::autograd::Function)
//   - 完整前向/反向传播
//   - 消息聚合核心算子: scatter_add
//
// 对应 GNN 关键路径:
//   1. 边消息聚合: 节点接收邻居消息 (edge_index -> node)
//   2. 图级 readout: 节点特征 sum-pooling 到图特征 (batch_idx -> graph)
//
// 构建: ./build.sh
// 加载: import scatter_ext

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <vector>

// ---------------------------------------------------------------------------
// 前向: out[index[i]] += src[i]
//    src:   [E, D] 或 [E]
//    index: [E] int64, 目标行索引
//    dim_size: 输出行数 N
// ---------------------------------------------------------------------------
at::Tensor scatter_add_forward(
    const at::Tensor& src,
    const at::Tensor& index,
    int64_t dim_size) {
  TORCH_CHECK(src.device().is_cpu() || src.device().is_cuda() || src.device().is_privateuseone(),
              "scatter_add: unsupported device");
  TORCH_CHECK(index.scalar_type() == at::kLong, "scatter_add: index must be int64");
  TORCH_CHECK(src.size(0) == index.size(0), "scatter_add: src and index length mismatch");

  at::Tensor src_contig = src.contiguous();
  at::Tensor index_contig = index.contiguous();

  // 用 PyTorch 原生 scatter_add_ 保证与参考实现数值一致 (并已在 BIREN GPU 验证可用)
  at::Tensor out = at::zeros({dim_size, src_contig.size(1)}, src_contig.options());
  out.scatter_add_(0, index_contig.unsqueeze(1).expand_as(src_contig), src_contig);
  return out;
}

// ---------------------------------------------------------------------------
// 反向: grad_src[i] = grad_out[index[i]]
// ---------------------------------------------------------------------------
at::Tensor scatter_add_backward(
    const at::Tensor& grad_out,
    const at::Tensor& index,
    int64_t src_len) {
  at::Tensor grad_out_contig = grad_out.contiguous();
  at::Tensor index_contig = index.contiguous();
  // gather: grad_src = grad_out[index]
  at::Tensor grad_src = grad_out_contig.index_select(0, index_contig);
  return grad_src;
}

// ---------------------------------------------------------------------------
// autograd Function 封装
// ---------------------------------------------------------------------------
class ScatterAddFunction : public torch::autograd::Function<ScatterAddFunction> {
 public:
  static at::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const at::Tensor& src,
      const at::Tensor& index,
      int64_t dim_size) {
    ctx->save_for_backward({index});
    ctx->saved_data["src_len"] = (int64_t)src.size(0);
    return scatter_add_forward(src, index, dim_size);
  }

  static std::vector<at::Tensor> backward(
      torch::autograd::AutogradContext* ctx,
      std::vector<at::Tensor> grad_outputs) {
    auto saved = ctx->get_saved_variables();
    at::Tensor index = saved[0];
    int64_t src_len = ctx->saved_data["src_len"].toInt();
    at::Tensor grad_src = scatter_add_backward(grad_outputs[0], index, src_len);
    return {grad_src, at::Tensor(), at::Tensor()};
  }
};

// ---------------------------------------------------------------------------
// Python 入口
// ---------------------------------------------------------------------------
at::Tensor scatter_add(
    const at::Tensor& src,
    const at::Tensor& index,
    int64_t dim_size) {
  return ScatterAddFunction::apply(src, index, dim_size);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scatter_add", &scatter_add, "Custom scatter_add (autograd)");
}