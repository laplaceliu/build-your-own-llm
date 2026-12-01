# 第 9 章：LoRA 参数高效微调 — 低秩适配原理与模块化实现

> 对应代码工程：`chapters/chapter09_lora/`（独立 CMake 工程，目标：`chapter09_lora`）

在第 7 章全量微调 GPT-2 Medium（355M）时，仅仅 3.55 亿参数就需要 6 GB+ 显存和 1.5 GB 以上的独立检查点文件。如果面对 7B、70B 的现代大模型，为每个下游任务单独保存一份全量微调权重几乎是不可承受的。

**LoRA（Low-Rank Adaptation，Hu et al., 2021）** 是当今大模型微调领域最具影响力的参数高效微调（PEFT）技术。本章将在 C++ LibTorch 中从零实现 `LoRALayer`、`LinearWithLoRA` 与整套 `GPTModelWithLoRA`，把可训练参数量压缩到原模型的 **1% 以下**，并完成 LoRA 与全量微调（Full FT）的实战对比与轻量化权重导出！

---

## 本章目标与代码结构

```text
chapters/chapter09_lora/
├── CMakeLists.txt      # 独立构建工程（未纳入顶层 chapters/CMakeLists.txt）
├── include/lora.h      # chE 命名空间：LoRALayer, LinearWithLoRA, MultiHeadAttentionWithLoRA,
│                       #   FeedForwardWithLoRA, GPTModelWithLoRA, freeze_non_lora_parameters
├── src/main.cpp        # 小型 GPT + 400 条合成垃圾短信：LoRA 微调 vs 全量微调对比 + 仅导出 LoRA 权重
└── data -> ../../data  # 复用 GPT-2 BPE 词表
```

---

## 1. LoRA 的核心数学原理

LoRA 基于一个深刻观察：**大模型在适配下游任务时，权重更新矩阵 $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 具有极低的“内在秩（Intrinsic Rank）”**。

因此，我们完全冻结原始预训练权重 $W_0$，只在旁边并联一条低秩旁路，用两个瘦长小矩阵的乘积来近似更新量（在 LibTorch 行向量约定 $x \in \mathbb{R}^{B \times T \times d_{\text{in}}}$ 下）：

$$h = x W_0^\top + b + \frac{\alpha}{r} (x A) B$$

其中：
- $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$：原始线性层权重，**全程冻结**（`requires_grad = false`）；
- $A \in \mathbb{R}^{d_{\text{in}} \times r}$：降维矩阵，使用 **Kaiming Uniform**（$a = \sqrt{5}$）初始化；
- $B \in \mathbb{R}^{r \times d_{\text{out}}}$：升维矩阵，**严格全零初始化（`torch::zeros`）**；
- $r \ll \min(d_{\text{in}}, d_{\text{out}})$：低秩超参（常见取 `4 / 8 / 16`）；
- $\frac{\alpha}{r}$：缩放因子（本章默认 `rank = 8, alpha = 16.0`，即缩放倍数为 `2.0`），用于在你调整 $r$ 时保持更新步长尺度稳定，避免重新大调学习率。

```mermaid
flowchart LR
    X["输入 x<br/>[B, T, d_in]"] --> L["原始 Linear (冻结)<br/>W_0: d_out × d_in"]
    X --> A["矩阵 A (Kaiming Init)<br/>d_in × r"]
    A --> B["矩阵 B (Zero Init)<br/>r × d_out"]
    B --> S["× (alpha / r)"]
    L --> Add(("+ 逐元素相加"))
    S --> Add
    Add --> H["输出 h<br/>[B, T, d_out]"]
```

::: tip 为什么 $B$ 必须初始化为全 0，而 $A$ 不能也是全 0？
1. **$B = 0$ 保证初始等价性**：在训练第 0 步，$\Delta W = AB = 0$，加了 LoRA 的模型前向输出与原预训练模型完全一致（误差 $< 10^{-6}$），不会破坏预训练知识；
2. **$A \ne 0$ 打破梯度对称性**：反向传播时，$\nabla_B \propto A^\top x^\top$。若 $A$ 也初始化为 0，则 $A$ 和 $B$ 的梯度都将恒为 0，整条旁路永远学不到任何东西！
:::

---

## 2. 推理期零额外开销：权重合并（Weight Merging）

训练完成后，因为矩阵乘法满足分配律，线上推理时根本不需要额外计算旁路，只需离线合并一次权重即可：

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} (A B)^\top \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$$

合并后模型退化为标准 `nn::Linear`，**推理延迟零增加**！

> 说明：当前 `include/lora.h` 实现了训练期的并联前向 `linear_->forward(x) + lora_->forward(x)`，尚未封装 `merge_weights()` 方法；读者可以在 `LinearWithLoRAImpl` 中用 `NoGradGuard` + `linear_->weight.add_(A_.matmul(B_).t() * (alpha_ / rank_))` 轻松补全这一 5 行扩展！

---

## 3. C++ LibTorch 核心实现（`include/lora.h`）

### 3.1 `LoRALayer` 与 `LinearWithLoRA`

```cpp
class LoRALayerImpl : public torch::nn::Module {
 public:
  LoRALayerImpl(int64_t in_dim, int64_t out_dim, int64_t rank,
                double alpha, double dropout = 0.0)
      : rank_(rank), alpha_(alpha) {
    TORCH_CHECK(rank > 0, "LoRA rank must be > 0");
    A_ = register_parameter("A", torch::empty({in_dim, rank}, torch::kFloat32));
    torch::nn::init::kaiming_uniform_(A_, std::sqrt(5.0));
    B_ = register_parameter("B", torch::zeros({rank, out_dim}, torch::kFloat32));
    if (dropout > 0.0) {
      dropout_ = register_module("dropout", torch::nn::Dropout(dropout));
    }
  }

  torch::Tensor forward(const torch::Tensor& x) {
    auto h = dropout_ ? dropout_->forward(x) : x;
    return (h.matmul(A_)).matmul(B_) * (alpha_ / static_cast<double>(rank_));
  }
  ...
};
TORCH_MODULE(LoRALayer);
```

`LinearWithLoRAImpl` 接管一个现有的 `torch::nn::Linear`，当 `rank > 0` 时自动冻结内部 `linear_` 的全部参数，并注册 `"lora"` 子模块；当 `rank == 0` 时退化为普通线性层包装。

### 3.2 一键冻结全网非 LoRA 参数

`freeze_non_lora_parameters()` 通过递归遍历 `named_parameters(true)`，仅保留路径中包含 `".lora.A"` 或 `".lora.B"` 的张量开启梯度：

```cpp
int64_t freeze_non_lora_parameters(torch::nn::Module& model) {
  int64_t trainable = 0;
  for (auto& kv : model.named_parameters(/*recurse=*/true)) {
    const auto& name = kv.key();
    bool is_lora = (name.find(".lora.A") != std::string::npos) ||
                   (name.find(".lora.B") != std::string::npos);
    kv.value().set_requires_grad(is_lora);
    if (is_lora) trainable += kv.value().numel();
  }
  return trainable;
}
```

### 3.3 动态替换分类头：`replace_module` 而非 `register_module`

在 `GPTModelWithLoRAImpl::replace_out_head_for_classification()` 中，若直接再次调用 `register_module("out_head", ...)`，LibTorch 会抛出**重名子模块异常**。正确做法是调用 **`replace_module("out_head", new_head)`** 原地热替换。

---

## 4. 参数量压缩实测与 LoRA vs 全量微调实验

`src/main.cpp` 构建了一个 4 层小型 GPT（`vocab = 50257, ctx = 128, emb_dim = 128, n_heads = 4, n_layers = 4, rank = 8, alpha = 16.0`）并在 400 条合成垃圾/正常短信数据集（280 训练 / 40 验证 / 80 测试）上跑了两组对比实验：

### 参数量精算（`emb_dim = 128, L = 4, rank = 8`）

| 部位 | LoRA 参数计算 | 可训练参数量 |
| :--- | :--- | ---: |
| 单层 Attention（`W_q, W_k, W_v, out_proj`） | $4 \times (128 \times 8 + 8 \times 128)$ | `8,192` |
| 单层 FFN（`128→512` 与 `512→128`） | $2 \times (128 \times 8 + 8 \times 512)$ | `10,240` |
| **4 层 TransformerBlock 合计 LoRA 参数** | $4 \times 18{,}432$ | **`73,728`**（FP32 仅 **~295 KB**！） |
| 全模型总参数量（含 `50257×128` 词表） | — | **`~7,310,000`** |
| **LoRA 可训练参数占比** | $73{,}728 / 7{,}310{,}000$ | **~1.0%** |

> 在更大模型上压缩比更加惊人：以 GPT-2 Large（774M 参数）为例，`rank = 8` 时 LoRA 参数仅约 **121 万**，占总参数量不到 **0.16%**！

### 训练配置对比与轻量化导出

- **实验 1（LoRA 微调）**：仅训练 LoRA 参数，学习率通常可设为全量微调的 **10 倍**（`lr = 5e-4, epochs = 5`），显存与每轮耗时显著更低；
- **实验 2（全量微调对照）**：解冻全网所有参数，`lr = 5e-5, epochs = 5`；
- **轻量化导出**：程序仅把带 `.lora.A` / `.lora.B` 的张量写出至 `/tmp/lora_chapter09_rank8.bin`，文件体积仅约 **~300 KB**，相比动辄数百 MB ~ 数 GB 的全量 `.pth` 缩小了两个数量级以上！

---

## 5. 独立编译与运行

```bash
cmake -S chapters/chapter09_lora \
      -B chapters/chapter09_lora/build \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
      -DTORCH_ROOT=/opt/libtorch
cmake --build chapters/chapter09_lora/build -j

# 运行演示（CPU）
LD_LIBRARY_PATH=/opt/libtorch/lib:/usr/local/cuda-13.0/lib64 \
  ./chapters/chapter09_lora/build/chapter09_lora
```

---

## 本章 C++ / LibTorch 避坑清单

1. **热替换子模块必须用 `replace_module()`**：重复调用 `register_module("out_head", ...)` 会直接抛异常。
2. **参数名匹配要严格对齐注册名**：`LinearWithLoRA` 注册了子模块 `"lora"` 及其内部参数 `"A"` / `"B"`，因此 `named_parameters()` 中的完整键名包含 `".lora.A"` 与 `".lora.B"`（而不是 `lora_A` / `lora_B`）。
3. **现行演示代码中的 3 处注意点（适合作为进阶改造练习）**：
   - `--cuda` 运行时，`main.cpp` 的 `classify_forward()` 构造输入张量 `x` 时留在 CPU，需追加 `.to(device)` 才能与 GPU 模型对齐；
   - 全量微调对照实验直接复用了 LoRA 训完的 `model` 对象，更严谨的做法是在实验 1 之前深拷贝初始权重；
   - `/tmp/lora_chapter09_rank8.bin` 是用于直观度量字节大小的极简二进制导出，生产环境保存 LoRA Adapter 建议使用 `safetensors` 或 `torch::save` 写入带长度前缀的自描述结构。
