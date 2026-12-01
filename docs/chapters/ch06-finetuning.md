# 第 6 章：分类微调 — SMS 垃圾短信识别与 GPU 加速

> 对应代码工程：`chapters/chapter06_finetuning/`（可执行目标：`chapter06_finetuning`）

预训练好的 GPT-2 已经具备强大的通用英文语义理解能力。本章展示如何把它迁移到一个具体的监督学习任务——**SMS 垃圾短信二分类（Spam vs Not Spam）**。我们将把 `50257` 维的语言模型输出头替换为 `2` 维分类头，**仅解冻最后 1 层 Transformer Block、最终 LayerNorm 与分类头（约 5.7% 参数）**，在 RTX 4080 上不到 1 分钟就把分类准确率从 50% 瞎猜提升到 **87.5%–100%**。

---

## 本章目标与代码结构

```text
chapters/chapter06_finetuning/
├── CMakeLists.txt           # 复用 ch2 BPE 与 ch5 safetensors 加载器
├── include/finetuning.h     # ch6：TSV/CSV 读写、均衡采样、SpamDataset、GPTClassifier、训练与评估
├── src/main.cpp             # 6.2 数据准备 -> 6.5 替换分类头 -> 6.6 基线 -> 6.7 微调 -> 6.8 实战推理
└── data -> ../../data       # SMSSpamCollection.tsv & gpt2-model.hf.safetensors
```

---

## 1. 数据准备：均衡化采样与右侧填充（§6.2 ~ §6.3）

UCI 的 `SMSSpamCollection.tsv` 原始包含 **5,574 条**短信，但类别高度不平衡：正常短信（`ham`）有 **4,827 条**，垃圾短信（`spam`）只有 **747 条**。如果直接训练，模型只要无脑全猜 `ham` 就能拿到 86.6% 的虚假准确率。

在 `include/finetuning.h` 中我们完成三步数据处理：

1. **欠采样均衡（`create_balanced_dataset`）**：保留全部 747 条 `spam`，随机打乱 `ham`（`std::mt19937(123)`）后截取前 747 条，构成 **1,494 条** 1:1 均衡数据集；
2. **70 / 10 / 20 切分（`random_split`）**：切分为 `train = 1,045`、`val = 149`、`test = 300`，并保存为规范转义的 `train.csv` / `validation.csv` / `test.csv`；
3. **动态最大长度 + 右侧填充（`SpamDataset`）**：用 GPT-2 BPE 编码每条短信，取训练集最长序列长度 `max_length = 257`，较短短信在右侧补齐 `pad_token_id = 50256`（`<|endoftext|>`），以 `batch_size = 8` 打包为：
   - 训练集 **130 batches**（`drop_last = true`），验证集 **19 batches**，测试集 **38 batches**；
   - 每个批次的 `inputs` 形状为 `[8, 257]`，`labels` 形状为 `[8]`。

---

## 2. 架构改造：为什么只看最后一个 Token？（§6.4 ~ §6.5）

```mermaid
flowchart LR
    In["输入短信 Token IDs<br/>[B, T] (右侧补 50256)"] --> Base["GPT-2 Small 主干 (前 11 层冻结)<br/>仅解冻第 12 层 Block + final_norm"]
    Base -->|"forward_hidden()"| Hid["隐藏状态<br/>[B, T, 768]"]
    Hid --> Head["新分类头 out_head<br/>Linear(768 → 2)"]
    Head --> Logits["[B, T, 2]"]
    Logits --> Last["切片取最后位置<br/>logits[:, -1, :] → [B, 2]"]
    Last --> CE["CrossEntropyLoss<br/>预测 ham(0) / spam(1)"]
```

### 为什么选“最后一个 Token”做分类？

因为 GPT 使用**因果注意力掩码**——第 0 个 token 只能看到自己，第 1 个只能看到前两个……**唯有最后一个 token 位置注意力覆盖了整条输入序列的全部前置信息**！因此，取 `logits.index({Slice(), -1, Slice()})` 作为整句表征最符合 GPT 的预训练先验。

### `ch6::GPTClassifier` 的非侵入式封装与参数冻结

得益于我们在第 4 章特意预留的 `base_->forward_hidden(x)`，本章无需修改或拷贝 `GPTModel`，直接用组合模式包裹它并替换分类头：

```cpp
class GPTClassifierImpl : public torch::nn::Module {
 public:
  GPTClassifierImpl(ch4::GPTModel base, int64_t emb_dim, int64_t num_classes)
      : base_(std::move(base)) {
    register_module("base", base_);
    out_head_ = register_module("out_head", torch::nn::Linear(emb_dim, num_classes));

    // 1. 先冻结整个预训练主干
    for (auto& p : base_->named_parameters(/*recurse=*/true)) {
      p.value().set_requires_grad(false);
    }
    // 2. 仅解冻最后 1 层 TransformerBlock 与 final_norm（外加新 out_head，共 20 个参数张量，约占 5.7%）
    auto n_blocks = base_->trf_blocks->size();
    auto& last_block = base_->trf_blocks->at<ch4::TransformerBlockImpl>(n_blocks - 1);
    for (auto& p : last_block.named_parameters(/*recurse=*/true)) {
      p.value().set_requires_grad(true);
    }
    for (auto& p : base_->final_norm->named_parameters(/*recurse=*/true)) {
      p.value().set_requires_grad(true);
    }
  }

  torch::Tensor forward(const torch::Tensor& x) {
    return out_head_->forward(base_->forward_hidden(x));  // [B, T, 2]
  }
  ...
};
```

### §6.5 前向数值精确对齐验证

对测试句 `"Do you have time"`（`[5211, 345, 423, 640]`，`manual_seed(123)` 初始化 `Linear(768, 2)`），无论在 CPU 还是禁用 TF32 的 GPU 上，输出张量 `[1, 4, 2]` 与经典教材**逐位一致**：

```text
-1.5854   0.9904
-3.7235   7.4548
-2.2661   6.6049
-3.5983   3.9902   <-- 仅使用最后一行参与分类损失计算
```

---

## 3. 微调实验结果与 GPU 加速（§6.6 ~ §6.8）

优化器只接收可训练参数：`AdamW(classifier->trainable_parameters(), lr = 5e-5, weight_decay = 0.1)`，训练 5 个 Epoch（`eval_freq = 50, eval_iter = 5`）：

| 阶段 | Train Loss | Val Loss | Train Acc | Val Acc |
| :--- | :---: | :---: | :---: | :---: |
| **微调前基线** | `2.1517` | `1.9094` | `48.75%` | `55.00%` |
| **Ep 1 Step 0** | `1.9717` | `1.7514` | — | — |
| **Ep 1 结束（Step 100）** | `0.4560` | `0.4587` | `87.50%` | `87.50%` |
| **Ep 5 结束（Step 600）** | `0.0090` | `0.1600` | **`100.00%`** | **`87.50%`** |

- **GPU 加速比**：5 轮微调在 CPU 上需约 **16 分钟**，在 **RTX 4080 GPU** 上**不足 1 分钟**（提速 **15–20 倍**），且数值与 CPU 完全一致。
- **§6.8 新短信实战推理（`classify_review`）**：
  - `"You are a winner you have been specially selected to receive $1000 cash or a $2000 award."` → **`spam`**
  - `"Hey, just wanted to check if we're still on for dinner tonight? Let me know!"` → **`not spam`**

微调完成的分类器自动保存至 `data/review_classifier.pth`。

---

## 4. 编译与运行

```bash
./scripts/download-data.sh
./scripts/download-weights.sh small
./scripts/build.sh
./scripts/run.sh chapter06_finetuning
```

---

## 本章 C++ / LibTorch 避坑清单

1. **新增子模块必须重新 `.to(device)`**：哪怕 `base` 预训练模型早已在 GPU 上，构造 `GPTClassifier` 时新注册的 `out_head_` 默认诞生在 CPU 上！构造完成后必须再调用一次 `classifier->to(device)`。
2. **只把 `trainable_parameters()` 传给 `AdamW`**：`AdamW` 会为传入的每个参数维护一阶矩 $m$ 和二阶矩 $v$ 两个状态张量。显式过滤出 `requires_grad() == true` 的 20 个张量，可避免为冻结的 94% 主干参数白白分配双倍显存！
3. **取标量前同步到 CPU**：在 `calc_accuracy_loader` 和 `classify_review` 中，对结果执行 `.to(torch::kCPU)` 后再做打印或 `.item<int64_t>()` 比较，确保代码在 CPU / CUDA 下行为一致。
4. **全量微调对比**：`GPTClassifier` 提供了 `unfreeze_all()` 方法，你可以轻松将其打开，对比只微调最后一层与全量微调在速度和验证集准确率上的差异（并衔接第 9 章的 LoRA）。
