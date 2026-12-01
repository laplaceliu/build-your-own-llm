# 第 6 章：分类微调 — 迁移学习、因果末位池化与局部解冻实战

> 配套工程：`chapters/chapter06_finetuning/`（可执行目标：`chapter06_finetuning`）

第 5 章我们成功唤醒了预训练 GPT-2 Small（1.24 亿参数）。现在面临一个极具现实价值的工程命题：**如何把一个只会“续写文本”的通用语言模型，低成本改造成高精度的文本分类器（SMS 垃圾短信识别：Spam vs Not Spam）？**

本章不仅带你跑通代码，更会把迁移学习背后的四个核心设计抉择讲深、讲透：

1. **为什么预训练语言模型能轻易做好分类？**（通用表征迁移与“全冻结 / 局部解冻 / 全量微调”的权衡）
2. **为什么原始数据集绝对不能直接拿来训？**（类别不平衡引发的“准确率悖论”）
3. **在因果自回归模型里，为什么偏偏选“最后一个 Token”的输出做分类，而不是第一个？**（含右侧 Padding 的微妙细节分析！）
4. **如何借助 `forward_hidden()` 实现零拷贝架构改造，并通过过滤可训练参数省下 94% 的优化器显存？**

---

## 本章代码地图

```text
chapters/chapter06_finetuning/
├── CMakeLists.txt           # 复用 ch2 BPE 与 ch5 safetensors 加载器
├── include/finetuning.h     # ch6：TSV/CSV 读写、均衡采样、SpamDataset、GPTClassifier、训练/评估
├── src/main.cpp             # 数据均衡 -> 构造分类器 -> 微调前基线 -> 5 轮 GPU 微调 -> 新短信推理
└── data -> ../../data       # SMSSpamCollection.tsv & gpt2-model.hf.safetensors
```

---

## 1. 数据工程第一课：破解“类别不平衡陷阱”

打开 UCI 的 `SMSSpamCollection.tsv`，原始共有 **5,574 条**真实短信：
- 正常短信（`ham`）：**4,827 条（86.6%）**
- 垃圾短信（`spam`）：**747 条（13.4%）**

如果你不看分布直接开训，模型只需学会一个偷懒策略——“把每条短信都无脑判成 `ham`”——就能在测试集上轻松拿到 **86.6% 的虚假准确率**，但对垃圾短信的召回率（Recall）却是 **0%**！这就是机器学习经典的**准确率悖论（Accuracy Paradox）**。

`include/finetuning.h` 通过三步数据工程把地基打牢：

1. **欠采样均衡（`create_balanced_dataset`）**：保留全部 747 条 `spam`，用固定种子 `std::mt19937(123)` 随机打乱 `ham` 后截取等量 747 条，构成 **1,494 条**严格 1:1 的均衡集（此时随机瞎猜的基线准确率精准锚定在 **50%**，模型学没学到东西一目了然）；
2. **70 / 10 / 20 分层切分（`random_split`）**：切为 `train = 1,045`、`val = 149`、`test = 300`，落地为标准转义的 CSV 文件便于复现与审计；
3. **等长右侧填充（`SpamDataset`）**：用 GPT-2 BPE 编码全部短信，以训练集最长序列 `max_length = 257` 为准，较短短信在末尾补齐 `pad_token_id = 50256`（`<|endoftext|>`），按 `batch_size = 8` 打包出 **130 个训练 batch / 19 个验证 batch / 38 个测试 batch**（每批 `inputs: [8, 257]`，`labels: [8]`）。

---

## 2. 架构改造深度剖析：因果模型为何独选“最后一个 Token”？

回忆 BERT 与 GPT 的本质架构差异：
- **BERT（双向编码器）** 可以看到左右两侧全部词，所以习惯在句首放一个 `[CLS]` token 汇总全句；
- **GPT（单向因果解码器）** 受上三角掩码约束——**第 0 个位置只能看到自己，第 1 个位置只能看到前 2 个词……全序列中，唯有最后一个位置 $t = T - 1$ 的注意力感受野覆盖了整条输入序列的所有 Token！**

```mermaid
flowchart LR
    In["输入短信 Token IDs<br/>[B, T] (右侧补 50256)"] --> Frozen["GPT-2 主干前 11 层<br/>🔒 冻结 (requires_grad=false)"]
    Frozen --> Unfrozen["第 12 层 Block + final_norm<br/>🔥 解冻微调"]
    Unfrozen -->|"forward_hidden()"| Hid["隐藏表征 [B, T, 768]"]
    Hid --> Head["🔥 新分类头 out_head<br/>Linear(768 → 2)"]
    Head --> Slice["仅取末位 logits[:, -1, :]<br/>[B, 2]"]
    Slice --> Loss["CrossEntropyLoss<br/>0=ham / 1=spam"]
```

::: info 深入细节：右侧补齐 `<|endoftext|>` 后，末位其实是 Padding，为何还能工作？
这是一个非常敏锐的好问题！既然短信短于 257 时，位置 `256` 填的是 `50256`，取 `logits[:, -1, :]` 岂不是在取一个填充符的输出？

之所以它依然能达到很高的分类精度，是因为在因果注意力下，位置 `256` 的查询向量依然通过注意力权重聚合了前面所有真实短信 Token（以及前面若干 `50256`）的 Value 信息；解冻后的第 12 层注意力学会了把 `50256` 当作一个“句尾总结槽位”去提取前置垃圾特征。

*进阶优化方向*：在更严谨的生产实现中，我们可以改为**取每条样本各自真实长度的最后一个有效 Token**（`logits[b, real_len[b] - 1, :]`）并引入 `attention_mask`，不仅彻底消除无效 Padding 的干扰，还能让短短信完全不受填充长度影响！
:::

---

## 3. 局部解冻的艺术：为什么只解冻最后 1 层 + `final_norm` + 分类头？

微调预训练模型时，通常有三种参数更新策略：

| 策略 | 可训练参数占比 | 优点 | 风险 / 缺点 |
| :--- | :---: | :--- | :--- |
| **线性探测（只训分类头）** | ~0.001% | 极快、几乎不过拟合 | 特征空间完全僵死，上限受限 |
| **局部解冻（末层 Block + `final_norm` + 头）** | **~5.7%**（20 个张量） | **兼顾精度、速度与显存**；保留底层通用语法知识，仅重塑顶层任务语义 | 表达力略低于极大规模数据下的全量微调 |
| **全量微调（全部 12 层）** | 100% | 理论上限最高 | 在仅 1,045 条小样本上极易过拟合，且 `AdamW` 需维护全量动量显存 |

### 利用 `forward_hidden()` 零拷贝包装与显存精打细算

第 4 章我们前瞻性地将 `GPTModel` 拆出了 `forward_hidden(x)`。现在 `ch6::GPTClassifierImpl` 直接以组合模式持有 `base_`（`shared_ptr` 零拷贝），先全局冻结再精准解冻顶层：

```cpp
class GPTClassifierImpl : public torch::nn::Module {
 public:
  GPTClassifierImpl(ch4::GPTModel base, int64_t emb_dim, int64_t num_classes)
      : base_(std::move(base)) {
    register_module("base", base_);
    out_head_ = register_module("out_head", torch::nn::Linear(emb_dim, num_classes));

    // 1. 先冻结全部 1.24 亿预训练主干参数
    for (auto& p : base_->named_parameters(/*recurse=*/true)) {
      p.value().set_requires_grad(false);
    }
    // 2. 仅解冻最后 1 个 TransformerBlock 与 final_norm（加上 out_head 共 20 个参数张量）
    auto n_blocks = base_->trf_blocks->size();
    auto& last_block = base_->trf_blocks->at<ch4::TransformerBlockImpl>(n_blocks - 1);
    for (auto& p : last_block.named_parameters(/*recurse=*/true)) {
      p.value().set_requires_grad(true);
    }
    for (auto& p : base_->final_norm->named_parameters(/*recurse=*/true)) {
      p.value().set_requires_grad(true);
    }
  }

  // 只把 requires_grad=true 的参数交给 AdamW，省下 94% 优化器动量显存！
  std::vector<torch::Tensor> trainable_parameters() {
    std::vector<torch::Tensor> out;
    for (auto& p : parameters(/*recurse=*/true)) {
      if (p.requires_grad()) out.push_back(p);
    }
    return out;
  }
  ...
};
```

> **显存经济学**：`AdamW` 为每个传入的参数额外维护一阶矩 $m$ 和二阶矩 $v$（共 2× 参数显存）。把 `classifier->trainable_parameters()` 而非 `classifier->parameters()` 传给 `AdamW`，瞬间砍掉了 **94% 的优化器状态显存**！

---

## 4. 实验验证：从 50% 盲猜到 100% / 87.5% 准确率

### 4.1 微调前数值精确对齐检验（`"Do you have time"`）

在 CPU 与禁用 TF32 的 GPU 上，对 `"Do you have time"`（`[5211, 345, 423, 640]`）运行分类器前向，输出 `[1, 4, 2]` 与参考实现逐位吻合：

```text
-1.5854   0.9904
-3.7235   7.4548
-2.2661   6.6049
-3.5983   3.9902   <-- 仅取末位行计算二分类 CrossEntropyLoss
```

### 4.2 5 轮微调演进曲线（`AdamW(lr = 5e-5, weight_decay = 0.1)`）

| 训练进度 | Train Loss | Val Loss | Train Acc | Val Acc |
| :--- | :---: | :---: | :---: | :---: |
| **微调前基线** | `2.1517` | `1.9094` | `48.75%` | `55.00%` |
| **Ep 1 Step 0** | `1.9717` | `1.7514` | — | — |
| **Ep 1 Step 100** | `0.4560` | `0.4587` | `87.50%` | `87.50%` |
| **Ep 5 Step 600** | `0.0090` | `0.1600` | **`100.00%`** | **`87.50%`** |

- **GPU 速度飞跃**：5 轮微调在 CPU 上需约 **16 分钟**，在 **RTX 4080 GPU** 上**不到 1 分钟**（加速 **15–20 倍**）；
- **新短信实战推理（`classify_review`）**：
  - `"You are a winner you have been specially selected to receive $1000 cash or a $2000 award."` → **`spam`**
  - `"Hey, just wanted to check if we're still on for dinner tonight? Let me know!"` → **`not spam`**

最终权重自动保存至 `data/review_classifier.pth`。

---

## 5. 编译与运行

```bash
./scripts/download-data.sh
./scripts/download-weights.sh small
./scripts/build.sh
./scripts/run.sh chapter06_finetuning
```

---

## 本章 C++ / LibTorch 工程避坑指南

1. **新挂接的子模块默认诞生在 CPU 上**：即使你已经提前把 `base` 搬上了 GPU，构造 `GPTClassifier` 时新创建的 `out_head_` 仍在 CPU！务必在构造完毕后再执行一次 `classifier->to(device)`。
2. **打印与标量比较先回 CPU**：在 `calc_accuracy_loader` 与 `classify_review` 中，对预测张量调用 `.to(torch::kCPU)` 后再做 `.item<int64_t>()` 判断或终端输出。
3. **自由实验扩展**：`GPTClassifier` 保留了 `unfreeze_all()` 方法，你可以解开它对比“局部 5.7% 解冻 vs 100% 全量微调”在耗时与验证准确率上的差异，并自然过渡到第 9 章更优雅的 **LoRA**。

分类微调只能输出离散类别标签，还远不是能自由对话的 AI 助手。下一章，我们将把底座升级至 **3.55 亿参数的 GPT-2 Medium**，解锁大语言模型最核心的魔法——**指令微调（Supervised Fine-Tuning, SFT）**！
