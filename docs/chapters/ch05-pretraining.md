# 第 5 章：在无标签数据上预训练 — 交叉熵损失、解码策略与加载 OpenAI 权重

> 对应代码工程：`chapters/chapter05_pretraining/`（可执行目标：`chapter05_pretraining`）

第 4 章结束时，我们的 1.24 亿参数 GPT-2 还只会吐出 `"Hello, I am Featureiman Byeswickattribute argue"` 这样的随机乱码。本章将赋予它真正的语言能力：我们先从数学与代码双视角打通**交叉熵损失与困惑度评估**，在短篇小说《The Verdict》上跑通完整的 **AdamW 预训练循环**，再深入 **Temperature 缩放与 Top-k 采样解码策略**，最后亲手编写 C++ **`safetensors` 二进制解析器**，将 OpenAI 官方预训练好的 GPT-2 权重（548 MB）严丝合缝地加载进我们的 C++ 模型！

---

## 本章目标与代码结构

```text
chapters/chapter05_pretraining/
├── CMakeLists.txt
├── include/
│   ├── dataloader.h       # ch2::GPTDataLoader（滑动窗口批次加载器）
│   ├── training.h         # ch5：交叉熵损失、训练/评估循环、Temperature + Top-k 生成
│   └── safetensors.h      # ch5::load_safetensors 接口
└── src/
    ├── safetensors.cpp    # 零 Python 依赖的 C++ safetensors 解析器（支持 F32 / F16）
    └── main.cpp           # 5.1 损失评估 -> 5.2 预训练 -> 5.3 解码 -> 5.4 保存加载 -> 5.5 OpenAI 权重
```

---

## 1. 如何定量评估生成质量：交叉熵与困惑度（§5.1）

把模型输出的 logits `[B, T, V]` 展平为 `[B*T, V]`、目标 token IDs 展平为 `[B*T]`，语言模型的训练目标就是最小化所有位置上的平均负对数似然（交叉熵损失）：

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \log P(y_i \mid x_{<i}), \qquad \text{Perplexity} = e^{\mathcal{L}}$$

**困惑度（Perplexity）** 有极强的直觉含义：你可以把它理解为模型在每一步预测下一个词时“在多少个等概率候选词之间犹豫”。

- 未经训练的随机模型（词表 $V = 50257$）：理想随机猜测损失应接近 $\ln(50257) \approx 10.8249$；
- 本章 §5.1.2 在 2 条 3-token 示例（`"every effort moves"` / `"I really like"`）上的实测：
  - `avg_log_probas = -10.7940` → **`Loss = 10.7940`** → **`Perplexity = 48,725.82`**（几乎等同于在 50,257 个词里瞎蒙！）；
- §5.1.3 在《The Verdict》（`20,479` 字符，`5,145` tokens，按 90/10 切分，`context_length = 256, batch_size = 2` → 训练集 9 batches、验证集 1 batch）上的初始实测：
  - `Training loss: 10.9876`，`Validation loss: 10.9811`（与经典教材小数点后 4 位完全一致）。

核心批次损失函数 `ch5::calc_loss_batch` 极其简洁：

```cpp
torch::Tensor calc_loss_batch(
    const torch::Tensor& input_batch,
    const torch::Tensor& target_batch,
    ch4::GPTModel& model) {
  auto logits = model->forward(input_batch);  // [B, T, V]
  return torch::nn::functional::cross_entropy(
      logits.flatten(0, 1),                   // [B*T, V]
      target_batch.to(logits.device()).flatten());  // [B*T]
}
```

---

## 2. 预训练循环与 GPU 加速效果（§5.2）

我们使用 `AdamW(lr = 4e-4, weight_decay = 0.1)`，在缩减版上下文配置（`context_length = 256`，其余与 GPT-2 Small 一致）上训练 **10 个 Epoch**，每 5 步评估一次训练/验证损失：

| 训练阶段 | Train Loss | Val Loss | 现象解读 |
| :--- | :---: | :---: | :--- |
| Ep 1 Step 0 | `9.712` | `10.020` | 第一步梯度更新即显著脱离随机区 |
| Ep 1 Step 5 | `7.879` | `8.233` | 快速学到英文常见高频词与标点分布 |
| Ep 2 Step 15 | `5.807` | `6.571` | 验证集损失逼近最低谷 |
| Ep 9 Step 85 | `0.648` | `6.292` | 训练集背诵文本，验证集开始停滞 |
| Ep 10 Step 85 | `0.460` | `6.469` | 典型的小语料过拟合（5,145 token 喂 1.63 亿参数） |

10 轮后模型对 `"Every effort moves you"` 的续写变成了流利的原著风格句子：
> `Every effort moves you?" "Yes--quite insensible to the irony. She wanted him vindicated--and by me!"`

::: tip CPU vs GPU 实测加速比
在相同 10 轮预训练下，24 线程 CPU 耗时约 **8 分钟**，而在 **RTX 4080 GPU** 上仅需 **10–15 秒**——获得约 **30 倍加速**！
:::

---

## 3. 解码策略：Temperature 缩放与 Top-k 采样（§5.3）

第 1 章和第 4 章的贪心解码（`argmax`）确定性太强，容易陷入重复循环。`ch5::generate()` 组合了两大经典控制旋钮：

1. **Top-k 截断**：只保留概率最高的前 $k$ 个候选 token，将其余 $V - k$ 个位置的 logits 全部置为 $-\infty$，彻底杜绝采样到毫无道理的长尾噪声词；
2. **Temperature 缩放**：用温度 $T > 0$ 缩放 logits 再做 Softmax 多项式采样：
   $$P_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
   - $T = 0.1$：概率急剧向最高分聚集（9 词测试中 `"forward"` 概率从 `0.5721` 飙升至 `0.9910`）；
   - $T = 1.0$：保持原始概率分布（1,000 次采样统计：`73 closer, 582 forward, 2 inches, 343 toward`）；
   - $T > 1.0$：分布更平缓，增加创意多样性。

`ch5::generate()` 的核心采样片段：

```cpp
// 1. Top-k 掩码过滤
if (top_k.has_value()) {
  auto k = std::min<int64_t>(top_k.value(), logits.size(-1));
  auto top_values = std::get<0>(torch::topk(logits, k));
  auto threshold  = top_values.narrow(1, k - 1, 1);  // 第 k 大元素
  logits = torch::where(
      logits < threshold,
      torch::full_like(logits, -std::numeric_limits<double>::infinity()),
      logits);
}
// 2. 温度采样 vs 贪心解码
torch::Tensor idx_next;
if (temperature > 0.0) {
  auto probs = torch::softmax(logits / temperature, -1);
  idx_next = torch::multinomial(probs, /*num_samples=*/1);
} else {
  idx_next = torch::argmax(logits, -1, /*keepdim=*/true);
}
// 3. EOS 早停（指令微调与对话必备）
if (eos_id.has_value() && idx_next.item<int64_t>() == eos_id.value()) {
  break;
}
```

---

## 4. 手写 C++ `safetensors` 解析器与加载 OpenAI 权重（§5.4 & §5.5）

在没有 Python `transformers` 库的纯 C++ 环境中，如何直接加载 HuggingFace / OpenAI 官方发布的 `gpt2-model.hf.safetensors`（548 MB）？

### 4.1 `safetensors` 二进制格式极简解剖

`safetensors` 的文件布局只有三段，极其干净：

```text
+-------------------+-----------------------------------+---------------------------+
| 8 字节 uint64 (LE) | header_len 字节 UTF-8 JSON 头部   | 原始连续张量二进制数据区   |
| header_len        | 每个张量的 dtype / shape / offsets | [data_start ... EOF]      |
+-------------------+-----------------------------------+---------------------------+
```

在 `src/safetensors.cpp` 的 `ch5::load_safetensors()` 中，我们仅用标准 C++ 文件流 + `nlohmann::json` 就完整解析了它：
1. 读取前 8 字节 little-endian `uint64_t header_len`；
2. 读取 `header_len` 字节并用 `nlohmann::json::parse()` 解析出所有张量元信息（跳过 `"__metadata__"`）；
3. 将剩余二进制数据读入缓冲区 `std::vector<char> data`；
4. 根据每个张量的 `dtype`（支持 `F32` 与 `F16`）、`shape` 和 `data_offsets = [a, b]`，调用 `torch::from_blob(data.data() + a, shape, options).clone()` 构造拥有独立内存的 LibTorch 张量！

### 4.2 OpenAI Conv1D 与 LibTorch `nn::Linear` 的权重对齐

把 HuggingFace GPT-2 的权重塞进我们的 `ch4::GPTModel` 时，有三个必须处理的关键映射：

```mermaid
flowchart LR
    HF["HF safetensors<br/>h.{i}.attn.c_attn.weight<br/>[768, 2304] (Conv1D: in × 3*out)"] --> Split["按 dim=1 均分 3 份<br/>Q / K / V 各 [768, 768]"]
    Split --> Trans[".t().contiguous()<br/>转置为 [out, in]"]
    Trans --> Copy["NoGradGuard 下 copy_<br/>写入 W_query / W_key / W_value"]
```

1. **拆分 `c_attn`**：OpenAI 把 Q、K、V 拼成一个 `[768, 2304]` 矩阵，需沿 `dim = 1` 切分 3 份分别加载到 `W_query`、`W_key`、`W_value`（`c_attn.bias` 同理切分）；
2. **转置线性层权重**：OpenAI 的 `Conv1D` 按 `[in, out]` 存储，而 LibTorch `nn::Linear` 按 `[out, in]` 存储，因此 `c_attn.w`、`c_proj.w`、`mlp.c_fc.w`、`mlp.c_proj.w` **必须全部 `.t().contiguous()` 转置**；
3. **权重绑定（Weight Tying）**：将 `wte.weight` 同时赋值给 `tok_emb->weight` 和 `out_head->weight`。

加载完成（配置改为 `context_length = 1024, qkv_bias = true`）后，使用 `top_k = 50, temperature = 1.5, seed = 123` 生成 25 个 token，CPU 上得到与教材**逐词一致**的流利英文输出：

```text
Every effort moves you toward finding an ideal new way to practice something!
What makes us want to be on top of that?
```

---

## 5. 编译与运行

```bash
./scripts/download-data.sh
./scripts/download-weights.sh small   # 下载并校验 548 MB GPT-2 Small 权重
./scripts/build.sh

# 完整运行（默认 10 轮预训练 + 解码演示 + 保存/加载 622.7 MB model.pth + OpenAI 权重推理）
./scripts/run.sh chapter05_pretraining

# 若只想快速跳过 10 轮预训练直接测试 OpenAI 权重加载（epochs=0）
./scripts/run.sh chapter05_pretraining data 0 data/gpt2-model.hf.safetensors
```

---

## 本章 C++ / LibTorch 避坑清单

1. **截断的 `.safetensors` 会引发 `SIGSEGV`**：`load_safetensors()` 按头部 `data_offsets` 直接做指针偏移 `data.data() + a`。若权重下载中途断开导致文件截断，会直接越界读内存崩溃！务必通过 `./scripts/download-weights.sh`（内置 `verify_safetensors` 完整性校验）下载。
2. **给叶子参数赋值必须在 `torch::NoGradGuard` 内执行**：对 `requires_grad=true` 的模型权重直接调 `left.copy_(right)` 会触发 LibTorch 运行时异常（`"a leaf Variable that requires grad is being used in an in-place operation"`）。
3. **C++ 与 Python 的 DataLoader 洗牌 RNG 不同**：C++ `GPTDataLoader` 使用 `std::mt19937`，而 PyTorch 使用内部 RNG，因此多轮训练中 batch 顺序略有差异，训练损失曲线会出现极轻微数值偏移（属正常现象）。
4. **模型与优化器检查点差异**：`torch::save(model, "model.pth")` 仅保存模型参数（FP32 约 `622.74 MB`）；如需断点续训保存 AdamW 动量状态，需额外单独序列化优化器。
