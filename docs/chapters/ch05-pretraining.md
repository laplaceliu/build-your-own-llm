# 第 5 章：在无标签数据上预训练 — 信息论损失、采样解码与手写 `safetensors` 权重加载

> 配套工程：`chapters/chapter05_pretraining/`（可执行目标：`chapter05_pretraining`）

第 4 章结束时，我们已经组装好了 1.24 亿参数的 GPT-2 骨架，但它目前只是一台随机初始化的“空壳机器”。这一章我们要解决四个核心问题，让它真正开口说人话：

1. **如何从信息论角度理解交叉熵损失与困惑度（Perplexity）？** 为什么随机初始化的 GPT-2 初始损失必然落在 `10.82` 左右？
2. **为什么现代 LLM 预训练都用 `AdamW` 而不是传统带 L2 正则的 `Adam`？**
3. **温度缩放（Temperature）与 Top-k 采样如何精确重塑概率分布，在“复读死板”与“胡言乱语”之间取得平衡？**
4. **如何在零 Python 依赖的纯 C++ 环境中手写 `safetensors` 解析器，并将 OpenAI `Conv1D` 权重严丝合缝地对齐加载到 LibTorch `nn::Linear`？**

---

## 本章代码地图

```text
chapters/chapter05_pretraining/
├── CMakeLists.txt
├── include/
│   ├── dataloader.h       # ch2::GPTDataLoader（滑动窗口批次加载）
│   ├── training.h         # ch5：交叉熵评估、训练循环、Temperature + Top-k 采样生成
│   └── safetensors.h      # ch5::load_safetensors 声明
└── src/
    ├── safetensors.cpp    # 零 Python 依赖的 C++ safetensors 解析器（支持 F32 / F16）
    └── main.cpp           # 损失验算 -> 预训练循环 -> 解码策略 -> 模型保存 -> OpenAI 权重加载
```

---

## 1. 信息论视角：交叉熵、负对数似然与困惑度

对于批次输入 `inputs [B, T]` 与右移一位的目标 `targets [B, T]`，模型在每个时间步给出词表上全部 $V = 50{,}257$ 个候选词的概率分布 $P_\theta(\cdot \mid x_{<t})$。我们的训练目标非常简单：**把真实目标词 $y_t$ 对应的预测概率尽可能推向 `1.0`**。

因为直接连乘上千个小于 1 的概率会迅速数值下溢为 `0.0`，我们取对数把连乘变成求和，再取负号把“最大化似然”变成“最小化损失”——这就是**平均负对数似然（等价于单热标签上的交叉熵损失）**：

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log P_\theta(y_i \mid x_{<i}), \qquad \text{Perplexity (PPL)} = e^{\mathcal{L}}$$

### 困惑度（Perplexity）的物理直觉

把损失套上指数 $e^{\mathcal{L}}$ 后，就得到了极具直觉解释力的**困惑度**：它等价于**“模型在每一步预测下一个词时，平均在多少个等概率候选词之间犹豫不决”**！

我们来做一个绝妙的合理性检验（Sanity Check）：
- 对一个刚刚随机初始化、对语言一无所知的 GPT-2，它在 50,257 个词上的预测接近均匀分布 $P(y_i) \approx \frac{1}{50{,}257}$；
- 因此初始损失**理论上必然逼近** $\ln(50{,}257) \approx \mathbf{10.8249}$，对应困惑度 $\approx \mathbf{50{,}257}$！
- 核对本章实测：
  - 2 条 3-token 教学样本：平均对数概率 `-10.7940` → **`Loss = 10.7940`** → **`Perplexity = 48,725.82`**；
  - 《The Verdict》（5,145 tokens，按 90/10 切分，`context_length = 256, batch_size = 2` → 9 个训练 batch + 1 个验证 batch）：初始 `Train loss = 10.9876`，`Val loss = 10.9811`。

> **实用调试技巧**：以后无论你从零训练什么词表大小的语言模型，第一步先看初始 Loss 是否接近 $\ln(|V|)$！如果差得很远（比如突然是 `25.0` 或 `2.0`），几乎可以断定你的权重初始化尺度或数据标签偏移出了 Bug。

在 LibTorch 中，`cross_entropy` 内部融合了数值稳定的 **LogSumExp 技巧**（先减去每行最大值 $\max(z)$ 防止 $e^{z}$ 浮点溢出），无需手动先算 `softmax` 再取 `log`：

```cpp
torch::Tensor calc_loss_batch(
    const torch::Tensor& input_batch,
    const torch::Tensor& target_batch,
    ch4::GPTModel& model) {
  auto logits = model->forward(input_batch);        // [B, T, V]
  return torch::nn::functional::cross_entropy(
      logits.flatten(0, 1),                         // [B*T, V]
      target_batch.to(logits.device()).flatten());  // [B*T]
}
```

---

## 2. 为什么预训练标配 `AdamW`？（解耦权重衰减的数学本质）

在经典 SGD 中，在损失函数里加 L2 正则项 $\frac{\lambda}{2}\|\theta\|^2$ 与在更新步直接按比例缩小权重 $\theta \leftarrow (1 - \eta\lambda)\theta$ 是完全等价的。

**但在自适应学习率优化器 Adam 中，两者彻底分道扬镳了！**
- **Adam + L2 正则**：把正则梯度 $\lambda\theta$ 混进原始梯度 $g_t$ 里，随后会被二阶矩估计 $\sqrt{\hat{v}_t}$ 除掉——结果历史梯度越大的权重，反而受到的权重衰减越弱，正则化效果大打折扣！
- **AdamW（Loshchilov & Hutter, 2019）**：把权重衰减从自适应梯度缩放中**彻底解耦**出来，独立作用于参数本身：

$$\theta_{t} = \theta_{t-1} - \eta \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} + \lambda \theta_{t-1}\right)$$

这样无论每个参数的梯度方差多大，都能受到均匀、可预测的权重衰减约束，显著提升大模型泛化能力。

### 《The Verdict》10 轮预训练实测与过拟合剖析

使用 `AdamW(lr = 4e-4, weight_decay = 0.1)` 在 5,145 tokens 上训练 10 个 Epoch：

| 训练阶段 | Train Loss | Val Loss | 现象诊断 |
| :--- | :---: | :---: | :--- |
| Ep 1 Step 0 | `9.712` | `10.020` | 迅速脱离随机猜测区 |
| Ep 1 Step 5 | `7.879` | `8.233` | 掌握高频英文功能词与标点规律 |
| Ep 2 Step 15 | `5.807` | `6.571` | 验证集损失达到全周期最低点 |
| Ep 9 Step 85 | `0.648` | `6.292` | 训练集背诵文本，验证集不再下降 |
| Ep 10 Step 85 | `0.460` | `6.469` | **典型小语料过拟合**（用 1.63 亿参数去记 5,145 个词！） |

- **GPU 算力红利**：同样 10 轮预训练，24 线程 CPU 耗时约 **8 分钟**，而在 **RTX 4080 GPU** 上仅需 **10–15 秒**（加速 **~30 倍**）；
- 10 轮后模型已能流利续写原著风格的英文句段，但也清晰暴露出：**要让 1.24 亿参数具备通用语言智能，至少需要数十亿 Token 级别的预训练语料**（GPT-2 实际训练于 40 GB WebText 语料）。

---

## 3. 解码策略精讲：Temperature 与 Top-k 采样

回忆第 1 章的贪心解码坍缩：每步硬选 `argmax` 虽然最“安全”，却单调刻板、极易死循环。而直接按原始 Softmax 分布做 `multinomial` 采样，又可能因为 50,257 个词的长尾概率之和不可忽略，偶尔抽中一个完全离谱的生僻词，导致整句逻辑瞬间跑偏！

**Top-k 截断 + Temperature 缩放**的组合拳，正是工业界最经典的平衡方案：

1. **第一步（Top-k 剪枝）**：先找出当前时间步 logits 最大的前 $k$ 个候选词，把其余 $50{,}257 - k$ 个长尾词的 logits 全部置为 $-\infty$（Softmax 后概率严格归零），从源头封死离谱词；
2. **第二步（Temperature 控温）**：在剩下的 $k$ 个优质候选词上，计算 $P_i = \text{softmax}(z_i / T)$ 并执行多项式采样：
   - **$T < 1.0$**（低温锐化）：放大高分词优势，输出更稳健准确（适合代码、问答）；
   - **$T = 1.0$**：忠实保留模型原始分布；
   - **$T > 1.0$**（高温平坦）：抬升次优词的出场机会，提升创意与多样性（适合故事续写）。

### 9 词微缩实验直观对比（`logits = [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]`）

- 最高 3 个词分别是 `forward (6.75)`、`toward (6.28)`、`closer (4.51)`；
- **$T = 0.1$**：`forward` 概率飙升至 **`99.10%`**（几乎退化为贪心）；
- **$T = 1.0$**：`forward = 57.21%`，`toward = 35.77%`，`closer = 6.09%`（1,000 次采样实测：`582 forward / 343 toward / 73 closer / 2 inches`）；
- **加 `top_k = 3` 过滤后**：其余 6 个低分词概率严格清零，概率集中在 `[0.5775, 0.3610, 0.0615]`！

> **延伸：Top-k 与 Top-p（Nucleus Sampling）的区别**
> `top_k` 固定候选池个数 $k$，面对“概率极度集中（如 `The capital of France is ___`）”时可能仍放进 $k-1$ 个无关词；而 **Top-p**（第 13 章 `gen_utils.h` 已实现）按累计概率阈值 $p$（如 `0.9`）动态决定候选池大小，自适应能力更强。

`ch5::generate()` 的核心代码实现：

```cpp
// 1. Top-k 截断：把低于第 k 大分数的 logits 全部屏蔽为 -inf
if (top_k.has_value()) {
  auto k = std::min<int64_t>(top_k.value(), logits.size(-1));
  auto top_values = std::get<0>(torch::topk(logits, k));
  auto threshold  = top_values.narrow(1, k - 1, 1);  // 第 k 大元素阈值
  logits = torch::where(
      logits < threshold,
      torch::full_like(logits, -std::numeric_limits<double>::infinity()),
      logits);
}
// 2. 温度缩放采样 vs 贪心解码
torch::Tensor idx_next;
if (temperature > 0.0) {
  auto probs = torch::softmax(logits / temperature, -1);
  idx_next = torch::multinomial(probs, /*num_samples=*/1);
} else {
  idx_next = torch::argmax(logits, -1, /*keepdim=*/true);
}
// 3. EOS 早停（遇到 <|endoftext|>=50256 提前结束生成）
if (eos_id.has_value() && idx_next.item<int64_t>() == eos_id.value()) {
  break;
}
```

---

## 4. 硬核工程：纯 C++ 手写 `safetensors` 解析器与 OpenAI 权重对齐

PyTorch 传统的 `.pt` / `.bin` 权重底层依赖 Python `pickle`，不仅在纯 C++ 里极难跨语言解析，还存在反序列化任意代码执行的安全隐患。HuggingFace 推出的 **`safetensors`** 格式用极简的二进制协议彻底解决了这个问题——我们在 C++ 里不到 80 行就能手写完整个解析器！

### 4.1 `safetensors` 二进制文件布局

```text
|<-- 8 字节 uint64 (小端序) -->|<-- header_len 字节 UTF-8 JSON -->|<-- 原始连续张量二进制数据 -->|
|         header_len           |  {"wte.weight": {"dtype":"F32",  |  [byte 0 ...... byte M-1]   |
|                              |   "shape":[50257,768],           |                             |
|                              |   "data_offsets":[a, b]}, ...}   |                             |
```

`src/safetensors.cpp` 的解析四步曲：
1. 读取前 8 字节小端 `uint64_t header_len`（校验 `0 < header_len <= 1 GiB`）；
2. 读取 `header_len` 字节交给 `nlohmann::json::parse()`；
3. 一次性将 `data_start = 8 + header_len` 到文件末尾的裸字节读入 `std::vector<char> data`；
4. 遍历 JSON 条目（跳过 `"__metadata__"`），根据 `dtype`（支持 `F32` 与 `F16`）、`shape` 与偏移区间 `[a, b]`，调用：
   ```cpp
   auto t = torch::from_blob(data.data() + a, shape, options).clone();
   ```
   回忆第 0 章的铁律：必须链式调用 **`.clone()`** 让 LibTorch 复制一份拥有独立所有权的 `Storage`，否则 `data` 局部变量销毁后所有张量立刻悬空！

::: danger 真实血泪坑：残缺下载的 `.safetensors` 会直接 `SIGSEGV`！
如果权重下载到 95% 时网络断了，文件头依然完整，但 `data` 缓冲区实际长度小于头部声明的最大 `data_offsets[1]`。C++ 执行 `data.data() + a` 访问越界内存，不会报优雅的“文件损坏”，而是直接触发 **`SIGSEGV` 段错误**！

因此仓库的 `./scripts/download-weights.sh` 专门内置了 `verify_safetensors()` 校验器：每次下载完自动核对 `actual_size >= 8 + header_len + max(data_offsets[1])`，残缺即删掉重下。
:::

### 4.2 将 OpenAI `Conv1D` 权重严丝合缝塞进 LibTorch `nn::Linear`

拿到 548 MB 的 `gpt2-model.hf.safetensors` 张量字典后，映射进我们的 `ch4::GPTModel` 必须跨过三道对齐关：

```mermaid
flowchart LR
    HF["HF 键名 h.{i}.attn.c_attn.weight<br/>形状 [768, 2304] (OpenAI Conv1D: in × 3*out)"] --> Split["沿 dim=1 均切 3 份<br/>Q / K / V 各 [768, 768]"]
    Split --> Trans[".t().contiguous()<br/>转置为 LibTorch Linear 布局 [out, in]"]
    Trans --> Assign["NoGradGuard 下 copy_<br/>写入 W_query / W_key / W_value"]
```

1. **合并 QKV 的拆分**：OpenAI 把 $W_q, W_k, W_v$ 横向拼接成单个 `[768, 2304]` 矩阵 `c_attn.weight`（偏置 `c_attn.bias` 为 `[2304]`），需要沿 `dim = 1` 均分成 3 份；
2. **Conv1D vs `nn::Linear` 转置**：OpenAI GPT-2 的线性层历史沿用 `Conv1D` 按 `[in, out]` 存储，而 LibTorch `nn::Linear` 按 `[out, in]` 存储，因此 `c_attn.w`、`c_proj.w`、`mlp.c_fc.w`、`mlp.c_proj.w` **全部必须 `.t().contiguous()` 转置**；
3. **权重绑定 + `NoGradGuard` 原地写入**：将 `wte.weight` 同时拷入 `tok_emb->weight` 与 `out_head->weight`，所有 `copy_` 操作全部包裹在 `torch::NoGradGuard` 内，防止触碰叶子节点原地修改异常。

加载完毕（`context_length = 1024, qkv_bias = true`），以 `top_k = 50, temperature = 1.5, seed = 123` 生成 25 个 token，CPU 上直接吐出流利、自然的英文（与经典教材逐词一致）：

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

# 完整运行（10 轮预训练 + 解码对比 + 保存 622.7 MB model.pth + 加载 OpenAI 权重生成）
./scripts/run.sh chapter05_pretraining

# 快速跳过 10 轮预训练，直接验证 OpenAI 权重加载与推理（epochs = 0）
./scripts/run.sh chapter05_pretraining data 0 data/gpt2-model.hf.safetensors
```

---

## 本章核心小结

- **信息论直觉**：交叉熵即平均负对数似然，困惑度 $\text{PPL} = e^{\mathcal{L}}$ 刻画有效分支因子；随机初始化模型的损失必然落在 $\ln(|V|) \approx 10.82$ 附近。
- **优化与解码**：`AdamW` 解耦权重衰减避免自适应方差扭曲正则强度；`Top-k + Temperature` 在截断长尾胡话的同时注入可控多样性。
- **跨生态加载**：通过 80 行 C++ `safetensors` 解析器 + `Conv1D` 转置对齐 + `NoGradGuard`，我们打通了 HuggingFace 开源预训练权重进入纯 C++ LibTorch 引擎的最后一公里！

手握真正“读过整个互联网”的预训练 GPT-2 底座，从下一章开始，我们将学习如何用极小代价把它精准雕琢成各种垂直领域专家——第一站：**垃圾短信分类微调**！
