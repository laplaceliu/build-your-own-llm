# 第 4 章：从头实现 GPT 模型 — 1.24 亿参数架构与文本生成

> 对应代码工程：`chapters/chapter04_gpt/`（可执行目标：`chapter04_gpt`）

有了第 2 章的 BPE 分词与嵌入、第 3 章的向量化多头因果注意力，本章终于迎来了第一部分的高潮——**组装出一个完整、标准、拥有 1.24 亿参数（未绑定词表权重时 1.63 亿）的 GPT-2 模型**，并写出自回归文本生成循环 `generate_text_simple`。

---

## 本章目标与代码结构

```text
chapters/chapter04_gpt/
├── CMakeLists.txt       # 复用 ch2 bpe_tokenizer.cpp 与 ch3 attention.h
├── include/gpt.h        # ch4 命名空间：GPTConfig, LayerNorm, GELU, FeedForward,
│                        #   TransformerBlock, GPTModel, generate_text_simple 等
└── src/main.cpp         # 4.1 骨架 -> 4.2 LayerNorm -> 4.3 GELU/FFN -> 4.4 残差梯度
                         #   -> 4.5 Block -> 4.6 124M GPTModel -> 4.7 文本生成
```

---

## 1. GPT-2 整体架构全景

GPT-2 采用 **Decoder-only + Pre-LayerNorm** 架构。输入 token IDs 经过词嵌入与位置嵌入后，连续通过 $N$ 层完全同构的 `TransformerBlock`（GPT-2 Small 为 12 层），最后经 `final_norm` 与 `out_head` 投影回词表维度 `50257`：

```mermaid
flowchart TD
    In["输入 Token IDs<br/>[B, T] (kLong)"] --> Tok["tok_emb (50257 × 768)<br/>+ pos_emb (1024 × 768)"]
    Tok --> Drop["drop_emb (p=0.1)"]
    Drop --> BStart["TransformerBlock × 12"]
    subgraph Block["单个 TransformerBlock（Pre-LN + 残差连接）"]
        LN1["norm1 (LayerNorm)"] --> MHA["ch3::MultiHeadAttention<br/>12 heads × 64 dim"]
        MHA --> D1["drop_shortcut"]
        D1 --> Add1(("+ 残差相加"))
        Add1 --> LN2["norm2 (LayerNorm)"]
        LN2 --> FFN["FeedForward<br/>768 → 3072 → GELU → 768"]
        FFN --> D2["drop_shortcut"]
        D2 --> Add2(("+ 残差相加"))
    end
    BStart --> LN1
    Add2 --> FNorm["final_norm (LayerNorm)"]
    FNorm --> Head["out_head: Linear(768 → 50257, bias=false)"]
    Head --> Logits["输出 Logits<br/>[B, T, 50257]"]
```

配置结构 `ch4::GPTConfig` 默认即为 GPT-2 Small（124M）：

```cpp
struct GPTConfig {
  int64_t vocab_size     = 50257;
  int64_t context_length = 1024;
  int64_t emb_dim        = 768;
  int64_t n_heads        = 12;
  int64_t n_layers       = 12;
  double  drop_rate      = 0.1;
  bool    qkv_bias       = false;
};
```

---

## 2. 逐个攻克核心组件

### 2.1 层归一化（`LayerNorm`）

深层网络训练中，各层激活值分布容易剧烈漂移导致梯度消失或爆炸。`LayerNorm` 对**每个 token 自身的特征向量**（最后一维 `dim = -1`）做零均值、单位方差归一化，再施加可学习的缩放 $\gamma$（`scale_`）和平移 $\beta$（`shift_`）：

$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \qquad \varepsilon = 10^{-5}$$

```cpp
torch::Tensor LayerNormImpl::forward(const torch::Tensor& x) {
  auto mean = x.mean(-1, /*keepdim=*/true);
  // 关键：unbiased=false（除以 N 而非 N-1），严格对齐 TensorFlow / OpenAI GPT-2
  auto var  = x.var({-1}, /*unbiased=*/false, /*keepdim=*/true);
  auto norm_x = (x - mean) / torch::sqrt(var + eps_);
  return scale_ * norm_x + shift_;
}
```

### 2.2 GELU 激活函数与前馈网络（`FeedForward`）

GPT-2 放弃了在 0 处不可导且负半轴完全“死亡”的 ReLU，改用平滑的 **GELU（Gaussian Error Linear Unit）** 的 $\tanh$ 近似公式：

$$\text{GELU}(x) = 0.5 x \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)$$

前馈网络 `FeedForward` 采用 **先升维 4 倍、激活、再降回原维** 的瓶颈扩展结构（`768 → 3072 → 768`），给模型提供充裕的非线性特征变换空间。

::: danger C++ 重大坑点：函数参数求值顺序导致权重全错！
千万不要把 `FeedForward` 写成一行：
```cpp
// ❌ 错误！GCC 按从右到左求值函数参数，会先构造第二个 Linear 再构造第一个！
layers_ = register_module("layers", torch::nn::Sequential(
    torch::nn::Linear(emb_dim, 4 * emb_dim), GELU(), torch::nn::Linear(4 * emb_dim, emb_dim)));
```
在 C++ 中，函数实参的求值顺序是**未指定（Unspecified）**的。GCC 会从右往左求值，导致两个 `Linear` 层消耗 CPU 随机数的顺序与 Python 完全相反，整张网络的前向 logits 彻底偏离参考值！

**正确写法**：构造空 `Sequential` 后，逐行 `push_back`：
```cpp
// ✅ 正确：严格按从上到下的顺序构造并消耗随机数
layers_ = register_module("layers", torch::nn::Sequential());
layers_->push_back(torch::nn::Linear(cfg.emb_dim, 4 * cfg.emb_dim));
layers_->push_back(GELU());
layers_->push_back(torch::nn::Linear(4 * cfg.emb_dim, cfg.emb_dim));
```
:::

### 2.3 残差连接（Shortcut Connections）与梯度消失实验

在 `ExampleDeepNeuralNetwork`（5 层全连接网络 + GELU，§4.4）中，我们直观对比了有无残差连接 $y = x + F(x)$ 时各层权重的平均梯度幅值：

| 网络层 | 无残差连接（梯度逐层衰减） | 启用残差连接（梯度稳定畅通） |
| :--- | :---: | :---: |
| `layers.0.0.weight`（最浅层） | `0.000202` | `0.221698`（放大 ~1100×） |
| `layers.1.0.weight` | `0.000120` | `0.206941` |
| `layers.2.0.weight` | `0.000715` | `0.328970` |
| `layers.3.0.weight` | `0.001399` | `0.266573` |
| `layers.4.0.weight`（最深层） | `0.005050` | `1.325850` |

残差恒等路径为反向传播开辟了一条**梯度高速公路**，使 12 层甚至 96 层 Transformer 得以稳定训练。

### 2.4 `forward_hidden` 工程解耦设计

观察 `ch4::GPTModelImpl`，我们特意把前向传播拆成两个方法：

- `forward_hidden(in_idx)` → `[B, T, emb_dim]`：执行到 `final_norm` 后的隐藏表示；
- `forward(in_idx)` → `[B, T, vocab_size]`：调用 `out_head->forward(forward_hidden(in_idx))`。

这个小小的抽象在第 6 章分类微调（`GPTClassifier`）与第 9 章 LoRA 替换分类头时非常优雅——无需复制或魔改 `GPTModel`，直接复用 `forward_hidden()` 接上二分类头即可！

---

## 3. 精确核算 GPT-2 的参数量与显存开销

让我们把 GPT-2 Small（`vocab=50257, ctx=1024, emb=768, heads=12, layers=12, qkv_bias=false`）的每一颗参数算清楚：

| 模块 | 计算公式 | 参数量 |
| :--- | :--- | ---: |
| `tok_emb` | $50257 \times 768$ | `38,597,376` |
| `pos_emb` | $1024 \times 768$ | `786,432` |
| 单层 `MultiHeadAttention` | $3 \times 768^2 + (768^2 + 768)$ | `2,360,064` |
| 单层 `FeedForward` | $(768 \times 3072 + 3072) + (3072 \times 768 + 768)$ | `4,722,432` |
| 单层 `norm1 + norm2` | $4 \times 768$ | `3,072` |
| **12 层 `TransformerBlock` 合计** | $12 \times 7{,}085{,}568$ | **`85,026,816`** |
| `final_norm` | $2 \times 768$ | `1,536` |
| `out_head`（无 bias） | $768 \times 50257$ | `38,597,376` |
| **未绑定权重总计（Untied）** | — | **`163,009,536`**（FP32 占 **621.83 MB**） |
| **权重绑定后（Weight Tying）** | 减去 `out_head`（与 `tok_emb` 共享） | **`124,412,160`**（即 **124M**） |

> 有趣的工程洞察：在每一个 TransformerBlock 内部，**FFN 的参数量（472 万）恰好是 MultiHeadAttention（236 万）的 2 倍**！

GPT-2 家族全系列规格对比（练习 4.2）：

| 型号 | `emb_dim` | `n_layers` | `n_heads` | 未绑定参数量 | 权重绑定参数量 |
| :--- | :---: | :---: | :---: | ---: | ---: |
| **GPT-2 Small** | 768 | 12 | 12 | 163,009,536 | **124M** |
| **GPT-2 Medium** | 1024 | 24 | 16 | 406,212,608 | **355M** |
| **GPT-2 Large** | 1280 | 36 | 20 | 838,220,800 | **774M** |
| **GPT-2 XL** | 1600 | 48 | 25 | 1,637,792,000 | **1.56B** |

---

## 4. 自回归文本生成循环（`generate_text_simple`）

每次只生成 **1 个新 token**，追加到输入尾部，循环 `max_new_tokens` 次：

```cpp
torch::Tensor generate_text_simple(
    GPTModel& model, torch::Tensor idx,
    int64_t max_new_tokens, int64_t context_size) {
  using torch::indexing::Slice;
  using torch::indexing::None;

  for (int64_t i = 0; i < max_new_tokens; ++i) {
    // 1. 若超出上下文窗口，截断仅保留末尾 context_size 个 token
    auto idx_cond = idx.index({Slice(), Slice(-context_size, None)});
    // 2. 无梯度前向传播 -> [B, T', V]
    torch::Tensor logits;
    {
      torch::NoGradGuard no_grad;
      logits = model->forward(idx_cond);
    }
    // 3. 只取最后一个时间步的 logits -> [B, V]
    logits = logits.index({Slice(), -1, Slice()});
    // 4. Softmax -> 贪心取最大概率 token ID -> [B, 1]
    auto probas   = torch::softmax(logits, -1);
    auto idx_next = torch::argmax(probas, -1, /*keepdim=*/true);
    // 5. 拼接到序列末尾 -> [B, T+1]
    idx = torch::cat({idx, idx_next}, /*dim=*/1);
  }
  return idx;
}
```

---

## 5. 编译与运行

```bash
./scripts/build.sh
./scripts/run.sh chapter04_gpt
```

核心输出验证（CPU 与禁用 TF32 的 CUDA 逐位一致）：
- `GPTModel`（seed 123）对 `[[6109, 3626, 6100, 345], [6109, 1110, 6622, 257]]` 的前向输出：
  - `out[0][0][:3] = [0.3613, 0.4222, -0.0711]`
  - `out[1][3][:3] = [-0.1565, 0.3926, 0.3288]`
- 未训练模型对 `"Hello, I am"` 生成 6 个 token（`model->eval()`）：
  - `encoded: [15496, 11, 314, 716]`
  - `Output:  [15496, 11, 314, 716, 27018, 24086, 47843, 30961, 42348, 7267]`
  - `Decoded: "Hello, I am Featureiman Byeswickattribute argue"`

此时权重全是随机噪声，因此生成的是胡言乱语——这恰恰证明整条前向推理管道已完全畅通。下一章，我们将通过**无标签预训练与加载 OpenAI 官方权重**，赋予这具 1.24 亿参数的躯壳真正的语言灵魂！

---

## 本章 C++ / LibTorch 避坑清单

1. **永远用 `push_back` 构造多参数 `Sequential`**：彻底规避 GCC 实参从右到左求值打乱随机数序列的问题。
2. **`register_module` 名称不能包含 `.`**：需要按编号组织子模块列表时请使用 `torch::nn::ModuleList`，通过 `layers_->at<torch::nn::SequentialImpl>(i)` 访问，生成的参数名自动对齐 Python 的 `layers.0.0.weight`。
3. **`var` 参数顺序**：LibTorch 的 `x.var({-1}, /*unbiased=*/false, /*keepdim=*/true)` 要求显式给出维度列表 `{...}`，且 `unbiased=false` 与 `keepdim=true` 顺序不可颠倒。
4. **推理前务必调用 `model->eval()`**：关闭全网 3 处 Dropout（`drop_emb`、`drop_shortcut`、注意力内部 `dropout_`），否则每次推理结果都会随机抖动。
