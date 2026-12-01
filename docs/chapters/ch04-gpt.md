# 第 4 章：从头实现 GPT 模型 — 残差流视角与 1.24 亿参数架构剖析

> 配套工程：`chapters/chapter04_gpt/`（可执行目标：`chapter04_gpt`）

很多教程把 Transformer 画成一堆令人眼花缭乱的方框连线，但如果你换一个更高维的工程视角——**残差流（Residual Stream）**——整座 12 层、1.24 亿参数的 GPT-2 大厦会瞬间变得极其通透：

把序列中每个 Token 的 768 维向量想象成一条贯穿全网的**主干传送带**。每一层 `TransformerBlock` 只是沿着传送带顺次工作的两个工位：
- **工位 1（Multi-Head Attention）**：跨 Token **横向通信**——从历史位置检索相关上下文，把增量信息写回传送带；
- **工位 2（Feed-Forward Network）**：单 Token **纵向思考**——把当前位置吸收到的所有信息升维到 3072 维做非线性检索与推理，再写回传送带。

本章将逐一拆解支撑这条残差流稳定运转的四大核心部件（**LayerNorm、GELU、FFN、Pre-LN 残差连接**），精确核算 GPT-2 全家族的每一颗参数，解决一个极具隐蔽性的 **C++ 参数求值顺序大坑**，最终跑通自回归文本生成循环 `generate_text_simple`。

---

## 本章代码地图

```text
chapters/chapter04_gpt/
├── CMakeLists.txt       # 复用 ch2 BPE 分词与 ch3 MultiHeadAttention
├── include/gpt.h        # ch4 命名空间：GPTConfig, LayerNorm, GELU, FeedForward,
│                        #   TransformerBlock, GPTModel, generate_text_simple
└── src/main.cpp         # 4.1 骨架 -> 4.2 LayerNorm -> 4.3 GELU/FFN -> 4.4 残差梯度
                         #   -> 4.5 Block -> 4.6 124M GPTModel -> 4.7 自回归生成
```

---

## 1. 残差流与 Pre-LayerNorm：为什么深层网络不再梯度消失？

### 1.1 残差连接的微积分本质

在 2015 年 ResNet 之前，把神经网络堆到几十层几乎无法训练。假设有 $L$ 层无残差网络 $x_{l+1} = F_l(x_l)$，反向传播时梯度需要连乘 $L$ 个雅可比矩阵：

$$\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L} \prod_{l=0}^{L-1} \frac{\partial F_l}{\partial x_l}$$

只要每层的雅可比特征值略小于 1（比如 `0.5`），连乘 12 次后梯度就萎缩为 $0.5^{12} \approx 0.00024$——浅层参数彻底停止更新！

加入残差捷径 $x_{l+1} = x_l + F_l(x_l)$ 后，求导结果多出了一个恒等项 $\mathbf{I}$：

$$\frac{\partial x_{l+1}}{\partial x_l} = \mathbf{I} + \frac{\partial F_l}{\partial x_l} \implies \frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L} \left(\mathbf{I} + \text{高阶交叉项}\right)$$

**即使子网络梯度 $\frac{\partial F_l}{\partial x_l}$ 很小，顶层损失的梯度依然能沿着恒等项 $\mathbf{I}$ 无损直达最底层的词嵌入！**

本章 `ExampleDeepNeuralNetwork`（§4.4，5 层全连接 + GELU）的实测梯度幅值极其震撼：

| 网络层 | 无残差连接（梯度指数坍缩） | 启用残差连接（梯度畅通无阻） |
| :--- | :---: | :---: |
| `layers.0.0.weight`（最浅层） | `0.000202` | **`0.221698`**（放大 **~1100×**） |
| `layers.1.0.weight` | `0.000120` | `0.206941` |
| `layers.2.0.weight` | `0.000715` | `0.328970` |
| `layers.3.0.weight` | `0.001399` | `0.266573` |
| `layers.4.0.weight`（最深层） | `0.005050` | `1.325850` |

### 1.2 关键架构细节：Pre-LN vs Post-LN

原始 2017 年 Transformer 论文把 LayerNorm 放在残差相加**之后**（Post-LN：$x_{l+1} = \text{LN}(x_l + F(x_l))$），这相当于在梯度高速公路上修了一道道收费站，训练极不稳定、非常依赖精细的 Warmup。

GPT-2 做了一个影响深远的改动——**Pre-LayerNorm**：把 LayerNorm 移入残差分支内部，并在全部 12 层结束后补一层 `final_norm`：

$$h = x + \text{Dropout}(\text{MHA}(\text{LN}_1(x))), \qquad y = h + \text{Dropout}(\text{FFN}(\text{LN}_2(h)))$$

这样一来，主干残差流从第 0 层到第 12 层之间**没有任何非线性或归一化阻断**，成为一条彻底畅通的梯度高速公路！

```mermaid
flowchart TD
    In["输入 Token IDs: (B, T)"] --> Emb["tok_emb (50257×768) + pos_emb (1024×768)"]
    Emb --> DropE["drop_emb (p=0.1)"]
    DropE --> Stream1(("主干残差流 x"))
    subgraph Block["TransformerBlock × 12（Pre-LN 架构）"]
        Stream1 --> LN1["norm1 (LayerNorm)"]
        LN1 --> MHA["ch3::MultiHeadAttention<br/>(跨 Token 横向通信)"]
        MHA --> D1["drop_shortcut"]
        D1 --> Add1(("+ 写回残差流"))
        Stream1 -->|"恒等梯度高速通道"| Add1
        Add1 --> LN2["norm2 (LayerNorm)"]
        LN2 --> FFN["FeedForward (768 → 3072 → 768)<br/>(单 Token 纵向特征提炼)"]
        FFN --> D2["drop_shortcut"]
        D2 --> Add2(("+ 写回残差流"))
        Add1 -->|"恒等梯度高速通道"| Add2
    end
    Add2 --> FNorm["final_norm (LayerNorm)"]
    FNorm --> Head["out_head: Linear(768 → 50257, bias=false)"]
    Head --> Logits["输出 Logits: (B, T, 50257)"]
```

---

## 2. 拆解三大基础算子：LayerNorm、GELU 与 FeedForward

### 2.1 为什么 NLP 用 LayerNorm 而不用 BatchNorm？

计算机视觉钟爱 BatchNorm（跨一个 Batch 内的所有图片计算每个通道的均值方差），但把它搬进大语言模型会遭遇两重水土不服：
1. **变长序列与 Padding 污染**：同一个 Batch 里句子长短不一，跨样本在时间步 $t$ 上统计均值方差会被大量 padding 扭曲，且推理时单条输入无法实时统计；
2. **微批次极限**：大模型训练单卡 `batch_size` 往往小到 `1` 或 `2`（如第 12 章的 `BATCH = 1`），BatchNorm 统计量彻底失真。

**LayerNorm** 彻底抛弃跨样本依赖，只对**单个 Token 自己的 $d$ 维特征向量**（最后一维 `dim = -1`）做标准化，再施加可学习的仿射恢复参数 $\gamma$（`scale_`）与 $\beta$（`shift_`）：

$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \qquad \mu = \frac{1}{d}\sum_{i=1}^d x_i, \quad \sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2$$

> **方差细节（`unbiased = false`）**：注意 $\sigma^2$ 分母除以 $d$（有偏方差）而非 $d-1$（Bessel 校正无偏方差），这是为了与 TensorFlow / OpenAI 官方 GPT-2 严格对齐。在 LibTorch 中写法为 `x.var({-1}, /*unbiased=*/false, /*keepdim=*/true)`（注意参数顺序：`{dims}, unbiased, keepdim`）。

### 2.2 GELU：平滑概率门控，告别“死亡 ReLU”

ReLU（$\max(0, x)$）在负半轴梯度恒为 0，一旦某个神经元的偏置被更新成较大负数，它就可能永远失活（Dying ReLU）。

GPT-2 采用 **GELU（Gaussian Error Linear Unit）**——直觉上，它把输入 $x$ 乘以标准正态分布累积函数 $\Phi(x) = P(Z \le x)$：数值越正越接近原样放行，数值越负越平滑衰减，在 $x \approx -0.17$ 处还保留微小负响应与非零梯度！GPT-2 使用其高效 $\tanh$ 近似公式：

$$\text{GELU}(x) \approx 0.5 x \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)$$

### 2.3 FeedForward：占 2/3 参数量的“键值知识记忆库”

`FeedForward` 对每个 Token 独立施加一个 **“先扩 4 倍再缩回原维”** 的两层 MLP（`768 → 3072 → 768`）：

$$\text{FFN}(x) = \text{GELU}(x W_1 + b_1) W_2 + b_2$$

机械可解释性研究（Geva et al., 2021 *Transformer Feed-Forward Layers Are Key-Value Memories*）揭示了一个精彩洞见：如果把 $W_1$ 的 3072 列看作 3072 个“知识触发键（Keys）”，把 $W_2$ 的 3072 行看作对应的“知识内容值（Values）”，**FFN 本质上就是存储世界事实知识的巨大联想记忆库**！这也解释了为什么在每个 TransformerBlock 里，FFN 的参数量恰好是注意力层的 **2 倍**。

::: danger 必踩大坑：C++ 函数实参求值顺序导致权重彻底错位！
在 C++ 中编写 `FeedForward` 时，千万不要像 Python 一样把三层写进同一个 `Sequential(...)` 构造表达式里：
```cpp
// ❌ 危险！C++ 标准未规定函数实参求值顺序！
// GCC 默认从右向左求值，会先构造第二个 Linear(3072->768) 再构造第一个 Linear(768->3072)，
// 导致 CPU 随机数流消耗顺序与 Python 完全相反，全网 logits 彻底偏离！
layers_ = register_module("layers", torch::nn::Sequential(
    torch::nn::Linear(emb_dim, 4 * emb_dim),
    GELU(),
    torch::nn::Linear(4 * emb_dim, emb_dim)));
```
**正确写法**：先构造空 `Sequential`，再分语句逐层 `push_back`（分号构成顺序点，严格保证从上到下初始化）：
```cpp
// ✅ 严格确定性顺序，与 Python PyTorch 逐位一致
layers_ = register_module("layers", torch::nn::Sequential());
layers_->push_back(torch::nn::Linear(cfg.emb_dim, 4 * cfg.emb_dim));
layers_->push_back(GELU());
layers_->push_back(torch::nn::Linear(4 * cfg.emb_dim, cfg.emb_dim));
```
:::

---

## 3. 精确核算 GPT-2 的参数量、权重绑定与家族规模

为什么 GPT-2 Small 叫 **124M（1.24 亿）**，但我们在代码里统计 `model->parameters()` 总元素个数却是 **163,009,536（1.63 亿）**？

答案是 **权重绑定（Weight Tying）**：词嵌入 `tok_emb`（形状 `[50257, 768]`，将 Token ID 映射到语义空间）与输出头 `out_head`（形状 `[50257, 768]`，将语义向量投影回词表 logits）互为逆映射，在几何上共享同一套词向量坐标系。OpenAI 在 GPT-2 中让两者共享同一份权重矩阵，直接省下了 **3,860 万** 参数（23.7% 的总参数量）！

完整参数账单（`vocab=50257, ctx=1024, emb=768, heads=12, layers=12, qkv_bias=false`）：

| 模块 | 计算公式 | 参数量 | 占比（未绑定） |
| :--- | :--- | ---: | :---: |
| `tok_emb` | $50257 \times 768$ | `38,597,376` | 23.7% |
| `pos_emb` | $1024 \times 768$ | `786,432` | 0.5% |
| 单层 `MultiHeadAttention` | $3 \times 768^2 + (768^2 + 768)$ | `2,360,064` | — |
| 单层 `FeedForward` | $(768 \times 3072 + 3072) + (3072 \times 768 + 768)$ | `4,722,432` | — |
| 单层 `norm1 + norm2` | $4 \times 768$ | `3,072` | — |
| **12 层 `TransformerBlock` 合计** | $12 \times 7{,}085{,}568$ | **`85,026,816`** | **52.2%** |
| `final_norm` | $2 \times 768$ | `1,536` | <0.01% |
| `out_head`（无 bias） | $768 \times 50257$ | `38,597,376` | 23.7% |
| **未绑定总计（Untied）** | FP32 占 `621.832 MB` | **`163,009,536`** | 100% |
| **权重绑定后（Weight Tying）** | 减去共享的 `out_head` | **`124,412,160`** | **124M** |

拓展到 GPT-2 全家族（练习 4.2）：

| 型号 | `emb_dim` | `n_layers` | `n_heads` | 未绑定参数量 | 权重绑定参数量 |
| :--- | :---: | :---: | :---: | ---: | ---: |
| **GPT-2 Small** | 768 | 12 | 12 | 163,009,536 | **124M** |
| **GPT-2 Medium** | 1024 | 24 | 16 | 406,212,608 | **355M** |
| **GPT-2 Large** | 1280 | 36 | 20 | 838,220,800 | **774M** |
| **GPT-2 XL** | 1600 | 48 | 25 | 1,637,792,000 | **1.56B** |

### 为下游任务预留的优雅接口：`forward_hidden()`

在 `ch4::GPTModelImpl` 中，我们把前向传播拆成两段：
- `forward_hidden(in_idx)` → `[B, T, emb_dim]`：计算到 `final_norm` 之后的语义表征；
- `forward(in_idx)` → `[B, T, vocab_size]`：仅在 `forward_hidden` 之上套一层 `out_head`。

这个干净的分层设计将在第 6 章分类微调（`GPTClassifier`）中大放异彩——无需复制 1.24 亿权重，直接挂接新的二分类头即可！

---

## 4. 自回归文本生成循环（`generate_text_simple`）

预测整段话是一个“一步一吐”的循环过程：每次只取最后位置的输出 logits `[B, V]` 选出 1 个新 Token，拼回输入尾部，循环 `max_new_tokens` 次：

```cpp
torch::Tensor generate_text_simple(
    GPTModel& model, torch::Tensor idx,
    int64_t max_new_tokens, int64_t context_size) {
  using torch::indexing::Slice;
  using torch::indexing::None;

  for (int64_t i = 0; i < max_new_tokens; ++i) {
    // 1. 截断超长历史，保留最近 context_size 个 token（防止 pos_emb 越界！）
    auto idx_cond = idx.index({Slice(), Slice(-context_size, None)});
    // 2. 无梯度前向传播 -> [B, T', V]
    torch::Tensor logits;
    {
      torch::NoGradGuard no_grad;
      logits = model->forward(idx_cond);
    }
    // 3. 仅取最后一个时间步的 logits -> [B, V]
    logits = logits.index({Slice(), -1, Slice()});
    // 4. 贪心解码取最大概率 Token ID -> [B, 1]
    auto idx_next = torch::argmax(torch::softmax(logits, -1), -1, /*keepdim=*/true);
    // 5. 追加到序列尾部 -> [B, T+1]
    idx = torch::cat({idx, idx_next}, /*dim=*/1);
  }
  return idx;
}
```

::: tip 推理前为什么必须调用 `model->eval()`？
GPT-2 网络中有 **3 处 Dropout**（`drop_emb`、`drop_shortcut`、注意力内部 `dropout_`）。训练时随机丢弃激活能防止过拟合；推理时若忘记 `model->eval()`，神经元会被随机清零，导致模型输出既不稳定又质量暴跌。
:::

---

## 5. 编译与运行

```bash
./scripts/build.sh
./scripts/run.sh chapter04_gpt
```

核对关键输出（CPU 与禁用 TF32 的 CUDA 严格对齐）：
- `GPTModel`（seed 123）对 `[[6109, 3626, 6100, 345], [6109, 1110, 6622, 257]]` 的前向输出：
  - `out[0][0][:3] = [0.3613, 0.4222, -0.0711]`
  - `out[1][3][:3] = [-0.1565, 0.3926, 0.3288]`
- 未训练模型对 `"Hello, I am"` 生成 6 个 token：
  - `encoded: [15496, 11, 314, 716]`
  - `Decoded: "Hello, I am Featureiman Byeswickattribute argue"`

这串看似荒诞的乱码，标志着第一部分全部架构工程大功告成——从字符串切词到 1.24 亿参数的 12 层 Transformer 前向推理链路已 100% 畅通！

下一章，我们将迈入**第二部分：预训练与微调实战**——用交叉熵损失训练这台庞然大物，再亲手写一个 C++ `safetensors` 解析器，把 OpenAI 官方预训练的 548 MB 权重注入我们的模型，听它说出第一句流利的英文！
