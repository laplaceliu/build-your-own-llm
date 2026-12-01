# 第 3 章：编码注意力机制 — 自注意力、因果掩码与多头注意力

> 对应代码工程：`chapters/chapter03_attention/`（可执行目标：`chapter03_attention`）

自注意力（Self-Attention）是 Transformer 架构的心脏。它让序列中的每一个 Token 都能直接“看见”并动态加权聚合历史中任意位置的相关信息，彻底打破了 Bigram 的局部视野限制与 RNN 的长程依赖瓶颈。

本章按照“**先直觉、再可学习、再加因果掩码、最后向量化多头**”的四级阶梯，在 `chapters/chapter03_attention/include/attention.h` 中一步步写出生产级的 `ch3::MultiHeadAttention`——它将在第 4 章直接成为 GPT-2 的核心构件。

---

## 本章目标与代码结构

```text
chapters/chapter03_attention/
├── CMakeLists.txt
├── include/attention.h    # ch3 命名空间下 5 个渐进式注意力模块：
│                          #   SelfAttentionV1 -> SelfAttentionV2 -> CausalAttention
│                          #   -> MultiHeadAttentionWrapper -> MultiHeadAttention
└── src/main.cpp           # 3.3 ~ 3.6 全程数值验证（含 6×3 教学示例与 GPT-2 768 维检验）
```

四级演进路线：

```mermaid
flowchart LR
    S1["1. 简化自注意力<br/>无权重 Q=K=V=X"] --> S2["2. 可训练自注意力<br/>SelfAttentionV1 / V2<br/>引入 W_q, W_k, W_v"]
    S2 --> S3["3. 因果自注意力<br/>CausalAttention<br/>上三角 -inf 掩码 + Dropout"]
    S3 --> S4["4. 向量化多头注意力<br/>MultiHeadAttention<br/>4D 批量矩阵乘 + out_proj"]
```

---

## 1. 简化自注意力：没有权重时的核心思想

我们使用一个 6 个词、每个词 3 维嵌入的教学句 `"Your journey starts with one step."`（张量形状 `[6, 3]`）：

```text
inputs[0] ("Your")    = [0.43, 0.15, 0.89]
inputs[1] ("journey") = [0.55, 0.87, 0.66]   <-- 以它作为查询向量 query_2
inputs[2] ("starts")  = [0.57, 0.85, 0.64]
inputs[3] ("with")    = [0.22, 0.58, 0.33]
inputs[4] ("one")     = [0.77, 0.25, 0.10]
inputs[5] ("step")    = [0.05, 0.80, 0.55]
```

对于查询词 `inputs[1]`，计算上下文向量只需三步：

1. **点积打分**：计算 `query_2` 与每个词的内积，得到原始注意力分数：
   `attn_scores_2 = [0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865]`
2. **Softmax 归一化**：将分数转化为和为 1 的注意力权重：
   `attn_weights_2 = [0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581]`
3. **加权求和**：用权重对所有输入向量求加权和，得到融合全局上下文的新表征：
   `context_vec_2 = [0.4419, 0.6515, 0.5683]`

用矩阵形式一次算出全部 6 个词的上下文向量就是：`softmax(X @ X^T, dim=-1) @ X`。

---

## 2. 引入可训练的 Q / K / V 投影（`SelfAttentionV1` & `V2`）

简化自注意力没有任何可学习参数。为了让模型学会“**去查什么（Query）**、**以什么特征被查（Key）**、**传递什么语义信息（Value）**”，我们引入三组投影矩阵 $W_q, W_k, W_v \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$：

$$Q = X W_q, \quad K = X W_k, \quad V = X W_v$$

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

### 为什么要除以 $\sqrt{d_k}$？

假设 $q, k$ 的各分量均值为 0、方差为 1，则点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的方差为 $d_k$。当维度较大（如 GPT-2 的 $d_k = 64$ 或更大）时，点积绝对值会急剧膨胀，把 `softmax` 推入梯度接近 0 的饱和区。除以 $\sqrt{d_k}$ 可将点积方差重新拉回 1，稳定反向传播梯度。

### `SelfAttentionV1` vs `SelfAttentionV2` 的工程差异

| 维度 | `SelfAttentionV1` | `SelfAttentionV2` |
| :--- | :--- | :--- |
| 参数存储 | `register_parameter("W_query", torch::rand({d_in, d_out}))` | `register_module("W_query", torch::nn::Linear(LinearOptions(d_in, d_out).bias(qkv_bias)))` |
| 权重形状 | `(d_in, d_out)` | `(d_out, d_in)`（`nn::Linear` 内部转置存储） |
| 初始化方案 | 均匀分布 $U(0, 1)$ | Kaiming Uniform（更利于深层网络稳定训练） |

在 `main.cpp` 的练习 3.1 中，我们验证了把 `sa_v2->W_*->weight.t()` 赋值给 `sa_v1->W_*` 后，两者的输出矩阵逐位完全一致！

---

## 3. 因果掩码与 Dropout（`CausalAttention`）

GPT 是**自回归（Autoregressive）**生成模型：预测第 $t$ 个位置的下一个词时，绝不能偷看第 $t+1, t+2, \dots$ 个未来位置的信息，否则训练时就成了“开卷抄答案”，推理时彻底崩盘。

### 为什么用上三角 $-\infty$ 而不是 Softmax 后置零再归一化？

两种做法在数学上完全等价（`main.cpp` §3.5.1 验证了两者第 2 行同为 `[0.5517, 0.4483, 0, 0, 0, 0]`），但**在 Softmax 之前把严格上三角位置填入 $-\infty$** 只需一次归一化，且 $e^{-\infty} = 0$ 天然杜绝未来信息泄露：

$$\text{CausalAttention}(Q, K, V) = \text{Dropout}\!\left(\text{softmax}\!\left(\frac{Q K^\top + M}{\sqrt{d_k}}\right)\right) V, \quad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}$$

在 `ch3::CausalAttentionImpl` 中，我们用 `register_buffer` 预分配最大上下文长度的上三角矩阵：

```cpp
// 注册为 buffer：不更新梯度，但随 model->to(device) 自动迁移到 GPU
mask_ = register_buffer(
    "mask",
    torch::triu(torch::ones({context_length, context_length}), /*diagonal=*/1));
```

前向传播时，按当前实际序列长度 `num_tokens` 动态切片并掩码：

```cpp
auto mask_bool = mask_.to(torch::kBool)
                      .slice(0, 0, num_tokens)
                      .slice(1, 0, num_tokens);
attn_scores = attn_scores.masked_fill(
    mask_bool, -std::numeric_limits<double>::infinity());
```

---

## 4. 从串行拼接到向量化多头注意力（`MultiHeadAttention`）

单头注意力只能在一套子空间里关注一种依赖关系（比如主谓一致）。**多头注意力（Multi-Head Attention）** 将总维度 $d_{\text{out}}$ 均分为 $H$ 个头（每头维度 $d_h = d_{\text{out}} / H$），让不同头并行捕捉语法、指代、长距离语义等不同维度的关联。

`MultiHeadAttentionWrapper` 演示了直观但低效的串行循环（逐个调用 `CausalAttention` 再 `torch::cat`）；而生产级的 `ch3::MultiHeadAttention` 通过 **一次大矩阵投影 + 4D 视图拆分 + 批量矩阵乘法**，让 GPU 一次并行算完所有头！

### 完整张量形状追踪（以 GPT-2 Small 为例：$B=2, T=8, D=768, H=12, d_h=64$）

| 步骤 | LibTorch 代码 | 张量形状 |
| :--- | :--- | :--- |
| 1. 输入张量 | `x` | `(B, T, D)` = `(2, 8, 768)` |
| 2. Q/K/V 线性投影 | `W_query->forward(x)`（K/V 同理） | `(B, T, D)` = `(2, 8, 768)` |
| 3. 拆分多头 | `.view({b, n, num_heads_, head_dim_})` | `(B, T, H, d_h)` = `(2, 8, 12, 64)` |
| 4. 交换头与序列轴 | `.transpose(1, 2)` | `(B, H, T, d_h)` = `(2, 12, 8, 64)` |
| 5. 4D 批量注意力打分 | `queries.matmul(keys.transpose(2, 3))` | `(B, H, T, T)` = `(2, 12, 8, 8)` |
| 6. 广播因果掩码 + Softmax | `masked_fill(mask_bool, -inf)` → `softmax(..., -1)` | `(B, H, T, T)` = `(2, 12, 8, 8)` |
| 7. 加权聚合 Value | `dropout_->forward(attn_weights).matmul(values)` | `(B, H, T, d_h)` = `(2, 12, 8, 64)` |
| 8. 合并多头 | `.transpose(1, 2).contiguous().view({b, n, d_out_})` | `(B, T, D)` = `(2, 8, 768)` |
| 9. 输出混合投影 | `out_proj->forward(context_vec)` | `(B, T, D)` = `(2, 8, 768)` |

::: tip 为什么最后还要加一层 `out_proj`？
第 8 步的 `view` 只是把 12 个头的结果首尾拼接在一起，各头之间尚未发生信息交互。`out_proj`（`Linear(d_out, d_out, bias=true)`）负责把所有子空间学到的特征做一次线性融合。
:::

---

## 5. 编译与运行

```bash
./scripts/build.sh
./scripts/run.sh chapter03_attention
```

在禁用 TF32 的环境下，CPU 与 CUDA 均能复现以下精确数值（与经典教材完全一致）：
- §3.3.1 简化自注意力 `context_vec_2`：`[0.4419, 0.6515, 0.5683]`
- §3.4.1 可训练自注意力（seed 123）`context_vec_2`：`[0.3061, 0.8210]`
- §3.5.3 `CausalAttention`（`[2, 6, 3] -> [2, 6, 2]`）首行：`[-0.4519, 0.2216]`
- §3.6.2 `MultiHeadAttention(3, 2, 6, 0.0, 2)` 首行：`[0.3190, 0.4858]`
- 练习 3.3 GPT-2 规格 `MultiHeadAttention(768, 768, 1024, 0.0, 12)`：`[2, 8, 768] -> [2, 8, 768]`，共 5 个参数张量（`W_query/W_key/W_value` 无 bias + `out_proj` 含 weight 与 bias）。

---

## 本章 C++ / LibTorch 避坑清单

1. **LibTorch 没有 `nn::Parameter` 类**：所有自定义参数都是普通 `torch::Tensor`，通过 `register_parameter("name", tensor)` 纳入 `Module` 的参数表。
2. **直接覆盖已注册的 Tensor 成员会丢失 `Module::to(device)` 追踪**：在练习 3.1 中，如果你写 `sa_v1b->W_query = sa_v2b->W_query->weight.t()`，成员指针被换成了一个未注册的新张量，后续调用 `sa_v1b->to(device)` **不会**搬移它！正确做法是保持同设备（`.to(inputs.device())`）或在 `NoGradGuard` 下用 `W_query.copy_(...)` 原地拷贝。
3. **`.transpose(1, 2)` 后必须 `.contiguous()` 再 `.view(...)`**：合并多头时少了 `.contiguous()` 会直接触发 LibTorch 运行时异常。
4. **独立演示中的设备对齐**：脱离 `nn::Module` 手动构造掩码时，务必传入 `inputs.options()`（如 `torch::ones({T, T}, inputs.options())`），避免掩码留在 CPU 而 `attn_scores` 在 GPU 导致设备冲突。
