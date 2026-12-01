# 第 3 章：编码注意力机制 — 从软字典直觉到向量化多头因果注意力

> 配套工程：`chapters/chapter03_attention/`（可执行目标：`chapter03_attention`）

在 Transformer 诞生之前，序列建模长期被 RNN / LSTM 统治：信息必须像传话游戏一样，从左到右逐个时间步塞进一个固定长度的隐藏状态向量 $h_t$ 里。句子一长，早期的关键主语就被冲刷得一干二净，而且前后时间步强串行依赖，根本榨不干现代 GPU 的并行算力。

**自注意力（Self-Attention）** 用一个极其简洁的思想颠覆了这一切：**不再通过隐状态接力传话，而是让序列中任意两个位置直接建立“点对点高速通道”，根据语义相关性动态决定从过去每个词那里吸收多少信息！**

本章将沿着四级阶梯，把自注意力背后的每一处数学细节与 GPU 张量排布讲透，并手写出第 4 章 GPT-2 直接调用的生产级 `ch3::MultiHeadAttention`：

1. **Q / K / V 到底是什么？**（可微分软哈希表的直观心智模型）
2. **为什么非要除以 $\sqrt{d_k}$？**（完整方差推导与 Softmax 梯度消失危机）
3. **为什么因果掩码要在 Softmax 之前填 $-\infty$，而不是之后置零？**
4. **多头注意力如何通过一次大矩阵乘 + 4D 视图重排榨干 GPU 算力？**

---

## 本章代码地图

```text
chapters/chapter03_attention/
├── CMakeLists.txt
├── include/attention.h    # ch3 命名空间下 5 个渐进式模块：
│                          #   SelfAttentionV1 -> SelfAttentionV2 -> CausalAttention
│                          #   -> MultiHeadAttentionWrapper -> MultiHeadAttention
└── src/main.cpp           # 6×3 教学示例逐项验算 + GPT-2 (768 维 12 头) 规模验证
```

---

## 1. 建立直觉：把自注意力看作“可微分的软字典”

想象你正在阅读这句话：
> *"The animal didn't cross the street because **it** was too tired."*

当大脑读到代词 **`it`** 时，你本能地回头扫视前面的每一个词，问自己一个问题：“**谁**太累了？”
- 看到 `street`：街道不会累，匹配度低（权重 `0.05`）；
- 看到 `animal`：动物会累，匹配度极高（权重 `0.80`）；
- 看到 `tired`：与状态相关，给予一定关注（权重 `0.10`）。

自注意力把这种直觉形式化为一次**“软检索（Soft Dictionary Lookup）”**：每个词向量 $x_i \in \mathbb{R}^{d_{\text{in}}}$ 通过三组可学习的线性投影矩阵 $W_q, W_k, W_v$，同时扮演三种角色：

- **Query（查询向量 $q_i = x_i W_q$）**：我现在需要寻找什么信息？（比如 `it` 发出提问：“我在找一个能感到累的生物主语！”）
- **Key（键向量 $k_j = x_j W_k$）**：我对外展示什么语义标签供别人匹配？（比如 `animal` 挂出标签：“我是有生命的动物主语！”）
- **Value（值向量 $v_j = x_j W_v$）**：一旦我被匹配中了，我真正要传递出去的语义内容是什么？

普通哈希表只能精确命中 **1 个** Key；而自注意力用 **Query 与所有 Key 的内积 + Softmax** 算出连续的相似度权重 $\alpha_{ij} \in (0, 1)$，再把所有 Value 加权融合：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

### 微缩手算校验（6 词 × 3 维教学例句）

在 `main.cpp` 中，我们用 6 个词的 3 维嵌入 `"Your journey starts with one step."` 验证了从“无权重简化版”到“带 $W_q, W_k, W_v$ 可训练版”的演进：
- 简化版（$Q=K=V=X$）中，`inputs[1]` (`journey`) 与 6 个词的点积得分是 `[0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865]`，经 Softmax 归一化为 `[0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581]`，加权求和得上下文向量 **`[0.4419, 0.6515, 0.5683]`**；
- 引入可训练权重 `SelfAttentionV1`（`d_in=3, d_out=2, seed=123`）后，三个子空间各司其职，`context_vec_2` 更新为 **`[0.3061, 0.8210]`**。

---

## 2. 数学难点深挖：为什么必须除以 $\sqrt{d_k}$？

公式分母上那个不起眼的 $\sqrt{d_k}$，直接决定了深层 Transformer 能不能训动。让我们花三行数学彻底看懂它！

假设查询向量 $q \in \mathbb{R}^{d_k}$ 与键向量 $k \in \mathbb{R}^{d_k}$ 的各个分量相互独立，且均值为 $0$、方差为 $1$（这正是 Kaiming/Xavier 初始化与 LayerNorm 努力维持的分布）：

$$\mathbb{E}[q_m k_m] = 0, \qquad \text{Var}(q_m k_m) = \text{Var}(q_m)\text{Var}(k_m) = 1$$

那么内积 $s = q \cdot k = \sum_{m=1}^{d_k} q_m k_m$ 的方差是多少？由独立随机变量之和的方差可加性：

$$\text{Var}(q \cdot k) = \sum_{m=1}^{d_k} \text{Var}(q_m k_m) = d_k \implies \text{标准差} = \sqrt{d_k}$$

**这会引发什么灾难？**
当维度 $d_k = 64$（GPT-2）甚至 $128$（LLaMA）时，内积的典型幅值放大了 $8 \sim 11$ 倍！把如此极端的大正数/大负数直接塞进 Softmax：
1. 最大项的指数 $e^{s_{\max}}$ 会瞬间压倒其他所有项，输出坍缩成近似 `[0, 0, 1, 0, 0]` 的 **one-hot 尖峰**；
2. 回忆 Softmax 的雅可比矩阵 $\frac{\partial p_i}{\partial s_j} = p_i(\delta_{ij} - p_j)$：当 $p_i \to 0$ 或 $p_i \to 1$ 时，$p_i(1 - p_i) \to 0$——**反向传播梯度几乎彻底归零（Gradient Vanishing）**！

只要把内积除以 $\sqrt{d_k}$，方差立刻被精确拉回：

$$\text{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = \frac{d_k}{(\sqrt{d_k})^2} = 1$$

无论模型维度怎么放大，进入 Softmax 的 logits 永远保持在梯度最活跃、最健康的温和区间！

---

## 3. 因果掩码（Causal Masking）：严防“偷看未来”

GPT 预训练时是一次性并行输入整句话的（例如 256 个词），但预测第 $t$ 个词的下一个词时，位置 $t$ **绝对不能看到位置 $t+1, \dots, T-1$**。

### 为什么必须在 Softmax 之前填 $-\infty$？

有人可能会想：“先算完正常的 Softmax 权重矩阵，再乘一个下三角 0/1 矩阵把未来位置清零，最后把每行重新除以行和归一化，不也能得到下三角概率吗？”

我们在 `main.cpp` §3.5.1 中验证了两种做法在前向数值上完全一致（第 2 行同为 `[0.5517, 0.4483, 0, 0, 0, 0]`），但工业界清一色采用 **Softmax 前加 $-\infty$ 上三角掩码**：

$$\text{CausalAttention}(Q, K, V) = \text{Dropout}\!\left(\text{softmax}\!\left(\frac{Q K^\top + M}{\sqrt{d_k}}\right)\right) V, \quad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}$$

三大压倒性优势：
1. **数学干净且少一次除法**：因为 $e^{-\infty} = 0$，单次 Softmax 天然让上三角严格为 0 且下三角行和严格为 1；
2. **避免前向分母信息泄露**：如果先做全矩阵 Softmax 再置零，虽然重归一化消除了数值偏差，但在计算图中未来位置的 $k_j$ 已经参与了 Softmax 分母的构建；而 $-\infty$ 掩码让未来位置在进入指数函数前就被彻底屏蔽，反向传播到未来 $K$ 的梯度严格为 0；
3. **配合 `register_buffer` 自动管理设备**：在 `CausalAttentionImpl` 中提前构造最大上下文长度的上三角矩阵并注册为 buffer：

```cpp
// 注册为 buffer：不更新梯度，但随 model->to(device) 自动迁移到 GPU
mask_ = register_buffer(
    "mask",
    torch::triu(torch::ones({context_length, context_length}), /*diagonal=*/1));
```

前向时按当前序列长度 `num_tokens` 动态切片（支持任意变长输入 $T \le T_{\max}$）：

```cpp
auto mask_bool = mask_.to(torch::kBool)
                      .slice(0, 0, num_tokens)
                      .slice(1, 0, num_tokens);
attn_scores = attn_scores.masked_fill(
    mask_bool, -std::numeric_limits<double>::infinity());
```

---

## 4. 多头注意力的精髓：为什么向量化 4D 重排碾压 `for` 循环？

单头注意力把整句语义挤在一个子空间里，顾此失彼（关注了主谓指代，可能就忽略了相邻词组搭配）。**多头注意力（Multi-Head Attention）** 把总维度 $D = 768$ 拆成 $H = 12$ 个互不干扰的“专家头”，每头维度 $d_h = D / H = 64$，有的头专注局部语法，有的头专注长距离指代，有的头专注标点与段落结构。

### `MultiHeadAttentionWrapper` vs `MultiHeadAttention`

在 `include/attention.h` 中，我们特意并排实现了两种写法：
- **`MultiHeadAttentionWrapper`**（教学版）：用 `for` 循环依次跑 $H$ 个独立的 `CausalAttention`，每次发射小矩阵乘 Kernel，最后 `torch::cat` 拼接——在 GPU 上会引发 $H$ 倍的 Kernel 启动开销且利用率极低；
- **`MultiHeadAttention`**（生产版）：**只用 3 个大线性层（`W_query, W_key, W_value`）一次性投影出完整的 `(B, T, D)`**，然后靠零拷贝的 `view` + `transpose` 拆成 4D 张量 `(B, H, T, d_h)`，用**一次 4D 批量矩阵乘法（Batched GEMM）**让 GPU Tensor Core 同时算完所有 Batch 与所有 Head！

```mermaid
flowchart TD
    X["输入 X: (B, T, D)"] --> QKV["3 次大 GEMM 投影<br/>Q, K, V: (B, T, D)"]
    QKV --> Split["view({B, T, H, d_h})<br/>零拷贝逻辑拆分多头"]
    Split --> Trans1["transpose(1, 2)<br/>变为 (B, H, T, d_h)"]
    Trans1 --> Score["4D 批量矩阵乘 Q @ K^T<br/>(B, H, T, T)"]
    Score --> Mask["因果掩码 (-inf) + 除以 sqrt(d_h)<br/>+ Softmax + Dropout"]
    Mask --> Agg["加权聚合 @ V<br/>(B, H, T, d_h)"]
    Agg --> Merge["transpose(1, 2).contiguous().view({B, T, D})<br/>重新拼回完整维度"]
    Merge --> OutProj["输出混合投影 out_proj: Linear(D → D)<br/>跨头特征融合 → (B, T, D)"]
```

### 完整代码剖析（`ch3::MultiHeadAttentionImpl::forward`）

```cpp
torch::Tensor MultiHeadAttentionImpl::forward(const torch::Tensor& x) {
  auto b = x.size(0);
  auto num_tokens = x.size(1);

  // 1. 一次大矩阵乘完成全部头的 Q/K/V 线性投影: (B, T, D)
  auto keys    = W_key->forward(x);
  auto queries = W_query->forward(x);
  auto values  = W_value->forward(x);

  // 2. 拆分多头并把 Head 轴提前，方便 4D 批量矩阵乘: (B, H, T, d_h)
  keys    = keys.view({b, num_tokens, num_heads_, head_dim_}).transpose(1, 2);
  queries = queries.view({b, num_tokens, num_heads_, head_dim_}).transpose(1, 2);
  values  = values.view({b, num_tokens, num_heads_, head_dim_}).transpose(1, 2);

  // 3. 批量点积打分: (B, H, T, d_h) @ (B, H, d_h, T) -> (B, H, T, T)
  auto attn_scores = queries.matmul(keys.transpose(2, 3));

  // 4. 切片广播因果掩码 (T, T) -> 广播到 (B, H, T, T)
  auto mask_bool = mask_.to(torch::kBool)
                        .slice(0, 0, num_tokens)
                        .slice(1, 0, num_tokens);
  attn_scores = attn_scores.masked_fill(
      mask_bool, -std::numeric_limits<double>::infinity());

  // 5. 缩放 Softmax + Dropout + 加权求和 -> (B, H, T, d_h)
  auto attn_weights = torch::softmax(
      attn_scores / std::sqrt(static_cast<double>(keys.size(-1))), -1);
  attn_weights = dropout_->forward(attn_weights);
  auto context_vec = attn_weights.matmul(values);

  // 6. 合并多头（回忆第 0 章：transpose 破坏连续性，view 前必须 contiguous()!）
  context_vec = context_vec.transpose(1, 2)
                           .contiguous()
                           .view({b, num_tokens, d_out_});

  // 7. 跨头线性融合: (B, T, D)
  return out_proj->forward(context_vec);
}
```

### 为什么最后一定要再乘一层 `out_proj`？

第 6 步的 `view` 仅仅是把 12 个 64 维向量首尾拼接成 768 维，第 0 号头的特征与第 11 号头的特征此时仍井水不犯河水。`out_proj`（`Linear(D, D, bias=true)`）扮演“汇总会议室”的角色，把 12 位专家的观察结果做一次全局线性重组，再交回主干残差流。

---

## 5. 编译与运行

```bash
./scripts/build.sh
./scripts/run.sh chapter03_attention
```

核心数值核对（CPU 与禁用 TF32 的 CUDA 严格对齐）：
- `SelfAttentionV1`（seed 123）第 2 行：`[0.3061, 0.8210]`；
- `SelfAttentionV2`（seed 789）第 1 行：`[-0.0739, 0.0713]`，练习 3.1 验证转置拷贝权重后与 `V1` 输出完全一致；
- `CausalAttention`（`[2, 6, 3] -> [2, 6, 2]`）第 1 行：`[-0.4519, 0.2216]`；
- `MultiHeadAttention(3, 2, 6, 0.0, 2)` 第 1 行：`[0.3190, 0.4858]`；
- GPT-2 规格 `MultiHeadAttention(768, 768, 1024, 0.0, 12)`：`[2, 8, 768] -> [2, 8, 768]`，共 5 个参数张量。

---

## 本章 C++ / LibTorch 工程避坑指南

1. **直接给已注册的 Tensor 成员重新赋值会丢失 `.to(device)` 追踪**：在练习 3.1 验证权重等价时，直接写 `sa_v1->W_query = sa_v2->W_query->weight.t()` 会把成员变量换成未注册的新张量对象，后续 `sa_v1->to(device)` 不会搬移它！正确做法是在 `NoGradGuard` 下原地 `.copy_()` 或显式保证同设备。
2. **合并多头时牢记 `.transpose(1, 2).contiguous().view(...)`**：这是第 0 章 `Stride` 原理最经典的实战体现，少了 `.contiguous()` 必定运行时报错。
3. **`SelfAttentionV1` vs `V2` 的初始化差异**：`nn::Linear` 使用 Kaiming Uniform 初始化且权重按 `(d_out, d_in)` 转置存储，比手写 `torch::rand`（全正数分布，极易引发激活值爆炸）稳定得多——这也是第 5 章加载 OpenAI `Conv1D` 权重时必须转置 `.t().contiguous()` 的伏笔。

有了生产级 `ch3::MultiHeadAttention`，下一章我们就能把 LayerNorm、GELU、前馈网络与残差连接全部拼装起来，亲手点亮一台 **1.24 亿参数的完整 GPT-2 模型**！
