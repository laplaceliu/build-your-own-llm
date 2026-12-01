# 第 1 章：从 Bigram 开始 — 语言模型的数学本质与解码坍缩

> 配套工程：`chapters/chapter01_bigram/`（可执行目标：`bigram_predictor_demo`）

面对动辄千亿参数、需要万卡集群训练的现代大语言模型，初学者最容易产生一种距离感：它们看起来像某种不可捉摸的“黑魔法”。

但如果我们把所有复杂的 Transformer、残差连接、归一化层全部剥离，只留下最核心的数学骨架构件，你会发现：**无论是 GPT-4、DeepSeek 还是本章不到两百行代码的 Bigram，它们解决的都是同一个数学问题——估算词序列的联合概率分布。**

这一章我们刻意不用任何神经网络、不写一行反向传播，仅凭统计计数和一张 LibTorch 二维矩阵，亲手构建一个**最小可运行的语言模型**。更重要的是，我们将亲眼见证它在贪心解码下是如何瞬间陷入“复读机死循环”的，从而从第一性原理推导出：**为什么现代 LLM 非引入长上下文、连续嵌入与采样策略不可？**

---

## 本章代码地图

```text
chapters/chapter01_bigram/
├── CMakeLists.txt                   # 独立工程，兼容 Torch::Torch / torch 导入目标
├── include/bigram_predictor.hpp     # c1::lab01::BigramPredictor 接口
└── src/
    ├── bigram_predictor.cpp         # 切词、频次统计、转移矩阵构建与温度采样
    └── bigram_predictor_main.cpp    # 教学语料演示（支持 --seed / --temperature）
```

---

## 1. 第一性原理：从概率链式法则到马尔可夫近似

给出一句话的 Token 序列 $w_1, w_2, \dots, w_T$。根据概率论最基础的**链式法则（Chain Rule of Probability）**，整句话出现的联合概率可以**无损分解**为一系列条件概率的连乘：

$$P(w_1, w_2, \dots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_1, w_2, \dots, w_{t-1})$$

这就是所有自回归语言模型（Autoregressive LM）的数学总纲：**只要你能准确估算给定历史 $w_{<t}$ 时下一个词 $w_t$ 的概率分布，你就能逐词生成任意长度的文本！**

### 维数灾难（Curse of Dimensionality）

问题来了：怎么去统计 $P(w_t \mid w_1, \dots, w_{t-1})$？
假设词表大小 $|V| = 50{,}000$：
- 如果条件只看前 **1 个词**（Bigram），需要一张 $50{,}000 \times 50{,}000 = 2.5 \times 10^9$ 的表；
- 如果看前 **2 个词**（Trigram），表的大小暴涨到 $50{,}000^3 = 1.25 \times 10^{14}$；
- 如果想看前 **1024 个词**（GPT-2 上下文），组合数是 $50{,}000^{1024}$——远超可观测宇宙的原子总数！

因此，古典统计语言模型被迫做出极端妥协——**一阶马尔可夫假设（Bigram）**：假装下一个词只取决于紧挨着的前一个词：

$$P(w_t \mid w_1, \dots, w_{t-1}) \approx P(w_t \mid w_{t-1})$$

在这个假设下，求解整个语料上的**最大似然估计（MLE，等价于最小化交叉熵损失）** 竟然存在解析闭式解——不需要任何梯度下降，直接数数相除就是全局最优解！

$$\hat{P}(w_{\text{next}} = j \mid w_{\text{cur}} = i) = \frac{\text{count}(i, j)}{\max(\text{count}(i), 1)}$$

::: tip 一个深刻的连接
许多教程把“统计 Bigram”和“神经网络 Bigram”割裂开来。其实，如果你给一个单层 `nn::Embedding(V, V)` 查表网络做交叉熵梯度下降，它最终收敛出来的 `softmax(W[i])`，在数学上**严格等于**本章用计数算出来的转移概率行 $\hat{P}(j \mid i)$！神经网络的真正威力，要等到输入跨越多个上下文词、且必须把离散词压缩进低维连续空间（第 2–4 章）时才会彻底爆发。
:::

---

## 2. C++ 实现细节：从稀疏计数到 LibTorch 转移矩阵

```mermaid
flowchart LR
    Text["原始教学语料"] --> Tok["split_tokens()<br/>小写字母数字串 + 单字符标点"]
    Tok --> Feed["feed()<br/>动态词表 + pair 稀疏计数"]
    Feed --> Mat["probability_matrix()<br/>构建 [V, V] 转移概率张量"]
    Mat --> Greedy["predict_greedy()<br/>argmax 取最大概率词"]
    Mat --> Sample["sample(T)<br/>对数温度缩放 + multinomial"]
```

### 2.1 为什么用 `std::map<pair, int64_t>` 而不是直接开二维数组？

在 `c1::lab01::BigramPredictor` 中，语料可能分多次通过 `feed()` 喂入，词表大小 $V$ 是动态增长的。如果一边读文本一边维护稠密二维数组，每遇到一个新词都要重新分配整张矩阵并搬移旧数据（$O(V^2)$）。

改用 `std::map<std::pair<int64_t, int64_t>, int64_t> bigram_` 只记录真实出现过的相邻词对，等所有语料读完后再一次性构建 `[V, V]` 张量，既省内存又逻辑干净：

```cpp
torch::Tensor BigramPredictor::probability_matrix() const {
  const auto V = static_cast<int64_t>(id_to_token_.size());
  auto counts = torch::zeros({V, V}, torch::kLong);
  for (const auto& [edge, cnt] : bigram_) {
    counts.index_put_({edge.first, edge.second}, cnt);
  }
  // 细节防护：如果某个词只在语料最末尾出现过一次，unigram_[i] 可能为 0
  // clamp_min(1.0) 避免 0 / 0 产生 NaN 污染整行概率
  auto row_sum = torch::tensor(unigram_, torch::kFloat)
                     .clamp_min(1.0)
                     .reshape({V, 1});
  return counts.to(torch::kFloat) / row_sum;  // 广播除法: [V, V] / [V, 1]
}
```

---

## 3. 难点深挖：温度缩放的数学本质与数值稳定性

拿到转移概率矩阵 $P \in \mathbb{R}^{V \times V}$ 后，给定当前词 `current_id`，我们取出对应的一行概率分布 $p = P[\text{current\_id}] \in \mathbb{R}^V$。如何从中选出下一个词？

### 3.1 为什么温度缩放要放进 $\log$ 空间？

在神经网络中，我们直接拿未归一化的 `logits` $z_j$ 除以温度 $T$ 再做 `softmax`；但 Bigram 直接给出的是概率 $p_j \in [0, 1]$。由于 $z_j = \log p_j + C$，在对数空间除以温度 $T$ 再 `softmax`，数学上严格等价于把原概率抬升到 $1/T$ 次幂再重新归一化：

$$p_T(j \mid i) = \text{softmax}\!\left(\frac{\log \max(p_j, \varepsilon)}{T}\right) = \frac{p_j^{1/T}}{\sum_k p_k^{1/T}}$$

观察极端情况就能立刻获得直觉：
- **$T \to 0^+$**：$1/T \to +\infty$，最大概率项与次大项的比值 $(p_{\max}/p_{\text{2nd}})^{1/T} \to +\infty$，分布坍缩为 one-hot，等价于 **Greedy 贪心解码**；
- **$T = 1.0$**：$p_j^1 = p_j$，完全忠实于原始统计分布；
- **$T \to +\infty$**：$1/T \to 0$，所有非零概率项的 $p_j^0 = 1$，趋近于**均匀随机猜测**。

### 3.2 为什么必须 `clamp_min(1e-12)`？

在 Bigram 转移矩阵中，绝大多数词对从未相邻出现过，概率严格为 `0.0`。如果不做截断直接取 `row.log()`，会得到 `-inf`——看似 `exp(-inf) = 0` 没问题，但万一整行全 0（未见过后继）或配合某些算子求导时极易诱发 `NaN`。先用 `clamp_min(1e-12)` 给零概率留一个极小下界，是数值工程里的稳妥习惯：

```cpp
auto row = probs.select(0, current_id).clamp_min(1e-12);
if (temperature != 1.0) {
  row = (row.log() / temperature).softmax(/*dim=*/0);
} else {
  row = row / row.sum();
}
return row.multinomial(/*num_samples=*/1, /*replacement=*/false, generator)
           .item<int64_t>();
```

---

## 4. 亲眼目睹“贪心解码坍缩”

`bigram_predictor_main.cpp` 特意构造了一段极具教学巧思的微缩语料：

```text
"the the cat sat on the mat . the the cat sat on the mat . "
"the the dog ran to the rug . a cat sat on a mat . "
```

整段语料去重后仅有 **11 个词**（`the, cat, sat, on, mat, ., dog, ran, to, rug, a`）。我们统计 `"the"`（共出现 9 次）后面紧跟的词分布：

| 候选后继词 | 出现频次 | 条件概率 $P(w \mid \text{"the"})$ |
| :--- | :---: | :---: |
| `the` | 3 | `0.333333` ← **局部最高** |
| `cat` | 2 | `0.222222` |
| `mat` | 2 | `0.222222` |
| `dog` | 1 | `0.111111` |
| `rug` | 1 | `0.111111` |

现在让模型从 `"the"` 出发连续预测 8 步，看看 **贪心解码（`--temperature 0`）** 发生了什么：

```text
[vocab]    = 11
[the ->]   the(0.333333) cat(0.222222) mat(0.222222) dog(0.111111) rug(0.111111)
[greedy ]  the the the the the the the the
[sample]   (用 --temperature 0.7 试试采样模式)
```

**模型一头栽进了死循环！** 因为 `P("the" | "the") = 0.3333` 恰好比 `cat` 和 `mat`（`0.2222`）高一点点，贪心策略每一步都机械选择 `the`，形成了一个**永不逃逸的不动点陷阱（Fixed-Point Trap）**。

这种现象甚至在十亿级现代大模型上依然存在（Holtzman et al., 2020 *The Curious Case of Neural Text Degeneration*）：高概率局部模式自我强化，导致模型陷入无休止的复读。切到随机采样 `--temperature 0.7` 后，概率较小的 `cat`、`dog`、`mat` 获得出场机会，模型立刻跳出死循环，生成像模像样的片段！

---

## 5. 编译与运行

```bash
# 方式一：顶层统一构建后直接运行二进制
./scripts/build.sh
LD_LIBRARY_PATH=/opt/libtorch/lib:/usr/local/cuda-13.0/lib64 \
  ./build/chapters/chapter01_bigram/bigram_predictor_demo

# 方式二：本章独立构建
cmake -S chapters/chapter01_bigram -B chapters/chapter01_bigram/build \
      -DCMAKE_PREFIX_PATH=/opt/libtorch
cmake --build chapters/chapter01_bigram/build -j

# 观察贪心坍缩
./chapters/chapter01_bigram/build/bigram_predictor_demo

# 开启温度采样跳出死循环（可尝试调整 --temperature 0.3 / 0.7 / 1.5 观察多样性变化）
./chapters/chapter01_bigram/build/bigram_predictor_demo --seed 7 --temperature 0.7
```

::: tip 小提醒
本章的可执行目标名是 `bigram_predictor_demo`（并非目录名 `chapter01_bigram`），且 `CMakeLists.txt` 显式兼容了 `Torch::Torch` 与 `torch` 两种 LibTorch 导出目标名。
:::

---

## 6. 从 Bigram 迈向 GPT：我们即将逐一攻克的三座大山

通过这个不到两百行代码的实验，后续章节的设计动机变得前所未有的清晰：

1. **离散词表无法泛化未登录词**：按空格切词遇到拼写变体或新词就束手无策 → **第 2 章：字节级 BPE 子词分词 + 连续词向量与位置嵌入**。
2. **一阶马尔可夫视野太短**：Bigram 连两个词之前的主语都记不住，而扩大 $N$-gram 窗口会撞上 $|V|^N$ 维数灾难 → **第 3 章：自注意力机制，用连续点积动态检索任意距离的历史上下文**。
3. **无深层抽象与组合推理能力**：平面转移矩阵无法表达语法树和世界知识 → **第 4 章：堆叠 12 层 Transformer Block 构成 1.24 亿参数 GPT-2**。

下一章，我们就从文本的起点出发，亲手用 C++ 实现 GPT-2 的 **Byte-Level BPE 分词器**与完整的输入嵌入流水线！
