# 第 1 章：从 Bigram 开始 — 最小可运行的语言模型

> 对应代码工程：`chapters/chapter01_bigram/`（可执行目标：`bigram_predictor_demo`）

在冲向 1.24 亿参数的 Transformer 之前，我们先退一步思考一个最本质的问题：**大语言模型到底在做什么？**

答案只有一句话——**给定历史上下文，预测下一个 Token 的概率分布**。本章不引入任何神经网络层或反向传播，仅用几十行统计计数 + LibTorch 张量，构建一个最小可运行的 **Bigram（二元语法）语言模型**。通过亲眼看到它的成功与“卡死”，你会立刻明白为什么现代 LLM 必须引入更长的上下文窗口与注意力机制。

---

## 本章目标与代码结构

```text
chapters/chapter01_bigram/
├── CMakeLists.txt                   # 独立工程，兼容 Torch::Torch 与 torch 目标名
├── include/bigram_predictor.hpp     # c1::lab01::BigramPredictor 接口声明
└── src/
    ├── bigram_predictor.cpp         # 分词、统计计数、转移概率矩阵与温度采样
    └── bigram_predictor_main.cpp    # 教学语料演示（支持 --seed / --temperature）
```

---

## 1. Bigram 模型的数学直觉

假设语料经过分词后得到词表 $V$。Bigram 模型做了一个极简的**一阶马尔可夫假设**：下一个词 $w_{t+1}$ 的分布只取决于紧邻的前一个词 $w_t$，与更早的历史无关：

$$P(w_{t+1} = j \mid w_1, \dots, w_t) \approx P(w_{t+1} = j \mid w_t = i) = \frac{\text{count}(i, j)}{\max(\text{count}(i), 1)}$$

所有转移概率可以整整齐齐地放进一个二维张量矩阵 $P \in \mathbb{R}^{|V| \times |V|}$ 中，其中第 $i$ 行就是“在看到词 $i$ 之后，下一个词落在词表每个位置的概率分布”。

```mermaid
flowchart LR
    T["输入语料文本"] --> S["split_tokens()<br/>按字母数字/标点切词"]
    S --> C["feed()<br/>统计 unigram 与 bigram 频次"]
    C --> M["probability_matrix()<br/>构造 V × V 转移概率张量"]
    M --> G["predict_greedy()<br/>取 argmax"]
    M --> P["sample(temperature)<br/>温度缩放 + multinomial 采样"]
```

---

## 2. 核心 C++ 实现剖析

### 2.1 动态词表与稀疏对计数

在 `c1::lab01::BigramPredictor` 中，我们刻意**没有**继承 `torch::nn::Module`，而是采用纯数据结构记录频次：

- `token_to_id_` / `id_to_token_`：双向词表映射，遇到新词自动分配递增 ID；
- `unigram_`（`std::vector<int64_t>`）：记录每个词作为前驱出现的次数；
- `bigram_`（`std::map<std::pair<int64_t, int64_t>, int64_t>`）：用 `(prev_id, next_id)` 键对存储相邻转移次数。

为什么不在 `feed()` 阶段直接维护一个二维矩阵？因为词表大小 $V$ 在不断读入语料时会动态增长，用 `pair` 映射避免了每次词表扩容时反复重排矩阵行宽的麻烦。

### 2.2 用 LibTorch 张量计算概率矩阵

当统计完成后，`probability_matrix()` 将稀疏计数一次性转为 `[V, V]` 浮点张量：

```cpp
torch::Tensor BigramPredictor::probability_matrix() const {
  const auto V = static_cast<int64_t>(id_to_token_.size());
  auto counts = torch::zeros({V, V}, torch::kLong);
  for (const auto& [edge, cnt] : bigram_) {
    counts.index_put_({edge.first, edge.second}, cnt);
  }
  // 防止句末孤立词分母为 0 导致 NaN
  auto row_sum = torch::tensor(unigram_, torch::kFloat)
                     .clamp_min(1.0)
                     .reshape({V, 1});
  return counts.to(torch::kFloat) / row_sum;  // 广播除法 -> [V, V]
}
```

这里的 `counts.to(torch::kFloat) / row_sum` 利用了张量广播：`[V, V]` 除以 `[V, 1]` 自动对每一行按该词的 unigram 总频次归一化。

### 2.3 贪心解码与温度采样

拿到概率矩阵 $P$ 后，给定当前词 `current_id`，有两种经典解码方式：

1. **贪心解码（Greedy Decoding）**：永远选概率最高的下一个词
   ```cpp
   int64_t BigramPredictor::predict_greedy(int64_t current_id) const {
     return probability_matrix().select(0, current_id).argmax().item<int64_t>();
   }
   ```
2. **温度采样（Temperature Sampling）**：按温度 $T > 0$ 重新塑形分布后再做多项式采样
   $$p_T(j \mid i) = \text{softmax}\!\left(\frac{\log \max(P_{i,j}, 10^{-12})}{T}\right)$$
   - 当 $T \to 0^+$ 时，概率向最大值坍缩，趋近贪心解码；
   - 当 $T = 1.0$ 时，保持原始统计分布；
   - 当 $T > 1.0$ 时，分布变平坦，输出更多样但也更随机。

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

## 3. 实验观察：亲眼见证“贪心解码坍缩”

`bigram_predictor_main.cpp` 精心构造了一段简短的教学语料 `kCorpus`：

```text
"the the cat sat on the mat . the the cat sat on the mat . "
"the the dog ran to the rug . a cat sat on a mat . "
```

整段语料共有 **11 个唯一词**（`the, cat, sat, on, mat, ., dog, ran, to, rug, a`）。其中 `"the"` 一共出现 9 次，它的后继转移分布为：

| 后继词 | 转移次数 | 概率 $P(w \mid \text{"the"})$ |
| :--- | :---: | :---: |
| `the` | 3 | `0.333333` |
| `cat` | 2 | `0.222222` |
| `mat` | 2 | `0.222222` |
| `dog` | 1 | `0.111111` |
| `rug` | 1 | `0.111111` |

当我们从 `"the"` 出发执行 **贪心解码** 时，会发生什么？

```text
[vocab]    = 11
[the ->]   the(0.333333) cat(0.222222) mat(0.222222) dog(0.111111) rug(0.111111)
[greedy ]  the the the the the the the the
[sample]   (用 --temperature 0.7 试试采样模式)
```

因为 `the -> the` 恰好是局部最大概率（`0.3333`），贪心策略立刻掉进了一个**不动点死循环**：`the the the the ...`！这就是论文 *The Curious Case of Neural Text Degeneration (Holtzman et al., 2020)* 中著名的**贪心退化现象**的最小化复现。

切换到温度采样（`--temperature 0.7`）后，模型就能跳出死循环，随机生成类似 `the cat sat on the mat .` 的合理片段。

---

## 4. 编译与运行

```bash
# 方式一：通过顶层脚本统一编译后直接运行二进制
./scripts/build.sh
LD_LIBRARY_PATH=/opt/libtorch/lib:/usr/local/cuda-13.0/lib64 \
  ./build/chapters/chapter01_bigram/bigram_predictor_demo

# 方式二：本章独立构建
cmake -S chapters/chapter01_bigram -B chapters/chapter01_bigram/build \
      -DCMAKE_PREFIX_PATH=/opt/libtorch
cmake --build chapters/chapter01_bigram/build -j

# 贪心模式（默认 temperature=0.0）
./chapters/chapter01_bigram/build/bigram_predictor_demo

# 温度采样模式
./chapters/chapter01_bigram/build/bigram_predictor_demo --seed 7 --temperature 0.7
```

::: tip 可执行文件名说明
本章的 CMake 目标名为 `bigram_predictor_demo`（不同于目录名 `chapter01_bigram`），因此构建产物位于 `build/chapters/chapter01_bigram/bigram_predictor_demo`。
:::

---

## 5. 从 Bigram 到现代 LLM：我们还缺什么？

通过这个极简实验，现代 LLM 演进的三大核心动机变得一目了然：

1. **词表与分词粒度**：按空格/标点切词无法处理未登录词（OOV）和形态变化 → **第 2 章（BPE 子词分词 + 嵌入）**。
2. **上下文记忆瓶颈**：Bigram 只看前 1 个词；若改成 $N$-gram，状态表规模按 $|V|^N$ 指数爆炸，根本存不下 → **第 3 章（自注意力机制，动态聚合任意距离上下文）**。
3. **语义泛化能力**：离散查表不知道 `cat` 和 `dog` 语义相近，必须把词映射到连续向量空间并用深度非线性网络变换 → **第 4 章（GPT Transformer 架构）**。

---

## 本章 C++ / LibTorch 避坑清单

1. **除零与对数下溢防护**：`clamp_min(1.0)` 防止句尾词的 `unigram` 计数为 0 产生 `NaN`；`clamp_min(1e-12)` 防止 `0.0` 取 `.log()` 变成 `-inf` 干扰温度缩放。
2. **CMake 导入目标名兼容性**：不同发行版的 LibTorch 可能导出 `Torch::Torch` 或 `torch`，本章 `CMakeLists.txt` 显式用 `if(TARGET Torch::Torch)` 做了兼容判断。
3. **未定义 `at::Generator` 的回退行为**：默认构造的 `torch::Generator{}` 的 `.defined()` 为 `false`，传给 `multinomial` 时会自动回退到由 `torch::manual_seed(seed)` 控制的全局随机数引擎。
