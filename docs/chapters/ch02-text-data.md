# 第 2 章：文本数据、字节级 BPE 分词与位置嵌入

> 配套工程：`chapters/chapter02_text_data/`（可执行目标：`chapter02_text_data`）

神经网络只能吞吐浮点数矩阵，而人类语言是变长的 Unicode 字符串。把一段原始文本稳妥、无损、高效地送进 Transformer，需要跨过四道工程关卡：

1. **分词粒度怎么选？** 按字符切、按单词切，还是按子词（BPE）切？各自会付出什么代价？
2. **GPT-2 的 Byte-Level BPE 到底是如何做到“零 `<|unk|>` 且支持任意 UTF-8（含中文与 Emoji）”的？** 那个随处可见的神秘字符 `Ġ` 是怎么来的？
3. **滑动窗口如何用一条长度 $T$ 的文本同时构造出 $T$ 个自监督训练任务？**
4. **为什么必须在词嵌入上叠加位置嵌入？**（从数学上证明：没有位置编码的自注意力根本分不清 `"狗咬人"` 和 `"人咬狗"`！）

---

## 本章代码地图

```text
chapters/chapter02_text_data/
├── CMakeLists.txt                       # 链接 LibTorch + RE2，定义 DATA_DIR
├── include/
│   ├── simple_tokenizer.h               # SimpleTokenizerV1 / V2（正则切词教学版）
│   ├── bpe_tokenizer.h                  # 手写 GPT-2 Byte-Level BPE 接口
│   └── torchtext_gpt2_bpe.h             # PyTorch 官方 torchtext GPT2BPEEncoder 封装
├── src/
│   ├── main.cpp                         # 全流程实验与双 BPE 引擎逐 Token 交叉验证
│   ├── bpe_tokenizer.cpp                # bytes_to_unicode / BPE 贪心合并核心实现
│   └── torchtext_gpt2_bpe.cpp           # 加载 encoder.json + vocab.bpe 到 torchtext
├── third_party/torchtext/               # 引入 pytorch/text 官方 BPE + RE2 源码
└── data -> ../../data                   # the-verdict.txt, encoder.json, vocab.bpe
```

---

## 1. 分词的根本权衡：为什么现代 LLM 都选子词（Subword）？

在动手写代码前，先看清三种分词方案的本质矛盾——**词表大小 $|V|$ 与序列长度 $T$ 的跷跷板**：

| 切分策略 | 词表大小 $|V|$ | 序列长度 $T$ | 致命短板 |
| :--- | :---: | :---: | :--- |
| **按单词切（Word-level）** | 极大（几十万+） | 最短 | 词表膨胀导致嵌入矩阵 $W_E \in \mathbb{R}^{|V|\times d}$ 爆显存；遇到拼写变体/新词直接 OOV（`<|unk|>`）；无法共享词根（`play / playing / played` 被当成 3 个毫无关系的 ID） |
| **按字符切（Char-level）** | 极小（~100） | 极长（膨胀 4–5×） | 自注意力计算复杂度是 $O(T^2)$，序列拉长 5 倍意味着算力暴涨 **25 倍**！且模型要费很大力气才能从字母拼出词义 |
| **子词切分（BPE / Unigram）** | 适中（32K–128K） | 紧凑 | **帕累托最优**：常见词保留完整（如 `" the"`），生僻词优雅拆解为有意义的词根与子词，彻底兼顾效率与泛化 |

我们在 `simple_tokenizer.h` 中先用《The Verdict》（`20,479` 字符）实现了教学版的 `SimpleTokenizerV1`（正则切出 4,690 tokens / 1,130 词表）与 `SimpleTokenizerV2`（加入 `<|endoftext|>` 1130 与 `<|unk|>` 1131），切身体会到按词切分面对未登录词的窘境，随后直接切入工业界标配——**Byte-Level BPE**。

---

## 2. 深入解剖 GPT-2 Byte-Level BPE（手写 C++ 实现）

普通字符级 BPE 依然存在隐患：如果把全人类所有 Unicode 字符（超过 14 万个）都塞进基础词表，光基础字符就占满了词表！

OpenAI 在 GPT-2 中想出了一个极其优雅的破局点：**一切文本在计算机底层都是 UTF-8 字节流，而单字节取值永远只有 256 种（`0x00` ~ `0xFF`）！**

只要把这 256 个基础字节作为初始词表，再在海量语料上执行 **50,000 次**高频相邻对合并，最后追加 1 个文档结束符 `<|endoftext|>`（ID `50256`），就构成了 GPT-2 著名的 **50,257** 无 OOV 词表：

$$|V_{\text{GPT-2}}| = 256\text{（基础字节）} + 50{,}000\text{（合并规则）} + 1\text{（}\texttt{<|endoftext|>}\text{）} = 50{,}257$$

即便你丢进去一段从未见过的生僻汉字、拉丁符号甚至 Emoji，最坏情况下也会优雅退化为若干合法的 UTF-8 字节 token，**永远不会出现 `<|unk|>`**，且解码后逐字节无损还原！

### 2.1 揭秘神秘字符 `Ġ`：`bytes_to_unicode()` 双射表

为什么打开 `encoder.json` 或 `vocab.bpe`，会看到满屏的 `"Ġthe"`、`"Ġof"`？

原因非常务实：`vocab.bpe` 是一个纯文本文件，每行用空格分隔两个待合并的子词（如 `Ġ t`）。如果直接把原始字节 `0x20`（空格）或 `0x0A`（换行）写进词表文件，解析器根本分不清哪个空格是数据、哪个空格是分隔符！

于是 `bpe_tokenizer.cpp` 完整复现了 OpenAI 的 `bytes_to_unicode()` 双射映射：
- 可打印且无歧义的 ASCII（`33..126`，即 `!` 到 `~`）以及部分 Latin-1 字符（`161..172, 174..255`）直接映射到自身；
- 其余 68 个控制/空白字节（`0x00..0x20` 等）依次顺延映射到 `U+0100` 起的新 Unicode 码位——空格 `0x20`（十进制 32）恰好顺延落在了 `U+0120`，也就是拉丁字母 **`Ġ`**！

### 2.2 编码四步流水线与 BPE 贪心合并手算推演

```mermaid
flowchart LR
    Raw["原始 UTF-8 文本"] --> Spec["1. 保护特殊标记<br/>按 allowed_special 切开<br/>(&lt;|endoftext|&gt; → 50256)"]
    Spec --> Regex["2. 预切分 split_words()<br/>防止跨词/跨标点合并"]
    Regex --> B2U["3. bytes_to_unicode()<br/>每字节映射为可打印字符"]
    B2U --> Merge["4. bpe() 迭代合并<br/>每轮选 rank 最小相邻对"]
    Merge --> IDs["查 encoder.json 输出 Token IDs"]
```

以 `bpe(word)` 的核心合并循环为例，假设某个词映射后的符号序列为 `["A", "k", "w", "i", "r", "w"]`：

1. 扫描所有相邻对：`(A, k), (k, w), (w, i), (i, r), (r, w)`；
2. 查 `bpe_ranks_`（即 `vocab.bpe` 中的行号，**行号越小表示训练语料中越早合并、优先级越高**）；
3. 找到 rank 最小的 pair（比如 `(i, r)`），将序列中所有相邻的 `("i", "r")` 合并为 `"ir"` → `["A", "k", "w", "ir", "w"]`；
4. 重复步骤 1–3，直到序列长度为 1 或没有任何相邻对存在于 `bpe_ranks_` 中！

以经典生僻词 `"Akwirw ier"` 为例，我们的 C++ `BpeTokenizer` 将其拆为 6 个子词并可无损还原：
```text
"Akwirw ier" -> [33901, 86, 343, 86, 220, 959]
                ("Ak", "w", "ir", "w", " ", "ier")
```
整篇《The Verdict》（20,479 字符）经 BPE 压缩后，从 20,479 字节骤降为 **5,145 个 Token**（平均每 Token 承载约 4 个英文字符）。

### 2.3 重要工程陷阱：手写 `BpeTokenizer` vs 官方 `torchtext`

本章还特意引入了 PyTorch 官方 `pytorch/text` 的 `GPT2BPEEncoder`（依赖 Google `RE2` 库提供完整 Unicode 正则支持），对两者做了逐 Token 交叉验证，暴露出两个实战中极易踩中的微妙坑：

::: warning 两个必须牢记的 BPE 实战细节
1. **忘传 `allowed_special` 会静默破坏停止符**：调用 `tokenizer.encode(text)` 时若不显式传入 `{"<|endoftext|>"}`，代码不会报错，而是把 `<|endoftext|>` 拆碎成 `<`, `|`, `endo`, `ft`, `ext`, `|`, `>` 七个普通 token！这会让第 7 章指令微调与第 10 章服务的 EOS 早停彻底失效。
2. **特殊标记周边空格的处理差异**：对 `"Hello, do you like tea? <|endoftext|> In..."`，手写实现与 OpenAI 官方 `tiktoken` 保持一致（保留 `<|endoftext|>` 前的空格 `220`，后接无前导空格的 `In=554`）；而 `torchtext` 会吞掉特殊标记两侧空白，把 `In` 变成带前导空格的 `ĠIn=818`。普通文本上两者 100% 逐 token 相同。全书后续章节统一采用与 `tiktoken` 对齐的 `ch2::BpeTokenizer`。
:::

---

## 3. 滑动窗口采样：一条序列如何变出 $T$ 个监督信号？

拿到 5,145 个连续 Token IDs 后，如何构造训练批次？

很多初学者误以为：“给模型输入 256 个词，只预测第 257 个词（1 个标签）”。如果真这么干，训练效率就浪费了 **256 倍**！

得益于第 3 章的**因果注意力掩码**（位置 $t$ 只能看见 $0 \dots t$），在一次前向传播中，把输入序列向右平移 1 位作为目标序列，就能**并行计算全部 $T$ 个位置的交叉熵损失**：

```text
原始窗口 (长度 T+1 = 5):   [ 290, 4920, 2241,  287,  257 ]

inputs  (x = window[:-1]): [ 290, 4920, 2241,  287 ]
targets (y = window[1:]):  [4920, 2241,  287,  257 ]

一次前向传播等价于同时训练 4 个样本：
  t=0: [290]                 -> 预测 4920
  t=1: [290, 4920]           -> 预测 2241
  t=2: [290, 4920, 2241]     -> 预测 287
  t=3: [290, 4920, 2241, 287]-> 预测 257
```

`GPTDataLoader` 通过步长 `stride` 控制相邻窗口的重叠程度：
- `stride = 1`：最大重叠（5,145 tokens 可切出 `5,141` 个长度为 4 的窗口），但相邻样本高度重复，极易在小语料上过拟合；
- `stride = max_length`：无重叠切块，每个 token 恰好作为训练目标出现一次，是预训练（第 5 章）的标准做法。

---

## 4. 词嵌入与位置嵌入：为什么自注意力天生“分不清词序”？

### 4.1 `nn::Embedding` 的本质

`torch::nn::Embedding(vocab_size, emb_dim)` 内部就是一张可学习的浮点矩阵 $W_E \in \mathbb{R}^{|V| \times d}$。数学上它等价于把离散 ID 转成 one-hot 向量再左乘 $W_E$，但工程上直接按行下标 $O(1)$ 拷贝第 `id` 行，省去了 50,256 个零元素的无效乘加。

### 4.2 难点证明：没有位置编码，自注意力满足“置换等变性”

为什么不能直接把 `token_embeddings` 塞进 Transformer？我们来做个两行证明。

在标准自注意力中，位置 $i$ 的输出是所有位置 Value 的加权和，权重仅由内容点积 $q_i^\top k_j$ 决定：

$$z_i = \sum_{j=1}^{T} \alpha(x_i, x_j)\, v_j$$

注意到求和符号 $\sum_{j=1}^{T}$ **对顺序完全不敏感**！如果你把输入序列 `["dog", "bites", "man"]` 任意打乱成 `["man", "bites", "dog"]`，每个词算出来的上下文向量只是跟着原样换了位置，数值纹丝不动——这就是**置换等变性（Permutation Equivariance）**！

为了让模型感知“谁在前、谁在后、相距多远”，GPT-2 引入了第二张查表矩阵——**可学习的绝对位置嵌入** $W_P \in \mathbb{R}^{T_{\max} \times d}$，通过张量广播与词嵌入直接相加：

$$X = W_E[\text{input\_ids}] + W_P[0, 1, \dots, T-1] \in \mathbb{R}^{B \times T \times d}$$

> **延伸思考：为什么可以直接“相加”而不是“拼接（Concatenate）”？**
> 直觉上拼接似乎能避免语义信息与位置信息互相干扰，但高维空间（如 $d = 768$ 或 $1024$）中任意两个随机向量几乎正交。神经网络能够轻松在 768 维里自行划分出近似正交的语义子空间与位置子空间，相加既不增加下游投影矩阵维度，又允许词义与位置信息在第一层线性投影前就自由叠加。
> *(现代 LLaMA / Qwen 架构进一步演化出了 **RoPE 旋转位置编码**，把相对位置信息以复数旋转的方式直接注入注意力层的 $Q$ 和 $K$ 中，拥有更强的长上下文外推能力。)*

本章 §2.8 的完整输入张量流水线（`vocab = 50257, d = 256, max_length = 4, batch_size = 8`）：

```cpp
// inputs:           [8, 4]      (torch::kLong)
// token_embeddings: [8, 4, 256] (float32)
auto token_embeddings = token_embedding_layer->forward(inputs);
// pos_embeddings:   [4, 256]    (float32)
auto pos_embeddings   = pos_embedding_layer->forward(
    torch::arange(max_length, torch::kLong).to(device));
// 广播相加: [8, 4, 256] + [4, 256] -> [8, 4, 256]
auto input_embeddings = token_embeddings + pos_embeddings;
```

---

## 5. 编译与运行

```bash
# 确保已安装 libre2-dev 并下载 the-verdict.txt / encoder.json / vocab.bpe
./scripts/download-data.sh
./scripts/build.sh
./scripts/run.sh chapter02_text_data
```

关键验证点：
- `the-verdict.txt` 字符数 `20,479` → BPE Token 数 `5,145`（手写 `BpeTokenizer` 与 `torchtext` 逐 token 吻合）；
- Toy Embedding（`vocab=6, dim=3, seed=123`）第 0 行：`[0.3374, -0.1778, -0.1690]`；
- 最终输入嵌入张量形状：`[8, 4, 256]`。

---

## 本章核心小结

- **Byte-Level BPE** 把任意 UTF-8 字节流作为基础字母表（256 + 50,000 + 1 = 50,257），通过 `bytes_to_unicode()` 消除空白歧义，实现零 `<|unk|>` 且无损可逆。
- **滑动窗口右移一位** 让长度为 $T$ 的序列在单次前向中并发产生 $T$ 个自监督预测任务。
- **位置嵌入** 打破自注意力的置换等变性，使 `[B, T, D]` 张量同时编码“是什么词”与“在什么位置”。

现在，文本已经变成了规整的 `[B, T, D]` 连续浮点张量。下一章，我们将步入整个 Transformer 最闪耀的殿堂——**从第一性原理推导并编码多头因果自注意力机制**！
