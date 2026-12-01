# 第 2 章：处理文本数据 — 分词、BPE、滑动窗口与嵌入

> 对应代码工程：`chapters/chapter02_text_data/`（可执行目标：`chapter02_text_data`）

神经网络本质上是一台浮点矩阵乘法机，它看不懂人类字符串。本章将完整实现 LLM 的**文本输入流水线**：从最朴素的正则切词（`SimpleTokenizerV1/V2`）起步，亲手用 C++ 实现 GPT-2 字节级 BPE 分词器并与 `torchtext` 官方实现逐 token 交叉验证，再构建滑动窗口数据集（`GPTDataLoader`），最后通过 **Token 嵌入 + 绝对位置嵌入** 把离散 ID 变成可喂给 Transformer 的连续三维张量 `[batch, seq_len, emb_dim]`。

---

## 本章目标与代码结构

```text
chapters/chapter02_text_data/
├── CMakeLists.txt                       # 链接 LibTorch + RE2，定义 DATA_DIR
├── include/
│   ├── simple_tokenizer.h               # SimpleTokenizerV1 / SimpleTokenizerV2
│   ├── bpe_tokenizer.h                  # 手写 GPT-2 Byte-Level BPE 接口
│   └── torchtext_gpt2_bpe.h             # torchtext 官方 GPT2BPEEncoder 封装
├── src/
│   ├── main.cpp                         # 2.2 ~ 2.8 全流程实验 + 交叉验证
│   ├── bpe_tokenizer.cpp                # bytes_to_unicode / BPE 贪心合并实现
│   └── torchtext_gpt2_bpe.cpp           # 加载 encoder.json + vocab.bpe 到 torchtext
├── third_party/torchtext/               # 完整引入 pytorch/text 官方 GPT-2 BPE + RE2 源码
└── data -> ../../data                   # the-verdict.txt, encoder.json, vocab.bpe
```

完整数据流如下：

```mermaid
flowchart LR
    Raw["原始文本<br/>the-verdict.txt (20,479 字符)"] --> BPE["GPT-2 Byte-Level BPE<br/>词表 50,257 -> 5,145 tokens"]
    BPE --> SW["滑动窗口 GPTDataLoader<br/>inputs [B, T], targets [B, T]"]
    SW --> TE["Token Embedding<br/>[B, T] -> [B, T, D]"]
    Pos["Position IDs 0..T-1"] --> PE["Positional Embedding<br/>[T] -> [T, D]"]
    TE --> Add(("+ 广播相加"))
    PE --> Add
    Add --> Out["输入嵌入张量<br/>[B, T, D]"]
```

---

## 1. 从正则分词到特殊标记（`SimpleTokenizerV1` → `V2`）

我们使用 Edith Wharton 的短篇小说《The Verdict》（`data/the-verdict.txt`，共 **20,479 个字符**）作为入门语料。

### 1.1 `SimpleTokenizerV1`：词表建立与编解码

C++ 的 `std::regex` 不像 Python `re.split` 那样原生支持“带捕获组切分并保留分隔符”，因此在 `include/simple_tokenizer.h` 中我们手写了辅助函数 `re_split_capture()`：使用 `std::sregex_iterator` 交替收集匹配前子串与匹配本身，再用正则 `([,._?!"()']|--|\s)` 切分：

- 全文切分出 **4,690 个 token**；
- 去重排序后形成 **1,130 个词条** 的双向映射 `str_to_int_` / `int_to_str_`；
- 解码时先用空格拼接，再用正则 `\s+([,.:;?_!"()'])` 消除标点前的多余空格。

### 1.2 `SimpleTokenizerV2`：处理未登录词（OOV）与文档边界

`V1` 只要遇到词表外的新词（例如 `"Hello"`）就会在 `str_to_int_.at(s)` 处直接抛 `std::out_of_range`。`SimpleTokenizerV2` 继承 `V1` 并做出两项改进：

1. 将切分正则扩展为 `([,.:;?_!"()']|--|\s)`（补充冒号与分号）；
2. 在词表末尾追加两个特殊标记（词表增至 **1,132**）：
   - `<|endoftext|>`（ID `1130`）：分隔互不相关的文档，告诉模型不要跨文档延续上下文；
   - `<|unk|>`（ID `1131`）：兜底映射所有未知词。

---

## 2. 字节级 BPE 分词（GPT-2 核心算法）

用 `<|unk|>` 粗暴吞掉未知词会丢失大量信息。GPT-2 采用 **Byte-Level BPE（字节级字节对编码）**：把任意 UTF-8 文本先拆成 0–255 的字节流，再按训练好的合并优先级表（`vocab.bpe`）自底向上贪心合并高频相邻字节对，最终构成大小恰好为 **50,257** 的无 OOV 词表（256 基础字节 + 50,000 次合并 + 1 个 `<|endoftext|>`）。

### 2.1 手写 `ch2::BpeTokenizer` 的四步流程

在 `src/bpe_tokenizer.cpp` 中，整个编码过程分为四步：

1. **`bytes_to_unicode()` 映射表**：将 256 个原始字节映射到 256 个可打印 Unicode 字符（可打印 ASCII `33..126` 及 Latin-1 `161..172, 174..255` 保持自身；空格 `0x20`、换行等控制字节映射到 `U+0100` 起的新码位，例如空格 `0x20` → `Ġ`），确保 `vocab.bpe` 文件里不会出现换行/空格歧义。
2. **正则预切分（`split_words`）**：先按 GPT-2 正则把文本切成互不跨词合并的片段（如英文缩写 `'s / 't / 're`、带前导空格的词 ` ?[A-Za-z]+`、数字等）。
3. **贪心 BPE 合并（`bpe`）**：对每个片段拆成 Unicode 字符序列，每轮扫描所有相邻对 `(a, b)`，找出在 `bpe_ranks_` 中排名最小（即最先合并）的 pair，将片段内该 pair 全部合并，循环直至没有可合并对为止。
4. **特殊标记保护（`encode`）**：先按 `allowed_special`（如 `{"<|endoftext|>"}`）切开字符串，特殊标记直接查表映射为 `50256`，普通文本才走 BPE，避免 `<|endoftext|>` 被拆碎成普通字符！

以经典未知词 `"Akwirw ier"` 为例，BPE 会将其优雅地拆成 6 个子词，且解码后**无损还原**：

```text
"Akwirw ier" -> [33901, 86, 343, 86, 220, 959]
                ("Ak", "w", "ir", "w", " ", "ier")
```

整篇 `the-verdict.txt` 经 GPT-2 BPE 编码后得到恰好 **5,145 个 token**。

### 2.2 与官方 `torchtext::GPT2BPEEncoder` 交叉验证

为了验证手写 C++ 实现的工业级正确性，本章同时引入了 PyTorch 官方 `pytorch/text` 中的 `GPT2BPEEncoder`（依赖 Google `RE2` 库提供完整 Unicode 正则支持），并在 `main.cpp` 中对 `the-verdict.txt` 与测试句逐 token 对比：

- 在所有普通文本和整篇 5,145 token 的 `the-verdict.txt` 上，手写 `BpeTokenizer` 与 `torchtext` **100% 逐 token 一致**；
- 唯一差异出现在 `<|endoftext|>` 周围空格处理上（详见下方避坑清单）。

---

## 3. 滑动窗口构建训练样本（`GPTDataLoader`）

语言模型的自监督训练目标非常简洁——**输入前 $T$ 个 token，预测向右平移 1 位后的 $T$ 个目标 token**：

$$x = [t_i, t_{i+1}, \dots, t_{i+T-1}], \qquad y = [t_{i+1}, t_{i+2}, \dots, t_{i+T}]$$

单个窗口实际上同时提供了 $T$ 个预测任务：看 1 个词预测第 2 个，看前 2 个预测第 3 个，……，看前 $T$ 个预测第 $T+1$ 个。

`GPTDataLoader` 的核心滑动逻辑如下：

```cpp
for (size_t i = 0; i + max_length < token_ids.size(); i += stride) {
  std::vector<int64_t> in_row(token_ids.begin() + i, token_ids.begin() + i + max_length);
  std::vector<int64_t> tgt_row(token_ids.begin() + i + 1, token_ids.begin() + i + max_length + 1);
  input_rows_.push_back(std::move(in_row));
  target_rows_.push_back(std::move(tgt_row));
}
```

- 当 `stride = 1` 时（最大重叠），5,145 个 token 可切出 `5141` 条长度为 4 的样本，但相邻样本高度重复容易过拟合；
- 当 `stride = max_length` 时（无重叠），每个 token 仅被覆盖一次，也是第 5 章预训练默认采用的策略。

例如 `batch_size = 8, max_length = 4, stride = 4` 时，第一个 batch 的 `inputs` 与 `targets` 形状均为 `[8, 4]`（`torch::kLong`）：

```text
Inputs[0]:  [  40,  367, 2885, 1464]
Targets[0]: [ 367, 2885, 1464, 1807]
Inputs[1]:  [1807, 3619,  402,  271]
Targets[1]: [3619,  402,  271, 10899]
```

---

## 4. Token 嵌入与绝对位置嵌入

`torch::nn::Embedding(vocab_size, emb_dim)` 在数学上等价于对 one-hot 向量做线性投影，但在工程上是一张 $O(1)$ 查表矩阵 $W_E \in \mathbb{R}^{|V| \times d}$。

由于自注意力机制本身对序列顺序不敏感（置换不变性），GPT-2 采用**可学习的绝对位置嵌入** $W_P \in \mathbb{R}^{T_{\max} \times d}$，在输入 Transformer 前直接与 Token 嵌入广播相加：

$$X = W_E[\text{input\_ids}] + W_P[0, 1, \dots, T-1] \in \mathbb{R}^{B \times T \times d}$$

以本章 §2.8 为例（`vocab_size = 50257, output_dim = 256, max_length = 4, batch_size = 8`）：

```cpp
auto token_embedding_layer = torch::nn::Embedding(vocab_size, output_dim);
auto pos_embedding_layer   = torch::nn::Embedding(max_length, output_dim);

// inputs: [8, 4] (kLong) -> token_embeddings: [8, 4, 256]
auto token_embeddings = token_embedding_layer->forward(inputs);
// pos_ids: [4] (kLong)   -> pos_embeddings:   [4, 256]
auto pos_embeddings   = pos_embedding_layer->forward(
    torch::arange(max_length, torch::kLong).to(device));
// 广播相加 -> input_embeddings: [8, 4, 256]
auto input_embeddings = token_embeddings + pos_embeddings;
```

---

## 5. 编译与运行

```bash
# 确保已下载 the-verdict.txt、encoder.json 与 vocab.bpe，且已安装 libre2-dev
./scripts/download-data.sh
./scripts/build.sh
./scripts/run.sh chapter02_text_data
```

关键输出验证：
- `SimpleTokenizerV1` 词表大小：`1130`；`V2` 词表大小：`1132`；
- GPT-2 BPE 词表大小：`50257`，`the-verdict.txt` 编码长度：`5145`；
- Toy Embedding（`vocab=6, dim=3, seed=123`）第 0 行：`[0.3374, -0.1778, -0.1690]`，与 Python PyTorch 逐位一致；
- 最终 `input_embeddings` 形状：`[8, 4, 256]`。

---

## 本章 C++ / LibTorch 避坑清单

1. **忘记传 `allowed_special` 会静默切碎特殊标记**：调用 `tokenizer.encode(text)` 时如果不传 `{"<|endoftext|>"}`，程序不会报错，而是默默把 `<|endoftext|>` 拆成多个普通 token，导致后续指令微调和 EOS 早停彻底失效！
2. **`std::regex` 不支持 `\p{L}` / `\p{N}`**：手写 `BpeTokenizer` 用 `[A-Za-z]` / `[0-9]` 近似 GPT-2 的 Unicode 正则（英文语料与 `tiktoken` 完全一致）；处理多语言或复杂 Unicode 时应使用 `RE2`（即本章引入的 `torchtext` 后端）。
3. **特殊标记周边空格差异（`tiktoken` / 手写 vs `torchtext`）**：对 `"Hello, do you like tea? <|endoftext|> In..."`，手写实现与 `tiktoken` 保留了 `<|endoftext|>` 前的空格（`220, 50256, 554`），而 `torchtext` 会吞掉特殊标记两侧的空白并把后面的 `In` 变成带空格的 `ĠIn`（`50256, 818`）。全书后续章节统一采用与 `tiktoken` 一致的手写 `ch2::BpeTokenizer`。
4. **CPU 固定种子再迁移 GPU**：`nn::Embedding` 必须在 CPU 上 `manual_seed(123)` 构造完成后再 `.to(device)`，以保持与教材参考值严格对齐。
