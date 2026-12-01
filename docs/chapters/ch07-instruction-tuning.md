# 第 7 章：指令微调 — 从文档续写到听懂人类指令（GPT-2 Medium + Ollama 评估）

> 配套工程：`chapters/chapter07_instruction_tuning/`（可执行目标：`chapter07_instruction_tuning`）

如果你直接向一个刚预训练完的 GPT-2 提问：`"Convert the active sentence to passive: 'The chef cooks the meal every day.'"`，它大概率不会乖乖给你改写句子，而是顺着你的话继续往下编题目——`"2. Rewrite the following paragraph in past tense..."`！

这并不是模型“笨”，而是**预训练目标决定的本能**：预训练模型在海量网页上学的唯一任务就是**“文档续写”**，它根本不知道什么是“用户提问”、什么是“助手作答”。

**指令微调（Instruction Finetuning / SFT）** 正是把“续写机器”点化为“智能助手”的临门一脚。本章我们将底座升级为 **GPT-2 Medium（3.55 亿参数，1.52 GB 权重）**，深入剖析 SFT 中最核心的四大工程细节：

1. **为什么模型要升到 355M？**（指令遵循的涌现门槛与 FP32 显存账单）
2. **动态批次填充（Dynamic Batch Padding）如何节省大量无效算力？**
3. **`-100` 损失掩码精讲**：为什么必须保留第 1 个 `50256`，而把第 2 个起全部改成 `-100`？以及工业界常见的“是否掩码 Prompt 损失”深度权衡！
4. **如何接入本地 Ollama (`llama3`) 实现开放式回答的 LLM-as-a-Judge 自动化评分？**

---

## 本章代码地图

```text
chapters/chapter07_instruction_tuning/
├── CMakeLists.txt          # 复用 ch2 BPE 与 ch5 safetensors 加载器
├── include/instruction.h   # ch7：Alpaca 模板、InstructionDataset、custom_collate_fn、extract_response
├── src/main.cpp            # 数据切分 -> Collate 掩码验证 -> 加载 355M -> 2 轮 SFT -> Ollama 评分
└── data -> ../../data      # instruction-data.json & gpt2-medium.safetensors
```

---

## 1. Alpaca 指令模板：用固定格式对齐训练与推理

`data/instruction-data.json`（204 KB）收录了 **1,100 条**高质量英文指令样本，涵盖语法改写、分类、常识问答、翻译与创意写作。我们按顺序切分为 **85% 训练（935 条）/ 10% 测试（110 条）/ 5% 验证（55 条）**。

为了让模型清晰区分“任务描述”、“附加上下文”与“应当生成的回答”，`ch7::format_input()` 采用经典的 **Alpaca 提示模板**：

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Convert the active sentence to passive: 'The chef cooks the meal every day.'

### Input:
(当 input 字段为空时，整个 ### Input: 区块自动省略，避免出现空标题噪声)

### Response:
The meal is cooked every day by the chef.
```

> **一条贯穿全书第 7–13 章的铁律**：**推理时的模板格式（包括每一个空行、冒号和大小写）必须与训练时逐字节严格一致！** 微小的格式漂移会立刻把小参数模型推离分布外（OOD），导致回答质量断崖式下滑。

---

## 2. 核心难点深挖：动态批次填充与 `-100` 损失掩码

### 2.1 动态填充 vs 全局静态填充

第 6 章的短信分类把所有样本硬补到了全局最长 `257`。但在指令数据中，有的样本只有 35 个 token，有的长达 400 个 token——如果全局补到 1024，90% 的矩阵乘法全浪费在毫无意义的填充符上！

`ch7::custom_collate_fn` 改用**按批次动态填充（Dynamic Batch Padding）**：每个 Batch 内部单独计算本批最长样本长度 `batch_max_length`（并设上限 `allowed_max_length = 1024`），结果相邻批次的张量形状会自适应地动态变化（如 `[8, 87]`、`[8, 67]`、`[8, 71]`），大幅削减显存峰值与训练时间！

### 2.2 手算级拆解：为什么“留一掩多”如此精妙？

构造自回归 `(inputs, targets)` 时，假如本批有 3 条长度不一的样本：`[0, 1, 2, 3, 4]`、`[5, 6]`、`[7, 8, 9]`。`custom_collate_fn` 严格执行四步变换：

```mermaid
flowchart TD
    S1["1. 末尾追加 1 个 EOS (50256)<br/>[5, 6] → [5, 6, 50256]"] --> S2["2. 右侧补齐 50256 至 batch_max_len (6)<br/>[5, 6, 50256, 50256, 50256, 50256]"]
    S2 --> S3["3. 错位切分 inputs 与 targets<br/>inputs  = [5, 6, 50256, 50256, 50256]<br/>targets = [6, 50256, 50256, 50256, 50256]"]
    S3 --> S4["4. 扫描 targets：<br/>✅ 保留第 1 个 50256（教会模型何时停机！）<br/>🚫 第 2 个起全部替换为 -100（屏蔽无效梯度！）<br/>targets = [6, 50256, -100, -100, -100]"]
```

最终拼出的整个 Batch 张量（与单元测试逐位一致）：

```text
inputs:
  [0,     1,     2,     3,     4]
  [5,     6, 50256, 50256, 50256]
  [7,     8,     9, 50256, 50256]

targets:
  [1,     2,     3,     4, 50256]
  [6, 50256,  -100,  -100,  -100]
  [8,     9, 50256,  -100,  -100]
```

**思考两个如果：**
- **如果一个 `50256` 都不掩码**：短样本后面几十个 `50256 -> 50256` 都会参与交叉熵求平均，既稀释了有效回答的梯度，又把模型训成“疯狂输出结束符”的偏执狂；
- **如果把所有 `50256`（含第一个）全掩码成 `-100`**：模型在训练期间从未因为预测出 `<|endoftext|>` 获得正反馈，推理时将变成一个停不下来的话痨，永远生成到撞墙 `max_new_tokens` 才被迫截断！

而在 LibTorch 中，交叉熵通过 `ignore_index(-100)` 跳过全部 `-100` 位置——**既不累加它的损失，也不把它计入求均值的分母 $N$**：

```cpp
torch::nn::functional::cross_entropy(
    logits.flatten(0, 1),
    target_batch.to(logits.device()).flatten(),
    torch::nn::functional::CrossEntropyFuncOptions().ignore_index(-100));
```

§7.3 中的 `demo_cross_entropy()` 数值实证了这一点：2 个正常样本损失 `loss_1 = 1.1269`，加入第 3 个正常样本变为 `loss_2 = 0.7936`，把第 3 个标签改成 `-100` 后，损失精准还原为 **`loss_3 = 1.1269 == loss_1`**！

::: info 进阶探讨：要不要把 Prompt 指令部分也掩码成 `-100`？
你可能会注意到一个细节：在当前 `custom_collate_fn` 中，模板前缀 `Below is an instruction... ### Instruction: ...` 本身并没有被置为 `-100`，也会参与损失计算（全序列损失）。

**学术界与工业界的真实权衡（Shi et al., 2024 *Instruction Tuning With Loss Over Instructions*）**：
- **仅对 Response 算损失（Completion-only Loss）**：更聚焦生成答案本身，适合长上下文 + 短回答（如 RAG、长系统提示词）；
- **全序列算损失（本章做法）**：在指令微调数据量不大（如 935 条）且指令较短时，让模型同时拟合指令分布反而能起到类似轻量级持续预训练的正则效果，在多项基准上甚至略优于掩码指令的做法！
:::

---

## 3. 升级 GPT-2 Medium (355M)：显存账单与微调效果

1.24 亿参数的 GPT-2 Small 对复杂多步指令的理解力仍捉襟见肘，因此本章正式切换至 **GPT-2 Medium（355M：`emb_dim = 1024, n_layers = 24, n_heads = 16`，1.52 GB 权重）**。

### 先算一笔 FP32 全量微调显存账

以 3.55 亿参数全精度（FP32，每参数 4 字节）用 `AdamW` 训练为例，**还没算前向激活值**，仅静态常驻显存就需要：
- 模型权重：$355\text{M} \times 4\text{B} \approx 1.42\text{ GB}$
- 反向梯度：$355\text{M} \times 4\text{B} \approx 1.42\text{ GB}$
- AdamW 一阶矩 $m$ + 二阶矩 $v$：$2 \times 355\text{M} \times 4\text{B} \approx 2.84\text{ GB}$
- **静态合计 ≈ `5.68 GB`**，加上 24 层中间激活与 `[8, T, 50257]` 输出 logits，单卡需 **6.5 ~ 8 GB 显存**（这正是第 11、12 章长样本调小 `batch_size` 的理论依据！）。

### 2 轮指令微调实测结果（`AdamW(lr = 5e-5, weight_decay = 0.1)`，RTX 4080 约 3–4 分钟）

| 阶段 | Train Loss | Val Loss | 验证集第 0 题（主动转被动语态）生成对比 |
| :--- | :---: | :---: | :--- |
| **微调前（纯预训练）** | `3.851` | `3.762` | 复读并乱续写：`The chef cooks the meal every day. ### Instruction: ...` |
| **Ep 1 Step 000000** | `2.609` | `2.590` | 迅速适应 Alpaca 格式结构 |
| **Ep 1 Step 000005** | `0.930` | `1.095` | 损失骤降，回答逐渐成形 |
| **Ep 1 Step 000115** | `0.522` | `0.657` | 指令遵循趋于稳定 |
| **Ep 2 Step 000230** | `0.373` | `0.674` | **精准作答**：`The meal is cooked every day by the chef.<|endoftext|>` |

微调完成后，程序对 110 条测试集执行贪心生成（`max_new_tokens = 256, eos_id = 50256`），通过 `ch7::extract_response()` 剥离提示前缀与 `### Response:` 标记，导出至 `data/instruction-data-with-response.json` 与检查点 `data/gpt2-medium355M-sft.pth`。

测试集实测表现：
- 写比喻句 → `"The car is as fast as a cheetah."`（自然贴切）
- 《傲慢与偏见》作者 → `"The author of 'Pride and Prejudice' is Jane Austen."`（事实准确）
- 暴风雨云种 → `"cumulus clouds"`（略微偏差，应为 cumulonimbus，反映 355M 模型的知识边界）

---

## 4. 开放式生成的评测难题：LLM-as-a-Judge（本地 Ollama）

对于 `"写一个比喻句"` 这类开放题，传统的 Exact Match 或 BLEU 指标完全失灵——只要换个同义词得分就会暴跌。

本章采用当今大模型评测的主流范式 **LLM-as-a-Judge**：在 C++ 中通过 `query_ollama()` 调用本地 Ollama 服务（`http://localhost:11434/api/chat`），让能力更强的 `llama3`（8B）充当裁判，对照标准答案对我们的 355M 模型回复逐条给出 **0–100 整数打分**。

- **确定性控制**：请求 JSON 中固定 `options: {seed: 123, temperature: 0, num_ctx: 2048}`，尽量降低裁判模型自身的评分波动；
- **代理绕过**：`curl --noproxy '*'` 强制直连本机 `localhost:11434`，避免被终端 HTTP 代理劫持。

---

## 5. 编译与运行

```bash
./scripts/download-data.sh
./scripts/download-weights.sh medium     # 下载并校验 1.52 GB GPT-2 Medium 权重
./scripts/start-ollama.sh --pull         # 可选：启动 Ollama 并拉取 llama3 (~4.7 GB)
./scripts/build.sh

# 运行全流程（默认 2 个 Epoch；支持传入 [data_dir] [epochs]）
./scripts/run.sh chapter07_instruction_tuning
```

---

## 本章 C++ / LibTorch 工程避坑指南

1. **权重加载器参数化**：`load_gpt2_weights()` 必须动态读取 `gpt->trf_blocks->size()`（12 vs 24）与 `tok_emb->weight.size(1)`（768 vs 1024），切勿硬编码 Small 尺寸。
2. **shell 单引号转义风险**：演示版 `query_ollama()` 使用 `popen("curl ... -d '" + payload + "' ...")`，当模型生成的回复中恰好出现英文单引号 `'`（如 `'Pride and Prejudice'`）时可能破坏 shell 命令边界。生产 C++ 集成 HTTP 客户端建议使用 `libcurl` 或把 JSON 写入临时文件配合 `--data-binary @tmp.json`。
3. **验证集过拟合信号**：观察 Ep 1 (`0.657`) 到 Ep 2 (`0.674`)，验证损失已经触底微升而训练损失仍在急降——小规模指令集微调切忌盲目拉大 Epoch（通常 **2–3 轮** 即达甜点区），过度训练反而会损害通用能力（灾难性遗忘）。

至此，我们已经在 C++ 里跑通了预训练、分类微调和指令微调。但细心的读者可能已经发现：这三章的训练循环都还很“原始”——固定学习率、没有梯度防爆机制、每次微调都得存 1.5 GB 完整权重。接下来两章，我们将补齐现代大模型训练最关键的两块工程拼图：**第 8 章（训练稳定性工程化）**与 **第 9 章（LoRA 参数高效微调）**！
