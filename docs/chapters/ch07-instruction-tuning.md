# 第 7 章：指令微调 — GPT-2 Medium 355M、Alpaca 模板与 Ollama 自动评估

> 对应代码工程：`chapters/chapter07_instruction_tuning/`（可执行目标：`chapter07_instruction_tuning`）

第 6 章的分类微调只能回答固定的几个类别标签，而现代 ChatGPT / Claude 类助手需要能**听懂任意自然语言指令并生成完整回答**。本章将把模型升级到 **GPT-2 Medium（3.55 亿参数，1.52 GB 权重）**，实现经典的 **Alpaca 指令提示模板**、**动态批次填充与 `-100` 损失掩码**，并接入本地 **Ollama (`llama3`)** 对 110 条测试集回复进行自动化 0–100 打分评估！

---

## 本章目标与代码结构

```text
chapters/chapter07_instruction_tuning/
├── CMakeLists.txt          # 复用 ch2 BPE 与 ch5 safetensors 加载器
├── include/instruction.h   # ch7：Alpaca 模板、InstructionDataset、custom_collate_fn、extract_response
├── src/main.cpp            # 7.2 数据切分 -> 7.3 Collate 掩码 -> 7.5 加载 355M -> 7.6 微调 -> 7.8 Ollama 评分
└── data -> ../../data      # instruction-data.json & gpt2-medium.safetensors
```

---

## 1. 数据集与 Alpaca 指令提示模板（§7.2）

`data/instruction-data.json`（204 KB）包含 **1,100 条** 指令微调样本，每条包含 `instruction`、`input`（可为空）与 `output` 三个字段。按顺序切分为 **85% / 10% / 5%**：
- 训练集（`train`）：**935 条**（`batch_size = 8, drop_last = true` → **116 batches**）；
- 测试集（`test`）：**110 条**（14 batches）；
- 验证集（`val`）：**55 条**（7 batches）。

`ch7::format_input()` 将结构化 JSON 渲染为标准的 **Alpaca 提示模板**：

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Convert the active sentence to passive: 'The chef cooks the meal every day.'

### Input:
(当 input 字段为空时，整个 ### Input: 段落自动省略)

### Response:
The meal is cooked every day by the chef.
```

---

## 2. 动态批次填充与 `-100` 损失掩码（§7.3）

与第 6 章把全部短信统一补齐到全局最长（257）不同，指令数据的长度方差极大。为了不浪费显存和算力，`ch7::custom_collate_fn` 采用**按批次动态填充（Dynamic Batch Padding）**：每个 batch 只补齐到**当前 batch 内最长样本的长度**（例如不同 batch 形状动态变化为 `[8, 87]`、`[8, 67]`、`[8, 71]`），并设上限 `allowed_max_length = 1024`。

### 最核心的细节：保留第一个 `50256`，其余全部掩码为 `-100`！

构造自回归 `(inputs, targets)` 对时，如果把所有填充的 `50256`（`<|endoftext|>`）都算进交叉熵，模型会被海量无意义的 padding 梯度淹没；但如果把所有 `50256` 都掩掉，模型又**永远学不会何时停止输出**！

`custom_collate_fn` 的解法堪称教科书典范：

```mermaid
flowchart LR
    Raw["原始序列: [5, 6]<br/>batch_max_len = 6"] --> Pad["末尾补 1 个 EOS + 补齐 50256<br/>[5, 6, 50256, 50256, 50256, 50256]"]
    Pad --> In["inputs = item[:-1]<br/>[5, 6, 50256, 50256, 50256]"]
    Pad --> Tgt["targets = item[1:]<br/>[6, 50256, 50256, 50256, 50256]"]
    Tgt --> Mask["保留第 1 个 50256 (学习停机)<br/>第 2 个起全部替换为 -100<br/>[6, 50256, -100, -100, -100]"]
```

在单元测试（输入 `{0,1,2,3,4}`、`{5,6}`、`{7,8,9}`）中，`custom_collate_fn` 生成的张量与教材逐元素一致：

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

在 LibTorch 中计算交叉熵时，显式传入 `ignore_index(-100)`，被标记为 `-100` 的位置既不贡献损失值，也不计入求平均的分母：

```cpp
torch::nn::functional::cross_entropy(
    logits.flatten(0, 1),
    target_batch.to(logits.device()).flatten(),
    torch::nn::functional::CrossEntropyFuncOptions().ignore_index(-100));
```

§7.3 中的 `demo_cross_entropy()` 直接验证了这一数学性质：2 样本损失 `loss_1 = 1.1269`，追加第 3 个正常样本后 `loss_2 = 0.7936`，将第 3 个样本标签改为 `-100` 后 `loss_3 = 1.1269 == loss_1`！

---

## 3. 升级 GPT-2 Medium (355M) 与指令微调结果（§7.5 ~ §7.7）

1.24 亿参数的 GPT-2 Small 在复杂指令遵循上能力有限，因此本章启用 **GPT-2 Medium（355M）**：

| 超参数 | GPT-2 Small (Ch4–6) | GPT-2 Medium (Ch7) |
| :--- | :---: | :---: |
| `emb_dim` | 768 | **1024** |
| `n_layers` | 12 | **24** |
| `n_heads` | 12 | **16** |
| `drop_rate` / `qkv_bias` | `0.0` / `true` | `0.0` / `true` |
| 权重文件大小 | 548 MB | **1.52 GB** |

使用全量参数 `AdamW(lr = 5e-5, weight_decay = 0.1)` 训练 **2 个 Epoch**（RTX 4080 实测耗时约 **3–4 分钟**，全精度权重 + 梯度 + 优化器状态需 6 GB+ 显存）：

| 训练进度 | Train Loss | Val Loss | 验证集首条样本（主动转被动语态）生成对比 |
| :--- | :---: | :---: | :--- |
| **微调前** | `3.851` | `3.762` | 复读指令：`The chef cooks the meal every day. ### Instruction: ...` |
| **Ep 1 Step 000000** | `2.609` | `2.590` | 开始贴近 Alpaca 回答结构 |
| **Ep 1 Step 000005** | `0.930` | `1.095` | 损失断崖式下降 |
| **Ep 1 结束（Step 000115）** | `0.522` | `0.657` | 已经能较稳定遵循指令 |
| **Ep 2 结束（Step 000230）** | `0.373` | `0.674` | **完美回答**：`The meal is cooked every day by the chef.<|endoftext|>` |

微调完成后，程序对 110 条测试集执行贪心生成（`max_new_tokens = 256, eos_id = 50256`），通过 `ch7::extract_response()` 剥离提示词前缀与 `### Response:` 标记，输出至：
- `data/instruction-data-with-response.json`（含参考答案与模型回答）；
- `data/gpt2-medium355M-sft.pth`（微调权重检查点）。

测试集前 3 条实测示例：
1. 写一个比喻句 → `"The car is as fast as a cheetah."`（准确自然）
2. 哪种云通常会带来暴风雨？ → `"cumulus clouds"`（略微偏差，应为 cumulonimbus，与教材中 355M 模型表现一致）
3. 《傲慢与偏见》作者是谁？ → `"The author of 'Pride and Prejudice' is Jane Austen."`（完全正确）

---

## 4. 接入本地 Ollama (`llama3`) 自动打分（§7.8）

开放式指令生成无法像分类任务那样简单算精确匹配（Exact Match）。本章采用 **LLM-as-a-Judge** 思路，在 C++ 中通过 `query_ollama()` 调用本地 Ollama REST API（`http://localhost:11434/api/chat`），让 `llama3`（`temperature = 0, seed = 123, num_ctx = 2048`）对比参考答案与模型回复，逐条给出 **0–100 整数评分**：

```cpp
// 核心请求：--noproxy '*' 确保本机环回地址不经过外部 HTTP 代理
std::string cmd = "curl --noproxy '*' -s -X POST "
                  "-H 'Content-Type: application/json' "
                  "-d '" + payload + "' " + url;
```

若本机未启动 Ollama，程序会友好提示并跳过 §7.8，不影响前序微调与文件保存。

---

## 5. 编译与运行

```bash
./scripts/download-data.sh
./scripts/download-weights.sh medium     # 下载 1.52 GB GPT-2 Medium 权重
./scripts/start-ollama.sh --pull         # 可选：启动 Ollama 并拉取 llama3 (~4.7 GB)
./scripts/build.sh

# 运行指令微调（默认 2 个 Epoch；也可传入 [data_dir] [epochs]）
./scripts/run.sh chapter07_instruction_tuning
```

---

## 本章 C++ / LibTorch 避坑清单

1. **为什么保留第 1 个 `50256`？** 很多初学者会直接把 `targets == 50256` 全部置为 `-100`，结果模型微调完后变成“话痨”，一直喋喋不休直到撞上 `max_new_tokens` 才停。只掩码**第 2 个及以后**的 `50256`，模型才会准确学会在回答末尾吐出 `<|endoftext|>`。
2. **本机请求 Ollama 务必加 `--noproxy '*'`**：如果终端配置了 `HTTP_PROXY` / `ALL_PROXY`，`curl localhost:11434` 会把请求转发到代理服务器导致失败。
3. **`popen` + 单引号转义风险**：演示代码中的 `query_ollama()` 使用了 `curl ... -d '<payload>'`，当生成的文本中包含英文单引号 `'`（如 `Pride and Prejudice'`）时可能破坏 shell 引号。在生产 C++ 代码中建议使用 `libcurl` 或将 payload 通过临时文件 `--data-binary @file` 传递。
4. **参数化权重加载器**：为了兼容 124M（12 层 / 768 维）与 355M（24 层 / 1024 维），本章的 `load_gpt2_weights()` 动态读取 `gpt->trf_blocks->size()` 和 `gpt->tok_emb->weight.size(1)`，第 10 章将把它抽离为全书复用的 `gpt_sft_core`。
