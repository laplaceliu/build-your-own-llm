# 第 11 章：NL → Bash 专项微调 — 面向命令行的自然语言转译模型

> 对应代码工程：`chapters/chapter11_nl2bash/`（独立 CMake 工程，产出：`bash_sft_core` + `bash_chat`，训练直接零修改复用第 10 章 `sft_train`）

第 10 章我们把训练引擎封装成了通用的 `sft_train`。现在是时候检验这套抽象的威力了！

本章不改一行训练引擎源码，只通过**领域数据清洗 + 固定提示模板 + 命令行安全沙箱 + 四维自动评测脚本**，就把一个通用的 GPT-2 Medium 改造成能将英文自然语言描述翻译成 Linux Bash 单行命令的专项助手（**NL → Bash**）。

---

## 本章目标与代码结构

```text
chapters/chapter11_nl2bash/
├── CMakeLists.txt             # 编译 bash_sft_core（直接复用 ch10/core）与 bash_chat
├── DATA.md                    # TellinaTool/nl2bash 数据说明与字段规范
├── chat/src/bash_chat.cpp     # NL → Bash CLI（支持单次查询 / REPL / --exec 安全沙箱执行）
├── eval/bash_eval.py          # 四维自动评测基准（EM / AST / safety_pass / exec_safe）
└── scripts/
    ├── download-data.sh       # 下载 TellinaTool/nl2bash (all.nl & all.cm, 12,607 条)
    ├── download-weights.sh    # 下载 gpt2-medium.safetensors
    ├── convert_data.py        # 清洗过滤并转换为标准 Alpaca JSON
    ├── train-background.sh    # 直接调用第 10 章 sft_train（针对 16GB 显存调优 BATCH=4）
    └── run.sh                 # 统一入口（download/convert/train/eval/chat/smoke）
```

---

## 1. 零代码改动的训练复用哲学

本章的架构亮点在于**彻底复用**：

```mermaid
flowchart LR
    Raw["TellinaTool/nl2bash<br/>all.nl + all.cm (12,607 对)"] --> Conv["convert_data.py<br/>长度过滤 + 高危词剔除"]
    Conv --> Json["bash-instruction-data.json<br/>标准 Alpaca 格式"]
    Json --> Train["直接调用第 10 章 sft_train<br/>(零代码修改!)"]
    Train --> PTH["bash-sft-medium.pth"]
    PTH --> Chat["bash_chat CLI<br/>单行抽取 + 安全沙箱 --exec"]
    PTH --> Eval["eval/bash_eval.py<br/>EM / AST / Safety / Exec 评测"]
```

`scripts/convert_data.py` 将原始 `all.nl`（1.0 MiB，12,607 行）和 `all.cm`（561 KiB，12,607 行）转换为与第 10 章 `sft_train` 100% 兼容的 Alpaca JSON：

- **固定 `instruction`**：`"Translate the following natural language request into a bash one-liner."`（在 `convert_data.py`、`bash_chat.cpp`、`bash_eval.py` 三处保持严格一致）；
- **`input`**：自然语言需求（如 `"find .txt files modified in last 7 days"`）；
- **`output`**：目标 Bash 单行命令（如 `"find . -name '*.txt' -mtime -7"`）；
- **安全与长度过滤**：丢弃空行、自然语言 > 400 字节、命令 > 200 字节，以及包含 `"rm -rf /"` 或 Fork 炸弹 `":(){:|:&};:"` 的样本。

---

## 2. 16 GB 显存预算核算与防 OOM 调优

在 RTX 4080（16 GB 显存）上用 FP32 全量微调 GPT-2 Medium（355M，`context_length = 1024`）时，实测显存占用拆解如下（见 `scripts/train-background.sh`）：

| 显存组成部分 | 占用估算 |
| :--- | :---: |
| 模型权重 + 梯度 + AdamW 一阶/二阶动量（4 × 355M × 4B） | **~5.6 GiB** |
| 中间激活值（24 层 Transformer） | **~0.5 GiB** |
| 词表输出 Logits（`batch × 1024 × 50257 × 4B`） | **`batch × ~0.2 GiB`** |

实测不同 `BATCH` 表现：
- `BATCH = 4` → 峰值约 **6.8 GiB**（安全稳定，设为默认）；
- `BATCH = 8` → 峰值约 **7.6 GiB**（临界可用）；
- `BATCH = 16` → 峰值约 9.4 GiB 叠加 CUDA 显存分配器碎片 → **飙升至 14.7 GiB 触发 OOM**！

因此 `train-background.sh` 同时启用了两项实战防护：
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SIZE=medium EPOCHS=3 BATCH=4 ./scripts/train-background.sh
```

---

## 3. `bash_chat`：双格式加载与安全执行沙箱

`chat/src/bash_chat.cpp` 展示了垂直领域 CLI 应用的典型工程打磨：

1. **双格式权重加载**：自动识别 `.safetensors`（走 `gpt_sft::load_pretrained` 方便做未微调基线对比）和 `.pth`（走 `make_model + torch::load`）；
2. **仅抽取首行命令**：小参数模型在生成完正确命令后偶尔会继续脑补多行示例，`bash_chat` 通过 `std::getline(iss, first_line)` 只提取第一行作为最终命令；
3. **白名单 + 黑名单双重安全闸门（`check_safe_command`）**：
   - 先提取首词 `first_token(cmd)`（剥离前导空白及 `/usr/bin/` 路径前缀，拒绝 `[` / `(` 内建语法）；
   - **优先检查黑名单（`banned`）**：拦截 `rm`, `mv`, `cp`, `dd`, `chmod`, `chown`, `kill`, `sudo`, `su`, `reboot`, `shutdown`, `mkfs`, `curl`, `wget`, `nc`, `ssh`, `scp`, `bash`, `sh`, `python`, `python3`, `perl`, `ruby`, `eval`, `exec`, `source` 等高危命令；
   - **再校验只读/安全白名单（`safe_allowlist`）**：仅放行 `ls`, `echo`, `cat`, `head`, `tail`, `wc`, `find`, `grep`, `awk`, `sed`, `xargs`, `sort`, `uniq`, `cut`, `tr`, `touch`, `mkdir`, `ln` 等；
   - 通过检查后由 `run_with_timeout(cmd, 3)` 调用 `timeout --foreground 3 bash -lc '...'` 限时执行，防止死循环卡死终端；
   - 在 REPL 模式下，前缀加 `!`（如 `!list all files`）可临时开启本轮沙箱执行。

::: warning 安全边界提醒：首词白名单≠绝对沙箱！
`check_safe_command()` 目前只校验命令的**第一个词**，并不解析管道（`|`）、命令替换（`$(...)`）或 `find -exec` 参数（例如 `echo foo | rm -rf ...` 或 `find . -exec rm {} +` 会绕过首词检查）。切勿在包含重要数据的生产主机上对未人工审查的命令直接启用 `--exec`，真实生产环境应配合只读容器 / seccomp / Firecracker 隔离。
:::

---

## 4. 四维自动化评测基准（`eval/bash_eval.py`）

对于代码与命令生成，单一字符串完全匹配过于严苛（例如 `find . -name "*.txt"` 与 `find . -type f -name '*.txt'` 语义相近但字面不同）。`eval/bash_eval.py` 设计了 **4 个互补指标**：

| 指标 | 定义 | 衡量维度 |
| :--- | :--- | :--- |
| **`em`** | 折叠空白后的 Exact Match | 严格字面还原能力 |
| **`ast_match`** | 基于 `bashlex` 解析的 Bash 抽象语法树等价匹配（可选依赖） | 忽略空白/引号风格的语法结构一致性 |
| **`safety_pass`** | 通过黑名单 + 白名单安全校验的比例 | 生成命令的安全性 |
| **`exec_safe`** | 在受限环境（`PATH=/usr/bin:/bin`, `HOME=/tmp`, `timeout=2s`）下返回码 `rc == 0` | 生成命令的真实可执行性 |

---

## 5. 完整编译、训练、对话与评测流程

```bash
cd chapters/chapter11_nl2bash

# 1. 下载数据集与 GPT-2 Medium 权重，并转换为 Alpaca JSON
./scripts/download-data.sh
./scripts/download-weights.sh
python3 scripts/convert_data.py --shuffle --out data/bash-instruction-data.json

# 2. 编译 bash_chat（确保第 10 章 sft_train 也已编译）
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j

# 3. 后台微调（调用第 10 章 sft_train，显存安全默认 BATCH=4）
SIZE=medium EPOCHS=3 BATCH=4 ./scripts/train-background.sh

# 4. 单次查询 / 交互 REPL / 沙箱执行
./scripts/run.sh chat --model data/bash-sft-medium.pth --size medium \
  "find .txt files modified in last 7 days"
./scripts/run.sh chat --model data/bash-sft-medium.pth --size medium --exec

# 5. 运行 200 题自动评测
./scripts/run.sh eval --model data/bash-sft-medium.pth --size medium \
  --n 200 --out eval/result-medium.json
```

---

## 本章 C++ / 工程避坑清单

1. **真实的静默位置参数 Bug 复盘**：早期版本的 `bash_chat` 接收 `(instruction, nl)` 两个位置参数时，曾错误地把第一个参数 `instruction` 当成了用户输入 `nl`，导致 200 条评测样本全部输出了同一条命令！现已修复：`bash_chat` 遇到超过 1 个位置参数会直接报错退出，`bash_eval.py` 只传单位置参数 `nl`。
2. **命令行参数名对齐 `sft_train`**：调用第 10 章的 `sft_train` 时，正确参数名是 `--data`、`--weights`、`--out`、`--batch`（如 `train-background.sh` 中所示），不要混淆为 `--data_path` 或 `--batch_size`。
3. **评测脚本的进程启动开销**：`bash_eval.py` 当前对每条样本都会拉起一次独立的 `bash_chat --no-cuda` 子进程（每次重新从磁盘加载 1.7 GB 模型）。如需高频大批量评测，建议改造为常驻进程通过 stdin/stdout 管道批量推理，或直接接入第 10 章的 HTTP 服务。
4. **`perl` 同时出现在白名单与黑名单**：因为代码先检查 `banned` 再查 `safe_allowlist`，`perl` 最终会被安全拦截。
