# 第 12 章：Function Calling Agent — 从文本生成到多轮工具调用状态机

> 配套工程：`chapters/chapter12_toolcalling/`（独立 CMake 工程，产出 3 个静态库 + 6 个可执行程序）

直到第 11 章，我们的模型都还困在一个封闭的盒子里：它无法查询此刻苹果公司的实时股价，无法检索最新电影数据库，也无法与外部世界发生交互。哪怕你把训练语料扩充十倍，静态权重永远无法记住训练截止日之后发生的事情。

**Function Calling（工具调用）** 把大语言模型从“静态知识库”蜕变为真正的 **AI Agent（智能体）**：模型不再硬背世界上的每一条动态事实，而是学会**阅读工具说明书（Schema）→ 决定何时停下来求助外部工具 → 输出严格结构化的 JSON 调用请求 → 消化真实返回值 → 组织最终自然语言答复**。

本章将用纯 C++17 + LibTorch 带你走完构建现代 Agent 系统的全部关键工程环节，并深度复盘我们在真实训练中踩出的两条极具价值的实证规律：
1. **数据规模的相变现象**：为什么 1,200 条数据训 3 轮全军覆没，扩到 16,672 条只训 2 轮就骤降至 `val_loss = 0.06`、实现 5/5 全中？
2. **85.7% 位置偏置（Positional Bias）陷阱**：如何用实验把小模型的“偷懒捷径”当场抓现行，并从根源消除它？

---

## 本章代码地图

```text
chapters/chapter12_toolcalling/
├── CMakeLists.txt                # 3 个静态库（含零 LibTorch 文本库）+ 6 个可执行程序
├── DATA.md                       # NousResearch/hermes-function-calling-v1 语料说明
├── chat/
│   ├── chat_template.{h,cpp}     # 单一事实来源：Hermes + ChatML 渲染与 <tool_call> 解析
│   ├── generator.{h,cpp}         # Pimpl 解码引擎：单次加载模型 + 后缀停止词 (stop_on)
│   ├── tools.{h,cpp}             # ToolRegistry + 2 个内置确定性工具 (股票/电影)
│   ├── dispatcher.{h,cpp}        # 进程内多轮 Agent 状态机 run_loop()
│   └── src/
│       ├── tool_chat.cpp         # 单轮推理调试工具
│       └── tool_dispatch.cpp     # 多轮 Agent CLI / REPL / --json / --tools 重排实验
├── serve/src/tool_serve.cpp      # OpenAI 兼容代理服务（含 /v1/models 与模拟 SSE 流式输出）
├── eval/src/tool_eval.cpp        # 进程内单次加载的 4 维 C++ 评测器
├── tools/src/
│   ├── tool_merge.cpp            # 合并 3 份原始 Hermes JSON（零 LibTorch 依赖）
│   └── tool_convert.cpp          # 多轮对话轨迹拍平为 Alpaca SFT 样本（零 LibTorch 依赖）
└── scripts/                      # download / merge / convert / train-background / run
```

> **值得借鉴的 CMake 模块边界设计**：本章刻意把 `chat_template.cpp` 拆为**零 LibTorch 依赖**的静态库 `toolcall_text_core`。于是离线清洗工具 `tool_merge` 和 `tool_convert` 编译只需 2 秒、运行零显存，同时又与在线推理程序共享**同一份 C++ 模板渲染代码**！

---

## 1. Agent 控制循环：本质是一个确定性状态机

把神秘的“AI Agent”拆开看，它其实就是一个围绕 LLM 运转的经典 **Thought/Action/Observation 循环**：

```mermaid
sequenceDiagram
    participant U as 用户 (User)
    participant Loop as C++ Dispatcher (run_loop)
    participant LLM as GPT-2 Medium (Generator)
    participant Reg as ToolRegistry (外部工具)

    U->>Loop: "Hi, can you tell me the current stock price of Apple?"
    Loop->>LLM: 渲染 ChatML + <tools> Schema + user query
    LLM-->>Loop: <tool_call>{"name":"get_stock_price","arguments":{"company":"Apple"}}</tool_call>
    Note over Loop,LLM: 命中后缀停止词 "</tool_call>" 立即截断生成!
    Loop->>Loop: extract_tool_call() 解析 JSON (含未闭合容错)
    Loop->>Reg: registry.call("get_stock_price", {"company":"Apple"})
    Reg-->>Loop: {"company":"Apple","price":"$150.75"}
    Loop->>LLM: 追加 <tool_response>...</tool_response> 再次调用模型
    LLM-->>Loop: "The current stock price of Apple is $150.75."
    Note over Loop,LLM: 未检测到 <tool_call>，循环收敛结束!
    Loop->>U: 返回最终自然语言答复
```

### 1.1 单一事实来源（Single Source of Truth）模板与多轮轨迹拍平

在 Function Calling 任务中，训练和推理哪怕多一个空格、少一个换行，355M 模型输出的 JSON 括号就可能彻底错乱。本章强制 `tool_convert`（离线造数据）与 `dispatcher` / `tool_serve`（在线推理）调用同一个 `toolcall::render_full_prompt()`：

```text
<|im_start|>system
{optional system text}
<tools>
[
  {
    "description": "Get the current stock price of a company",
    "name": "get_stock_price",
    "parameters": { ... }
  }
]
</tools>
<|im_end|>
<|im_start|>user
Hi, can you tell me the current stock price of Apple?
<|im_end|>
<|im_start|>assistant
```

**如何把一条多轮对话变成第 10 章 `sft_train` 能吃进去的训练样本？**
`tool_convert.cpp` 采用**多轮轨迹拍平（Multi-Turn Trajectory Flattening）**：假设一条 Hermes 对话包含 2 个 assistant 回复（第 1 轮发起 `<tool_call>`，第 2 轮阅读 `<tool_response>` 后给出自然语言答案），转换器就将其拆成 **2 条独立的 Alpaca 样本**：
- 样本 1：`instruction = [system + user]` → `output = <tool_call>{...}</tool_call>`
- 样本 2：`instruction = [system + user + assistant(tool_call) + tool(<tool_response>...)]` → `output = 最终自然语言回答`

这样不改第 10 章 `sft_train` 一行代码，模型就能同时学会“什么时候该调工具”以及“拿到工具结果后该怎么总结回答”！

### 1.2 三重后缀停止词（`stop_on`）：截断越权幻觉

为什么只靠 `<|endoftext|>` 不够？因为模型在多轮样本上见过 `<tool_call>...</tool_call>` 后面紧跟着 `<tool_response>...`，如果不强行拦住它，它很容易**替工具自己编造一个假返回结果**！

`Generator::generate()` 每吐出一个新 Token 就解码后缀，精准拦截三个关键边界词：
1. **`</tool_call>`**：调用 JSON 一闭合，立刻叫停解码，把执行权交回 C++ `ToolRegistry`；
2. **`<tool_response>`**：一旦模型越权试图自己捏造工具输出，当场截断并置位 `model_overstepped = true`；
3. **`<|im_end|>`**：防止回答完毕后继续自己扮演 `user` 自问自答。

### 1.3 `ToolRegistry`：成对注册与异常自愈机制

- **杜绝“幽灵工具”**：`register_tool(ToolDef, fn)` 强制工具说明书（JSON Schema）与 C++ 执行函数成对注册，避免提示词里承诺了某个工具、代码里却忘了实现；
- **错误回灌自愈**：当模型传错参数、查询未收录电影（如 `get_movie_details` 仅收录 `Inception / The Dark Knight / Titanic`）或幻觉出不存在的工具名时，`registry.call()` 绝不让进程崩溃，而是捕获异常并返回 `{"error": "...", "available": [...]}` 作为 `<tool_response>` 回灌给模型，让它在下一轮有机会自行纠错或如实告知用户！

---

## 2. 真实训练复盘：微缩版 Scaling Law 与 `BATCH = 1` 显存极限

我们将 NousResearch 的 3 份 Hermes 原始语料（`func-calling.json`、`func-calling-singleturn.json`、`glaive-function-calling-5k.json`，共 ~58 MB / 8,995 组对话）合并拍平并过滤掉超长（`> 2048` 字符）样本，送入第 10 章 `sft_train`。

### 2.1 数据量 13× 扩张带来的质变（RTX 4080 16 GB，GPT-2 Medium）

| 实验版本 | 拍平样本数 | Epochs | Train Loss | Val Loss | 真实端到端表现 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **v1（小样本）** | 406 ~ 1,261 条 | 3 | `1.73 → 0.40` | `1.85 → 0.71` | ❌ JSON 频繁缺括号、字段错乱，无法打通多轮闭环 |
| **v2（13× 扩量）** | **16,672 条** | **2** | **`0.06`** | **`0.06`** | ✅ **5/5 抽测工具名全中**，`</tool_call>` 精准触发，多轮闭环流畅通过！ |

::: tip 极其宝贵的实战法则：多样化数据量 ≫ 重复刷 Epoch
在 Function Calling 这种既考格式严谨度又考 Schema 泛化能力的任务上，**用 1,000 条数据反复刷 10 轮只会让模型死背那几个函数名**；把多样化数据扩充到 1.6 万条，哪怕少训 1 轮，验证损失直接从 `0.71` 断崖跌到 `0.06`，泛化能力发生质的跃迁！
:::

### 2.2 为什么在 16 GB 显卡上只能设 `BATCH = 1`？

相比第 11 章短小精悍的 Bash 命令，本章每条样本头部都背着一大段 `<tools>` JSON Schema，序列长度经常直逼 `1024` 上限。在 RTX 4080（可用显存 15.59 GiB）上的真实压测极其惨烈：
- `BATCH = 4`：开训仅 22 秒冲到 14.8 GiB **OOM**；
- `BATCH = 2`：跑到第 ~20 步冲到 14.6 GiB **OOM**；
- **`BATCH = 1`**：显存峰值稳稳压在 **~11 GiB**（配合 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），全程稳健跑完！

---

## 3. 揪出隐形杀手：85.7% 位置偏置（Positional Bias）

在测试内置的两个工具（`get_stock_price` 与 `get_movie_details`）时，我们观察到一个反常现象：有时问电影问题，模型竟莫名其妙去调排在前面的股票工具！

顺藤摸瓜统计完整个 Hermes 语料后，真相大白：**在原始训练数据里，高达 85.7% 的目标调用工具恰好排在 `<tools>` 数组的第 0 个位置！** 于是 355M 的模型偷了个大懒——没认真读每个工具的 `description`，而是偷偷学了一条“无脑选第一个工具”的捷径！

`tool_dispatch` 特意提供了 **`--tools` 工具重排诊断开关**，让你亲手复现并检验模型是否真的读懂了工具语义：

```bash
# 调换两个工具在 <tools> 中的注册顺序，检验位置偏置
./scripts/run.sh chat \
  --tools get_movie_details,get_stock_price \
  --query 'Can you tell me about the movie "Inception"?'
```

**治本之道**：在数据转换阶段（`tool_convert`），对每条样本的 `<tools>` 数组执行**随机洗牌（Tool-Order Shuffling）**，彻底打碎“位置与调用概率”的虚假相关性，逼迫模型真正靠语义理解选择工具！

---

## 4. 四维评测与支持模拟 SSE 流式的 OpenAI 服务

### 4.1 进程内高速评测（`eval/src/tool_eval.cpp`）

吸取第 11 章每次拉起子进程重复加载模型的教训，`tool_eval` 在 C++ 进程内**只加载一次权重**，从 4 个正交维度批量评估模型（无需真实执行外部工具）：
1. **`valid_tc`**：应调用工具时，输出是否包含合法可解析的 `<tool_call>{...}</tool_call>` 及 `name`；
2. **`correct_tool`**：预测工具名是否精准命中；
3. **`correct_args`**：预测参数 JSON 的 **键集合（Key Set）** 是否与金标准一致；
4. **`natural_language`**：不需要调工具时，是否克制住没有乱触发 `<tool_call>`。

### 4.2 `tool_serve`：接入 IDE / 客户端的代理服务与 SSE 协议

`serve/src/tool_serve.cpp` 复用第 10 章的 `http_util.h`（默认监听 **8081** 端口），针对真实 IDE 客户端（如 CodeBuddy / Pi）做了三项实战增强：
1. **新增 `GET /v1/models`**：返回 `book-toolcall` 模型元数据，让第三方客户端的配置探活顺利通过；
2. **8 KB 请求体熔断**：检测 `req.body.size() > 8192` 立刻返回 HTTP 400 并友好提示缩短 System Prompt，避免超长上下文挤爆 GPT-2 的 1024 窗口；
3. **内置多轮闭环 + 模拟 SSE 流式响应**：服务端内部执行完整 `run_loop()` 屏蔽中间工具调用细节；当请求携带 `"stream": true` 时，返回标准 `Content-Type: text/event-stream` 事件流（`data: {"object":"chat.completion.chunk",...}\n\n` + `data: [DONE]\n\n`）。

---

## 5. 完整编译、训练、多轮实战与服务启动

```bash
cd chapters/chapter12_toolcalling

# 1. 编译全部 6 个 C++ 目标
./scripts/run.sh build

# 2. 下载、合并、拍平数据 & 下载权重
./scripts/run.sh download
./scripts/run.sh download-weights
./scripts/run.sh merge
./scripts/run.sh convert --max-len 2048 --shuffle

# 3. 后台微调（16 GB 显卡务必使用 BATCH=1）
SIZE=medium EPOCHS=2 BATCH=1 ./scripts/train-background.sh

# 4. 多轮 Agent 对话（单次 / REPL / 机器可读 JSON）
./scripts/run.sh chat --query "Hi, can you tell me the current stock price of Apple?"
./scripts/run.sh chat   # REPL 交互
./build/tool_dispatch --model data/toolcall-sft-medium.pth --size medium --json \
  --query "What is the stock price of Apple?"

# 5. 四维自动评测
./scripts/run.sh smoke
./scripts/run.sh eval --out logs/eval.json

# 6. 启动 OpenAI 兼容 Agent 服务（8081 端口）并测试 SSE 流式响应
./build/serve/tool_serve --model data/toolcall-sft-medium.pth --size medium --port 8081
curl --noproxy '*' -X POST http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"book-toolcall","stream":true,"messages":[{"role":"user","content":"What is the stock price of Apple?"}]}'
```

---

## 本章 C++ / LibTorch 工程避坑指南

1. **未训练模型的“半截 UTF-8 崩溃”**：随机 BPE token 序列经常把一个 3 字节 UTF-8 字符从中间切开，直接调用 `nlohmann::json::dump()` 会抛 `type_error.316` 异常导致评测中断！`tool_eval.cpp` 专门传入 `nlohmann::ordered_json::error_handler_t::replace` 优雅替换为 `` 兜底。
2. **C++ 逗号运算符大坑（`logits[0, -1]`）**：在 Python 里 `logits[0, -1]` 是二维切片，但在 C++ 中逗号是**逗号运算符**——`0, -1` 求值结果只是 `-1`，彻底改变了切片语义！`generator.cpp` 改用显式无歧义的 `logits.slice(1, -1, logits.size(1))` 取最后时间步。
3. **纯英文语料边界**：Hermes 16,326 轮用户提问中中文为 0，因此冒烟测试与演示必须使用英文。
4. **多线程共享 `Generator` 互斥锁**：与第 10 章一致，线上高并发部署 `tool_serve` 时务必为 `run_loop` 加上互斥锁或单推理队列保护。

我们的模型如今已经会对话、会写 Bash、会调工具。最后一章，让我们向当代人工智能最激动人心的珠峰发起冲锋——**让模型学会“先思考、再作答”，亲手用 C++ 实现 Test-Time Scaling 与 DeepSeek-R1 同款的 GRPO 强化学习推理模型！**
