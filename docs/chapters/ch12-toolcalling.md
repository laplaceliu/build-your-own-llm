# 第 12 章：Function Calling Agent — 工具协议、多轮执行循环与本地代理

> 对应代码工程：`chapters/chapter12_toolcalling/`（独立 CMake 工程，产出 3 个静态库 + 6 个可执行程序）

第 11 章的 NL → Bash 还是“一问一答”的静态文本生成。真正的 **AI Agent（智能体）** 必须能够**自主判断何时需要借助外部工具、按严格 Schema 输出结构化调用指令、把工具执行结果回灌给模型，再基于真实数据组织最终回答**！

本章用纯 C++17 + LibTorch 从零打造了一套完整的 **Function Calling（工具调用）Agent 工程体系**：基于 NousResearch Hermes 开源数据集（~58 MB / 8,995 组对话），实现了 **单一事实来源（Single Source of Truth）ChatML + Hermes 模板引擎**、**后缀停止词解码器**、**进程内多轮工具调度循环（`tool_dispatch`）**、**四维评测器（`tool_eval`）** 与 **兼容 OpenAI / 模拟 SSE 流式输出的 HTTP 代理服务（`tool_serve`）**。

---

## 本章目标与代码结构

```text
chapters/chapter12_toolcalling/
├── CMakeLists.txt                # 3 个静态库 + 6 个可执行程序
├── DATA.md                       # Hermes Function Calling 数据集说明
├── chat/
│   ├── chat_template.{h,cpp}     # 单一事实来源：Hermes + ChatML 渲染与 <tool_call> 解析（零 LibTorch 依赖）
│   ├── generator.{h,cpp}         # Pimpl 解码器：单次加载权重 + 后缀停止词 (stop_on)
│   ├── tools.{h,cpp}             # ToolRegistry + 2 个内置确定性工具 (股票/电影)
│   ├── dispatcher.{h,cpp}        # 多轮 Agent 调度循环 run_loop()
│   └── src/
│       ├── tool_chat.cpp         # 单轮调试 CLI
│       └── tool_dispatch.cpp     # 多轮 Agent CLI / REPL / --json / --tools 顺序测试
├── serve/src/tool_serve.cpp      # OpenAI 兼容 HTTP 服务（含 /v1/models 与模拟 SSE 流）
├── eval/src/tool_eval.cpp        # 4 维 C++ 评测器（valid_tc / correct_tool / correct_args / NL）
├── tools/src/
│   ├── tool_merge.cpp            # 合并 3 份原始 Hermes JSON（零 LibTorch 依赖，秒级编译）
│   └── tool_convert.cpp          # 多轮对话拍平为 Alpaca SFT 样本
└── scripts/                      # download / merge / convert / train-background / run
```

> **精妙的 CMake 解耦**：本章特意将 `chat_template.cpp` 拆成零 LibTorch 依赖的静态库 `toolcall_text_core`，让数据预处理工具 `tool_merge` 和 `tool_convert` 无需链接庞大的 LibTorch 即可秒级编译、零显存运行！

---

## 1. Agent 多轮工具调用协议与数据流

```mermaid
sequenceDiagram
    participant U as 用户 (User)
    participant D as C++ Dispatcher (run_loop)
    participant M as GPT-2 Medium (Generator)
    participant T as ToolRegistry (内置工具)

    U->>D: "What is the current stock price of Apple?"
    D->>M: 渲染 ChatML + <tools> Schema + user query
    M-->>D: <tool_call>{"name":"get_stock_price","arguments":{"company":"Apple"}}</tool_call>
    Note over D,M: 命中停止词 "</tool_call>" 立即截断!
    D->>D: extract_tool_call() 解析 JSON
    D->>T: registry.call("get_stock_price", {"company":"Apple"})
    T-->>D: {"company":"Apple","price":"$150.75"}
    D->>M: 追加 <tool_response>...</tool_response> 再次前向推理
    M-->>D: "The current stock price of Apple is $150.75."
    D->>U: 返回最终自然语言回答
```

### 1.1 单一事实来源模板（`chat_template.cpp`）

训练与推理哪怕差一个换行符，小参数模型的工具调用准确率都会暴跌。本章让离线数据转换（`tool_convert`）和在线推理（`tool_dispatch` / `tool_serve`）**共用同一个 `toolcall::render_full_prompt()`**：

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

工具执行结果严格按 Hermes 语料 100% 遵循的信封格式回灌：

```text
<tool_response>
{"content": {"company": "Apple", "price": "$150.75"}, "name": "get_stock_price"}
</tool_response>
```

> 注意：`<|im_start|>` 和 `<|im_end|>` 在 GPT-2 BPE 中并未新增特殊 token ID，而是直接作为普通 ASCII 字符串切词参与训练与推理。

### 1.2 三重后缀停止词（`stop_on`）防御越权幻觉

在 `Generator::generate()` 中，每生成一个新 token 都会检查已生成文本末尾是否命中以下 3 个停止词：

1. **`</tool_call>`**：JSON 调用体一闭合就立刻停机，把控制权交回 C++ `ToolRegistry`；
2. **`<tool_response>`**：一旦模型忍不住自己开始“编造工具返回结果”，立即截断并标记 `model_overstepped = true`；
3. **`<|im_end|>`**：防止模型回答完毕后继续自说自话编造下一轮 `user` 对话。

### 1.3 `ToolRegistry`：成对注册与容错恢复

- **杜绝“幽灵工具”**：`register_tool(ToolDef, handler)` 要求工具描述 Schema 与 C++ 回调函数成对注册；
- **异常不崩溃**：工具执行抛异常或模型幻觉出未注册工具名时，`registry.call()` 捕获异常并返回 `{"error": "...", "available": [...]}` 回灌给模型，让 Agent 有机会在下一轮自行纠错；
- **2 个内置确定性工具**（Schema 逐字节取自 Hermes 真实样本族）：
  - `get_stock_price(company)`：返回 Apple (`$150.75`)、Microsoft (`$210.22`)、Google (`$175.40`)、Amazon (`$185.50`)、Tesla (`$250.30`) 等价格；
  - `get_movie_details(title)`：返回 `Inception` (2010)、`The Dark Knight` (2008)、`Titanic` (1997) 详情，未收录影片抛错触发错误恢复链路。

---

## 2. 真实训练实验：数据量 13× 扩张带来的质变！

本章将 NousResearch 的 3 份 Hermes 数据集（`func-calling.json`、`func-calling-singleturn.json`、`glaive-function-calling-5k.json`，共 ~58 MB / 8,995 组对话）用 `tool_convert` 按每个 assistant 轮次拍平为标准 Alpaca SFT 样本（过滤掉超长 `> 2048` 字符的样本），同样**零修改调用第 10 章 `sft_train`** 进行微调！

### v1 vs v2 实测对比（RTX 4080 16 GB，GPT-2 Medium）

| 实验版本 | 拍平样本数 | 训练轮数 | Train Loss | Val Loss | 真实表现 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **v1（小样本）** | 406 ~ 1,261 条 | 3 epochs | `1.73 → 0.40` | `1.85 → 0.71` | **无法稳定闭合合法 `<tool_call>` JSON** |
| **v2（13× 扩量）** | **16,672 条** | **2 epochs** | **`0.06`** | **`0.06`** | **5/5 抽测工具名全中**，`</tool_call>` 精准触发，多轮闭环完全打通！ |

::: tip 核心实战启示：数据规模远胜盲目增加 Epoch
在 Function Calling 这种强结构化格式任务上，**13 倍高质量多样数据 × 2 轮** 碾压了 **1 倍数据 × 3 轮**！小数据多轮只会死记硬背，根本学不会泛化不同 `<tools>` Schema 的 JSON 槽位填充。
:::

### 显存极限挑战：为什么必须 `BATCH = 1`？

因为 `<tools>` JSON Schema 本身就很长，每条样本长度常常逼近 1024 token 上限。在 RTX 4080（可用 15.59 GiB）上的实测极限非常残酷：
- `BATCH = 4`：22 秒即冲到 14.8 GiB **OOM**；
- `BATCH = 2`：约 20 步冲到 14.6 GiB **OOM**；
- **`BATCH = 1`**：显存峰值稳定在 **~11 GiB**（配合 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），是 16 GB 显存上唯一稳定的批次大小！

---

## 3. 令人警醒的发现：85.7% 位置偏置（Positional Bias）

在深入排查工具选错案例时，我们统计了整个 Hermes 训练语料，发现一个惊人的分布偏差：**高达 85.7% 的被调用工具都排在 `<tools>` 列表的第一个位置**！

结果 355M 的 GPT-2 Medium 学到了一个“偷懒捷径”——优先调用第一个工具。本章专门在 `tool_dispatch` 中设计了 **`--tools` 重排实验开关**，让你亲眼验证位置偏置的影响：

```bash
# 把 get_movie_details 调到第一位再问电影问题
./scripts/run.sh chat \
  --tools get_movie_details,get_stock_price \
  --query 'Can you tell me about the movie "Inception"?'
```

要彻底根除这种偏置，工业界会在数据预处理阶段对 `<tools>` 列表执行**随机打乱（Tool Order Shuffling）**，迫使模型真正阅读工具 `description` 而非记忆位置！

---

## 4. 四维评测与 OpenAI 兼容 Agent 服务（`tool_eval` & `tool_serve`）

### 4.1 `tool_eval` 四维指标（无需执行真实工具）

1. **`valid_tc`**：期望调用工具时，输出包含合法 `<tool_call>{...}</tool_call>` 且含 `name` 字段；
2. **`correct_tool`**：预测的工具名 `name` 与金标准完全一致；
3. **`correct_args`**：预测的 `arguments` JSON **键集合** 与金标准完全匹配；
4. **`natural_language`**：期望直接自然语言回答时，未误触发工具调用。

### 4.2 `tool_serve`：接入 IDE / 客户端的 OpenAI 代理服务

`serve/src/tool_serve.cpp` 复用第 10 章的 `http_util.h`，默认监听 **8081** 端口，提供 3 个端点：
- `GET /health`
- `GET /v1/models`：返回 `book-toolcall` 模型元数据（让 CodeBuddy / Pi 等 IDE 客户端通过配置探测）；
- `POST /v1/chat/completions`：内置 **8 KB 请求体防护**（超过即返回 HTTP 400 提示缩短系统提示词，防止撑爆 1024 上下文），服务端内部直接运行 `toolcall::run_loop()` 完成多轮工具调用，并支持 **`stream: true` 模拟 SSE 流式响应**（`Content-Type: text/event-stream` 输出 `chat.completion.chunk` + `data: [DONE]`）。

---

## 5. 编译、训练、多轮实战与服务启动

```bash
cd chapters/chapter12_toolcalling

# 1. 编译全部 6 个 C++ 可执行程序
./scripts/run.sh build

# 2. 下载、合并、拍平数据 & 下载权重
./scripts/run.sh download
./scripts/run.sh download-weights
./scripts/run.sh merge
./scripts/run.sh convert --max-len 2048 --shuffle

# 3. 后台微调（16GB 显卡务必使用 BATCH=1）
SIZE=medium EPOCHS=2 BATCH=1 ./scripts/train-background.sh

# 4. 多轮 Agent 对话（单次 / REPL / JSON 输出）
./scripts/run.sh chat --query "Hi, can you tell me the current stock price of Apple?"
./scripts/run.sh chat   # REPL 交互模式
./build/tool_dispatch --model data/toolcall-sft-medium.pth --size medium --json \
  --query "What is the stock price of Apple?"

# 5. 四维自动评测
./scripts/run.sh smoke
./scripts/run.sh eval --out logs/eval.json

# 6. 启动 OpenAI 兼容服务（8081 端口）并测试流式输出
./build/serve/tool_serve --model data/toolcall-sft-medium.pth --size medium --port 8081
curl --noproxy '*' -X POST http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"book-toolcall","stream":true,"messages":[{"role":"user","content":"What is the stock price of Apple?"}]}'
```

---

## 本章 C++ / LibTorch 工程避坑清单

1. **未训练模型生成非法 UTF-8 导致 `nlohmann::json::dump()` 抛异常**：随机 BPE token 序列可能把多字节 UTF-8 字符从中间劈开。`tool_eval.cpp` 序列化结果时必须指定 `nlohmann::ordered_json::error_handler_t::replace` 兜底。
2. **LibTorch `logits[0, -1]` 索引坑**：在 C++ 中逗号表达式不是多维切片！`generator.cpp` 改用显式安全的 `logits.slice(1, -1, logits.size(1))` 取最后一个时间步。
3. **纯英文语料限制**：Hermes 16,326 轮用户对话中**零中文样本**，因此评测冒烟集与演示提问必须使用英文。
4. **服务端并发锁**：与第 10 章相同，`tool_serve.cpp` 的多线程请求共享同一个 `Generator` 实例，高并发场景下需补充 `std::mutex` 保护推理临界区。
