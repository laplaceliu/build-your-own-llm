# chapter12_toolcalling

自然语言 → Function Calling / Tool Use 的最小 SFT 项目（**全 C++ / libtorch 实现**）。

> 在 chapter11_nl2bash（自然语言 → bash）之上，加一个 Hermes XML 风格的工具调用能力。

## 背景

Function calling 是 LLM 当下的核心能力之一。但主流实现（OpenAI Function Calling、Anthropic Tool Use）都是闭源 API。我们用同一套 GPT-2 backbone（与 `chapter11_nl2bash` 共享）训一个能生成 `<tool_call>{...}</tool_call>` 的小模型，跑通整个 SFT 闭环。

**关键认知**：模型本身不执行函数。Function calling 本质是"在特定 trigger 下输出结构化文本 + 客户端 dispatcher 解析执行 + 回喂"的循环。

## 设计取舍

| 决策 | 选择 | 理由 |
|---|---|---|
| Chat template | Hermes XML（`<tool_call>` / `<tool_response>`） | 不用特殊 token，纯 ASCII，BPE 友好；JSON 比 XML 容错差（多/少一个引号就炸） |
| 唯一模板源 | `chat/chat_template.{h,cpp}` | 训练数据生成与推理渲染共用同一份 C++ 代码，1 字节都不能差 |
| 多轮处理 | **C++ dispatcher**（`tool_dispatch`） | 模型只加载一次，多轮循环进程内完成；不需要每轮 spawn 子进程 + 写临时文件 |
| 数据格式 | **Hermes → Alpaca 拍平**（`tool_convert`） | 多轮对话中每个 assistant turn 是一条训练样本（history → assistant response） |
| 训练 | 复用 `chapter10_serving/train/sft_train` | 一字不改 C++ 训练代码 |
| 推理 | `tool_chat`（单轮 worker） / `tool_dispatch`（多轮） | 同一套 `chat/generator`（贪心解码 + stop 串） |

## 数据 + 权重 一站式下载

```bash
cd chapter12_toolcalling
./scripts/run.sh download          # 拉 NousResearch/hermes-function-calling-v1 (~58 MB)
./scripts/run.sh download-weights  # 拉 gpt2-medium.safetensors (~1.4 GiB)
./scripts/run.sh merge             # 合并 data/raw/*.json（可选，merge 后 convert 读 all-merged.json）
./scripts/run.sh convert           # Hermes JSON → Alpaca JSON (data/toolcall-data.json)
```

镜像切换（与 chapter11_nl2bash 同约定）：

| 变量 | 取值 | 说明 |
|---|---|---|
| `HF_MIRROR` | `hf-mirror` (默认) | 中国大陆加速，~10 MB/s |
| `HF_MIRROR` | `huggingface` | HF 官方，需海外网络 |
| `ALL_PROXY` | `socks5h://host:port` | 走代理（如 `localhost:30000`）|

## 构建

```bash
./scripts/run.sh build
```

产物（`build/`）：

| 二进制 | 角色 |
|---|---|
| `tool_chat` | 单轮 worker：prompt in → text out（`--json` 输出 text/stopped_on/elapsed_sec） |
| `tool_dispatch` | 多轮 Function Calling dispatcher（工具执行 + 回喂 + REPL） |
| `tool_eval` | 4 维评分评测 |
| `tool_convert` | Hermes 多轮 → Alpaca 单条 |
| `tool_merge` | 合并 `data/raw/*.json` |

## 训练

```bash
SIZE=medium EPOCHS=3 BATCH=1 ./scripts/train-background.sh
# 输出: data/toolcall-sft-medium.pth  (~1.6 GB)
```

> 训练参数与 `chapter11_nl2bash` 相同，但显存预算不同：工具描述拉长序列后，
> batch=2/4 实测 OOM（15.59 GiB 卡上分别占到 14.6/14.8 GiB），batch=1 峰值 ~11 GiB 才稳。

## 推理

### CLI 多轮 dispatcher
```bash
./scripts/run.sh chat --query "Hi, can you tell me the current stock price of Apple?"
./scripts/run.sh chat --query "Can you tell me about the movie \"Inception\"?"
# --tools 按给定顺序重排注册表（教程 12.2 TIP 的位置偏置实验）
./scripts/run.sh chat --tools get_movie_details,get_stock_price --query "Can you tell me about the movie \"Inception\"?"
```

### REPL
```bash
./scripts/run.sh chat
# 输入 "What is the stock price of Apple?"、"Convert 100 USD to JPY." 等，回车得到答案
# 输入 quit 退出
```

### 评测
```bash
./scripts/run.sh eval --out logs/eval.json
# 4 个维度的命中率：
#   valid_tc         期望 tool_call 时，输出含合法 <tool_call>{...}</tool_call>
#   correct_tool     工具名一致
#   correct_args     arguments JSON keys 一致（值不查）
#   natural_language 期望自然语言时，输出不含 tool_call
```

## smoke 验证（不需训练权重）

```bash
./scripts/run.sh build
./scripts/run.sh smoke
# 用预训练 gpt2-medium + 12 条手写 prompt 跑一遍
# 期望：模型输出接近乱码但流程跑通（不崩、JSON 解析正常）
```

## 架构图

```
┌──────────────────────────────────────────────────────────┐
│  用户: "What is the stock price of Apple?"               │
│         ↓                                                │
│  chat/dispatcher.cpp (tool_dispatch):                    │
│    1. render_full_prompt (chat/chat_template.cpp)        │
│       <|im_start|>system + <tools> + user/assistant/tool │
│    2. Generator::generate(prompt, stop 串)               │
│         ↓                                                │
│  chat/generator.cpp:                                     │
│    BPE encode → GPT-2 → argmax → decode                  │
│    (命中 </tool_call> / <|im_end|> 立即返回)              │
│         ↓ {"text": "<tool_call>{...}</tool_call>",       │
│             "stopped_on": "</tool_call>"}                  │
│    3. extract_tool_call → ToolRegistry.call → 真执行     │
│    4. 结果包 <tool_response> 回喂，拼成下一轮 prompt      │
│         ↓                                                │
│  最终: "Apple is trading at $150.75."                    │
└──────────────────────────────────────────────────────────┘
```

## 关键文件

| 文件 | 角色 |
|---|---|
| `chat/chat_template.{h,cpp}` | **训练/推理唯一模板源**（1 字节都不能差） |
| `chat/generator.{h,cpp}` | libtorch 贪心解码 + stop 串（模型只加载一次） |
| `chat/tools.{h,cpp}` | 工具注册表 + 内置 get_stock_price / get_movie_details（定义逐字节取自语料家族） |
| `chat/dispatcher.{h,cpp}` | 多轮循环（tool_call 解析 + 真执行 + 回喂） |
| `chat/src/tool_chat.cpp` | 单轮 worker CLI（prompt in → text out） |
| `chat/src/tool_dispatch.cpp` | dispatcher CLI |
| `eval/src/tool_eval.cpp` | 4 维评分 |
| `tools/src/tool_convert.cpp` | Hermes 多轮 → Alpaca 单条 |
| `tools/src/tool_merge.cpp` | 合并 raw JSON |
| `scripts/train-background.sh` | 调 chapter10_serving 训练 |
| `data/smoke/toolcall-smoke.json` | 12 条手写 smoke |

## 与 chapter11_nl2bash / chapter10_serving 的边界

- `chapter10_serving/core/*`：完全不动（共享 BPE + safetensors + GPTModel）
- `chapter11_nl2bash/`：完全不动（与本项目平行）
- `chapter12_toolcalling/`：**全新**，独立训练 + 独立 dispatcher，独立 chat 二进制

## 加自己的工具

改 `chat/tools.cpp` 的 `register_builtin_tools()`（或在你的二进制里自行组装）：

```cpp
toolcall::ToolRegistry registry;
registry.register_tool(
    [&]() {
      toolcall::ToolDef d;
      d.name = "my_tool";
      d.description = "...";
      d.parameters = toolcall::json::parse(R"({"type":"object","properties":{...}})");
      return d;
    }(),
    [](const toolcall::ToolCall& call) -> std::string {
      toolcall::json r = toolcall::json::object();
      r["result"] = do_work(call.arguments);
      return r.dump();   // 必须是 JSON 文本
    });
```

工具的返回值会被 dispatcher 包成 `<tool_response>{"name": ..., "content": <返回值>}</tool_response>`
回喂进下一轮 prompt（与语料同形），所以约定返回 JSON 文本。
