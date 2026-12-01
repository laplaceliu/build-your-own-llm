# 第 10 章：训练-推理分离与 HTTP 服务 — 从单机脚本到生产级推理引擎

> 对应代码工程：`chapters/chapter10_serving/`（独立 CMake 工程，产出：`gpt_sft_core` + `sft_train` / `sft_serve` / `sft_chat`）

从本章开始，我们正式踏入**第三部分：服务化、Agent 与推理模型**！

回看第 7 章，虽然我们已经能微调出不错的 GPT-2 Medium 助手，但所有逻辑——加载数据、训练模型、生成测试、打印日志——全塞在一个 `main.cpp` 里。每次想问模型一个问题，难道都要重新把训练代码跑一遍吗？

本章完成一次关键的**工程架构跃迁**：将核心模型与算法抽离为静态库 **`gpt_sft_core`**，彻底拆分为**训练端（`sft_train`）**、**HTTP 服务端（`sft_serve`）**与 **CLI 交互端（`sft_chat`）**三个独立可执行程序，并基于零第三方网络依赖的 **POSIX TCP Socket** 打造兼容 OpenAI `/v1/chat/completions` 协议的 C++ 推理服务！这套 `gpt_sft_core` 引擎还将直接被第 11、12、13 章零修改复用。

---

## 本章目标与代码结构

```text
chapters/chapter10_serving/
├── CMakeLists.txt           # 顶层工程 gpt_sft：静态库 gpt_sft_core + train/ + serve/
├── docs/deploy.md           # systemd 守护进程 + Nginx 反向代理部署指南
├── core/                    # 公共静态库 gpt_sft_core（被第 11~13 章直接复用）
│   ├── gpt_sft_core.h/.cpp  # 统一门面 API（namespace gpt_sft）
│   ├── gpt.h / attention.h / bpe_tokenizer.{h,cpp}
│   ├── safetensors.{h,cpp} / instruction.h / training.h / dataloader.h
├── train/
│   └── src/sft_train.cpp    # 独立训练 CLI：加载 safetensors -> SFT -> 导出 .pth
├── serve/
│   └── src/
│       ├── http_util.h      # 零依赖轻量 HTTP/1.1 解析与响应封装（被第 12 章复用）
│       ├── sft_serve.cpp    # POSIX Socket HTTP 服务（/health, /v1/chat, /v1/chat/completions）
│       └── sft_chat.cpp     # 本地单轮/多轮 REPL 命令行对话工具
└── scripts/
    ├── build.sh             # 编译全部 3 个可执行程序
    └── run.sh               # 自动注入 CUDA / LibTorch LD_LIBRARY_PATH
```

---

## 1. 训练-推理分离架构全景

```mermaid
flowchart LR
    subgraph Train["离线训练阶段（sft_train）"]
        HF["HF safetensors<br/>gpt2-medium (1.52 GB)"] --> CoreT["gpt_sft_core<br/>load_pretrained + train_instruction"]
        Data["Alpaca JSON 数据集<br/>(第 10/11/12 章通用)"] --> CoreT
        CoreT -->|"torch::save"| PTH["微调检查点 .pth<br/>(~1.7 GB)"]
    end

    subgraph Serve["在线推理阶段（sft_serve / sft_chat）"]
        PTH -->|"make_model + torch::load"| CoreS["gpt_sft_core<br/>generate_response"]
        CoreS --> HTTP["sft_serve (POSIX Socket)<br/>GET /health<br/>POST /v1/chat<br/>POST /v1/chat/completions"]
        CoreS --> CLI["sft_chat<br/>单轮 / REPL 终端对话"]
    end
```

### 统一门面 `namespace gpt_sft`（`core/gpt_sft_core.h`）

`gpt_sft_core` 把前面七章散落的组件收拢成一套简洁清晰的 C++ 门面 API：

- **`config_for_size(size)`**：一键获取 `small` (768/12/12)、`medium` (1024/16/24)、`large` (1280/20/36)、`xl` (1600/25/48) 的 `ModelConfig`；
- **`make_model(cfg)` / `load_pretrained(cfg, safetensors_path)`**：构造空模型或从 HuggingFace `.safetensors` 加载预训练权重（自动拆分转置 `c_attn` 并绑定词表权重）；
- **`load_instruction_data(path)` / `split_dataset(...)`**：读取标准 Alpaca JSON 数组并按 85% train / 10% test / 5% val 切分；
- **`train_instruction(...)`**：复用 `ch7::InstructionDataset` + `InstructionLoader`（动态填充 + `-100` 掩码）+ `AdamW`，执行完整微调；
- **`generate_response(...)`**：拼装 Alpaca 模板 → 调用 `ch5::generate`（贪心解码，`eos_id = 50256`）→ `extract_response` 清洗输出。

---

## 2. 零依赖 POSIX Socket HTTP 服务器剖析

与引入庞大 C++ Web 框架不同，本章在 `serve/src/http_util.h` 与 `sft_serve.cpp` 中仅用百余行标准 POSIX Socket API（`<sys/socket.h>`、`<arpa/inet.h>` + `std::thread`）就构建了完整可用的 HTTP/1.1 服务，让你看透 HTTP 协议解析的每一字节：

1. **两阶段报文读取**：
   - 第一阶段循环 `read()` 直到读到请求头结束符 `\r\n\r\n`；
   - 第二阶段解析 `Content-Length:` 字段，继续循环 `read()` 直到请求体字节数收齐——完美处理超过单个 TCP 包（> 8 KB）的长 Prompt 请求体。
2. **CORS 跨域支持**：统一附加 `Access-Control-Allow-Origin: *`、`Access-Control-Allow-Headers: Authorization, Content-Type`，并处理浏览器与前端工具发出的 `OPTIONS` 预检请求（返回 `200 OK`）。
3. **支持 3 组核心 REST 端点**：

| 方法与路径 | 请求体格式 | 用途与响应 |
| :--- | :--- | :--- |
| `GET /health` | 无 | 健康检查，返回 `{"status":"ok","model":"chapter10_serving","weights":"..."}` |
| `POST /v1/chat` & `/v1/generate` | `{"instruction","input"?,"max_tokens"?}` | 简洁指令推理接口，返回 `{"response","instruction","input"}` |
| `POST /v1/chat/completions` | OpenAI 标准 `{"model"?,"messages":[...],"max_tokens"?}` | **OpenAI 兼容接口**！可将 OpenAI SDK、IDE 插件或 Agent 客户端直接指向本机 C++ 模型 |

### `messages_to_alpaca` 协议适配

为了把 OpenAI 多轮 `messages`（`system` / `user` / `assistant`）平滑桥接到 Alpaca 指令模板，`sft_serve.cpp` 中的 `messages_to_alpaca()` 会把所有 `system` 消息与最后一条 `user` 消息拼成 `instruction`，把历史对话按 `User: ...\n\nAssistant: ...` 格式组织为 `input`，并按标准格式封装 `id: "chatcmpl-<24hex>"`、`choices[0].message.content` 与 `finish_reason: "stop"` 返回。

---

## 3. 完整编译、训练、启动与调用

### 3.1 编译

```bash
cd chapters/chapter10_serving
./scripts/build.sh
```

### 3.2 离线微调（产出 `.pth` 检查点）

```bash
# GPT-2 Medium (355M) 2 epochs，RTX 4080 约 3~4 分钟，产出 ~1.7 GB 检查点
./scripts/run.sh train \
  --data data/instruction-data.json \
  --weights data/gpt2-medium.safetensors \
  --size medium \
  --epochs 2 --batch 8 --lr 5e-5 \
  --out data/gpt2-medium-sft.pth
```

### 3.3 启动 HTTP 服务并调用测试

```bash
# 启动服务（默认监听 8080 端口）
./scripts/run.sh serve --model data/gpt2-medium-sft.pth --size medium --port 8080

# 1. 健康检查
curl --noproxy '*' http://localhost:8080/health

# 2. 简洁指令接口
curl --noproxy '*' -X POST http://localhost:8080/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"instruction":"Convert the active sentence to passive: The chef cooks the meal every day."}'
# 预期返回: {"response":"The meal is prepared by the chef.", ...}

# 3. OpenAI 兼容接口
curl --noproxy '*' -X POST http://localhost:8080/v1/chat/completions \
  -H 'Authorization: Bearer local' \
  -H 'Content-Type: application/json' \
  -d '{"model":"chapter10","messages":[{"role":"user","content":"Convert active to passive: The chef cooks the meal every day."}]}'
```

### 3.4 本地 CLI 交互（`sft_chat`）

```bash
# 进入多轮交互 REPL（输入 quit 或 exit 退出）
./scripts/run.sh chat --model data/gpt2-medium-sft.pth --size medium

# 单次提问
./scripts/run.sh chat --model data/gpt2-medium-sft.pth --size medium \
  "Convert the active sentence to passive:" "The chef cooks the meal every day."
```

---

## 4. 生产部署要点（`docs/deploy.md`）

仓库 `chapters/chapter10_serving/docs/deploy.md` 还提供了完整的生产化部署方案：
- 使用 **systemd** 托管 `sft_serve` 进程（配置 `LD_LIBRARY_PATH`、故障自动重启与日志轮转）；
- 使用 **Nginx** 反向代理暴露 HTTPS、做限流与超时控制（大模型生成耗时较长，需调大 `proxy_read_timeout`）。

---

## 本章 C++ / LibTorch 工程避坑清单

1. **并发推理锁与 `eval()` 状态竞争（重要！）**：`sft_serve.cpp` 为每个 TCP 连接启动一个 detached `std::thread`，共享同一个 `model`；但 `gpt_sft::generate_response()` 内部会切换 `model->eval()` 并在末尾切回 `model->train()`！在高并发请求下这会引发数据竞争和 CUDA 上下文冲突。线上部署时务必用 `std::mutex` 序列化模型推理（或直接保持服务端模型永久处于 `eval()` 并加推理队列）。
2. **`.pth` 不含模型架构元信息**：`torch::save` 只存张量参数不存 `ModelConfig`，因此启动 `sft_serve` / `sft_chat` 时的 `--size`（如 `medium`）必须与训练时完全一致，否则 `torch::load` 报形状不匹配。
3. **当前实现尚未引入 KV Cache**：`ch5::generate()` 每生成一个新 token 都会重算完整序列的前向传播（时间复杂度 $O(T^2)$），适合教学理解；工业级高并发推理引擎（如 vLLM / llama.cpp）的核心优化正是 KV Cache 与 Continuous Batching。
4. **`Content-Length:` 大小写敏感**：极简 `http_util.h` 查找精确子串 `"Content-Length:"`，部分 HTTP/2 代理转发后的小写 `"content-length:"` 头需做大小写不敏感匹配。
5. **本机联调务必带 `--noproxy '*'`**：避免终端代理环境变量劫持 `localhost:8080`。
