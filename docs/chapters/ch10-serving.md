# 第 10 章：训练-推理分离与 HTTP 服务 — 从单机脚本到生产级 C++ 推理引擎

> 配套工程：`chapters/chapter10_serving/`（独立 CMake 工程，产出：`gpt_sft_core` + `sft_train` / `sft_serve` / `sft_chat`）

在前九章里，我们的程序更像是科研实验室里的“一次性实验脚本”：数据加载、模型训练、评测采样全揉在同一个 `main()` 里。一旦你真的想把微调好的大模型开放给前端网页、IDE 插件或团队其他微服务调用，这种单体脚本就会立刻撞上四面墙：

1. **关注点耦合**：总不能每次回答一个用户问题，都要重新跑一遍训练循环吧？
2. **协议孤岛**：外部生态（OpenAI SDK、LangChain、IDE Agent）都讲 **OpenAI `/v1/chat/completions` HTTP 协议**，如何用零第三方依赖的 C++ 讲同一种语言？
3. **推理与训练的算力瓶颈完全相反**：训练看重吞吐（Compute-bound），推理看重延迟与显存带宽（Memory-bandwidth-bound）——从本章出发，我们将彻底算清 **重算 vs KV Cache** 的性能账！
4. **并发陷阱**：当两个 HTTP 请求同时打到同一张 GPU 上的单个 `GPTModel` 时，隐藏着怎样致命的线程安全竞态？

本章抽离出全书第三部分（第 10–13 章）共同依赖的静态核心库 **`gpt_sft_core`**，并彻底拆解出三个职责清晰的独立可执行程序：**离线训练端 `sft_train`**、**在线 HTTP 服务 `sft_serve`** 与 **本地终端交互端 `sft_chat`**。

---

## 本章代码地图

```text
chapters/chapter10_serving/
├── CMakeLists.txt           # project(gpt_sft)：静态库 gpt_sft_core + train/ + serve/
├── docs/deploy.md           # systemd 守护进程 + Nginx 反向代理生产部署指南
├── core/                    # 独立静态库 gpt_sft_core（被第 11/12/13 章直接复用）
│   ├── gpt_sft_core.{h,cpp} # 统一门面 API（namespace gpt_sft）
│   ├── gpt.h / attention.h / bpe_tokenizer.{h,cpp}
│   ├── safetensors.{h,cpp} / instruction.h / training.h / dataloader.h
├── train/src/sft_train.cpp  # 离线微调 CLI：safetensors -> Alpaca SFT -> .pth
├── serve/src/
│   ├── http_util.h          # 零依赖轻量 HTTP/1.1 解析与响应工具（被第 12 章复用）
│   ├── sft_serve.cpp        # POSIX Socket HTTP 服务（兼容 OpenAI API）
│   └── sft_chat.cpp         # 单次 / REPL 命令行对话工具
└── scripts/{build.sh, run.sh}
```

---

## 1. 训练-推理分离架构与 `gpt_sft_core` 门面设计

训练与推理不仅运行周期不同（离线数小时 vs 在线毫秒级常驻），在硬件选型、进程生命周期和监控告警上也截然不同。两者之间应当只有一份清晰的**只读契约产物**——微调权重检查点（`.pth`）：

```mermaid
flowchart LR
    subgraph Offline["离线训练流水线（sft_train）"]
        HF["预训练基座<br/>gpt2-medium.safetensors"] --> CoreT["gpt_sft_core<br/>load_pretrained + train_instruction"]
        DS["Alpaca JSON 数据集<br/>(第 10/11/12 章通用)"] --> CoreT
        CoreT -->|"torch::save()"| Ckpt["微调产物 .pth (~1.7 GB)"]
    end

    subgraph Online["在线推理服务（sft_serve / sft_chat）"]
        Ckpt -->|"make_model() + torch::load()"| CoreS["gpt_sft_core<br/>generate_response()"]
        CoreS --> HTTP["sft_serve (POSIX Socket)<br/>GET /health<br/>POST /v1/chat<br/>POST /v1/chat/completions"]
        CoreS --> REPL["sft_chat<br/>单轮 / REPL 终端工具"]
    end
```

`core/gpt_sft_core.h` 在 `namespace gpt_sft` 下收拢了所有跨章节复用的能力：
- `config_for_size("small" | "medium" | "large" | "xl")`：统一规格表，避免散落硬编码；
- `make_model(cfg)` / `load_pretrained(cfg, safetensors_path)`：构造空壳或加载 HF 预训练权重；
- `load_instruction_data(path)` / `split_dataset(...)`：85% 训练 / 10% 测试 / 5% 验证标准切分；
- `train_instruction(...)`：复用第 7 章 `InstructionLoader`（动态填充 + `-100` 掩码）与 `AdamW`；
- `generate_response(...)`：Alpaca 模板拼装 → `ch5::generate()`（贪心解码，`eos_id = 50256`）→ `extract_response()` 清洗输出。

正是这一层干净的门面封装，让第 11 章（NL → Bash）和第 12 章（Function Calling Agent）能够**零代码修改直接调用 `sft_train` 完成训练**！

---

## 2. 透视零依赖 POSIX Socket HTTP/1.1 服务器

为什么不直接拉一个庞大的第三方 C++ Web 框架，而是基于 Linux 原生 `<sys/socket.h>` 与 `<arpa/inet.h>` 写百余行 `http_util.h` + `sft_serve.cpp`？因为亲手写一遍，你才能彻底理解网络服务中三个最容易被框架遮蔽的底层机制：

### 2.1 TCP 是字节流，不是消息包：必须做“两阶段读取”

TCP 协议只保证字节按序到达，**不保证一次 `read()` 就能读完一整个 HTTP 请求**！特别是当客户端发来几千字的长 System Prompt（超过单个以太网 MTU 或 8 KB 缓冲区）时，只调一次 `read()` 必然把 JSON 请求体拦腰截断！

`sft_serve.cpp` 采用标准的**两阶段定界读取**：
1. **阶段一（读头部）**：循环 `read()` 拼接到缓冲区，直到发现 HTTP 头与体的分隔符 `\r\n\r\n`；
2. **阶段二（读完整 Body）**：从头部提取 `Content-Length:` 声明的字节数 `body_len`，继续循环 `read()` 直到已读 body 长度 $\ge \text{body\_len}$！

### 2.2 兼容 OpenAI 生态：三大端点与协议桥接

| 方法与路径 | 请求示例 | 返回格式与用途 |
| :--- | :--- | :--- |
| `GET /health` | — | `{"status":"ok","model":"chapter10_serving","weights":"..."}`（供 K8s / Nginx 探活） |
| `POST /v1/chat` & `/v1/generate` | `{"instruction","input"?,"max_tokens"?}` | `{"response","instruction","input"}`（轻量原生接口） |
| `POST /v1/chat/completions` | `{"model"?,"messages":[{"role","content"}],"max_tokens"?}` | **标准 OpenAI 响应体**（含 `id: "chatcmpl-<24hex>"`、`choices[0].message`、`finish_reason: "stop"`） |

为了把多轮 OpenAI `messages` 桥接到单轮 Alpaca 模板，`messages_to_alpaca()` 将所有 `system` 消息与最后一条 `user` 消息拼为 `instruction`，把历史多轮拼接为 `User: ...\n\nAssistant: ...` 填入 `input`。此外服务器还内置了完整的 **CORS 响应头** 与 `OPTIONS` 预检处理，方便浏览器前端直接直连调试。

---

## 3. 推理性能深度剖析：为什么生成会越来越慢？（重算 vs KV Cache）

运行 `sft_serve` 时你会注意到一个直观现象：生成 20 个 token 飞快，生成 400 个 token 却明显变慢。让我们算清楚背后的算力复杂度！

### 3.1 无 KV Cache 的 $O(T^2)$ 重复计算

观察第 5 章的 `ch5::generate()`：假设 Prompt 长 $P$，要生成 $G$ 个新 token。每吐出第 $k$ 个新 token，代码都会把长度 $P + k$ 的**整条历史序列**重新塞进 24 层 Transformer 完整算一遍！
- 第 1 步算 $P$ 个 token 的 $K, V$；
- 第 2 步重复算前 $P$ 个 + 新 1 个 token 的 $K, V$；
- ……总计算量随生成长度呈 **$O(G \cdot (P + G)) \approx O(T^2)$** 增长！

### 3.2 KV Cache 的核心思想与显存账单

由于因果掩码的存在，历史位置 $0 \dots t-1$ 的 Key 和 Value 向量一旦算出来，**在后续所有生成步骤中永远不会改变**！

**KV Cache** 只需在显存里缓存每层历史的 $K_{\text{cache}}, V_{\text{cache}} \in \mathbb{R}^{B \times H \times t \times d_h}$：
- **Prefill（预填充阶段）**：一次性并行处理全部 $P$ 个 Prompt token，填满初始 KV Cache（Compute-bound，决定首字延迟 **TTFT**）；
- **Decode（逐词解码阶段）**：每步只需把**最新 1 个 token**（形状 `[B, 1, D]`）送进模型，算出新 $q_t, k_t, v_t$，把 $k_t, v_t$ 拼到缓存末尾即可——单步计算复杂度瞬间从 $O(T^2)$ 降至 **$O(T)$**（Memory-bandwidth-bound，决定吐字速度 **TPOT**）！

顺手记下大模型工程师必背的 **KV Cache 显存公式**（2 代表 K 和 V 两份）：

$$\text{KV Cache 字节数} = 2 \times n_{\text{layers}} \times B \times T \times d_{\text{model}} \times \text{sizeof(dtype)}$$

代入 GPT-2 Medium（$L = 24, d = 1024, T = 1024, B = 1$, FP32 = 4B）：
$$2 \times 24 \times 1 \times 1024 \times 1024 \times 4\text{ B} \approx \mathbf{201\text{ MB}}$$

只需 200 MB 显存，就能换来数倍到十倍的解码提速！本章为了保持 `gpt_sft_core` 与前 7 章代码高度一致、清晰可读，暂未加入 KV Cache，但在你理解了这套公式后，改造 `MultiHeadAttention` 增加 `past_kv` 参数就是水到渠成的一步。

---

## 4. 完整编译、训练、启动与调用

```bash
cd chapters/chapter10_serving
./scripts/build.sh

# 1. 离线微调 GPT-2 Medium (RTX 4080 约 3~4 分钟，产出 ~1.7 GB .pth)
./scripts/run.sh train \
  --data data/instruction-data.json \
  --weights data/gpt2-medium.safetensors \
  --size medium --epochs 2 --batch 8 --lr 5e-5 \
  --out data/gpt2-medium-sft.pth

# 2. 启动 HTTP 服务（默认 8080 端口）
./scripts/run.sh serve --model data/gpt2-medium-sft.pth --size medium --port 8080

# 3. 另一终端验证 3 个接口（本机务必带 --noproxy '*'）
curl --noproxy '*' http://localhost:8080/health
curl --noproxy '*' -X POST http://localhost:8080/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"instruction":"Convert the active sentence to passive: The chef cooks the meal every day."}'
curl --noproxy '*' -X POST http://localhost:8080/v1/chat/completions \
  -H 'Authorization: Bearer local' -H 'Content-Type: application/json' \
  -d '{"model":"chapter10","messages":[{"role":"user","content":"Convert active to passive: The chef cooks the meal every day."}]}'

# 4. 本地终端 REPL 对话
./scripts/run.sh chat --model data/gpt2-medium-sft.pth --size medium
```

生产化托管（`systemd` 常驻守护 + `Nginx` HTTPS 反向代理与长超时配置 `proxy_read_timeout`）可进一步查阅 `chapters/chapter10_serving/docs/deploy.md`。

---

## 本章 C++ / 服务端并发避坑指南

1. **高并发下的 `eval()` / `train()` 数据竞争（极其隐蔽！）**：`sft_serve.cpp` 为每个连接派生一个 detached `std::thread` 共享单个 `model`；而 `gpt_sft::generate_response()` 内部先设 `model->eval()`、返回前又恢复 `model->train()`！两个请求重叠到达时会互相篡改模块状态并争抢 CUDA 上下文。生产环境务必：
   - 服务启动加载完权重后永久置 `model->eval()`，不再切回 `train()`；
   - 用 `std::mutex`（或专用推理工作线程 + 有界任务队列）保护模型前向推理临界区！
2. **`.pth` 不携带结构元信息**：启动 `serve` / `chat` 时的 `--size` 必须与训练一致，否则 `torch::load` 报维度不匹配。
3. **`Content-Length:` 大小写兼容**：HTTP/1.1 规范规定头部字段名大小写不敏感（部分代理如 Nginx/HTTP2 会自动转为小写 `content-length:`），在生产改造 `http_util.h` 时应将 header 键统一转小写后再解析。

训练与推理彻底解耦之后，真正好玩的事情才刚刚开始！下一章，我们将**一行训练代码都不改**，纯靠数据工程与安全沙箱，把 `sft_train` 变成一台 **NL → Bash 命令行翻译引擎**！
