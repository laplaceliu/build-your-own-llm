# 教程导览与全景路线

欢迎来到《**从零构建大语言模型（C++ & LibTorch 全栈实战教程）**》！

本教程是一套面向工程师与技术爱好者的深度中文实战教材。不同于只调用几行 Python 高层 API 的速成笔记，我们将用 **C++17** 与 **LibTorch（PyTorch 官方 C++ 前端）**，亲手从最底层的张量运算出发，一步步构建出完整的 GPT-2 架构、完成预训练与微调、将其封装为生产级 HTTP 推理服务，并最终落地 **NL → Bash**、**Function Calling Agent** 与 **GRPO 数学推理模型**。

---

## 全书知识图谱与演进路线

下面这张图展示了全书 14 章如何层层递进、逐步演化为一个完整的大模型工程体系：

```mermaid
flowchart TD
    P["环境准备与统一脚本"] --> C0["第 0 章：Hello LibTorch<br/>张量 / 自动微分 / GPU"]
    C0 --> C1["第 1 章：Bigram 语言模型<br/>Embedding / 交叉熵 / 采样"]
    C1 --> C2["第 2 章：文本数据与分词<br/>SimpleTokenizer / GPT-2 BPE / 滑动窗口"]
    C2 --> C3["第 3 章：注意力机制<br/>自注意力 / 因果掩码 / 多头注意力"]
    C3 --> C4["第 4 章：从头实现 GPT-2<br/>LayerNorm / GELU / 1.24 亿参数"]
    C4 --> C5["第 5 章：无标签预训练<br/>AdamW / Temperature & Top-k / OpenAI 权重"]
    C5 --> C6["第 6 章：分类微调<br/>SMS Spam 二分类 / 冻结主干"]
    C5 --> C7["第 7 章：指令微调<br/>GPT-2 Medium 355M / Alpaca / Ollama 评估"]
    C5 --> C8["第 8 章：训练工程化<br/>Warmup / 余弦衰减 / 梯度裁剪"]
    C6 --> C9["第 9 章：LoRA 高效微调<br/>低秩分解 / 参数冻结 / 权重合并"]
    C7 --> C10["第 10 章：训练-推理分离与 HTTP 服务<br/>独立 Core / SSE / 生产部署"]
    C10 --> C11["第 11 章：NL → Bash 专项微调<br/>命令行转译 / 评测基准"]
    C10 --> C12["第 12 章：Function Calling Agent<br/>工具协议 / 多轮调度循环"]
    C10 --> C13["第 13 章：推理模型实战<br/>CoT / SFT / GRPO 强化学习"]
```

---

## 为什么选择 C++17 + LibTorch？

如果你平时主要用 Python 写深度学习代码，可能会问：**为什么要折腾 C++ 和 LibTorch？**

1. **剥离黑盒，直达计算本质**：在 C++ 里，你必须明确每个张量的维度、数据类型、内存设备（CPU/CUDA）与模块注册方式（`TORCH_MODULE`、`register_module`、`register_buffer`）。这会迫使你真正理解每一行网络层在底层做了什么。
2. **无缝衔接生产部署**：训练完模型后，如何脱离 Python 解释器与 GIL，以极低延迟提供 HTTP 服务？第 10~13 章将直接用 C++ 打造训练与推理完全解耦的工程架构。
3. **直面真实的底层工程坑**：从 `safetensors` 头部字节校验防止截断引发 `SIGSEGV`，到 OpenAI GPT-2 `Conv1D` 与 PyTorch `Linear` 的权重转置对齐，再到禁用 TF32 保持复现精度——这些都是只有亲手写过底层代码才能掌握的实战经验。

---

## 章节结构与阅读建议

全书共分为 **三大部分、14 个实战章节**，每一章在仓库的 `chapters/` 目录下都有对应的可独立编译运行的 C++ 工程：

### 第一部分：基石与 GPT 架构（第 0 ~ 4 章）

目标：**打通从纯文本到 1.24 亿参数 GPT-2 前向推理的完整链路。**

| 章节 | 对应代码目录 | 核心主题 |
| :--- | :--- | :--- |
| [第 0 章：Hello LibTorch](/chapters/ch00-hello-torch) | `chapters/chapter00_hello_torch` | 张量创建、索引切片、广播、Autograd 自动求导与 CUDA 加速 |
| [第 1 章：从 Bigram 开始](/chapters/ch01-bigram) | `chapters/chapter01_bigram` | 用不到百行核心逻辑构建最小可训练语言模型，直觉理解训练与采样 |
| [第 2 章：文本数据与分词](/chapters/ch02-text-data) | `chapters/chapter02_text_data` | 正则分词、GPT-2 BPE（集成 `torchtext` 官方实现）、滑动窗口数据集与位置嵌入 |
| [第 3 章：编码注意力机制](/chapters/ch03-attention) | `chapters/chapter03_attention` | 简化自注意力 → 可训练 QKV → 因果掩码 + Dropout → 向量化多头注意力 |
| [第 4 章：从头实现 GPT 模型](/chapters/ch04-gpt) | `chapters/chapter04_gpt` | LayerNorm、GELU、FFN、残差连接、TransformerBlock 与 124M 参数量核算 |

### 第二部分：预训练与微调实战（第 5 ~ 9 章）

目标：**掌握语言模型预训练、权重迁移、下游微调与现代训练工程技术。**

| 章节 | 对应代码目录 | 核心主题 |
| :--- | :--- | :--- |
| [第 5 章：无标签预训练](/chapters/ch05-pretraining) | `chapters/chapter05_pretraining` | 交叉熵损失、AdamW 训练循环、温度/Top-k 采样、手写 `safetensors` 解析器加载 OpenAI 权重 |
| [第 6 章：分类微调](/chapters/ch06-finetuning) | `chapters/chapter06_finetuning` | SMS Spam 数据集均衡化、填充掩码、替换分类头、冻结部分层与 GPU 微调 |
| [第 7 章：指令微调](/chapters/ch07-instruction-tuning) | `chapters/chapter07_instruction_tuning` | GPT-2 Medium (355M)、Alpaca 提示模板、`-100` 忽略损失掩码与 Ollama 自动评分 |
| [第 8 章：训练工程化](/chapters/ch08-training-loop) | `chapters/chapter08_training_loop` | 线性 Warmup、余弦退火学习率调度（Cosine Decay）与全局范数梯度裁剪 |
| [第 9 章：LoRA 高效微调](/chapters/ch09-lora) | `chapters/chapter09_lora` | 低秩分解 $W + \Delta W = W + \frac{\alpha}{r}BA$、模块热替换与推理期零开销权重合并 |

### 第三部分：服务化、Agent 与推理模型（第 10 ~ 13 章）

目标：**从实验室脚本迈向生产级推理服务、工具代理与强化学习推理模型。**

| 章节 | 对应代码目录 | 核心主题 |
| :--- | :--- | :--- |
| [第 10 章：训练-推理分离与 HTTP 服务](/chapters/ch10-serving) | `chapters/chapter10_serving` | 抽取独立 `gpt_sft_core` 静态库、模型导出加载、零依赖 POSIX Socket HTTP 服务（兼容 OpenAI API）与生产部署 |
| [第 11 章：NL → Bash 专项微调](/chapters/ch11-nl2bash) | `chapters/chapter11_nl2bash` | 复用核心引擎、构建自然语言转 Bash 命令数据集、微调对话与自动化评测 |
| [第 12 章：Function Calling Agent](/chapters/ch12-toolcalling) | `chapters/chapter12_toolcalling` | Chat Template、工具 Schema 定义、模型输出解析、工具分发器与多轮 Agent 循环 |
| [第 13 章：推理模型实战（GRPO）](/chapters/ch13-reasoning) | `chapters/chapter13_reasoning` | `think` / `<answer>` 思维链格式、SFT 冷启动、规则奖励函数与 GRPO 强化学习对比评测 |

---

## 推荐学习节奏

- **初次接触 LLM 原理的读者**：建议按 `第 0 章 → 第 1 章 → ... → 第 13 章` 顺序推进，每读完一章都用 `./scripts/run.sh` 实际跑一遍输出，观察张量形状与损失曲线。
- **已有 PyTorch 经验、想深入 C++ 与工程落地的读者**：可以快速浏览第 0~4 章熟悉 LibTorch 惯用法（特别是 `TORCH_MODULE` 与 `safetensors` 加载），然后重点精读第 5、8、9 章以及第三部分（第 10~13 章）。

准备好了吗？让我们先前往 [环境准备与快速上手](/guide/prerequisites)，把编译和运行环境配置好！
