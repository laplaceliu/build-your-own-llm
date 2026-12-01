---
layout: home

hero:
  name: "从零构建大语言模型"
  text: "C++ & LibTorch 全栈实战教程"
  tagline: 从第一个张量出发，手写 BPE 分词、多头自注意力、1.24 亿参数 GPT-2、预训练、指令微调、LoRA，直到 HTTP 推理服务、Function Calling Agent 与 GRPO 推理模型。
  image:
    src: /logo.svg
    alt: Build Your Own LLM
  actions:
    - theme: brand
      text: 开始阅读教程 →
      link: /guide/overview
    - theme: alt
      text: 环境准备与快速上手
      link: /guide/prerequisites
    - theme: alt
      text: GitHub 仓库
      link: https://github.com/laplaceliu/build-your-own-llm

features:
  - icon: ⚙️
    title: 纯 C++17 + LibTorch 实战
    details: 脱离 Python 胶水黑盒，直接基于 PyTorch 官方 C++ 前端（LibTorch）与 CUDA 构建，理解每一块张量内存、反向传播与数值精度细节。
  - icon: 🧱
    title: 14 章完整演进路线
    details: 从第 0 章 Hello LibTorch、第 1 章 Bigram，到 GPT-2 124M/355M 预训练与微调、LoRA、HTTP 推理服务，最终抵达 NL→Bash、Tool Calling 与 GRPO 推理模型。
  - icon: 📐
    title: 原理、数学与工程坑点兼备
    details: 每章结合清晰的数据流图、数学推导、逐行代码剖析与真实踩坑复盘（如 safetensors 截断 SIGSEGV、Conv1D 权重转置、TF32 数值差异等）。
  - icon: 🚀
    title: 每章可独立编译运行
    details: 配套完整 CMake 工程与统一数据/权重管理脚本，自动检测 CUDA 加速，既可顶层一键构建，也可按章单独编译调试。
---

## 为什么用 C++ & LibTorch 从零构建 LLM？

绝大多数大模型教程止步于 Python 脚本里的几行高层 API 调用。当你真正要把模型推入生产、排查显存与性能瓶颈、或者搞懂框架底层究竟发生了什么时，常常会撞上一堵无形的墙。

本教程选择了一条更硬核、但回报极高的路线——**使用 C++17 与 LibTorch（PyTorch 官方 C++ 前端）完整重现现代大语言模型的生命周期**：

1. **看清每一个张量形状与梯度流向**：没有动态类型的含糊其辞，每个模块（`TORCH_MODULE`）、每次矩阵乘法和每层参数注册都清晰可见。
2. **直面真实工程挑战**：从权重文件（`safetensors`）手动解析、GPT-2 权重转置对齐、Warmup + 余弦衰减 + 梯度裁剪，到 LoRA 零开销权重合并、训练-推理分离的 HTTP SSE 服务，全是真刀真枪的生产级实践。
3. **跨越传统微调，直抵现代 Agent 与推理模型**：不止停留在基础 GPT-2，本教程一路延伸至 **NL → Bash 专项微调**、**Function Calling 多轮工具代理**，以及基于 **CoT + SFT + GRPO** 的数学推理模型实战。

## 三大卷 · 14 章全景图

| 分卷 | 章节范围 | 核心里程碑 |
| :--- | :--- | :--- |
| **第一部分：基石与 GPT 架构** | [第 0 章](/chapters/ch00-hello-torch) ~ [第 4 章](/chapters/ch04-gpt) | 掌握 LibTorch 张量与自动微分，跑通 Bigram，实现 BPE 分词、因果多头注意力与 1.24 亿参数 GPT-2 骨架 |
| **第二部分：预训练与微调实战** | [第 5 章](/chapters/ch05-pretraining) ~ [第 9 章](/chapters/ch09-lora) | 实现交叉熵预训练、温度/Top-k 采样、OpenAI 权重加载、垃圾短信分类微调、355M 指令微调与 Ollama 评测、训练工程化与 LoRA |
| **第三部分：服务化、Agent 与推理模型** | [第 10 章](/chapters/ch10-serving) ~ [第 13 章](/chapters/ch13-reasoning) | 构建训练-推理分离架构与 HTTP 服务，打造 NL→Bash、Function Calling Agent 与 GRPO 推理模型 |

::: tip 立即开始
如果你已经准备好 Linux + GCC + CMake + LibTorch 环境，可以直接进入 [环境准备与快速上手](/guide/prerequisites)；如果想先了解全书的设计脉络与各章之间的依赖关系，推荐先阅读 [教程导览与全景路线](/guide/overview)。
:::
