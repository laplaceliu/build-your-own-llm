# Build Your Own LLM（从零构建大语言模型 · C++ & LibTorch）

> 🌐 **在线中文教程站点（VitePress / GitHub Pages）**：https://laplaceliu.github.io/build-your-own-llm/

手把手带你从零开始，使用 **C++17** 与 **LibTorch**（PyTorch 官方 C++ 前端）完整构建现代大语言模型（LLM）：从张量基础与 Bigram 起步，历经 BPE 分词、多头自注意力、1.24 亿参数 GPT-2 架构、无标签预训练、分类微调、指令微调、训练工程化与 LoRA，最终落地到 **HTTP 推理服务**、**NL → Bash**、**Function Calling Agent** 与 **GRPO 推理模型**。

---

## 仓库结构

```text
.
├── CMakeLists.txt                   # 顶层 CMake：一键编译基础章节
├── cmake/
│   └── libtorch.cmake               # 定位 LibTorch + add_libtorch_executable 辅助函数
├── scripts/                         # 统一数据/权重下载、构建与运行脚本
│   ├── setup.sh                     # 一键准备：下载数据/权重 + Ollama + 编译
│   ├── download-data.sh             # 下载各章数据集
│   ├── download-weights.sh          # 下载并校验 GPT-2 small / medium safetensors 权重
│   ├── start-ollama.sh              # 启动 Ollama + 拉取评估模型
│   ├── build.sh                     # 编译工程
│   ├── run.sh                       # 自动配置 CUDA / LD_LIBRARY_PATH 并运行指定章节
│   └── common.sh                    # 公共路径与下载配置
├── chapters/                        # 14 章完整 C++17 & LibTorch 实战工程
│   ├── chapter00_hello_torch/       # 第 0 章：Hello LibTorch 张量与自动微分
│   ├── chapter01_bigram/            # 第 1 章：Bigram 最小语言模型
│   ├── chapter02_text_data/         # 第 2 章：分词、BPE、滑动窗口与嵌入
│   ├── chapter03_attention/         # 第 3 章：自注意力、因果注意力与多头注意力
│   ├── chapter04_gpt/               # 第 4 章：从头实现 1.24 亿参数 GPT-2
│   ├── chapter05_pretraining/       # 第 5 章：预训练、采样解码与 OpenAI 权重加载
│   ├── chapter06_finetuning/        # 第 6 章：SMS 垃圾短信分类微调
│   ├── chapter07_instruction_tuning/# 第 7 章：GPT-2 Medium 355M 指令微调与 Ollama 评估
│   ├── chapter08_training_loop/     # 第 8 章：Warmup、余弦衰减与梯度裁剪
│   ├── chapter09_lora/              # 第 9 章：LoRA 参数高效微调与权重合并
│   ├── chapter10_serving/           # 第 10 章：训练-推理分离与 HTTP 服务
│   ├── chapter11_nl2bash/           # 第 11 章：NL → Bash 专项微调
│   ├── chapter12_toolcalling/       # 第 12 章：Function Calling Agent
│   └── chapter13_reasoning/         # 第 13 章：CoT / SFT / GRPO 推理模型
├── docs/                            # VitePress 中文教程站点源码
│   ├── .vitepress/                  # VitePress 配置与自定义主题
│   ├── guide/                       # 教程导览与环境准备
│   └── chapters/                    # 第 0~13 章深度中文教程
└── .github/workflows/deploy.yml     # GitHub Actions 自动构建并部署至 GitHub Pages
```

## 快速开始

### 1. 编译与运行 C++ 代码

```bash
# 一键准备数据、权重、Ollama 并编译
./scripts/setup.sh --all

# 运行任意章节（自动配置 LD_LIBRARY_PATH 与 CUDA 环境）
./scripts/run.sh chapter00_hello_torch
./scripts/run.sh chapter04_gpt
./scripts/run.sh chapter05_pretraining
```

更多细节（含第 8~13 章独立工程构建命令）请参见在线教程的 [环境准备与快速上手](https://laplaceliu.github.io/build-your-own-llm/guide/prerequisites)。

### 2. 本地预览中文教程（VitePress）

```bash
npm install
npm run docs:dev      # 本地热更新预览
npm run docs:build    # 构建静态站点至 docs/.vitepress/dist
```

## 致谢与渊源

本教程与代码演进自原仓库 [build-your-own-llm-using-cpp-and-libtorch](https://github.com/laplaceliu/build-your-own-llm-using-cpp-and-libtorch)，现以全新中文体系重写、补全全 14 章文档并基于 VitePress 发布至 GitHub Pages。
