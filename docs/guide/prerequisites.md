# 环境准备与快速上手

在开始敲代码之前，请先确认你的 Linux 环境满足以下依赖要求。本仓库所有章节共享同一套 CMake 构建封装与统一的数据/权重目录，一次配置即可贯穿全书 14 章。

---

## 1. 软硬件要求一览

| 组件 | 推荐版本 / 说明 |
| :--- | :--- |
| **操作系统** | Linux（推荐 Ubuntu 20.04 / 22.04 / 24.04） |
| **编译器** | GCC ≥ 8（支持 **C++17**，推荐 `g++-11` 及以上） |
| **CMake** | ≥ 3.16 |
| **LibTorch** | 2.x CUDA 版（如 `2.13.0+cu130`，默认解压至 `/opt/libtorch`；无 GPU 亦可使用 CPU 版） |
| **CUDA Toolkit** | 与 LibTorch 匹配的 CUDA 版本（如 CUDA 13.0） |
| **RE2 正则库** | `libre2-dev`（第 2 章 `torchtext` 官方 GPT-2 BPE 分词器依赖） |
| **Python 3** | ≥ 3.10（用于 `safetensors` 完整性校验、第 11/13 章数据转换与评测脚本） |
| **Ollama（可选）** | 第 7 章自动化打分评估所需（拉取 `llama3` 模型，约 4.7 GB） |
| **Node.js（可选）** | ≥ 18（仅本地预览/构建本 VitePress 教程文档时需要） |

::: tip GPU 支持与数值一致性说明
本仓库所有核心章节均会自动检测 CUDA（`torch::cuda::is_available()`），在可用时自动启用 GPU 加速（以 RTX 4080 实测为例：第 5 章 10 轮预训练从 CPU 约 8 分钟缩短至 GPU 约 **10–15 秒**，第 6 章 5 轮分类微调从 CPU 约 16 分钟缩短至 GPU **不足 1 分钟**）。

为保证与教材参考数值严格一致，代码采用**先在 CPU 上固定随机种子（`torch::manual_seed`）初始化权重，再迁移至 GPU**，并显式禁用 TF32（`at::globalContext().setAllowTF32CuBLAS(false)`）以维持矩阵乘法精度。
:::

---

## 2. 安装系统依赖与 LibTorch

### 2.1 安装编译器、CMake 与 RE2

```bash
sudo apt-get update
sudo apt-get install -y build-essential g++-11 cmake unzip curl libre2-dev python3
```

### 2.2 下载并解压 LibTorch

前往 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择 **LibTorch → Linux → C++/Java → CUDA（或 CPU）→ cxx11 ABI**，下载并解压至 `/opt/libtorch`：

```text
/opt/libtorch
├── include/
├── lib/
│   ├── libtorch.so
│   ├── libtorch_cpu.so
│   └── libtorch_cuda.so
└── share/cmake/Torch/
```

仓库根目录下的 `cmake/libtorch.cmake` 定义了统一的查找优先级：

1. CMake 命令行参数：`-DTORCH_ROOT=/path/to/libtorch`
2. 环境变量：`$TORCH_ROOT`
3. 默认路径：`/opt/libtorch`

同时提供了 `add_libtorch_executable(<target> <sources...>)` 辅助函数，自动设置 C++17 标准、头文件目录与 `_GLIBCXX_USE_CXX11_ABI` 等关键编译标志。

### 2.3 配置 CUDA 环境变量（如使用 GPU）

```bash
export CUDA_VERSION=13.0
export PATH=/usr/local/cuda-${CUDA_VERSION}/bin:$PATH
export CUDA_ROOT=/usr/local/cuda-${CUDA_VERSION}
export CUDA_HOME=/usr/local/cuda-${CUDA_VERSION}
export CUDAToolkit_ROOT=/usr/local/cuda-${CUDA_VERSION}
```

> 你也可以直接在 `scripts/common.sh` 中按本机环境修改 `CUDA_VERSION`、`LIBTORCH_ROOT` 和 `CXX_COMPILER`。

---

## 3. 统一数据与权重目录设计

为了避免 14 个章节重复存放数百 MB 的词表与大模型权重，本仓库采用**集中式 `data/` 目录 + 章节内软链接**的设计：

```text
data/                                # 仓库根目录统一数据目录（不入 git）
├── the-verdict.txt                  # 第 2/5 章预训练短篇语料
├── encoder.json / vocab.bpe         # GPT-2 BPE 词表与合并规则（全书复用）
├── gpt2-model.hf.safetensors        # GPT-2 Small 124M 权重（548 MB）
├── gpt2-medium.safetensors          # GPT-2 Medium 355M 权重（1.52 GB）
├── SMSSpamCollection.tsv            # 第 6/9 章垃圾短信分类数据集
├── instruction-data.json            # 第 7/10 章指令微调数据集
└── *.pth                            # 各章训练产出的模型权重检查点
```

每个章节目录下的 `chapters/chapterXX_*/data` 都是指向 `../../data` 的软链接，因此在 C++ 代码里统一读取 `data/xxx` 即可。

::: warning 为什么下载脚本内置 safetensors 完整性校验？
网络抖动很容易导致数百 MB 的权重文件下载被截断。一个截断的 `.safetensors` 文件在文件大小上“看起来存在”，但进入 C++ 加载器后会因为偏移量越过文件末尾直接触发 **`SIGSEGV` 段错误**，排查起来非常浪费时间。

`scripts/download-weights.sh` 内置了 `verify_safetensors` 校验逻辑：读取文件前 8 字节（little-endian `uint64`）解析 JSON 头部中所有张量的最大 `data_offsets[1]`，核对 `8 + header_len + max_offset <= actual_size`。若发现残缺会自动删除并重下，同时支持 `curl -C -` 断点续传与多源回退（ModelScope → hf-mirror → HuggingFace 官方）。
:::

---

## 4. 一键准备、编译与运行

仓库 `scripts/` 目录下提供了一整套幂等脚本：

```bash
# 克隆仓库
git clone https://github.com/laplaceliu/build-your-own-llm.git
cd build-your-own-llm

# 方式一：一键完成数据下载 + 权重下载 + Ollama 启动 + 编译
./scripts/setup.sh --all

# 方式二：按需分步执行
./scripts/download-data.sh           # 下载语料、词表、Spam 与指令数据
./scripts/download-weights.sh        # 下载 GPT-2 small (548MB) + medium (1.52GB)
./scripts/start-ollama.sh --pull     # 启动 Ollama 并拉取 llama3（第 7 章评估用）
./scripts/build.sh                   # 配置并编译顶层 CMake 纳管的第 0~7 章
```

运行已编译的基础章节（自动设置 `LD_LIBRARY_PATH` 与 CUDA 运行时库路径）：

```bash
./scripts/run.sh chapter00_hello_torch
./scripts/run.sh chapter01_bigram
./scripts/run.sh chapter02_text_data
./scripts/run.sh chapter03_attention
./scripts/run.sh chapter04_gpt
./scripts/run.sh chapter05_pretraining
./scripts/run.sh chapter06_finetuning
./scripts/run.sh chapter07_instruction_tuning
```

### 第 8 ~ 13 章的独立工程构建

为了演示更贴近真实项目的工程解耦方式，**第 8 章至第 13 章**采用各自独立的 `CMakeLists.txt`（其中第 11、12 章复用了第 10 章抽离出的 `chapter10_serving/core` 核心库，第 13 章内置独立 `core/` 并带有一键 `scripts/build.sh`）。具体构建与运行方式将在各自章节中详细给出，例如：

```bash
# 以第 8 章为例（独立构建）
cmake -S chapters/chapter08_training_loop -B chapters/chapter08_training_loop/build -DTORCH_ROOT=/opt/libtorch
cmake --build chapters/chapter08_training_loop/build -j$(nproc)
```

---

## 5. 本地预览本教程站点（VitePress）

如果你想在本地修改或离线阅读本教程文档：

```bash
npm install
npm run docs:dev      # 启动本地热更新预览服务
npm run docs:build    # 构建静态站点输出至 docs/.vitepress/dist
```

---

一切准备就绪！接下来，让我们进入 [第 0 章：Hello LibTorch 张量与自动微分](/chapters/ch00-hello-torch)，写出我们在 C++ 中的第一行深度学习代码。
