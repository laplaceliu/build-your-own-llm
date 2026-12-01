# 第 8 章：训练工程化 — 学习率调度、梯度裁剪与稳定性底层原理

> 配套工程：`chapters/chapter08_training_loop/`（独立 CMake 工程，目标：`chapter08_training_loop`）

把一个 1 亿参数模型在小数据集上跑 2 轮，用固定学习率 `5e-5` 似乎就能轻松收敛。可一旦进入真实的**大规模预训练或长周期微调**，固定学习率就会接连引爆两颗定时炸弹：

- **初期失控（Loss Spike / NaN）**：训练刚起步时，权重是随机噪声，且 `AdamW` 的二阶矩估计 $v_t$ 样本极少、方差剧烈震荡。此时若直接施加高学习率，一两步异常大梯度就会把注意力层的 `Q/K` 推入 Softmax 饱和死区，损失当场发散；
- **后期徘徊（Basin Oscillation）**：训练中后期参数已经落进损失地形的狭长山谷里，过大的固定步长会让参数在谷壁两侧反复横跳，永远沉不到谷底。

本章深入剖析现代大语言模型训练循环的三大稳定基石——**线性学习率预热（Linear Warmup）**、**余弦退火衰减（Cosine Decay）**与**全局 $L_2$ 范数梯度裁剪（Global Gradient Clipping）**，并手把手在 C++ LibTorch 中实现这套工业级 6 步训练引擎。

---

## 本章代码地图

```text
chapters/chapter08_training_loop/
├── CMakeLists.txt          # 独立 CMake 工程（未纳入顶层 chapters/CMakeLists.txt）
├── include/training_D.h    # ch08：get_lr / calc_norm_of_grads / clip_gradients / train_model
├── src/main.cpp            # 4 层轻量 GPT：打印 LR 曲线 + 梯度裁剪训练 + 无裁剪消融实验
└── data -> ../../data      # 复用 GPT-2 BPE 词表
```

---

## 1. 学习率调度：Linear Warmup + Cosine Decay

从 GPT-3、Chinchilla 到 LLaMA 与 DeepSeek，几乎所有顶级大模型的学习率曲线都长着同一张经典的“先攀升、再优雅下滑”的轮廓：

$$\eta(s) = \begin{cases}
\eta_{\max} \cdot \dfrac{s + 1}{W}, & s < W \quad \text{（阶段 1：线性预热）} \\[10pt]
\eta_{\min} + \dfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \cdot \dfrac{s - W}{S_{\max} - W}\right)\right), & W \le s \le S_{\max} \quad \text{（阶段 2：余弦退火）} \\[10pt]
\eta_{\min}, & s > S_{\max} \quad \text{（阶段 3：底线钳位）}
\end{cases}$$

其中 $s$ 为当前步数，$W$ 为预热步数（`warmup_steps`，通常取总步数的 `1% ~ 10%`），$S_{\max}$ 为总衰减步数（`max_steps`），$\eta_{\max}$ 为峰值学习率，$\eta_{\min}$ 为底线学习率（通常设为 `0.01× ~ 0.1×` $\eta_{\max}$）。

### 为什么“余弦曲线”比直线衰减或阶梯衰减更好用？

观察余弦函数 $\frac{1}{2}(1 + \cos(\pi u))$ 在 $u \in [0, 1]$ 上的导数（斜率）变化：
1. **顶段平缓（$u \approx 0$）**：刚爬上峰值 $\eta_{\max}$ 时先高位停留一阵，让模型趁着高动能大胆逃离浅层局部极小值；
2. **中段加速（$u \approx 0.5$）**：快速降低步长，把参数高效拉向宽阔平坦的泛化盆地；
3. **尾段温柔（$u \approx 1$）**：缓慢贴近 $\eta_{\min}$，在不震荡的前提下做极精细的末位微调。

以本章默认参数（`warmup_steps = 10, max_steps = 30, lr_max = 5e-4, lr_min = 1e-6`）为例，关键步数核对如下：

| 步数 `step` | 所属阶段 | 余弦相位 | 学习率 $\eta$ |
| :---: | :--- | :---: | :---: |
| `0` | 线性预热起点 | — | `5.00e-05` |
| `9` | 预热终点（到达峰值） | — | `5.00e-04` |
| `10` | 余弦起点 | $\cos(0) = +1$ | `5.00e-04` |
| `20` | 余弦中点 | $\cos(\pi/2) = 0$ | `2.505e-04` |
| `30` | 余弦终点 | $\cos(\pi) = -1$ | `1.00e-06` |
| `31..40` | 超过 $S_{\max}$，保持底线 | — | `1.00e-06` |

### 在 C++ LibTorch 中动态改写学习率

Python PyTorch 提供了丰富的 `lr_scheduler`，而 LibTorch 的 C++ 优化器调度器生态较为精简。实际上，直接每步算出 `lr` 并写入 `optimizer.param_groups()` 反而更加直观、透明，零隐藏状态：

```cpp
double lr = get_lr(global_step, warmup_steps, max_steps, lr_min, lr_max);
for (auto& g : optimizer.param_groups()) {
  // 方式 A（类型安全，适用于任意优化器）：g.options().set_lr(lr);
  // 方式 B（本章写法，需确保优化器确实是 AdamW）：
  static_cast<torch::optim::AdamWOptions&>(g.options()).lr(lr);
}
```

---

## 2. 难点深挖：为什么必须用“全局 $L_2$ 范数裁剪”而非逐元素截断？

即便配好了 Warmup，真实语料里难免混入乱码、超长重复字符或罕见异常批次，在某一步突然产生比平时大 50 倍的**梯度尖峰（Gradient Spike）**。

面对过大的梯度向量 $g = (\nabla \theta_1, \nabla \theta_2, \dots, \nabla \theta_K)$，有两种截断思路：

1. **逐元素硬截断（Value Clipping）**：把每个分量单独钳制到 `[-c, +c]`。
   - ❌ **致命缺陷**：破坏梯度方向！举例来说，假设真实最速下降梯度是 $g = (10, 1)$，截断到 `[-1, 1]` 后变成了 $(1, 1)$——方向直接偏转了近 **40 度**，把模型推向错误坡面！
2. **全局 $L_2$ 范数裁剪（Global Norm Clipping）**：把全网所有可训练参数的梯度拼成一根巨型向量，计算其全局欧几里得范数：

$$\|g\|_2 = \sqrt{\sum_{p \in \Theta} \|\nabla p\|_2^2}$$

当 $\|g\|_2 > \text{max\_norm}$（大模型普遍取 **`1.0`**）时，所有参数共享**同一个标量缩放系数** $\gamma = \frac{\text{max\_norm}}{\|g\|_2 + \varepsilon}$：

$$\nabla p \leftarrow \gamma \cdot \nabla p \qquad (\forall p \in \Theta)$$

✅ **几何本质**：只把超长的箭头等比例缩回半径为 `max_norm` 的超球面上，**100% 严格保留原始最速下降方向不变**！

`include/training_D.h` 的透明手写实现（与 `torch::nn::utils::clip_grad_norm_` 数学完全等价）：

```cpp
double calc_norm_of_grads(const std::vector<torch::Tensor>& parameters) {
  double total_sq = 0.0;
  for (const auto& p : parameters) {
    if (p.grad().defined()) {  // 必须判空！冻结参数或未入图参数的 grad 未定义
      double n = p.grad().norm(2).item<double>();
      total_sq += n * n;
    }
  }
  return std::sqrt(total_sq);
}

double clip_gradients(const std::vector<torch::Tensor>& parameters, double max_norm) {
  double total_norm  = calc_norm_of_grads(parameters);
  double clip_factor = max_norm / (total_norm + 1e-5);
  if (clip_factor < 1.0) {
    for (auto& p : parameters) {
      if (p.grad().defined()) {
        p.grad().mul_(clip_factor);  // 所有层共享同一缩放系数，保方向！
      }
    }
  }
  return total_norm;  // 返回裁剪前范数写入监控日志，是诊断训练健康度的核心晴雨表
}
```

> **监控 `grad_norm` 的工程价值**：在千亿模型训练监控面板上，`grad_norm` 的重要程度仅次于 `loss`。正常训练中 `grad_norm` 会平缓下降并在 `0.2 ~ 1.0` 之间稳定波动；如果某天你发现 `grad_norm` 频繁冲破 `10.0` 甚至飙到 `NaN`，往往比 `loss` 爆炸更早预警了学习率过高或脏数据问题。

---

## 3. 工业级 6 步训练循环全貌与超参协同

结合 `AdamW(betas = {0.9, 0.95}, weight_decay = 0.1)`（注意 LLM 普遍把 $\beta_2$ 从默认值 `0.999` 调小到 **`0.95`**，让二阶矩更快遗忘陈旧梯度波动、提升响应灵敏度！），标准单步训练演化为：

```mermaid
flowchart LR
    S1["1. get_lr(step)<br/>更新 param_groups"] --> S2["2. optimizer.zero_grad()"]
    S2 --> S3["3. 前向计算 CrossEntropy Loss"]
    S3 --> S4["4. loss.backward()"]
    S4 --> S5["5. clip_gradients(params, 1.0)<br/>记录 pre-clip grad_norm"]
    S5 --> S6["6. optimizer.step()"]
```

::: tip 延伸桥梁：通往千卡训练的另外两块拼图
在显存受限时（如第 12 章被迫 `BATCH = 1`），还可以无缝叠加两项经典工程技术：
1. **梯度累积（Gradient Accumulation）**：连续做 $K$ 次 `forward + backward`（每次把损失除以 $K$）而不调用 `zero_grad()`，等第 $K$ 步再统一执行 `clip_gradients` + `optimizer.step()` + `zero_grad()`——以 0 额外显存换取 $K$ 倍等效大 Batch！
2. **混合精度训练（BF16 / FP16）**：前向与反向矩阵乘采用 16-bit 榨干 Tensor Core，主权重与优化器状态保留 FP32 保证累加精度（BF16 拥有与 FP32 相同的 8 位指数域，无需 FP16 繁琐的 Loss Scaling）。
:::

---

## 4. 独立编译与运行

本章采用独立 CMake 工程，使用一个 4 层小型 GPT（`emb_dim = 256, n_heads = 4, n_layers = 4, context_length = 256`）与内存合成语料（`batch = 4, seq_len = 128`）完成学习率表打印、带裁剪训练与无裁剪消融实验：

```bash
cmake -S chapters/chapter08_training_loop \
      -B chapters/chapter08_training_loop/build \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
      -DTORCH_ROOT=/opt/libtorch
cmake --build chapters/chapter08_training_loop/build -j

LD_LIBRARY_PATH=/opt/libtorch/lib:/usr/local/cuda-13.0/lib64 \
  ./chapters/chapter08_training_loop/build/chapter08_training_loop
```

---

## 本章 C++ / LibTorch 动手查错清单（真实源码剖析）

为了让你真正吃透代码而不是当“复制粘贴侠”，下面坦诚列出当前 `chapters/chapter08_training_loop/` 演示代码中值得亲手修复的 **3 处真实工程细节**：

1. **Off-by-one 零学习率首步（`training_D.h`）**：`global_step` 初始为 `-1`，且在 `global_step += 1` 之前先调用了 `get_lr(global_step, ...)`，导致第一步算出 $\eta = \eta_{\max} \cdot (-1 + 1) / W = 0.0$（白跑一轮前向反向）。把递增移到 `get_lr` 之前即可修复。
2. **消融实验初始权重快照时机（`main.cpp`）**：当前 `model_no_clip` 是在 `model` 训完之后才复制其权重，严格对照实验应在 Step 6 开始之前先深拷贝一份未训练初始权重快照。
3. **`--cuda` 模式下的批次设备对齐（`main.cpp`）**：传入 `--cuda` 时模型迁移到了 GPU，但 `train_loader` 产出的 `batch.inputs` 仍停留在 CPU，需显式 `.to(device)` 方可在 CUDA 上运行。

训练循环已经稳如磐石，但还有一个巨大痛点悬而未决：**每微调一个下游任务就要存一份 1.5 GB 的完整模型权重，硬盘和显存都吃不消！** 下一章，让我们用优雅的低秩矩阵分解——**LoRA**——把微调参数量直接打骨折至 **1% 以下**！
