# 第 8 章：训练工程化 — 学习率 Warmup、余弦衰减与梯度裁剪

> 对应代码工程：`chapters/chapter08_training_loop/`（独立 CMake 工程，目标：`chapter08_training_loop`）

第 5 章到第 7 章我们一直使用固定学习率（Constant LR）的 `AdamW`。在小规模玩具实验上这没有问题，但在真正的大模型预训练或大规模微调中，固定学习率往往会导致两个经典灾难：**训练初期梯度剧烈震荡发散**，以及**训练后期在极小值附近来回跳动、难以收敛**。

本章将工业界标配的三大训练稳定技术全部搬进 C++ LibTorch：
1. **线性学习率预热（Linear Warmup）**；
2. **余弦退火衰减（Cosine Decay）**；
3. **全局 $L_2$ 范数梯度裁剪（Global Gradient Clipping）**。

---

## 本章目标与代码结构

```text
chapters/chapter08_training_loop/
├── CMakeLists.txt          # 独立构建工程（未纳入顶层 chapters/CMakeLists.txt）
├── include/training_D.h    # ch08：get_lr / calc_norm_of_grads / clip_gradients / train_model
├── src/main.cpp            # 4 层小型 GPT 演示：打印 LR 曲线 + 梯度裁剪训练 + 无裁剪消融对比
└── data -> ../../data      # 复用 GPT-2 BPE 词表
```

---

## 1. 学习率调度：Linear Warmup + Cosine Decay

现代 LLM（GPT-3、LLaMA、DeepSeek 等）几乎清一色采用 **线性预热 + 余弦退火** 的分段学习率曲线。

设当前步数为 $s$，预热步数为 $W$（`warmup_steps`），总衰减步数为 $S_{\max}$（`max_steps`），峰值学习率为 $\eta_{\max}$，底线学习率为 $\eta_{\min}$：

$$\eta(s) = \begin{cases}
\eta_{\max} \cdot \dfrac{s + 1}{W}, & s < W \quad \text{（线性预热）} \\[10pt]
\eta_{\min} + \dfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \cdot \dfrac{s - W}{S_{\max} - W}\right)\right), & W \le s \le S_{\max} \quad \text{（余弦衰减）} \\[10pt]
\eta_{\min}, & s > S_{\max} \quad \text{（底线钳位）}
\end{cases}$$

### 为什么要这样设计？

- **为什么需要 Warmup？** 训练刚开始时，模型权重是随机初始化的，且 `AdamW` 的二阶矩估计 $v_t$ 尚未稳定，如果一步就给 $\eta_{\max} = 5\times 10^{-4}$，早期大梯度会把注意力层推向病态区域。用较小的学习率线性热身几百上千步，能让优化器统计量先“热起来”。
- **为什么用余弦退火而不是阶梯下降？** 余弦曲线在峰值附近平缓停留（充分探索），中段平滑下降（稳步收敛），尾段在 $\eta_{\min}$ 附近缓慢微调，避免损失函数在谷底震荡。

以本章默认参数（`warmup_steps = 10, max_steps = 30, lr_max = 5e-4, lr_min = 1e-6`）为例，关键节点的学习率变化如下：

| 步数 `step` | 阶段 | 学习率 $\eta$ |
| :---: | :--- | :---: |
| `0` | 线性预热起点 | `5.00e-05` |
| `9` | 预热终点（到达峰值） | `5.00e-04` |
| `10` | 余弦起点（$\cos(0)=1$） | `5.00e-04` |
| `20` | 余弦中点（$\cos(\pi/2)=0$） | `2.505e-04` |
| `30` | 余弦终点（$\cos(\pi)=-1$） | `1.00e-06` |
| `31..40` | 超过总步数，保持底线 | `1.00e-06` |

### 在 LibTorch 中手动注入学习率

与 Python 的 `torch.optim.lr_scheduler.CosineAnnealingLR` 不同，LibTorch 的 C++ 调度器封装较少。在 `include/training_D.h` 中，我们在每一步训练前直接修改优化器参数组：

```cpp
double lr = get_lr(global_step, warmup_steps, max_steps, lr_min, lr_max);
for (auto& group : optimizer.param_groups()) {
  static_cast<torch::optim::AdamWOptions&>(group.options()).lr(lr);
}
```

---

## 2. 全局 $L_2$ 范数梯度裁剪（Gradient Clipping）

即便有 Warmup，偶发的脏样本或异常长序列仍可能在反向传播中引发**梯度尖峰（Gradient Spike）**，一次错误的巨幅更新就可能毁掉数小时的训练成果。

**全局范数裁剪**把全网所有可训练参数的梯度视作一个超长向量 $g = (\nabla \theta_1, \dots, \nabla \theta_k)$，计算其全局 $L_2$ 范数：

$$\|g\|_2 = \sqrt{\sum_{p \in \Theta} \|\nabla p\|_2^2}$$

当 $\|g\|_2 > \text{max\_norm}$（通常设为 `1.0`）时，用同一个缩放因子 $\frac{\text{max\_norm}}{\|g\|_2 + \varepsilon}$ 等比例缩小**所有参数**的梯度——**只限制步长，严格保留梯度方向不变**！

`include/training_D.h` 直接透明地实现了这一逻辑（等价于 `torch::nn::utils::clip_grad_norm_`）：

```cpp
double calc_norm_of_grads(const std::vector<torch::Tensor>& parameters) {
  double total_sq = 0.0;
  for (const auto& p : parameters) {
    if (p.grad().defined()) {
      auto n = p.grad().norm(2).item<double>();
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
        p.grad().mul_(clip_factor);  // 原地等比例缩放
      }
    }
  }
  return total_norm;  // 返回裁剪前范数用于监控日志
}
```

---

## 3. 工程化训练循环全貌

整合 Warmup、Cosine Decay、梯度裁剪与 `AdamW(betas={0.9, 0.95}, weight_decay=0.1)` 后，单步更新流程演变为标准工业 6 步法：

```mermaid
flowchart LR
    S1["1. get_lr(step)<br/>写入 param_groups"] --> S2["2. optimizer.zero_grad()"]
    S2 --> S3["3. 前向计算 loss"]
    S3 --> S4["4. loss.backward()"]
    S4 --> S5["5. clip_gradients(params, 1.0)<br/>监控 grad_norm"]
    S5 --> S6["6. optimizer.step()"]
```

本章 `src/main.cpp` 构建了一个轻量 4 层 GPT 模型（`emb_dim = 256, n_heads = 4, n_layers = 4, context_length = 256`）和内存合成语料（`batch_size = 4, seq_len = 128`），依次完成：
1. 打印 `step 0..40` 的完整学习率曲线表；
2. 执行带梯度裁剪（`max_norm = 1.0`）的工程化训练循环，实时输出 `Ep | step | lr | grad_norm | train_loss | val_loss`；
3. 运行无梯度裁剪（`model_no_clip`）的对照实验。

---

## 4. 独立编译与运行

本章采用独立 CMake 工程，不依赖顶层 `build.sh`：

```bash
cmake -S chapters/chapter08_training_loop \
      -B chapters/chapter08_training_loop/build \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
      -DTORCH_ROOT=/opt/libtorch
cmake --build chapters/chapter08_training_loop/build -j

# 运行演示（CPU）
LD_LIBRARY_PATH=/opt/libtorch/lib:/usr/local/cuda-13.0/lib64 \
  ./chapters/chapter08_training_loop/build/chapter08_training_loop
```

---

## 本章 C++ / LibTorch 避坑清单（含源码细节复盘）

1. **检查 `p.grad().defined()`**：在遍历模型参数计算范数或裁剪之前，必须检查 `p.grad().defined()`，否则遇到冻结层或未参与计算图的参数会直接崩溃。
2. **向下转型 `OptimizerOptions` 要与优化器类型严格匹配**：`static_cast<torch::optim::AdamWOptions&>(g.options())` 仅适用于 `AdamW`；如果是通用修改学习率，优先使用基类虚方法 `g.options().set_lr(lr)`。
3. **现行演示代码中的 3 处可改进细节（供读者动手练习）**：
   - **`global_step = -1` 导致第 0 步学习率为 0**：`training_D.h` 中 `global_step` 初值为 `-1`，且在 `global_step += 1` 之前先调用了 `get_lr(global_step, ...)`，使第一步算出 `lr = lr_max * (-1 + 1) / W = 0.0`（白跑一步）。改为先递增或从 `0` 开始即可修复；
   - **消融实验权重快照时机**：`main.cpp` 中 `model_no_clip` 在 `model` 训完之后才拷贝权重，严格对照实验应在 Step 6 之前先保存初始权重快照；
   - **`--cuda` 模式下的批次设备迁移**：`main.cpp` 中开启 `--cuda` 时只迁移了 `model->to(device)`，加载器产出的 `batch.inputs` 留在 CPU，需显式 `.to(device)` 才能在 GPU 上运行。
