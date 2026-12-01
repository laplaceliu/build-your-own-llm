# 第 0 章：Hello LibTorch — 张量、自动微分与 GPU 基础

> 对应代码工程：`chapters/chapter00_hello_torch/`（可执行目标：`chapter00_hello_torch`）

在真正动手写注意力机制与 GPT 模型之前，我们需要先跨越从 Python PyTorch 到 **C++ LibTorch** 的第一道门槛。本章不是泛泛的 API 罗列，而是围绕后面 13 章反复用到的核心原语，一次性把 **张量（Tensor）、自动微分（Autograd）、自定义模块（`TORCH_MODULE`）、优化器（AdamW）、序列化与 CUDA 数值一致性** 全部打通。

---

## 本章目标与代码结构

```text
chapters/chapter00_hello_torch/
├── CMakeLists.txt    # 调用 add_libtorch_executable(chapter00_hello_torch main.cpp)
└── main.cpp          # §A ~ §K 共 11 个可运行实验模块，覆盖全书 LibTorch 核心用法
```

运行本章程序后，你将依次验证 11 个核心能力模块（§A 设备与精度控制 → §B 张量工厂 → §C 形状与视图 → §D 矩阵与核心算子 → §E 自动求导 → §F/G/I 模块注册与遍历 → §H AdamW 优化器 → §J 模型保存加载 → §K Optional 与 TensorOptions）。

---

## 1. 设备检测与数值复现控制（§A）

在 C++ 中启用 GPU 并不复杂，但为了确保 CPU 与 CUDA 上的前向输出、损失曲线与教材参考值严格对齐，全书所有章节在 `main()` 开头都遵循同一套初始化范式：

```cpp
torch::Device select_device() {
  if (torch::cuda::is_available()) {
    return torch::Device(torch::kCUDA);
  }
  return torch::Device(torch::kCPU);
}

int main() {
  torch::manual_seed(123);
  // 关键：在 Ampere / Ada 架构 GPU 上禁用 TF32，保持 FP32 矩阵乘精度与 CPU 一致
  at::globalContext().setAllowTF32CuBLAS(false);
  auto device = select_device();
  ...
}
```

::: warning 为什么必须关闭 TF32？
从 NVIDIA Ampere（RTX 30 系）及 Ada（RTX 40 系）架构开始，cuBLAS 默认使用 **TF32（19-bit 尾数截断）** 加速 `float32` 矩阵乘法。虽然训练吞吐更高，但单步矩阵乘误差在 12 层 Transformer 堆叠后会被放大，导致 logits 肉眼可见地偏离 CPU 参考值。关闭 `setAllowTF32CuBLAS(false)` 后，GPU 与 CPU 的前向输出可对齐到小数点后 4 位。
:::

此外，全书还坚持一条铁律：**永远先在 CPU 上固定 `torch::manual_seed(123)` 初始化模型权重，再调用 `model->to(device)` 迁移到 GPU**。原因是 CPU RNG（Mersenne Twister）与 CUDA RNG（Philox）生成的随机权重序列不同，先在 CPU 初始化可确保跨设备复现。

---

## 2. 张量创建、形状变换与核心算子（§B ~ §D）

### 2.1 常用张量工厂与内存所有权

| 用途 | Python PyTorch | C++ LibTorch |
| :--- | :--- | :--- |
| 字面量构造 | `torch.tensor([[1., 2.], [3., 4.]])` | `torch::tensor({ {1.0f, 2.0f}, {3.0f, 4.0f} })` |
| 索引序列 | `torch.arange(0, 6, dtype=torch.long)` | `torch::arange(0, 6, torch::TensorOptions().dtype(torch::kLong))` |
| 从 `std::vector` | `torch.tensor(vec, dtype=torch.long)` | `torch::tensor(vec, torch::kLong)` |
| 零拷贝包装裸指针 | `torch.from_numpy(arr)` | `torch::from_blob(ptr, {2, 3}, torch::kFloat)` |

::: danger `torch::from_blob` 的内存生命周期陷阱
`torch::from_blob` **不会复制数据，也不会接管内存所有权**！它只是给外部缓冲区套了一个 Tensor 视图。如果底层 `std::vector` 或栈数组离开作用域被销毁，继续访问该张量会直接导致悬空指针或 `SIGSEGV`。第 5 章解析 `safetensors` 文件时，我们会在 `from_blob` 之后立刻链式调用 `.clone()` 来让 LibTorch 真正拥有独立内存。
:::

### 2.2 形状视图与 `contiguous()`

LLM 编程中几乎每章都会高频使用维度变换：

- `x.sizes()` / `x.size(dim)` / `x.numel()`：查询维度与元素总数
- `x.transpose(0, 1)` / `x.permute({1, 0})`：交换轴（**只改 stride，不搬运内存**）
- `x.contiguous().view({-1})`：强制内存连续后再做视图重塑
- `x.unsqueeze(dim)` / `x.squeeze(dim)`：增删长度为 1 的维度

在多头注意力中（第 3 章），把 `(B, H, T, D_h)` 合并回 `(B, T, D)` 时必须写 `.transpose(1, 2).contiguous().view({B, T, D})`，否则 `view()` 会因非连续内存直接抛异常。

### 2.3 LLM 高频算子速查

本章 §D 验证了贯穿全书的核心张量运算：

```cpp
// 矩阵乘法：(2, 3) @ (3, 1) -> (2, 1)，结果 [[6], [15]]
auto y = x.matmul(w);
// 按行 softmax 归一化概率
auto probs = torch::softmax(x, /*dim=*/1);
// 拼接张量
auto cat_x = torch::cat({x, x}, /*dim=*/0);
// 掩码填充（因果注意力核心原语）
auto masked = x.masked_fill(x > 3.0f, -1e9);
// 贪心取最大下标 / Top-k 采样
auto idx = x.argmax(/*dim=*/1);
auto top2_vals = std::get<0>(x.topk(/*k=*/2, /*dim=*/1));
```

---

## 3. 自动微分 Autograd（§E）

反向传播是训练神经网络的发动机。给定向量 $x = [1, 2, 3]$ 与标量函数：

$$y = \sum_{i=1}^{3} x_i^2 \implies \nabla_x y = 2x = [2, 4, 6]$$

在 LibTorch 中对应的代码非常直观：

```cpp
auto xg = torch::tensor({1.0f, 2.0f, 3.0f},
                        torch::TensorOptions().dtype(torch::kFloat).requires_grad(true));
auto yg = (xg * xg).sum();
yg.backward();
std::cout << "grad at x: " << xg.grad() << "\n";  // 输出: 2 4 6
```

而在推理、评估或手动拷贝预训练权重时，必须使用 RAII 守卫关闭计算图构建以节省显存并避免对叶子节点原地修改报错：

```cpp
{
  torch::NoGradGuard no_grad;
  // 此作用域内所有算子均不记录梯度图
}
```

---

## 4. 自定义神经网络模块：`TORCH_MODULE` 范式（§F / §G / §I）

这是 C++ LibTorch 与 Python PyTorch 差异最明显的地方。Python 通过 `__setattr__` 自动追踪子模块，而在 C++ 中，LibTorch 采用 **PImpl（Pointer to Implementation）+ 宏封装** 模式：

```mermaid
flowchart LR
    H["DemoModule<br/>值语义句柄 (shared_ptr 包装)"] -->|"operator->"| I["DemoModuleImpl<br/>继承 torch::nn::Module"]
    I --> M1["register_module('fc', Linear)"]
    I --> M2["register_parameter('scale', Tensor)"]
    I --> M3["register_buffer('bias', Tensor)"]
```

来看本章 `DemoModuleImpl` 的标准写法：

```cpp
class DemoModuleImpl : public torch::nn::Module {
 public:
  DemoModuleImpl(int64_t in_dim, int64_t hidden_dim) {
    fc_ = register_module("fc", torch::nn::Linear(in_dim, hidden_dim));
    dropout_ = register_module("drop", torch::nn::Dropout(0.1));
    scale_ = register_parameter("scale", torch::tensor(1.0).reshape({1}));
    bias_ = register_buffer("bias", torch::arange(0, hidden_dim, torch::kFloat));
  }

  torch::Tensor forward(torch::Tensor x) {
    auto h = torch::relu(fc_->forward(x)) * scale_;
    h = h.masked_fill(h <= 0, -1e9);
    return h.mean(-1, /*keepdim=*/true);
  }

  torch::nn::Linear fc() { return fc_; }

 private:
  torch::nn::Linear fc_{nullptr};       // 必须初始化为 {nullptr}
  torch::nn::Dropout dropout_{nullptr};
  torch::Tensor scale_;
  torch::Tensor bias_;
};
TORCH_MODULE(DemoModule);
```

注意三个注册 API 的本质区别：

1. **`register_module`**：注册子模块，参与 `parameters()`、`.to(device)`、`.train()`/`.eval()` 与序列化。
2. **`register_parameter`**：注册可学习张量（如 `LayerNorm` 的 `scale`、`LoRA` 的 `A/B`），参与梯度更新与优化器。
3. **`register_buffer`**：注册非可学习状态张量（如因果注意力的上三角掩码 `mask`），**不更新梯度**，但会随 `model->to(device)` 自动迁移到 GPU 并写入检查点。

验证 `DemoModule(3, 4)` 的可训练参数量：
- `fc.weight` $(4 \times 3 = 12)$ + `fc.bias` $(4)$ + `scale` $(1)$ = **17 个可训练参数**；
- `bias_` 作为 buffer 不计入可训练参数。

::: danger `TORCH_MODULE` 不能放在匿名命名空间中！
不要把 `*Impl` 和 `TORCH_MODULE(Name)` 写进 `namespace { ... }` 里！LibTorch 的 `torch::save` / `torch::load` 依赖 ADL（参数依赖查找）来匹配 `torch::serialize::operator>>`，匿名命名空间会破坏 ADL 导致编译报错。可以放在全局命名空间或具名命名空间（如 `namespace ch4`）中。
:::

---

## 5. 优化器、学习率动态调整与序列化（§H / §J）

### 5.1 AdamW 与 5 步训练模板

```cpp
torch::optim::AdamW opt(
    model->parameters(),
    torch::optim::AdamWOptions(1e-3).betas({0.9, 0.95}).weight_decay(0.01));

// 标准 5 步训练循环
opt.zero_grad();
auto logits = model->forward(x_dev);
auto loss = logits.pow(2).mean();
loss.backward();
opt.step();
```

### 5.2 动态修改学习率（第 8 章 Warmup / 余弦衰减基础）

LibTorch 中优化器本身没有 `opt.set_lr()`，必须遍历 `param_groups()` 并向下转型或调用 `options().set_lr()`：

```cpp
// 通用方式读写学习率
double lr = opt.param_groups().front().options().get_lr();
opt.param_groups().front().options().set_lr(1e-4);

// 访问 AdamW 特有字段（betas / weight_decay）
auto& adam_opt = static_cast<torch::optim::AdamWOptions&>(
    opt.param_groups().front().options());
```

### 5.3 模型保存与加载

```cpp
torch::save(model, "/tmp/chapter01_demo_model.pt");

DemoModule model_loaded(3, 4);
{
  torch::NoGradGuard no_grad;
  torch::load(model_loaded, "/tmp/chapter01_demo_model.pt");
}
```

---

## 6. 编译与运行

```bash
# 方式一：使用顶层统一脚本
./scripts/build.sh
./scripts/run.sh chapter00_hello_torch

# 方式二：本章独立构建
cmake -S chapters/chapter00_hello_torch -B chapters/chapter00_hello_torch/build \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 -DTORCH_ROOT=/opt/libtorch
cmake --build chapters/chapter00_hello_torch/build -j
./chapters/chapter00_hello_torch/build/chapter00_hello_torch
```

预期关键输出片段：

```text
Torch version: 2.13.0
CUDA available: yes
Using device: cuda
x shape=[2, 3] dtype=float device=cpu
y = sum(x*x) ; grad at x: 2 4 6
trainable params (DemoModule) = 17
initial lr=0.001, betas=0.9,0.95, wd=0.01
after set_lr: 0.0001
```

---

## 本章 C++ / LibTorch 避坑清单

1. **成员变量必须 `{nullptr}` 初始化**：声明 `torch::nn::Linear fc_{nullptr};`，否则 C++ 默认构造函数会触发空句柄断言失败。
2. **索引张量一律用 `torch::kLong`**：传给 `Embedding`、`cross_entropy` 或切片索引的张量必须是 `int64_t`（`torch::kLong`），不能用 `int32`。
3. **跨设备对齐**：模型 `model->to(device)` 与输入张量 `x.to(device)` 缺一不可；打印或调用 `.item<T>()` 前必要时先 `.to(torch::kCPU)`。
4. **`c10::optional` 与 `c10::nullopt`**：LibTorch 内部接口大量使用 `c10::optional<int64_t>` 表达可选超参（如 `top_k`、`eos_id`）。

下一章，我们将用最简单的统计视角搭建一个 **Bigram 最小语言模型**，直观感受“下一个词预测”与贪心解码的局限性！
