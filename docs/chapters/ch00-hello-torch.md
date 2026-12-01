# 第 0 章：Hello LibTorch — 从内存布局到自动微分的底层全景

> 配套工程：`chapters/chapter00_hello_torch/`（可执行目标：`chapter00_hello_torch`）

当你写下 `y = x @ w` 这行 Python 代码时，PyTorch 在幕后替你悄悄完成了设备调度、步长计算、BLAS 核函数派发与反向传播图构建。这种“丝滑”在写原型时非常爽，但一旦你要排查显存莫名飙升、定位 C++ 线上推理的精度漂移，或者从零手写一个自定义 Transformer 模块，黑盒就会变成绊脚石。

这一章，我们不按部就班地背诵 API 手册，而是带着四个底层工程问题切入 **C++17 + LibTorch**：

1. **张量（Tensor）在内存里到底长什么样？** 为什么 `transpose()` 耗时几乎为零，而紧接着调 `view()` 却可能直接崩溃？
2. **自动微分（Autograd）是怎么算出梯度的？** 为什么给权重直接原地赋值会触发运行时异常？
3. **C++ 没有 Python 的动态属性拦截，`nn::Module` 如何追踪子模块与参数？**
4. **同样的代码跑在 CPU 和 RTX 4080 上，为什么矩阵乘法结果会有微小差异？**

搞透这四个问题，后面十三章的每一行 LibTorch 代码对你来说都将是完全透明的。

---

## 本章代码地图

```text
chapters/chapter00_hello_torch/
├── CMakeLists.txt    # 调用 cmake/libtorch.cmake 封装的 add_libtorch_executable
└── main.cpp          # §A ~ §K 共 11 段独立实验，贯穿全书所有 LibTorch 核心原语
```

---

## 1. 剥开张量的外壳：Storage、Size 与 Stride

初学者常把二维张量想象成 C++ 里的 `float a[2][3]`，但在深度学习框架中，张量是一个**“元数据视图（Metadata View）+ 底层一维连续内存（Storage）”**的分离结构：

```mermaid
flowchart LR
    subgraph Meta["Tensor 头部元数据（极轻量）"]
        S["sizes = [2, 3]"]
        St["strides = [3, 1]"]
        Off["storage_offset = 0"]
        DT["dtype = float32 / device = cuda:0"]
    end
    subgraph Mem["底层 Storage（一维线性连续内存）"]
        M["[ 1.0 | 2.0 | 3.0 | 4.0 | 5.0 | 6.0 ]"]
    end
    Meta -->|"索引 (i, j) ↦ offset + i*3 + j*1"| Mem
```

### 手算理解步长（Stride）与零拷贝转置

对于形状为 `[2, 3]` 的行优先矩阵 $X = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$，元素 `(i, j)` 在一维内存中的真实偏移量是：

$$\text{index}(i, j) = \text{offset} + i \times \text{stride}_0 + j \times \text{stride}_1 = 0 + 3i + 1j$$

当你调用 `auto xt = x.transpose(0, 1);` 时，LibTorch **一个字节的内存都没有搬动**！它只是新建了一个 Tensor 头部，把 `sizes` 改成 `[3, 2]`，把 `strides` 交换成 `[1, 3]`：
- 此时访问 `xt[2][1]`：`offset + 2 * 1 + 1 * 3 = 5` → 恰好指向原始内存里的 `6.0`；
- 代价是 `xt.is_contiguous()` 变成了 **`false`**（因为逻辑上相邻的 `xt[0][0]=1` 与 `xt[0][1]=4` 在物理内存里隔了 3 个元素）。

这就是为什么第 3 章多头注意力合并维度时，直接写 `.transpose(1, 2).view({B, T, D})` 会立刻抛异常——**`view()` 要求底层内存严格按行优先连续排列**！必须先调用 `.contiguous()` 按新逻辑顺序重排出一份连续内存，再做零拷贝 `view()`（或直接使用必要时自动拷贝的 `.reshape()`）。

### 常用张量构造与 `from_blob` 的所有权陷阱

| 场景 | Python PyTorch | C++ LibTorch |
| :--- | :--- | :--- |
| 字面量构造 | `torch.tensor([[1., 2.], [3., 4.]])` | `torch::tensor({ {1.0f, 2.0f}, {3.0f, 4.0f} })` |
| 长整型下标 | `torch.arange(0, 6, dtype=torch.long)` | `torch::arange(0, 6, torch::TensorOptions().dtype(torch::kLong))` |
| 从 `std::vector` | `torch.tensor(vec, dtype=torch.long)` | `torch::tensor(vec, torch::kLong)` |
| 零拷贝包装裸指针 | `torch.from_numpy(arr)` | `torch::from_blob(ptr, {2, 3}, torch::kFloat)` |

::: danger `torch::from_blob` 不会接管内存所有权！
这是 C++ 转 LibTorch 最容易引发 `SIGSEGV` 的坑之一。`torch::from_blob(raw_ptr, sizes, options)` 只是借用外部指针构造了一个 Tensor 视图，析构时既不 `free` 也不拷贝。如果你的原始 `std::vector<char>` 是函数局部变量，函数一返回，该 Tensor 内部指针瞬间悬空！

**黄金法则**：只要外部缓冲区生命周期短于 Tensor，立刻在末尾链式追加 `.clone()`（如第 5 章解析 `safetensors` 文件时的 `torch::from_blob(ptr, shape, opts).clone()`），把数据安全复制进 LibTorch 自己托管的 `Storage` 中。
:::

---

## 2. 自动微分（Autograd）：动态计算图与两个关键约束

训练大语言模型的本质，是把交叉熵损失对上亿个权重求偏导。LibTorch 通过 **Tape-based Autograd（动态计算图）** 自动完成链式法则：

1. 当任意输入张量设置 `requires_grad(true)` 后，所有作用在它身上的可微算子都会顺手在后台挂出一个 `Node`（记录反向求导函数 `grad_fn` 与前向保存的中间激活）；
2. 调用标量张量的 `.backward()` 后，Autograd 引擎从输出沿计算图反向拓扑遍历，用雅可比-向量积（VJP）把梯度累加到每个叶子张量的 `.grad()` 字段中。

以 `main.cpp` §E 的最小闭环为例：设 $x = [1, 2, 3]$，前向计算 $y = \sum_{i=1}^{3} x_i^2$，则反向梯度为 $\frac{\partial y}{\partial x_i} = 2x_i = [2, 4, 6]$：

```cpp
auto xg = torch::tensor(
    {1.0f, 2.0f, 3.0f},
    torch::TensorOptions().dtype(torch::kFloat).requires_grad(true));
auto yg = (xg * xg).sum();
yg.backward();
std::cout << xg.grad() << "\n";  // 输出: 2, 4, 6
```

### 实战中最容易踩的两个 Autograd 细节

1. **梯度默认累加，不会自动清零**：连续调用两次 `backward()`，`.grad()` 会变成两倍。因此训练循环每一步开头必须调用 `optimizer.zero_grad()`（这恰恰也是**梯度累积 Gradient Accumulation** 得以成立的底层机制——刻意不清空梯度、跑几个小 micro-batch 后再 `step()`！）。
2. **叶子节点禁止在开启梯度时做原地修改（In-place Op）**：所有模型权重都是计算图的叶子节点（`is_leaf() == true` 且 `requires_grad() == true`）。如果直接写 `weight.copy_(pretrained)`，Autograd 会担心破坏反向传播依赖而直接抛出运行时异常。凡是推理、评估或手动加载权重，一律用 RAII 守卫关闭追踪：

```cpp
{
  torch::NoGradGuard no_grad;
  // 作用域内不分配计算图节点，显存大幅下降，且允许安全地原地 copy_ 权重
  weight.copy_(pretrained);
}
```

---

## 3. 彻底理解 `TORCH_MODULE` 与 PImpl 设计模式

Python 的 `nn.Module` 靠动态语言魔法（`__setattr__`）自动扫描你挂在 `self` 上的层。C++ 没有运行时反射，LibTorch 因此采用了一种经典的 **PImpl（Pointer to Implementation）双类架构**：

```mermaid
flowchart LR
    subgraph Handle["DemoModule（值语义智能指针外壳）"]
        Ptr["std::shared_ptr&lt;DemoModuleImpl&gt;"]
    end
    subgraph Impl["DemoModuleImpl : public torch::nn::Module"]
        M["submodules_: fc, drop"]
        P["parameters_: scale"]
        B["buffers_: bias"]
    end
    Handle -->|"operator-> 访问成员"| Impl
```

- 你编写实现类 `DemoModuleImpl`，继承 `torch::nn::Module`；
- 紧接着用宏 `TORCH_MODULE(DemoModule);` 生成值语义句柄类 `DemoModule`（本质是 `torch::nn::ModuleHolder<DemoModuleImpl>`，内部持有一个 `std::shared_ptr<DemoModuleImpl>`）；
- 因此，把 `DemoModule` 按值传给函数**不会深拷贝上亿权重**，只是增加了一次引用计数！

看懂下面这段标准模板，全书所有自定义层（Attention、LayerNorm、GPTModel、LoRA）都长这样：

```cpp
class DemoModuleImpl : public torch::nn::Module {
 public:
  DemoModuleImpl(int64_t in_dim, int64_t hidden_dim) {
    // 1. 子模块：纳入 parameters()、to(device)、train()/eval() 与序列化
    fc_      = register_module("fc", torch::nn::Linear(in_dim, hidden_dim));
    dropout_ = register_module("drop", torch::nn::Dropout(0.1));
    // 2. 自定义可训练参数：参与反向传播与优化器更新
    scale_   = register_parameter("scale", torch::tensor(1.0).reshape({1}));
    // 3. 持久化缓冲区：不求梯度，但随 model->to(device) 自动迁移设备
    bias_    = register_buffer("bias", torch::arange(0, hidden_dim, torch::kFloat));
  }

  torch::Tensor forward(torch::Tensor x) {
    auto h = torch::relu(fc_->forward(x)) * scale_;  // (B, H) * (1,) 广播
    h = h.masked_fill(h <= 0, -1e9);
    return h.mean(-1, /*keepdim=*/true);
  }

  torch::nn::Linear fc() { return fc_; }

 private:
  torch::nn::Linear  fc_{nullptr};       // 必须显式初始化为 {nullptr}！
  torch::nn::Dropout dropout_{nullptr};
  torch::Tensor      scale_;
  torch::Tensor      bias_;
};
TORCH_MODULE(DemoModule);
```

### 为什么成员变量必须写 `{nullptr}`？

`torch::nn::Linear` 是 `ModuleHolder<LinearImpl>`，它的默认构造函数会尝试用空参数构造一个 `LinearImpl`（触发静态断言或参数缺失错误）。加上 `{nullptr}` 后，才会在进入构造函数体之前安全置空，再由 `register_module(...)` 赋值。

### 三种注册方式的精确分工

| 注册 API | 参与梯度更新？ | 随 `.to(device)` 迁移？ | 写入 `torch::save`？ | 典型用途 |
| :--- | :---: | :---: | :---: | :--- |
| `register_module` | 视子模块内部而定 | 是 | 是 | `Linear`、`Embedding`、`MultiHeadAttention` |
| `register_parameter` | **是** | 是 | 是 | `LayerNorm` 的 `scale/shift`、`LoRA` 的 `A/B` |
| `register_buffer` | **否** | 是 | 是 | 因果注意力上三角掩码 `mask` |

验证 `DemoModule(3, 4)` 的参数核算：`fc.weight` $(4 \times 3 = 12)$ + `fc.bias` $(4)$ + `scale` $(1)$ = **17 个可训练参数**，`bias_` 作为 buffer 不计入优化器。

::: danger 千万别把 `TORCH_MODULE` 放进匿名命名空间！
不要把 `*Impl` 和 `TORCH_MODULE(Name)` 放进 `namespace { ... }` 里。`torch::save` / `torch::load` 依赖 C++ 的 **ADL（参数依赖查找）** 去定位 `torch::serialize::operator<< / >>`，匿名命名空间会切断 ADL 查找链导致模板编译报错。务必放在全局命名空间或具名命名空间（如 `namespace ch4`）中。
:::

---

## 4. 跨设备数值一致性：CPU 种子 + 关闭 TF32

在 NVIDIA RTX 30/40 系 GPU 上跑实验，很多工程师都遇到过一个诡异现象：**固定了同样的 `manual_seed(123)`，为什么 GPU 和 CPU 算出来的 logits 不一样？**

背后其实藏着两个底层硬件机制：

1. **随机数生成器架构不同**：CPU 使用经典的 Mersenne Twister（MT19937），而 CUDA 为了百万线程并行使用计数器式 RNG（Philox）。如果直接在 CUDA 上初始化模型，权重从一开始就不同。
   - **解法**：全书所有章节一律**先在 CPU 上 `torch::manual_seed(123)` 构造并初始化模型，最后再 `model->to(device)`**。
2. **TF32（TensorFloat-32）的尾数截断**：标准 IEEE-754 FP32 拥有 **23 位尾数**（约 7 位十进制有效数字），而 Ampere/Ada 架构的 Tensor Core 为了提速，默认在 cuBLAS 矩阵乘法中悄悄把 FP32 截断成 **10 位尾数**的 TF32（精度接近 FP16）！单层误差不到 $10^{-3}$，但经过 12 层 Transformer 放大后会肉眼可见地偏移。
   - **解法**：在 `main()` 开头显式关闭 TF32：

```cpp
torch::manual_seed(123);
at::globalContext().setAllowTF32CuBLAS(false);  // 强制严格 IEEE-754 FP32
```

> 工程权衡：教学与调试阶段关闭 TF32 能让 GPU 与 CPU 结果对齐到小数点后 4 位；到了第 11–13 章大规模训练追求吞吐时，如果你不在意末位浮点对齐，开启 TF32（或 BF16 混合精度）能显著加快训练速度。

---

## 5. 优化器、动态改学习率与检查点保存（§H / §J）

现代大模型训练几乎标配 `AdamW`（我们将在第 5 章拆解它与 L2 正则的数学差别）。LibTorch 的标准 5 步训练循环如下：

```cpp
torch::optim::AdamW opt(
    model->parameters(),
    torch::optim::AdamWOptions(1e-3).betas({0.9, 0.95}).weight_decay(0.01));

opt.zero_grad();
auto logits = model->forward(x_dev);
auto loss   = logits.pow(2).mean();
loss.backward();
opt.step();
```

需要特别记住：**LibTorch 优化器本身没有 `opt.set_lr()` 接口**，第 8 章实现 Warmup 和余弦衰减时，我们必须遍历 `param_groups()` 修改选项：

```cpp
// 通用方式读写学习率
double cur_lr = opt.param_groups().front().options().get_lr();
opt.param_groups().front().options().set_lr(1e-4);

// 访问 AdamW 专属字段（betas / weight_decay）时需向下转型
auto& adam_opts = static_cast<torch::optim::AdamWOptions&>(
    opt.param_groups().front().options());
```

模型序列化则极为简洁（但加载时务必包裹 `NoGradGuard`）：

```cpp
torch::save(model, "/tmp/chapter01_demo_model.pt");

DemoModule loaded(3, 4);
{
  torch::NoGradGuard no_grad;
  torch::load(loaded, "/tmp/chapter01_demo_model.pt");
}
```

---

## 6. 编译、运行与输出核对

```bash
# 顶层统一构建与运行
./scripts/build.sh
./scripts/run.sh chapter00_hello_torch

# 或仅独立构建本章
cmake -S chapters/chapter00_hello_torch -B chapters/chapter00_hello_torch/build \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 -DTORCH_ROOT=/opt/libtorch
cmake --build chapters/chapter00_hello_torch/build -j
./chapters/chapter00_hello_torch/build/chapter00_hello_torch
```

核对关键输出（确认 LibTorch、CUDA 与自动微分全部就绪）：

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

## 本章核心小结

- **内存视角**：Tensor = 轻量元数据（`sizes`/`strides`/`offset`）+ 一维连续 `Storage`；转置零拷贝但破坏连续性，`view()` 前记得 `.contiguous()`，`from_blob()` 后记得 `.clone()`。
- **求导视角**：叶子权重严禁在开启梯度时原地修改，推理与加载权重必须使用 `torch::NoGradGuard`。
- **封装视角**：`*Impl` + `TORCH_MODULE` 构成值语义智能指针外壳，子模块句柄以 `{nullptr}` 声明，不可放进匿名命名空间。
- **索引铁律**：传给 `Embedding`、`cross_entropy` 或索引切片的下标张量一律使用 `torch::kLong`（`int64_t`）。

工具箱已经擦亮。下一章，我们先不急着堆神经网络，而是用最朴素的统计模型——**Bigram**——亲手揭开“语言模型到底在预测什么”的第一层神秘面纱。
