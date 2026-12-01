# 第 13 章：推理模型实战 — Test-Time Scaling、规则奖励与 GRPO 强化学习深度剖析

> 配套工程：`chapters/chapter13_reasoning/`（独立 CMake 工程，产出：`reasoning_core` + 5 个基于 `gflags` 的独立可执行程序）

从 GPT-1 到 GPT-4，大模型进步的主轴一直是**堆叠预训练算力（Pretraining Scaling Law）**：更大的参数、更多的网页语料。但 2024–2025 年 OpenAI o1 与 DeepSeek-R1 的横空出世，正式开启了第二条增长曲线——**测试时算力缩放（Test-Time Compute Scaling）与基于可验证奖励的强化学习（RLVR / GRPO）**！

不再强迫模型在“一口气吐出第一个 Token”时就靠直觉猜对复杂数学题，而是**允许模型先在草稿纸上逐步演算、自我检查、探索多条路径，最后再给出笃定的结论**。

作为全书的压轴收官之章，我们将用纯 C++17 + LibTorch，基于 **Sky-T1-17k** 与 **GSM8K 数学应用题**，亲手打通现代推理模型的完整技术闭环，并用**真实的 50 题横向实验数据**，毫不掩饰地剖析三个常被论文轻描淡写、但工程实战中避无可避的深水区难点：

1. **为什么数学/代码 RL 要用“确定性规则奖励”，而不是昂贵的神经网络奖励模型（RM）？**
2. **GRPO 到底是怎么砍掉 Critic 网络省下一半显存的？**（从 REINFORCE → PPO → GRPO 的完整数学演进！）
3. **为什么多数投票（Majority@N）和 100 步 GRPO 在弱基座上反而出现了“掉点”？**（用概率论与“零优势停滞”给出严谨诊断与调优处方！）

---

## 本章代码地图

```text
chapters/chapter13_reasoning/
├── CMakeLists.txt             # 静态库 reasoning_core + train / serve / eval（依赖 gflags）
├── docs/compare-report.md     # 真实 GSM8K 50 题横向对比评测报告
├── core/
│   ├── reasoning_core.{h,cpp} # ReasoningItem、R1 Alpaca 提示模板、JSON/JSONL 加载
│   ├── reward.h               # 可验证规则奖励引擎（5 级答案提取 + 数值/分数等价 + 综合奖励）
│   ├── gen_utils.h            # Rollout 采样、completion log_probs、Top-k/p、vote、best-of-N
│   ├── sft_train.{h,cpp}      # 思维链 SFT 蒸馏训练引擎（含超长文本 regex 栈溢出防护）
│   └── rl_train.{h,cpp}       # GRPO 群体相对策略优化核心循环
├── train/src/{sft_train.cpp, rl_train.cpp}
├── serve/src/{reasoning_chat.cpp, reasoning_serve.cpp}
├── eval/src/eval_math.cpp     # 多模型 × 多策略 GSM8K 自动化评测
└── scripts/                   # build / download-data / convert_data_v2 / run / run-compare / report
```

---

## 1. 四大推理范式统一架构

本章在同一套 C++ 引擎上完整实现了构建推理模型的四条主流技术路线：

```mermaid
flowchart TD
    Base["预训练基座<br/>GPT-2 Small (124M) / Medium (355M)"]
    Base --> R1["路线 1：Test-Time Scaling（不改权重）<br/>greedy / majority@N (vote) / best-of-N"]
    Base --> R2["路线 2：CoT SFT 蒸馏（sft_train）<br/>模仿高质量长思维链 (Sky-T1 / GSM8K)"]
    Base --> R3["路线 3：纯 RL / R1-Zero 风格<br/>rl_train --weights base.safetensors"]
    R2 --> R4["路线 4：SFT 冷启动 + GRPO RL / R1 风格<br/>rl_train --init sft.pth"]
    R1 --> Eval["eval_math + report.py<br/>GSM8K 准确率 / 格式合规率 / 延迟横向对比"]
    R2 --> Eval
    R3 --> Eval
    R4 --> Eval
```

在数据预处理（`convert_data.py` / `convert_data_v2.py`）中，模型被要求严格按“**草稿区 + 答案区**”两段式作答（代码中思维定界符为纯文本 `think`，答案标签为 XML `<answer>...</answer>`）：

```text
think
Janet's ducks lay 16 eggs per day.
She eats 3 and uses 4 for muffins, leaving 16 - 3 - 4 = 9 eggs.
9 eggs × $2 = $18 per day.
think
<answer>18</answer>
```

---

## 2. 为什么可验证规则奖励（RLVR）颠覆了传统 RLHF？

在 ChatGPT 早期的 RLHF 中，需要雇佣大量标注员给回答排序、再单独训练一个庞大的神经网络**奖励模型（Reward Model, RM）**。但 RM 有一个顽疾——**奖励黑客（Reward Hacking）**：强化学习策略极其狡猾，很快就会发现 RM 的漏洞（比如故意写得很长、堆砌客套话），刷出高奖励分数，真实答题能力却不升反降！

DeepSeek-R1 证明了在数学、代码、逻辑等**客观可验证领域**，直接用确定性的规则验证器给结果打分，**完全免疫 Reward Hacking 且零额外显存开销**！

`core/reward.h` 实现了完整的规则奖励引擎：
1. **五级答案提取级联（`extract_answer`）**：按严格优先级依次尝试匹配 `<answer>...</answer>` → `\boxed{...}`（支持嵌套花括号深度配对）→ GSM8K 尾部 `#### ANSWER` → 正则 `the answer is ...` → 全文兜底；
2. **语义等价归一化（`answers_match`）**：剔除 `%`、`$`、`°`、千分位逗号、空格与尾句号，同时支持字符串精确匹配、浮点容差 $|d_p - d_r| \le 10^{-6}\max(1, |d_r|)$ 以及分数 `"a/b"` 的数值等价判断（例如 `1/2` 与 `0.50` 判为相等！）；
3. **格式 + 准确双维度综合奖励（`composite_reward`）**：
   $$R(y, y^*) = w_{\text{fmt}} \cdot R_{\text{fmt}}(y) + w_{\text{acc}} \cdot R_{\text{acc}}(y, y^*) \in [0, 1]$$
   - $R_{\text{fmt}}$：同时包含 `think` 与 `<answer>...</answer>` 得 `1.0`，仅含其一得 `0.5`，全无得 `0.0`；
   - $R_{\text{acc}}$：答案等价得 `1.0`，否则得 `0.0`；默认 $w_{\text{fmt}} = 0.5, w_{\text{acc}} = 0.5$。

---

## 3. 核心算法深挖：从 REINFORCE、PPO 到 GRPO 的数学演进

为什么强化学习不能像 SFT 那样直接拿交叉熵训？因为数学题的推理步骤千变万化，你不知道“标准草稿”该怎么写，你**只能拿到最终整条回答的一个标量对错奖励 $r \in [0, 1]$**！

### 3.1 从 REINFORCE 到 PPO，再到砍掉 Critic 的 GRPO

- **朴素 REINFORCE**：直接用奖励乘对数概率 $-\, r \cdot \log \pi_\theta(y \mid x)$。缺点是奖励方差极大（哪怕所有回答都答对得 `1.0`，高方差梯度也会让训练剧烈抖动）。
- **标准 PPO**：引入一个和策略模型同等大小的 **Critic（价值网络 $V_\phi$）** 预测基线分，计算优势 $A = r - V_\phi(x)$ 降低方差。致命痛点：**显存直接翻倍**，而且很难给长思维链的每个中间 Token 估准价值！
- **GRPO（Group Relative Policy Optimization，Shao et al., 2024）**：用一个天才般的想法彻底消灭了 Critic——**对同一道题 $x_i$，现场让当前模型采样一组 $G$ 条回答 $\{y_{i,1}, \dots, y_{i,G}\}$ 自己跟自己比！**

用这组 $G$ 个奖励的组内均值 $\mu_i$ 当基线、标准差 $\sigma_i$ 做归一化，直接算出**组内相对优势（Group-Relative Advantage）**：

$$\mu_i = \frac{1}{G}\sum_{g=1}^{G} r_{i,g}, \qquad \sigma_i = \sqrt{\frac{1}{G}\sum_{g=1}^{G} (r_{i,g} - \mu_i)^2 + 10^{-8}}, \qquad A_{i,g} = \frac{r_{i,g} - \mu_i}{\sigma_i}$$

- 组内答对的轨迹获得 **正优势（$A_{i,g} > 0$）** → 梯度更新拉高这条推理路径的对数概率；
- 组内答错的轨迹获得 **负优势（$A_{i,g} < 0$）** → 梯度更新压低这条错误路径的对数概率！

### 3.2 关键实现细节：只对 Completion Token 算策略梯度！

在 `core/rl_train.h` + `core/gen_utils.h` 的 `grpo_step()` 中，每步严格执行三阶段：

1. **Rollout 阶段（无梯度）**：对每个 Prompt $x_i$ 以 `temperature = 0.9, top_k = 50` 采样 $G$ 条补全序列；
2. **打分与组内归一化**：算出每条轨迹的 $r_{i,g}$ 与 $A_{i,g}$；
3. **策略梯度更新（开启梯度）**：调用 `compute_completion_log_probs(model, full_seq, prompt_len)`，对拼接后的整条序列 `[1, P + G]` 前向一次，但**精确切片 `logits[:, prompt_len - 1 : -1, :]`**，只收集模型自己生成的补全 Token 对数概率 $\log \pi_\theta(y_{i,g,t} \mid x_i, y_{i,g,<t})$（绝不对题目 Prompt 本身施加策略梯度！）：

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{B \cdot G} \sum_{i=1}^{B} \sum_{g=1}^{G} \left( A_{i,g} \cdot \frac{1}{|y_{i,g}|} \sum_{t=1}^{|y_{i,g}|} \log \pi_\theta(y_{i,g,t} \mid x_i, y_{i,g,<t}) \right)$$

随后执行 `total_loss.backward()`、`clip_grad_norm_(1.0)` 与 `AdamW` 更新。

::: info 教学简化版 vs 工业完整版 DeepSeek-R1 GRPO
为了在 ~150 行 C++ 内清晰呈现 GRPO 核心机制，本章单步 on-policy 实现省去了工业完整版中的两项保护机制：
1. **PPO 重要性采样比率裁剪**：$\min\!\left(\rho_t A, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A\right)$（用于同一批 rollout 重复更新多轮时防止步子迈太大）；
2. **参考模型 KL 散度惩罚**：$+\beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$（把更新后的模型轻轻拴在初始 SFT 模型附近，防止语言能力崩坏或格式退化）。
:::

---

## 4. 真实 GSM8K 实验深度复盘：坦诚面对小模型的物理极限！

我们在 GSM8K 训练集（7,473 题）微调 1 轮，并在测试集前 **50 题**（`max_new = 400`）上跑出了完整对比报告（详见 `chapters/chapter13_reasoning/docs/compare-report.md`）：

| 模型配置 | 解码策略 | 测试题数 | 准确率 (Acc) | 格式合规率 | 平均延迟 (ms) | 总耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SFT-GSM-small (124M)** | `greedy` | 50 | **0.0%** | 96.0% | 538.3 | 26.9 |
| **SFT-GSM-small (124M)** | `vote` (5×) | 50 | **2.0%** | 98.0% | 2,595.9 | 129.8 |
| **SFT-GSM-medium (355M)** | `greedy` | 50 | **10.0%** | 96.0% | 1,180.9 | 59.0 |
| **SFT-GSM-medium (355M)** | `vote` (5×) | 50 | **4.0%** | 100.0% | 5,552.0 | 277.6 |
| **RL-medium (SFT + 100 步 GRPO)** | `greedy` | 50 | **8.0%** | 98.0% | 997.7 | 49.9 |
| **RL-medium (SFT + 100 步 GRPO)** | `vote` (5×) | 50 | **0.0%** | 100.0% | 4,758.1 | 237.9 |

训练成本实测：SFT small **105 秒**（`val_loss = 1.221`）、SFT medium **335 秒**（`val_loss = 1.100`）、100 步 GRPO RL（`batch=1, group=2, lr=1e-6`）**208 秒**。

### 这张真实表格比任何“完美曲线”都更具含金量！让我们做三次硬核诊断：

#### 诊断 1：形式极易学会，逻辑受限于基座涌现门槛
仅仅 1 轮 SFT 就把格式合规率拉到 **96%–100%**，说明学“套模板”极其容易；但 124M 算术正确率为 `0%`，升到 355M 才突破到 `10%`（常见错误如把英文 `"half"` 算成乘 2）。推理能力高度依赖基座对数量关系与多步逻辑的涌现门槛。

#### 诊断 2：为什么多数投票（Majority@N）反而把 355M 从 10% 拉低到了 4%？
这是一个极具启发性的概率论事实！假设某道题正确答案的概率是 $p_{\text{correct}}$，而模型最常犯的某一个系统性错误答案的概率是 $p_{\text{wrong*}}$：
- **当 $p_{\text{correct}} > p_{\text{wrong*}}$**（较强模型，如准确率 > 40%）：随着采样数 $N$ 增加，大数定律让多数投票准确率单调飙升逼近 100%；
- **当 $p_{\text{correct}} < p_{\text{wrong*}}$**（弱基座，单次准确率仅 10%）：模型会高度一致地犯同一种系统性错误（比如把“一半”全算成“两倍”），随机采样引入温度噪声再投票，**反而放大了高频错误答案的胜率**，延迟却暴涨近 5 倍（5.5s vs 1.2s）！

#### 诊断 3：GRPO 的经典失效模式——“零优势停滞（Zero-Advantage Stall）”
为什么 100 步 GRPO 反让准确率微降至 8%？翻看训练日志 `rl_medium.log` 第 96–99 步，一行数字直接揭开谜底：
```text
step 96..99: mean_reward=0.5  loss=0.0
```
当基座单次准确率只有 $p = 0.1$ 而组大小仅设 **`group = 2`** 时，同一道题采样 2 条回答**全都答错（只拿到格式分 `0.5`）**的概率高达：
$$(1 - 0.1)^2 = \mathbf{81\%}！$$
一旦两条奖励同为 `[0.5, 0.5]`，组内均值 $\mu = 0.5$、差值 $r_{i,g} - \mu = 0$ → **优势 $A = 0$、梯度严格为 0**！绝大部分训练步骤根本没有产生有效更新信号，再加上缺少 KL 散度约束与学习率偏小（`1e-6`），模型略有漂移。

**实战 GRPO 调优处方**：
1. 增大组规模至 **`group = 4 ~ 8`**（将全错概率从 81% 压低至 $0.9^8 \approx 43\%$，大幅提高有效对比梯度密度）；
2. 过滤全同奖励样本（Dynamic Sampling，即 DAPO 论文的核心技巧）并调优学习率至 `1e-5`、拉长至 `500+` 步；
3. 补齐 **Reference Model KL 散度惩罚** 防止语言能力退化。

---

## 5. 编译、训练、交互、服务与批量评测命令

```bash
cd chapters/chapter13_reasoning

# 1. 编译全部 5 个可执行程序（需安装 libgflags-dev）
./scripts/build.sh

# 2. 下载并转换 Sky-T1-17k 与 GSM8K 数据集
./scripts/download-data.sh

# 3. 路线 2：思维链 SFT 蒸馏（GPT-2 Medium）
./scripts/run.sh sft_train \
  --data data/sft-train.json --size medium \
  --weights ../chapter07_instruction_tuning/data/gpt2-medium.safetensors \
  --epochs 1 --batch 2 --max_length 768 --lr 5e-5 --out data/medium-sft.pth

# 4. 路线 4：SFT 冷启动 + GRPO 强化学习（调优推荐 group=4, lr=1e-5）
./scripts/run.sh rl_train \
  --data data/rl-train.json --size medium \
  --init data/medium-sft.pth --out data/medium-rl.pth \
  --max_steps 100 --batch 1 --group 4 --max_new 256 \
  --lr 1e-5 --temperature 0.9 --top_k 50 --w_acc 0.5 --w_fmt 0.5 --seed 42

# 5. 命令行推理测试（支持 greedy / vote / beam / best-of）
./scripts/run.sh reasoning_chat --model data/medium-sft.pth --size medium \
  --strategy vote --samples 5 --max_new 384 \
  "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?"

# 6. 启动 HTTP 推理服务（默认 8080 端口，支持 GET /health 与 POST /v1/reason）
./scripts/run.sh reasoning_serve --model data/medium-sft.pth --size medium --port 8080
curl --noproxy '*' -X POST http://localhost:8080/v1/reason \
  -H 'Content-Type: application/json' \
  -d '{"instruction":"What is 15 * 12?","strategy":"vote","samples":5}'

# 7. 运行 GSM8K 批量横向对比并生成 Markdown 报告
./scripts/run.sh eval_math --data data/eval-test.json --size medium \
  --model data/medium-sft.pth --strategies greedy,vote \
  --names SFT-medium-greedy,SFT-medium-vote --max_new 400 --limit 50 \
  --out data/eval_medium.csv
python3 scripts/report.py --csv data/eval_medium.csv --out docs/compare-report.md
```

---

## 本章 C++ / LibTorch 工程避坑指南

1. **Sky-T1 长思维链引发 C++ `std::regex` 栈溢出**：C++ 标准库 `std::regex` 采用递归回溯引擎，遇到上万字符的长推理文本会直接栈溢出 `SIGSEGV`！`sft_train.h` 通过提前截断超过 `max_length * 4` 字符的样本巧妙化解了这一崩溃。
2. **`gflags` 参数请统一使用下划线**：源码中定义为 `DEFINE_int64(max_steps, ...)`、`--max_new`、`--max_length`、`--w_acc`、`--w_fmt`、`--no_cuda`，请按实际下划线拼写传参。
3. **GRPO 的 1024 上下文硬边界**：`sample_rollout` 内部会截断超出 `1024` 的历史，但 `compute_completion_log_probs` 会对 `prompt + completion` 整段前向——务必确保 `prompt_len + max_new <= 1024`，否则 `pos_emb` 索引越界！
4. **`beam_search` 占位说明**：当前 `gen_utils.h` 中的 `beam_search` 内部仅以 `top_k = beam_width` 采样一次作为接口占位，完整维护 $B$ 条累计对数概率束的束搜索留给读者进阶实现。

---

## 全书结语：从第一个张量到前沿推理引擎

恭喜你走完了这段横跨 **14 个完整 C++17 + LibTorch 工程** 的硬核旅程！

回顾一路走来的足迹，你已经亲手撕开了现代大语言模型的每一层黑盒：
- **底层基石**：张量 `Storage/Stride` 内存模型、Autograd 动态图、`TORCH_MODULE` 与 TF32 精度对齐（第 0–1 章）；
- **核心架构**：Byte-Level BPE、位置嵌入、4D 向量化多头因果注意力、残差流 Pre-LN 与 1.24 亿参数 GPT-2（第 2–4 章）；
- **训练与微调**：交叉熵与困惑度、Temperature/Top-k 采样、纯 C++ `safetensors` 解析器、局部解冻分类微调、355M Alpaca 指令微调、Warmup/余弦退火/全局范数裁剪与 LoRA 低秩适配（第 5–9 章）；
- **系统落地与前沿**：训练-推理分离 POSIX Socket HTTP 服务、NL → Bash 安全沙箱、多轮 Function Calling Agent（与位置偏置/数据缩放规律），直到基于可验证规则奖励的 CoT + GRPO 推理模型（第 10–13 章）。

如果意犹未尽，这里有四座值得你继续攀登的进阶高峰：
1. 给 `chapter10_serving/core/attention.h` 加上 **KV Cache**，亲眼见证长文本解码提速 5–10 倍；
2. 将第 4 章的 GPT-2 骨架升级为现代 **LLaMA / Qwen 架构**（RMSNorm + RoPE 旋转位置编码 + SwiGLU + 分组查询注意力 GQA）；
3. 为第 9 章补齐 **`merge_weights()`** 并支持按请求热切换多租户 LoRA 适配器；
4. 为第 13 章的 GRPO 补齐 **Reference Model KL 散度惩罚 + PPO Clipped Objective**，并在 Qwen2.5-1.5B/3B 级别底座上亲眼见证“顿悟时刻（Aha Moment）”的涌现！

愿这套亲手敲出来的底层认知，成为你驰骋 AI 工程世界最坚实的底气。
