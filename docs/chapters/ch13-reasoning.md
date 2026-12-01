# 第 13 章：推理模型实战 — Test-Time Scaling、SFT 蒸馏与 GRPO 强化学习

> 对应代码工程：`chapters/chapter13_reasoning/`（独立 CMake 工程，产出 `reasoning_core` + 5 个基于 `gflags` 的独立可执行程序）

作为全书的收官压轴之作，本章直奔当代大模型最前沿的战场——**推理模型（Reasoning LLM，如 OpenAI o1 / DeepSeek-R1）**！

我们将基于 **Sky-T1-17k** 与 **GSM8K 数学应用题基准**，用纯 C++17 + LibTorch 完整走通构建推理模型的四大技术路线，并用**真实跑出的对比实验数据（`docs/compare-report.md`）**，坦诚剖析小参数模型（124M / 355M）在多数投票（Majority Voting）与 **GRPO 强化学习** 中遇到的真实瓶颈与调优方向！

---

## 本章目标与代码结构

```text
chapters/chapter13_reasoning/
├── CMakeLists.txt             # 静态库 reasoning_core + train / serve / eval (依赖 gflags)
├── docs/compare-report.md     # 真实 GSM8K 50 题横向对比评测报告
├── core/
│   ├── reasoning_core.{h,cpp} # ReasoningItem、R1 Alpaca 提示模板、JSON/JSONL 加载
│   ├── reward.h               # 规则奖励引擎：答案提取级联、格式奖励、准确率奖励、综合奖励
│   ├── gen_utils.h            # Rollout 采样、completion log_probs、Top-k/p、majority@N、best-of-N
│   ├── sft_train.{h,cpp}      # 推理思维链 SFT 训练引擎（含长文本正则溢出防护）
│   └── rl_train.{h,cpp}       # GRPO 群体相对策略优化核心算法
├── train/src/
│   ├── sft_train.cpp          # 蒸馏 / CoT SFT 训练入口
│   └── rl_train.cpp           # 纯 RL 或 SFT+RL (GRPO) 训练入口
├── serve/src/
│   ├── reasoning_chat.cpp     # 支持 greedy / vote / beam / best-of 的推理 CLI
│   └── reasoning_serve.cpp    # HTTP 推理服务（GET /health, POST /v1/reason）
├── eval/src/eval_math.cpp     # 多模型 × 多策略 GSM8K 自动化评测并输出 CSV
└── scripts/                   # build / download-data / convert_data_v2 / run / run-compare / report
```

---

## 1. 四大推理范式全景

本章在一个统一代码底座上实现了 DeepSeek-R1 时代最具代表性的四种方法：

```mermaid
flowchart TD
    Base["预训练基座<br/>GPT-2 Small (124M) / Medium (355M)"]
    Base --> M1["路线 1：Test-Time Scaling<br/>greedy / majority@N (vote) / best-of-N"]
    Base --> M2["路线 2：CoT SFT 蒸馏<br/>sft_train (Sky-T1 / GSM8K)"]
    Base --> M3["路线 3：纯 RL (R1-Zero 风格)<br/>rl_train --weights base.safetensors"]
    M2 --> M4["路线 4：SFT 冷启动 + GRPO RL (R1 风格)<br/>rl_train --init sft.pth"]
    M1 --> Eval["eval_math + report.py<br/>GSM8K 准确率 / 格式合规率 / 延迟评测"]
    M2 --> Eval
    M3 --> Eval
    M4 --> Eval
```

### 思维链格式约定

`scripts/convert_data.py` / `convert_data_v2.py` 将 Sky-T1 和 GSM8K 统一转换为结构化推理格式（注意：代码中思维段定界符采用纯文本 `think`，答案段采用 XML 标签 `<answer>...</answer>`）：

```text
think
Step 1: Janet's ducks lay 16 eggs per day.
Step 2: She eats 3 and bakes 4, leaving 16 - 3 - 4 = 9 eggs.
Step 3: 9 eggs × $2 = $18 per day.
think
<answer>18</answer>
```

---

## 2. 规则奖励引擎（Rule-Based Verifiable Rewards，`core/reward.h`）

DeepSeek-R1 的核心突破之一在于：**对数学、代码等客观可验证任务，完全不需要昂贵且易被钻空子的神经网络奖励模型（RM），仅靠确定性规则奖励函数就能驱动强化学习！**

`core/reward.h` 实现了三大组件：

1. **五级答案提取级联（`extract_answer`）**：按优先级依次匹配 `<answer>...</answer>` → `\boxed{...}`（支持嵌套花括号配对）→ GSM8K 尾部 `#### ANSWER` → 正则 `the answer is ...` → 全文兜底；
2. **数值等价归一化（`answers_match`）**：剥离 `%`、`$`、`°`、逗号、空格与尾句号，同时支持字符串精确匹配、浮点容差 $|d_p - d_r| \le 10^{-6}\max(1, |d_r|)$ 以及分数 `"a/b"` 数值等价比较；
3. **综合奖励函数（`composite_reward`）**：
   $$R(y, y^*) = w_{\text{fmt}} \cdot R_{\text{fmt}}(y) + w_{\text{acc}} \cdot R_{\text{acc}}(y, y^*) \in [0, 1]$$
   - 格式奖励 $R_{\text{fmt}}$：同时包含 `think` 与 `<answer>...</answer>` 得 `1.0`，仅含其一得 `0.5`，全无得 `0.0`；
   - 准确率奖励 $R_{\text{acc}}$：提取答案匹配标准答案得 `1.0`，否则 `0.0`；
   - 默认权重 $w_{\text{fmt}} = 0.5, w_{\text{acc}} = 0.5$。

---

## 3. GRPO（Group Relative Policy Optimization）核心原理与 C++ 实现

传统 PPO 需要额外训练并维护一个与策略模型同等庞大的 **Critic（价值网络）**，显存直接翻倍。**GRPO（Shao et al., 2024）** 彻底砍掉了 Critic，改用**同一问题采样一组 $G$ 条回答的组内相对排名**来估计优势函数（Advantage）！

在 `core/rl_train.h` 的 `grpo_step()` 中，每一步分为清晰的三个阶段：

### 阶段 1：群体 Rollout 采样（无梯度）

对批次中每道题 $x_i$，以温度 $T = 0.9, \text{top\_k} = 50$ 独立采样 $G$（`group_size`）条完整推理轨迹 $\{y_{i,1}, \dots, y_{i,G}\}$ 并用规则引擎计算奖励 $\{r_{i,1}, \dots, r_{i,G}\}$。

### 阶段 2：组内相对优势归一化

$$\mu_i = \frac{1}{G}\sum_{g=1}^{G} r_{i,g}, \qquad \sigma_i = \sqrt{\frac{1}{G}\sum_{g=1}^{G} (r_{i,g} - \mu_i)^2 + 10^{-8}}, \qquad A_{i,g} = \frac{r_{i,g} - \mu_i}{\sigma_i}$$

- 组内表现高于平均分的轨迹获得正优势（$A_{i,g} > 0$）→ **提高其生成概率**；
- 表现低于平均分的轨迹获得负优势（$A_{i,g} < 0$）→ **压低其生成概率**。

### 阶段 3：策略梯度更新（带梯度）

调用 `compute_completion_log_probs(model, full_seq, prompt_len)` 仅对**模型自己生成的补全部分**计算每个 token 的对数概率 $\log \pi_\theta(y_t \mid x, y_{<t})$，构造简化版单步策略梯度损失（配合全局梯度裁剪 `max_norm = 1.0`）：

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{B \cdot G} \sum_{i=1}^{B} \sum_{g=1}^{G} \left( A_{i,g} \cdot \frac{1}{|y_{i,g}|} \sum_{t=1}^{|y_{i,g}|} \log \pi_\theta(y_{i,g,t} \mid x_i, y_{i,g,<t}) \right)$$

> 教学简化说明：相比工业级 DeepSeek-R1 GRPO，本章单步 on-policy 实现省去了 PPO 重要性采样比率裁剪 $\text{clip}(r_t, 1-\epsilon, 1+\epsilon)$ 与参考模型 KL 散度惩罚 $\beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$，让整套 RL 循环在 ~150 行 C++ 内清晰可读。

---

## 4. 真实 GSM8K 实验结果与深度复盘（`docs/compare-report.md`）

在 GSM8K 训练集（7,473 题）训练 1 Epoch，并在 GSM8K 测试集前 **50 题**（`max_new = 400`）上实测结果如下：

| 模型配置 | 解码策略 | 测试题数 | 准确率 (Acc) | 格式合规率 | 平均延迟 (ms) | 总耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SFT-GSM-small (124M)** | `greedy` | 50 | **0.0%** | 96.0% | 538.3 | 26.9 |
| **SFT-GSM-small (124M)** | `vote` (5×) | 50 | **2.0%** | 98.0% | 2,595.9 | 129.8 |
| **SFT-GSM-medium (355M)** | `greedy` | 50 | **10.0%** | 96.0% | 1,180.9 | 59.0 |
| **SFT-GSM-medium (355M)** | `vote` (5×) | 50 | **4.0%** | 100.0% | 5,552.0 | 277.6 |
| **RL-medium (SFT + 100 步 GRPO)** | `greedy` | 50 | **8.0%** | 98.0% | 997.7 | 49.9 |
| **RL-medium (SFT + 100 步 GRPO)** | `vote` (5×) | 50 | **0.0%** | 100.0% | 4,758.1 | 237.9 |

训练成本实测：
- **SFT small (124M)**：`batch=4, max_length=768, lr=5e-5` → **105 秒**（`val_loss = 1.221`）；
- **SFT medium (355M)**：`batch=2, max_length=768, lr=5e-5` → **335 秒**（`val_loss = 1.100`）；
- **GRPO RL medium**：100 步，`batch=1, group=2, max_new=256, lr=1e-6` → **208 秒**（GPU 利用率 99%）。

### 这份真实数据教会我们的 3 条硬核经验

1. **基座规模决定推理下限**：仅 1 轮 SFT 就足以把格式合规率拉到 **96%–100%**，但 124M 模型算术推理完全吃力（0%），升级到 355M 后立刻跃升至 10%（典型错误如把“一半 half”误解为“两倍 twice”）。
2. **多数投票（Self-Consistency）并非万能药**：当基座单次准确率仅 ~10% 时，`vote` 反而把 355M 的准确率从 10% 拉低到了 4%（耗时却暴涨 4.7 倍）！数学上，只有当正确答案的采样概率显著高于**任何一个单一错误答案**时，多数投票才会放大正确率；弱模型常会高度一致地犯同一种算术错误。
3. **GRPO 的“零优势停滞（Zero-Advantage Stall）”现象**：当 `group = 2` 且模型正确率只有 10% 时，超过 80% 的步骤里 2 条采样全都答错但格式正确——两者奖励同为 `0.5`，导致组内方差为 0、**优势 $A_{i,g} = 0$、损失 `loss = 0`**（在 `rl_medium.log` 第 96–99 步清晰可见），几乎没有有效梯度信号，加上缺少 KL 惩罚与步数过少（100 步），反令准确率微降至 8%。
   - **实战调优处方**：增大 `group = 4 ~ 8` 提高组内采样出至少一条正确解的概率、调高学习率至 `lr = 1e-5`、训练 `500+` 步，并加入 KL 散度正则项防止策略漂移！

---

## 5. 编译、训练、对话、服务与评测命令

```bash
cd chapters/chapter13_reasoning

# 1. 编译全部 5 个可执行程序（依赖 libgflags-dev）
./scripts/build.sh

# 2. 下载并转换 Sky-T1-17k 与 GSM8K 数据集
./scripts/download-data.sh

# 3. SFT 思维链微调（GPT-2 Medium）
./scripts/run.sh sft_train \
  --data data/sft-train.json --size medium \
  --weights ../chapter07_instruction_tuning/data/gpt2-medium.safetensors \
  --epochs 1 --batch 2 --max_length 768 --lr 5e-5 --out data/medium-sft.pth

# 4. SFT + GRPO 强化学习继续训练
./scripts/run.sh rl_train \
  --data data/rl-train.json --size medium \
  --init data/medium-sft.pth --out data/medium-rl.pth \
  --max_steps 100 --batch 1 --group 4 --max_new 256 \
  --lr 1e-5 --temperature 0.9 --top_k 50 --w_acc 0.5 --w_fmt 0.5 --seed 42

# 5. 命令行推理测试（支持 greedy / vote / beam / best-of）
./scripts/run.sh reasoning_chat --model data/medium-sft.pth --size medium \
  --strategy vote --samples 5 --max_new 384 \
  "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?"

# 6. 启动 HTTP 推理服务（默认 8080 端口）
./scripts/run.sh reasoning_serve --model data/medium-sft.pth --size medium --port 8080
curl --noproxy '*' -X POST http://localhost:8080/v1/reason \
  -H 'Content-Type: application/json' \
  -d '{"instruction":"What is 15 * 12?","strategy":"vote","samples":5}'

# 7. 运行 GSM8K 批量对比评测并生成 Markdown 报告
./scripts/run.sh eval_math --data data/eval-test.json --size medium \
  --model data/medium-sft.pth --strategies greedy,vote \
  --names SFT-medium-greedy,SFT-medium-vote --max_new 400 --limit 50 \
  --out data/eval_medium.csv
python3 scripts/report.py --csv data/eval_medium.csv --out docs/compare-report.md
```

---

## 本章 C++ / LibTorch 工程避坑清单

1. **长推理文本触发 `std::regex` 栈溢出**：Sky-T1 的长思维链样本可达上万字符，C++ 标准库 `std::regex` 在匹配超长文本时会直接**栈溢出段错误（Stack Overflow）**！`sft_train.h` 通过提前截断超过 `max_length * 4` 字符的样本巧妙规避了此崩溃。
2. **`gflags` 下划线参数名**：本章代码使用 `DEFINE_int64(max_steps, ...)`、`DEFINE_int64(max_new, ...)` 等定义，命令行请统一使用下划线形式（`--max_steps`、`--max_new`、`--max_length`、`--w_acc`、`--w_fmt`、`--no_cuda`）。
3. **`compute_completion_log_probs` 的 1024 上下文边界**：`sample_rollout` 在生成时会截断超过 1024 的上下文，但 `compute_completion_log_probs` 直接对整条 `full_seq` 执行前向传播——若 `prompt_len + max_new > 1024`，会越界触发 `pos_emb` 索引错误！训练时务必确保 `prompt_len + max_new <= 1024`。
4. **`beam_search` 占位说明**：当前 `gen_utils.h` 中的 `beam_search` 是教学简化占位（内部调用一次 `top_k = beam_width` 采样），真正维护 $B$ 条累计对数概率束的完整 Beam Search 留作进阶扩展。

---

## 全书结语：从第一个张量到推理模型

恭喜你走完了从 **第 0 章 `Hello LibTorch`** 到 **第 13 章 `GRPO 推理模型`** 的完整旅程！

回顾这一路，你已经亲手用 C++17 与 LibTorch 写过：
- 张量内存布局、Autograd 与 CUDA 精度控制（第 0–1 章）；
- 字节级 BPE 分词、因果多头注意力与 1.24 亿 / 3.55 亿参数 GPT-2（第 2–4 章）；
- 预训练、`safetensors` 解析器、分类微调、Alpaca 指令微调、Warmup/余弦衰减/梯度裁剪与 LoRA（第 5–9 章）；
- 零依赖 HTTP 推理服务、NL → Bash、Function Calling 多轮 Agent 以及 CoT + GRPO 推理模型（第 10–13 章）。

下一步可以继续探索的硬核方向：实现 **KV Cache** 与 **FlashAttention** 加速推理、引入 **RoPE 旋转位置编码 + SwiGLU + RMSNorm + GQA** 将模型升级为现代 LLaMA/Qwen 架构、或者为第 13 章的 GRPO 补齐 **Reference Model KL 散度惩罚**与 **PPO Clipped Objective**。祝你在大模型底层工程的道路上越走越远！
