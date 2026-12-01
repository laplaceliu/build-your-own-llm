# chapter12_toolcalling/data

本目录存放训练数据 + 模型权重，按设计**不入库**（见仓库根 `.gitignore`）。

```
data/
├── raw/                         # Hermes-function-calling-v1 原始 3 个 JSON (~58 MB, 不入库)
│   ├── func-calling.json
│   ├── func-calling-singleturn.json
│   ├── glaive-function-calling-5k.json
│   └── all-merged.json          # tool_merge 产物 (不入库)
├── toolcall-data.json           # Alpaca 格式训练数据 (tool_convert 生成, 不入库)
├── toolcall-sft-medium.pth      # SFT 后 medium 模型 (~1.6 GB, 不入库)
└── smoke/
    └── toolcall-smoke.json      # 12 条 smoke 样本 (入库; 用例手写, instruction 经 chat_template 渲染)
```

## 文件说明

### `raw/*.json`（Hermes 3 件）
- `func-calling.json` / `func-calling-singleturn.json` / `glaive-function-calling-5k.json`
  - 来源：[NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1)
  - 格式：JSON 数组，`{"conversations": [{"from": "system|human|gpt|tool", "value": "..."}, ...], "tools": "<工具定义数组字符串>"}`
  - 大小：共约 58 MB / 8995 条对话
  - **不入库**；用 `./scripts/run.sh download` 重新拉取

### `toolcall-data.json`
- 来源：`tool_convert`（原 scripts/convert_data.py，已改为 C++）把 Hermes JSON 拍平为 Alpaca
- 格式：JSON 数组 `{"instruction": "<system + tools + user + 历史>", "input": "", "output": "<assistant 该写的内容>"}`
- 大小：取决于 max-len 过滤后保留多少
- **不入库**；用 `./scripts/run.sh convert` 重新生成

### `toolcall-sft-medium.pth`
- 来源：`scripts/train-background.sh` 训练生成
- 大小：约 1.7 GB（gpt2-medium fp32 权重）
- **不入库**；用 `./scripts/run.sh download-weights && ./scripts/run.sh train` 重新训练

### `smoke/toolcall-smoke.json`（已入库）
- 12 条手写对话（英文——语料 16326 条 human 轮无中文），query 与期望参数
  取自语料 [get_stock_price, get_movie_details] 家族原文 + 单轮 / 多轮 / 自然语言收尾
- 用于 `scripts/run.sh smoke` 快速验证 chat 二进制能跑通（不需要训练权重），
  也是书稿 12.4 的"零训练基线"

## 数据格式示例

### Hermes 原始（输入）
```json
{
  "conversations": [
    {"from": "system", "value": "...<tools>[...工具定义...]</tools>"},
    {"from": "human",  "value": "What is the stock price of Apple?"},
    {"from": "gpt",    "value": "<tool_call>\n{\"name\": \"get_stock_price\", \"arguments\": {\"company\": \"Apple\"}}\n</tool_call>"},
    {"from": "tool",   "value": "<tool_response>\n{\"name\": \"get_stock_price\", \"content\": {\"stock_price\": \"$150.75\"}}\n</tool_response>"},
    {"from": "gpt",    "value": "Apple is trading at $150.75."}
  ]
}
```

### Alpaca 拍平后（输出）
实际渲染见 `chat/chat_template.cpp`（唯一模板源），形如：
```
<|im_start|>system
<tools>
[ {"description": "...", "name": "...", "parameters": {...}}, ... ]
</tools>
<|im_end|>
<|im_start|>user
What is the stock price of Apple?
<|im_end|>
<|im_start|>assistant
```
对应 `output` 为 `<tool_call>\n{...}\n</tool_call>` 或自然语言回复。多轮样本的
instruction 里包含之前的 assistant 轮与 `<tool_response>` 包裹的工具结果轮
（语料 7860 个工具轮全部是这个形状，dispatcher 回喂同形）。

## 重新生成数据

```bash
cd chapter12_toolcalling
./scripts/run.sh download          # 拉 Hermes 原始
./scripts/run.sh merge             # 合并 data/raw/*.json → all-merged.json
./scripts/run.sh convert           # 生成 toolcall-data.json

# 可选：限制大小（避免超出 gpt2-medium 1024 上下文）
./build/tool_convert \
    --in data/raw/all-merged.json \
    --out data/toolcall-data.json \
    --max-len 2048 --shuffle --limit 10000
```

## 不入库的考虑

- **隐私 / 合规**：HuggingFace 上 Hermes 数据是 CC-BY-NC-4.0（NC = 非商业），不适合进仓库 license
- **体积**：原始 58 MB + Alpaca ~25 MB + 模型 1.6 GB，加起来近 2 GB 进 git 仓库是个灾难
- **可重现**：`download-data.sh + tool_convert` 是确定性的（除非上游变更）

需要还原时直接 `./scripts/run.sh download && merge && convert`，各步骤都是幂等的（已存在就跳过）。