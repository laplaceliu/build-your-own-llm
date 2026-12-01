// chapters/chapter12_toolcalling/chat/generator.h
// ---------------------------------------------------------------------------
// 贪心解码器：模型只加载一次，多轮复用同一个 Generator。
//
// "模型只加载一次"是本章从 Python 迁到 C++ 的主要动机（教程 12.3）：
// 原 Python 版每轮都要重新起进程、重新加载 355M 权重，多轮会话的绝大部分
// 时间花在加载上。C++ 版把循环放进进程内，权重只 load 一次。
//
// stop 串机制（教程 12.3）：生成文本尾部一旦命中 stop 串就立即返回。
//   </tool_call>    —— JSON 已完整，再解码只会续出多余内容干扰解析
//   <tool_response> —— 模型在替工具"作答"（越界），立即截断
// ---------------------------------------------------------------------------
#pragma once

#include <string>
#include <vector>

#include <torch/torch.h>

namespace toolcall {

struct GenerationResult {
  std::string text;            // 生成的文本（不含 prompt）
  std::string stopped_on;      // 命中的 stop 串；为空表示正常结束或达到上限
  int64_t n_tokens = 0;
  double seconds = 0.0;
};

class Generator {
 public:
  // 构造即加载模型与词表。size 决定结构，必须与权重匹配。
  Generator(const std::string& model_path,
            const std::string& size,
            const torch::Device& device,
            const std::string& tokenizer_dir);

  // 贪心解码。prompt 由 render_full_prompt 生成，结尾是 assistant 头。
  GenerationResult generate(const std::string& prompt,
                            int64_t max_new_tokens,
                            const std::vector<std::string>& stop_on = {});

  const torch::Device& device() const { return device_; }

 private:
  torch::Device device_;
  // 模型与分词器放在实现文件里（避免此处暴露 ch4/ch2 类型）
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace toolcall
