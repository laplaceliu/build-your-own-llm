// chapters/chapter12_toolcalling/chat/dispatcher.h
// ---------------------------------------------------------------------------
// 多轮 Function Calling 循环（教程 12.3）。
//
// 主干：渲染 prompt → 生成 → 有 tool_call 就执行并回喂，没有就结束。
// 退出条件有三类：
//   1. 自然语言（无 tool_call）      —— 正常结束
//   2. 命中 <tool_response>          —— 模型越界替工具作答，异常路径
//   3. 达到 max_turns                —— 兜底，truncated = true
// ---------------------------------------------------------------------------
#pragma once

#include <string>
#include <vector>

#include "chat_template.h"
#include "generator.h"
#include "tools.h"

namespace toolcall {

struct DispatchOptions {
  int max_turns = 4;
  int64_t max_new = 128;
  bool verbose = true;   // 教程 12.5："chat 默认 verbose，多轮过程逐轮打印"；--json 时由 CLI 置回 false
  bool json_output = false;  // 教程习题 4：机器可读输出 {"query","answer","turns","truncated"}
  std::string system;
  // 第三个 stop 串 <|im_end|>：语料里部分 assistant 轮以 ChatML 边界结尾，
  // 模型答完后会续写"下一轮对话"的幻觉文本——命中边界立即停，答案才干净。
  std::vector<std::string> stop_on = {kStopToolCall, kStopToolResponse, "<|im_end|>"};
};

struct Turn {
  int index = 0;
  std::string generated;      // 本轮模型输出原文
  std::string tool_result;    // 工具执行结果（无调用时为空）
  bool called_tool = false;
  double seconds = 0.0;
};

struct DispatchResult {
  std::string answer;              // 最终答案（自然语言，或最后一轮的 tool_call 原文）
  std::vector<Turn> turns;
  bool truncated = false;          // 达到 max_turns 仍未收敛
  bool model_overstepped = false;  // 模型替工具作答（命中 <tool_response>）
};

// 执行一次多轮会话。gen 由调用方持有（模型只加载一次），可连续跑多条 query。
DispatchResult run_loop(Generator& gen,
                        const ToolRegistry& registry,
                        const std::string& user_query,
                        const DispatchOptions& opt = {});

}  // namespace toolcall
