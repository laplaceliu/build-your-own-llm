// chapters/chapter12_toolcalling/chat/dispatcher.cpp
// ---------------------------------------------------------------------------
// 多轮循环的实现。回喂协议（教程 12.3）：assistant 的 tool_call 原文与
// 工具结果一起拼回 messages，下一轮渲染出的 prompt 形态与训练数据严格一致。
// ---------------------------------------------------------------------------
#include "dispatcher.h"

#include <iostream>

namespace toolcall {

// 语料里的工具轮一律是 <tool_response> 包裹的 {"name","content"} 形状
//（7860/7860 轮）——回喂必须同形，下一轮 prompt 才是模型见过的分布。
static std::string wrap_tool_result(const ToolCall& call,
                                    const std::string& tool_result) {
  json cj = json::parse(tool_result, nullptr, /*allow_exceptions=*/false);
  json wrap = json::object();
  wrap["name"] = call.name;
  wrap["content"] = cj.is_discarded() ? json(tool_result) : cj;
  return "<tool_response>\n" + wrap.dump() + "\n</tool_response>";
}

DispatchResult run_loop(Generator& gen,
                        const ToolRegistry& registry,
                        const std::string& user_query,
                        const DispatchOptions& opt) {
  DispatchResult result;
  const std::vector<ToolDef> tools = registry.defs();

  std::vector<Message> messages;
  messages.push_back({"user", user_query});

  for (int turn = 0; turn < opt.max_turns; ++turn) {
    const std::string prompt =
        render_full_prompt(messages, tools, opt.system);

    auto out = gen.generate(prompt, opt.max_new, opt.stop_on);

    Turn t;
    t.index = turn;
    t.generated = out.text;
    t.seconds = out.seconds;

    if (opt.verbose) {
      std::cout << "[turn " << turn << "] prompt (" << prompt.size()
                << " chars):\n"
                << prompt << "\n"
                << "[turn " << turn << "] generated (" << out.text.size()
                << " chars, stopped_on="
                << (out.stopped_on.empty() ? "<none>" : out.stopped_on)
                << ", " << out.seconds << " s):\n"
                << out.text << "\n";
    }

    // 模型替工具作答 → 越界，立即停止（异常路径）
    if (out.stopped_on == kStopToolResponse) {
      result.model_overstepped = true;
      result.answer = out.text;
      result.turns.push_back(std::move(t));
      return result;
    }

    auto call = extract_tool_call(out.text);

    // 没有合法的 tool_call → 自然语言回答，正常结束
    if (!call) {
      result.answer = out.text;
      // 答案只留正文：剥掉命中过的 stop 串本身（如 <|im_end|>）
      for (const auto& s : opt.stop_on) {
        if (!s.empty() && result.answer.size() >= s.size() &&
            result.answer.compare(result.answer.size() - s.size(), s.size(), s) == 0) {
          result.answer.resize(result.answer.size() - s.size());
          break;
        }
      }
      result.answer = trim(result.answer);
      result.turns.push_back(std::move(t));
      return result;
    }

    // 执行工具并回喂
    const std::string tool_result = registry.call(*call);
    t.called_tool = true;
    t.tool_result = tool_result;
    result.answer = out.text;

    if (opt.verbose) {
      std::cout << "[turn " << turn << "] tool -> " << tool_result << "\n";
    }

    messages.push_back({"assistant", out.text});
    messages.push_back({"tool", wrap_tool_result(*call, tool_result)});  // 回喂
    result.turns.push_back(std::move(t));
  }

  // 达到 max_turns 仍未收敛
  result.truncated = true;
  return result;
}

}  // namespace toolcall
