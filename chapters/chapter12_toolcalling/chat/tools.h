// chapters/chapter12_toolcalling/chat/tools.h
// ---------------------------------------------------------------------------
// 工具注册表：把"模型可见的定义"与"可执行函数"登记在同一个对象里。
//
// 教程 12.3 的 IMPORTANT 讲清了这个设计针对的风险：若定义表与函数表分开
// 维护，两边不同步时会出现"模型看得见、程序没法执行"的幽灵工具。这种
// 缺陷在 prompt 里没有痕迹，只有运行到那一轮才暴露。配对登记把它从
// "运行时排查"提前到"结构上消除"。
//
// 内置三个工具（get_stock_price / convert_currency / calculate_loan_payment）：
// 定义逐字节取自 Hermes 语料的主流变体（教程 12.2），实现为本地确定性代码。
// ---------------------------------------------------------------------------
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "chat_template.h"

namespace toolcall {

class ToolRegistry {
 public:
  // 配对登记：定义 + 实现同时写入。返回 *this 便于链式调用。
  ToolRegistry& register_tool(const ToolDef& def,
                              std::function<std::string(const ToolCall&)> fn);

  // 注册两个内置工具（演示用，确定性输出；定义取自语料家族原文）
  void register_builtin_tools();

  // 按 order 重排/筛选已注册工具（保留配对的实现）；未知名字抛异常。
  // 教程 12.2 TIP：语料里被调用的工具 85.7% 排在块首，模型学到的强关联是
  // "调用块首工具"——用本方法即可亲手验证这个位置偏置。
  ToolRegistry& reorder(const std::vector<std::string>& order);

  // 模型可见的定义表（交给 render_full_prompt 渲染进 <tools> 块）
  std::vector<ToolDef> defs() const;

  // 执行一次调用。未注册的工具返回一段说明错误的 JSON 文本（而不是抛异常）——
  // 因为工具名来自模型输出，模型调错是正常现象，应当回喂给它让它重试。
  std::string call(const ToolCall& call) const;

  bool has(const std::string& name) const;

 private:
  struct Entry {
    ToolDef def;
    std::function<std::string(const ToolCall&)> fn;
  };
  std::vector<Entry> entries_;
};

}  // namespace toolcall
