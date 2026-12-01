// chapters/chapter12_toolcalling/chat/chat_template.h
// ---------------------------------------------------------------------------
// 第 12 章 Function Calling：提示词模板（训练 / 推理唯一的模板源）
//
// 设计要点（教程 12.2 / 12.3）：
//   * 模板必须单源。训练侧（tools/src/tool_convert.cpp）把多轮对话拍平成
//     Alpaca 样本时调用 render_full_prompt；推理侧（chat/dispatcher.cpp）
//     每轮渲染 prompt 时调用同一个函数。两边逐字节一致，模型才不会在
//     推理时遇到"没见过"的输入形态。
//   * Hermes 协议：工具定义放在 <tools> 块里，调用动作包在
//     <tool_call>{...}</tool_call> 里。标签给 BPE 一个稳定的 ASCII 开关，
//     内层 JSON 给程序一个可直接解析的载荷。
//   * 本文件不依赖 libtorch（只依赖 nlohmann/json），因此数据转换工具
//     （tool_convert / tool_merge）无需链接 LibTorch 即可复用同一份模板。
// ---------------------------------------------------------------------------
#pragma once

#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace toolcall {

using json = nlohmann::json;

// 一对多轮消息。role 取值：system / user / assistant / tool
// （Hermes 原始语料里的 human / gpt 已在转换阶段归一化为 user / assistant）
struct Message {
  std::string role;
  std::string content;
};

// 工具定义：模型能看到的"使用说明"。name + description + parameters 三者
// 共同决定模型选哪个工具、填哪些参数（教程 12.3 的 NOTE）。
struct ToolDef {
  std::string name;
  std::string description;
  json parameters = json::object();
};

// <tools>...</tools> 块的起止标记
inline const std::string kToolsOpen = "<tools>";
inline const std::string kToolsClose = "</tools>";

// 单次工具调用的起止标记
inline const std::string kToolCallOpen = "<tool_call>";
inline const std::string kToolCallClose = "</tool_call>";

// 推理时的默认 stop 串（教程 12.3）：
//   </tool_call>     —— JSON 已完整，继续解码只会续出多余内容干扰解析
//   <tool_response>  —— 模型在替工具"作答"（越界），立即截断
inline const std::string kStopToolCall = "</tool_call>";
inline const std::string kStopToolResponse = "<tool_response>";

// 去掉首尾空白（空格 / 制表 / 换行 / 回车）
std::string trim(const std::string& s);

// 把工具定义表渲染成 <tools> 块的内容（JSON 数组，缩进 2）
std::string render_tools_block(const std::vector<ToolDef>& tools);

// 一次工具调用的结构化表示。相比直接返回裸 json，字段名固定下来之后
// 评测（tool_eval）与调度（dispatcher）读的是同一套字段，不会因为
// 模型多写了几个键或少写了嵌套层而各写一套解析。
struct ToolCall {
  std::string name;
  json arguments = json::object();

  // 兼容 Hermes / OpenAI 两种载荷形态：
  //   {"name":"calc","arguments":{"expr":"1+2"}}   —— 标准
  //   {"name":"calc","expr":"1+2"}                 —— 拍平（模型常见写法）
  json raw = json::object();
};

// 从一段文本里提取第一个 <tool_call>{...}</tool_call>。
// 找不到、未闭合或 JSON 非法时返回 std::nullopt。
std::optional<ToolCall> extract_tool_call(const std::string& text);

// 判断文本里是否含有合法的 tool_call 块
bool has_tool_call(const std::string& text);

// 读取整个文件；失败抛 std::runtime_error
std::string read_file(const std::string& path);

// 渲染完整 prompt：system（含 <tools> 块）+ 各轮消息 + 结尾的 assistant 头。
//
// 返回值总是以 "<|im_start|>assistant\n" 结尾，即"等模型续写"的形态——
// 训练样本的 instruction 与推理时的 prompt 因此天然一致。
//
// 参数：
//   messages —— 当前已有的所有轮次（不含本次要生成的 assistant 内容）
//   tools    —— 注册进 ToolRegistry 的工具定义表
//   system   —— system 提示词（为空时只渲染 <tools> 块）
std::string render_full_prompt(const std::vector<Message>& messages,
                               const std::vector<ToolDef>& tools,
                               const std::string& system = "");

}  // namespace toolcall
