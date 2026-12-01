// chapters/chapter12_toolcalling/chat/chat_template.cpp
// ---------------------------------------------------------------------------
// 模板的唯一实现。训练与推理共用，任何格式改动都会同时影响两侧——
// 这正是"单源"想要的性质：不一致在结构上不可能发生。
// ---------------------------------------------------------------------------
#include "chat_template.h"

#include <cctype>

namespace toolcall {

std::string trim(const std::string& s) {
  auto is_space = [](unsigned char c) {
    return std::isspace(c) != 0;
  };
  size_t b = 0;
  while (b < s.size() && is_space(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && is_space(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string render_tools_block(const std::vector<ToolDef>& tools) {
  json arr = json::array();
  for (const auto& t : tools) {
    json o = json::object();
    o["name"] = t.name;
    o["description"] = t.description;
    o["parameters"] = t.parameters.is_null() ? json::object() : t.parameters;
    arr.push_back(o);
  }
  return arr.dump(2);
}

std::optional<ToolCall> extract_tool_call(const std::string& text) {
  const size_t b = text.find(kToolCallOpen);
  if (b == std::string::npos) return std::nullopt;
  const size_t body_b = b + kToolCallOpen.size();
  const size_t e = text.find(kToolCallClose, body_b);
  // 未找到 </tool_call> 闭合（max_tokens 截断时常见）→ 仍尝试解析后续 body
  const size_t body_end = (e == std::string::npos) ? text.size() : e;

  const std::string payload = trim(text.substr(body_b, body_end - body_b));
  if (payload.empty()) return std::nullopt;

  json j = json::parse(payload, nullptr, /*allow_exceptions=*/false);
  if (j.is_discarded() || !j.is_object()) return std::nullopt;

  ToolCall call;
  call.raw = j;
  call.name = j.value("name", "");
  if (call.name.empty()) return std::nullopt;

  if (j.contains("arguments") && j["arguments"].is_object()) {
    call.arguments = j["arguments"];
  } else {
    // 拍平形态：除 name 以外的键都当作参数
    json args = json::object();
    for (auto it = j.begin(); it != j.end(); ++it) {
      if (it.key() == "name") continue;
      args[it.key()] = it.value();
    }
    call.arguments = args;
  }
  return call;
}

bool has_tool_call(const std::string& text) {
  return extract_tool_call(text).has_value();
}

std::string read_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) throw std::runtime_error("无法打开文件: " + path);
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

std::string render_full_prompt(const std::vector<Message>& messages,
                               const std::vector<ToolDef>& tools,
                               const std::string& system) {
  std::string out;

  // ---- system 段：system 文本 + <tools> 块 ----
  const std::string sys_text = trim(system);
  if (!sys_text.empty() || !tools.empty()) {
    out += "<|im_start|>system\n";
    if (!sys_text.empty()) {
      out += sys_text;
      out += "\n";
    }
    if (!tools.empty()) {
      out += kToolsOpen + "\n";
      out += render_tools_block(tools);
      out += "\n" + kToolsClose + "\n";
    }
    out += "<|im_end|>\n";
  }

  // ---- 各轮消息 ----
  for (const auto& m : messages) {
    std::string role = m.role;
    if (role == "human") role = "user";
    else if (role == "gpt") role = "assistant";
    out += "<|im_start|>" + role + "\n";
    out += m.content;
    out += "\n<|im_end|>\n";
  }

  // ---- 结尾：等模型续写 assistant ----
  out += "<|im_start|>assistant\n";
  return out;
}

}  // namespace toolcall
