// tool_convert.cpp
// 教程第 12 章 12.2 节"数据：多轮对话拍平为单轮 SFT 样本"的配套实现
// 教程页面：12-tool-calling.adoc（book/content/build-your-own-llm/modules/ROOT/pages/）
// Hermes function-calling 原始数据 → Alpaca 训练数据。
//
// 输入（NousResearch/hermes-function-calling-v1，JSON 数组或 JSONL）:
//   {"conversations": [{"from":"system","value":"<tools>...</tools>\n..."},
//                      {"from":"human","value":"北京天气?"},
//                      {"from":"gpt","value":"<tool_call>...</tool_call>"},
//                      {"from":"tool","value":"{\"temperature\":28}"},
//                      {"from":"gpt","value":"北京今天 28°C。"}],
//    "tools": "[{...}]"}                       # 主数据集把工具清单放在这个顶层字段（字符串形式的 JSON 数组）
//
// 输出（Alpaca，可直接喂 chapter10_serving/train/sft_train）:
//   [{"instruction": "<system + tools + 之前所有 turn 的渲染>",
//     "input": "",
//     "output": "<该 assistant turn 的内容（tool_call 块 或 自然语言）>"}, ...]
//
// 为什么"多轮拍平成多条"：
//   chapter10_serving/core 的 InstructionEntry 只有 instruction/input/output 三字段，
//   而 Hermes 的多轮本质就是"看到一段 history，预测下一条 assistant 回复"。
//   把 history 渲染成 instruction、把"下一条"作为 output，就退化成普通单轮 SFT。
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "chat_template.h"

namespace {

using toolcall::json;
using toolcall::Message;
using toolcall::ToolDef;

json parse_loose(const std::string& s) {
  return json::parse(s, nullptr, /*allow_exceptions=*/false);
}

std::string read_all(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) throw std::runtime_error("无法打开文件: " + path);
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

// OpenAI 风格 {"type":"function","function":{...}} → 扁平 {name, description, parameters}
ToolDef to_tool_def(const json& t) {
  json src = t;
  if (src.is_object() && src.contains("function") && src["function"].is_object())
    src = src["function"];
  ToolDef d;
  if (!src.is_object()) return d;
  d.name = src.value("name", "");
  d.description = src.value("description", "");
  if (src.contains("parameters")) d.parameters = src["parameters"];
  else if (src.contains("arguments")) d.parameters = src["arguments"];
  else d.parameters = json::object();
  return d;
}

// 从 system 文本里抠出 <tools>...</tools>，返回 (tools, 去掉该块后的 system)
std::pair<std::vector<ToolDef>, std::string> parse_hermes_tools(const std::string& system_value) {
  const std::string open = toolcall::kToolsOpen;
  const std::string close = toolcall::kToolsClose;
  size_t b = system_value.find(open);
  if (b == std::string::npos) return {{}, toolcall::trim(system_value)};
  size_t body_b = b + open.size();
  size_t e = system_value.find(close, body_b);
  if (e == std::string::npos) return {{}, toolcall::trim(system_value)};

  std::string inner = toolcall::trim(system_value.substr(body_b, e - body_b));
  std::vector<ToolDef> tools;
  if (!inner.empty() && inner[0] == '[') {
    // OpenAI 风格：整个块就是一个 JSON 数组
    json arr = parse_loose(inner);
    if (arr.is_array())
      for (const auto& t : arr) tools.push_back(to_tool_def(t));
  } else {
    // Hermes XML：多个 <tool>{...}</tool>
    size_t pos = 0;
    while (pos < inner.size()) {
      size_t tb = inner.find("<tool>", pos);
      if (tb == std::string::npos) break;
      size_t te = inner.find("</tool>", tb);
      if (te == std::string::npos) break;
      json t = parse_loose(toolcall::trim(inner.substr(tb + 6, te - tb - 6)));
      if (!t.is_discarded()) tools.push_back(to_tool_def(t));
      pos = te + 7;
    }
  }
  std::string rest = toolcall::trim(system_value.substr(0, b) + system_value.substr(e + close.size()));
  return {tools, rest};
}

struct Expanded {
  std::string instruction;
  std::string output;
  std::vector<std::string> tools_used;
  int turns = 0;
};

// 一条多轮对话 → 多条训练样本（每个 assistant turn 一条）
std::vector<Expanded> expand_one_sample(const json& sample) {
  const json* convs = nullptr;
  if (sample.contains("conversations")) convs = &sample["conversations"];
  else if (sample.contains("messages")) convs = &sample["messages"];
  if (!convs || !convs->is_array() || convs->empty()) return {};

  // 第一遍：收集工具定义（顶层 tools 字段 + system 里的 <tools> 块）
  std::vector<ToolDef> tools;
  if (sample.contains("tools")) {
    const json& rt = sample["tools"];
    if (rt.is_array()) {
      for (const auto& t : rt) tools.push_back(to_tool_def(t));
    } else if (rt.is_string()) {
      json arr = parse_loose(rt.get<std::string>());
      if (arr.is_array())
        for (const auto& t : arr) tools.push_back(to_tool_def(t));
    }
  }

  std::vector<std::pair<std::string, std::string>> cleaned;  // (role, content)
  for (const auto& c : *convs) {
    if (!c.is_object()) continue;
    std::string role = c.contains("from") ? c.value("from", "") : c.value("role", "");
    std::string value = c.contains("value") ? c.value("value", "") : c.value("content", "");
    std::string lower;
    for (char ch : role) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    if (lower == "system") {
      auto [sys_tools, sys_rest] = parse_hermes_tools(value);
      if (!sys_tools.empty()) tools = sys_tools;  // system 里的工具优先（更新）
      value = sys_rest;
    }
    cleaned.emplace_back(lower, value);
  }
  if (tools.empty()) return {};  // 没有工具描述 → 不能用于 function calling 训练

  // 第二遍：每个 assistant turn 生成一条样本
  std::vector<Expanded> out;
  std::vector<Message> messages_so_far;
  for (const auto& [role, value] : cleaned) {
    if (role == "gpt" || role == "assistant") {
      Expanded e;
      e.instruction = toolcall::render_full_prompt(messages_so_far, tools);
      e.output = value;
      for (const auto& t : tools) e.tools_used.push_back(t.name);
      e.turns = static_cast<int>(messages_so_far.size()) + 1;
      out.push_back(e);
      messages_so_far.push_back({"assistant", value});
    } else if (role == "human" || role == "user") {
      messages_so_far.push_back({"user", value});
    } else if (role == "tool" || role == "observation") {
      messages_so_far.push_back({"tool", value});
    }
  }
  return out;
}

void usage() {
  std::cout
      << "用法: tool_convert --in data/raw/hermes-func-calling.json\n"
         "                   --out data/toolcall-data.json\n"
         "                   [--shuffle] [--seed 0] [--max-len 2048] [--limit 0] [--stats]\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    std::string src, dst = "data/toolcall-data.json";
    bool shuffle = false;
    unsigned seed = 0;
    size_t max_len = 2048;
    int limit = 0;
    bool stats_only = false;

    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto next = [&](const char* name) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("缺少参数: ") + name);
        return argv[++i];
      };
      if (a == "--in") src = next("--in");
      else if (a == "--out") dst = next("--out");
      else if (a == "--seed") seed = static_cast<unsigned>(std::stoul(next("--seed")));
      else if (a == "--max-len") max_len = static_cast<size_t>(std::stoull(next("--max-len")));
      else if (a == "--limit") limit = std::stoi(next("--limit"));
      else if (a == "--shuffle") shuffle = true;
      else if (a == "--stats") stats_only = true;
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else throw std::runtime_error("未知参数: " + a);
    }
    if (src.empty()) throw std::runtime_error("必须给 --in");

    std::string raw = read_all(src);
    if (toolcall::trim(raw).empty()) throw std::runtime_error("输入文件为空: " + src);

    std::vector<json> samples;
    size_t b = raw.find_first_not_of(" \t\r\n");
    if (b != std::string::npos && raw[b] == '[') {
      json j = parse_loose(raw);
      if (j.is_discarded() || !j.is_array()) throw std::runtime_error("JSON 数组解析失败: " + src);
      for (const auto& s : j) samples.push_back(s);
    } else {
      std::istringstream iss(raw);
      std::string line;
      int lineno = 0;
      while (std::getline(iss, line)) {
        ++lineno;
        if (toolcall::trim(line).empty()) continue;
        json j = parse_loose(line);
        if (j.is_discarded()) {
          std::cerr << "[warn] 第 " << lineno << " 行 JSON 解析失败\n";
          continue;
        }
        samples.push_back(j);
      }
    }

    size_t n_no_tools = 0, n_too_long = 0;
    std::vector<Expanded> expanded;
    for (const auto& s : samples) {
      auto ex = expand_one_sample(s);
      if (ex.empty()) { ++n_no_tools; continue; }
      for (auto& e : ex) {
        if (e.instruction.size() > max_len) { ++n_too_long; continue; }
        expanded.push_back(std::move(e));
      }
    }

    if (shuffle) {
      std::mt19937 rng(seed);
      std::shuffle(expanded.begin(), expanded.end(), rng);
    }
    if (limit > 0 && static_cast<int>(expanded.size()) > limit) expanded.resize(limit);

    std::map<int, int> turns_dist;
    size_t total_instr = 0, total_out = 0;
    for (const auto& e : expanded) {
      turns_dist[e.turns] += 1;
      total_instr += e.instruction.size();
      total_out += e.output.size();
    }
    const size_t n_out = expanded.size();
    std::cout << "--- tool_convert 统计 ---\n";
    std::cout << "输入:       " << samples.size() << " 条对话\n";
    std::cout << "无工具块:   " << n_no_tools << " 条（跳过）\n";
    std::cout << "展开后:     " << n_out << " 条训练样本\n";
    std::cout << "超 max-len: " << n_too_long << " 条（丢弃）\n";
    std::cout << std::fixed << std::setprecision(0);
    std::cout << "平均 instruction 长度: " << (n_out ? (double)total_instr / n_out : 0.0) << " 字符\n";
    std::cout << "平均 output 长度:     " << (n_out ? (double)total_out / n_out : 0.0) << " 字符\n";
    std::cout << "turn 分布: {";
    for (auto it = turns_dist.begin(); it != turns_dist.end(); ++it)
      std::cout << (it == turns_dist.begin() ? "" : ", ") << it->first << ": " << it->second;
    std::cout << "}\n";

    if (stats_only) return 0;

    json arr = json::array();
    for (const auto& e : expanded) {
      json item = json::object();
      item["instruction"] = e.instruction;
      item["input"] = "";
      item["output"] = e.output;
      arr.push_back(item);
    }
    std::ofstream ofs(dst, std::ios::binary);
    if (!ofs.is_open()) throw std::runtime_error("无法写出: " + dst);
    ofs << arr.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
    std::cout << "写出: " << dst << " (" << arr.dump().size() << " 字节, JSON 数组)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "错误: " << e.what() << "\n";
    return 1;
  }
}
