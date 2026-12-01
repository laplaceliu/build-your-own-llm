// tool_eval.cpp
// 教程第 12 章 12.4 节"评测：4 维命中率"的配套实现（教程页面 12-tool-calling.adoc）
// Function Calling 评测：只看模型输出是否合法，不调真工具。
//
// 四个维度（每条 0/1）：
//   valid_tc          期望 tool_call 时，输出含合法 <tool_call>{...}</tool_call>
//   correct_tool      工具名与真值一致
//   correct_args      arguments 的 JSON key 集合与真值一致（不比值）
//   natural_language  期望自然语言时，输出不含 tool_call
//
//   ./build/tool_eval --data data/smoke/toolcall-smoke.json \
//       --model data/toolcall-sft-medium.pth --size medium --out logs/smoke-eval.json
//
// 数据文件既支持 JSON 数组（data/smoke/toolcall-smoke.json）也支持 JSONL。
#ifndef DATA_DIR
#define DATA_DIR "data"
#endif
#ifndef TOKENIZER_DIR
#define TOKENIZER_DIR "../chapter02_text_data/data"
#endif

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "chat_template.h"
#include "cli_args.h"
#include "generator.h"

namespace {

using toolcall::json;

struct Scores {
  int valid_tc = 0;
  int correct_tool = 0;
  int correct_args = 0;
  int natural_language = 0;
  int is_tc_expected = 0;
};

// 读取 Alpaca 数据：优先按 JSON 数组解析，失败则退化为 JSONL
std::vector<json> load_data(const std::string& path, std::string* err) {
  std::string raw = toolcall::read_file(path);
  std::string head = raw;
  size_t b = head.find_first_not_of(" \t\r\n");
  if (b != std::string::npos && head[b] == '[') {
    json j = json::parse(raw, nullptr, false);
    if (!j.is_discarded() && j.is_array()) {
      std::vector<json> out;
      for (auto& e : j) out.push_back(e);
      return out;
    }
  }
  std::vector<json> out;
  std::istringstream iss(raw);
  std::string line;
  int lineno = 0;
  while (std::getline(iss, line)) {
    ++lineno;
    if (toolcall::trim(line).empty()) continue;
    json j = json::parse(line, nullptr, false);
    if (j.is_discarded()) {
      if (err) *err = "第 " + std::to_string(lineno) + " 行 JSON 解析失败";
      continue;
    }
    out.push_back(j);
  }
  return out;
}

std::set<std::string> argument_keys(const json& args) {
  std::set<std::string> s;
  if (args.is_object())
    for (auto it = args.begin(); it != args.end(); ++it) s.insert(it.key());
  return s;
}

Scores score(const std::string& expected, const std::string& actual) {
  Scores r;
  auto exp = toolcall::extract_tool_call(expected);
  auto act = toolcall::extract_tool_call(actual);
  r.is_tc_expected = exp ? 1 : 0;
  if (exp) {
    if (act) {
      r.valid_tc = 1;
      if (act->name == exp->name) r.correct_tool = 1;
      if (argument_keys(exp->arguments) == argument_keys(act->arguments)) r.correct_args = 1;
    }
  } else {
    if (!act) r.natural_language = 1;
  }
  return r;
}

std::string tail(const std::string& s, size_t n) {
  return s.size() <= n ? s : s.substr(s.size() - n);
}
std::string head(const std::string& s, size_t n) {
  return s.size() <= n ? s : s.substr(0, n);
}

void usage() {
  std::cout
      << "用法: tool_eval --data <alpaca.json> --model <pth> [--size medium]\n"
         "                 [--max-new 128] [--limit 0] [--stop-on S]... [--no-cuda]\n"
         "                 [--out logs/eval.json]\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    at::globalContext().setAllowTF32CuBLAS(false);

    toolcall::ModelOptions mo;
    std::string data_path;
    std::string out_path;
    int64_t max_new = 128;
    int limit = 0;
    std::vector<std::string> stop_on;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&](const char* name) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("缺少参数: ") + name);
        return argv[++i];
      };
      if (toolcall::handle_model_flag(argc, argv, i, mo)) continue;
      if (a == "--data") data_path = next("--data");
      else if (a == "--out") out_path = next("--out");
      else if (a == "--max-new") max_new = std::stoll(next("--max-new"));
      else if (a == "--limit") limit = std::stoi(next("--limit"));
      else if (a == "--stop-on") stop_on.push_back(next("--stop-on"));
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else throw std::runtime_error("未知参数: " + a);
    }
    if (data_path.empty()) throw std::runtime_error("必须给 --data");

    std::string err;
    auto data = load_data(data_path, &err);
    if (!err.empty()) std::cerr << "[warn] " << err << "\n";
    if (limit > 0 && static_cast<int>(data.size()) > limit) data.resize(limit);

    torch::Device device = toolcall::default_device(mo.use_cuda);
    std::cout << "=== tool_eval ===\n"
              << "数据: " << data_path << " (" << data.size() << " 条)\n"
              << "模型: " << mo.model << " (" << mo.size << ")  设备: " << device << "\n";

    toolcall::Generator gen(mo.model, mo.size, device, mo.tokenizer_dir);

    Scores total;
    int n_tc_exp = 0, n_nl_exp = 0;
    nlohmann::ordered_json samples_out = nlohmann::ordered_json::array();

    for (size_t i = 0; i < data.size(); ++i) {
      std::string instr = data[i].value("instruction", "");
      std::string expected = data[i].value("output", "");
      auto out = gen.generate(instr, max_new, stop_on);
      Scores sc = score(expected, out.text);

      total.valid_tc += sc.valid_tc;
      total.correct_tool += sc.correct_tool;
      total.correct_args += sc.correct_args;
      total.natural_language += sc.natural_language;
      if (sc.is_tc_expected) ++n_tc_exp; else ++n_nl_exp;

      nlohmann::ordered_json rec;
      rec["idx"] = i;
      rec["instruction_tail"] = tail(instr, 80);
      rec["expected"] = head(expected, 120);
      rec["actual"] = head(out.text, 120);
      rec["scores"] = {{"valid_tc", sc.valid_tc},
                       {"correct_tool", sc.correct_tool},
                       {"correct_args", sc.correct_args},
                       {"natural_language", sc.natural_language},
                       {"is_tc_expected", sc.is_tc_expected}};
      samples_out.push_back(rec);

      std::cout << "[" << (i + 1) << "/" << data.size() << "] tc=" << sc.is_tc_expected
                << " valid=" << sc.valid_tc << " tool=" << sc.correct_tool
                << " args=" << sc.correct_args << " nl=" << sc.natural_language
                << "  actual=" << head(out.text, 60) << "\n";
    }

    const int n = static_cast<int>(data.size());
    std::cout << "\n--- 总体 ---\n";
    std::cout << "样本数: " << n << " (expect tool_call: " << n_tc_exp
              << ", expect NL: " << n_nl_exp << ")\n";
    std::cout << std::fixed << std::setprecision(1);
    if (n_tc_exp > 0) {
      std::cout << "valid_tc:     " << total.valid_tc << "/" << n_tc_exp << " = "
                << (100.0 * total.valid_tc / n_tc_exp) << "%\n";
      std::cout << "correct_tool: " << total.correct_tool << "/" << n_tc_exp << " = "
                << (100.0 * total.correct_tool / n_tc_exp) << "%\n";
      std::cout << "correct_args: " << total.correct_args << "/" << n_tc_exp << " = "
                << (100.0 * total.correct_args / n_tc_exp) << "%\n";
    }
    if (n_nl_exp > 0) {
      std::cout << "natural_lang: " << total.natural_language << "/" << n_nl_exp << " = "
                << (100.0 * total.natural_language / n_nl_exp) << "%\n";
    }

    if (!out_path.empty()) {
      nlohmann::ordered_json out;
      out["summary"] = {{"n", n},
                        {"n_tc_exp", n_tc_exp},
                        {"n_nl_exp", n_nl_exp},
                        {"valid_tc", total.valid_tc},
                        {"correct_tool", total.correct_tool},
                        {"correct_args", total.correct_args},
                        {"natural_language", total.natural_language}};
      out["samples"] = samples_out;
      // 父目录可能不存在（logs/）
      std::ofstream ofs(out_path);
      if (!ofs.is_open()) throw std::runtime_error("无法写出: " + out_path);
      // 未训练模型的解码片段可能切在多字节 UTF-8 中间（BPE 任意 token 序列），
      // 严格校验会抛 invalid UTF-8、丢掉整份评测结果——用 replace 兜底。
      ofs << out.dump(2, ' ', /*ensure_ascii=*/false,
                      nlohmann::ordered_json::error_handler_t::replace);
      std::cout << "[写出] " << out_path << "\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "错误: " << e.what() << "\n";
    return 1;
  }
}
