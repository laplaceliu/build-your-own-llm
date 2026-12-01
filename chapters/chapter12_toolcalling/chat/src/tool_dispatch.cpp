// chapters/chapter12_toolcalling/chat/src/tool_dispatch.cpp
// ---------------------------------------------------------------------------
// 多轮 Function Calling dispatcher：进程内循环，模型只加载一次，
// 不起子进程、不写临时文件（教程 12.3 —— 这是从 Python 迁到 C++ 的主要收益）。
//
// 用法：
//   tool_dispatch --model <pth> --query "北京今天天气怎么样"
//                 [--size medium] [--max-turns 4] [--max-new 128]
//                 [--system "..."] [--verbose] [--no-cuda]
// ---------------------------------------------------------------------------
#include <iostream>
#include <stdexcept>
#include <string>

#include "chat_template.h"
#include "cli_args.h"
#include "dispatcher.h"
#include "generator.h"
#include "tools.h"

namespace {

void usage() {
  std::cout
      << "用法: tool_dispatch --model <pth> --query \"...\" [--size medium]\n"
         "                    [--max-turns 4] [--max-new 128] [--system \"...\"]\n"
         "                    [--verbose] [--json] [--tools 名字,名字] [--no-cuda]\n"
         "                    [--tokenizer-dir <dir>]\n"
         "不加 --query 时进入 REPL（quit 退出）；--json 输出机器可读的\n"
         "{\"query\",\"answer\",\"turns\",\"truncated\"}（教程习题 4）；--tools 按给定\n"
         "顺序重排注册表（教程 12.2 TIP：块首位置是模型学到的强特征）。\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    at::globalContext().setAllowTF32CuBLAS(false);

    toolcall::ModelOptions mo;
    toolcall::DispatchOptions opt;
    std::string query;
    std::string tools_filter;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&](const char* name) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("缺少参数: ") + name);
        return argv[++i];
      };
      if (toolcall::handle_model_flag(argc, argv, i, mo)) continue;
      if (a == "--query") query = next("--query");
      else if (a == "--system") opt.system = next("--system");
      else if (a == "--max-turns") opt.max_turns = std::stoi(next("--max-turns"));
      else if (a == "--max-new") opt.max_new = std::stoll(next("--max-new"));
      else if (a == "--verbose") opt.verbose = true;
      else if (a == "--json") { opt.json_output = true; opt.verbose = false; }
      else if (a == "--tools") tools_filter = next("--tools");
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else throw std::runtime_error("未知参数: " + a);
    }
    if (mo.model.empty()) throw std::runtime_error("必须给 --model <path>");

    torch::Device device = toolcall::default_device(mo.use_cuda);

    toolcall::ToolRegistry registry;
    registry.register_builtin_tools();
    if (!tools_filter.empty()) {
      // 教程 12.2 TIP：按给定顺序重排注册表，亲手验证"块首位置"偏置
      std::vector<std::string> order;
      std::string cur;
      for (char ch : tools_filter) {
        if (ch == ',') { order.push_back(cur); cur.clear(); }
        else cur += ch;
      }
      if (!cur.empty()) order.push_back(cur);
      registry.reorder(order);
    }

    toolcall::Generator gen(mo.model, mo.size, device, mo.tokenizer_dir);

    // ---- 机器可读输出（教程习题 4 的 --json 模式）----
    if (opt.json_output) {
      if (query.empty()) throw std::runtime_error("--json 需要搭配 --query \"...\"");
      toolcall::DispatchResult r = toolcall::run_loop(gen, registry, query, opt);
      toolcall::json out = toolcall::json::object();
      out["query"] = query;
      out["answer"] = r.answer;
      out["turns"] = r.turns.size();
      out["truncated"] = r.truncated;
      std::cout << out.dump() << "\n";
      return 0;
    }

    // ---- REPL（README"推理"节）：模型只加载一次，逐条 query 循环 ----
    if (query.empty()) {
      std::cout << "=== tool_dispatch (REPL) ===\n"
                << "模型: " << mo.model << " (" << mo.size << ")  设备: " << device << "\n"
                << "输入 query 回车执行；quit 退出。\n";
      std::string line;
      while (std::cout << "\nquery> " && std::getline(std::cin, line)) {
        const std::string q = toolcall::trim(line);
        if (q.empty()) continue;
        if (q == "quit" || q == "exit") break;
        toolcall::DispatchResult r = toolcall::run_loop(gen, registry, q, opt);
        std::cout << "\n答案: " << r.answer << "\n";
      }
      return 0;
    }

    std::cout << "=== tool_dispatch ===\n"
              << "模型: " << mo.model << " (" << mo.size << ")\n"
              << "设备: " << device << "\n"
              << "查询: " << query << "\n\n";

    toolcall::DispatchResult r = toolcall::run_loop(gen, registry, query, opt);

    std::cout << "\n--- 结果 ---\n";
    std::cout << "轮数: " << r.turns.size() << "\n";
    for (const auto& t : r.turns) {
      std::cout << "  [turn " << t.index << "] "
                << (t.called_tool ? "调用工具" : "自然语言")
                << " (" << t.seconds << " s)\n";
      if (t.called_tool) {
        std::cout << "     工具结果: " << t.tool_result << "\n";
      }
    }
    if (r.model_overstepped) {
      std::cout << "[警告] 模型替工具作答（命中 <tool_response>），已截断\n";
    }
    if (r.truncated) {
      std::cout << "[警告] 达到 max_turns 仍未收敛\n";
    }
    std::cout << "\n答案: " << r.answer << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "[错误] " << ex.what() << "\n";
    usage();
    return 1;
  }
}
