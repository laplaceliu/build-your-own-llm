// chapters/chapter12_toolcalling/chat/src/tool_chat.cpp
// ---------------------------------------------------------------------------
// 单轮 worker：prompt in → text out。
//
// 只做一件事：把用户 query 渲染成 prompt，生成一次，把原文打到 stdout。
// 不做工具执行、不做多轮——那是 tool_dispatch 的职责。拆开是为了让
// "模型这一步生成了什么"可以被单独观察和调试（教程 12.3 的回喂协议
// 一旦出问题，先在这里确认单轮输出是否符合预期）。
//
// 用法：
//   tool_chat --model <pth> [--size medium] --query "北京今天天气怎么样"
//             [--max-new 128] [--system "..."] [--no-cuda]
// ---------------------------------------------------------------------------
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chat_template.h"
#include "cli_args.h"
#include "generator.h"
#include "tools.h"

namespace {

void usage() {
  std::cout
      << "用法: tool_chat --model <pth> --query \"...\" [--size medium]\n"
         "                [--max-new 128] [--system \"...\"] [--no-cuda]\n"
         "                [--tokenizer-dir <dir>]\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    at::globalContext().setAllowTF32CuBLAS(false);

    toolcall::ModelOptions mo;
    std::string query;
    std::string system;
    int64_t max_new = 128;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&](const char* name) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("缺少参数: ") + name);
        return argv[++i];
      };
      if (toolcall::handle_model_flag(argc, argv, i, mo)) continue;
      if (a == "--query") query = next("--query");
      else if (a == "--system") system = next("--system");
      else if (a == "--max-new") max_new = std::stoll(next("--max-new"));
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else throw std::runtime_error("未知参数: " + a);
    }
    if (mo.model.empty()) throw std::runtime_error("必须给 --model <path>");
    if (query.empty()) throw std::runtime_error("必须给 --query \"...\"");

    torch::Device device = toolcall::default_device(mo.use_cuda);

    toolcall::ToolRegistry registry;
    registry.register_builtin_tools();

    toolcall::Generator gen(mo.model, mo.size, device, mo.tokenizer_dir);

    std::vector<toolcall::Message> messages;
    messages.push_back({"user", query});
    const std::string prompt = toolcall::render_full_prompt(
        messages, registry.defs(), system);

    auto out = gen.generate(prompt, max_new,
                            {toolcall::kStopToolCall, toolcall::kStopToolResponse});

    std::cout << out.text << std::endl;
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "[错误] " << ex.what() << "\n";
    usage();
    return 1;
  }
}
