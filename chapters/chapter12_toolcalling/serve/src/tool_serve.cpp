// chapters/chapter12_toolcalling/serve/src/tool_serve.cpp
// ---------------------------------------------------------------------------
// 第 12 章 Function Calling：OpenAI 兼容 HTTP 推理服务。
//
// 与 chapter10_serving/serve/src/sft_serve.cpp 共用同一份 HTTP 框架
// （通过 include 复用 chapter10_serving/serve/src/http_util.h）。
//
// 与 chat/src/tool_dispatch.cpp 的关键差异：
//   * tool_dispatch 是 CLI 多轮 dispatcher：进程内执行内置 mock 工具
//   * tool_serve 是 OpenAI 协议下的"无状态推理 worker"：
//       - 收到 /v1/chat/completions 请求 → 渲染 Hermes prompt → 单轮 generate
//       - 若模型输出 <tool_call>{...}</tool_call> → 把 tool_calls 字段回吐给 agent
//         （由 CodeBuddy/MCP/其他 agent 自行执行后回喂 tool role 消息）
//       - 若模型输出纯文本 → 把 content 字段返回
//     多轮对话由 agent 维护 messages 历史（无状态服务端）。
//
// 端点:
//   GET  /health                       健康检查
//   POST /v1/chat/completions          OpenAI 标准
//                                      请求: {"model","messages":[...],
//                                             "tools"?,"tool_choice"?,
//                                             "temperature"?,"max_tokens"?}
//                                      响应: {"id","object","created","model",
//                                             "choices":[{"index","message",
//                                                        "finish_reason"}],
//                                             "usage"}
//
// 用法:
//   tool_serve --model <pth> --size medium --port 8081
// ---------------------------------------------------------------------------
#include <torch/torch.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include "chat_template.h"
#include "generator.h"
#include "dispatcher.h"  // run_loop：多轮 Function Calling dispatcher（tool_serve 内部消化 tool_call）
#include "tools.h"       // ToolRegistry + register_builtin_tools（内置 3 个 mock 工具）
#include "http_util.h"

#ifndef DATA_DIR
#define DATA_DIR "data"
#endif
#ifndef TOKENIZER_DIR
#define TOKENIZER_DIR "../../chapter02_text_data/data"
#endif

namespace {

using nlohmann::json;
using httpsrv::HttpRequest;
using httpsrv::http_response;
using httpsrv::parse_http;

struct ServeOptions {
  std::string model = DATA_DIR "/toolcall-sft-medium.pth";
  std::string size = "medium";
  int port = 8081;
  bool use_cuda = true;
};

ServeOptions parse_args(int argc, char* argv[]) {
  ServeOptions o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](const char* name) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("缺少参数: ") + name);
      return argv[++i];
    };
    if (a == "--model") o.model = next("--model");
    else if (a == "--size") o.size = next("--size");
    else if (a == "--port") o.port = std::stoi(next("--port"));
    else if (a == "--no-cuda") o.use_cuda = false;
    else throw std::runtime_error("未知参数: " + a);
  }
  return o;
}

std::string extract_auth_bearer(const std::string& raw) {
  auto header_end = raw.find("\r\n\r\n");
  if (header_end == std::string::npos) return "";
  std::istringstream hs(raw.substr(0, header_end));
  std::string line;
  while (std::getline(hs, line)) {
    if (line.rfind("Authorization:", 0) == 0 || line.rfind("authorization:", 0) == 0) {
      std::string rest = line.substr(line.find(':') + 1);
      size_t b = 0;
      while (b < rest.size() && std::isspace(static_cast<unsigned char>(rest[b]))) ++b;
      size_t e = rest.size();
      while (e > b && std::isspace(static_cast<unsigned char>(rest[e - 1]))) --e;
      rest = rest.substr(b, e - b);
      if (rest.rfind("Bearer ", 0) == 0) return rest.substr(7);
      return rest;
    }
  }
  return "";
}

std::string make_response_id() {
  static std::mt19937_64 rng(std::chrono::steady_clock::now().time_since_epoch().count());
  static const char* hex = "0123456789abcdef";
  std::string s = "chatcmpl-";
  for (int i = 0; i < 24; ++i) s += hex[rng() & 0xF];
  return s;
}

std::string make_tool_call_id() {
  static std::mt19937_64 rng(std::chrono::steady_clock::now().time_since_epoch().count()
                              ^ 0x9e3779b97f4a7c15ULL);
  static const char* hex = "0123456789abcdef";
  std::string s = "call_";
  for (int i = 0; i < 24; ++i) s += hex[rng() & 0xF];
  return s;
}

// OpenAI tools: [{type:"function", function:{name, description, parameters}}]
// → toolcall::ToolDef（OpenAI 兼容层把 type/function 包装剥掉）
std::vector<toolcall::ToolDef> openai_tools_to_defs(const json& tools_arr) {
  std::vector<toolcall::ToolDef> out;
  if (!tools_arr.is_array()) return out;
  for (const auto& t : tools_arr) {
    toolcall::ToolDef def;
    // 兼容两种形态：OpenAI 标准 {type, function:{...}} 或扁平 {name,...}
    if (t.contains("function") && t["function"].is_object()) {
      const auto& f = t["function"];
      def.name = f.value("name", "");
      def.description = f.value("description", "");
      if (f.contains("parameters") && f["parameters"].is_object())
        def.parameters = f["parameters"];
    } else {
      def.name = t.value("name", "");
      def.description = t.value("description", "");
      if (t.contains("parameters") && t["parameters"].is_object())
        def.parameters = t["parameters"];
    }
    if (!def.name.empty()) out.push_back(def);
  }
  return out;
}

// OpenAI messages → toolcall::Message 列表
//
// 规则：
//   * role=system → Message{role:"system", content:...}（render_full_prompt 会单独处理）
//   * role=user → Message{role:"user", content:...}
//   * role=assistant 无 tool_calls → Message{role:"assistant", content:...}
//   * role=assistant 含 tool_calls → 把每个 tool_call 拼成 <tool_call>{...}</tool_call>
//     块写到 content（与训练数据同形）；tool_calls 数组里的 name 也用于 message 渲染
//     注：训练时 assistant 轮的 output 形态是 "<tool_call>{...}</tool_call>" 或纯文本，
//     所以直接拼 <tool_call>...</tool_call> 进 content 与训练同分布。
//   * role=tool → 拼 <tool_response>{"name":<from preceding assistant tool_call>,
//                                       "content":<message.content>}</tool_response>
//
// 注意:tool 消息需要从前面最近的 assistant tool_call 推断 tool_name
// （OpenAI 协议里 tool message 不携带 name 字段）。
std::vector<toolcall::Message> openai_messages_to_hermes(const json& messages) {
  std::vector<toolcall::Message> out;
  std::string last_tool_name;  // 上一个 assistant tool_call 的 name
  for (const auto& m : messages) {
    std::string role = m.value("role", "");
    // content 可以是 string（标准）也可以是 array[{type:text,text:...}]（OpenAI 新版 / Pi）
    std::string content;
    if (m.contains("content") && m["content"].is_string()) {
      content = m["content"].get<std::string>();
    } else if (m.contains("content") && m["content"].is_array()) {
      for (const auto& part : m["content"]) {
        if (part.is_object() && part.value("type", "") == "text") {
          if (!content.empty()) content += "\n";
          content += part.value("text", "");
        }
      }
    }
    if (role == "system") {
      out.push_back({"system", content});
    } else if (role == "user") {
      out.push_back({"user", content});
    } else if (role == "assistant") {
      if (m.contains("tool_calls") && m["tool_calls"].is_array()
          && !m["tool_calls"].empty()) {
        // 拼接所有 tool_call 块（ch12 多轮 dispatcher 也是多个 <tool_call> 同轮处理）
        std::string buf;
        for (const auto& tc : m["tool_calls"]) {
          std::string name;
          std::string args_str;
          if (tc.contains("function") && tc["function"].is_object()) {
            name = tc["function"].value("name", "");
            args_str = tc["function"].value("arguments", "{}");
          } else {
            name = tc.value("name", "");
            args_str = tc.value("arguments", "{}");
          }
          // arguments 字段是 JSON 字符串，需要嵌入到外层 JSON
          // 安全处理：args_str 可能是字符串也可能是对象（OpenAI 标准是字符串）
          json arg_obj;
          if (args_str.empty()) arg_obj = json::object();
          else {
            arg_obj = json::parse(args_str, nullptr, /*allow_exceptions=*/false);
            if (arg_obj.is_discarded()) arg_obj = json::object();
          }
          json inner = json::object();
          inner["name"] = name;
          inner["arguments"] = arg_obj;
          buf += toolcall::kToolCallOpen + "\n";
          buf += inner.dump();
          buf += "\n" + toolcall::kToolCallClose;
          last_tool_name = name;  // 记住最近一个
        }
        out.push_back({"assistant", buf});
      } else {
        // 纯文本 assistant 轮
        out.push_back({"assistant", content});
        last_tool_name.clear();
      }
    } else if (role == "tool") {
      // 回喂工具响应：包成 <tool_response>{...}</tool_response>
      // name 优先用 message 自身的 name 字段（OpenAI 扩展协议有），否则用 last_tool_name
      std::string name = m.value("name", last_tool_name);
      json inner = json::object();
      inner["name"] = name;
      // content 可能是字符串（标准）或对象（部分客户端传对象）
      if (content.empty()) inner["content"] = json::object();
      else {
        json c = json::parse(content, nullptr, /*allow_exceptions=*/false);
        if (c.is_discarded()) inner["content"] = content;  // 当字符串
        else inner["content"] = c;
      }
      // 信封：<tool_response>{"name":..., "content":...}</tool_response>
      // 与训练数据严格同形（dispatcher.cpp 同款）
      out.push_back({"tool", toolcall::kStopToolResponse + inner.dump() + toolcall::kStopToolResponse});
    }
  }
  return out;
}

void handle_client(int client_fd, toolcall::Generator& gen,
                   toolcall::ToolRegistry& registry,
                   const std::string& model_path) {
  std::string raw;
  char buf[8192];
  ssize_t n;
  // 阶段 1：读到 \r\n\r\n 为止（headers 完整）
  while ((n = read(client_fd, buf, sizeof(buf))) > 0) {
    raw.append(buf, n);
    if (raw.find("\r\n\r\n") != std::string::npos) break;
  }
  // 阶段 2：按 Content-Length 把 body 补齐（防止 Content-Length > 8KB 时
  //          单次 read 已拿到 headers 但 body 仍残留在 socket 的情况）
  auto hdr_end = raw.find("\r\n\r\n");
  if (hdr_end != std::string::npos) {
    std::string head = raw.substr(0, hdr_end);
    size_t content_length = 0;
    auto cl_pos = head.find("Content-Length:");
    if (cl_pos != std::string::npos) {
      try { content_length = std::stoul(head.substr(cl_pos + 15)); }
      catch (...) { content_length = 0; }
    }
    size_t body_have = raw.size() - (hdr_end + 4);
    while (body_have < content_length &&
           (n = read(client_fd, buf, sizeof(buf))) > 0) {
      raw.append(buf, n);
      body_have += static_cast<size_t>(n);
    }
  }

  HttpRequest req;
  std::string response;
  try {
    if (!parse_http(raw, req)) {
      response = http_response(400, "application/json", "{\"error\":\"bad request\"}");
    } else if (req.method == "GET" && req.path == "/health") {
      json out = {{"status", "ok"}, {"model", "chapter12_toolcalling"},
                  {"weights", model_path}};
      response = http_response(200, "application/json", out.dump());
    } else if (req.method == "GET" && req.path == "/v1/models") {
      // OpenAI 兼容: 模型列表。CodeBuddy 等 IDE 会在保存自定义模型配置时探一下这个端点,
      // 缺失会让 IDE 误判为认证失败。
      json out = {
          {"object", "list"},
          {"data", json::array({
              {{"id", "book-toolcall"}, {"object", "model"},
               {"created", 1700000000}, {"owned_by", "local"}}
          })}};
      response = http_response(200, "application/json", out.dump());
    } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
      std::string auth = extract_auth_bearer(raw);
      (void)auth;  // 当前实现：放行

      // GPT-2 medium context = 1024 token；超长 prompt 触发 libtorch 内部 OOM。
      // 粗略按字符估算（~4 chars/token，messages 序列化前整体 2x 富余）：
      //   1024 token × 4 chars × 2 = 8192 chars。超 8KB 直接 400。
      if (req.body.size() > 8192) {
        response = http_response(400, "application/json",
            "{\"error\":{\"message\":\"request body too large: book-toolcall context "
            "window is 1024 tokens, please shorten system prompt\",\"type\":"
            "\"invalid_request_error\"}}");
      } else {
      auto j = json::parse(req.body);
      std::string model_name = j.value("model", "chapter12-toolcall");
      int64_t max_tokens = 256;
      if (j.contains("max_tokens") && j["max_tokens"].is_number_integer())
        max_tokens = j["max_tokens"].get<int64_t>();
      else if (j.contains("max_new_tokens") && j["max_new_tokens"].is_number_integer())
        max_tokens = j["max_new_tokens"].get<int64_t>();
      // temperature/stream/top_p 等其他 OpenAI 字段当前忽略（贪心解码 + 默认 stop 串）

      auto messages_json = j.value("messages", json::array());
      // 调试日志：记录请求结构（用于诊断 Pi vs curl 的差异）
      std::cerr << "[tool_serve] POST messages.size=" << messages_json.size()
                << " body_bytes=" << req.body.size()
                << " has_tools=" << (j.contains("tools") ? "y" : "n")
                << " stream=" << (j.value("stream", false) ? "y" : "n")
                << " model=" << model_name << "\n";
      // 把每条 message 的 role + 前 60 字符打出来（看 system prompt 内容）
      for (size_t i = 0; i < messages_json.size() && i < 5; ++i) {
        const auto& m = messages_json[i];
        std::string role = m.value("role", "?");
        std::string content;
        if (m.contains("content") && m["content"].is_string()) content = m["content"].get<std::string>();
        else if (m.contains("content") && m["content"].is_array()) {
          for (const auto& p : m["content"])
            if (p.is_object() && p.value("type", "") == "text") content += p.value("text", "");
        }
        if (content.size() > 60) content = content.substr(0, 60) + "...";
        std::string cn = content; for (auto& c : cn) if (c == '\n') c = '\\';
        std::cerr << "  msg[" << i << "] role=" << role << " content=\"" << cn << "\"\n";
      }
      if (!messages_json.is_array() || messages_json.empty()) {
        response = http_response(400, "application/json",
            "{\"error\":{\"message\":\"messages must be a non-empty array\","
            "\"type\":\"invalid_request_error\"}}");
      } else {
        // 1. OpenAI messages → Hermes 形态（复用 content 提取逻辑：string / array 兼容）
        auto hermes_messages = openai_messages_to_hermes(messages_json);

        // 2. 取最后一条 user 作为 query（Pi 多轮 history 里只挑最新一条 user）
        std::string user_query;
        for (auto it = hermes_messages.rbegin(); it != hermes_messages.rend(); ++it) {
          if (it->role == "user") { user_query = it->content; break; }
        }
        if (user_query.empty()) {
          response = http_response(400, "application/json",
              "{\"error\":{\"message\":\"messages must contain at least one user role\","
              "\"type\":\"invalid_request_error\"}}");
        } else {
          // 3. 拼 system_prompt（多轮 system 合并）
          std::string system_prompt;
          for (const auto& m : hermes_messages) {
            if (m.role == "system") {
              if (!system_prompt.empty()) system_prompt += "\n";
              system_prompt += m.content;
            }
          }

          // 4. ★核心改造★：用 run_loop 替代单轮 generate
          //    run_loop 内部消化 tool_call + tool_response，最多 max_turns 轮
          //    Pi 看不到中间过程，只看到最终 answer（finish_reason="stop"）
          //    与原 tool_dispatch（CLI）共享同一份 dispatcher + ToolRegistry
          toolcall::DispatchOptions opt;
          opt.max_turns = 4;
          opt.max_new = max_tokens;
          opt.system = system_prompt;
          opt.verbose = false;  // dispatcher 内部 verbose 走 std::cout 默认 buffered，不一定落盘

          // 调试日志（stderr 默认 unbuffered）：记录每轮是否调工具 + 工具结果
          auto dispatch = toolcall::run_loop(gen, registry, user_query, opt);
          std::cerr << "[tool_serve] user_query=\"" << user_query.substr(0, 60)
                    << "\" turns=" << dispatch.turns.size()
                    << " truncated=" << dispatch.truncated
                    << " answer_len=" << dispatch.answer.size() << "\n";
          for (const auto& t : dispatch.turns) {
            std::cerr << "  [turn " << t.index << "] called_tool=" << t.called_tool
                      << " seconds=" << t.seconds << "\n";
            if (t.called_tool) {
              std::cerr << "     tool_result=" << t.tool_result.substr(0, 200) << "\n";
            }
          }

          // 5. 包成 OpenAI chat completion 响应（隐藏中间 tool_call）
          json choice;
          choice = {
              {"index", 0},
              {"message", json{{"role", "assistant"}, {"content", dispatch.answer}}},
              {"finish_reason", dispatch.truncated ? "length" : "stop"}
          };
          // 调试元数据：truncated / 模型越界时塞 metadata（不破坏 OpenAI 主契约）
          if (dispatch.truncated || dispatch.model_overstepped) {
            choice["message"]["metadata"] = {
                {"truncated", dispatch.truncated},
                {"model_overstepped", dispatch.model_overstepped},
                {"turns", dispatch.turns.size()}
            };
          }

          json out = {
              {"id", make_response_id()},
              {"object", "chat.completion"},
              {"created", std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count()},
              {"model", model_name},
              {"choices", json::array({choice})},
              {"usage", json{{"prompt_tokens", 0}, {"completion_tokens", 0}, {"total_tokens", 0}}}
          };

          bool stream = j.value("stream", false);
          if (!stream) {
            response = http_response(200, "application/json", out.dump());
          } else {
            // SSE 包装：run_loop 已消化多轮，最终一次性发 SSE。
            std::string sse;
            // chunk 1: role + 完整 content（一次性发出；不做增量拼接）
            json delta1;
            delta1["role"] = "assistant";
            delta1["content"] = dispatch.answer;
            json chunk1 = {
                {"id", out["id"]}, {"object", "chat.completion.chunk"},
                {"created", out["created"]}, {"model", model_name},
                {"choices", json::array({{{"index", 0},
                                           {"delta", delta1},
                                           {"finish_reason", nullptr}}})}};
            sse += "data: " + chunk1.dump() + "\n\n";

            // chunk 2: finish_reason 收尾
            json chunk2 = {
                {"id", out["id"]}, {"object", "chat.completion.chunk"},
                {"created", out["created"]}, {"model", model_name},
                {"choices", json::array({{{"index", 0},
                                           {"delta", json::object()},
                                           {"finish_reason", choice["finish_reason"]}}})}};
            sse += "data: " + chunk2.dump() + "\n\n";
            sse += "data: [DONE]\n\n";

            response = http_response(200, "text/event-stream", sse);
          }
        }  // close user_query nonempty else
      }  // close messages nonempty else
      }  // close body-too-large else
    } else if (req.method == "OPTIONS") {
      response = http_response(200, "text/plain", "");
    } else {
      response = http_response(404, "application/json", "{\"error\":\"not found\"}");
    }
  } catch (const std::exception& e) {
    response = http_response(400, "application/json",
                             std::string("{\"error\":\"") + e.what() + "\"}");
  }
  send(client_fd, response.data(), response.size(), 0);
  close(client_fd);
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    at::globalContext().setAllowTF32CuBLAS(false);
    auto opts = parse_args(argc, argv);
    torch::Device device = opts.use_cuda ? (torch::cuda::is_available()
                                              ? torch::Device(torch::kCUDA, 0)
                                              : torch::Device(torch::kCPU))
                                         : torch::Device(torch::kCPU);
    std::cout << "=== tool_serve（OpenAI 兼容 Function Calling 服务）===\n"
              << "模型: " << opts.model << "\n"
              << "规模: " << opts.size << "\n"
              << "设备: " << device << "\n";

    toolcall::Generator gen(opts.model, opts.size, device,
                            std::string(TOKENIZER_DIR));
    std::cout << "[完成] 模型加载\n";

    // 工具注册表（单例，所有请求共享）：get_stock_price / convert_currency / calculate_loan_payment
    // 定义逐字节取自 Hermes 语料主流变体，实现为本地确定性 mock。
    // tool_serve 内部用 run_loop 消化 tool_call，Pi 看不到中间过程。
    toolcall::ToolRegistry registry;
    registry.register_builtin_tools();
    std::cout << "[完成] 工具注册表: "
              << registry.defs().size() << " 个内置工具\n";

    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(opts.port));
    if (bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
      throw std::runtime_error("端口绑定失败: " + std::to_string(opts.port));
    }
    listen(listen_fd, 16);
    std::cout << "[监听] http://0.0.0.0:" << opts.port << "\n"
              << "  健康检查:  curl " << opts.port << "/health\n"
              << "  OpenAI 协议: curl -X POST localhost:" << opts.port
              << "/v1/chat/completions -H 'Authorization: Bearer x'\n"
              << "    -d '{\"messages\":[{\"role\":\"user\",\"content\":\"...\"}],"
              << "\"tools\":[...]}'\n";

    std::atomic<int> requests{0};
    for (;;) {
      int client = accept(listen_fd, nullptr, nullptr);
      if (client < 0) continue;
      requests++;
      std::thread([client, &gen, &registry, &model_path = opts.model] {
        handle_client(client, gen, registry, model_path);
      }).detach();
    }
  } catch (const std::exception& e) {
    std::cerr << "错误: " << e.what() << "\n";
    return 1;
  }
}