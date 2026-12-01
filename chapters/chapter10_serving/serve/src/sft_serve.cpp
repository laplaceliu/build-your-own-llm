// sft_serve.cpp
// 教程第 10 章《训练-推理分离与 HTTP 服务》10.4 节：推理服务 sft_serve
// 教程页面：10-serving.adoc（book/content/build-your-own-llm/modules/ROOT/pages/）
// 推理 HTTP 服务：加载微调模型，对外提供 REST API（含 OpenAI 兼容）。
//
// 端点:
//   GET  /health                           健康检查
//   POST /v1/chat                          旧端点: {"instruction","input"?,"max_tokens"?}
//   POST /v1/generate                      OpenAI 风格消息（messages 数组）
//   POST /v1/chat/completions              标准 OpenAI 协议（CodeBuddy/agent 用）
//                                          请求: {"model","messages":[{"role","content"}],
//                                                 "temperature"?,"max_tokens"?}
//                                          响应: {"id","object","created","model",
//                                                 "choices":[{"index","message",
//                                                            "finish_reason"}],
//                                                 "usage"}
//
// 用法:
//   sft_serve --model <pth> [--port 8080] [--size small|medium|large|xl]
//            [--tokenizer <dir>] [--no-cuda]
//
// 鉴权: Authorization: Bearer <key>（任意非空字符串即通过；缺省也允许，便于本地 agent）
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

#include "gpt_sft_core.h"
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
  std::string model = DATA_DIR "/gpt2-medium-sft.pth";
  std::string size = "medium";
  int port = 8080;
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

// 从原始 HTTP 请求里抽取 Authorization header（已 trim）。
// 仅用于 OpenAI 兼容端点的鉴权占位（当前策略：任意非空值即通过）。
std::string extract_auth_bearer(const std::string& raw) {
  auto header_end = raw.find("\r\n\r\n");
  if (header_end == std::string::npos) return "";
  std::istringstream hs(raw.substr(0, header_end));
  std::string line;
  while (std::getline(hs, line)) {
    if (line.rfind("Authorization:", 0) == 0 || line.rfind("authorization:", 0) == 0) {
      std::string rest = line.substr(line.find(':') + 1);
      // trim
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

// 把 OpenAI messages 列表转成 (instruction, input) 对，喂给 Alpaca 模板。
// 规则：
//   * 全部 system 消息合并到 instruction 段开头（system 优先）
//   * 最后一条 role=user 的 content 当 instruction
//   * 之前所有 user/assistant 交替拼成多轮对话，写入 input
//   * 单轮场景（无历史）时 input 为空
std::pair<std::string, std::string>
messages_to_alpaca(const json& messages) {
  std::string system_all;
  std::string history;
  std::string last_user;
  std::string cur_role;
  std::string cur_buf;
  auto flush_turn = [&](const std::string& role, const std::string& content) {
    if (role.empty()) return;
    if (role == "user")      history += "User: " + content + "\n\n";
    else if (role == "assistant") history += "Assistant: " + content + "\n\n";
    // system / tool 不写入 history
  };

  for (const auto& m : messages) {
    std::string role = m.value("role", "");
    std::string content = m.value("content", "");
    if (role == "system") {
      if (!system_all.empty()) system_all += "\n";
      system_all += content;
    } else if (role == "user") {
      if (!cur_role.empty()) flush_turn(cur_role, cur_buf);
      cur_role = "user"; cur_buf = content;
      last_user = content;
    } else if (role == "assistant") {
      if (!cur_role.empty()) flush_turn(cur_role, cur_buf);
      cur_role = "assistant"; cur_buf = content;
    }
    // tool role 暂不处理（ch10 通用指令模型无工具能力）
  }
  if (!cur_role.empty()) flush_turn(cur_role, cur_buf);

  std::string instruction = last_user.empty()
      ? (system_all.empty() ? "" : system_all)
      : (system_all.empty() ? last_user : (system_all + "\n\n" + last_user));

  // 去掉 history 末尾多余换行
  while (!history.empty() && (history.back() == '\n' || history.back() == ' '))
    history.pop_back();

  return {instruction, history};
}

// OpenAI 响应 id 生成（chatcmpl-xxx）
std::string make_response_id() {
  static std::mt19937_64 rng(std::chrono::steady_clock::now().time_since_epoch().count());
  static const char* hex = "0123456789abcdef";
  std::string s = "chatcmpl-";
  for (int i = 0; i < 24; ++i) s += hex[rng() & 0xF];
  return s;
}

void handle_client(int client_fd, ch4::GPTModel& model, ch2::BpeTokenizer& tokenizer,
                   const torch::Device& device, const std::string& model_path) {
  // 读取请求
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
      json out = {{"status", "ok"}, {"model", "chapter10_serving"},
                  {"weights", model_path}};
      response = http_response(200, "application/json", out.dump());
    } else if (req.method == "POST" && (req.path == "/v1/chat" ||
                                        req.path == "/v1/generate")) {
      // 旧端点：保留原行为（Alpaca 单条）
      auto j = json::parse(req.body);
      std::string instruction = j.value("instruction", "");
      std::string input = j.value("input", "");
      int64_t max_tokens = j.value("max_tokens", j.value("max_new_tokens", 128));

      if (instruction.empty() && j.contains("messages")) {
        auto alp = messages_to_alpaca(j["messages"]);
        instruction = alp.first;
        input = alp.second;
      }

      auto reply = gpt_sft::generate_response(model, tokenizer, instruction, input,
                                              max_tokens, device);
      json out = {{"response", reply}, {"instruction", instruction}, {"input", input}};
      response = http_response(200, "application/json", out.dump());
    } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
      // OpenAI 兼容端点
      // 鉴权占位：Authorization: Bearer <任意非空> 或缺省（本地 agent 友好）
      std::string auth = extract_auth_bearer(raw);
      (void)auth;  // 当前实现：放行所有
      auto j = json::parse(req.body);

      std::string model_name = j.value("model", "chapter10");
      int64_t max_tokens = j.value("max_tokens", j.value("max_new_tokens", 256));
      // temperature 当前无效（贪心解码）；保留字段以兼容 OpenAI 客户端
      j.value("temperature", 1.0);

      auto messages = j.value("messages", json::array());
      if (!messages.is_array() || messages.empty()) {
        response = http_response(400, "application/json",
            "{\"error\":{\"message\":\"messages must be a non-empty array\","
            "\"type\":\"invalid_request_error\"}}");
      } else {
        auto alp = messages_to_alpaca(messages);
        auto reply = gpt_sft::generate_response(model, tokenizer,
                                                alp.first, alp.second,
                                                max_tokens, device);
        json out = {
            {"id", make_response_id()},
            {"object", "chat.completion"},
            {"created", std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::system_clock::now().time_since_epoch()).count()},
            {"model", model_name},
            {"choices", json::array({
                json{{"index", 0},
                     {"message", json{{"role", "assistant"}, {"content", reply}}},
                     {"finish_reason", "stop"}}
            })},
            {"usage", json{{"prompt_tokens", 0}, {"completion_tokens", 0}, {"total_tokens", 0}}}
        };
        response = http_response(200, "application/json", out.dump());
      }
    } else if (req.method == "OPTIONS") {
      // CORS preflight（CodeBuddy 等浏览器内嵌客户端会发）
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
    torch::Device device = opts.use_cuda ? gpt_sft::select_device()
                                         : torch::Device(torch::kCPU);
    std::cout << "=== sft_serve（推理服务）===\n"
              << "模型: " << opts.model << "\n"
              << "设备: " << device << "\n";

    auto cfg = gpt_sft::config_for_size(opts.size);
    auto model = gpt_sft::make_model(cfg);
    torch::load(model, opts.model);  // 加载微调 .pth
    model->to(device);
    model->eval();
    std::cout << "[完成] 模型加载\n";

    ch2::BpeTokenizer tokenizer(TOKENIZER_DIR "/encoder.json",
                                TOKENIZER_DIR "/vocab.bpe");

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
              << "  健康检查:   curl " << opts.port << "/health\n"
              << "  旧端点:     curl -X POST localhost:" << opts.port
              << "/v1/chat -d '{\"instruction\":\"...\"}'\n"
              << "  OpenAI 协议: curl -X POST localhost:" << opts.port
              << "/v1/chat/completions -H 'Authorization: Bearer x'"
              << " -d '{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'\n";

    std::atomic<int> requests{0};
    for (;;) {
      int client = accept(listen_fd, nullptr, nullptr);
      if (client < 0) continue;
      requests++;
      std::thread([client, &model, &tokenizer, &device, &model_path = opts.model] {
        handle_client(client, model, tokenizer, device, model_path);
      }).detach();
    }
  } catch (const std::exception& e) {
    std::cerr << "错误: " << e.what() << "\n";
    return 1;
  }
}