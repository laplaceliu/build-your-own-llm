// chapters/chapter10_serving/serve/src/http_util.h
// ---------------------------------------------------------------------------
// 极简 HTTP/1.1 服务器工具：被 sft_serve（ch10 指令模型）与
// tool_serve（ch12 Function Calling 模型）共用。
//
// 能力:
//   * parse_http(raw, req) —— 解析 method/path/body
//   * http_response(code, content_type, body) —— 组装响应串
//   * url_decode(s) —— %xx 解码（当前未使用，预留）
//
// 设计：所有函数 inline header-only，调用方只要
//   #include "../chapter10_serving/serve/src/http_util.h"
// 即可；不强制统一 cmake 目标（ch12 通过 include path 直接复用）。
// ---------------------------------------------------------------------------
#pragma once

#include <sstream>
#include <stdexcept>
#include <string>

namespace httpsrv {

struct HttpRequest {
  std::string method, path, body;
};

inline std::string url_decode(const std::string& s) {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size()) {
      auto hex = [](char c) -> int {
        return (c >= '0' && c <= '9') ? c - '0'
             : (c >= 'a' && c <= 'f') ? c - 'a' + 10
             : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : 0;
      };
      out += static_cast<char>(hex(s[i + 1]) * 16 + hex(s[i + 2]));
      i += 2;
    } else {
      out += s[i];
    }
  }
  return out;
}

// 极简 HTTP/1.1 解析（支持 GET/POST + JSON body）。失败返回 false。
inline bool parse_http(const std::string& raw, HttpRequest& req) {
  auto header_end = raw.find("\r\n\r\n");
  if (header_end == std::string::npos) return false;
  std::string head = raw.substr(0, header_end);
  req.body = raw.substr(header_end + 4);

  std::istringstream hs(head);
  std::string line;
  std::getline(hs, line);
  std::istringstream reqline(line);
  reqline >> req.method >> req.path;

  // 读取 Content-Length 截断 body
  size_t content_length = 0;
  while (std::getline(hs, line) && !line.empty()) {
    if (line.size() > 16 && line.rfind("Content-Length:", 0) == 0) {
      content_length = std::stoul(line.substr(15));
    }
  }
  if (content_length > 0 && req.body.size() > content_length)
    req.body.resize(content_length);
  return true;
}

inline std::string http_response(int code, const std::string& content_type,
                                const std::string& body) {
  std::ostringstream ss;
  const char* reason = (code == 200) ? "OK"
                       : (code == 400) ? "Bad Request"
                       : (code == 404) ? "Not Found"
                       : (code == 405) ? "Method Not Allowed"
                       : (code == 500) ? "Internal Server Error"
                       : "OK";
  ss << "HTTP/1.1 " << code << " " << reason << "\r\n"
     << "Content-Type: " << content_type << "\r\n"
     << "Access-Control-Allow-Origin: *\r\n"
     << "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
     << "Content-Length: " << body.size() << "\r\n"
     << "Connection: close\r\n\r\n"
     << body;
  return ss.str();
}

}  // namespace httpsrv