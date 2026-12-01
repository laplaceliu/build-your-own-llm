// tool_merge.cpp
// 教程第 12 章数据准备的第一步：合并原始数据（教程页面 12-tool-calling.adoc）
// 把 data/raw/ 下所有 Hermes JSON 合并成一个 JSON 数组。
//
//   ./build/tool_merge --dir data/raw --out data/raw/all-merged.json
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "chat_template.h"

namespace {
using toolcall::json;

std::string read_all(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) throw std::runtime_error("无法打开文件: " + path);
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

void usage() {
  std::cout << "用法: tool_merge --dir data/raw [--out data/raw/all-merged.json]\n";
}
}  // namespace

int main(int argc, char* argv[]) {
  try {
    std::string dir = "data/raw";
    std::string out;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto next = [&](const char* name) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("缺少参数: ") + name);
        return argv[++i];
      };
      if (a == "--dir") dir = next("--dir");
      else if (a == "--out") out = next("--out");
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else throw std::runtime_error("未知参数: " + a);
    }
    if (out.empty()) out = dir + "/all-merged.json";

    namespace fs = std::filesystem;
    if (!fs::is_directory(dir)) throw std::runtime_error("目录不存在: " + dir);
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(dir)) {
      if (!e.is_regular_file()) continue;
      if (e.path().extension() != ".json") continue;
      if (e.path().filename() == fs::path(out).filename()) continue;
      files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());

    json all = json::array();
    for (const auto& f : files) {
      std::string raw = read_all(f.string());
      std::string t = toolcall::trim(raw);
      if (t.empty()) continue;
      json j = json::parse(raw, nullptr, false);
      if (j.is_discarded()) {
        std::cerr << "[warn] " << f.filename().string() << ": JSON 解析失败，跳过\n";
        continue;
      }
      if (j.is_array()) {
        std::cout << "[merge] " << f.filename().string() << ": " << j.size() << " samples\n";
        for (const auto& s : j) all.push_back(s);
      } else {
        std::cout << "[merge] " << f.filename().string() << ": 1 sample\n";
        all.push_back(j);
      }
    }

    std::ofstream ofs(out, std::ios::binary);
    if (!ofs.is_open()) throw std::runtime_error("无法写出: " + out);
    ofs << all.dump(-1, ' ', false, json::error_handler_t::replace);
    std::cout << "[merge] total: " << all.size() << " samples -> " << out << "\n";
    std::cout << "[merge] " << all.dump().size() << " bytes\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "错误: " << e.what() << "\n";
    return 1;
  }
}
