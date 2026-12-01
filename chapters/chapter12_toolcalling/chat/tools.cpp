// chapters/chapter12_toolcalling/chat/tools.cpp
// ---------------------------------------------------------------------------
// 工具注册表的实现 + 两个内置工具。
//
// 内置工具的"定义"不是我们发明的：get_stock_price + get_movie_details 这个
// 两工具组合是 Hermes 语料里真实出现的 <tools> 块（17 个样本的家族，两个
// 工具在族内都有调用）。这里的 name/description/parameters 逐字节取自该家族
// 的定义原文——推理时的 <tools> 块就是模型训练时见过的块（教程 12.2）。
//
// "实现"则是本地确定性代码（不联网，保证每次运行输出一致）：
//   get_stock_price    查固定价格表（键为公司名，与语料调用的 company 参数一致）
//   get_movie_details  查固定影片信息表；未收录的影片直接拒绝（教程 12.3 沙箱）
// ---------------------------------------------------------------------------
#include "tools.h"

#include <cctype>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace toolcall {

ToolRegistry& ToolRegistry::register_tool(
    const ToolDef& def, std::function<std::string(const ToolCall&)> fn) {
  entries_.push_back({def, std::move(fn)});
  return *this;
}

std::vector<ToolDef> ToolRegistry::defs() const {
  std::vector<ToolDef> out;
  out.reserve(entries_.size());
  for (const auto& e : entries_) out.push_back(e.def);
  return out;
}

bool ToolRegistry::has(const std::string& name) const {
  for (const auto& e : entries_) {
    if (e.def.name == name) return true;
  }
  return false;
}

ToolRegistry& ToolRegistry::reorder(const std::vector<std::string>& order) {
  std::vector<Entry> out;
  out.reserve(order.size());
  for (const auto& name : order) {
    bool found = false;
    for (const auto& e : entries_) {
      if (e.def.name == name) {
        out.push_back(e);
        found = true;
        break;
      }
    }
    if (!found) throw std::runtime_error("未注册的工具: " + name);
  }
  entries_ = std::move(out);
  return *this;
}

std::string ToolRegistry::call(const ToolCall& call) const {
  const std::string& name = call.name;
  if (name.empty()) {
    json err = json::object();
    err["error"] = "tool_call 缺少 name 字段";
    return err.dump();
  }

  for (const auto& e : entries_) {
    if (e.def.name != name) continue;
    try {
      return e.fn(call);
    } catch (const std::exception& ex) {
      json err = json::object();
      err["error"] = std::string("工具执行失败: ") + ex.what();
      return err.dump();
    }
  }

  // 未注册的工具：回喂错误而不是崩溃，让模型在下一轮自行纠正。
  json err = json::object();
  err["error"] = "未注册的工具: " + name;
  err["available"] = json::array();
  for (const auto& e : entries_) err["available"].push_back(e.def.name);
  return err.dump();
}

namespace {

// 语料里 get_stock_price 的调用参数以 company 为主（本家族全部用 company），
// 兼容 symbol / stock_symbol 两种变体写法。
std::string stock_company(const ToolCall& call) {
  for (const char* key : {"company", "symbol", "stock_symbol"}) {
    std::string v = call.arguments.value(key, std::string(""));
    if (!v.empty()) return v;
  }
  return "";
}

// 白名单：只认这几家确定性报价的公司（沙箱思路——白名单放在离输入最近的
// 工具函数里，dispatcher 无法替所有工具做判断）。
double stock_price(const std::string& company) {
  static const std::map<std::string, double> kPrices = {
      {"Apple", 150.75}, {"Microsoft", 210.22}, {"Google", 175.40},
      {"Amazon", 185.50}, {"Tesla", 250.30},
  };
  auto it = kPrices.find(company);
  return it == kPrices.end() ? 100.00 : it->second;
}

}  // namespace

void ToolRegistry::register_builtin_tools() {
  // ---- get_stock_price：定义逐字节取自语料家族原文 ----
  {
    ToolDef d;
    d.name = "get_stock_price";
    d.description = "Get the current stock price of a company";
    d.parameters = json::parse(R"({
      "properties": {
        "company": {
          "type": "string",
          "description": "The name of the company"
        }
      },
      "required": ["company"],
      "type": "object"
    })");

    register_tool(d, [](const ToolCall& call) -> std::string {
      std::string company = stock_company(call);
      if (company.empty()) throw std::runtime_error("缺少参数 company");
      // 语料结果形如 {"stock_price": "$150.75"}——两位小数 + 美元前缀
      std::ostringstream os;
      os << std::fixed << std::setprecision(2) << stock_price(company);
      json r = json::object();
      r["stock_price"] = "$" + os.str();
      return r.dump();
    });
  }

  // ---- get_movie_details：定义逐字节取自语料家族原文 ----
  {
    ToolDef d;
    d.name = "get_movie_details";
    d.description = "Get details about a movie";
    d.parameters = json::parse(R"({
      "properties": {
        "title": {
          "type": "string",
          "description": "The title of the movie"
        }
      },
      "required": ["title"],
      "type": "object"
    })");

    register_tool(d, [](const ToolCall& call) -> std::string {
      std::string title = call.arguments.value("title", std::string(""));
      if (title.empty()) throw std::runtime_error("缺少参数 title");
      // 语料结果形如 {"title": "Inception", "year": 2010, "director": ...}
      static const std::map<std::string, json> kMovies = {
          {"Inception",
           {{"title", "Inception"}, {"year", 2010},
            {"director", "Christopher Nolan"}, {"genre", "Sci-Fi"}}},
          {"The Dark Knight",
           {{"title", "The Dark Knight"}, {"year", 2008},
            {"director", "Christopher Nolan"}, {"genre", "Action"}}},
          {"Titanic",
           {{"title", "Titanic"}, {"year", 1997},
            {"director", "James Cameron"}, {"genre", "Romance"}}},
      };
      auto it = kMovies.find(title);
      if (it == kMovies.end()) throw std::runtime_error("未收录的影片: " + title);
      return it->second.dump();
    });
  }
}

}  // namespace toolcall
