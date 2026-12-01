// chapter1_lab_01_bigram_predictor / bigram_predictor.cpp
//
// BigramPredictor 的实现：纯计数 + libtorch 的 softmax/argmax。
// 这一版不依赖 nn::Module，因为它本身就是一张概率表 —— 没有"可学习参数"。

#include "bigram_predictor.hpp"

#include <torch/torch.h>

#include <cctype>
#include <stdexcept>

namespace c1::lab01 {

namespace {

// 把一行原始文本切成 token：英文按空白与标点切，中文按字切。
// 这里用极简规则：连续 ASCII 字母/数字 = 一个 token；其他非空白字符 = 一个 token。
// 真实 BPE 见第 2 章，本章只要求"能跑"。
std::vector<std::string> split_tokens(const std::string& text) {
    std::vector<std::string> out;
    std::string buf;
    auto flush = [&]() {
        if (!buf.empty()) {
            out.push_back(buf);
            buf.clear();
        }
    };
    for (char c : text) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc)) {
            buf.push_back(static_cast<char>(std::tolower(uc)));
        } else {
            flush();
            if (!std::isspace(uc)) {
                out.emplace_back(1, static_cast<char>(uc));
            }
        }
    }
    flush();
    return out;
}

}  // namespace

std::vector<int64_t> BigramPredictor::tokenize(const std::string& text) {
    std::vector<int64_t> ids;
    ids.reserve(text.size());
    for (const auto& tok : split_tokens(text)) {
        ids.push_back(add_or_get_id(tok));
    }
    return ids;
}

int64_t BigramPredictor::add_or_get_id(const std::string& tok) {
    auto it = token_to_id_.find(tok);
    if (it != token_to_id_.end()) return it->second;
    const int64_t id = static_cast<int64_t>(id_to_token_.size());
    token_to_id_.emplace(tok, id);
    id_to_token_.push_back(tok);
    unigram_.push_back(0);
    return id;
}

void BigramPredictor::feed(const std::string& text) {
    auto ids = tokenize(text);
    if (ids.empty()) return;

    // 统计 unigram
    for (int64_t id : ids) ++unigram_[id];

    // 统计 bigram：(ids[t], ids[t+1])
    for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
        ++bigram_[{ids[i], ids[i + 1]}];
    }
}

torch::Tensor BigramPredictor::probability_matrix() const {
    const int64_t V = vocab_size();
    if (V == 0) {
        return torch::zeros({0, 0}, torch::kFloat);
    }
    auto counts = torch::zeros({V, V}, torch::kLong);
    for (const auto& [key, cnt] : bigram_) {
        counts[key.first][key.second] = cnt;
    }
    // 行和 = unigram_；用 clamp(min=1) 防止整除 0 导致 NaN。
    auto row_sum = torch::tensor(unigram_, torch::kFloat).clamp_min(1.0).reshape({V, 1});
    return counts.to(torch::kFloat) / row_sum;  // 广播：每行除以该行总和
}

int64_t BigramPredictor::predict_greedy(int64_t current_id) const {
    auto probs = probability_matrix();                  // [V, V]
    auto row = probs.select(/*dim=*/0, current_id);     // [V]
    return row.argmax().item<int64_t>();
}

int64_t BigramPredictor::sample(int64_t current_id, double temperature,
                                torch::Generator generator) const {
    if (temperature <= 0.0) return predict_greedy(current_id);

    auto probs = probability_matrix();                  // [V, V]
    auto row = probs.select(/*dim=*/0, current_id).clamp_min(1e-12);
    if (temperature != 1.0) {
        // 通过 log + 除以 temperature 实现 softmax 缩放
        row = (row.log() / temperature).softmax(/*dim=*/0);
    } else {
        row = row / row.sum();
    }
    if (generator.defined()) {
        return row.multinomial(1, /*replacement=*/false, generator).item<int64_t>();
    }
    return row.multinomial(1).item<int64_t>();
}

}  // namespace c1::lab01
