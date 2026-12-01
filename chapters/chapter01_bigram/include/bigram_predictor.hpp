// chapter1_lab_01_bigram_predictor / bigram_predictor.hpp
//
// 序章配套代码：把"下一词预测"这件事压缩成一个 V×V 的概率矩阵。
//
// 设计原则：
//   * 完全自包含，仅依赖 libtorch 与 STL；
//   * 词表规模由语料决定（vocab_），无需预训练词表；
//   * 接口最小化：feed / predict_greedy / sample，方便教学演示。
//
// 之所以选择"二元语法（bigram）"作为本章的第一个 lab：
//   1. 它是"下一词预测"的最朴素近似，模型参数 = 一个条件概率表；
//   2. 用 libtorch 的索引 + softmax 就能跑，无需 nn::Module 子类化；
//   3. 它会"塌缩"成 the the the...，引出本章后面"为什么需要深度网络"的讨论。

#pragma once

#include <torch/torch.h>

#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace c1::lab01 {

class BigramPredictor {
public:
    // 把一段原始文本拆成 token（按空白与标点粗分），并把每个 token 映射到一个 int id。
    // 返回 (tokens, id 流)；id 流会同时填充到内部 vocab_ 中。
    std::vector<int64_t> tokenize(const std::string& text);

    // 用一段语料填充 bigram_ 计数表。
    void feed(const std::string& text);

    // 把计数表归一化成概率：P(next | current) = count(c, n) / count(c)
    // shape = [V, V]，第 i 行表示"当前词是 i，下一词是 j"的概率。
    torch::Tensor probability_matrix() const;

    // 贪心预测：返回当前 token 之后概率最大的那个 token 的 id。
    int64_t predict_greedy(int64_t current_id) const;

    // 按概率采样：返回从多项式分布中抽出的下一个 token id。
    // temperature 越小越"尖锐"（≈ 贪心），越大越"发散"。
    int64_t sample(int64_t current_id, double temperature = 1.0,
                   torch::Generator generator = {}) const;

    // 把 id 翻译回 token 字符串（用于打印）。
    const std::string& id_to_token(int64_t id) const { return id_to_token_.at(id); }
    int64_t vocab_size() const { return static_cast<int64_t>(id_to_token_.size()); }

private:
    std::unordered_map<std::string, int64_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    // bigram 计数：键 = (当前词 id, 下一词 id)。用坐标对而非平铺表，
    // 避免词表增长时行宽变化导致的索引错位。
    std::map<std::pair<int64_t, int64_t>, int64_t> bigram_;
    // unigram_[i] = 词 i 出现的总次数（用于归一化）。
    std::vector<int64_t> unigram_;

    int64_t add_or_get_id(const std::string& tok);
};

}  // namespace c1::lab01
