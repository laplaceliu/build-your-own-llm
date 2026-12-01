// chapter1_lab_01_bigram_predictor / bigram_predictor_main.cpp
//
// 一个能跑的 "8 行预言机" —— 用 libtorch 实现。
//
// 运行：
//   ./bigram_predictor_demo
//   ./bigram_predictor_demo --seed 7 --temperature 0.7
//
// 期望输出（贪心行为确定；sample 行有随机性）：
//   [vocab]    = 11
//   [the ->]   the(0.333333) cat(0.222222) mat(0.222222) dog(0.111111) rug(0.111111)
//   [greedy ]  the the the the the the the the    ← 贪心塌缩
//   [sample]   带温度采样，短句更发散

#include "bigram_predictor.hpp"

#include <torch/torch.h>

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

// 一段刻意构造的教学语料：「the the」高频共现，复现 bigram 贪心解码
// 陷入不动点循环的经典失败案例（Holtzman et al., 2020 所述的文本退化）。
// the 的后继分布：the 3/9、cat 2/9、mat 2/9、dog 1/9、rug 1/9——既分散又以 the 为峰。
constexpr const char* kCorpus =
    "the the cat sat on the mat . "
    "the the cat sat on the mat . "
    "the the dog ran to the rug . "
    "a cat sat on a mat . ";

void print_usage() {
    std::cout
        << "用法: bigram_predictor_demo [选项]\n"
        << "  --seed <int>          随机种子（默认 123）\n"
        << "  --temperature <float> 采样温度（默认 0.0 = 贪心）\n";
}

}  // namespace

int main(int argc, char** argv) {
    int64_t seed = 123;
    double temperature = 0.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--seed" && i + 1 < argc)        seed = std::stoll(argv[++i]);
        else if (a == "--temperature" && i + 1 < argc) temperature = std::stod(argv[++i]);
        else if (a == "--help" || a == "-h") { print_usage(); return 0; }
    }

    torch::manual_seed(seed);

    c1::lab01::BigramPredictor pred;
    pred.feed(kCorpus);

    std::cout << "[vocab]    = " << pred.vocab_size() << "\n";

    // 打印 "the" 行的 top-3 概率（按概率降序）
    int64_t the_id = -1;
    for (int64_t i = 0; i < pred.vocab_size(); ++i) {
        if (pred.id_to_token(i) == "the") { the_id = i; break; }
    }
    if (the_id >= 0) {
        auto probs = pred.probability_matrix();
        auto row = probs.select(0, the_id);
        auto [vals, idx] = row.sort(/*dim=*/-1, /*descending=*/true);
        std::cout << "[the ->]   ";
        const int64_t k = std::min<int64_t>(5, pred.vocab_size());
        for (int64_t j = 0; j < k; ++j) {
            std::cout << pred.id_to_token(idx[j].item<int64_t>())
                      << "(" << vals[j].item<double>() << ") ";
        }
        std::cout << "\n";
    }

    // 贪心链式生成 8 个 token —— 经典的 "the the the..." 塌缩演示
    std::cout << "[greedy ]  ";
    int64_t cur = the_id;
    // 未定义 generator：multinomial 走全局 RNG，可复现性由 manual_seed(seed) 保证
    at::Generator gen;
    for (int i = 0; i < 8; ++i) {
        cur = (temperature <= 0.0)
                  ? pred.predict_greedy(cur)
                  : pred.sample(cur, temperature, gen);
        std::cout << pred.id_to_token(cur) << " ";
    }
    std::cout << "\n";

    // 采样链式生成 —— 同样从 "the" 出发，但用 temperature=0.7 让其发散
    if (temperature <= 0.0) {
        std::cout << "[sample]   (用 --temperature 0.7 试试采样模式)\n";
    } else {
        std::cout << "[sample]   ";
        cur = the_id;
        for (int i = 0; i < 12; ++i) {
            cur = pred.sample(cur, temperature, gen);
            std::cout << pred.id_to_token(cur) << " ";
        }
        std::cout << "\n";
    }

    return 0;
}
