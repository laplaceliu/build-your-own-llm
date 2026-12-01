// chapters/chapter12_toolcalling/chat/generator.cpp
// ---------------------------------------------------------------------------
// 贪心解码的实现。相比 ch5::generate 多了 stop 串支持——因为 Function Calling
// 的生成必须在 </tool_call> 处立刻停下（教程 12.3）。
// ---------------------------------------------------------------------------
#include "generator.h"

#include <chrono>
#include <stdexcept>

#include "bpe_tokenizer.h"
#include "gpt.h"
#include "gpt_sft_core.h"
#include "training.h"

namespace toolcall {

struct Generator::Impl {
  ch4::GPTModel model{nullptr};
  std::unique_ptr<ch2::BpeTokenizer> tokenizer;
  int64_t context_length = 1024;
};

Generator::Generator(const std::string& model_path,
                     const std::string& size,
                     const torch::Device& device,
                     const std::string& tokenizer_dir)
    : device_(device), impl_(std::make_shared<Impl>()) {
  if (model_path.empty()) {
    throw std::runtime_error("必须给 --model <path>");
  }

  // 词表：默认取第 2 章的 data 目录
  const std::string tdir = tokenizer_dir.empty()
                               ? std::string(TOKENIZER_DIR)
                               : tokenizer_dir;
  impl_->tokenizer = std::make_unique<ch2::BpeTokenizer>(
      tdir + "/encoder.json", tdir + "/vocab.bpe");

  auto cfg = gpt_sft::config_for_size(size);
  impl_->context_length = cfg.context_length;

  // .pth（torch::save 的整模型）走 torch::load；safetensors 走预训练加载器。
  // 注意 torch::load 需要非空的目标实例（反序列化按既有结构填充参数），
  // 传空 shared_ptr 会抛错——先 make_model 再 load（与 chapter11 bash_chat 同款）。
  const std::string st_suffix = ".safetensors";
  const bool is_safetensors =
      model_path.size() >= st_suffix.size() &&
      model_path.compare(model_path.size() - st_suffix.size(),
                         st_suffix.size(), st_suffix) == 0;
  if (is_safetensors) {
    impl_->model = gpt_sft::load_pretrained(cfg, model_path);
  } else {
    impl_->model = gpt_sft::make_model(cfg);
    torch::load(impl_->model, model_path);
  }
  if (!impl_->model) {
    throw std::runtime_error("模型加载失败: " + model_path);
  }
  impl_->model->to(device_);
  impl_->model->eval();
}

GenerationResult Generator::generate(const std::string& prompt,
                                     int64_t max_new_tokens,
                                     const std::vector<std::string>& stop_on) {
  GenerationResult res;
  const auto t0 = std::chrono::steady_clock::now();

  auto encoded =
      ch5::text_to_token_ids(prompt, *impl_->tokenizer).to(device_);
  if (encoded.dim() == 1) encoded = encoded.unsqueeze(0);

  torch::Tensor idx = encoded;
  const int64_t ctx = impl_->context_length;
  const int64_t eos_id = 50256;

  torch::NoGradGuard no_grad;
  impl_->model->eval();

  std::vector<int> generated;

  for (int64_t step = 0; step < max_new_tokens; ++step) {
    // 超过上下文就截掉最前面的一段（GPT-2 的绝对位置编码上限）
    torch::Tensor idx_cond =
        idx.size(1) <= ctx ? idx : idx.slice(/*dim=*/1, idx.size(1) - ctx, idx.size(1));

    auto logits = impl_->model->forward(idx_cond);       // [1, T, V]
    auto last = logits.slice(/*dim=*/1, -1, logits.size(1));  // [1, 1, V]
    auto probas = torch::softmax(last, /*dim=*/-1);
    auto next_id = probas.argmax(/*dim=*/-1);            // [1, 1]

    const int64_t tid = next_id.item<int64_t>();
    if (tid == eos_id) break;

    idx = torch::cat({idx, next_id}, /*dim=*/1);
    generated.push_back(static_cast<int>(tid));

    // ---- stop 串检查：只看尾部新增内容 ----
    // 每步都把已生成部分解码出来做后缀匹配。生成长度通常几十到上百词元，
    // 这点开销可以接受；换取的是"命中即停"，避免续出多余内容干扰解析。
    std::string text = impl_->tokenizer->decode(generated);
    bool stopped = false;
    for (const auto& s : stop_on) {
      if (s.empty()) continue;
      if (text.size() >= s.size() &&
          text.compare(text.size() - s.size(), s.size(), s) == 0) {
        res.stopped_on = s;
        stopped = true;
        break;
      }
    }
    if (stopped) break;
  }

  res.text = impl_->tokenizer->decode(generated);
  res.n_tokens = static_cast<int64_t>(generated.size());

  const auto t1 = std::chrono::steady_clock::now();
  res.seconds = std::chrono::duration<double>(t1 - t0).count();
  return res;
}

}  // namespace toolcall
