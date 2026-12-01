// chapters/chapter12_toolcalling/chat/cli_args.h
// ---------------------------------------------------------------------------
// 命令行参数的公共部分：模型路径 / 规模 / 设备 / 词表目录。
//
// header-only，因为 tool_eval、tool_chat、tool_dispatch 三个二进制都要解析
// 同一组模型相关 flag，而它们各自还有专属参数。抽出来保证三处行为一致
// （尤其是 --size 与权重必须匹配这条约束，见下）。
// ---------------------------------------------------------------------------
#pragma once

#include <string>

#include <torch/torch.h>

namespace toolcall {

// 模型相关选项。--size 决定 GPT-2 的结构，必须与 --model 权重的结构一致，
// small(768/12/12) 与 medium(1024/16/24) 的 .pth 不能混用。
struct ModelOptions {
  std::string model;                    // .pth 权重路径
  std::string size = "medium";          // small / medium / large / xl
  bool use_cuda = true;                 // --no-cuda 置 false
  std::string tokenizer_dir;            // BPE 词表目录（encoder.json + vocab.bpe）
};

// 设备选择：优先 CUDA，--no-cuda 或未编译时回落 CPU。
inline torch::Device default_device(bool use_cuda) {
  if (use_cuda && torch::cuda::is_available()) {
    return torch::Device(torch::kCUDA, 0);
  }
  return torch::Device(torch::kCPU);
}

// 解析一个模型相关 flag。识别则返回 true（并可能消费掉下一个 argv），
// 否则返回 false 交给调用方继续匹配自己的专属参数。
//
// 支持：--model <path> / --size <name> / --no-cuda / --tokenizer-dir <dir>
inline bool handle_model_flag(int argc, char* argv[], int& i, ModelOptions& mo) {
  const std::string a = argv[i];
  auto next = [&](const char* name) -> std::string {
    if (i + 1 >= argc) {
      throw std::runtime_error(std::string("缺少参数: ") + name);
    }
    return argv[++i];
  };

  if (a == "--model") { mo.model = next("--model"); return true; }
  if (a == "--size") { mo.size = next("--size"); return true; }
  if (a == "--no-cuda") { mo.use_cuda = false; return true; }
  if (a == "--tokenizer-dir") { mo.tokenizer_dir = next("--tokenizer-dir"); return true; }
  return false;
}

}  // namespace toolcall
