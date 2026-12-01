# chapters/chapter08_training_loop/CMakeLists.txt
# ---------------------------------------------------------------------------
# 第 8 章：训练工程化（预热、余弦衰减与梯度裁剪）
#   8.1 训练循环的样板代码
#   8.2 学习率预热 + 余弦衰减
#   8.3 梯度裁剪
#   8.4 修改的训练函数（LibTorch 的手动学习率调度）
#
# 依赖：
#   - chapter02 (BPE tokenizer + data/)
#   - chapter04 (GPT model)
#   - chapter05 (dataloader + ch5::calc_loss_batch 等训练/评估辅助函数)
#
# 独立构建：
#   cmake -S chapters/chapter08_training_loop \
#         -B chapters/chapter08_training_loop/build \
#         -DCMAKE_CXX_COMPILER=/usr/bin/g++-11
#   cmake --build chapters/chapter08_training_loop/build -j
#
# 运行：
#   ./chapters/chapter08_training_loop/build/chapter08_training_loop           # CPU
#   ./chapters/chapter08_training_loop/build/chapter08_training_loop --cuda    # GPU
# ---------------------------------------------------------------------------

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/../../cmake")
include(libtorch)

add_libtorch_executable(chapter08_training_loop
  src/main.cpp
  ../chapter02_text_data/src/bpe_tokenizer.cpp
)
target_include_directories(chapter08_training_loop PRIVATE
  include
  ../chapter02_text_data/include
  ../chapter03_attention/include
  ../chapter04_gpt/include
  ../chapter05_pretraining/include
)
target_compile_definitions(chapter08_training_loop PRIVATE
  DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../chapter02_text_data/data")
