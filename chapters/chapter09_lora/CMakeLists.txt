# chapters/chapter09_lora/CMakeLists.txt
# ---------------------------------------------------------------------------
# 第 9 章：LoRA 参数高效微调
#
# 依赖：ch2 (tokenizer) + ch3 (attention 参考) + ch4 (GPT / LayerNorm / GELU)
#
# 构建：
#   cmake -S chapters/chapter09_lora \
#         -B chapters/chapter09_lora/build \
#         -DCMAKE_CXX_COMPILER=/usr/bin/g++-11
#   cmake --build chapters/chapter09_lora/build -j
# 运行：
#   ./chapters/chapter09_lora/build/chapter09_lora              # CPU
#   ./chapters/chapter09_lora/build/chapter09_lora --cuda       # GPU
# ---------------------------------------------------------------------------

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/../../cmake")
include(libtorch)

add_libtorch_executable(chapter09_lora
  src/main.cpp
  ../chapter02_text_data/src/bpe_tokenizer.cpp
)
target_include_directories(chapter09_lora PRIVATE
  include
  ../chapter02_text_data/include
  ../chapter03_attention/include
  ../chapter04_gpt/include
)
target_compile_definitions(chapter09_lora PRIVATE
  DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../chapter02_text_data/data")
