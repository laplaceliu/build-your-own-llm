# chapter13_reasoning/CMakeLists.txt
# 推理模型独立项目：GPT-2 + CoT/SFT/GRPO
#
# 训练：chapter13_reasoning/train/{sft_train, rl_train}      （输出 .pth）
# 推理：chapter13_reasoning/serve/{reasoning_chat, reasoning_serve}
# 评测：chapter13_reasoning/eval/eval_math
cmake_minimum_required(VERSION 3.16)
project(reasoning LANGUAGES CXX)

if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 7.0)
  message(FATAL_ERROR "需要支持 C++17 的编译器（建议 GCC 11）")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- LibTorch 定位（与 chapter10_serving 保持一致：TORCH_ROOT 环境变量 / /opt/libtorch） ----
set(TORCH_ROOT "" CACHE PATH "预编译 LibTorch 根目录")
if(NOT TORCH_ROOT)
  if(DEFINED ENV{TORCH_ROOT} AND NOT "$ENV{TORCH_ROOT}" STREQUAL "")
    set(TORCH_ROOT "$ENV{TORCH_ROOT}")
  else()
    set(TORCH_ROOT "/opt/libtorch")
  endif()
endif()
list(APPEND CMAKE_PREFIX_PATH "${TORCH_ROOT}")
find_package(Torch REQUIRED)
message(STATUS "LibTorch: ${TORCH_VERSION} @ ${TORCH_INSTALL_PREFIX}")

# ---- 路径常量 ----
# 仓库根：reproduce libcst relative paths inside chapter10_serving/cmake references
set(REASONING_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(CH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")              # chapters/ 自身（chapter13 与其他 12 章平级）
set(GPT_SFT_CORE_DIR "${CH_DIR}/chapter10_serving/core")  # 共享 chapter10_serving 的 core 实现
set(TOKENIZER_DIR "${CH_DIR}/chapter02_text_data/data")   # BPE tokenizer 复用第 2 章

# 源码里的 TOKENIZER_DIR_DEFAULT 是 #ifndef 兜底，这里用绝对路径覆盖它。
# 必须传绝对路径：相对路径会被按"当前工作目录"解析，换个目录运行就找不到词表。
add_compile_definitions(TOKENIZER_DIR_DEFAULT="${TOKENIZER_DIR}")

# ---- 核心静态库：复用 chapter10_serving/core + 新增 reasoning/core 的实现 ----
# 复用 chapter10_serving 的源码（chapter10_serving 不被独立构建，由 reasoning 接管）
add_library(reasoning_core STATIC
  ${GPT_SFT_CORE_DIR}/bpe_tokenizer.cpp
  ${GPT_SFT_CORE_DIR}/safetensors.cpp
  ${GPT_SFT_CORE_DIR}/gpt_sft_core.cpp
  core/reasoning_core.cpp
  core/sft_train.cpp
  core/rl_train.cpp
)
target_include_directories(reasoning_core PUBLIC
  core
  ${GPT_SFT_CORE_DIR}
  ${CH_DIR}/chapter04_gpt/include
  ${CH_DIR}/chapter05_pretraining/include
  ${CH_DIR}/chapter07_instruction_tuning/include
)
target_compile_options(reasoning_core PUBLIC ${TORCH_CXX_FLAGS})
target_link_libraries(reasoning_core PUBLIC ${TORCH_LIBRARIES})

# ---- 子模块 ----
add_subdirectory(train)
add_subdirectory(serve)
add_subdirectory(eval)
