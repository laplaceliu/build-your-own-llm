# chapter12_toolcalling/CMakeLists.txt
#
# 模块：Function Calling / Tool Use SFT（仿 Hermes XML 风格）
#
# 全部用 C++ / libtorch 实现（本仓库的原始意图）：
#   * 共享 chapter10_serving/core 的 BPE tokenizer + safetensors loader + GPTModel
#   * chat/chat_template.{h,cpp}  训练/推理唯一的提示词模板源（原 Python chat_template.py）
#   * chat/generator.{h,cpp}      贪心解码 + stop 串（模型只加载一次）
#   * chat/tools.{h,cpp}          工具注册表 + 内置 get_stock_price / get_movie_details
#                                 （定义逐字节取自语料家族原文）
#   * chat/dispatcher.{h,cpp}     多轮循环（原 Python dispatch.py）
#
# 二进制：
#   tool_chat       单轮 worker（prompt in → text out）
#   tool_dispatch   多轮 Function Calling dispatcher（进程内循环，无子进程/临时文件）
#   tool_eval       4 维评分评测
#   tool_convert    Hermes 多轮 → Alpaca 单条
#   tool_merge      合并 data/raw/*.json
cmake_minimum_required(VERSION 3.18)
project(gpt_toolcall CXX)

if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 8.0)
  message(FATAL_ERROR "需要支持 C++17 的编译器（建议 GCC 11）")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- LibTorch（与 chapter10_serving / chapter11_nl2bash 相同定位规则）----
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

# ---- nlohmann/json（提示词模板与数据转换都依赖）----
find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
  include(FetchContent)
  FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3)
  FetchContent_MakeAvailable(nlohmann_json)
endif()

# ---- 共享的 SFT 核心 ----
set(GPT_SFT_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../chapter10_serving/core")
add_library(tool_sft_core STATIC
  ${GPT_SFT_CORE_DIR}/bpe_tokenizer.cpp
  ${GPT_SFT_CORE_DIR}/safetensors.cpp
  ${GPT_SFT_CORE_DIR}/gpt_sft_core.cpp
)
target_include_directories(tool_sft_core PUBLIC ${GPT_SFT_CORE_DIR})
target_compile_options(tool_sft_core PUBLIC ${TORCH_CXX_FLAGS})
target_link_libraries(tool_sft_core PUBLIC ${TORCH_LIBRARIES})
if(nlohmann_json_FOUND AND TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(tool_sft_core PUBLIC nlohmann_json::nlohmann_json)
endif()

# ---- 提示词模板（纯 C++ + JSON，不依赖 libtorch：数据转换工具也用它）----
add_library(toolcall_text_core STATIC chat/chat_template.cpp)
target_include_directories(toolcall_text_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/chat)
if(nlohmann_json_FOUND AND TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(toolcall_text_core PUBLIC nlohmann_json::nlohmann_json)
endif()

# ---- 推理 + 工具 + 多轮调度（依赖 libtorch）----
# ---- 默认路径 ----
# 本工程位于 chapters/ 下，与其他 13 章平级，因此第 2 章词表是 ../chapter02_text_data/data
set(GPT_TOOLCALL_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/data"
    CACHE PATH "默认数据/模型目录")
set(GPT_TOOLCALL_TOKENIZER_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../chapter02_text_data/data"
    CACHE PATH "BPE tokenizer 目录")

add_library(toolcall_core STATIC
  chat/generator.cpp
  chat/tools.cpp
  chat/dispatcher.cpp
)
target_link_libraries(toolcall_core PUBLIC tool_sft_core toolcall_text_core)
# generator.cpp 编译进本静态库，需要词表默认路径的宏（PUBLIC 让链接方也可用）
target_compile_definitions(toolcall_core PUBLIC
  TOKENIZER_DIR="${GPT_TOOLCALL_TOKENIZER_DIR}")

# 需要模型/词表的二进制统一加这两个宏
function(toolcall_model_target name)
  target_link_libraries(${name} PRIVATE toolcall_core)
  target_compile_definitions(${name} PRIVATE
    DATA_DIR="${GPT_TOOLCALL_DATA_DIR}"
    TOKENIZER_DIR="${GPT_TOOLCALL_TOKENIZER_DIR}")
endfunction()

add_executable(tool_chat chat/src/tool_chat.cpp)
toolcall_model_target(tool_chat)

add_executable(tool_dispatch chat/src/tool_dispatch.cpp)
toolcall_model_target(tool_dispatch)

add_executable(tool_eval eval/src/tool_eval.cpp)
toolcall_model_target(tool_eval)

# 数据工具：只需要 JSON，不用 libtorch
add_executable(tool_convert tools/src/tool_convert.cpp)
target_link_libraries(tool_convert PRIVATE toolcall_text_core)

add_executable(tool_merge tools/src/tool_merge.cpp)
target_link_libraries(tool_merge PRIVATE toolcall_text_core)

# ---- OpenAI 兼容 HTTP 服务（tool_serve）----
add_subdirectory(serve)

# ---- 训练说明 ----
# 训练复用 chapter10_serving/train/sft_train（与 chapter11_nl2bash 同套路）：
#   cd chapter10_serving && ./scripts/build.sh build_train
#   ./chapter10_serving/scripts/run.sh train \
#       --data ../chapter12_toolcalling/data/toolcall-data.json \
#       --out_dir ../chapter12_toolcalling/data --out_name toolcall-sft-medium.pth \
#       --size medium --epochs 3
#
# 数据格式: Alpaca JSON 数组 [{instruction, input, output}]，其中
#   instruction = chat/chat_template.h 渲染出的完整 prompt
#   output      = 模型该生成的内容（<tool_call> 块 或 自然语言）

message(STATUS "=== chapter12_toolcalling build targets ===")
message(STATUS "    tool_chat / tool_dispatch / tool_eval / tool_convert / tool_merge")
message(STATUS "    构建: cmake --build build -j")
