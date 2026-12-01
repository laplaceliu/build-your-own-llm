# chapter12_toolcalling/serve/CMakeLists.txt
# OpenAI 兼容的 HTTP 推理服务：tool_serve
#
# 与 chapter10_serving/serve/src/sft_serve.cpp 共用同一份 HTTP 框架
# （通过 include 复用 chapter10_serving/serve/src/http_util.h，无运行时依赖）。
#
# 与 tool_dispatch（CLI 多轮 dispatcher）的差别：
#   * tool_dispatch: 进程内执行 mock 工具，一次性出最终答案
#   * tool_serve:    OpenAI 协议下不执行工具，把 tool_calls 直接回吐给 agent
#                    （由 CodeBuddy / MCP / 其他 agent 自行执行后回喂）
#                    单轮推理，多轮由 agent 维护 messages 历史（无状态服务端）
add_executable(tool_serve src/tool_serve.cpp)
target_link_libraries(tool_serve PRIVATE toolcall_core)
target_compile_options(tool_serve PRIVATE ${TORCH_CXX_FLAGS})
target_include_directories(tool_serve PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../chat
  ${CMAKE_CURRENT_SOURCE_DIR}/../../chapter10_serving/serve/src)
target_compile_definitions(tool_serve PRIVATE
  DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../data"
  TOKENIZER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../chapter02_text_data/data")