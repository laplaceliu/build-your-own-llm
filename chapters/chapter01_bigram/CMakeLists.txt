# chapters/chapter01_bigram/CMakeLists.txt
# ---------------------------------------------------------------------------
# 第 1 章配套实验：bigram「下一词预测」概率表（教程附件迁移而来）。
#
# 本章同样可脱离顶层工程独立构建：
#   cmake -S chapters/chapter01_bigram \
#         -B chapters/chapter01_bigram/build \
#         -DCMAKE_PREFIX_PATH=/opt/libtorch
#   cmake --build chapters/chapter01_bigram/build -j
# ---------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.18)
project(chapter01_bigram LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Torch REQUIRED)

add_executable(bigram_predictor_demo
    src/bigram_predictor.cpp
    src/bigram_predictor_main.cpp)

target_include_directories(bigram_predictor_demo PRIVATE include)

# 不同 libtorch 发行版提供的导入 target 名称不同（Torch::Torch 或 torch）；
# 用变量统一引用，最稳妥。
if(TARGET Torch::Torch)
    set(_TORCH_TARGET Torch::Torch)
else()
    set(_TORCH_TARGET torch)
endif()

target_link_libraries(bigram_predictor_demo PRIVATE ${_TORCH_TARGET})
target_compile_features(bigram_predictor_demo PRIVATE cxx_std_17)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
