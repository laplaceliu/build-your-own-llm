#!/usr/bin/env bash
# chapter12_toolcalling/scripts/run.sh
# 一站式：下载 + 转换 + 训练 + smoke + chat(dispatch) + eval
#
# 全部逻辑（推理 / 多轮调度 / 数据转换 / 评测）都是 C++ 二进制；
# 这里只负责下载与参数拼装。
#
# 用法:
#   ./scripts/run.sh download              # 下载 Hermes 原始 (~58 MB)
#   ./scripts/run.sh download-weights      # 下载 gpt2-medium (~1.4 GiB)
#   ./scripts/run.sh convert               # Hermes → Alpaca JSON
#   ./scripts/run.sh train                 # SFT 训练（参数透传给 chapter10_serving/scripts/run.sh）
#   ./scripts/run.sh build                 # 编译全部 C++ 二进制
#   ./scripts/run.sh chat --query "..."    # 多轮 Function Calling dispatcher
#   ./scripts/run.sh smoke                 # 用 smoke 数据快速验证推理链路
#   ./scripts/run.sh eval --out logs/eval.json
set -euo pipefail
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SELF_DIR}/.." && pwd)"

cmd="${1:-help}"; shift || true

need_binary() {
  local b="${ROOT}/build/$1"
  if [[ ! -x "${b}" ]]; then
    echo "[错误] 缺少 ${b}；先跑: ./scripts/run.sh build" >&2
    exit 1
  fi
}

case "${cmd}" in
  help|-h)
    cat <<EOF
用法:
  ${0} download          # 下载 Hermes 原始数据 (~58 MB)
  ${0} download-weights  # 下载 gpt2-medium 权重 (~1.4 GiB, 默认 hf-mirror)
  ${0} convert           # Hermes → Alpaca JSON（tool_convert）
  ${0} merge             # 合并 data/raw/*.json 为 all-merged.json（tool_merge）
  ${0} train             # SFT 训练（参数透传给 chapter10_serving/scripts/run.sh）
  ${0} build             # cmake 构建全部 C++ 目标
  ${0} chat --query ...  # 多轮 Function Calling dispatcher（tool_dispatch）
  ${0} smoke             # 用 smoke 数据快速验证推理链路（tool_eval）
  ${0} eval [args]       # 4 维评分评测（tool_eval）
EOF
    exit 0
    ;;
  download)
    bash "${SELF_DIR}/download-data.sh"
    ;;
  download-weights)
    bash "${SELF_DIR}/download-weights.sh"
    ;;
  convert)
    need_binary tool_convert
    exec "${ROOT}/build/tool_convert" \
        --in "${ROOT}/data/raw/all-merged.json" \
        --out "${ROOT}/data/toolcall-data.json" "$@"
    ;;
  merge)
    need_binary tool_merge
    exec "${ROOT}/build/tool_merge" --dir "${ROOT}/data/raw" \
        --out "${ROOT}/data/raw/all-merged.json"
    ;;
  train)
    cd "${ROOT}/../chapter10_serving"
    if [[ ! -x ./scripts/run.sh ]]; then
      echo "[错误] 找不到 chapter10_serving/scripts/run.sh"; exit 1
    fi
    exec ./scripts/run.sh train "$@"
    ;;
  build)
    cd "${ROOT}"
    if [[ ! -f CMakeLists.txt ]]; then
      echo "[错误] 缺 CMakeLists.txt"; exit 1
    fi
    if [[ ! -d build ]]; then
      cmake -B build -DCMAKE_BUILD_TYPE=Release
    fi
    cmake --build build -j
    echo "[完成] 构建产物: build/tool_chat build/tool_dispatch build/tool_eval build/tool_convert build/tool_merge"
    ;;
  chat)
    need_binary tool_dispatch
    DEFAULT_MODEL="${ROOT}/data/toolcall-sft-medium.pth"
    [[ "$*" != *"--model"* ]] && set -- --model "${DEFAULT_MODEL}" "$@"
    [[ "$*" != *"--size"*  ]] && set -- --size medium "$@"
    exec "${ROOT}/build/tool_dispatch" "$@"
    ;;
  smoke|eval)
    need_binary tool_eval
    DATA="${ROOT}/data/smoke/toolcall-smoke.json"
    if [[ "${cmd}" == "eval" ]]; then
      if [[ "$*" != *"--data"* ]]; then
        DATA="${ROOT}/data/toolcall-data.json"
      fi
    fi
    if [[ ! -s "${DATA}" ]]; then
      echo "[错误] 缺少 ${DATA}"; exit 1
    fi
    # 优先用训练好的 .pth；没有则回落到未训练的 medium.safetensors（期望输出接近乱码）
    MODEL="${ROOT}/data/toolcall-sft-medium.pth"
    if [[ ! -s "${MODEL}" ]]; then
      MODEL="${ROOT}/../chapter07_instruction_tuning/data/gpt2-medium.safetensors"
      if [[ -s "${MODEL}" ]]; then
        echo "[注意] 未训练权重，使用 medium.safetensors（预期输出接近乱码即 OK）"
      fi
    fi
    ARGS=(--data "${DATA}" --model "${MODEL}" --size medium)
    # 与 dispatcher 部署形态一致：命中协议边界即停，幻觉续写不进评分
    ARGS+=(--stop-on "</tool_call>" --stop-on "<|im_end|>")
    [[ "$*" != *"--no-cuda"* && "${MODEL}" != *"toolcall-sft"* ]] && ARGS+=(--no-cuda)
    [[ "${cmd}" == "smoke" ]] && [[ "$*" != *"--max-new"* ]] && ARGS+=(--max-new 96)
    exec "${ROOT}/build/tool_eval" "${ARGS[@]}" "$@"
    ;;
  *)
    echo "[错误] 未知命令: ${cmd}"; exit 1;;
esac
