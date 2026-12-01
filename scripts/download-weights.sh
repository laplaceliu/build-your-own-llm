#!/usr/bin/env bash
# scripts/download-weights.sh
# 下载各章所需的预训练大模型权重（数百 MB，.gitignore 已排除）
#
#   gpt2  small   (548 MB)  -> 第 2/5/6 章（分词器词表后的权重加载、分类微调）
#   gpt2  medium  (1.52 GB) -> 第 7 章指令微调 / 第 10-13 章
#
# 源优先级（可用 WEIGHT_SOURCE 环境变量覆盖）：
#   1. modelscope  魔搭：国内 CDN，实测 5.4 MB/s（默认）
#   2. hf-mirror   HF 镜像
#   3. huggingface 官方
#   4. huggingface 官方（走本机代理）
#
# 三个工程性保障：
#   * 断点续传：curl -C -，网络中断后重跑脚本可续传，不必从头再来
#   * 完整性校验：safetensors 头部声明了数据区大小，下载后比对实际字节数。
#     这一步不可省——截断的权重会让加载器读到文件末尾之外，表现为 SIGSEGV
#     而不是"文件损坏"，排查成本极高。
#   * 校验失败自动重下：残缺文件直接删掉重来，避免留下"看起来存在"的坏文件
#
# 用法: ./scripts/download-weights.sh [small|medium|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

WHAT="${1:-all}"
CH2="${PROJECT_ROOT}/data"
CH7="${PROJECT_ROOT}/data"
WEIGHT_SOURCE="${WEIGHT_SOURCE:-modelscope}"

echo "=== 下载 GPT-2 预训练权重（源: ${WEIGHT_SOURCE}）==="

# ---------------------------------------------------------------------------
# 完整性校验：比对 safetensors 头部声明的字节数与文件实际大小
# 返回 0 表示完整，1 表示残缺（需要重下）
# ---------------------------------------------------------------------------
verify_safetensors() {
  local f="$1"
  [ -f "${f}" ] || return 1
  python3 - "${f}" <<'PY'
import json, os, struct, sys

p = sys.argv[1]
try:
    with open(p, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]
        if n == 0 or n > 100 * 1024 * 1024:   # 头部异常大 → 不像 safetensors
            sys.exit(1)
        hdr = json.loads(fh.read(n))
except Exception as e:                        # 头部读不出/解析不了 → 视为残缺
    print(f"  无法解析 safetensors 头部: {e}")
    sys.exit(1)

end = 0
for k, v in hdr.items():
    if k == '__metadata__':
        continue
    end = max(end, v['data_offsets'][1])

declared = 8 + n + end
actual = os.path.getsize(p)
if actual < declared:
    print(f"  残缺: 声明 {declared} 字节, 实际 {actual} 字节, 缺 {declared - actual} 字节")
    sys.exit(1)
sys.exit(0)
PY
}

# ---------------------------------------------------------------------------
# 依次尝试各源下载。已存在且校验通过则跳过。
# 参数: $1=输出路径 $2=描述 $3=预估大小 $4=modelscope 模型 ID $5=HF 仓库名
# ---------------------------------------------------------------------------
dl() {
  local out="$1" desc="$2" approx="$3" ms_model="$4" hf_repo="$5"
  local hf_path="${hf_repo}/resolve/main/model.safetensors"

  if [ -f "${out}" ] && verify_safetensors "${out}"; then
    echo "  [跳过] ${desc} 已存在且完整: ${out}"
    return 0
  fi
  if [ -f "${out}" ]; then
    echo "  [重下] ${desc} 已存在但不完整，删除后重新下载"
    rm -f "${out}"
  fi

  echo "  [下载] ${desc}（约 ${approx}）"
  mkdir -p "$(dirname "${out}")"

  # ---- 源 1: ModelScope（国内 CDN，最快）----
  if [ "${WEIGHT_SOURCE}" = "modelscope" ] || [ "${WEIGHT_SOURCE}" = "auto" ]; then
    local api="https://www.modelscope.cn/api/v1/models/${ms_model}/repo?Revision=master&FilePath=model.safetensors"
    # API 返回一段 HTML 跳转页，真正的直链带 auth_key 签名（含 &amp; 需解码）
    local cdn
    cdn=$(curl -s --connect-timeout 15 "${api}" 2>/dev/null \
          | grep -o 'https://cdn-lfs[^"]*' | head -1 | sed 's/&amp;/\&/g' || true)
    if [ -n "${cdn}" ]; then
      if curl -fsSL --connect-timeout 30 -C - -o "${out}" "${cdn}" 2>/dev/null; then
        if verify_safetensors "${out}"; then
          echo "  [完成] modelscope"
          return 0
        fi
      fi
    fi
    echo "  [回退] modelscope 不可用，尝试 hf-mirror"
  fi

  # ---- 源 2/3/4: hf-mirror → huggingface → huggingface(代理) ----
  local urls=("https://hf-mirror.com/${hf_path}" "https://huggingface.co/${hf_path}")
  local names=("hf-mirror" "huggingface.co")
  if [ "${WEIGHT_SOURCE}" != "huggingface" ] && [ "${WEIGHT_SOURCE}" != "hf-mirror" ]; then
    urls+=("https://huggingface.co/${hf_path}")
    names+=("huggingface.co (代理)")
  fi

  local i
  for i in "${!urls[@]}"; do
    local extra=()
    if [ "${names[$i]}" = "huggingface.co (代理)" ]; then
      extra=(-x http://localhost:8888)
    fi
    if curl -fsSL --connect-timeout 30 -C - "${extra[@]}" -o "${out}" "${urls[$i]}" 2>/dev/null; then
      if verify_safetensors "${out}"; then
        echo "  [完成] ${names[$i]}"
        return 0
      fi
    fi
  done

  echo "  [失败] ${desc}"
  rm -f "${out}"
  return 1
}

case "${WHAT}" in
  small|gpt2)
    dl "${CH2}/gpt2-model.hf.safetensors" "GPT-2 small (第 2/5/6 章)" "548 MB" \
       "AI-ModelScope/gpt2" "gpt2"
    ;;
  medium|gpt2-medium)
    dl "${CH7}/gpt2-medium.safetensors" "GPT-2 medium (第 7 章)" "1.52 GB" \
       "AI-ModelScope/gpt2-medium" "gpt2-medium"
    ;;
  all|"")
    dl "${CH2}/gpt2-model.hf.safetensors" "GPT-2 small (第 2/5/6 章)" "548 MB" \
       "AI-ModelScope/gpt2" "gpt2"
    dl "${CH7}/gpt2-medium.safetensors" "GPT-2 medium (第 7 章)" "1.52 GB" \
       "AI-ModelScope/gpt2-medium" "gpt2-medium"
    ;;
  *)
    echo "用法: $0 [small|medium|all]"; exit 1 ;;
esac

echo ""
echo "=== 权重就绪 ==="
