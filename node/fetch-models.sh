#!/bin/sh
# 語音模型初始化：下載 VAD 與 Smart Turn 的 ONNX 模型。
#
# 把節點要讀的兩個 ONNX 模型放進 /models（預設，可用 MODELS_DIR 改）：
#   - Silero VAD v5.1.2（語音活動偵測）
#   - Smart Turn v3.2（輪次結束偵測）
# 網址固定在不會變的版本（Silero 是 git tag；Smart Turn 是 Hugging Face 的 commit），而且一律用 SHA256 驗證：
# 已存在且雜湊相符就略過；下載後雜湊不符就丟棄、以非零結束，讓節點不會啟動。
# 換模型版本時，網址與 SHA256 一起改。
set -eu

DIR="${MODELS_DIR:-/models}"

SILERO_URL="https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx"
SILERO_SHA="2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"
TURN_URL="https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx"
TURN_SHA="2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"

fetch() {
  name="$1"
  url="$2"
  sha="$3"
  if [ -f "$DIR/$name" ] && echo "$sha  $DIR/$name" | sha256sum -c - >/dev/null 2>&1; then
    echo "$name: 已存在且 SHA256 相符，略過"
    return 0
  fi
  echo "$name: 下載"
  rm -f "$DIR/$name.part"
  curl -fsSL --retry 3 --retry-delay 3 --connect-timeout 15 --max-time 300 -o "$DIR/$name.part" "$url"
  if ! echo "$sha  $DIR/$name.part" | sha256sum -c -; then
    rm -f "$DIR/$name.part"
    echo "$name: SHA256 不符，已丟棄（上游檔案變了？不要硬用）" >&2
    return 1
  fi
  chmod 0644 "$DIR/$name.part"
  # 先下載到 .part 再改名：節點不會讀到寫到一半的檔案
  mv "$DIR/$name.part" "$DIR/$name"
  echo "$name: 完成"
}

fetch silero_vad.onnx "$SILERO_URL" "$SILERO_SHA"
fetch smart-turn-v3.2-cpu.onnx "$TURN_URL" "$TURN_SHA"
echo "語音模型就緒：$DIR"
