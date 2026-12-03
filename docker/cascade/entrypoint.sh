#!/bin/sh
set -eu

case "${1:-tts}" in
  tts)
    exec python3 /app/kokoro_server.py
    ;;
  *)
    echo "用法：entrypoint.sh [tts]" >&2
    exit 2
    ;;
esac
