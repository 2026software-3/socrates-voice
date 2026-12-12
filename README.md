# socrates-voice

[socrates-chat](https://github.com/2026software-3/socrates-chat)（蘇格拉底式對話學習系統）的即時語音。獨立於本體開發、測試與部署；節點經內網（tailnet）以位址加入本體，改語音不影響本體運作。

> 狀態：拆分進行中，規格見本體 repo 的 [S-21](https://github.com/2026software-3/socrates-chat/blob/main/docs/specs/S-21-voice-node-split.md)。目前這個 repo 只有 ASR／TTS 服務；VAD、Smart Turn 與語音場次節點（`node/`）依 S-21 第 7 節的步驟接著搬入。

## 內容

| 路徑 | 說明 |
| --- | --- |
| `services/tts/` | Kokoro-82M 三語（zh-TW、en、es）TTS，OpenAI 相容 `POST /v1/audio/speech`；CUDA／CPU 與 Intel XPU 兩種映像 |
| `services/asr/` | faster-whisper ASR，OpenAI 相容 `POST /v1/audio/transcriptions`；中文輸出臺灣繁體 |
| `bench/voice-benchmark/` | TTS 評估腳本與結果 |
| `docs/` | 語音規格與實測紀錄；節點線上格式見 [`docs/protocol.md`](docs/protocol.md) |

## 啟動 ASR／TTS 服務

```bash
BIND_ADDR=<本機 tailnet IP> docker compose up -d --build   # 預設只綁 127.0.0.1
docker compose -f docker-compose.yml -f docker-compose.asr-gpu.yml up -d --build   # ASR 用 NVIDIA GPU
```

兩個服務**沒有驗證**：只綁內網位址（tailnet），不要綁 `0.0.0.0` 或對外開放。學生語音會以 HTTP 明文送到這裡，網路邊界由部署方負責。

在本體的管理頁 `admin/services` 登錄：TTS 網址 `http://<位址>:8100/v1`，ASR 網址 `http://<位址>:8101/v1`。

## 開發

```bash
uvx ruff check && uvx ruff format --check
cd services/tts && uv run --no-project --with fastapi --with httpx --with numpy --with pydantic \
  --with uvicorn --with opencc-python-reimplemented python -m unittest -v test_kokoro_server
cd services/asr && uv run --no-project --with opencc-python-reimplemented python -m unittest -v \
  test_whisper_text test_whisper_echo
```

測試資料只使用合成語音，不使用真實學生資料；日誌不記辨識文字、合成文字與音訊。

## 授權

MIT，見 [LICENSE](LICENSE)。第三方模型與套件的授權見各自來源。
