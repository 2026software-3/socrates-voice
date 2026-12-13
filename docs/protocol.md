# 語音節點線上格式（協定版本 1）

> **狀態：草稿（2026-12-12）。** 責任切分、遷移與待確認事項見本體 repo 的 [S-21](https://github.com/2026software-3/socrates-chat/blob/main/docs/specs/S-21-voice-node-split.md)；本檔是線上格式的正本。實作前以這份文件加符合性 fixture（`conformance/`，待補）為準。

節點不知道使用者與對話，只處理音訊與文字。連線由本體主動發起。

## 節點契約（版本 1）

| 項目 | 規格 |
| --- | --- |
| 會話端點 | `ws(s)://{host}:{port}/v1/session`，一場語音一條連線 |
| 健康端點 | 同主機同埠 `GET /health`，回 JSON：`{"protocol":[1],"ready":true,"sessions":0,"max_sessions":4}`。HTTP 2xx 且 `protocol` 含本體支援的版本才算健康 |
| 版本協商 | 本體只連 `protocol` 含自己支援版本的節點；版本不合就標為不健康（不是靜默壞掉），這是「只改語音不影響本體」的保險 |
| 驗證 | 沒有密鑰，靠 tailnet ACL 與只綁內網介面（與現行 ASR／TTS 節點相同，S-19.1 第 6 節）。是否加可選的 bearer 見本體 repo S-21 第 9 節 |
| 位址限制 | 沿用 S-19 7.1 的「只允許內網寫法」檢查 |

### 本體 → 節點

| 訊框 | 內容 |
| --- | --- |
| 文字 `session.start` | `{"type":"session.start","v":1,"language":"zh"\|"en"\|"es"}`，連上後第一個訊框 |
| 二進位 | 學生音訊：PCM16 小端、16 kHz、單聲道，原樣轉送（不再 base64） |
| 文字 `reply.start` | `{"reply_id":<u32>}`，本體配發；新一輪回覆開始 |
| 文字 `reply.text` | `{"reply_id","delta"}`，AI 回覆的文字增量 |
| 文字 `reply.end` | `{"reply_id"}`，文字已全部送完 |
| 文字 `reply.cancel` | `{"reply_id"}`，停止產生與合成 |
| 文字 `playback.position` | `{"reply_id","played_ms"}`，瀏覽器回報實際唸出的毫秒數 |
| 文字 `session.end` | 結束 |

### 節點 → 本體

| 訊框 | 內容 |
| --- | --- |
| 文字 `session.ready` | `{"v":1}`，收到 `session.start` 且模型就緒後回 |
| 文字 `speech.started` / `speech.stopped` | 偵測到開口／一段有效語音結束 |
| 文字 `utterance.transcribed` | `{"text"}`，一段辨識完成（依說話順序）；本體轉成給瀏覽器的 `…transcription.completed` |
| 文字 `utterance.discarded` | `{"reason":"empty_transcript"}` |
| 文字 `turn.ready` | `{"text"}`，節點累積的完整一輪（說完、辨識都完成）；本體收到後走 `submit_message` |
| 二進位 | 回覆音訊：前 4 位元組為大端 `reply_id`，其後 PCM16 小端、24 kHz、單聲道。本體丟棄 `reply_id` 不是目前回覆的訊框 |
| 文字 `reply.heard` | `{"reply_id","chars"}`，學生聽到的字數推算；每次 `playback.position`、`reply.cancel` 之後各回一次，`reply.failed` 之前也回一次。沒有送出任何音訊時為 0 |
| 文字 `reply.done` | `{"reply_id"}`，文字與音訊都送完 |
| 文字 `reply.failed` | `{"reply_id","code":"tts_failed"}`；前面一定先送一則 `reply.heard` |
| 文字 `error` | `{"code":"asr_failed"\|"vad_failed","recoverable":bool}`；`recoverable:false` 時節點隨後關閉連線 |

規則：
- **序號與順序**：`reply_id` 由本體配發且單調遞增；節點對已取消或過期的 `reply_id` 的音訊一律不再送。
- **前向相容**：節點與本體都必須忽略不認得的 `type` 與多餘欄位。新增事件不改版本；改變既有事件的意義才升 `v`。
- **本體端逾時**：連線建立 3 秒內沒收到 `session.ready` 視為連線失敗，走 本體 S-19 5.2 的改選一次。
- **節點端逾時**：20 秒沒收到任何訊框（含音訊）就結束場次，等同現行的存活偵測。
- 日誌（兩邊）不記 `text`、`delta` 與音訊。
