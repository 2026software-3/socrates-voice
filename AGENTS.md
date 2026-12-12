# AGENTS.md

給在本 repo 工作的 AI coding agent 的指引。

- 這是 [socrates-chat](https://github.com/2026software-3/socrates-chat) 的即時語音，拆分規格在本體 repo 的 S-21；線上格式正本是 `docs/protocol.md`。**改協定先改文件與符合性測試，再改實作**；新增事件不升版，改變既有事件意義才升。
- 節點不得知道 `user_id`、`conversation_id` 或任何對話內容的來源，也不得回呼本體；需要的資訊一律由協定帶入。
- 日誌不得記錄辨識文字、合成文字、音訊或任何可識別學生的資料。測試只用合成語音。
- ASR／TTS 服務沒有驗證，只能綁內網位址；不要在 compose 或文件裡寫入真實的 tailnet 位址、主機名稱或密鑰。
- Python 用 `uv`（不要 `pip`／`venv`）；`uvx ruff check` 與 `uvx ruff format --check` 要通過。
- 不引入未討論過的新主要依賴；未定案的事項停下來問，不要把假設寫成規格。
- 分支 `<type>/<slug>`，commit 遵守 Conventional Commits；不要 push 到 `main`。
