//! 線上格式（協定版本 1，見 `docs/protocol.md`）。

use serde_json::{Value, json};

/// 本節點支援的協定版本，由 `/health` 公布。
pub const PROTOCOL_VERSIONS: [u32; 1] = [1];

/// 一個訊框：與傳輸無關（WebSocket 在 `server` 轉換）。
#[derive(Debug, Clone, PartialEq)]
pub enum Frame {
    Text(String),
    Binary(Vec<u8>),
}

impl Frame {
    pub fn json(value: &Value) -> Self {
        Self::Text(value.to_string())
    }

    /// 回覆音訊：前 4 位元組為大端 `reply_id`，其後是 PCM16 小端 24 kHz 單聲道。
    pub fn reply_audio(reply_id: u32, pcm: &[u8]) -> Self {
        let mut bytes = Vec::with_capacity(4 + pcm.len());
        bytes.extend_from_slice(&reply_id.to_be_bytes());
        bytes.extend_from_slice(pcm);
        Self::Binary(bytes)
    }
}

/// 把本體送來的文字訊框解析成事件；不是 JSON 或沒有 `type` 時回 `None`（忽略）。
pub fn parse_event(text: &str) -> Option<Value> {
    let value: Value = serde_json::from_str(text).ok()?;
    value.get("type")?.as_str()?;
    Some(value)
}

pub fn event_type(event: &Value) -> &str {
    event["type"].as_str().unwrap_or_default()
}

pub fn session_ready() -> Frame {
    Frame::json(&json!({"type": "session.ready", "v": 1}))
}

pub fn error(code: &str, recoverable: bool) -> Frame {
    Frame::json(&json!({"type": "error", "code": code, "recoverable": recoverable}))
}
