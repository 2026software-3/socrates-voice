//! socrates-voice 語音節點：偵測開口、辨識、斷句、合成與打斷的語音面。
//! 線上格式見 `docs/protocol.md`。節點不知道使用者與對話，音訊與文字只在記憶體，日誌不記內容。

#![warn(clippy::print_stdout, clippy::print_stderr, clippy::unwrap_used)]

pub mod backend;
pub mod config;
pub mod heard;
pub mod metrics;
pub mod protocol;
pub mod sentence;
pub mod server;
pub mod session;
pub mod vad;
