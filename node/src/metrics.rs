//! 節點自己的指標（`GET /metrics`，Prometheus 文字格式）：場次數與失敗原因。
//! 語音漏斗不在這裡計算，由本體依節點事件彙總（S-21 第 9 節的決定）。標籤只有原因，不含任何使用者資訊或文字。

use std::{
    fmt::Write,
    sync::atomic::{AtomicU64, Ordering},
};

pub mod failure {
    pub const VAD: usize = 0;
    pub const ASR: usize = 1;
    pub const TTS: usize = 2;
}
const FAILURES: [&str; 3] = ["vad_failed", "asr_failed", "tts_failed"];

#[derive(Default)]
pub struct Metrics {
    failures: [AtomicU64; 3],
}

impl Metrics {
    pub fn failure(&self, reason: usize) {
        self.failures[reason].fetch_add(1, Ordering::Relaxed);
    }

    pub fn render(&self, sessions: usize) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# TYPE socrates_voice_node_failures_total counter");
        for (name, n) in FAILURES.iter().zip(&self.failures) {
            let _ = writeln!(
                out,
                "socrates_voice_node_failures_total{{reason=\"{name}\"}} {}",
                n.load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(out, "# TYPE socrates_voice_node_sessions gauge");
        let _ = writeln!(out, "socrates_voice_node_sessions {sessions}");
        out
    }
}
