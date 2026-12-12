//! 節點自己的指標（`GET /metrics`，Prometheus 文字格式）。標籤只有階段與原因，不含任何使用者資訊或文字。

use std::{
    fmt::Write,
    sync::atomic::{AtomicU64, Ordering},
};

/// 語音漏斗的階段：每句話走到哪一關。
pub mod stage {
    pub const SPEECH_DETECTED: usize = 0;
    pub const TOO_SHORT: usize = 1;
    pub const ASR_REQUESTED: usize = 2;
    pub const EMPTY_TRANSCRIPT: usize = 3;
    pub const TRANSCRIBED: usize = 4;
}
const STAGES: [&str; 5] = [
    "speech_detected",
    "too_short",
    "asr_requested",
    "empty_transcript",
    "transcribed",
];

pub mod failure {
    pub const VAD: usize = 0;
    pub const ASR: usize = 1;
    pub const TTS: usize = 2;
}
const FAILURES: [&str; 3] = ["vad_failed", "asr_failed", "tts_failed"];

#[derive(Default)]
pub struct Metrics {
    stages: [AtomicU64; 5],
    failures: [AtomicU64; 3],
}

impl Metrics {
    pub fn stage(&self, stage: usize) {
        self.stages[stage].fetch_add(1, Ordering::Relaxed);
    }

    pub fn failure(&self, reason: usize) {
        self.failures[reason].fetch_add(1, Ordering::Relaxed);
    }

    pub fn stage_count(&self, stage: usize) -> u64 {
        self.stages[stage].load(Ordering::Relaxed)
    }

    pub fn render(&self, sessions: usize) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# TYPE socrates_voice_node_funnel_total counter");
        for (name, n) in STAGES.iter().zip(&self.stages) {
            let _ = writeln!(
                out,
                "socrates_voice_node_funnel_total{{stage=\"{name}\"}} {}",
                n.load(Ordering::Relaxed)
            );
        }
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
