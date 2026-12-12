//! 依瀏覽器回報的播放位置，推算學生聽到一則回覆的幾個字（打斷時用）。
//!
//! 每句 TTS 完成就記下「到這句結尾的字元數與累積音訊毫秒」；播放位置落在哪兩個進度點之間，
//! 就在句內按比例推算。蘇格拉底式回覆常整則只有一句，所以不能只算到整句。

/// 句內沒有時間資訊時用的語速，取自實測的 TTS（29 字約 7.9 秒）。
const CHARS_PER_SECOND: f64 = 3.5;
/// 少於這個字數聽不出內容，算沒聽到。
const MIN_HEARD_CHARS: usize = 4;
const LATIN_CHARS_PER_SECOND: f64 = 14.0;
const MIN_LATIN_HEARD_CHARS: usize = 12;

pub struct HeardTracker {
    /// 這則回覆到每句結尾的（字元數、累積音訊毫秒）
    progress: Vec<(usize, f64)>,
    played_ms: Option<f64>,
    chars_per_second: f64,
    min_heard_chars: usize,
}

impl HeardTracker {
    /// `iso_lang` 為 `zh`、`en`、`es`。
    pub fn for_language(iso_lang: &str) -> Self {
        let (chars_per_second, min_heard_chars) = match iso_lang {
            "en" | "es" => (LATIN_CHARS_PER_SECOND, MIN_LATIN_HEARD_CHARS),
            _ => (CHARS_PER_SECOND, MIN_HEARD_CHARS),
        };
        Self {
            progress: Vec::new(),
            played_ms: None,
            chars_per_second,
            min_heard_chars,
        }
    }

    pub fn reset_turn(&mut self) {
        self.progress.clear();
        self.played_ms = None;
    }

    pub fn record_progress(&mut self, text_end: usize, audio_ms: f64) {
        self.progress.push((text_end, audio_ms));
    }

    pub fn set_played_ms(&mut self, played_ms: f64) {
        self.played_ms = Some(played_ms);
    }

    pub fn estimated_heard(&self) -> usize {
        let Some(played) = self.played_ms else {
            return 0;
        };
        let mut before = (0, 0.0);
        let mut chars = None;
        for &(text_end, audio_ms) in &self.progress {
            if played <= audio_ms {
                let part = (played - before.1) / (audio_ms - before.1).max(1.0);
                chars = Some(before.0 + (part * (text_end - before.0) as f64) as usize);
                break;
            }
            before = (text_end, audio_ms);
        }
        let chars = chars.unwrap_or_else(|| {
            before.0 + ((played - before.1) / 1000.0 * self.chars_per_second) as usize
        });
        if chars < self.min_heard_chars {
            0
        } else {
            chars
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_played_means_nothing_heard() {
        let mut t = HeardTracker::for_language("zh");
        t.record_progress(10, 3000.0);
        assert_eq!(t.estimated_heard(), 0);
    }

    #[test]
    fn interpolates_inside_a_sentence() {
        let mut t = HeardTracker::for_language("zh");
        t.record_progress(10, 3000.0);
        t.set_played_ms(1500.0);
        assert_eq!(t.estimated_heard(), 5);
    }

    #[test]
    fn counts_whole_sentences_already_played_then_extrapolates() {
        let mut t = HeardTracker::for_language("zh");
        t.record_progress(10, 3000.0);
        t.record_progress(20, 6000.0);
        t.set_played_ms(4500.0);
        assert_eq!(t.estimated_heard(), 15);
        t.set_played_ms(7000.0);
        // 超過最後一個進度點：以語速外推 20 + 1.0 秒 * 3.5
        assert_eq!(t.estimated_heard(), 23);
    }

    #[test]
    fn too_few_characters_count_as_not_heard() {
        let mut t = HeardTracker::for_language("zh");
        t.record_progress(10, 3000.0);
        t.set_played_ms(900.0);
        assert_eq!(t.estimated_heard(), 0);
        let mut en = HeardTracker::for_language("en");
        en.record_progress(40, 3000.0);
        en.set_played_ms(600.0);
        assert_eq!(en.estimated_heard(), 0);
    }

    #[test]
    fn reset_turn_forgets_progress_and_position() {
        let mut t = HeardTracker::for_language("zh");
        t.record_progress(10, 3000.0);
        t.set_played_ms(3000.0);
        t.reset_turn();
        assert_eq!(t.estimated_heard(), 0);
    }
}
