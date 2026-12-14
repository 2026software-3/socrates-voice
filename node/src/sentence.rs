//! 三語增量斷句（`zh-TW` / `en` / `es`），供語音協調器在 AI 串流回覆時逐句送往 TTS。

use std::sync::LazyLock;

use regex::Regex;

/// 一句完成切分後的文字與其在整則回覆中對應的字元結束位置（用於打斷進度 `HeardTracker`）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentenceChunk {
    pub text: String,
    pub text_end_chars: usize,
}

static ZH_ABBR_SKIP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Sra|Srta|vs|etc|e\.g|i\.e)$")
        .expect("abbreviation regex is valid")
});

/// 尚未遇到句末標點時最多緩衝的位元組數（約 340 個中文字），超過就強制送出。
const MAX_PENDING_BYTES: usize = 1024;

#[derive(Debug, Clone)]
pub struct SentenceSplitter {
    lang: String,
    buffer: String,
    consumed_chars: usize,
}

impl SentenceSplitter {
    pub fn new(lang: &str) -> Self {
        Self {
            lang: lang.to_string(),
            buffer: String::new(),
            consumed_chars: 0,
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<SentenceChunk> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buffer.push_str(delta);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<SentenceChunk> {
        self.drain(true)
    }

    fn drain(&mut self, final_flush: bool) -> Vec<SentenceChunk> {
        if self.buffer.is_empty() {
            return Vec::new();
        }
        let mut out = if self.lang == "zh-TW" || self.lang == "zh" {
            self.drain_zh(final_flush)
        } else {
            self.drain_latin(final_flush)
        };
        // 上限：沒有句末標點的長文超過就整段送出。否則緩衝與每次推入後的重新掃描都會無限制變大。
        if !final_flush && self.buffer.len() > MAX_PENDING_BYTES {
            let tail = std::mem::take(&mut self.buffer);
            self.consumed_chars += tail.chars().count();
            let trimmed = tail.trim();
            if !trimmed.is_empty() {
                out.push(SentenceChunk {
                    text: trimmed.to_string(),
                    text_end_chars: self.consumed_chars,
                });
            }
        }
        out
    }

    fn drain_zh(&mut self, final_flush: bool) -> Vec<SentenceChunk> {
        let mut out = Vec::new();
        loop {
            let mut split_bytes = None;
            let bytes = self.buffer.as_bytes();
            let mut idx = 0;
            while idx < bytes.len() {
                let Some(ch) = self.buffer[idx..].chars().next() else {
                    break;
                };
                let next = idx + ch.len_utf8();
                if matches!(ch, '。' | '！' | '？' | '\n') {
                    let mut end = next;
                    while let Some(peek) = self.buffer[end..].chars().next() {
                        if matches!(
                            peek,
                            '。' | '！' | '？' | '\n' | '」' | '』' | '”' | '’' | '"' | '\''
                        ) {
                            end += peek.len_utf8();
                        } else {
                            break;
                        }
                    }
                    split_bytes = Some(end);
                    break;
                }
                idx = next;
            }

            let Some(end) = split_bytes else {
                break;
            };
            let segment = self.buffer[..end].to_string();
            self.buffer.drain(..end);
            let seg_chars = segment.chars().count();
            self.consumed_chars += seg_chars;
            let trimmed = segment.trim();
            if !trimmed.is_empty() {
                out.push(SentenceChunk {
                    text: trimmed.to_string(),
                    text_end_chars: self.consumed_chars,
                });
            }
        }

        if final_flush && !self.buffer.is_empty() {
            let tail = std::mem::take(&mut self.buffer);
            self.consumed_chars += tail.chars().count();
            let trimmed = tail.trim();
            if !trimmed.is_empty() {
                out.push(SentenceChunk {
                    text: trimmed.to_string(),
                    text_end_chars: self.consumed_chars,
                });
            }
        }
        out
    }

    fn drain_latin(&mut self, final_flush: bool) -> Vec<SentenceChunk> {
        let mut out = Vec::new();
        let mut start = 0usize;
        let mut i = 0usize;
        let n = self.buffer.len();

        while i < n {
            let Some(ch) = self.buffer[i..].chars().next() else {
                break;
            };
            let ch_len = ch.len_utf8();
            if matches!(ch, '.' | '!' | '?') {
                if ch == '.' && is_decimal(&self.buffer, i) {
                    i += ch_len;
                    continue;
                }
                if ch == '.' && is_abbreviation(&self.buffer[start..i]) {
                    i += ch_len;
                    continue;
                }
                let mut j = i + ch_len;
                while j < n {
                    let Some(close) = self.buffer[j..].chars().next() else {
                        break;
                    };
                    if matches!(close, '"' | '\'' | '”' | '’' | ')' | ']') {
                        j += close.len_utf8();
                    } else {
                        break;
                    }
                }
                let at_ws = self.buffer[j..]
                    .chars()
                    .next()
                    .is_some_and(char::is_whitespace);
                if at_ws || (final_flush && j == n) {
                    let candidate = self.buffer[start..j].trim();
                    let sentence_end_chars =
                        self.consumed_chars + self.buffer[start..j].chars().count();
                    let mut next_start = j;
                    while next_start < n {
                        let Some(ws) = self.buffer[next_start..].chars().next() else {
                            break;
                        };
                        if ws.is_whitespace() {
                            next_start += ws.len_utf8();
                        } else {
                            break;
                        }
                    }
                    self.consumed_chars += self.buffer[start..next_start].chars().count();
                    if !candidate.is_empty() {
                        out.push(SentenceChunk {
                            text: candidate.to_string(),
                            text_end_chars: sentence_end_chars,
                        });
                    }
                    start = next_start;
                    i = next_start;
                    continue;
                }
            } else if ch == '\n' {
                let candidate = self.buffer[start..i].trim();
                let sentence_end_chars =
                    self.consumed_chars + self.buffer[start..i].chars().count();
                let mut next_start = i + ch_len;
                while next_start < n {
                    let Some(ws) = self.buffer[next_start..].chars().next() else {
                        break;
                    };
                    if ws.is_whitespace() {
                        next_start += ws.len_utf8();
                    } else {
                        break;
                    }
                }
                self.consumed_chars += self.buffer[start..next_start].chars().count();
                if !candidate.is_empty() {
                    out.push(SentenceChunk {
                        text: candidate.to_string(),
                        text_end_chars: sentence_end_chars,
                    });
                }
                start = next_start;
                i = next_start;
                continue;
            }
            i += ch_len;
        }

        if start > 0 {
            self.buffer.drain(..start);
        }
        if final_flush && !self.buffer.is_empty() {
            let tail = std::mem::take(&mut self.buffer);
            self.consumed_chars += tail.chars().count();
            let trimmed = tail.trim();
            if !trimmed.is_empty() {
                out.push(SentenceChunk {
                    text: trimmed.to_string(),
                    text_end_chars: self.consumed_chars,
                });
            }
        }
        out
    }
}

fn is_decimal(s: &str, dot_byte: usize) -> bool {
    let prev = s[..dot_byte].chars().next_back();
    let next = s[dot_byte + 1..].chars().next();
    prev.is_some_and(|c| c.is_ascii_digit()) && next.is_some_and(|c| c.is_ascii_digit())
}

fn is_abbreviation(before_dot: &str) -> bool {
    ZH_ABBR_SKIP.is_match(before_dot)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(lang: &str, deltas: &[&str]) -> Vec<SentenceChunk> {
        let mut s = SentenceSplitter::new(lang);
        let mut out = Vec::new();
        for d in deltas {
            out.extend(s.push(d));
        }
        out.extend(s.finish());
        out
    }

    #[test]
    fn splits_chinese_sentences_with_quotes_and_char_offsets() {
        let chunks = collect(
            "zh-TW",
            &["你為什麼這樣", "認為？「正義", "是什麼？」", "請舉例"],
        );
        assert_eq!(
            chunks,
            vec![
                SentenceChunk {
                    text: "你為什麼這樣認為？".into(),
                    text_end_chars: 9,
                },
                SentenceChunk {
                    text: "「正義是什麼？」".into(),
                    text_end_chars: 17,
                },
                SentenceChunk {
                    text: "請舉例".into(),
                    text_end_chars: 20,
                },
            ]
        );
    }

    #[test]
    fn splits_english_sentences_while_keeping_decimals_and_abbreviations() {
        let chunks = collect(
            "en",
            &[
                "Dr. Smith scored 3.",
                "14 on ethics, e.g.",
                " the trolley problem. Why did he act? ",
                "Think!",
            ],
        );
        assert_eq!(
            chunks.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
            vec![
                "Dr. Smith scored 3.14 on ethics, e.g. the trolley problem.",
                "Why did he act?",
                "Think!",
            ]
        );
    }

    #[test]
    fn splits_spanish_sentences_with_inverted_punctuation_and_honorifics() {
        let chunks = collect(
            "es",
            &["¿Qué opina la Sra. García? ", "¡Piénsalo bien! Gracias"],
        );
        assert_eq!(
            chunks.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
            vec!["¿Qué opina la Sra. García?", "¡Piénsalo bien!", "Gracias"]
        );
    }

    #[test]
    fn a_long_run_without_punctuation_is_flushed_in_bounded_chunks() {
        let mut s = SentenceSplitter::new("zh-TW");
        let delta = "字".repeat(50); // 150 位元組
        let mut chunks = Vec::new();
        for _ in 0..100 {
            chunks.extend(s.push(&delta));
        }
        chunks.extend(s.finish());
        assert!(chunks.len() > 1, "a 15 KB run must not stay in one buffer");
        assert!(
            chunks
                .iter()
                .all(|c| c.text.len() <= MAX_PENDING_BYTES + delta.len())
        );
        let total: usize = chunks.iter().map(|c| c.text.chars().count()).sum();
        assert_eq!(total, 5000);
        assert_eq!(chunks.last().map(|c| c.text_end_chars), Some(5000));
    }

    #[test]
    fn keeps_incomplete_trailing_sentence_until_whitespace_or_finish() {
        let mut s = SentenceSplitter::new("en");
        assert!(s.push("What is justice?").is_empty());
        assert_eq!(
            s.push(" Tell me.")
                .into_iter()
                .map(|c| c.text)
                .collect::<Vec<_>>(),
            vec!["What is justice?"]
        );
        assert_eq!(
            s.finish().into_iter().map(|c| c.text).collect::<Vec<_>>(),
            vec!["Tell me."]
        );
    }
}
