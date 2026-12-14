//! 環境變數設定與模型載入。

use std::{path::Path, sync::Arc};

use crate::{
    backend::{HttpAsr, HttpTts, Kind, Pool},
    session::Engine,
    vad::{OrtSileroVadFactory, OrtSmartTurn, TurnModel, init_ort_environment},
};

pub struct Config {
    pub listen: String,
    pub vad_model: String,
    pub turn_model: Option<String>,
    pub ort_dylib_path: Option<String>,
    pub asr_urls: Vec<String>,
    pub tts_urls: Vec<String>,
    pub asr_model: String,
    pub tts_model: String,
    pub tts_voice: Option<String>,
    pub max_sessions: usize,
    /// 可選的 bearer 密鑰（`VOICE_NODE_TOKEN`）；未設定時不驗證。不得記入日誌。
    pub token: Option<String>,
}

fn list(raw: Option<String>) -> Vec<String> {
    raw.map(|v| {
        v.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect()
    })
    .unwrap_or_default()
}

impl Config {
    /// 從環境變數讀取；缺必填項時回錯誤訊息（不含任何值）。
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let non_empty = |key: &str| get(key).filter(|v| !v.trim().is_empty());
        let vad_model = non_empty("VAD_MODEL").ok_or("VAD_MODEL must be set")?;
        let asr_urls = list(non_empty("ASR_URLS"));
        let tts_urls = list(non_empty("TTS_URLS"));
        if asr_urls.is_empty() || tts_urls.is_empty() {
            return Err("ASR_URLS and TTS_URLS must each list at least one URL".into());
        }
        let max_sessions = match non_empty("MAX_SESSIONS") {
            Some(v) => v
                .parse::<usize>()
                .ok()
                .filter(|n| *n >= 1)
                .ok_or("MAX_SESSIONS must be a positive integer")?,
            None => 4,
        };
        Ok(Self {
            listen: non_empty("LISTEN").unwrap_or_else(|| "127.0.0.1:8300".into()),
            vad_model,
            turn_model: non_empty("TURN_MODEL"),
            ort_dylib_path: non_empty("ORT_DYLIB_PATH"),
            asr_urls,
            tts_urls,
            asr_model: non_empty("ASR_MODEL").unwrap_or_else(|| "whisper-small".into()),
            tts_model: non_empty("TTS_MODEL").unwrap_or_else(|| "hexgrad/Kokoro-82M".into()),
            tts_voice: non_empty("TTS_VOICE"),
            max_sessions,
            token: non_empty("VOICE_NODE_TOKEN"),
        })
    }

    /// 載入 ONNX 模型並建立後端節點池（背景探測在這裡啟動）。
    pub fn build_engine(&self) -> Result<Engine, String> {
        let env = init_ort_environment(self.ort_dylib_path.as_deref())?;
        let vad = OrtSileroVadFactory::load(&env, Path::new(&self.vad_model), 1)?;
        let turn_model: Option<Arc<dyn TurnModel>> = match &self.turn_model {
            Some(path) => Some(Arc::new(OrtSmartTurn::load(&env, Path::new(path), 2)?)),
            None => None,
        };
        let asr_pool = Pool::new(Kind::Asr, &self.asr_urls)?;
        let tts_pool = Pool::new(Kind::Tts, &self.tts_urls)?;
        let http = reqwest::Client::new();
        asr_pool.spawn_prober(http.clone());
        tts_pool.spawn_prober(http);
        Ok(Engine::new(
            Arc::new(HttpAsr::new(asr_pool, self.asr_model.clone())),
            Arc::new(HttpTts::new(
                tts_pool,
                self.tts_model.clone(),
                self.tts_voice.clone(),
            )),
            Arc::new(move || Box::new(vad.new_stream())),
            turn_model,
            self.max_sessions,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key| map.get(key).cloned()
    }

    const BASE: [(&str, &str); 3] = [
        ("VAD_MODEL", "/m/silero.onnx"),
        ("ASR_URLS", "http://a:8101/v1, http://b:8101/v1"),
        ("TTS_URLS", "http://t:8100/v1"),
    ];

    #[test]
    fn defaults_and_lists() {
        let c = Config::from_env(env(&BASE)).unwrap();
        assert_eq!(c.asr_urls.len(), 2);
        assert_eq!(c.max_sessions, 4);
        assert_eq!(c.listen, "127.0.0.1:8300");
        assert!(c.turn_model.is_none());
    }

    #[test]
    fn missing_required_values_are_errors_without_echoing_values() {
        assert!(Config::from_env(env(&[])).is_err());
        let err = Config::from_env(env(&[("VAD_MODEL", "x"), ("ASR_URLS", "http://a/v1")]))
            .err()
            .unwrap();
        assert!(!err.contains("http://a"));
    }

    #[test]
    fn the_token_is_optional_and_a_blank_value_means_unset() {
        assert!(Config::from_env(env(&BASE)).unwrap().token.is_none());
        let mut pairs = BASE.to_vec();
        pairs.push(("VOICE_NODE_TOKEN", "  "));
        assert!(Config::from_env(env(&pairs)).unwrap().token.is_none());
        pairs.pop();
        pairs.push(("VOICE_NODE_TOKEN", "s3cret"));
        assert_eq!(
            Config::from_env(env(&pairs)).unwrap().token.as_deref(),
            Some("s3cret")
        );
    }

    #[test]
    fn max_sessions_must_be_positive() {
        let mut pairs = BASE.to_vec();
        pairs.push(("MAX_SESSIONS", "0"));
        assert!(Config::from_env(env(&pairs)).is_err());
    }
}
