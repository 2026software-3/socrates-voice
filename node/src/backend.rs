//! ASR／TTS 後端：OpenAI 相容的 HTTP 服務（Whisper、Kokoro），可有多個節點。
//!
//! 每次請求挑一個健康、進行中請求最少的節點；節點出錯（5xx、逾時、連不上）就換另一個重試一次。
//! 健康判斷只信「連不上」與背景探測：學生的輸入可能造成 4xx、5xx 或逾時，若計入健康，
//! 一個人送壞請求就能讓所有人的語音停擺。日誌只記類別，不記文字、音訊或網址。

use std::{
    collections::HashMap,
    future::Future,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use async_trait::async_trait;
use reqwest::{Url, multipart};
use serde_json::{Value, json};

/// 連續幾次探測失敗（或連不上）就視為不健康。
const FAILURES_TO_DEGRADE: u32 = 3;
const PROBE_INTERVAL: Duration = Duration::from_secs(10);
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// 後端錯誤；只帶類別，不含原文或網址。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendError {
    /// 請求本身被拒或回應不能用（4xx、格式不符）：換節點也沒用，不影響節點的健康判斷
    Failed,
    /// 節點出錯或逾時（5xx、逾時、其他傳輸錯誤）：可換節點重試，但不計入健康判斷
    ServerError,
    /// 連不上節點（連線被拒、DNS 失敗）：與輸入無關，計入連續失敗
    Unreachable,
}

impl BackendError {
    fn transport(error: &reqwest::Error) -> Self {
        if error.is_connect() {
            Self::Unreachable
        } else {
            Self::ServerError
        }
    }

    fn status(status: reqwest::StatusCode) -> Self {
        if status.is_server_error() {
            Self::ServerError
        } else {
            Self::Failed
        }
    }
}

#[async_trait]
pub trait Asr: Send + Sync {
    async fn transcribe(&self, wav_16k: Vec<u8>, iso_lang: &str) -> Result<String, BackendError>;
}

#[async_trait]
pub trait Tts: Send + Sync {
    /// 24 kHz 16-bit 單聲道 PCM。
    async fn synthesize_pcm(&self, text: &str, iso_lang: &str) -> Result<Vec<u8>, BackendError>;
}

/// 辨識遇到暫時性錯誤時，同一段音訊再試的間隔；用完還失敗才放棄這一句。
pub const ASR_RETRY_DELAYS: [Duration; 2] =
    [Duration::from_millis(300), Duration::from_millis(800)];
/// 一段音訊從送出辨識到放棄的總時限（含重試）。
pub const ASR_TOTAL_BUDGET: Duration = Duration::from_secs(45);

/// 暫時性錯誤依 [`ASR_RETRY_DELAYS`] 重試，請求本身被拒不重試；整體受 [`ASR_TOTAL_BUDGET`] 限制。
pub async fn transcribe_with_retry(
    asr: &dyn Asr,
    wav_16k: Vec<u8>,
    iso_lang: &str,
    delays: &[Duration],
    budget: Duration,
) -> Result<String, BackendError> {
    let attempts = async {
        let mut delays = delays.iter();
        loop {
            match asr.transcribe(wav_16k.clone(), iso_lang).await {
                Err(err @ (BackendError::ServerError | BackendError::Unreachable)) => {
                    match delays.next() {
                        Some(delay) => tokio::time::sleep(*delay).await,
                        None => return Err(err),
                    }
                }
                other => return other,
            }
        }
    };
    tokio::time::timeout(budget, attempts)
        .await
        .unwrap_or(Err(BackendError::ServerError))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Asr,
    Tts,
}

impl Kind {
    /// 健康探測的路徑：TTS 是 `/health`，ASR（Whisper 的 FastAPI）是 `/openapi.json`。
    fn probe_path(self) -> &'static str {
        match self {
            Self::Asr => "/openapi.json",
            Self::Tts => "/health",
        }
    }
}

struct Endpoint {
    base_url: String,
    probe_url: Url,
}

#[derive(Default)]
struct Stat {
    failures: u32,
    in_flight: usize,
}

/// 同一種服務的節點池。
pub struct Pool {
    endpoints: Vec<Endpoint>,
    stats: Mutex<HashMap<usize, Stat>>,
}

struct InFlight {
    pool: Arc<Pool>,
    index: usize,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut stats = self.pool.stats();
        if let Some(stat) = stats.get_mut(&self.index) {
            stat.in_flight = stat.in_flight.saturating_sub(1);
        }
    }
}

impl Pool {
    /// `urls` 是 OpenAI 相容的 base URL（含 `/v1`）。網址不合法時回錯誤訊息（不含網址）。
    pub fn new(kind: Kind, urls: &[String]) -> Result<Arc<Self>, String> {
        let mut endpoints = Vec::new();
        for raw in urls {
            let mut probe_url =
                Url::parse(raw).map_err(|_| "service URL is not valid".to_string())?;
            if !matches!(probe_url.scheme(), "http" | "https") {
                return Err("service URL must be http or https".into());
            }
            probe_url.set_path(kind.probe_path());
            probe_url.set_query(None);
            probe_url.set_fragment(None);
            // 探測不帶任何憑證
            let _ = probe_url.set_username("");
            let _ = probe_url.set_password(None);
            endpoints.push(Endpoint {
                base_url: raw.trim_end_matches('/').to_string(),
                probe_url,
            });
        }
        Ok(Arc::new(Self {
            endpoints,
            stats: Mutex::default(),
        }))
    }

    fn stats(&self) -> MutexGuard<'_, HashMap<usize, Stat>> {
        self.stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn healthy(stats: &HashMap<usize, Stat>, index: usize) -> bool {
        stats
            .get(&index)
            .is_none_or(|s| s.failures < FAILURES_TO_DEGRADE)
    }

    /// 至少有一個健康節點。
    pub fn has_healthy(&self) -> bool {
        let stats = self.stats();
        (0..self.endpoints.len()).any(|i| Self::healthy(&stats, i))
    }

    fn claim(self: &Arc<Self>, exclude: &[usize]) -> Option<(usize, InFlight)> {
        let mut stats = self.stats();
        let index = (0..self.endpoints.len())
            .filter(|i| !exclude.contains(i) && Self::healthy(&stats, *i))
            .min_by_key(|i| (stats.get(i).map_or(0, |s| s.in_flight), *i))?;
        stats.entry(index).or_default().in_flight += 1;
        Some((
            index,
            InFlight {
                pool: Arc::clone(self),
                index,
            },
        ))
    }

    fn record_probe(&self, index: usize, ok: bool) {
        let mut stats = self.stats();
        let stat = stats.entry(index).or_default();
        if ok {
            stat.failures = 0;
        } else {
            stat.failures = (stat.failures + 1).min(FAILURES_TO_DEGRADE);
        }
    }

    /// 請求路徑只有「連不上」計入失敗，成功歸零；5xx 與逾時只換節點、不計入。
    fn record_request(&self, index: usize, outcome: Result<(), BackendError>) {
        match outcome {
            Ok(()) => self.record_probe(index, true),
            Err(BackendError::Unreachable) => self.record_probe(index, false),
            Err(_) => {}
        }
    }

    /// 以 `f(base_url)` 對選到的節點發請求；節點出錯換另一個重試一次。
    pub async fn call<T, F, Fut>(self: &Arc<Self>, f: F) -> Result<T, BackendError>
    where
        F: Fn(String) -> Fut,
        Fut: Future<Output = Result<T, BackendError>>,
    {
        let mut tried = Vec::new();
        let mut last = BackendError::Unreachable;
        for _ in 0..2 {
            let Some((index, _guard)) = self.claim(&tried) else {
                break;
            };
            let result = f(self.endpoints[index].base_url.clone()).await;
            self.record_request(index, result.as_ref().map(|_| ()).map_err(|e| *e));
            match result {
                Ok(value) => return Ok(value),
                // 請求本身被拒：換節點也沒用
                Err(BackendError::Failed) => return Err(BackendError::Failed),
                Err(e) => {
                    last = e;
                    tried.push(index);
                }
            }
        }
        Err(last)
    }

    /// 背景探測：每 10 秒對每個節點打一次健康端點。
    pub fn spawn_prober(self: &Arc<Self>, http: reqwest::Client) {
        let pool = Arc::clone(self);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(PROBE_INTERVAL);
            loop {
                tick.tick().await;
                for (index, endpoint) in pool.endpoints.iter().enumerate() {
                    let ok = http
                        .get(endpoint.probe_url.clone())
                        .timeout(PROBE_TIMEOUT)
                        .send()
                        .await
                        .is_ok_and(|r| r.status().is_success());
                    if !ok {
                        tracing::warn!(index, "voice backend probe failed");
                    }
                    pool.record_probe(index, ok);
                }
            }
        });
    }
}

pub struct HttpAsr {
    http: reqwest::Client,
    pool: Arc<Pool>,
    model: String,
}

impl HttpAsr {
    pub fn new(pool: Arc<Pool>, model: impl Into<String>) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .build()
                .unwrap_or_default(),
            pool,
            model: model.into(),
        }
    }
}

#[async_trait]
impl Asr for HttpAsr {
    async fn transcribe(&self, wav_16k: Vec<u8>, iso_lang: &str) -> Result<String, BackendError> {
        self.pool
            .call(|base| {
                let wav = wav_16k.clone();
                async move {
                    let part = multipart::Part::bytes(wav)
                        .file_name("speech.wav")
                        .mime_str("audio/wav")
                        .map_err(|_| BackendError::Failed)?;
                    let form = multipart::Form::new()
                        .part("file", part)
                        .text("model", self.model.clone())
                        .text("language", iso_lang.to_string());
                    let res = self
                        .http
                        .post(format!("{base}/audio/transcriptions"))
                        .multipart(form)
                        .send()
                        .await
                        .map_err(|e| {
                            tracing::warn!(connect = e.is_connect(), "ASR transport failed");
                            BackendError::transport(&e)
                        })?;
                    if !res.status().is_success() {
                        tracing::warn!(status = %res.status(), "ASR returned non-success status");
                        return Err(BackendError::status(res.status()));
                    }
                    let body: Value = res.json().await.map_err(|_| BackendError::Failed)?;
                    body["text"]
                        .as_str()
                        .map(|t| t.trim().to_string())
                        .ok_or(BackendError::Failed)
                }
            })
            .await
    }
}

pub struct HttpTts {
    http: reqwest::Client,
    pool: Arc<Pool>,
    model: String,
    voice: Option<String>,
}

impl HttpTts {
    pub fn new(pool: Arc<Pool>, model: impl Into<String>, voice: Option<String>) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(45))
                .build()
                .unwrap_or_default(),
            pool,
            model: model.into(),
            voice,
        }
    }
}

#[async_trait]
impl Tts for HttpTts {
    async fn synthesize_pcm(&self, text: &str, iso_lang: &str) -> Result<Vec<u8>, BackendError> {
        let mut payload = json!({
            "model": self.model,
            "input": text,
            "language": iso_lang,
            "response_format": "pcm",
        });
        if let Some(voice) = &self.voice {
            payload["voice"] = json!(voice);
        }
        self.pool
            .call(|base| {
                let payload = payload.clone();
                async move {
                    let res = self
                        .http
                        .post(format!("{base}/audio/speech"))
                        .json(&payload)
                        .send()
                        .await
                        .map_err(|e| {
                            tracing::warn!(connect = e.is_connect(), "TTS transport failed");
                            BackendError::transport(&e)
                        })?;
                    if !res.status().is_success() {
                        tracing::warn!(status = %res.status(), "TTS returned non-success status");
                        return Err(BackendError::status(res.status()));
                    }
                    res.bytes()
                        .await
                        .map(Vec::from)
                        .map_err(|_| BackendError::Failed)
                }
            })
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn pool(urls: &[&str]) -> Arc<Pool> {
        let urls: Vec<String> = urls.iter().map(|u| (*u).to_string()).collect();
        Pool::new(Kind::Tts, &urls).unwrap()
    }

    #[test]
    fn rejects_non_http_urls() {
        assert!(Pool::new(Kind::Asr, &["ftp://x/v1".into()]).is_err());
        assert!(Pool::new(Kind::Asr, &["not a url".into()]).is_err());
    }

    #[test]
    fn probe_url_depends_on_kind_and_drops_credentials() {
        let p = Pool::new(Kind::Asr, &["http://user:pw@h:1/v1?x=1".into()]).unwrap();
        assert_eq!(p.endpoints[0].probe_url.as_str(), "http://h:1/openapi.json");
        let p = Pool::new(Kind::Tts, &["http://h:1/v1".into()]).unwrap();
        assert_eq!(p.endpoints[0].probe_url.as_str(), "http://h:1/health");
    }

    #[tokio::test]
    async fn picks_the_least_busy_node_and_releases_on_drop() {
        let p = pool(&["http://a/v1", "http://b/v1"]);
        let (first, g1) = p.claim(&[]).unwrap();
        let (second, _g2) = p.claim(&[]).unwrap();
        assert_eq!((first, second), (0, 1));
        drop(g1);
        let (third, _g3) = p.claim(&[]).unwrap();
        assert_eq!(third, 0);
    }

    #[tokio::test]
    async fn fails_over_once_to_another_node_on_server_error() {
        let p = pool(&["http://a/v1", "http://b/v1"]);
        let calls = AtomicUsize::new(0);
        let out = p
            .call(|base| {
                calls.fetch_add(1, Ordering::SeqCst);
                async move {
                    if base.contains("//a/") {
                        Err(BackendError::ServerError)
                    } else {
                        Ok(base)
                    }
                }
            })
            .await;
        assert_eq!(out, Ok("http://b/v1".to_string()));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        // 5xx 不計入健康判斷
        assert!(p.has_healthy());
        assert!(Pool::healthy(&p.stats(), 0));
    }

    #[tokio::test]
    async fn a_rejected_request_is_not_retried_elsewhere() {
        let p = pool(&["http://a/v1", "http://b/v1"]);
        let calls = AtomicUsize::new(0);
        let out: Result<(), _> = p
            .call(|_| {
                calls.fetch_add(1, Ordering::SeqCst);
                async { Err(BackendError::Failed) }
            })
            .await;
        assert_eq!(out, Err(BackendError::Failed));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn unreachable_counts_toward_degrading_and_success_resets() {
        let p = pool(&["http://a/v1"]);
        for _ in 0..FAILURES_TO_DEGRADE {
            let _ = p
                .call(|_| async { Err::<(), _>(BackendError::Unreachable) })
                .await;
        }
        assert!(!p.has_healthy());
        p.record_probe(0, true);
        assert!(p.has_healthy());
    }

    #[tokio::test]
    async fn no_healthy_node_is_a_retryable_error() {
        let p = pool(&[]);
        let out: Result<(), _> = p.call(|_| async { Ok(()) }).await;
        assert_eq!(out, Err(BackendError::Unreachable));
    }

    struct Scripted(Mutex<Vec<Result<String, BackendError>>>, AtomicUsize);

    #[async_trait]
    impl Asr for Scripted {
        async fn transcribe(&self, _: Vec<u8>, _: &str) -> Result<String, BackendError> {
            self.1.fetch_add(1, Ordering::SeqCst);
            self.0.lock().unwrap().remove(0)
        }
    }

    #[tokio::test]
    async fn retries_transient_errors_but_not_rejections() {
        let none = [Duration::ZERO, Duration::ZERO];
        let asr = Scripted(
            Mutex::new(vec![
                Err(BackendError::ServerError),
                Err(BackendError::Unreachable),
                Ok("hi".into()),
            ]),
            AtomicUsize::new(0),
        );
        let out = transcribe_with_retry(&asr, vec![], "zh", &none, Duration::from_secs(5)).await;
        assert_eq!(out, Ok("hi".into()));
        assert_eq!(asr.1.load(Ordering::SeqCst), 3);

        let asr = Scripted(
            Mutex::new(vec![Err(BackendError::Failed)]),
            AtomicUsize::new(0),
        );
        let out = transcribe_with_retry(&asr, vec![], "zh", &none, Duration::from_secs(5)).await;
        assert_eq!(out, Err(BackendError::Failed));
        assert_eq!(asr.1.load(Ordering::SeqCst), 1);

        let asr = Scripted(
            Mutex::new(vec![Err(BackendError::ServerError); 3]),
            AtomicUsize::new(0),
        );
        let out = transcribe_with_retry(&asr, vec![], "zh", &none, Duration::from_secs(5)).await;
        assert_eq!(out, Err(BackendError::ServerError));
        assert_eq!(asr.1.load(Ordering::SeqCst), 3);
    }
}
