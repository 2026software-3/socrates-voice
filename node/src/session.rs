//! 一場語音會話：偵測開口 → 辨識 → 交出一輪（`turn.ready`）；收到回覆文字 → 斷句 → 合成 → 回傳音訊。
//!
//! 會話與傳輸無關（以兩條無界通道收發 [`Frame`]），WebSocket 在 `server` 轉換。
//! 節點不知道使用者或對話；音訊與文字只在記憶體，日誌不記內容。

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use serde_json::{Value, json};
use tokio::{
    sync::mpsc::{self, Receiver, UnboundedSender},
    task::JoinHandle,
};

use crate::{
    backend::{ASR_RETRY_DELAYS, ASR_TOTAL_BUDGET, Asr, BackendError, Tts, transcribe_with_retry},
    heard::HeardTracker,
    metrics::{Metrics, failure, stage},
    protocol::{self, Frame},
    sentence::SentenceSplitter,
    vad::{TurnDetector, TurnDetectorConfig, TurnEvent, TurnModel, VadModel, encode_wav_16k_mono},
};

/// 24 kHz 16-bit mono PCM，每包約 200 ms（4800 樣本 = 9600 位元組）。
pub const AUDIO_CHUNK_BYTES: usize = 9600;
/// 24 kHz 16-bit mono：每毫秒 48 位元組。
const PCM_BYTES_PER_MS: f64 = 48.0;
/// 本體每 100 ms 就會上傳一幀音訊（沒說話也送靜音），這麼久沒收到任何訊框就是對方已經不在了。
pub const CLIENT_IDLE_TIMEOUT: Duration = Duration::from_secs(20);
/// 連線後等 `session.start` 的時間。
pub const START_TIMEOUT: Duration = Duration::from_secs(5);
/// WebSocket 讀取端與會話之間最多排隊的訊框數。滿了就讓讀取端等（TCP 背壓），記憶體因此有上限。
pub const INPUT_QUEUE_FRAMES: usize = 32;
/// 連續幾次語音活動偵測出錯就放棄整個會話（單次出錯只重建偵測器、讓學生再說一次）。
const MAX_CONSECUTIVE_VAD_FAILURES: u32 = 3;

type VadFactory = Arc<dyn Fn() -> Box<dyn VadModel> + Send + Sync>;

/// 所有會話共用的模型與後端。
pub struct Engine {
    asr: Arc<dyn Asr>,
    tts: Arc<dyn Tts>,
    vad_factory: VadFactory,
    turn_model: Option<Arc<dyn TurnModel>>,
    pub max_sessions: usize,
    pub idle_timeout: Duration,
    pub start_timeout: Duration,
    pub asr_retry_delays: Vec<Duration>,
    pub asr_budget: Duration,
    pub metrics: Metrics,
}

impl Engine {
    pub fn new(
        asr: Arc<dyn Asr>,
        tts: Arc<dyn Tts>,
        vad_factory: VadFactory,
        turn_model: Option<Arc<dyn TurnModel>>,
        max_sessions: usize,
    ) -> Self {
        Self {
            asr,
            tts,
            vad_factory,
            turn_model,
            max_sessions,
            idle_timeout: CLIENT_IDLE_TIMEOUT,
            start_timeout: START_TIMEOUT,
            asr_retry_delays: ASR_RETRY_DELAYS.to_vec(),
            asr_budget: ASR_TOTAL_BUDGET,
            metrics: Metrics::default(),
        }
    }

    fn detector(&self) -> TurnDetector {
        TurnDetector::new(
            (self.vad_factory)(),
            self.turn_model.clone(),
            TurnDetectorConfig::default(),
        )
    }
}

fn iso_language(raw: &str) -> Option<&'static str> {
    match raw {
        "zh" => Some("zh"),
        "en" => Some("en"),
        "es" => Some("es"),
        _ => None,
    }
}

struct AbortTtsOnDrop(tokio::task::AbortHandle);

impl Drop for AbortTtsOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct AbortOnDrop(Option<JoinHandle<()>>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

enum ReplyInput {
    Delta(String),
    End,
}

/// 回覆任務送回會話迴圈的事件（由會話迴圈統一送出訊框，才能丟棄已取消回覆的晚到事件）。
enum ReplyOut {
    Audio {
        reply_id: u32,
        pcm: Vec<u8>,
    },
    Progress {
        reply_id: u32,
        text_end: usize,
        audio_ms: f64,
    },
    Done {
        reply_id: u32,
    },
    Failed {
        reply_id: u32,
    },
}

struct ActiveReply {
    id: u32,
    input: UnboundedSender<ReplyInput>,
    _task: AbortOnDrop,
}

struct Session {
    engine: Arc<Engine>,
    tx: UnboundedSender<Frame>,
    iso_lang: &'static str,
    detector: TurnDetector,
    vad_failures: u32,
    heard: HeardTracker,
    active: Option<ActiveReply>,
    /// 最近一則回覆（含已完成）：瀏覽器的播放位置可能在回覆完成或取消之後才到。
    last_reply: Option<u32>,
    last_reply_has_audio: bool,
    pending: Vec<String>,
    asr_in_flight: usize,
    next_asr_seq: u64,
    next_asr_release: u64,
    asr_ready: BTreeMap<u64, Result<String, BackendError>>,
    asr_tx: UnboundedSender<(u64, Result<String, BackendError>)>,
    reply_tx: UnboundedSender<ReplyOut>,
}

/// 跑一場會話，直到對方結束、閒置逾時或發生不可恢復的錯誤。回傳時 `tx` 被放掉，傳輸層據此關閉連線。
pub async fn run_session(engine: Arc<Engine>, mut rx: Receiver<Frame>, tx: UnboundedSender<Frame>) {
    let Some(iso_lang) = handshake(&engine, &mut rx, &tx).await else {
        return;
    };
    let (asr_tx, mut asr_rx) = mpsc::unbounded_channel();
    let (reply_tx, mut reply_rx) = mpsc::unbounded_channel();
    let mut s = Session {
        detector: engine.detector(),
        engine: engine.clone(),
        tx,
        iso_lang,
        vad_failures: 0,
        heard: HeardTracker::for_language(iso_lang),
        active: None,
        last_reply: None,
        last_reply_has_audio: false,
        pending: Vec::new(),
        asr_in_flight: 0,
        next_asr_seq: 0,
        next_asr_release: 0,
        asr_ready: BTreeMap::new(),
        asr_tx,
        reply_tx,
    };
    if s.tx.send(protocol::session_ready()).is_err() {
        return;
    }

    let mut last_frame = tokio::time::Instant::now();
    loop {
        let keep_going = tokio::select! {
            () = tokio::time::sleep_until(last_frame + engine.idle_timeout) => {
                tracing::info!("voice session closed: no frames from the peer");
                false
            }
            frame = rx.recv() => match frame {
                None => false,
                Some(frame) => {
                    last_frame = tokio::time::Instant::now();
                    s.on_frame(frame).await
                }
            },
            Some((seq, result)) = asr_rx.recv() => s.on_asr(seq, result),
            Some(out) = reply_rx.recv() => s.on_reply_out(out),
        };
        if !keep_going {
            break;
        }
    }
}

/// 等 `session.start`；版本或語言不合就回 `error` 並結束。
async fn handshake(
    engine: &Engine,
    rx: &mut Receiver<Frame>,
    tx: &UnboundedSender<Frame>,
) -> Option<&'static str> {
    let first = tokio::time::timeout(engine.start_timeout, async {
        loop {
            match rx.recv().await? {
                Frame::Text(text) => return protocol::parse_event(&text),
                Frame::Binary(_) => {}
            }
        }
    })
    .await
    .ok()
    .flatten()?;
    let version_ok = first["v"].as_u64() == Some(1);
    let iso = first["language"].as_str().and_then(iso_language);
    if protocol::event_type(&first) != "session.start" || !version_ok || iso.is_none() {
        let _ = tx.send(protocol::error("unsupported_session", false));
        return None;
    }
    iso
}

impl Session {
    fn send(&self, value: &Value) -> bool {
        self.tx.send(Frame::json(value)).is_ok()
    }

    async fn on_frame(&mut self, frame: Frame) -> bool {
        match frame {
            Frame::Binary(pcm) => self.on_audio(&pcm).await,
            Frame::Text(text) => match protocol::parse_event(&text) {
                Some(event) => self.on_event(&event),
                None => true,
            },
        }
    }

    fn on_event(&mut self, event: &Value) -> bool {
        let reply_id = event["reply_id"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok());
        match (protocol::event_type(event), reply_id) {
            ("reply.start", Some(id)) => self.start_reply(id),
            ("reply.text", Some(id)) => {
                if let (Some(reply), Some(delta)) = (&self.active, event["delta"].as_str())
                    && reply.id == id
                {
                    let _ = reply.input.send(ReplyInput::Delta(delta.to_string()));
                }
            }
            ("reply.end", Some(id)) => {
                if let Some(reply) = self.active.as_ref().filter(|r| r.id == id) {
                    let _ = reply.input.send(ReplyInput::End);
                }
            }
            ("reply.cancel", Some(id)) => return self.cancel_reply(id),
            ("playback.position", Some(id)) => {
                if self.last_reply == Some(id)
                    && let Some(ms) = event["played_ms"].as_f64()
                {
                    self.heard.set_played_ms(ms);
                    return self.send_heard(id);
                }
            }
            ("session.end", _) => return false,
            // session.start 重複、不認得的事件與多餘欄位一律略過（前向相容）
            _ => {}
        }
        true
    }

    /// 學生聽到的字數：回覆沒送出任何音訊就是 0。
    fn heard_chars(&self) -> usize {
        if self.last_reply_has_audio {
            self.heard.estimated_heard()
        } else {
            0
        }
    }

    fn send_heard(&self, reply_id: u32) -> bool {
        let chars = self.heard_chars();
        self.send(&json!({"type": "reply.heard", "reply_id": reply_id, "chars": chars}))
    }

    fn start_reply(&mut self, reply_id: u32) {
        // 前一則還沒結束就被新回覆取代：直接丟掉（本體應該先取消）
        self.active = None;
        self.heard.reset_turn();
        self.last_reply = Some(reply_id);
        self.last_reply_has_audio = false;
        let (input, task) = spawn_reply(
            self.engine.clone(),
            self.iso_lang,
            reply_id,
            self.reply_tx.clone(),
        );
        self.active = Some(ActiveReply {
            id: reply_id,
            input,
            _task: AbortOnDrop(Some(task)),
        });
    }

    fn cancel_reply(&mut self, reply_id: u32) -> bool {
        if self.active.as_ref().is_some_and(|r| r.id == reply_id) {
            self.active = None;
        }
        if self.last_reply == Some(reply_id) {
            return self.send_heard(reply_id);
        }
        true
    }

    async fn on_audio(&mut self, pcm: &[u8]) -> bool {
        let events = match self.detector.feed_pcm16_le(pcm).await {
            Ok(events) => events,
            Err(_) => {
                self.engine.metrics.failure(failure::VAD);
                self.vad_failures += 1;
                if self.vad_failures >= MAX_CONSECUTIVE_VAD_FAILURES {
                    let _ = self.tx.send(protocol::error("vad_failed", false));
                    return false;
                }
                // 偵測器的內部狀態已不可信：換一個全新的，這一句請學生再說一次
                self.detector = self.engine.detector();
                return self.tx.send(protocol::error("vad_failed", true)).is_ok();
            }
        };
        self.vad_failures = 0;
        for event in events {
            let ok = match event {
                TurnEvent::SpeechStarted { .. } => {
                    self.engine.metrics.stage(stage::SPEECH_DETECTED);
                    self.send(&json!({"type": "speech.started"}))
                }
                TurnEvent::TurnStopped { valid: true, audio } => {
                    self.engine.metrics.stage(stage::ASR_REQUESTED);
                    if !self.send(&json!({"type": "speech.stopped"})) {
                        return false;
                    }
                    self.spawn_asr(&audio);
                    true
                }
                TurnEvent::TurnStopped { valid: false, .. } => {
                    self.engine.metrics.stage(stage::TOO_SHORT);
                    self.flush_pending()
                }
            };
            if !ok {
                return false;
            }
        }
        true
    }

    fn spawn_asr(&mut self, audio: &[f32]) {
        let wav = encode_wav_16k_mono(audio);
        self.asr_in_flight += 1;
        let seq = self.next_asr_seq;
        self.next_asr_seq += 1;
        let engine = self.engine.clone();
        let tx = self.asr_tx.clone();
        let iso = self.iso_lang;
        tokio::spawn(async move {
            let result = transcribe_with_retry(
                engine.asr.as_ref(),
                wav,
                iso,
                &engine.asr_retry_delays,
                engine.asr_budget,
            )
            .await;
            let _ = tx.send((seq, result));
        });
    }

    /// 辨識結果各自並行，短句可能比前面的長句先回來；依序號排好才處理，保留說話順序。
    fn on_asr(&mut self, seq: u64, result: Result<String, BackendError>) -> bool {
        self.asr_ready.insert(seq, result);
        while let Some(result) = self.asr_ready.remove(&self.next_asr_release) {
            self.next_asr_release += 1;
            if !self.handle_asr_result(result) {
                return false;
            }
        }
        true
    }

    fn handle_asr_result(&mut self, result: Result<String, BackendError>) -> bool {
        self.asr_in_flight = self.asr_in_flight.saturating_sub(1);
        let text = match result {
            Ok(text) => text.trim().to_string(),
            Err(_) => {
                // 已重試仍失敗：這一句丟掉，會話與其他句子不受影響
                self.engine.metrics.failure(failure::ASR);
                if self.tx.send(protocol::error("asr_failed", true)).is_err() {
                    return false;
                }
                return self.flush_pending();
            }
        };
        if text.is_empty() {
            self.engine.metrics.stage(stage::EMPTY_TRANSCRIPT);
            if !self.send(&json!({"type": "utterance.discarded", "reason": "empty_transcript"})) {
                return false;
            }
            return self.flush_pending();
        }
        self.engine.metrics.stage(stage::TRANSCRIBED);
        if !self.send(&json!({"type": "utterance.transcribed", "text": text})) {
            return false;
        }
        self.pending.push(text);
        self.flush_pending()
    }

    /// 學生說完（沒有更晚的辨識進行中、也沒在說話）才把累積的幾段併成一輪交出去。
    fn flush_pending(&mut self) -> bool {
        if self.pending.is_empty() || self.asr_in_flight != 0 || self.detector.is_speaking() {
            return true;
        }
        let text = std::mem::take(&mut self.pending).join(" ");
        self.send(&json!({"type": "turn.ready", "text": text}))
    }

    fn on_reply_out(&mut self, out: ReplyOut) -> bool {
        let active_id = self.active.as_ref().map(|r| r.id);
        match out {
            ReplyOut::Audio { reply_id, pcm } => {
                if active_id == Some(reply_id) {
                    self.last_reply_has_audio = true;
                    return self.tx.send(Frame::reply_audio(reply_id, &pcm)).is_ok();
                }
            }
            ReplyOut::Progress {
                reply_id,
                text_end,
                audio_ms,
            } => {
                if active_id == Some(reply_id) {
                    self.heard.record_progress(text_end, audio_ms);
                }
            }
            ReplyOut::Done { reply_id } => {
                if active_id == Some(reply_id) {
                    self.active = None;
                    return self.send(&json!({"type": "reply.done", "reply_id": reply_id}));
                }
            }
            ReplyOut::Failed { reply_id } => {
                if active_id == Some(reply_id) {
                    self.active = None;
                    self.engine.metrics.failure(failure::TTS);
                    // 先報告聽到多少（本體據此決定下一句要不要併進這一則），再報失敗
                    let chars = self.heard_chars();
                    return self.send(
                        &json!({"type": "reply.heard", "reply_id": reply_id, "chars": chars}),
                    ) && self.send(&json!({
                        "type": "reply.failed", "reply_id": reply_id, "code": "tts_failed"
                    }));
                }
            }
        }
        true
    }
}

/// 回覆任務：文字增量 → 斷句 → 逐句合成 → 分塊送出，並記下每句的進度。
fn spawn_reply(
    engine: Arc<Engine>,
    iso_lang: &'static str,
    reply_id: u32,
    out: UnboundedSender<ReplyOut>,
) -> (UnboundedSender<ReplyInput>, JoinHandle<()>) {
    let (input_tx, mut input_rx) = mpsc::unbounded_channel::<ReplyInput>();
    let handle = tokio::spawn(async move {
        let (sent_tx, mut sent_rx) = mpsc::unbounded_channel::<(String, usize)>();
        let tts = engine.tts.clone();
        let tts_out = out.clone();
        let tts_task = tokio::spawn(async move {
            let mut cumulative_ms = 0.0f64;
            while let Some((sentence, text_end)) = sent_rx.recv().await {
                let pcm = tts.synthesize_pcm(&sentence, iso_lang).await?;
                for chunk in pcm.chunks(AUDIO_CHUNK_BYTES) {
                    let _ = tts_out.send(ReplyOut::Audio {
                        reply_id,
                        pcm: chunk.to_vec(),
                    });
                }
                cumulative_ms += pcm.len() as f64 / PCM_BYTES_PER_MS;
                let _ = tts_out.send(ReplyOut::Progress {
                    reply_id,
                    text_end,
                    audio_ms: cumulative_ms,
                });
            }
            Ok::<(), BackendError>(())
        });
        // 回覆被取消（外層任務被 abort）時，合成任務一併停掉
        let _abort_tts = AbortTtsOnDrop(tts_task.abort_handle());

        let mut splitter = SentenceSplitter::new(iso_lang);
        // 本體放掉輸入端（沒送 `reply.end`）也當作文字結束
        while let Some(ReplyInput::Delta(delta)) = input_rx.recv().await {
            for chunk in splitter.push(&delta) {
                let _ = sent_tx.send((chunk.text, chunk.text_end_chars));
            }
        }
        for chunk in splitter.finish() {
            let _ = sent_tx.send((chunk.text, chunk.text_end_chars));
        }
        drop(sent_tx);

        let joined = tts_task.await;
        match joined {
            Ok(Ok(())) => {
                let _ = out.send(ReplyOut::Done { reply_id });
            }
            _ => {
                let _ = out.send(ReplyOut::Failed { reply_id });
            }
        }
    });
    (input_tx, handle)
}
