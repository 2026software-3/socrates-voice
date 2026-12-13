//! 測試用的假 VAD、假 ASR／TTS 與會話測試台。測試不靠固定睡眠：一律等明確事件。

#![allow(dead_code)]

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use serde_json::{Value, json};
use socrates_voice_node::{
    backend::{Asr, BackendError, Tts},
    protocol::Frame,
    session::{Engine, run_session},
    vad::VadModel,
};
use tokio::{
    sync::{
        Notify,
        mpsc::{self, Sender, UnboundedReceiver},
    },
    task::JoinHandle,
};

/// 預期成功的等待上限：留足餘裕，只在出錯時才會走到。
pub const WAIT: Duration = Duration::from_secs(60);
pub const CHUNK: usize = 512;

/// 以能量判斷有沒有人聲：振幅大於 0.1 就是語音。
pub struct FakeVad {
    pub fail: Arc<AtomicBool>,
}

impl VadModel for FakeVad {
    fn speech_prob(&mut self, chunk: &[f32]) -> Result<f32, String> {
        if self.fail.load(Ordering::SeqCst) {
            return Err("scripted vad failure".into());
        }
        let mean = chunk.iter().map(|s| s.abs()).sum::<f32>() / chunk.len() as f32;
        Ok(if mean > 0.1 { 0.9 } else { 0.0 })
    }

    fn reset(&mut self) {}
}

pub fn pcm(amplitude: f32, chunks: usize) -> Vec<u8> {
    let sample = (amplitude * 32767.0) as i16;
    std::iter::repeat_n(sample.to_le_bytes(), CHUNK * chunks)
        .flatten()
        .collect()
}

pub fn speech(chunks: usize) -> Vec<u8> {
    pcm(0.5, chunks)
}

/// 約 1.3 秒的靜音，足以讓固定靜音門檻（約 1000 ms）收尾。
pub fn silence_to_end_turn() -> Vec<u8> {
    pcm(0.0, 45)
}

pub struct Step {
    pub gate: Option<Arc<Notify>>,
    pub result: Result<String, BackendError>,
}

pub fn ok(text: &str) -> Step {
    Step {
        gate: None,
        result: Ok(text.into()),
    }
}

pub fn gated(text: &str, gate: &Arc<Notify>) -> Step {
    Step {
        gate: Some(gate.clone()),
        result: Ok(text.into()),
    }
}

pub fn failing(error: BackendError) -> Step {
    Step {
        gate: None,
        result: Err(error),
    }
}

#[derive(Default)]
pub struct ScriptedAsr {
    script: Mutex<VecDeque<Step>>,
    pub calls: AtomicUsize,
}

impl ScriptedAsr {
    pub fn new(steps: Vec<Step>) -> Arc<Self> {
        Arc::new(Self {
            script: Mutex::new(steps.into()),
            calls: AtomicUsize::new(0),
        })
    }
}

#[async_trait]
impl Asr for ScriptedAsr {
    async fn transcribe(&self, _wav: Vec<u8>, _lang: &str) -> Result<String, BackendError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let step = self
            .script
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected ASR call");
        if let Some(gate) = step.gate {
            gate.notified().await;
        }
        step.result
    }
}

pub struct FakeTts {
    /// 每句合成的 PCM 位元組數（48000＝1 秒）
    pub bytes_per_sentence: usize,
    /// 設了就卡住合成，直到測試放行（或永遠不放行，用來測取消）
    pub gate: Option<Arc<Notify>>,
    pub fail: AtomicBool,
    pub sentences: Mutex<Vec<String>>,
}

impl FakeTts {
    pub fn new(bytes_per_sentence: usize) -> Arc<Self> {
        Arc::new(Self {
            bytes_per_sentence,
            gate: None,
            fail: AtomicBool::new(false),
            sentences: Mutex::default(),
        })
    }

    pub fn gated(bytes_per_sentence: usize, gate: &Arc<Notify>) -> Arc<Self> {
        Arc::new(Self {
            bytes_per_sentence,
            gate: Some(gate.clone()),
            fail: AtomicBool::new(false),
            sentences: Mutex::default(),
        })
    }
}

#[async_trait]
impl Tts for FakeTts {
    async fn synthesize_pcm(&self, text: &str, _lang: &str) -> Result<Vec<u8>, BackendError> {
        self.sentences.lock().unwrap().push(text.to_string());
        if let Some(gate) = &self.gate {
            gate.notified().await;
        }
        if self.fail.load(Ordering::SeqCst) {
            return Err(BackendError::ServerError);
        }
        Ok(vec![7u8; self.bytes_per_sentence])
    }
}

pub fn engine(asr: Arc<ScriptedAsr>, tts: Arc<FakeTts>, vad_fail: &Arc<AtomicBool>) -> Engine {
    let fail = vad_fail.clone();
    let mut engine = Engine::new(
        asr,
        tts,
        Arc::new(move || Box::new(FakeVad { fail: fail.clone() })),
        None,
        4,
    );
    engine.asr_retry_delays = vec![Duration::ZERO, Duration::ZERO];
    engine
}

/// 測試用的輸入佇列較大：測試會在同一個同步區段內一次塞入許多訊框（正式環境是 `INPUT_QUEUE_FRAMES`）。
const TEST_INPUT_QUEUE: usize = 4096;

pub struct Harness {
    pub tx: Sender<Frame>,
    pub rx: UnboundedReceiver<Frame>,
    pub task: JoinHandle<()>,
}

impl Harness {
    /// 開一場會話並完成 `session.start`／`session.ready`。
    pub async fn start(engine: Engine) -> Self {
        let mut h = Self::connect(engine);
        h.send(json!({"type": "session.start", "v": 1, "language": "zh"}));
        assert_eq!(h.next_text().await["type"], "session.ready");
        h
    }

    pub fn connect(engine: Engine) -> Self {
        let (in_tx, in_rx) = mpsc::channel(TEST_INPUT_QUEUE);
        let (out_tx, out_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run_session(Arc::new(engine), in_rx, out_tx));
        Self {
            tx: in_tx,
            rx: out_rx,
            task,
        }
    }

    pub fn send(&self, value: Value) {
        self.tx.try_send(Frame::Text(value.to_string())).unwrap();
    }

    pub fn audio(&self, pcm: Vec<u8>) {
        self.tx.try_send(Frame::Binary(pcm)).unwrap();
    }

    pub async fn next(&mut self) -> Option<Frame> {
        tokio::time::timeout(WAIT, self.rx.recv())
            .await
            .expect("timed out waiting for a frame")
    }

    /// 下一個文字事件；沿途的二進位（音訊）訊框略過。
    pub async fn next_text(&mut self) -> Value {
        loop {
            match self.next().await.expect("session ended early") {
                Frame::Text(text) => return serde_json::from_str(&text).unwrap(),
                Frame::Binary(_) => {}
            }
        }
    }

    /// 讀到指定類型的文字事件為止，回傳它與沿途收到的其他文字事件類型。
    pub async fn until(&mut self, kind: &str) -> (Value, Vec<String>) {
        let mut seen = Vec::new();
        loop {
            let event = self.next_text().await;
            if event["type"] == kind {
                return (event, seen);
            }
            seen.push(event["type"].as_str().unwrap_or_default().to_string());
        }
    }

    /// 會話結束後 `rx` 會回 `None`。
    pub async fn closed(&mut self) -> bool {
        loop {
            match self.next().await {
                None => return true,
                Some(_) => continue,
            }
        }
    }

    pub async fn say(&self, chunks: usize) {
        self.audio(speech(chunks));
        self.audio(silence_to_end_turn());
    }
}
