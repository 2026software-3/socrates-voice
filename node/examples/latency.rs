//! 延遲評估：同一套節點邏輯，比較三種接法的延遲。
//!
//! - `inproc`：驅動端直接以通道呼叫會話（沒有 WebSocket）。內建協調器（舊的本體內建路徑）就是這個形狀。
//! - `ws`：驅動端經 WebSocket 連節點（節點獨立行程的最小接法）。
//! - `ws+hop`：驅動端經一個透明轉送的 WebSocket 中繼再連節點（多一跳，模擬本體中繼）。
//!
//! ASR 與 TTS 是本機的假服務，只睡固定時間（見 `ASR_LATENCY`、`TTS_LATENCY`），所以絕對數字
//! 只代表「節點與協定本身的開銷」，不代表 Whisper／Kokoro 的實際延遲。兩者在三種接法下都相同，
//! 因此差值才是接法的成本。
//!
//! 執行：`cargo run --release --example latency`

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{
        State, WebSocketUpgrade,
        ws::{Message as AxMessage, WebSocket},
    },
    response::Response,
    routing::{get, post},
    serve::ListenerExt,
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use socrates_voice_node::{
    backend::{HttpAsr, HttpTts, Kind, Pool},
    protocol::Frame,
    server::router,
    session::{Engine, INPUT_QUEUE_FRAMES, run_session},
    vad::VadModel,
};
use tokio::net::TcpListener;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, tungstenite::Message as NodeMessage};

const TURNS: usize = 40;
const WARMUP: usize = 5;
const ASR_LATENCY: Duration = Duration::from_millis(200);
const TTS_LATENCY: Duration = Duration::from_millis(100);
const REPLY: &str = "你覺得知識是從哪裡來的？我們先想想看。那經驗算不算知識呢？";
const STEP_TIMEOUT: Duration = Duration::from_secs(10);

async fn stub_asr(_body: Bytes) -> Json<Value> {
    tokio::time::sleep(ASR_LATENCY).await;
    Json(json!({"text": "我覺得知識來自經驗"}))
}

async fn stub_tts(_body: Bytes) -> Vec<u8> {
    tokio::time::sleep(TTS_LATENCY).await;
    // 1 秒的 24 kHz 16-bit 單聲道（48000 位元組）
    vec![0u8; 48_000]
}

async fn start_stub_services() -> String {
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/openapi.json", get(|| async { "{}" }))
        .route("/v1/audio/transcriptions", post(stub_asr))
        .route("/v1/audio/speech", post(stub_tts));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve stub");
    });
    format!("http://{addr}/v1")
}

/// 能量門檻的假 VAD：與實際的 Silero 行為無關，只讓每一種接法的輪次判斷一致。
struct Energy;

impl VadModel for Energy {
    fn speech_prob(&mut self, chunk: &[f32]) -> Result<f32, String> {
        let mean = chunk.iter().map(|s| s.abs()).sum::<f32>() / chunk.len() as f32;
        Ok(if mean > 0.1 { 0.9 } else { 0.0 })
    }

    fn reset(&mut self) {}
}

fn build_engine(asr_base: &str) -> Arc<Engine> {
    let asr_pool = Pool::new(Kind::Asr, &[asr_base.to_string()]).expect("asr pool");
    let tts_pool = Pool::new(Kind::Tts, &[asr_base.to_string()]).expect("tts pool");
    Arc::new(Engine::new(
        Arc::new(HttpAsr::new(asr_pool, "whisper-small")),
        Arc::new(HttpTts::new(tts_pool, "kokoro", None)),
        Arc::new(|| Box::new(Energy) as Box<dyn VadModel>),
        None,
        4,
    ))
}

/// 驅動端看到的連線：通道（inproc）或 WebSocket（ws、ws+hop）。
enum Link {
    Chan {
        tx: tokio::sync::mpsc::Sender<Frame>,
        rx: tokio::sync::mpsc::UnboundedReceiver<Frame>,
    },
    Ws(Box<WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>>),
}

/// 連線一律關閉 Nagle（見 `nodelay_tap`）。
async fn dial(url: &str) -> WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>> {
    tokio_tungstenite::connect_async_with_config(url, None, true)
        .await
        .expect("connect")
        .0
}

fn nodelay_tap(stream: &mut tokio::net::TcpStream) {
    let _ = stream.set_nodelay(true);
}

impl Link {
    async fn send_text(&mut self, value: Value) {
        match self {
            Self::Chan { tx, .. } => tx.send(Frame::Text(value.to_string())).await.expect("send"),
            Self::Ws(ws) => ws
                .send(NodeMessage::text(value.to_string()))
                .await
                .expect("send"),
        }
    }

    async fn send_binary(&mut self, bytes: Vec<u8>) {
        match self {
            Self::Chan { tx, .. } => tx.send(Frame::Binary(bytes)).await.expect("send"),
            Self::Ws(ws) => ws
                .send(NodeMessage::Binary(bytes.into()))
                .await
                .expect("send"),
        }
    }

    async fn recv(&mut self) -> Frame {
        match self {
            Self::Chan { rx, .. } => rx.recv().await.expect("node ended"),
            Self::Ws(ws) => loop {
                match ws.next().await.expect("node ended").expect("ws error") {
                    NodeMessage::Text(t) => return Frame::Text(t.as_str().to_string()),
                    NodeMessage::Binary(b) => return Frame::Binary(b.to_vec()),
                    _ => {}
                }
            },
        }
    }
}

/// 收到指定類型的文字事件為止，回傳它與收到的時間。
async fn until(link: &mut Link, kind: &str) -> (Value, Instant) {
    tokio::time::timeout(STEP_TIMEOUT, async {
        loop {
            if let Frame::Text(text) = link.recv().await {
                let event: Value = serde_json::from_str(&text).expect("json");
                if event["type"] == kind {
                    return (event, Instant::now());
                }
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {kind}"))
}

fn speech_chunk(amplitude: f32) -> Vec<u8> {
    let sample = (amplitude * 32767.0) as i16;
    std::iter::repeat_n(sample.to_le_bytes(), 512)
        .flatten()
        .collect()
}

#[derive(Default)]
struct Samples {
    asr: Vec<f64>,
    turn_ready: Vec<f64>,
    first_audio: Vec<f64>,
    reply_done: Vec<f64>,
    barge_in_heard: Vec<f64>,
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// 一輪對話：學生說話 → 辨識 → 驅動端（扮演本體）送出 AI 回覆 → 首段音訊；再做一次打斷。
async fn scenario(link: &mut Link, samples: &mut Samples) {
    link.send_text(json!({"type": "session.start", "v": 1, "language": "zh"}))
        .await;
    until(link, "session.ready").await;

    for turn in 0..(WARMUP + TURNS) {
        for _ in 0..20 {
            link.send_binary(speech_chunk(0.5)).await;
        }
        for _ in 0..45 {
            link.send_binary(vec![0u8; 1024]).await;
        }
        let (_, stopped) = until(link, "speech.stopped").await;
        let (_, transcribed) = until(link, "utterance.transcribed").await;
        let (_, ready) = until(link, "turn.ready").await;

        // 驅動端扮演本體：AI 回覆（三句，逐句合成）
        let reply_id = (turn as u32) * 2 + 1;
        link.send_text(json!({"type": "reply.start", "reply_id": reply_id}))
            .await;
        let started = Instant::now();
        link.send_text(json!({"type": "reply.text", "reply_id": reply_id, "delta": REPLY}))
            .await;
        link.send_text(json!({"type": "reply.end", "reply_id": reply_id}))
            .await;
        let first_audio = loop {
            if let Frame::Binary(_) = link.recv().await {
                break Instant::now();
            }
        };
        let (_, done) = until(link, "reply.done").await;

        // 打斷：中途取消一則長回覆，量取消到節點回報聽到字數的時間
        let cancel_id = reply_id + 1;
        link.send_text(json!({"type": "reply.start", "reply_id": cancel_id}))
            .await;
        link.send_text(json!({"type": "reply.text", "reply_id": cancel_id, "delta": REPLY}))
            .await;
        loop {
            if let Frame::Binary(_) = link.recv().await {
                break;
            }
        }
        let cancelled = Instant::now();
        link.send_text(json!({"type": "reply.cancel", "reply_id": cancel_id}))
            .await;
        until(link, "reply.heard").await;
        let heard = Instant::now();

        if turn >= WARMUP {
            samples.asr.push(ms(transcribed - stopped));
            samples.turn_ready.push(ms(ready - transcribed));
            samples.first_audio.push(ms(first_audio - started));
            samples.reply_done.push(ms(done - started));
            samples.barge_in_heard.push(ms(heard - cancelled));
        }
    }
}

fn pct(values: &[f64], p: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    if v.is_empty() {
        return f64::NAN;
    }
    let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
    v[idx]
}

fn report(mode: &str, s: &Samples) {
    let row = |name: &str, v: &[f64]| {
        format!(
            "| {mode} | {name} | {:.1} | {:.1} | {:.1} |",
            pct(v, 0.5),
            pct(v, 0.95),
            v.iter().sum::<f64>() / v.len().max(1) as f64
        )
    };
    println!("{}", row("辨識（停止說話 → 文字）", &s.asr));
    println!("{}", row("成回合（文字 → turn.ready）", &s.turn_ready));
    println!(
        "{}",
        row("首段音訊（AI 文字 → 第一個音訊）", &s.first_audio)
    );
    println!("{}", row("整則回覆（AI 文字 → reply.done）", &s.reply_done));
    println!(
        "{}",
        row("打斷（reply.cancel → 聽到字數回報）", &s.barge_in_heard)
    );
}

/// 透明轉送的 WebSocket 中繼：多一跳，模擬本體中繼節點。
async fn proxy(ws: WebSocketUpgrade, State(upstream): State<String>) -> Response {
    ws.on_upgrade(move |client| relay(client, upstream))
}

async fn relay(client: WebSocket, upstream: String) {
    let up = dial(upstream.as_str()).await;
    let (mut to_client, mut from_client) = client.split();
    let (mut to_node, mut from_node) = up.split();
    loop {
        tokio::select! {
            m = from_client.next() => match m {
                Some(Ok(AxMessage::Text(t))) => {
                    if to_node.send(NodeMessage::text(t.as_str())).await.is_err() { break; }
                }
                Some(Ok(AxMessage::Binary(b))) => {
                    if to_node.send(NodeMessage::Binary(b.to_vec().into())).await.is_err() { break; }
                }
                _ => break,
            },
            m = from_node.next() => match m {
                Some(Ok(NodeMessage::Text(t))) => {
                    if to_client.send(AxMessage::Text(t.as_str().to_string().into())).await.is_err() { break; }
                }
                Some(Ok(NodeMessage::Binary(b))) => {
                    if to_client.send(AxMessage::Binary(b.to_vec().into())).await.is_err() { break; }
                }
                _ => break,
            },
        }
    }
}

async fn serve_node(engine: Arc<Engine>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind node");
    let addr = listener.local_addr().expect("node addr");
    let listener = listener.tap_io(nodelay_tap);
    tokio::spawn(async move {
        axum::serve(listener, router(engine))
            .await
            .expect("serve node");
    });
    format!("ws://{addr}/v1/session")
}

async fn serve_proxy(upstream: String) -> String {
    let app = Router::new()
        .route("/v1/session", get(proxy))
        .with_state(upstream);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind proxy");
    let addr = listener.local_addr().expect("proxy addr");
    let listener = listener.tap_io(nodelay_tap);
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve proxy");
    });
    format!("ws://{addr}/v1/session")
}

/// 協定的翻譯成本：把音訊塊包成 base64 JSON 再解回來（本體對瀏覽器的方向），每次平均幾微秒。
fn translation_cost() -> f64 {
    let chunk = vec![7u8; 9600];
    let iterations = 20_000;
    let start = Instant::now();
    let mut sink = 0usize;
    for _ in 0..iterations {
        let event =
            json!({"type": "response.output_audio.delta", "delta": STANDARD.encode(&chunk)});
        let text = event.to_string();
        let parsed: Value = serde_json::from_str(&text).expect("json");
        sink += STANDARD
            .decode(parsed["delta"].as_str().expect("delta"))
            .expect("base64")
            .len();
    }
    std::hint::black_box(sink);
    start.elapsed().as_secs_f64() * 1_000_000.0 / iterations as f64
}

#[tokio::main]
async fn main() {
    let asr_base = start_stub_services().await;
    println!("# 語音節點延遲評估（{TURNS} 輪，暖機 {WARMUP} 輪丟棄）");
    println!();
    println!(
        "ASR 假服務 {} ms、TTS 假服務 {} ms／句（固定睡眠）。",
        ASR_LATENCY.as_millis(),
        TTS_LATENCY.as_millis()
    );
    println!();
    println!("| 接法 | 指標 | p50 (ms) | p95 (ms) | 平均 (ms) |");
    println!("| --- | --- | ---: | ---: | ---: |");

    // 1) 同程序：通道直接呼叫會話
    {
        let engine = build_engine(&asr_base);
        let (to_node, from_driver) = tokio::sync::mpsc::channel(INPUT_QUEUE_FRAMES);
        let (to_driver, from_node) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(run_session(engine, from_driver, to_driver));
        let mut link = Link::Chan {
            tx: to_node,
            rx: from_node,
        };
        let mut samples = Samples::default();
        scenario(&mut link, &mut samples).await;
        report("inproc", &samples);
    }

    // 2) 節點直連 WebSocket
    {
        let engine = build_engine(&asr_base);
        let node_url = serve_node(engine).await;
        let mut link = Link::Ws(Box::new(dial(&node_url).await));
        let mut samples = Samples::default();
        scenario(&mut link, &mut samples).await;
        report("ws", &samples);
    }

    // 3) 經一跳中繼
    {
        let engine = build_engine(&asr_base);
        let node_url = serve_node(engine).await;
        let proxy_url = serve_proxy(node_url).await;
        let mut link = Link::Ws(Box::new(dial(&proxy_url).await));
        let mut samples = Samples::default();
        scenario(&mut link, &mut samples).await;
        report("ws+hop", &samples);
    }

    println!();
    println!(
        "協定翻譯（音訊塊 base64 JSON 來回，每塊 9600 位元組）：{:.1} µs／塊",
        translation_cost()
    );
}
