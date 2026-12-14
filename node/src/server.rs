//! HTTP／WebSocket 服務：`GET /health`、`GET /metrics`、`GET /v1/session`（WebSocket）。
//! 設定 `VOICE_NODE_TOKEN` 時，`/metrics` 與 `/v1/session` 要求 `Authorization: Bearer <token>`；`/health` 不需要。

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use axum::{
    Json, Router,
    extract::{
        State, WebSocketUpgrade,
        ws::{Message, WebSocket},
    },
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tokio::sync::mpsc;

use crate::{
    protocol::{Frame, PROTOCOL_VERSIONS},
    session::{Engine, INPUT_QUEUE_FRAMES, run_session},
};

/// 一個訊框最大 64 KiB（本體上傳的音訊每 100 ms 約 3 KB；最大的一幀約 2 秒音訊）。
const MAX_FRAME_BYTES: usize = 64 << 10;

#[derive(Clone)]
pub struct Server {
    engine: Arc<Engine>,
    sessions: Arc<AtomicUsize>,
    token: Option<Arc<str>>,
}

/// 離開時把場次數減一。
struct SessionSlot(Arc<AtomicUsize>);

impl Drop for SessionSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub fn router(engine: Arc<Engine>) -> Router {
    router_with_token(engine, None)
}

/// `token` 為 `Some` 時，`/metrics` 與 `/v1/session` 要求相同的 bearer 密鑰（`/health` 例外）。
pub fn router_with_token(engine: Arc<Engine>, token: Option<String>) -> Router {
    let server = Server {
        engine,
        sessions: Arc::default(),
        token: token.map(Arc::from),
    };
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/session", get(session))
        .with_state(server)
}

/// 沒設定密鑰時一律放行；設定後需要 `Authorization: Bearer <token>` 且內容相符。
fn authorized(headers: &HeaderMap, token: Option<&str>) -> bool {
    let Some(expected) = token else {
        return true;
    };
    headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .is_some_and(|given| same_secret(given.as_bytes(), expected.as_bytes()))
}

/// 常數時間比較，避免從回應時間推出密鑰內容。長度不同直接視為不符。
fn same_secret(given: &[u8], expected: &[u8]) -> bool {
    let mut diff = u8::from(given.len() != expected.len());
    for (i, byte) in expected.iter().enumerate() {
        diff |= byte ^ given.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

async fn health(State(s): State<Server>) -> Json<serde_json::Value> {
    Json(json!({
        "protocol": PROTOCOL_VERSIONS,
        "ready": true,
        "sessions": s.sessions.load(Ordering::SeqCst),
        "max_sessions": s.engine.max_sessions,
    }))
}

async fn metrics(State(s): State<Server>, headers: HeaderMap) -> Response {
    if !authorized(&headers, s.token.as_deref()) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        s.engine.metrics.render(s.sessions.load(Ordering::SeqCst)),
    )
        .into_response()
}

async fn session(
    State(s): State<Server>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    // 密鑰在升級連線之前檢查，不符就回 401，連線不會建立
    if !authorized(&headers, s.token.as_deref()) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    // 場次數加一與上限檢查在同一個原子操作內，併發連線不會超過上限
    let taken = s
        .sessions
        .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
            (n < s.engine.max_sessions).then_some(n + 1)
        });
    if taken.is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, "at_capacity").into_response();
    }
    let slot = SessionSlot(s.sessions.clone());
    upgrade
        .max_message_size(MAX_FRAME_BYTES)
        .on_upgrade(move |socket| bridge(socket, s.engine, slot))
}

/// WebSocket 與會話的兩條通道互轉；會話結束就關閉連線。
async fn bridge(socket: WebSocket, engine: Arc<Engine>, _slot: SessionSlot) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    // 有界佇列：會話來不及處理時讀取端會等待，不會把對方送來的資料無限堆在記憶體裡
    let (in_tx, in_rx) = mpsc::channel::<Frame>(INPUT_QUEUE_FRAMES);
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Frame>();

    let reader = tokio::spawn(async move {
        while let Some(Ok(message)) = ws_rx.next().await {
            let frame = match message {
                Message::Text(text) => Frame::Text(text.to_string()),
                Message::Binary(bytes) => Frame::Binary(bytes.to_vec()),
                Message::Close(_) => break,
                _ => continue,
            };
            if in_tx.send(frame).await.is_err() {
                break;
            }
        }
        // in_tx 在這裡被放掉：會話的 rx 收到 None 就結束
    });
    let writer = tokio::spawn(async move {
        while let Some(frame) = out_rx.recv().await {
            let message = match frame {
                Frame::Text(text) => Message::Text(text.into()),
                Frame::Binary(bytes) => Message::Binary(bytes.into()),
            };
            if ws_tx.send(message).await.is_err() {
                return;
            }
        }
        let _ = ws_tx.send(Message::Close(None)).await;
    });

    run_session(engine, in_rx, out_tx).await;
    reader.abort();
    let _ = writer.await;
}
