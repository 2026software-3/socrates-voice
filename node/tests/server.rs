//! 透過真的 WebSocket 連線測節點服務（迴路位址）。

mod common;

use std::sync::{Arc, atomic::AtomicBool};

use common::*;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use socrates_voice_node::server::router_with_token;
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Message, client::IntoClientRequest, http::header::AUTHORIZATION},
};

async fn serve(max_sessions: usize) -> String {
    serve_with_token(max_sessions, None).await
}

async fn serve_with_token(max_sessions: usize, token: Option<&str>) -> String {
    let mut engine = engine(
        ScriptedAsr::new(vec![ok("你好")]),
        FakeTts::new(48_000),
        &Arc::new(AtomicBool::new(false)),
    );
    engine.max_sessions = max_sessions;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = router_with_token(Arc::new(engine), token.map(str::to_string));
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr.to_string()
}

async fn get_json(addr: &str, path: &str) -> Value {
    reqwest::get(format!("http://{addr}{path}"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap()
}

#[tokio::test]
async fn health_advertises_protocol_versions_and_capacity() {
    let addr = serve(2).await;
    let health = get_json(&addr, "/health").await;
    assert_eq!(
        health,
        json!({"protocol": [1], "ready": true, "sessions": 0, "max_sessions": 2})
    );
}

#[tokio::test]
async fn a_full_exchange_over_a_real_websocket() {
    let addr = serve(2).await;
    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/session"))
        .await
        .unwrap();
    ws.send(Message::Text(
        json!({"type": "session.start", "v": 1, "language": "zh"})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    let ready = ws.next().await.unwrap().unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(ready.to_text().unwrap()).unwrap()["type"],
        "session.ready"
    );
    assert_eq!(get_json(&addr, "/health").await["sessions"], 1);

    ws.send(Message::Binary(speech(20).into())).await.unwrap();
    ws.send(Message::Binary(silence_to_end_turn().into()))
        .await
        .unwrap();
    let mut turn = None;
    while let Some(Ok(message)) = ws.next().await {
        if let Message::Text(text) = message {
            let event: Value = serde_json::from_str(&text).unwrap();
            if event["type"] == "turn.ready" {
                turn = Some(event);
                break;
            }
        }
    }
    assert_eq!(turn.unwrap()["text"], "你好");

    // 回覆音訊以二進位傳回，帶 reply_id 前綴
    for event in [
        json!({"type": "reply.start", "reply_id": 5}),
        json!({"type": "reply.text", "reply_id": 5, "delta": "好。"}),
        json!({"type": "reply.end", "reply_id": 5}),
    ] {
        ws.send(Message::Text(event.to_string().into()))
            .await
            .unwrap();
    }
    let mut audio_bytes = 0;
    loop {
        match ws.next().await.unwrap().unwrap() {
            Message::Binary(bytes) => {
                assert_eq!(bytes[..4], 5u32.to_be_bytes());
                audio_bytes += bytes.len() - 4;
            }
            Message::Text(text) if text.contains("reply.done") => break,
            _ => {}
        }
    }
    assert_eq!(audio_bytes, 48_000);

    ws.send(Message::Text(
        json!({"type": "session.end"}).to_string().into(),
    ))
    .await
    .unwrap();
    while let Some(Ok(message)) = ws.next().await {
        if matches!(message, Message::Close(_)) {
            break;
        }
    }
    let metrics = reqwest::get(format!("http://{addr}/metrics"))
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    // 漏斗由本體依節點事件彙總，節點自己的 /metrics 不再重複計算
    assert!(!metrics.contains("funnel_total"), "{metrics}");
    assert!(
        metrics.contains("socrates_voice_node_sessions"),
        "{metrics}"
    );
}

#[tokio::test]
async fn a_token_guards_the_session_and_metrics_but_not_health() {
    let addr = serve_with_token(2, Some("s3cret")).await;
    let client = reqwest::Client::new();
    let health = client
        .get(format!("http://{addr}/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(health.status(), 200);

    let metrics_url = format!("http://{addr}/metrics");
    let status = |auth: Option<&'static str>| {
        let mut request = client.get(&metrics_url);
        if let Some(token) = auth {
            request = request.bearer_auth(token);
        }
        request
    };
    assert_eq!(status(None).send().await.unwrap().status(), 401);
    assert_eq!(status(Some("nope")).send().await.unwrap().status(), 401);
    assert_eq!(status(Some("s3cret")).send().await.unwrap().status(), 200);

    let url = format!("ws://{addr}/v1/session");
    match connect_async(url.as_str()).await {
        Err(tokio_tungstenite::tungstenite::Error::Http(res)) => assert_eq!(res.status(), 401),
        other => panic!("expected an HTTP 401, got {:?}", other.map(|_| ())),
    }
    let mut wrong = url.as_str().into_client_request().unwrap();
    wrong
        .headers_mut()
        .insert(AUTHORIZATION, "Bearer nope".parse().unwrap());
    match connect_async(wrong).await {
        Err(tokio_tungstenite::tungstenite::Error::Http(res)) => assert_eq!(res.status(), 401),
        other => panic!("expected an HTTP 401, got {:?}", other.map(|_| ())),
    }
    let mut right = url.as_str().into_client_request().unwrap();
    right
        .headers_mut()
        .insert(AUTHORIZATION, "Bearer s3cret".parse().unwrap());
    let (mut ws, _) = connect_async(right).await.unwrap();
    ws.close(None).await.unwrap();
}

#[tokio::test]
async fn a_full_node_refuses_new_sessions_with_503_and_frees_the_slot_on_close() {
    let addr = serve(1).await;
    let (mut first, _) = connect_async(format!("ws://{addr}/v1/session"))
        .await
        .unwrap();
    let refused = connect_async(format!("ws://{addr}/v1/session")).await;
    match refused {
        Err(tokio_tungstenite::tungstenite::Error::Http(res)) => assert_eq!(res.status(), 503),
        other => panic!("expected an HTTP 503, got {:?}", other.map(|_| ())),
    }
    first.close(None).await.unwrap();
    // 關閉之後名額要放回來；等到 /health 回報 0 場
    loop {
        if get_json(&addr, "/health").await["sessions"] == 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    connect_async(format!("ws://{addr}/v1/session"))
        .await
        .unwrap();
}
