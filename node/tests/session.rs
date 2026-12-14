mod common;

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use common::*;
use serde_json::json;
use socrates_voice_node::{backend::BackendError, protocol::Frame, session::AUDIO_CHUNK_BYTES};
use tokio::sync::Notify;

fn no_vad_failure() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}

fn tts() -> Arc<FakeTts> {
    FakeTts::new(48_000)
}

#[tokio::test]
async fn handshake_rejects_wrong_version_and_language() {
    for start in [
        json!({"type": "session.start", "v": 2, "language": "zh"}),
        json!({"type": "session.start", "v": 1, "language": "fr"}),
        json!({"type": "reply.start", "reply_id": 1}),
    ] {
        let mut h = Harness::connect(engine(ScriptedAsr::new(vec![]), tts(), &no_vad_failure()));
        h.send(start);
        let event = h.next_text().await;
        assert_eq!(event["type"], "error");
        assert_eq!(event["recoverable"], false);
        assert!(h.closed().await);
    }
}

#[tokio::test(start_paused = true)]
async fn a_peer_that_never_sends_session_start_is_dropped() {
    let mut h = Harness::connect(engine(ScriptedAsr::new(vec![]), tts(), &no_vad_failure()));
    assert!(h.closed().await);
}

#[tokio::test]
async fn an_utterance_is_transcribed_then_handed_over_as_one_turn() {
    let asr = ScriptedAsr::new(vec![ok("你好")]);
    let mut h = Harness::start(engine(asr, tts(), &no_vad_failure())).await;
    h.say(20).await;

    let (transcribed, before) = h.until("utterance.transcribed").await;
    assert_eq!(before, ["speech.started", "speech.stopped"]);
    assert_eq!(transcribed["text"], "你好");
    let turn = h.next_text().await;
    assert_eq!(turn, json!({"type": "turn.ready", "text": "你好"}));
}

#[tokio::test]
async fn a_noise_click_is_not_sent_to_recognition() {
    let asr = ScriptedAsr::new(vec![ok("嗨")]);
    let mut h = Harness::start(engine(asr.clone(), tts(), &no_vad_failure())).await;
    h.say(1).await;
    h.say(20).await;
    let (turn, _) = h.until("turn.ready").await;
    assert_eq!(turn["text"], "嗨");
    // 只有第二句進了辨識
    assert_eq!(asr.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_too_short_utterance_is_reported_without_asr_or_a_turn() {
    let asr = ScriptedAsr::new(vec![ok("好")]);
    let mut h = Harness::start(engine(asr.clone(), tts(), &no_vad_failure())).await;
    h.say(1).await;
    let (short, seen) = h.until("utterance.too_short").await;
    assert_eq!(short["type"], "utterance.too_short");
    // 太短不送辨識，也不送 speech.stopped（瀏覽器不會因此收到任何事件）
    assert!(!seen.contains(&"speech.stopped".to_string()), "{seen:?}");
    assert_eq!(asr.calls.load(Ordering::SeqCst), 0);
    h.say(20).await;
    let (turn, _) = h.until("turn.ready").await;
    assert_eq!(turn["text"], "好");
}

#[tokio::test]
async fn an_empty_transcript_is_discarded_without_a_turn() {
    let asr = ScriptedAsr::new(vec![ok("  "), ok("好")]);
    let mut h = Harness::start(engine(asr, tts(), &no_vad_failure())).await;
    h.say(20).await;
    let (discarded, _) = h.until("utterance.discarded").await;
    assert_eq!(discarded["reason"], "empty_transcript");
    h.say(20).await;
    let (turn, seen) = h.until("turn.ready").await;
    assert_eq!(turn["text"], "好");
    assert!(!seen.contains(&"turn.ready".to_string()));
}

#[tokio::test]
async fn a_failed_recognition_is_recoverable_and_the_session_continues() {
    let asr = ScriptedAsr::new(vec![
        failing(BackendError::ServerError),
        failing(BackendError::ServerError),
        failing(BackendError::ServerError),
        ok("再說一次"),
    ]);
    let mut h = Harness::start(engine(asr.clone(), tts(), &no_vad_failure())).await;
    h.say(20).await;
    let (error, _) = h.until("error").await;
    assert_eq!(error["code"], "asr_failed");
    assert_eq!(error["recoverable"], true);
    h.say(20).await;
    let (turn, _) = h.until("turn.ready").await;
    assert_eq!(turn["text"], "再說一次");
    // 第一句：1 次加 2 次重試
    assert_eq!(asr.calls.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn text_waits_for_the_student_to_finish_speaking_and_joins_segments() {
    let gate = Arc::new(Notify::new());
    let asr = ScriptedAsr::new(vec![gated("先說這個", &gate), ok("再說這個")]);
    let mut h = Harness::start(engine(asr, tts(), &no_vad_failure())).await;
    // 第一句說完（辨識被卡住），接著第二句開口
    h.say(20).await;
    h.until("speech.stopped").await;
    h.audio(speech(20));
    h.until("speech.started").await;
    // 第一句的辨識結果在學生仍在說話時回來：先累積，不能交出一輪
    gate.notify_one();
    let (first, _) = h.until("utterance.transcribed").await;
    assert_eq!(first["text"], "先說這個");
    h.audio(silence_to_end_turn());
    let (second, seen) = h.until("utterance.transcribed").await;
    assert_eq!(second["text"], "再說這個");
    assert!(!seen.contains(&"turn.ready".to_string()));
    let turn = h.next_text().await;
    assert_eq!(
        turn,
        json!({"type": "turn.ready", "text": "先說這個 再說這個"})
    );
}

#[tokio::test]
async fn results_are_released_in_speaking_order() {
    let gate = Arc::new(Notify::new());
    let asr = ScriptedAsr::new(vec![gated("第一", &gate), ok("第二")]);
    let mut h = Harness::start(engine(asr, tts(), &no_vad_failure())).await;
    h.say(20).await;
    h.say(20).await;
    // 第二句的辨識先完成也要等第一句
    h.until("speech.stopped").await;
    h.until("speech.stopped").await;
    gate.notify_one();
    let (a, _) = h.until("utterance.transcribed").await;
    let (b, _) = h.until("utterance.transcribed").await;
    assert_eq!(
        (a["text"].as_str(), b["text"].as_str()),
        (Some("第一"), Some("第二"))
    );
}

#[tokio::test]
async fn consecutive_vad_failures_end_the_session() {
    let fail = no_vad_failure();
    let mut h = Harness::start(engine(ScriptedAsr::new(vec![]), tts(), &fail)).await;
    fail.store(true, Ordering::SeqCst);
    for expected in [true, true, false] {
        h.audio(speech(2));
        let event = h.next_text().await;
        assert_eq!(event["code"], "vad_failed");
        assert_eq!(event["recoverable"], expected);
    }
    assert!(h.closed().await);
}

#[tokio::test]
async fn a_reply_is_split_into_sentences_and_streamed_as_prefixed_audio() {
    let tts = FakeTts::new(AUDIO_CHUNK_BYTES * 2 + 100);
    let mut h = Harness::start(engine(
        ScriptedAsr::new(vec![]),
        tts.clone(),
        &no_vad_failure(),
    ))
    .await;
    h.send(json!({"type": "reply.start", "reply_id": 7}));
    h.send(json!({"type": "reply.text", "reply_id": 7, "delta": "你好，"}));
    h.send(json!({"type": "reply.text", "reply_id": 7, "delta": "世界。再見。"}));
    h.send(json!({"type": "reply.end", "reply_id": 7}));

    let mut sizes = Vec::new();
    loop {
        match h.next().await.unwrap() {
            Frame::Binary(bytes) => {
                assert_eq!(bytes[..4], 7u32.to_be_bytes());
                sizes.push(bytes.len() - 4);
            }
            Frame::Text(text) => {
                let event: serde_json::Value = serde_json::from_str(&text).unwrap();
                assert_eq!(event, json!({"type": "reply.done", "reply_id": 7}));
                break;
            }
        }
    }
    let sentences = tts.sentences.lock().unwrap().clone();
    assert!(sentences.len() >= 2, "{sentences:?}");
    assert_eq!(
        sizes.iter().sum::<usize>(),
        sentences.len() * (AUDIO_CHUNK_BYTES * 2 + 100)
    );
    assert!(sizes.iter().all(|n| *n <= AUDIO_CHUNK_BYTES));
}

#[tokio::test]
async fn a_failed_synthesis_reports_the_reply_as_failed() {
    let tts = tts();
    tts.fail.store(true, Ordering::SeqCst);
    let mut h = Harness::start(engine(ScriptedAsr::new(vec![]), tts, &no_vad_failure())).await;
    h.send(json!({"type": "reply.start", "reply_id": 1}));
    h.send(json!({"type": "reply.text", "reply_id": 1, "delta": "好的。"}));
    h.send(json!({"type": "reply.end", "reply_id": 1}));
    let (failed, _) = h.until("reply.failed").await;
    assert_eq!(
        failed,
        json!({"type": "reply.failed", "reply_id": 1, "code": "tts_failed"})
    );
}

#[tokio::test]
async fn cancelling_stops_the_reply_and_reports_nothing_heard_when_no_audio_went_out() {
    let never = Arc::new(Notify::new());
    let tts = FakeTts::gated(48_000, &never);
    let mut h = Harness::start(engine(
        ScriptedAsr::new(vec![]),
        tts.clone(),
        &no_vad_failure(),
    ))
    .await;
    h.send(json!({"type": "reply.start", "reply_id": 3}));
    h.send(json!({"type": "reply.text", "reply_id": 3, "delta": "這句永遠合成不完。"}));
    h.send(json!({"type": "reply.cancel", "reply_id": 3}));
    let heard = h.next_text().await;
    assert_eq!(
        heard,
        json!({"type": "reply.heard", "reply_id": 3, "chars": 0})
    );
    // 取消後再開新回覆，不會收到舊回覆的任何事件
    let ok_tts_reply = |id: u32| json!({"type": "reply.start", "reply_id": id});
    h.send(ok_tts_reply(4));
    h.send(json!({"type": "reply.end", "reply_id": 4}));
    let (done, _) = h.until("reply.done").await;
    assert_eq!(done["reply_id"], 4);
}

#[tokio::test]
async fn heard_chars_follow_the_playback_position_inside_a_sentence() {
    // 一句十個字，合成 1 秒（48000 位元組）
    let mut h = Harness::start(engine(ScriptedAsr::new(vec![]), tts(), &no_vad_failure())).await;
    h.send(json!({"type": "reply.start", "reply_id": 9}));
    h.send(json!({"type": "reply.text", "reply_id": 9, "delta": "一二三四五六七八九十。"}));
    h.send(json!({"type": "reply.end", "reply_id": 9}));
    h.until("reply.done").await;

    h.send(json!({"type": "playback.position", "reply_id": 9, "played_ms": 500}));
    let heard = h.next_text().await;
    assert_eq!(heard["type"], "reply.heard");
    assert_eq!(heard["chars"], 5, "{heard}");

    // 位置回報可以重複，以最新的為準；別的回覆的位置不理會
    h.send(json!({"type": "playback.position", "reply_id": 8, "played_ms": 900}));
    h.send(json!({"type": "playback.position", "reply_id": 9, "played_ms": 1000}));
    let heard = h.next_text().await;
    assert_eq!(heard["chars"], 11);
}

#[tokio::test]
async fn unknown_events_and_garbage_are_ignored() {
    let mut h = Harness::start(engine(ScriptedAsr::new(vec![]), tts(), &no_vad_failure())).await;
    h.send(json!({"type": "from.the.future", "x": 1}));
    h.tx.try_send(Frame::Text("not json".into())).unwrap();
    h.tx.try_send(Frame::Text(r#"{"no_type": true}"#.into()))
        .unwrap();
    h.send(json!({"type": "reply.start", "reply_id": 1, "extra": "field"}));
    h.send(json!({"type": "reply.end", "reply_id": 1}));
    let (done, _) = h.until("reply.done").await;
    assert_eq!(done["reply_id"], 1);
}

#[tokio::test(start_paused = true)]
async fn a_silent_peer_is_dropped_after_the_idle_timeout() {
    let mut h = Harness::start(engine(ScriptedAsr::new(vec![]), tts(), &no_vad_failure())).await;
    assert!(h.closed().await);
}

#[tokio::test]
async fn session_end_closes_the_session() {
    let mut h = Harness::start(engine(ScriptedAsr::new(vec![]), tts(), &no_vad_failure())).await;
    h.send(json!({"type": "session.end"}));
    assert!(h.closed().await);
    h.task.await.unwrap();
}
