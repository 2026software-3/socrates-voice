#![warn(clippy::print_stdout, clippy::print_stderr, clippy::unwrap_used)]

use std::sync::Arc;

use axum::serve::ListenerExt;
use socrates_voice_node::{config::Config, server};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let config = match Config::from_env(|key| std::env::var(key).ok()) {
        Ok(config) => config,
        Err(message) => {
            tracing::error!("{message}");
            std::process::exit(2);
        }
    };
    let engine = match config.build_engine() {
        Ok(engine) => Arc::new(engine),
        Err(message) => {
            tracing::error!("could not start the voice engine: {message}");
            std::process::exit(1);
        }
    };
    let listener = match tokio::net::TcpListener::bind(&config.listen).await {
        Ok(listener) => listener,
        Err(e) => {
            tracing::error!(kind = ?e.kind(), "could not bind the listen address");
            std::process::exit(1);
        }
    };
    // 關閉 Nagle：語音事件是小封包，若等延遲 ACK 會每次多停頓約 40 ms（實測見 examples/latency.rs）
    let listener = listener.tap_io(|stream| {
        let _ = stream.set_nodelay(true);
    });
    tracing::info!(max_sessions = config.max_sessions, "voice node ready");
    let shutdown = async {
        // docker stop 送 SIGTERM，終端機的 Ctrl-C 是 SIGINT
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            () = async {
                match term.as_mut() {
                    Some(term) => { term.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {}
        }
    };
    if let Err(e) = axum::serve(
        listener,
        server::router_with_token(engine, config.token.clone()),
    )
    .with_graceful_shutdown(shutdown)
    .await
    {
        tracing::error!(kind = ?e.kind(), "server stopped");
        std::process::exit(1);
    }
}
