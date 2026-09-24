//! Production proxy cancellation regressions; loopback fake backend, no model.
use super::*;
use crate::config::AppConfig;
use crate::engine::scheduler::RequestScheduler;
use crate::state::AppState;
use axum::{body::Body, routing::post, Router};
use std::sync::Arc;
use tokio::sync::{Notify, RwLock};
use tokio_util::sync::CancellationToken;

struct Backend {
    port: u16,
    entered: Arc<Notify>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn backend(wait_for_headers: bool) -> Backend {
    let entered = Arc::new(Notify::new());
    let signal = entered.clone();
    let handler = post(move || {
        let entered = signal.clone();
        async move {
            entered.notify_one();
            if wait_for_headers {
                std::future::pending::<()>().await;
            }
            let stream = async_stream::stream! {
                yield Ok::<_, std::io::Error>(Bytes::from_static(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"
                ));
                std::future::pending::<()>().await;
            };
            Response::builder()
                .header("content-type", "text/event-stream")
                .body(Body::from_stream(stream))
                .unwrap()
        }
    });
    let app = Router::new()
        .route("/v1/chat/completions", handler.clone())
        .route("/completion", handler);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Backend {
        port,
        entered,
        server,
    }
}

fn state() -> SharedState {
    Arc::new(RwLock::new(AppState::new(AppConfig::default()).unwrap()))
}

async fn request(
    state: SharedState,
    port: u16,
) -> (
    String,
    CancellationToken,
    Arc<RequestScheduler>,
    tokio::task::JoinHandle<Result<Response, ApiErrorResponse>>,
) {
    let scheduler = state.read().await.request_scheduler.clone();
    let permit = scheduler.acquire().await;
    let gen = begin_api_generation(&state, "test-model".into()).await;
    let id = gen.request_id.clone();
    let cancel = gen.cancel.clone();
    let task = tokio::spawn(proxy_native_multimodal_chat_completion(
        state,
        LlamaClient::new(port),
        serde_json::json!({"stream":true,"messages":[]}),
        serde_json::json!({}),
        None,
        "test-model".into(),
        ModelProfile::detect("Qwen3.8-27B"),
        gen.request_id,
        gen.cancel,
        permit,
        chrono::Utc::now().to_rfc3339(),
        std::time::Instant::now(),
        port,
        Some(4096),
    ));
    (id, cancel, scheduler, task)
}

async fn settled(state: &SharedState, id: &str, status: &str) {
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            {
                let s = state.read().await;
                if !s.generation_cancels.contains_key(id)
                    && s.live_streams
                        .iter()
                        .any(|v| v.request_id == id && v.status == status)
                {
                    assert!(!s.active_generation.as_ref().is_some_and(|g| g.id == id));
                    return;
                }
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("cancelled request must reach a terminal display state");
}

#[tokio::test]
async fn cancellation_drop_before_upstream_headers_clears_running_and_permit() {
    let backend = backend(true).await;
    let state = state();
    let (id, cancel, scheduler, task) = request(state.clone(), backend.port).await;
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        backend.entered.notified(),
    )
    .await
    .unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    settled(&state, &id, "disconnected").await;
    assert!(cancel.is_cancelled());
    assert_eq!(scheduler.snapshot().active, 0);
    assert_eq!(scheduler.snapshot().queued, 0);
}

#[tokio::test]
async fn cancellation_token_before_upstream_headers_finishes_promptly() {
    let backend = backend(true).await;
    let state = state();
    let (id, cancel, scheduler, task) = request(state.clone(), backend.port).await;
    backend.entered.notified().await;
    cancel.cancel();
    assert!(
        tokio::time::timeout(std::time::Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap()
            .is_err()
    );
    settled(&state, &id, "cancelled").await;
    assert_eq!(scheduler.snapshot().active, 0);
}

#[tokio::test]
async fn cancellation_drop_unpolled_body_still_clears_running() {
    let backend = backend(false).await;
    let state = state();
    let (id, cancel, scheduler, task) = request(state.clone(), backend.port).await;
    let response = tokio::time::timeout(std::time::Duration::from_secs(2), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    drop(response);
    settled(&state, &id, "disconnected").await;
    assert!(cancel.is_cancelled());
    assert_eq!(scheduler.snapshot().active, 0);
}

#[tokio::test]
async fn cancellation_drop_after_first_output_does_not_clear_newer_request() {
    let backend = backend(false).await;
    let state = state();
    let (id, cancel, scheduler, task) = request(state.clone(), backend.port).await;
    let response = task.await.unwrap().unwrap();
    let mut body = response.into_body().into_data_stream();
    assert!(body.next().await.unwrap().is_ok());
    let newer = begin_api_generation(&state, "other-model".into()).await;
    drop(body);
    settled(&state, &id, "disconnected").await;
    let s = state.read().await;
    assert_eq!(s.active_generation.as_ref().unwrap().id, newer.request_id);
    assert!(s.generation_cancels.contains_key(&newer.request_id));
    assert!(!newer.cancel.is_cancelled());
    assert!(cancel.is_cancelled());
    assert_eq!(scheduler.snapshot().active, 0);
}

#[tokio::test]
async fn cancellation_upstream_connection_error_does_not_leave_running() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let state = state();
    let (id, _, scheduler, task) = request(state.clone(), port).await;
    assert!(task.await.unwrap().is_err());
    settled(&state, &id, "error").await;
    assert_eq!(scheduler.snapshot().active, 0);
}

#[tokio::test]
async fn cancellation_buffered_native_and_legacy_capture_before_headers() {
    for native in [true, false] {
        let backend = backend(true).await;
        let state = state();
        let gen = begin_api_generation(&state, "test-model".into()).await;
        let id = gen.request_id.clone();
        let cancel = gen.cancel.clone();
        let task_state = state.clone();
        let port = backend.port;
        let task = tokio::spawn(async move {
            let client = LlamaClient::new(port);
            if native {
                complete_native_chat_with_live_capture(
                    &task_state,
                    &client,
                    &serde_json::json!({"messages":[]}),
                    "test-model",
                    &gen.request_id,
                    "api",
                    "test",
                    std::time::Instant::now(),
                    gen.cancel,
                    false,
                )
                .await
            } else {
                let request = CompletionRequest {
                    prompt: "hello".into(),
                    n_predict: Some(8),
                    temperature: None,
                    top_p: None,
                    top_k: None,
                    min_p: None,
                    presence_penalty: None,
                    frequency_penalty: None,
                    repeat_penalty: None,
                    seed: None,
                    stream: false,
                    stop: Vec::new(),
                    special: true,
                    image_data: Vec::new(),
                    grammar: None,
                    json_schema: None,
                };
                complete_with_live_capture(
                    &task_state,
                    &client,
                    &request,
                    "test-model",
                    &gen.request_id,
                    "api",
                    "test",
                    std::time::Instant::now(),
                    gen.cancel,
                    false,
                )
                .await
            }
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            backend.entered.notified(),
        )
        .await
        .unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        settled(&state, &id, "disconnected").await;
        assert!(cancel.is_cancelled());
    }
}
