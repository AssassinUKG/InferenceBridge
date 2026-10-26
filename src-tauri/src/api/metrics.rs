use crate::state::{cancel_all_generations, cancel_generation_for_request, SharedState};
use axum::extract::{Path, State};
use axum::http::header;
use axum::response::{IntoResponse, Json, Response};

#[derive(serde::Serialize)]
pub struct MetricsResponse {
    pub model: Option<String>,
    pub model_load_state: String,
    pub context_size: Option<u32>,
    pub last_load_duration_ms: Option<u64>,
    pub last_inference: Option<crate::state::RuntimePerformanceMetrics>,
    pub cumulative: crate::state::CumulativeMetrics,
    pub process_state: String,
    pub uptime_secs: u64,
}

pub async fn get_metrics(State(state): State<SharedState>) -> Json<MetricsResponse> {
    let s = state.read().await;

    let process_state = format!("{:?}", s.process.state());
    let context_size = s
        .model_stats
        .as_ref()
        .map(|st| st.context_size)
        .filter(|v| *v > 0);
    let model_load_state = match &s.model_load_state {
        crate::state::ModelLoadState::Idle => "idle".to_string(),
        crate::state::ModelLoadState::Loading => "loading".to_string(),
        crate::state::ModelLoadState::Swapping => "swapping".to_string(),
        crate::state::ModelLoadState::Unloading => "unloading".to_string(),
        crate::state::ModelLoadState::Loaded => "loaded".to_string(),
        crate::state::ModelLoadState::Error(e) => format!("error: {e}"),
    };

    Json(MetricsResponse {
        model: s.loaded_model.clone(),
        model_load_state,
        context_size,
        last_load_duration_ms: s.last_startup_duration_ms,
        last_inference: s.last_generation_metrics.clone(),
        cumulative: s.cumulative_metrics.clone(),
        process_state,
        uptime_secs: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    })
}

fn prometheus_escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Prometheus-compatible metrics for Grafana, VictoriaMetrics, or a local
/// OpenTelemetry Collector Prometheus receiver. This deliberately uses a
/// stable low-cardinality model label and keeps per-request IDs out of labels.
pub async fn get_prometheus_metrics(State(state): State<SharedState>) -> Response {
    let s = state.read().await;
    let model = prometheus_escape(s.loaded_model.as_deref().unwrap_or("none"));
    let process_running = u8::from(matches!(
        s.process.state(),
        crate::engine::process::ProcessState::Running
    ));
    let active = u8::from(s.active_generation.is_some());
    let context_size = s
        .model_stats
        .as_ref()
        .map(|stats| stats.context_size)
        .or_else(|| {
            s.last_launch_preview
                .as_ref()
                .and_then(|preview| preview.context_size)
        })
        .unwrap_or(0);
    let last = s.last_generation_metrics.as_ref();
    let decode_rate = last
        .and_then(|metrics| metrics.decode_tokens_per_second)
        .unwrap_or(0.0);
    let prompt_rate = last
        .and_then(|metrics| metrics.prompt_tokens_per_second)
        .unwrap_or(0.0);
    let latency = last
        .map(|metrics| metrics.elapsed_ms as f64 / 1_000.0)
        .unwrap_or(0.0);
    let body = format!(
        "# HELP inference_bridge_up Whether the managed llama.cpp runtime is running.\n\
# TYPE inference_bridge_up gauge\n\
inference_bridge_up{{model=\"{model}\"}} {process_running}\n\
# HELP inference_bridge_generation_active Whether an inference request is active.\n\
# TYPE inference_bridge_generation_active gauge\n\
inference_bridge_generation_active{{model=\"{model}\"}} {active}\n\
# HELP inference_bridge_context_capacity_tokens Active launch context capacity.\n\
# TYPE inference_bridge_context_capacity_tokens gauge\n\
inference_bridge_context_capacity_tokens{{model=\"{model}\"}} {context_size}\n\
# HELP inference_bridge_requests_total Requests accepted by InferenceBridge.\n\
# TYPE inference_bridge_requests_total counter\n\
inference_bridge_requests_total {}\n\
# HELP inference_bridge_errors_total Requests ending in error.\n\
# TYPE inference_bridge_errors_total counter\n\
inference_bridge_errors_total {}\n\
# HELP inference_bridge_cancellations_total Cancelled requests.\n\
# TYPE inference_bridge_cancellations_total counter\n\
inference_bridge_cancellations_total {}\n\
# HELP inference_bridge_model_loads_total Managed model loads.\n\
# TYPE inference_bridge_model_loads_total counter\n\
inference_bridge_model_loads_total {}\n\
# HELP inference_bridge_model_unloads_total Managed model unloads.\n\
# TYPE inference_bridge_model_unloads_total counter\n\
inference_bridge_model_unloads_total {}\n\
# HELP inference_bridge_backend_restarts_total Managed backend restarts.\n\
# TYPE inference_bridge_backend_restarts_total counter\n\
inference_bridge_backend_restarts_total {}\n\
# HELP inference_bridge_last_decode_tokens_per_second Decode throughput for the last completed request.\n\
# TYPE inference_bridge_last_decode_tokens_per_second gauge\n\
inference_bridge_last_decode_tokens_per_second{{model=\"{model}\"}} {decode_rate}\n\
# HELP inference_bridge_last_prompt_tokens_per_second Prompt processing throughput for the last completed request.\n\
# TYPE inference_bridge_last_prompt_tokens_per_second gauge\n\
inference_bridge_last_prompt_tokens_per_second{{model=\"{model}\"}} {prompt_rate}\n\
# HELP inference_bridge_last_request_duration_seconds End-to-end duration of the last completed request.\n\
# TYPE inference_bridge_last_request_duration_seconds gauge\n\
inference_bridge_last_request_duration_seconds{{model=\"{model}\"}} {latency}\n",
        s.cumulative_metrics.total_requests,
        s.cumulative_metrics.total_errors,
        s.cumulative_metrics.total_cancellations,
        s.cumulative_metrics.total_model_loads,
        s.cumulative_metrics.total_model_unloads,
        s.cumulative_metrics.backend_restart_count,
    );
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

#[derive(serde::Serialize)]
pub struct CancelResponse {
    pub cancelled: bool,
    pub message: String,
}

pub async fn cancel_inference(State(state): State<SharedState>) -> Json<CancelResponse> {
    let count = cancel_all_generations(&state).await;

    if count > 0 {
        tracing::info!(count, "Active inference cancelled via API");
        Json(CancelResponse {
            cancelled: true,
            message: format!("Cancelled {count} active inference request(s)"),
        })
    } else {
        Json(CancelResponse {
            cancelled: false,
            message: "No active inference request to cancel".to_string(),
        })
    }
}

pub async fn cancel_inference_request(
    State(state): State<SharedState>,
    Path(request_id): Path<String>,
) -> Json<CancelResponse> {
    let cancelled = cancel_generation_for_request(&state, &request_id).await;
    if cancelled {
        tracing::info!(request_id, "Inference request cancelled via API");
        Json(CancelResponse {
            cancelled: true,
            message: "Cancelled inference request".to_string(),
        })
    } else {
        Json(CancelResponse {
            cancelled: false,
            message: "Request is not active or does not exist".to_string(),
        })
    }
}
