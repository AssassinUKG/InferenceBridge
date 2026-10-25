use std::convert::Infallible;
use std::path::PathBuf;
use std::time::Duration;

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    Json,
};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::api::errors::ApiErrorResponse;
use crate::image_generation::queue::{ImageJobEvent, ImageJobRecord, ImageQueueSnapshot};
use crate::image_generation::{image_size_presets, ImageGenerationRequest};
use crate::state::SharedState;

#[derive(Debug, Deserialize)]
pub struct ApiImageGenerationRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub quality: Option<String>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub n: Option<u32>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub reference_image: Option<Value>,
    #[serde(default)]
    pub reference_image_url: Option<String>,
    #[serde(default)]
    pub reference_strength: Option<f32>,
    #[serde(default)]
    pub visual_type: Option<String>,
    #[serde(default, rename = "async")]
    pub asynchronous: Option<bool>,
    #[serde(default)]
    pub metadata: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
pub struct ImageJobListQuery {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    correlation_id: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
pub struct ImageEventQuery {
    #[serde(default)]
    job_id: Option<String>,
}

pub async fn image_capabilities(
    State(state): State<SharedState>,
) -> Result<Json<Value>, ApiErrorResponse> {
    let (status, chat_model_loaded, blocked_reason) = {
        let app_state = state.read().await;
        (
            crate::image_generation::capability_status(
                &app_state.config.image_generation,
                app_state.image_generation_progress.clone(),
            ),
            app_state.loaded_model.is_some(),
            app_state.image_queue_blocked_reason.clone(),
        )
    };
    let snapshot = crate::commands::image::get_image_queue_snapshot(&state).await;
    let available_now = status.ready
        && blocked_reason.is_none()
        && (!chat_model_loaded || status.automatic_model_swap_enabled);
    Ok(Json(json!({
        "enabled": status.enabled,
        "ready": status.ready,
        "available_now": available_now,
        "automatic_model_swap_enabled": status.automatic_model_swap_enabled,
        "chat_model_loaded": chat_model_loaded,
        "blocked_reason": blocked_reason,
        "default_model": status.default_bundle,
        "default_quality": status.default_profile,
        "default_size": "1024x1024",
        "supported_sizes": status.size_presets.iter()
            .map(|preset| format!("{}x{}", preset.width, preset.height))
            .collect::<Vec<_>>(),
        "supported_steps": [8, 20, 30, 40, 50, 60],
        "response_formats": ["url", "b64_json"],
        "reference_images": {
            "supported": true,
            "formats": ["png", "jpeg", "webp"],
            "mode": "qwen_img2img",
            "default_strength": 0.55
        },
        "structured_visuals": {
            "diffusion_recommended": false,
            "formats": ["mermaid", "html"],
            "reason": "Use deterministic rendering for exact labels, relationships, and numeric data."
        },
        "queue": {
            "active": usize::from(snapshot.active_job.is_some()),
            "waiting": snapshot.queued_jobs.len(),
            "capacity": snapshot.capacity,
            "revision": snapshot.revision,
            "blocked_reason": snapshot.blocked_reason
        },
        "reasons": status.reasons
    })))
}

pub async fn create_image_generation(
    State(state): State<SharedState>,
    headers: HeaderMap,
    Json(mut request): Json<ApiImageGenerationRequest>,
) -> Result<Response, ApiErrorResponse> {
    if request.n.unwrap_or(1) != 1 {
        return Err(ApiErrorResponse::bad_request(
            "InferenceBridge currently supports n=1. Submit multiple queued jobs for multiple images.",
        ));
    }
    if request
        .steps
        .is_some_and(|steps| ![8, 20, 30, 40, 50, 60].contains(&steps))
    {
        return Err(ApiErrorResponse::bad_request(
            "steps must be 8, 20, 30, 40, 50, or 60",
        ));
    }
    if request
        .seed
        .is_some_and(|seed| !(0..=u32::MAX as i64).contains(&seed))
    {
        return Err(ApiErrorResponse::bad_request(
            "seed must be between 0 and 4294967295",
        ));
    }
    let response_format = request
        .response_format
        .take()
        .unwrap_or_else(|| "url".to_string())
        .trim()
        .to_ascii_lowercase();
    if !matches!(response_format.as_str(), "url" | "b64_json") {
        return Err(ApiErrorResponse::bad_request(
            "response_format must be url or b64_json",
        ));
    }
    let (width, height) = resolve_api_size(request.size.as_deref())?;
    let profile_id = resolve_api_quality(request.quality.as_deref())?;
    let reference_value = match request.reference_image_url.take() {
        Some(value) => Some(value),
        None => extract_reference_value(request.reference_image.take())?,
    };
    let reference_image = match reference_value {
        Some(value) => Some(
            crate::normalize::images::normalize_image_payload(&value)
                .await
                .map_err(ApiErrorResponse::bad_request)?,
        ),
        None => None,
    };
    if reference_image.is_some()
        && request
            .reference_strength
            .is_some_and(|value| !value.is_finite() || !(0.05..=1.0).contains(&value))
    {
        return Err(ApiErrorResponse::bad_request(
            "reference_strength must be between 0.05 and 1.0",
        ));
    }

    let metadata = request.metadata.as_ref();
    let client = metadata_string(metadata, "client")
        .or_else(|| header_string(&headers, "x-client-name"))
        .or_else(|| header_string(&headers, "user-agent"));
    let correlation_id = metadata_string(metadata, "correlation_id")
        .or_else(|| header_string(&headers, "x-correlation-id"))
        .or_else(|| header_string(&headers, "x-mauler-run-id"))
        .or_else(|| header_string(&headers, "x-mauler-request-id"));
    let idempotency_key = header_string(&headers, "idempotency-key");
    let asynchronous = request.asynchronous.unwrap_or(false)
        || header_string(&headers, "prefer")
            .is_some_and(|value| value.to_ascii_lowercase().contains("respond-async"));

    let image_request = ImageGenerationRequest {
        prompt: request.prompt,
        session_id: request.session_id,
        bundle_id: request.model,
        profile_id: Some(profile_id),
        seed: request.seed,
        width: Some(width),
        height: Some(height),
        steps: request.steps,
        cfg_scale: None,
        sampling_method: None,
        negative_prompt: request.negative_prompt,
        reference_image,
        use_attached_image: None,
        reference_strength: request.reference_strength,
        visual_type: request.visual_type,
    };
    let job = crate::commands::image::submit_api_image_job(
        state.clone(),
        image_request,
        client,
        correlation_id,
        idempotency_key,
    )
    .await
    .map_err(|error| {
        if error.contains("queue is full") {
            ApiErrorResponse::too_many_requests(error)
        } else if error.contains("disabled")
            || error.contains("not configured")
            || error.contains("does not exist")
            || error.contains("safety-locked")
            || error.contains("blocked until")
            || error.contains("restoration snapshot")
        {
            ApiErrorResponse::service_unavailable(error)
        } else {
            ApiErrorResponse::bad_request(error)
        }
    })?;

    if asynchronous {
        return Ok((StatusCode::ACCEPTED, Json(api_job_value(&job))).into_response());
    }

    let result = crate::commands::image::wait_for_api_image_job(state, &job.id)
        .await
        .map_err(|error| ApiErrorResponse::inference_failed(&error))?;
    if result.status != "completed" {
        return Err(ApiErrorResponse::inference_failed(
            result
                .error
                .as_deref()
                .unwrap_or("Image generation did not complete"),
        ));
    }
    let data = if response_format == "b64_json" {
        let path = result
            .output_path
            .as_deref()
            .ok_or_else(|| ApiErrorResponse::inference_failed("Image output is unavailable"))?;
        let bytes = tokio::fs::read(path)
            .await
            .map_err(|error| ApiErrorResponse::inference_failed(&error.to_string()))?;
        json!({ "b64_json": base64::engine::general_purpose::STANDARD.encode(bytes) })
    } else {
        json!({ "url": image_content_url(&job.id) })
    };
    Ok(Json(json!({
        "created": chrono::Utc::now().timestamp(),
        "data": [data],
        "id": job.id,
        "metadata": api_result_metadata(&result)
    }))
    .into_response())
}

pub async fn list_image_generations(
    State(state): State<SharedState>,
    Query(query): Query<ImageJobListQuery>,
) -> Json<Value> {
    let snapshot = crate::commands::image::get_image_queue_snapshot(&state).await;
    let statuses = query.status.as_deref().map(|value| {
        value
            .split(',')
            .map(|part| part.trim().to_ascii_lowercase())
            .collect::<Vec<_>>()
    });
    let matches = |record: &ImageJobRecord| {
        statuses
            .as_ref()
            .is_none_or(|statuses| statuses.contains(&record.status.to_ascii_lowercase()))
            && query
                .correlation_id
                .as_deref()
                .is_none_or(|correlation_id| {
                    record.correlation_id.as_deref() == Some(correlation_id)
                })
    };
    let active_job = snapshot
        .active_job
        .as_ref()
        .filter(|record| matches(record))
        .map(api_job_value);
    let queued_jobs = snapshot
        .queued_jobs
        .iter()
        .filter(|record| matches(record))
        .map(api_job_value)
        .collect::<Vec<_>>();
    let recent_jobs = snapshot
        .recent_jobs
        .iter()
        .filter(|record| matches(record))
        .map(api_job_value)
        .collect::<Vec<_>>();
    let data = active_job
        .iter()
        .cloned()
        .chain(queued_jobs.iter().cloned())
        .chain(recent_jobs.iter().cloned())
        .collect::<Vec<_>>();
    Json(json!({
        "object": "list",
        "revision": snapshot.revision,
        "capacity": snapshot.capacity,
        "blocked_reason": snapshot.blocked_reason,
        "active_job": active_job,
        "queued_jobs": queued_jobs,
        "recent_jobs": recent_jobs,
        "data": data
    }))
}

pub async fn get_image_generation(
    State(state): State<SharedState>,
    Path(job_id): Path<String>,
) -> Result<Json<Value>, ApiErrorResponse> {
    let job = crate::commands::image::get_image_job(&state, &job_id)
        .await
        .ok_or_else(|| ApiErrorResponse::not_found(format!("Unknown image job: {job_id}")))?;
    Ok(Json(api_job_value(&job)))
}

pub async fn cancel_image_generation(
    State(state): State<SharedState>,
    Path(job_id): Path<String>,
) -> Result<Json<Value>, ApiErrorResponse> {
    let job = crate::commands::image::cancel_image_job_inner(state, &job_id)
        .await
        .map_err(ApiErrorResponse::not_found)?;
    Ok(Json(api_job_value(&job)))
}

pub async fn get_image_content(
    State(state): State<SharedState>,
    Path(job_id): Path<String>,
) -> Result<Response, ApiErrorResponse> {
    let job = crate::commands::image::get_image_job(&state, &job_id)
        .await
        .ok_or_else(|| ApiErrorResponse::not_found(format!("Unknown image job: {job_id}")))?;
    let result = job
        .result
        .ok_or_else(|| ApiErrorResponse::bad_request("Image job is not complete"))?;
    if result.status != "completed" {
        return Err(ApiErrorResponse::bad_request(
            "Image job did not produce an output",
        ));
    }
    let output_path = result
        .output_path
        .map(PathBuf::from)
        .ok_or_else(|| ApiErrorResponse::not_found("Generated image is unavailable"))?;
    let output_root = {
        let app_state = state.read().await;
        crate::image_generation::configured_output_dir(&app_state.config.image_generation)
    };
    let canonical_root = tokio::fs::canonicalize(output_root)
        .await
        .map_err(|error| ApiErrorResponse::not_found(error.to_string()))?;
    let canonical_path = tokio::fs::canonicalize(output_path)
        .await
        .map_err(|error| ApiErrorResponse::not_found(error.to_string()))?;
    if !canonical_path.starts_with(&canonical_root)
        || canonical_path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_none_or(|extension| !extension.eq_ignore_ascii_case("png"))
    {
        return Err(ApiErrorResponse::not_found(
            "Generated image is outside the configured output folder",
        ));
    }
    let bytes = tokio::fs::read(canonical_path)
        .await
        .map_err(|error| ApiErrorResponse::not_found(error.to_string()))?;
    let mut response = bytes.into_response();
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("image/png"),
    );
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("private, max-age=31536000, immutable"),
    );
    response.headers_mut().insert(
        axum::http::header::CONTENT_DISPOSITION,
        HeaderValue::from_str(&format!("inline; filename=\"{job_id}.png\""))
            .unwrap_or_else(|_| HeaderValue::from_static("inline")),
    );
    Ok(response)
}

pub async fn image_events(
    State(state): State<SharedState>,
    Query(query): Query<ImageEventQuery>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let mut receiver = crate::commands::image::subscribe_image_job_events(&state).await;
    let initial = crate::commands::image::get_image_queue_snapshot(&state).await;
    let job_id = query.job_id;
    let stream = async_stream::stream! {
        yield Ok(sse_event("snapshot", initial.revision, &snapshot_payload(&initial, job_id.as_deref())));
        loop {
            match receiver.recv().await {
                Ok(event) => {
                    yield Ok(sse_event(
                        &event.kind,
                        event.revision,
                        &event_payload(&event, job_id.as_deref()),
                    ));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    let snapshot = crate::commands::image::get_image_queue_snapshot(&state).await;
                    yield Ok(sse_event(
                        "snapshot",
                        snapshot.revision,
                        &snapshot_payload(&snapshot, job_id.as_deref()),
                    ));
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    };
    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("heartbeat"),
    )
}

fn resolve_api_size(size: Option<&str>) -> Result<(u32, u32), ApiErrorResponse> {
    let size = size.unwrap_or("1024x1024").trim().to_ascii_lowercase();
    let preset = image_size_presets()
        .into_iter()
        .find(|preset| {
            format!("{}x{}", preset.width, preset.height) == size || preset.id == size
        })
        .ok_or_else(|| {
            ApiErrorResponse::bad_request(format!(
                "Unsupported image size `{size}`. Use a size returned by GET /v1/images/capabilities."
            ))
        })?;
    Ok((preset.width, preset.height))
}

fn resolve_api_quality(quality: Option<&str>) -> Result<String, ApiErrorResponse> {
    match quality
        .unwrap_or("quality")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "quality" | "standard" | "auto" => Ok("quality".to_string()),
        "max_quality" | "hd" | "high" => Ok("max_quality".to_string()),
        "preview" | "low" => Ok("preview".to_string()),
        other => Err(ApiErrorResponse::bad_request(format!(
            "Unsupported image quality `{other}`. Use preview, quality, or max_quality."
        ))),
    }
}

fn extract_reference_value(value: Option<Value>) -> Result<Option<String>, ApiErrorResponse> {
    let Some(value) = value else {
        return Ok(None);
    };
    if let Some(value) = value.as_str() {
        return Ok(Some(value.to_string()));
    }
    let object = value.as_object().ok_or_else(|| {
        ApiErrorResponse::bad_request(
            "reference_image must be a base64/data URL string or an object with url or b64_json",
        )
    })?;
    let extracted = object
        .get("url")
        .or_else(|| object.get("b64_json"))
        .and_then(Value::as_str)
        .map(str::to_string);
    if extracted.is_none() {
        return Err(ApiErrorResponse::bad_request(
            "reference_image object must contain a string url or b64_json field",
        ));
    }
    Ok(extracted)
}

fn metadata_string(metadata: Option<&Value>, key: &str) -> Option<String> {
    metadata?
        .get(key)?
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn header_string(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn image_content_url(job_id: &str) -> String {
    format!("/v1/images/generations/{job_id}/content")
}

fn api_result_metadata(result: &crate::image_generation::ImageGenerationResult) -> Value {
    json!({
        "model": result.bundle_id,
        "model_name": result.bundle_name,
        "quantization": result.quantization,
        "profile": result.profile_id,
        "width": result.width,
        "height": result.height,
        "steps": result.steps,
        "seed": result.seed,
        "cfg_scale": result.cfg_scale,
        "sampler": result.sampling_method,
        "reference_image_used": result.reference_image_used,
        "reference_strength": result.reference_strength,
        "visual_type": result.visual_type,
        "render_time_seconds": result.elapsed_seconds,
        "file_size_bytes": result.file_size_bytes,
        "chat_restore_required": result.chat_restore_required,
        "chat_restore_status": result.chat_restore_status
    })
}

fn api_job_value(record: &ImageJobRecord) -> Value {
    let result = record.result.as_ref().map(|result| {
        json!({
            "url": result.output_path.as_ref().map(|_| image_content_url(&record.id)),
            "model": result.bundle_id,
            "model_name": result.bundle_name,
            "quantization": result.quantization,
            "profile": result.profile_id,
            "width": result.width,
            "height": result.height,
            "steps": result.steps,
            "seed": result.seed,
            "cfg_scale": result.cfg_scale,
            "sampler": result.sampling_method,
            "reference_image_used": result.reference_image_used,
            "reference_strength": result.reference_strength,
            "visual_type": result.visual_type,
            "file_size_bytes": result.file_size_bytes,
            "chat_restore_required": result.chat_restore_required,
            "chat_restore_status": result.chat_restore_status
        })
    });
    json!({
        "id": record.id,
        "object": "image.generation.job",
        "status": record.status,
        "queue_position": record.queue_position,
        "jobs_ahead": record.jobs_ahead,
        "stage": record.stage,
        "message": record.message,
        "source": record.source,
        "client": record.client,
        "correlation_id": record.correlation_id,
        "session_id": record.session_id,
        "prompt": record.prompt,
        "has_reference_image": record.has_reference_image,
        "model": record.bundle_id,
        "profile": record.profile_id,
        "width": record.width,
        "height": record.height,
        "seed": record.seed,
        "cfg_scale": record.cfg_scale,
        "sampler": record.sampling_method,
        "reference_strength": record.reference_strength,
        "visual_type": record.visual_type,
        "progress": record.progress,
        "current_step": record.current_step,
        "total_steps": record.total_steps,
        "elapsed_seconds": record.elapsed_seconds,
        "eta_seconds": record.eta_seconds,
        "created_at": record.created_at,
        "started_at": record.started_at,
        "updated_at": record.updated_at,
        "done": record.done,
        "error": record.error,
        "chat_restore_required": record.chat_restore_required,
        "chat_restore_status": record.chat_restore_status,
        "result": result,
        "status_url": format!("/v1/images/generations/{}", record.id),
        "events_url": format!("/v1/images/events?job_id={}", record.id),
        "cancel_url": format!("/v1/images/generations/{}", record.id)
    })
}

fn snapshot_payload(snapshot: &ImageQueueSnapshot, job_id: Option<&str>) -> Value {
    match job_id {
        Some(job_id) => snapshot
            .active_job
            .iter()
            .chain(snapshot.queued_jobs.iter())
            .chain(snapshot.recent_jobs.iter())
            .find(|record| record.id == job_id)
            .map(api_job_value)
            .unwrap_or_else(|| json!({ "id": job_id, "status": "unknown" })),
        None => json!({
            "revision": snapshot.revision,
            "capacity": snapshot.capacity,
            "blocked_reason": snapshot.blocked_reason,
            "active_job": snapshot.active_job.as_ref().map(api_job_value),
            "queued_jobs": snapshot.queued_jobs.iter().map(api_job_value).collect::<Vec<_>>(),
            "recent_jobs": snapshot.recent_jobs.iter().map(api_job_value).collect::<Vec<_>>()
        }),
    }
}

fn event_payload(event: &ImageJobEvent, job_id: Option<&str>) -> Value {
    match job_id {
        Some(job_id) => snapshot_payload(&event.snapshot, Some(job_id)),
        None => json!({
            "revision": event.revision,
            "kind": event.kind,
            "job": event.job.as_ref().map(api_job_value),
            "queue": snapshot_payload(&event.snapshot, None)
        }),
    }
}

fn sse_event(kind: &str, revision: u64, payload: &Value) -> Event {
    Event::default()
        .event(kind)
        .id(revision.to_string())
        .json_data(payload)
        .unwrap_or_else(|_| Event::default().event("error").data("{}"))
}

#[cfg(test)]
mod tests {
    use super::{
        api_job_value, extract_reference_value, resolve_api_quality, resolve_api_size,
        snapshot_payload,
    };
    use crate::image_generation::queue::{ImageJobRecord, ImageQueueSnapshot};
    use crate::image_generation::{ImageGenerationRequest, ImageGenerationResult};
    use serde_json::json;

    fn request(prompt: &str) -> ImageGenerationRequest {
        ImageGenerationRequest {
            prompt: prompt.to_string(),
            session_id: Some("chat-1".to_string()),
            bundle_id: Some("qwen-image-2512-q6".to_string()),
            profile_id: Some("quality".to_string()),
            seed: Some(7),
            width: Some(1024),
            height: Some(1024),
            steps: Some(50),
            cfg_scale: Some(2.5),
            sampling_method: Some("euler".to_string()),
            negative_prompt: None,
            reference_image: None,
            use_attached_image: None,
            reference_strength: None,
            visual_type: Some("image".to_string()),
        }
    }

    fn queued(id: &str) -> ImageJobRecord {
        ImageJobRecord::queued(
            id.to_string(),
            &request(id),
            "api".to_string(),
            Some("mauler".to_string()),
            Some("project:one".to_string()),
            Some(format!("retry-{id}")),
        )
    }

    #[test]
    fn accepts_supported_image_sizes_and_quality_aliases() {
        assert_eq!(resolve_api_size(Some("1024x1024")).unwrap(), (1024, 1024));
        assert_eq!(resolve_api_size(Some("widescreen")).unwrap(), (2048, 1152));
        assert_eq!(resolve_api_quality(Some("hd")).unwrap(), "max_quality");
        assert!(resolve_api_size(Some("1000x1000")).is_err());
    }

    #[test]
    fn reads_string_and_object_reference_images() {
        assert_eq!(
            extract_reference_value(Some(json!("data:image/png;base64,AAAA"))).unwrap(),
            Some("data:image/png;base64,AAAA".to_string())
        );
        assert_eq!(
            extract_reference_value(Some(json!({"url": "https://example.test/ref.png"}))).unwrap(),
            Some("https://example.test/ref.png".to_string())
        );
        assert!(extract_reference_value(Some(json!({}))).is_err());
    }

    #[test]
    fn public_job_view_never_exposes_the_local_output_path() {
        let mut job = queued("job-1");
        job.finish(ImageGenerationResult {
            job_id: job.id.clone(),
            status: "completed".to_string(),
            bundle_id: "qwen-image-2512-q6".to_string(),
            bundle_name: "Qwen Image 2512".to_string(),
            quantization: "Q6_K".to_string(),
            profile_id: "quality".to_string(),
            prompt: "job-1".to_string(),
            negative_prompt: None,
            seed: 7,
            width: 1024,
            height: 1024,
            steps: 50,
            cfg_scale: 2.5,
            sampling_method: "euler".to_string(),
            reference_image_used: false,
            reference_strength: None,
            visual_type: "image".to_string(),
            elapsed_seconds: 180.0,
            file_size_bytes: Some(2_000_000),
            output_path: Some(r"C:\private\images\job-1.png".to_string()),
            error: None,
            chat_restore_required: true,
            chat_restore_status: "restored".to_string(),
        });

        let value = api_job_value(&job);
        let serialized = value.to_string();
        assert!(!serialized.contains(r"C:\private"));
        assert_eq!(
            value["result"]["url"],
            "/v1/images/generations/job-1/content"
        );
        assert_eq!(value["width"], 1024);
        assert_eq!(value["chat_restore_status"], "restored");
    }

    #[test]
    fn queue_snapshot_payload_preserves_fifo_order_and_block_state() {
        let mut first = queued("first");
        first.queue_position = 1;
        let mut second = queued("second");
        second.queue_position = 2;
        let snapshot = ImageQueueSnapshot {
            revision: 9,
            capacity: 4,
            blocked_reason: Some("restore failed".to_string()),
            active_job: None,
            queued_jobs: vec![first, second],
            recent_jobs: Vec::new(),
        };

        let payload = snapshot_payload(&snapshot, None);
        assert_eq!(payload["queued_jobs"][0]["id"], "first");
        assert_eq!(payload["queued_jobs"][1]["id"], "second");
        assert_eq!(payload["blocked_reason"], "restore failed");
    }
}
