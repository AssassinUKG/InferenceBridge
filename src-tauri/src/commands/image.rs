use std::path::PathBuf;
use std::time::{Duration, Instant};

use base64::Engine as _;
use tauri::Emitter;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::gpu_ownership::GpuWorkload;
use crate::image_generation::queue::{
    persist_queue_snapshot, recompute_queue_positions, request_cancel_all_image_jobs,
    trim_terminal_history, ImageJobEvent, ImageJobRecord, ImageQueueSnapshot, QueuedImageWork,
};
use crate::image_generation::{
    build_preview, capability_status, configured_output_dir, output_png_dimensions, resolve_job,
    resolve_job_with_reference, ImageGenerationCapabilityStatus, ImageGenerationPreview,
    ImageGenerationProgress, ImageGenerationRequest, ImageGenerationResult, NativeProgressParser,
    ResolvedImageJob,
};
use crate::state::SharedState;

const LOG_TAIL_BYTES: usize = 128 * 1024;
const PROCESS_POLL_INTERVAL: Duration = Duration::from_millis(100);
const MAX_REFERENCE_IMAGE_BYTES: usize = 15 * 1024 * 1024;

#[derive(Debug, Clone, serde::Serialize)]
pub struct DetectedImageLabSetup {
    pub runner_path: String,
    pub transformer_path: String,
    pub text_encoder_path: String,
    pub vision_encoder_path: String,
    pub vae_path: String,
    pub output_dir: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ImageSwapCertificationScenario {
    pub name: String,
    pub passed: bool,
    pub outcome: String,
    pub duration_seconds: f64,
    pub chat_restored: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ImageSwapCertificationReport {
    pub certified: bool,
    pub gate_enabled: bool,
    pub model_name: String,
    pub runner_path: String,
    pub started_at: String,
    pub finished_at: String,
    pub elapsed_seconds: f64,
    pub scenarios: Vec<ImageSwapCertificationScenario>,
    pub error: Option<String>,
}

#[tauri::command]
pub async fn detect_image_lab_setup(
    state: tauri::State<'_, SharedState>,
) -> Result<DetectedImageLabSetup, String> {
    let mut search_roots = Vec::new();
    if let Ok(current_dir) = std::env::current_dir() {
        search_roots.push(current_dir);
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(parent) = executable.parent() {
            search_roots.push(parent.to_path_buf());
        }
    }
    let candidates = search_roots
        .iter()
        .flat_map(|root| root.ancestors())
        .map(|ancestor| ancestor.join("image-gen-lab"))
        .collect::<Vec<_>>();
    let lab_root = candidates
        .into_iter()
        .find(|candidate| candidate.is_dir())
        .ok_or_else(|| "The tested image-gen-lab folder was not found".to_string())?;
    let runtime_root = lab_root.join("artifacts").join("runtime");
    let models_root = lab_root
        .join("artifacts")
        .join("models")
        .join("qwen-image-2.1");
    let configured_runner = {
        let app_state = state.read().await;
        app_state.config.image_generation.runner_path.clone()
    };
    let runner_path = crate::image_generation::select_image_runner(
        &runtime_root,
        &configured_runner,
    )
    .ok_or_else(|| {
        "No configured or certified sd-cli.exe runtime was found; select a tested runner manually"
            .to_string()
    })?;
    let transformer_path = models_root.join("qwen-image-2.1-Q4_K_M.gguf");
    let text_encoder_path = models_root.join("Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf");
    let vision_encoder_path = models_root.join("mmproj-F16.gguf");
    let vae_path = models_root
        .join("vae")
        .join("qwen_image_2.1_vae_bf16.safetensors");
    for (label, path) in [
        ("Qwen-Image transformer", &transformer_path),
        ("Qwen text encoder", &text_encoder_path),
        ("Qwen vision projector", &vision_encoder_path),
        ("Qwen-Image 2.1 VAE", &vae_path),
    ] {
        if !path.is_file() {
            return Err(format!("{label} was not found at {}", path.display()));
        }
    }
    Ok(DetectedImageLabSetup {
        runner_path: runner_path.to_string_lossy().to_string(),
        transformer_path: transformer_path.to_string_lossy().to_string(),
        text_encoder_path: text_encoder_path.to_string_lossy().to_string(),
        vision_encoder_path: vision_encoder_path.to_string_lossy().to_string(),
        vae_path: vae_path.to_string_lossy().to_string(),
        output_dir: lab_root
            .join("ib-generated-images")
            .to_string_lossy()
            .to_string(),
    })
}

#[tauri::command]
pub async fn get_image_generation_status(
    state: tauri::State<'_, SharedState>,
) -> Result<ImageGenerationCapabilityStatus, String> {
    let app_state = state.read().await;
    Ok(capability_status(
        &app_state.config.image_generation,
        app_state
            .image_generation_progress
            .clone()
            .filter(|progress| !progress.done),
    ))
}

#[tauri::command]
pub async fn get_image_jobs(
    state: tauri::State<'_, SharedState>,
) -> Result<ImageQueueSnapshot, String> {
    let app_state = state.read().await;
    Ok(image_queue_snapshot(&app_state))
}

#[tauri::command]
pub async fn preview_image_generation(
    request: ImageGenerationRequest,
    state: tauri::State<'_, SharedState>,
) -> Result<ImageGenerationPreview, String> {
    let app_state = state.read().await;
    build_preview(&app_state.config.image_generation, &request)
}

#[tauri::command]
pub async fn cancel_image_generation(state: tauri::State<'_, SharedState>) -> Result<(), String> {
    let app_state = state.read().await;
    let Some(progress) = app_state.image_generation_progress.as_ref() else {
        return Ok(());
    };
    if !progress.done {
        app_state.image_generation_cancel.cancel();
    }
    Ok(())
}

pub(crate) async fn cancel_all_image_jobs(state: &SharedState) -> usize {
    let (cancel, cancelled, app_handle, event) = {
        let mut app_state = state.write().await;
        let app_state = &mut *app_state;
        let legacy_active = app_state
            .image_generation_progress
            .as_ref()
            .is_some_and(|progress| !progress.done);
        let (mut cancelled, has_running) = request_cancel_all_image_jobs(
            &mut app_state.image_job_queue,
            &mut app_state.image_job_records,
        );
        if legacy_active && !has_running {
            cancelled += 1;
        }
        let cancel =
            (has_running || legacy_active).then(|| app_state.image_generation_cancel.clone());
        let (app_handle, event) = record_queue_event(app_state, "queue.cancel.requested", None);
        (cancel, cancelled, app_handle, event)
    };

    if let Some(cancel) = cancel {
        cancel.cancel();
    }
    emit_queue_event(app_handle, &event);
    cancelled
}

#[tauri::command]
pub async fn cancel_image_job(
    job_id: String,
    state: tauri::State<'_, SharedState>,
) -> Result<ImageJobRecord, String> {
    cancel_image_job_inner(state.inner().clone(), &job_id).await
}

#[tauri::command]
pub async fn certify_image_model_swap(
    state: tauri::State<'_, SharedState>,
) -> Result<ImageSwapCertificationReport, String> {
    certify_image_model_swap_inner(state.inner().clone()).await
}

#[tauri::command]
pub async fn read_generated_image_data_url(
    path: String,
    state: tauri::State<'_, SharedState>,
) -> Result<String, String> {
    use base64::Engine;

    let output_root = {
        let app_state = state.read().await;
        configured_output_dir(&app_state.config.image_generation)
    };
    let canonical_root = tokio::fs::canonicalize(&output_root)
        .await
        .map_err(|error| format!("Image output folder is unavailable: {error}"))?;
    let canonical_path = tokio::fs::canonicalize(path.trim())
        .await
        .map_err(|error| format!("Generated image is unavailable: {error}"))?;
    if !canonical_path.starts_with(&canonical_root)
        || canonical_path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(|extension| !extension.eq_ignore_ascii_case("png"))
            .unwrap_or(true)
    {
        return Err("Generated image path is outside the configured image folder".to_string());
    }
    let metadata = tokio::fs::metadata(&canonical_path)
        .await
        .map_err(|error| format!("Could not inspect generated image: {error}"))?;
    if metadata.len() > 50 * 1024 * 1024 {
        return Err("Generated image exceeds the 50 MiB display limit".to_string());
    }
    let bytes = tokio::fs::read(canonical_path)
        .await
        .map_err(|error| format!("Could not read generated image: {error}"))?;
    Ok(format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    ))
}

#[tauri::command]
pub async fn generate_image(
    request: ImageGenerationRequest,
    state: tauri::State<'_, SharedState>,
) -> Result<ImageGenerationResult, String> {
    let submission = ImageJobSubmission {
        source: "desktop".to_string(),
        client: Some("inferencebridge".to_string()),
        correlation_id: None,
        idempotency_key: None,
        persist_user_turn: true,
    };
    let job = submit_image_job(state.inner().clone(), request, submission).await?;
    wait_for_image_job(state.inner().clone(), &job.id).await
}

pub(crate) async fn generate_image_from_chat_tool(
    mut request: ImageGenerationRequest,
    state: SharedState,
) -> Result<ImageGenerationResult, String> {
    attach_latest_session_reference_if_requested(&state, &mut request).await?;
    let submission = ImageJobSubmission {
        source: "chat_tool".to_string(),
        client: Some("inferencebridge".to_string()),
        correlation_id: request.session_id.clone(),
        idempotency_key: None,
        persist_user_turn: false,
    };
    let job = submit_image_job(state.clone(), request, submission).await?;
    wait_for_image_job(state, &job.id).await
}

#[derive(Debug, Clone)]
pub(crate) struct ImageJobSubmission {
    pub source: String,
    pub client: Option<String>,
    pub correlation_id: Option<String>,
    pub idempotency_key: Option<String>,
    pub persist_user_turn: bool,
}

pub(crate) async fn submit_api_image_job(
    state: SharedState,
    request: ImageGenerationRequest,
    client: Option<String>,
    correlation_id: Option<String>,
    idempotency_key: Option<String>,
) -> Result<ImageJobRecord, String> {
    submit_image_job(
        state,
        request,
        ImageJobSubmission {
            source: "api".to_string(),
            client,
            correlation_id,
            idempotency_key,
            persist_user_turn: false,
        },
    )
    .await
}

pub(crate) async fn wait_for_api_image_job(
    state: SharedState,
    job_id: &str,
) -> Result<ImageGenerationResult, String> {
    wait_for_image_job(state, job_id).await
}

pub(crate) async fn get_image_job(state: &SharedState, job_id: &str) -> Option<ImageJobRecord> {
    state
        .read()
        .await
        .image_job_records
        .iter()
        .find(|record| record.id == job_id)
        .cloned()
}

pub(crate) async fn get_image_queue_snapshot(state: &SharedState) -> ImageQueueSnapshot {
    let app_state = state.read().await;
    image_queue_snapshot(&app_state)
}

pub(crate) async fn subscribe_image_job_events(
    state: &SharedState,
) -> tokio::sync::broadcast::Receiver<ImageJobEvent> {
    state.read().await.image_job_events.subscribe()
}

fn image_queue_snapshot(app_state: &crate::state::AppState) -> ImageQueueSnapshot {
    let active_job = app_state
        .image_job_records
        .iter()
        .find(|record| record.status == "running" && !record.done)
        .cloned();
    let queued_jobs = app_state
        .image_job_queue
        .iter()
        .filter_map(|work| {
            app_state
                .image_job_records
                .iter()
                .find(|record| record.id == work.id)
                .cloned()
        })
        .collect();
    let recent_jobs = app_state
        .image_job_records
        .iter()
        .rev()
        .filter(|record| record.done)
        .cloned()
        .collect();
    ImageQueueSnapshot {
        revision: app_state.image_job_revision,
        capacity: app_state.config.image_generation.max_queued_jobs,
        blocked_reason: app_state.image_queue_blocked_reason.clone(),
        active_job,
        queued_jobs,
        recent_jobs,
    }
}

fn record_queue_event(
    app_state: &mut crate::state::AppState,
    kind: &str,
    job_id: Option<&str>,
) -> (Option<tauri::AppHandle>, ImageJobEvent) {
    recompute_queue_positions(&app_state.image_job_queue, &mut app_state.image_job_records);
    app_state.image_job_revision = app_state.image_job_revision.wrapping_add(1).max(1);
    let snapshot = image_queue_snapshot(app_state);
    let job = job_id.and_then(|job_id| {
        app_state
            .image_job_records
            .iter()
            .find(|record| record.id == job_id)
            .cloned()
    });
    let event = ImageJobEvent {
        revision: app_state.image_job_revision,
        kind: kind.to_string(),
        job,
        snapshot,
    };
    // Progress can update once per diffusion step. Persist lifecycle
    // transitions and terminal results, while keeping high-frequency progress
    // in memory/SSE to avoid rewriting image-jobs.json dozens of times per job.
    if !matches!(kind, "job.progress" | "job.finalizing") {
        if let Err(error) = persist_queue_snapshot(&event.snapshot) {
            tracing::warn!(%error, "Could not persist image queue state");
        }
    }
    let _ = app_state.image_job_events.send(event.clone());
    (app_state.app_handle.clone(), event)
}

fn emit_queue_event(app_handle: Option<tauri::AppHandle>, event: &ImageJobEvent) {
    if let Some(app_handle) = app_handle {
        let _ = app_handle.emit("image-jobs-updated", event);
    }
}

async fn submit_image_job(
    state: SharedState,
    mut request: ImageGenerationRequest,
    submission: ImageJobSubmission,
) -> Result<ImageJobRecord, String> {
    if request.use_attached_image == Some(true) && request.reference_image.is_none() {
        return Err(
            "The image request asked to use an attachment, but no reference image was available."
                .to_string(),
        );
    }
    if request.reference_image.as_deref().is_some_and(|value| {
        value.trim().starts_with("http://") || value.trim().starts_with("https://")
    }) {
        return Err(
            "Remote reference images must be normalized by the API before queue submission."
                .to_string(),
        );
    }

    if let Some(key) = submission
        .idempotency_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
    {
        let existing = {
            let app_state = state.read().await;
            app_state
                .image_job_records
                .iter()
                .find(|record| {
                    record.idempotency_key.as_deref() == Some(key)
                        && record.client == submission.client
                })
                .cloned()
        };
        if let Some(existing) = existing {
            return Ok(existing);
        }
    }

    let job_id = uuid::Uuid::new_v4().to_string();
    let resolved = {
        let app_state = state.read().await;
        if let Some(reason) = app_state.image_queue_blocked_reason.as_deref() {
            return Err(format!(
                "Image generation is blocked until a chat model is loaded successfully: {reason}"
            ));
        }
        if app_state.loaded_model.is_some()
            && !app_state
                .config
                .image_generation
                .automatic_model_swap_enabled
        {
            return Err(
                "Automatic chat model swapping is safety-locked. Unload the chat model before submitting an image job."
                    .to_string(),
            );
        }
        if app_state.loaded_model.is_some() && app_state.last_model_restore.is_none() {
            return Err(
                "The loaded chat model has no exact restoration snapshot. Reload it once before submitting an image job."
                    .to_string(),
            );
        }
        let output_path =
            configured_output_dir(&app_state.config.image_generation).join(format!("{job_id}.png"));
        resolve_job(&app_state.config.image_generation, &request, output_path)?
    };
    request.seed = Some(resolved.seed);
    request.bundle_id = Some(resolved.bundle.id);
    request.profile_id = Some(resolved.profile.id);
    request.width = Some(resolved.profile.width);
    request.height = Some(resolved.profile.height);
    request.steps = Some(resolved.profile.steps);
    request.cfg_scale = Some(resolved.profile.cfg_scale);
    request.sampling_method = Some(resolved.profile.sampling_method);

    let (record, start_worker, app_handle, event) = {
        let mut app_state = state.write().await;
        let capacity = app_state
            .config
            .image_generation
            .max_queued_jobs
            .clamp(1, 32);
        if app_state.image_job_queue.len() >= capacity {
            return Err(format!(
                "The image queue is full ({capacity} waiting jobs). Try again after a job finishes."
            ));
        }
        let record = ImageJobRecord::queued(
            job_id.clone(),
            &request,
            submission.source,
            submission.client,
            submission.correlation_id,
            submission.idempotency_key,
        );
        let cancel = CancellationToken::new();
        app_state.image_job_records.push_back(record);
        app_state.image_job_queue.push_back(QueuedImageWork {
            id: job_id.clone(),
            request,
            persist_user_turn: submission.persist_user_turn,
            cancel,
        });
        let start_worker = if app_state.image_queue_worker_running {
            false
        } else {
            app_state.image_queue_worker_running = true;
            true
        };
        let (app_handle, event) = record_queue_event(&mut app_state, "job.queued", Some(&job_id));
        let record = event
            .job
            .clone()
            .expect("queued job is present in its queue event");
        (record, start_worker, app_handle, event)
    };
    emit_queue_event(app_handle, &event);

    if start_worker {
        tokio::spawn(run_image_queue_worker(state));
    }
    Ok(record)
}

async fn run_image_queue_worker(state: SharedState) {
    let mut completed_job_in_this_run = false;
    loop {
        let claimed = {
            let mut app_state = state.write().await;
            match app_state.image_job_queue.pop_front() {
                Some(work) => {
                    // Install this job's token before publishing `running`, so a
                    // cancellation arriving immediately after claim always
                    // targets the correct process/job.
                    app_state.image_generation_cancel = work.cancel.clone();
                    if let Some(record) = app_state
                        .image_job_records
                        .iter_mut()
                        .find(|record| record.id == work.id)
                    {
                        let now = chrono::Utc::now().to_rfc3339();
                        record.status = "running".to_string();
                        record.stage = "starting".to_string();
                        record.message = "Starting image job".to_string();
                        record.started_at = Some(now.clone());
                        record.updated_at = now;
                        record.queue_position = 0;
                        record.jobs_ahead = 0;
                    }
                    let (app_handle, event) =
                        record_queue_event(&mut app_state, "job.started", Some(&work.id));
                    Some((work, app_handle, event))
                }
                None => {
                    app_state.image_queue_worker_running = false;
                    None
                }
            }
        };

        let Some((work, app_handle, event)) = claimed else {
            let resume = {
                let mut app_state = state.write().await;
                if !app_state.image_job_queue.is_empty() && !app_state.image_queue_worker_running {
                    app_state.image_queue_worker_running = true;
                    true
                } else {
                    false
                }
            };
            if resume {
                continue;
            }
            break;
        };
        emit_queue_event(app_handle, &event);

        let outcome = generate_image_inner_with_job_id(
            work.request,
            state.clone(),
            work.persist_user_turn,
            work.id.clone(),
            work.cancel,
            completed_job_in_this_run,
        )
        .await;

        let (app_handle, event, stop_worker) = {
            let mut app_state = state.write().await;
            let mut stop_worker = false;
            if let Some(record) = app_state
                .image_job_records
                .iter_mut()
                .find(|record| record.id == work.id)
            {
                match outcome {
                    Ok(result) => {
                        stop_worker = result.chat_restore_status == "failed";
                        record.finish(result);
                    }
                    Err(error) => {
                        record.status = "failed".to_string();
                        record.stage = "failed".to_string();
                        record.message = error.clone();
                        record.error = Some(error);
                        record.done = true;
                        record.eta_seconds = None;
                        record.updated_at = chrono::Utc::now().to_rfc3339();
                    }
                }
            }
            if stop_worker {
                let waiting_ids = app_state
                    .image_job_queue
                    .drain(..)
                    .map(|queued| queued.id)
                    .collect::<Vec<_>>();
                let now = chrono::Utc::now().to_rfc3339();
                for waiting_id in waiting_ids {
                    if let Some(waiting) = app_state
                        .image_job_records
                        .iter_mut()
                        .find(|record| record.id == waiting_id && !record.done)
                    {
                        waiting.status = "failed".to_string();
                        waiting.stage = "blocked_restore_failure".to_string();
                        waiting.message =
                            "Queue stopped because the previous chat model could not be restored"
                                .to_string();
                        waiting.error = Some("chat_restore_failed".to_string());
                        waiting.done = true;
                        waiting.queue_position = 0;
                        waiting.jobs_ahead = 0;
                        waiting.updated_at = now.clone();
                    }
                }
                app_state.image_queue_worker_running = false;
                app_state.image_queue_blocked_reason =
                    Some("The previous chat model restoration failed".to_string());
            }
            trim_terminal_history(&mut app_state.image_job_records);
            let kind = app_state
                .image_job_records
                .iter()
                .find(|record| record.id == work.id)
                .map(|record| match record.status.as_str() {
                    "completed" => "job.completed",
                    "cancelled" => "job.cancelled",
                    _ => "job.failed",
                })
                .unwrap_or("job.failed");
            let kind = if stop_worker { "queue.blocked" } else { kind };
            let (app_handle, event) = record_queue_event(&mut app_state, kind, Some(&work.id));
            (app_handle, event, stop_worker)
        };
        emit_queue_event(app_handle, &event);
        if stop_worker {
            break;
        }
        completed_job_in_this_run = true;
    }
}

async fn wait_for_image_job(
    state: SharedState,
    job_id: &str,
) -> Result<ImageGenerationResult, String> {
    let mut events = subscribe_image_job_events(&state).await;
    loop {
        let current = get_image_job(&state, job_id)
            .await
            .ok_or_else(|| format!("Unknown image job: {job_id}"))?;
        if let Some(result) = current.result {
            return Ok(result);
        }
        if current.done {
            return Err(current.error.unwrap_or_else(|| current.message.clone()));
        }
        match events.recv().await {
            Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
            Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                return Err("Image job update channel closed unexpectedly".to_string())
            }
        }
    }
}

pub(crate) async fn cancel_image_job_inner(
    state: SharedState,
    job_id: &str,
) -> Result<ImageJobRecord, String> {
    let (record, cancel, app_handle, event) = {
        let mut app_state = state.write().await;
        let record_index = app_state
            .image_job_records
            .iter()
            .position(|record| record.id == job_id)
            .ok_or_else(|| format!("Unknown image job: {job_id}"))?;
        let status = app_state.image_job_records[record_index].status.clone();
        let cancel = if status == "queued" {
            app_state.image_job_queue.retain(|work| work.id != job_id);
            app_state.image_job_records[record_index].cancel_while_queued();
            None
        } else if status == "running" && !app_state.image_job_records[record_index].done {
            app_state.image_job_records[record_index].stage = "cancelling".to_string();
            app_state.image_job_records[record_index].message =
                "Cancelling image generation".to_string();
            app_state.image_job_records[record_index].updated_at = chrono::Utc::now().to_rfc3339();
            Some(app_state.image_generation_cancel.clone())
        } else {
            None
        };
        let event_kind = if status == "queued" {
            "job.cancelled"
        } else if status == "running" && !app_state.image_job_records[record_index].done {
            "job.cancel.requested"
        } else {
            "job.unchanged"
        };
        let (app_handle, event) = record_queue_event(&mut app_state, event_kind, Some(job_id));
        let record = event
            .job
            .clone()
            .ok_or_else(|| format!("Unknown image job: {job_id}"))?;
        (record, cancel, app_handle, event)
    };
    if let Some(cancel) = cancel {
        cancel.cancel();
    }
    emit_queue_event(app_handle, &event);
    Ok(record)
}

async fn attach_latest_session_reference_if_requested(
    state: &SharedState,
    request: &mut ImageGenerationRequest,
) -> Result<(), String> {
    if request.use_attached_image != Some(true) || request.reference_image.is_some() {
        return Ok(());
    }
    let session_id = request
        .session_id
        .as_deref()
        .ok_or_else(|| "An attached image reference requires a conversation".to_string())?;
    let reference = {
        let app_state = state.read().await;
        let db = app_state
            .session_db
            .lock()
            .map_err(|error| error.to_string())?;
        db.get_messages(session_id)
            .map_err(|error| error.to_string())?
            .into_iter()
            .rev()
            .find(|message| message.role == "user" && message.image_base64.is_some())
            .and_then(|mut message| message.additional_images.pop().or(message.image_base64))
    };
    request.reference_image = Some(reference.ok_or_else(|| {
        "The model requested the attached image as a reference, but this conversation has no image attachment."
            .to_string()
    })?);
    Ok(())
}

pub async fn certify_image_model_swap_inner(
    shared_state: SharedState,
) -> Result<ImageSwapCertificationReport, String> {
    let suite_started = Instant::now();
    let started_at = chrono::Utc::now().to_rfc3339();
    let runner_path = locate_image_swap_test_runner()?;
    let output_dir = runner_path
        .parent()
        .expect("certification runner has a parent directory")
        .join("output");

    let (original_image_config, model_name, restore_snapshot) = {
        let app_state = shared_state.read().await;
        if app_state.inference_in_flight() {
            return Err(
                "Wait for the current chat response to finish, then run certification.".to_string(),
            );
        }
        if !app_state.process.has_child() {
            return Err("Load the chat model you want to certify first.".to_string());
        }
        let model_name = app_state
            .loaded_model
            .clone()
            .ok_or_else(|| "Load the chat model you want to certify first.".to_string())?;
        let restore_snapshot = app_state.last_model_restore.clone().ok_or_else(|| {
            "Reload the chat model once so IB can capture its exact restoration settings."
                .to_string()
        })?;
        let status = capability_status(&app_state.config.image_generation, None);
        if !status.ready {
            return Err(format!(
                "Set up the Qwen image runtime before certification: {}",
                status.reasons.join("; ")
            ));
        }
        (
            app_state.config.image_generation.clone(),
            model_name,
            restore_snapshot,
        )
    };

    let mut test_config = original_image_config.clone();
    test_config.enabled = true;
    test_config.automatic_model_swap_enabled = true;
    test_config.runner_path = runner_path.to_string_lossy().to_string();
    test_config.output_dir = output_dir.to_string_lossy().to_string();
    let default_profile_id = test_config.default_profile.clone();
    let test_profile = test_config
        .profiles
        .iter_mut()
        .find(|profile| profile.id == default_profile_id)
        .ok_or_else(|| "The configured default image profile was not found.".to_string())?;
    test_profile.width = 64;
    test_profile.height = 64;
    test_profile.steps = 1;
    test_profile.timeout_seconds = 30;
    tokio::fs::create_dir_all(&output_dir)
        .await
        .map_err(|error| format!("Could not create the certification output folder: {error}"))?;

    {
        let mut app_state = shared_state.write().await;
        app_state.config.image_generation = test_config;
    }

    let mut scenarios = Vec::new();
    let suite_result: Result<(), String> = async {
        scenarios.push(
            run_image_swap_certification_case(
                &shared_state,
                &model_name,
                &restore_snapshot,
                &default_profile_id,
                "Cancellation recovery",
                "[test:cancel]",
                ExpectedCertificationOutcome::Cancelled,
                true,
            )
            .await,
        );
        if !scenarios.last().is_some_and(|scenario| scenario.passed) {
            return Err("Cancellation recovery did not pass.".to_string());
        }

        scenarios.push(
            run_image_swap_certification_case(
                &shared_state,
                &model_name,
                &restore_snapshot,
                &default_profile_id,
                "Timeout recovery",
                "[test:timeout]",
                ExpectedCertificationOutcome::FailureContaining("timed out"),
                false,
            )
            .await,
        );
        if !scenarios.last().is_some_and(|scenario| scenario.passed) {
            return Err("Timeout recovery did not pass.".to_string());
        }

        for (name, marker, expected) in [
            (
                "Native crash recovery",
                "[test:crash]",
                ExpectedCertificationOutcome::FailureContaining(
                    "simulated native image runner crash",
                ),
            ),
            (
                "OOM recovery",
                "[test:oom]",
                ExpectedCertificationOutcome::FailureContaining("out of memory"),
            ),
            (
                "Invalid output recovery",
                "[test:invalid]",
                ExpectedCertificationOutcome::FailureContaining("not a valid PNG"),
            ),
        ] {
            scenarios.push(
                run_image_swap_certification_case(
                    &shared_state,
                    &model_name,
                    &restore_snapshot,
                    &default_profile_id,
                    name,
                    marker,
                    expected,
                    false,
                )
                .await,
            );
            if !scenarios.last().is_some_and(|scenario| scenario.passed) {
                return Err(format!("{name} did not pass."));
            }
        }

        for cycle in 1..=10 {
            let name = format!("Repeated swap cycle {cycle}/10");
            scenarios.push(
                run_image_swap_certification_case(
                    &shared_state,
                    &model_name,
                    &restore_snapshot,
                    &default_profile_id,
                    &name,
                    "[test:success]",
                    ExpectedCertificationOutcome::Completed,
                    false,
                )
                .await,
            );
            if !scenarios.last().is_some_and(|scenario| scenario.passed) {
                return Err(format!("Repeated swap cycle {cycle} did not pass."));
            }
        }
        Ok(())
    }
    .await;

    let mut certified = suite_result.is_ok();
    let mut report_error = suite_result.err();
    let mut restored_config = original_image_config;
    restored_config.automatic_model_swap_enabled = certified;
    let config_to_save = {
        let mut app_state = shared_state.write().await;
        app_state.config.image_generation = restored_config;
        app_state.image_generation_progress = None;
        app_state.config.clone()
    };
    if let Err(error) = config_to_save.save() {
        certified = false;
        report_error = Some(format!(
            "Recovery checks passed, but IB could not save the certification gate: {error}"
        ));
        let mut app_state = shared_state.write().await;
        app_state
            .config
            .image_generation
            .automatic_model_swap_enabled = false;
    }

    let _ = remove_certification_outputs(&output_dir).await;
    Ok(ImageSwapCertificationReport {
        certified,
        gate_enabled: certified,
        model_name,
        runner_path: runner_path.to_string_lossy().to_string(),
        started_at,
        finished_at: chrono::Utc::now().to_rfc3339(),
        elapsed_seconds: suite_started.elapsed().as_secs_f64(),
        scenarios,
        error: report_error,
    })
}

#[derive(Clone, Copy)]
enum ExpectedCertificationOutcome {
    Completed,
    Cancelled,
    FailureContaining(&'static str),
}

#[allow(clippy::too_many_arguments)]
async fn run_image_swap_certification_case(
    shared_state: &SharedState,
    expected_model: &str,
    expected_snapshot: &crate::commands::model::ModelRestoreSnapshot,
    profile_id: &str,
    name: &str,
    marker: &str,
    expected: ExpectedCertificationOutcome,
    cancel_when_unloaded: bool,
) -> ImageSwapCertificationScenario {
    let started = Instant::now();
    let cancellation_task = cancel_when_unloaded.then(|| {
        let cancellation_state = shared_state.clone();
        tokio::spawn(async move {
            for _ in 0..600 {
                tokio::time::sleep(Duration::from_millis(100)).await;
                let cancellation = {
                    let app_state = cancellation_state.read().await;
                    let active_job = app_state
                        .image_generation_progress
                        .as_ref()
                        .is_some_and(|progress| !progress.done);
                    (active_job && app_state.loaded_model.is_none())
                        .then(|| app_state.image_generation_cancel.clone())
                };
                if let Some(cancellation) = cancellation {
                    cancellation.cancel();
                    return;
                }
            }
        })
    });

    let result = generate_image_inner(
        ImageGenerationRequest {
            prompt: format!("InferenceBridge image swap certification {marker}"),
            session_id: None,
            bundle_id: None,
            profile_id: Some(profile_id.to_string()),
            seed: Some(1),
            width: Some(64),
            height: Some(64),
            steps: Some(1),
            cfg_scale: Some(6.0),
            sampling_method: Some("euler".to_string()),
            negative_prompt: None,
            reference_image: None,
            use_attached_image: None,
            reference_strength: None,
            visual_type: Some("image".to_string()),
        },
        shared_state.clone(),
        false,
    )
    .await;
    if let Some(task) = cancellation_task {
        task.abort();
        let _ = task.await;
    }
    let cleanup_path = result
        .as_ref()
        .ok()
        .and_then(|result| result.output_path.clone());

    let outcome_check = match &result {
        Ok(result) => match expected {
            ExpectedCertificationOutcome::Completed => {
                (result.status == "completed").then_some("completed as expected".to_string())
            }
            ExpectedCertificationOutcome::Cancelled => {
                (result.status == "cancelled").then_some("cancelled as expected".to_string())
            }
            ExpectedCertificationOutcome::FailureContaining(needle) => (result.status == "failed"
                && result.error.as_deref().is_some_and(|error| {
                    error
                        .to_ascii_lowercase()
                        .contains(&needle.to_ascii_lowercase())
                }))
            .then(|| format!("failed safely with `{needle}`")),
        },
        Err(_) => None,
    };
    let restore_check =
        verify_image_swap_restoration(shared_state, expected_model, expected_snapshot).await;
    let chat_restored = restore_check.is_ok();
    let passed = outcome_check.is_some() && chat_restored;
    let outcome = if passed {
        outcome_check.expect("successful outcome has a description")
    } else {
        let result_detail = match &result {
            Ok(result) => format!(
                "unexpected image result: status={}, error={}",
                result.status,
                result.error.as_deref().unwrap_or("none")
            ),
            Err(error) => format!("image test could not run: {error}"),
        };
        match restore_check {
            Ok(()) => result_detail,
            Err(error) => format!("{result_detail}; restoration check failed: {error}"),
        }
    };

    if let Some(path) = cleanup_path {
        let _ = tokio::fs::remove_file(path).await;
    }
    ImageSwapCertificationScenario {
        name: name.to_string(),
        passed,
        outcome,
        duration_seconds: started.elapsed().as_secs_f64(),
        chat_restored,
    }
}

async fn verify_image_swap_restoration(
    state: &SharedState,
    expected_model: &str,
    expected_snapshot: &crate::commands::model::ModelRestoreSnapshot,
) -> Result<(), String> {
    let app_state = state.read().await;
    if app_state.loaded_model.as_deref() != Some(expected_model) {
        return Err(format!(
            "expected `{expected_model}`, found `{}`",
            app_state
                .loaded_model
                .as_deref()
                .unwrap_or("no loaded model")
        ));
    }
    if !app_state.process.has_child() {
        return Err("the restored chat process is not running".to_string());
    }
    if app_state.last_model_restore.as_ref() != Some(expected_snapshot) {
        return Err("the exact runtime restoration snapshot changed".to_string());
    }
    if app_state.active_generation.is_some() {
        return Err("a chat generation was left active".to_string());
    }
    if app_state.gpu_ownership.is_owned_by(GpuWorkload::Image) {
        return Err("the image GPU reservation was not released".to_string());
    }
    Ok(())
}

fn locate_image_swap_test_runner() -> Result<PathBuf, String> {
    let filename = if cfg!(windows) {
        "ib-image-test-runner.exe"
    } else {
        "ib-image-test-runner"
    };
    let mut search_roots = Vec::new();
    if let Ok(current_dir) = std::env::current_dir() {
        search_roots.push(current_dir);
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(parent) = executable.parent() {
            search_roots.push(parent.to_path_buf());
        }
    }
    for root in search_roots {
        for ancestor in root.ancestors() {
            let candidate = ancestor
                .join("image-gen-lab")
                .join("test-harness")
                .join(filename);
            if candidate.is_file() {
                return candidate.canonicalize().map_err(|error| {
                    format!("Could not resolve the certification runner: {error}")
                });
            }
        }
    }
    Err(format!(
        "The image swap certification runner was not found. Build image-gen-lab/test-harness/ib-image-test-runner.rs as `{filename}` first."
    ))
}

async fn remove_certification_outputs(output_dir: &std::path::Path) -> Result<(), String> {
    let mut entries = match tokio::fs::read_dir(output_dir).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("Could not inspect certification outputs: {error}")),
    };
    while let Some(entry) = entries
        .next_entry()
        .await
        .map_err(|error| format!("Could not inspect a certification output: {error}"))?
    {
        let path = entry.path();
        if path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
        {
            tokio::fs::remove_file(&path)
                .await
                .map_err(|error| format!("Could not remove {}: {error}", path.display()))?;
        }
    }
    Ok(())
}

async fn generate_image_inner(
    request: ImageGenerationRequest,
    shared_state: SharedState,
    persist_user_turn: bool,
) -> Result<ImageGenerationResult, String> {
    generate_image_inner_with_job_id(
        request,
        shared_state,
        persist_user_turn,
        uuid::Uuid::new_v4().to_string(),
        CancellationToken::new(),
        false,
    )
    .await
}

async fn generate_image_inner_with_job_id(
    request: ImageGenerationRequest,
    shared_state: SharedState,
    persist_user_turn: bool,
    job_id: String,
    cancel: CancellationToken,
    cooldown_before_start: bool,
) -> Result<ImageGenerationResult, String> {
    let (image_mutex, model_mutex, gpu_ownership) = {
        let app_state = shared_state.read().await;
        (
            app_state.image_generation_mutex.clone(),
            app_state.model_load_mutex.clone(),
            app_state.gpu_ownership.clone(),
        )
    };

    let _image_guard = image_mutex
        .try_lock()
        .map_err(|_| "An image generation job is already running".to_string())?;
    let config = {
        let app_state = shared_state.read().await;
        app_state.config.image_generation.clone()
    };
    let session_id = request
        .session_id
        .clone()
        .filter(|session_id| !session_id.trim().is_empty());

    let output_dir = configured_output_dir(&config);
    let output_path = output_dir.join(format!("{job_id}.png"));
    tokio::fs::create_dir_all(&output_dir)
        .await
        .map_err(|error| format!("Failed to create image output directory: {error}"))?;
    let reference_file = materialize_reference_image(&request, &output_dir, &job_id).await?;
    let resolved = resolve_job_with_reference(
        &config,
        &request,
        output_path,
        reference_file
            .as_ref()
            .map(|reference| reference.path.clone()),
    )?;

    // Wait for any model transition already in flight, then reserve the managed
    // GPU lifecycle before releasing the model lock again. New model loads
    // re-check this reservation after acquiring the same lock.
    let model_barrier = model_mutex.lock().await;
    let restore_snapshot = {
        let app_state = shared_state.read().await;
        if app_state.process.has_child() && app_state.loaded_model.is_none() {
            return Err(
                "The chat runtime is still shutting down. Wait for it to finish, then try again."
                    .to_string(),
            );
        }
        if app_state.loaded_model.is_some() && !config.automatic_model_swap_enabled {
            return Err(
                "Automatic chat model swapping is safety-locked until its recovery tests pass. Unload the chat model first, then generate the image."
                    .to_string(),
            );
        }
        if app_state.loaded_model.is_some() && app_state.last_model_restore.is_none() {
            return Err(
                "The loaded chat model predates exact restore snapshots. Reload it once, then try image generation again."
                    .to_string(),
            );
        }
        app_state
            .loaded_model
            .as_ref()
            .and(app_state.last_model_restore.clone())
    };
    // Image work is an explicit swap from an idle or resident chat-model lane.
    // The claim releases to idle unless exact chat restoration changes the
    // owner back to LLM before this guard drops.
    let _gpu_claim = gpu_ownership
        .claim(
            GpuWorkload::Image,
            &[GpuWorkload::Idle, GpuWorkload::Llm],
            Some(GpuWorkload::Idle),
        )
        .map_err(|error| error.to_string())?;
    drop(model_barrier);

    if persist_user_turn {
        if let Some(session_id) = session_id.as_deref() {
            persist_image_prompt(&shared_state, session_id, &resolved.prompt).await?;
        }
    }
    let orchestration_started = Instant::now();
    let progress = ImageGenerationProgress::starting(
        job_id.clone(),
        resolved.bundle.id.clone(),
        resolved.profile.id.clone(),
        resolved.profile.steps,
    );
    {
        let mut app_state = shared_state.write().await;
        app_state.image_generation_cancel = cancel.clone();
    }
    publish_progress(&shared_state, progress).await;

    if wait_for_chat_idle(&shared_state, &cancel).await.is_err() {
        let final_progress = finished_progress(
            &shared_state,
            "cancelled",
            "cancelled",
            "Image generation cancelled while waiting for chat",
            orchestration_started,
            None,
            None,
        )
        .await;
        publish_progress(&shared_state, final_progress).await;
        return Ok(result_for(
            &job_id,
            &resolved,
            "cancelled",
            orchestration_started,
            None,
            None,
        ));
    }

    match wait_for_gpu_cooldown(
        &shared_state,
        &cancel,
        orchestration_started,
        config.warn_temperature_c,
        config.cooldown_temperature_c,
        cooldown_before_start,
    )
    .await
    {
        Ok(()) => {}
        Err(_) if cancel.is_cancelled() => {
            let final_progress = finished_progress(
                &shared_state,
                "cancelled",
                "cancelled",
                "Image generation cancelled during GPU cooldown",
                orchestration_started,
                None,
                None,
            )
            .await;
            publish_progress(&shared_state, final_progress).await;
            return Ok(result_for(
                &job_id,
                &resolved,
                "cancelled",
                orchestration_started,
                None,
                None,
            ));
        }
        Err(error) => {
            let final_progress = finished_progress(
                &shared_state,
                "failed",
                "failed",
                &error,
                orchestration_started,
                None,
                Some(error.clone()),
            )
            .await;
            publish_progress(&shared_state, final_progress).await;
            return Ok(result_for(
                &job_id,
                &resolved,
                "failed",
                orchestration_started,
                None,
                Some(error),
            ));
        }
    }

    if restore_snapshot.is_some() {
        update_running_stage(
            &shared_state,
            "unloading_chat",
            "Unloading chat model to free GPU memory",
            0.01,
        )
        .await;
        if let Err(error) = crate::commands::model::backend_unload_model(shared_state.clone()).await
        {
            let message = format!("Could not unload the chat model: {error}");
            let started = Instant::now();
            let final_progress = finished_progress(
                &shared_state,
                "failed",
                "failed",
                &message,
                started,
                None,
                Some(message.clone()),
            )
            .await;
            publish_progress(&shared_state, final_progress).await;
            let failed_result =
                result_for(&job_id, &resolved, "failed", started, None, Some(message));
            return restore_chat_after_image(shared_state.clone(), failed_result, restore_snapshot)
                .await;
        }
        update_running_stage(
            &shared_state,
            "loading_image",
            "Chat model unloaded — loading the Qwen image engine",
            0.02,
        )
        .await;
    }

    let native_result = match run_native_job(
        shared_state.clone(),
        job_id.clone(),
        resolved.clone(),
        cancel,
    )
    .await
    {
        Ok(result) => result,
        Err(error) => {
            let message = format!("Image runner failed: {error}");
            let final_progress = finished_progress(
                &shared_state,
                "failed",
                "failed",
                &message,
                Instant::now(),
                None,
                Some(message.clone()),
            )
            .await;
            publish_progress(&shared_state, final_progress).await;
            result_for(
                &job_id,
                &resolved,
                "failed",
                Instant::now(),
                None,
                Some(message),
            )
        }
    };

    let final_result =
        restore_chat_after_image(shared_state.clone(), native_result, restore_snapshot).await?;
    if let (Some(session_id), Some(output_path)) =
        (session_id.as_deref(), final_result.output_path.as_deref())
    {
        if let Err(error) =
            persist_generated_image(&shared_state, session_id, &final_result, output_path).await
        {
            tracing::warn!(%error, session_id, "Generated image could not be attached to the chat");
        }
    }
    Ok(final_result)
}

struct TemporaryReferenceImage {
    path: PathBuf,
}

impl Drop for TemporaryReferenceImage {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::remove_dir(parent);
        }
    }
}

async fn materialize_reference_image(
    request: &ImageGenerationRequest,
    output_dir: &std::path::Path,
    job_id: &str,
) -> Result<Option<TemporaryReferenceImage>, String> {
    let Some(reference) = request
        .reference_image
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    let normalized = crate::normalize::images::normalize_inline_image_payload(reference)
        .map_err(|error| format!("Invalid reference image: {error}"))?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(normalized.as_bytes())
        .map_err(|_| "Reference image is not valid base64".to_string())?;
    if bytes.is_empty() {
        return Err("Reference image is empty".to_string());
    }
    if bytes.len() > MAX_REFERENCE_IMAGE_BYTES {
        return Err(format!(
            "Reference image exceeds the {} MiB limit",
            MAX_REFERENCE_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let extension = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "png"
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "jpg"
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "webp"
    } else {
        return Err("Reference image must be a PNG, JPEG, or WebP image".to_string());
    };
    let reference_dir = output_dir.join(".references");
    tokio::fs::create_dir_all(&reference_dir)
        .await
        .map_err(|error| format!("Could not create the reference-image folder: {error}"))?;
    let path = reference_dir.join(format!("{job_id}.{extension}"));
    tokio::fs::write(&path, bytes)
        .await
        .map_err(|error| format!("Could not prepare the reference image: {error}"))?;
    Ok(Some(TemporaryReferenceImage { path }))
}

async fn restore_chat_after_image(
    state: SharedState,
    mut image_result: ImageGenerationResult,
    restore_snapshot: Option<crate::commands::model::ModelRestoreSnapshot>,
) -> Result<ImageGenerationResult, String> {
    let Some(snapshot) = restore_snapshot else {
        image_result.chat_restore_required = false;
        image_result.chat_restore_status = "not_required".to_string();
        return Ok(image_result);
    };
    image_result.chat_restore_required = true;
    image_result.chat_restore_status = "restoring".to_string();
    let final_before_restore = {
        let app_state = state.read().await;
        app_state.image_generation_progress.clone()
    };
    update_running_stage(
        &state,
        "restoring_chat",
        "Image job finished — restoring the chat model",
        0.99,
    )
    .await;

    match crate::commands::model::backend_restore_model_snapshot(state.clone(), snapshot).await {
        Ok(_) => {
            image_result.chat_restore_status = "restored".to_string();
            if let Some(mut progress) = final_before_restore {
                progress.message = match progress.status.as_str() {
                    "completed" => "Image ready — chat model restored".to_string(),
                    "cancelled" => "Image cancelled — chat model restored".to_string(),
                    _ => "Image failed — chat model restored".to_string(),
                };
                progress.updated_at = chrono::Utc::now().to_rfc3339();
                publish_progress(&state, progress).await;
            }
        }
        Err(restore_error) => {
            image_result.chat_restore_status = "failed".to_string();
            let message = format!(
                "{} Chat model restoration failed: {restore_error}",
                image_result
                    .error
                    .as_deref()
                    .unwrap_or("The image job finished.")
            );
            image_result.status = "failed".to_string();
            image_result.error = Some(message.clone());
            let mut progress = final_before_restore.unwrap_or_else(|| {
                ImageGenerationProgress::starting(
                    image_result.job_id.clone(),
                    image_result.bundle_id.clone(),
                    image_result.profile_id.clone(),
                    image_result.steps,
                )
            });
            progress.status = "failed".to_string();
            progress.stage = "failed".to_string();
            progress.message = "Chat model restoration failed".to_string();
            progress.done = true;
            progress.error = Some(message);
            progress.eta_seconds = None;
            progress.updated_at = chrono::Utc::now().to_rfc3339();
            publish_progress(&state, progress).await;
        }
    }
    Ok(image_result)
}

async fn wait_for_chat_idle(state: &SharedState, cancel: &CancellationToken) -> Result<(), ()> {
    let mut announced = false;
    loop {
        let chat_active = !state.read().await.generation_cancels.is_empty();
        if !chat_active {
            return Ok(());
        }
        if !announced {
            update_running_stage(
                state,
                "waiting_for_chat",
                "Waiting for the current chat response to finish",
                0.005,
            )
            .await;
            announced = true;
        }
        tokio::select! {
            _ = cancel.cancelled() => return Err(()),
            _ = tokio::time::sleep(Duration::from_millis(200)) => {}
        }
    }
}

async fn wait_for_gpu_cooldown(
    state: &SharedState,
    cancel: &CancellationToken,
    started: Instant,
    warn_temperature_c: f32,
    cooldown_temperature_c: f32,
    queued_followup: bool,
) -> Result<(), String> {
    let threshold = if queued_followup {
        cooldown_temperature_c
    } else {
        warn_temperature_c
    };
    let mut temperature = match sample_gpu_temperature().await {
        Ok(temperature) => temperature,
        Err(error) => {
            tracing::warn!(%error, "GPU temperature unavailable; continuing image job");
            return Ok(());
        }
    };
    if temperature < threshold {
        return Ok(());
    }

    let cooldown_started = Instant::now();
    let cooldown_deadline = Duration::from_secs(30 * 60);
    loop {
        let message = format!(
            "GPU is {:.0} C - cooling to below {:.0} C before the next image",
            temperature, cooldown_temperature_c
        );
        let mut progress = {
            let app_state = state.read().await;
            app_state.image_generation_progress.clone()
        }
        .ok_or_else(|| "Image progress state disappeared during GPU cooldown".to_string())?;
        progress.status = "running".to_string();
        progress.stage = "cooling_down".to_string();
        progress.message = message;
        progress.progress = 0.01;
        progress.elapsed_seconds = started.elapsed().as_secs_f64();
        progress.eta_seconds = None;
        progress.updated_at = chrono::Utc::now().to_rfc3339();
        publish_progress(state, progress).await;

        if cooldown_started.elapsed() >= cooldown_deadline {
            return Err(format!(
                "GPU did not cool below {:.0} C within 30 minutes",
                cooldown_temperature_c
            ));
        }
        tokio::select! {
            _ = cancel.cancelled() => return Err("Image generation cancelled during GPU cooldown".to_string()),
            _ = tokio::time::sleep(Duration::from_secs(5)) => {}
        }
        temperature = sample_gpu_temperature().await.map_err(|error| {
            format!("GPU temperature monitoring failed during cooldown: {error}")
        })?;
        if temperature < cooldown_temperature_c {
            return Ok(());
        }
    }
}

async fn sample_gpu_temperature() -> Result<f32, String> {
    let mut command = Command::new("nvidia-smi");
    command.args([
        "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.as_std_mut().creation_flags(0x08000000);
    }
    let output = command
        .output()
        .await
        .map_err(|error| format!("nvidia-smi is unavailable: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "nvidia-smi returned {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()
        .ok_or_else(|| "nvidia-smi returned no GPU temperature".to_string())?
        .trim()
        .parse::<f32>()
        .map_err(|error| format!("Could not parse GPU temperature: {error}"))
}

async fn update_running_stage(state: &SharedState, stage: &str, message: &str, progress: f32) {
    let current = {
        let app_state = state.read().await;
        app_state.image_generation_progress.clone()
    };
    if let Some(mut current) = current {
        current.status = "running".to_string();
        current.stage = stage.to_string();
        current.message = message.to_string();
        current.progress = progress;
        current.done = false;
        current.error = None;
        current.eta_seconds = None;
        current.updated_at = chrono::Utc::now().to_rfc3339();
        publish_progress(state, current).await;
    }
}

async fn persist_image_prompt(
    state: &SharedState,
    session_id: &str,
    prompt: &str,
) -> Result<(), String> {
    let app_handle = {
        let app_state = state.read().await;
        let db = app_state
            .session_db
            .lock()
            .map_err(|error| error.to_string())?;
        db.add_message(session_id, "user", prompt, 0, None)
            .map_err(|error| error.to_string())?;
        app_state.app_handle.clone()
    };
    if let Some(app_handle) = app_handle {
        let _ = app_handle.emit("session-messages-changed", session_id.to_string());
    }
    Ok(())
}

async fn persist_generated_image(
    state: &SharedState,
    session_id: &str,
    result: &ImageGenerationResult,
    output_path: &str,
) -> Result<(), String> {
    let content = format!(
        "Generated image — {}×{}, {} steps, seed {}",
        result.width, result.height, result.steps, result.seed
    );
    let metadata = serde_json::json!({
        "job_id": result.job_id,
        "bundle_id": result.bundle_id,
        "bundle_name": result.bundle_name,
        "quantization": result.quantization,
        "profile_id": result.profile_id,
        "prompt": result.prompt,
        "negative_prompt": result.negative_prompt,
        "seed": result.seed,
        "width": result.width,
        "height": result.height,
        "steps": result.steps,
        "cfg_scale": result.cfg_scale,
        "sampling_method": result.sampling_method,
        "reference_image_used": result.reference_image_used,
        "reference_strength": result.reference_strength,
        "visual_type": result.visual_type,
        "elapsed_seconds": result.elapsed_seconds,
        "file_size_bytes": result.file_size_bytes,
        "chat_restore_required": result.chat_restore_required,
        "chat_restore_status": result.chat_restore_status,
        "completed_at": chrono::Utc::now().to_rfc3339(),
    })
    .to_string();
    let app_handle = {
        let app_state = state.read().await;
        let db = app_state
            .session_db
            .lock()
            .map_err(|error| error.to_string())?;
        db.add_generated_image_message(session_id, &content, output_path, &metadata)
            .map_err(|error| error.to_string())?;
        app_state.app_handle.clone()
    };
    if let Some(app_handle) = app_handle {
        let _ = app_handle.emit("session-messages-changed", session_id.to_string());
    }
    Ok(())
}

async fn run_native_job(
    state: SharedState,
    job_id: String,
    resolved: ResolvedImageJob,
    cancel: CancellationToken,
) -> Result<ImageGenerationResult, String> {
    let started = Instant::now();
    let mut command = Command::new(&resolved.runner_path);
    command
        .args(&resolved.arguments)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.as_std_mut().creation_flags(0x08000000);
    }

    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let message = format!("Failed to start image runner: {error}");
            publish_progress(
                &state,
                finished_progress(
                    &state,
                    "failed",
                    "failed",
                    &message,
                    started,
                    None,
                    Some(message.clone()),
                )
                .await,
            )
            .await;
            return Ok(result_for(
                &job_id,
                &resolved,
                "failed",
                started,
                None,
                Some(message),
            ));
        }
    };

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Image runner stdout was not captured".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "Image runner stderr was not captured".to_string())?;
    let stdout_task = tokio::spawn(read_log_tail(stdout));
    let progress_state = state.clone();
    let stderr_task = tokio::spawn(async move {
        let mut stream = stderr;
        let mut parser = NativeProgressParser::default();
        let mut log_tail = Vec::new();
        let mut buffer = [0_u8; 4096];
        loop {
            let count = match stream.read(&mut buffer).await {
                Ok(0) => break,
                Ok(count) => count,
                Err(error) => {
                    append_log_tail(
                        &mut log_tail,
                        format!("\n[stderr read failed: {error}]").as_bytes(),
                    );
                    break;
                }
            };
            append_log_tail(&mut log_tail, &buffer[..count]);
            let text = String::from_utf8_lossy(&buffer[..count]);
            if let Some(parsed) = parser.push(&text) {
                let mut progress = {
                    let app_state = progress_state.read().await;
                    app_state.image_generation_progress.clone()
                };
                if let Some(ref mut progress) = progress {
                    progress.apply_step(parsed, started.elapsed().as_secs_f64());
                    publish_progress(&progress_state, progress.clone()).await;
                }
            }
        }
        String::from_utf8_lossy(&log_tail).into_owned()
    });

    let deadline = Duration::from_secs(resolved.profile.timeout_seconds);
    let process_outcome = loop {
        if cancel.is_cancelled() {
            let _ = child.kill().await;
            let _ = child.wait().await;
            break ProcessOutcome::Cancelled;
        }
        if started.elapsed() >= deadline {
            let _ = child.kill().await;
            let _ = child.wait().await;
            break ProcessOutcome::TimedOut;
        }
        match child.try_wait() {
            Ok(Some(status)) => break ProcessOutcome::Exited(status),
            Ok(None) => tokio::time::sleep(PROCESS_POLL_INTERVAL).await,
            Err(error) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                break ProcessOutcome::WaitFailed(error.to_string());
            }
        }
    };

    let stdout_log = stdout_task
        .await
        .unwrap_or_else(|error| format!("[stdout task failed: {error}]"));
    let stderr_log = stderr_task
        .await
        .unwrap_or_else(|error| format!("[stderr task failed: {error}]"));

    match process_outcome {
        ProcessOutcome::Cancelled => {
            remove_partial_output(&resolved.output_path).await;
            let message = "Image generation cancelled".to_string();
            let final_progress = finished_progress(
                &state,
                "cancelled",
                "cancelled",
                &message,
                started,
                None,
                None,
            )
            .await;
            publish_progress(&state, final_progress).await;
            Ok(result_for(
                &job_id,
                &resolved,
                "cancelled",
                started,
                None,
                None,
            ))
        }
        ProcessOutcome::TimedOut => {
            remove_partial_output(&resolved.output_path).await;
            let message = format!(
                "Image generation timed out after {} seconds",
                resolved.profile.timeout_seconds
            );
            let final_progress = finished_progress(
                &state,
                "failed",
                "failed",
                &message,
                started,
                None,
                Some(message.clone()),
            )
            .await;
            publish_progress(&state, final_progress).await;
            Ok(result_for(
                &job_id,
                &resolved,
                "failed",
                started,
                None,
                Some(message),
            ))
        }
        ProcessOutcome::WaitFailed(error) => {
            remove_partial_output(&resolved.output_path).await;
            let message = format!("Failed while waiting for image runner: {error}");
            let final_progress = finished_progress(
                &state,
                "failed",
                "failed",
                &message,
                started,
                None,
                Some(message.clone()),
            )
            .await;
            publish_progress(&state, final_progress).await;
            Ok(result_for(
                &job_id,
                &resolved,
                "failed",
                started,
                None,
                Some(message),
            ))
        }
        ProcessOutcome::Exited(status) if !status.success() => {
            remove_partial_output(&resolved.output_path).await;
            let log = useful_error_log(&stderr_log, &stdout_log);
            let message = format!(
                "Image runner exited with {}{}",
                status,
                if log.is_empty() {
                    String::new()
                } else {
                    format!(": {log}")
                }
            );
            let final_progress = finished_progress(
                &state,
                "failed",
                "failed",
                &message,
                started,
                None,
                Some(message.clone()),
            )
            .await;
            publish_progress(&state, final_progress).await;
            Ok(result_for(
                &job_id,
                &resolved,
                "failed",
                started,
                None,
                Some(message),
            ))
        }
        ProcessOutcome::Exited(_) => {
            let mut saving = {
                let app_state = state.read().await;
                app_state
                    .image_generation_progress
                    .clone()
                    .expect("image progress exists while the job is running")
            };
            saving.stage = "saving".to_string();
            saving.message = "Checking generated image".to_string();
            saving.progress = 0.98;
            saving.elapsed_seconds = started.elapsed().as_secs_f64();
            saving.eta_seconds = None;
            saving.updated_at = chrono::Utc::now().to_rfc3339();
            publish_progress(&state, saving).await;

            let validation =
                output_png_dimensions(&resolved.output_path).and_then(|(width, height)| {
                    if (width, height) == (resolved.profile.width, resolved.profile.height) {
                        Ok(())
                    } else {
                        Err(format!(
                            "Generated image dimensions were {width}x{height}; expected {}x{}",
                            resolved.profile.width, resolved.profile.height
                        ))
                    }
                });
            if let Err(error) = validation {
                remove_partial_output(&resolved.output_path).await;
                let final_progress = finished_progress(
                    &state,
                    "failed",
                    "failed",
                    &error,
                    started,
                    None,
                    Some(error.clone()),
                )
                .await;
                publish_progress(&state, final_progress).await;
                return Ok(result_for(
                    &job_id,
                    &resolved,
                    "failed",
                    started,
                    None,
                    Some(error),
                ));
            }

            let output = resolved.output_path.to_string_lossy().to_string();
            let final_progress = finished_progress(
                &state,
                "completed",
                "completed",
                "Image ready",
                started,
                Some(output.clone()),
                None,
            )
            .await;
            publish_progress(&state, final_progress).await;
            Ok(result_for(
                &job_id,
                &resolved,
                "completed",
                started,
                Some(output),
                None,
            ))
        }
    }
}

enum ProcessOutcome {
    Exited(std::process::ExitStatus),
    Cancelled,
    TimedOut,
    WaitFailed(String),
}

async fn publish_progress(state: &SharedState, progress: ImageGenerationProgress) {
    let (app_handle, queue_event) = {
        let mut app_state = state.write().await;
        app_state.image_generation_progress = Some(progress.clone());
        let managed = app_state
            .image_job_records
            .iter_mut()
            .find(|record| record.id == progress.job_id);
        if let Some(record) = managed {
            record.apply_progress(&progress);
            let kind = if progress.done {
                "job.finalizing"
            } else {
                match progress.stage.as_str() {
                    "restoring_chat" => "job.restoring_chat",
                    _ => "job.progress",
                }
            };
            let (app_handle, event) =
                record_queue_event(&mut app_state, kind, Some(&progress.job_id));
            (app_handle, Some(event))
        } else {
            (app_state.app_handle.clone(), None)
        }
    };
    if let Some(app_handle) = app_handle.clone() {
        let _ = app_handle.emit("image-generation-progress", progress);
    }
    if let Some(event) = queue_event.as_ref() {
        emit_queue_event(app_handle, event);
    }
}

async fn finished_progress(
    state: &SharedState,
    status: &str,
    stage: &str,
    message: &str,
    started: Instant,
    output_path: Option<String>,
    error: Option<String>,
) -> ImageGenerationProgress {
    let mut progress = {
        let app_state = state.read().await;
        app_state
            .image_generation_progress
            .clone()
            .unwrap_or_else(|| {
                ImageGenerationProgress::starting(
                    "unknown".to_string(),
                    "unknown".to_string(),
                    "unknown".to_string(),
                    0,
                )
            })
    };
    progress.status = status.to_string();
    progress.stage = stage.to_string();
    progress.message = message.to_string();
    progress.progress = if status == "completed" {
        1.0
    } else {
        progress.progress
    };
    progress.elapsed_seconds = started.elapsed().as_secs_f64();
    progress.eta_seconds = None;
    progress.updated_at = chrono::Utc::now().to_rfc3339();
    progress.done = true;
    progress.error = error;
    progress.output_path = output_path;
    progress
}

fn result_for(
    job_id: &str,
    resolved: &ResolvedImageJob,
    status: &str,
    started: Instant,
    output_path: Option<String>,
    error: Option<String>,
) -> ImageGenerationResult {
    let file_size_bytes = output_path
        .as_deref()
        .and_then(|path| std::fs::metadata(path).ok())
        .map(|metadata| metadata.len());
    ImageGenerationResult {
        job_id: job_id.to_string(),
        status: status.to_string(),
        bundle_id: resolved.bundle.id.clone(),
        bundle_name: resolved.bundle.name.clone(),
        quantization: resolved.bundle.quantization.clone(),
        profile_id: resolved.profile.id.clone(),
        prompt: resolved.prompt.clone(),
        negative_prompt: resolved.negative_prompt.clone(),
        seed: resolved.seed,
        width: resolved.profile.width,
        height: resolved.profile.height,
        steps: resolved.profile.steps,
        cfg_scale: resolved.profile.cfg_scale,
        sampling_method: resolved.profile.sampling_method.clone(),
        reference_image_used: resolved.reference_image_path.is_some(),
        reference_strength: resolved.reference_strength,
        visual_type: resolved.visual_type.clone(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        file_size_bytes,
        output_path,
        error,
        chat_restore_required: false,
        chat_restore_status: "not_required".to_string(),
    }
}

async fn read_log_tail<R>(mut stream: R) -> String
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut log_tail = Vec::new();
    let mut buffer = [0_u8; 4096];
    loop {
        match stream.read(&mut buffer).await {
            Ok(0) => break,
            Ok(count) => append_log_tail(&mut log_tail, &buffer[..count]),
            Err(error) => {
                append_log_tail(
                    &mut log_tail,
                    format!("\n[stream read failed: {error}]").as_bytes(),
                );
                break;
            }
        }
    }
    String::from_utf8_lossy(&log_tail).into_owned()
}

fn append_log_tail(log: &mut Vec<u8>, chunk: &[u8]) {
    log.extend_from_slice(chunk);
    if log.len() > LOG_TAIL_BYTES {
        let excess = log.len() - LOG_TAIL_BYTES;
        log.drain(..excess);
    }
}

fn useful_error_log(stderr: &str, stdout: &str) -> String {
    let source = if stderr.trim().is_empty() {
        stdout
    } else {
        stderr
    };
    source
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or_default()
        .trim()
        .chars()
        .take(1_000)
        .collect()
}

async fn remove_partial_output(path: &PathBuf) {
    if tokio::fs::metadata(path).await.is_ok() {
        let _ = tokio::fs::remove_file(path).await;
    }
}
