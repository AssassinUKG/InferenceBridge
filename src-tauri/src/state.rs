use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::Mutex;

use tauri::Emitter;
use tokio::sync::broadcast;
use tokio::sync::Mutex as AsyncMutex;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use crate::commands::browse::DownloadProgress;
use crate::config::AppConfig;
use crate::context::tracker::ContextStatus;
use crate::engine::process::{LaunchPreview, LlamaProcess, SamplingDefaults};
use crate::engine::scheduler::RequestScheduler;
use crate::gpu_ownership::GpuOwnershipArbiter;
use crate::image_generation::queue::{
    load_recovered_records, ImageJobEvent, ImageJobRecord, QueuedImageWork,
};
use crate::image_generation::ImageGenerationProgress;
use crate::models::overrides::ModelProfileOverride;
use crate::models::profiles::ModelProfile;
use crate::models::registry::ModelRegistry;
use crate::session::db::SessionDb;
use crate::session::timeline_queue::{TimelineQueue, TimelineRetention, TimelineWriterGuard};

#[derive(Clone, serde::Serialize)]
pub enum ModelLoadState {
    Idle,
    Loading,
    Swapping,
    Unloading,
    Loaded,
    Error(String),
}

#[derive(Debug, Clone, serde::Serialize)]
pub enum ApiServerState {
    Idle,
    Starting,
    Running,
    Error,
}

#[derive(Clone, serde::Serialize)]
pub struct ModelStats {
    pub model: String,
    pub context_size: u32,
    pub tokens_per_sec: f32,
    pub memory_mb: u32,
}

#[derive(Clone, serde::Serialize)]
pub struct LoadProgress {
    pub stage: String,
    pub message: String,
    pub progress: f32,
    pub done: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct GenerationRequest {
    pub id: String,
    pub source: String,
    pub session_id: Option<String>,
    pub model: String,
    pub started_at: String,
    pub status: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RuntimePerformanceMetrics {
    pub source: String,
    pub model: String,
    pub request_id: String,
    pub started_at: String,
    pub finished_at: String,
    pub elapsed_ms: u64,
    pub time_to_first_token_ms: Option<u64>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
    pub prompt_tokens_per_second: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
    pub end_to_end_tokens_per_second: Option<f64>,
    pub timings: Option<crate::engine::client::Timings>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct LiveStreamEvent {
    pub timestamp: String,
    pub kind: String,
    pub text: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct LiveStreamSnapshot {
    pub request_id: String,
    pub source: String,
    pub model: String,
    pub started_at: String,
    pub status: String,
    pub raw_output: String,
    pub visible_output: String,
    pub reasoning_output: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_data: Option<String>,
    pub events: Vec<LiveStreamEvent>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct EffectiveProfileInfo {
    pub requested_model: Option<String>,
    pub resolved_model: Option<String>,
    pub profile: ModelProfile,
    pub override_entry: Option<ModelProfileOverride>,
}

#[derive(Clone)]
pub struct ActiveDownload {
    pub progress: DownloadProgress,
    pub cancel_token: CancellationToken,
}

/// Cumulative API metrics for the /v1/metrics endpoint.
#[derive(Debug, Clone, serde::Serialize, Default)]
pub struct CumulativeMetrics {
    pub total_requests: u64,
    pub total_errors: u64,
    pub total_cancellations: u64,
    pub total_model_loads: u64,
    pub total_model_unloads: u64,
    pub backend_restart_count: u64,
}

pub struct AppState {
    pub config: AppConfig,
    pub process: LlamaProcess,
    /// CPU-first auxiliary runtimes used by project knowledge retrieval. They
    /// have independent ports and lifecycles from the chat model.
    pub knowledge_embedding_process: Arc<AsyncMutex<LlamaProcess>>,
    pub knowledge_reranker_process: Arc<AsyncMutex<LlamaProcess>>,
    pub model_registry: ModelRegistry,
    pub session_db: Arc<Mutex<SessionDb>>,
    /// Off-lock request timeline persistence (see `session::timeline_queue`).
    pub timeline: TimelineQueue,
    _timeline_writer: TimelineWriterGuard,
    pub loaded_model: Option<String>,
    pub loaded_model_ref: Option<crate::models::runtime_ref::RuntimeModelRef>,
    pub loading_generation: u64,
    pub previous_model: Option<String>,
    pub generation_cancel: CancellationToken,
    pub generation_cancels: HashMap<String, CancellationToken>,
    pub generation_sessions: HashMap<String, String>,
    pub model_load_cancel: CancellationToken,
    pub active_generation: Option<GenerationRequest>,
    pub last_prompt: Option<String>,
    pub last_parse_trace: Option<String>,
    pub last_launch_preview: Option<LaunchPreview>,
    pub last_known_good_config: Option<LaunchPreview>,
    pub last_model_restore: Option<crate::commands::model::ModelRestoreSnapshot>,
    pub last_context_status: Option<ContextStatus>,
    pub last_generation_metrics: Option<RuntimePerformanceMetrics>,
    pub live_stream: Option<LiveStreamSnapshot>,
    pub live_streams: Vec<LiveStreamSnapshot>,
    pub last_startup_duration_ms: Option<u64>,
    pub model_load_state: ModelLoadState,
    pub model_load_progress: Option<LoadProgress>,
    pub model_stats: Option<ModelStats>,
    pub api_server_state: ApiServerState,
    pub api_server_error: Option<String>,
    pub api_server_host: Option<String>,
    pub api_server_port: Option<u16>,
    pub app_handle: Option<tauri::AppHandle>,
    pub active_downloads: HashMap<String, ActiveDownload>,
    pub download_persist_mutex: Arc<AsyncMutex<()>>,
    pub request_scheduler: Arc<RequestScheduler>,
    pub(crate) response_history: crate::api::responses::ResponseHistory,
    pub model_load_mutex: Arc<AsyncMutex<()>>,
    pub image_generation_progress: Option<ImageGenerationProgress>,
    pub image_generation_cancel: CancellationToken,
    pub image_generation_mutex: Arc<AsyncMutex<()>>,
    pub gpu_ownership: Arc<GpuOwnershipArbiter>,
    pub image_job_queue: VecDeque<QueuedImageWork>,
    pub image_job_records: VecDeque<ImageJobRecord>,
    pub image_job_revision: u64,
    pub image_job_events: broadcast::Sender<ImageJobEvent>,
    pub image_queue_worker_running: bool,
    pub image_queue_blocked_reason: Option<String>,
    pub cumulative_metrics: CumulativeMetrics,
}

pub type SharedState = Arc<RwLock<AppState>>;

impl AppState {
    pub fn record_generation_metrics(&mut self, metrics: RuntimePerformanceMetrics) {
        // Final metrics win over any coalesced live metrics still pending.
        discard_pending_live_metrics(&metrics.request_id);
        self.timeline.enqueue(
            &metrics.request_id,
            "performance",
            serde_json::json!(metrics),
        );
        self.last_generation_metrics = Some(metrics);
    }

    /// Apply coalesced live-stream output and metrics for `request_id` now.
    /// Requires the write lock (enforced by `&mut self`).
    pub fn flush_live_stream_locked(&mut self, request_id: &str) {
        flush_pending_live_locked(self, request_id, false);
    }

    /// True while any inference holds or waits for a slot, or is registered
    /// as cancellable work. Model swaps must not start while this is true.
    pub fn inference_in_flight(&self) -> bool {
        !self.generation_cancels.is_empty() || self.request_scheduler.has_in_flight()
    }

    /// Run a read against the session database after persisting any queued
    /// timeline events, so callers observe everything recorded so far.
    pub fn with_flushed_session_db<R>(
        &self,
        read: impl FnOnce(&SessionDb) -> R,
    ) -> Result<R, String> {
        let db = self.session_db.lock().map_err(|error| error.to_string())?;
        self.timeline.flush_into(&db);
        Ok(read(&db))
    }
    pub fn new(config: AppConfig) -> anyhow::Result<Self> {
        let session_db = Arc::new(Mutex::new(SessionDb::open()?));
        let timeline = TimelineQueue::default();
        // Unit tests construct many states against the shared app database;
        // never prune real user data from a test run.
        let retention = if cfg!(test) {
            TimelineRetention::default()
        } else {
            TimelineRetention {
                max_age_days: config.server.request_timeline_retention_days,
                max_rows: config.server.request_timeline_max_rows,
            }
        };
        let timeline_writer = timeline.spawn_writer(&session_db, retention);
        let scheduler_limit = config.process.parallel_slots;
        let active_downloads =
            crate::commands::browse::load_persisted_downloads(&config.models.scan_dirs)
                .into_iter()
                .map(|progress| {
                    (
                        progress.id.clone(),
                        ActiveDownload {
                            progress,
                            cancel_token: CancellationToken::new(),
                        },
                    )
                })
                .collect();
        let mut process = LlamaProcess::new();
        if !config.process.llama_server_path.trim().is_empty() {
            process.set_server_path(config.process.llama_server_path.clone().into());
        }
        if !config.process.llama_diffusion_cli_path.trim().is_empty() {
            process.set_diffusion_cli_path(config.process.llama_diffusion_cli_path.clone().into());
        }
        let mut knowledge_embedding_process = LlamaProcess::new();
        let mut knowledge_reranker_process = LlamaProcess::new();
        if !config.process.llama_server_path.trim().is_empty() {
            let server_path = std::path::PathBuf::from(&config.process.llama_server_path);
            knowledge_embedding_process.set_server_path(server_path.clone());
            knowledge_reranker_process.set_server_path(server_path);
        }
        let (image_job_events, _) = broadcast::channel(256);
        let (image_job_records, image_job_revision) =
            load_recovered_records(config.image_generation.max_queued_jobs);
        Ok(Self {
            config,
            process,
            knowledge_embedding_process: Arc::new(AsyncMutex::new(knowledge_embedding_process)),
            knowledge_reranker_process: Arc::new(AsyncMutex::new(knowledge_reranker_process)),
            model_registry: ModelRegistry::new(),
            session_db,
            timeline,
            _timeline_writer: timeline_writer,
            loaded_model: None,
            loaded_model_ref: None,
            loading_generation: 0,
            previous_model: None,
            generation_cancel: CancellationToken::new(),
            generation_cancels: HashMap::new(),
            generation_sessions: HashMap::new(),
            model_load_cancel: CancellationToken::new(),
            active_generation: None,
            last_prompt: None,
            last_parse_trace: None,
            last_launch_preview: None,
            last_known_good_config: None,
            last_model_restore: None,
            last_context_status: None,
            last_generation_metrics: None,
            live_stream: None,
            live_streams: Vec::new(),
            last_startup_duration_ms: None,
            model_load_state: ModelLoadState::Idle,
            model_load_progress: None,
            model_stats: None,
            api_server_state: ApiServerState::Idle,
            api_server_error: None,
            api_server_host: None,
            api_server_port: None,
            app_handle: None,
            active_downloads,
            download_persist_mutex: Arc::new(AsyncMutex::new(())),
            request_scheduler: Arc::new(RequestScheduler::new(scheduler_limit)),
            response_history: Default::default(),
            model_load_mutex: Arc::new(AsyncMutex::new(())),
            image_generation_progress: None,
            image_generation_cancel: CancellationToken::new(),
            image_generation_mutex: Arc::new(AsyncMutex::new(())),
            gpu_ownership: Arc::new(GpuOwnershipArbiter::default()),
            image_job_queue: VecDeque::new(),
            image_job_records,
            image_job_revision,
            image_job_events,
            image_queue_worker_running: false,
            image_queue_blocked_reason: None,
            cumulative_metrics: CumulativeMetrics::default(),
        })
    }

    /// Resolve a model profile through the scanned registry so request-time
    /// rendering/parsing uses the GGUF architecture rather than filename-only
    /// heuristics.
    pub fn effective_profile_for_model(&self, model_name: &str) -> ModelProfile {
        self.model_registry.effective_profile_for_name(model_name)
    }

    pub fn active_sampling_defaults(&self) -> SamplingDefaults {
        self.last_launch_preview
            .as_ref()
            .map(|preview| preview.sampling_defaults)
            .unwrap_or_default()
    }
}

tokio::task_local! {
    // A benchmark may call the normal API handler for several consecutive
    // agent turns. Only generations started in that trial inherit its pause.
    pub(crate) static BENCHMARK_CANCEL: CancellationToken;
}

pub(crate) fn generation_token() -> CancellationToken {
    BENCHMARK_CANCEL
        .try_with(CancellationToken::child_token)
        .unwrap_or_default()
}

pub struct GenerationHandle {
    pub cancel: CancellationToken,
    pub request_id: String,
}

pub struct GenerationDropGuard {
    state: SharedState,
    request_id: String,
    cancel: CancellationToken,
    completed: Arc<AtomicBool>,
}

impl GenerationDropGuard {
    pub fn new(state: SharedState, request_id: String, cancel: CancellationToken) -> Self {
        Self {
            state,
            request_id,
            cancel,
            completed: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn mark_completed(&self) {
        self.completed.store(true, Ordering::SeqCst);
    }
}

impl Drop for GenerationDropGuard {
    fn drop(&mut self) {
        if self.completed.swap(true, Ordering::SeqCst) {
            return;
        }
        self.cancel.cancel();
        let state = self.state.clone();
        let request_id = self.request_id.clone();
        tokio::spawn(async move {
            finish_api_generation_for_request(&state, &request_id, "disconnected").await;
        });
    }
}

pub async fn begin_api_generation(state: &SharedState, model: String) -> GenerationHandle {
    let mut s = state.write().await;
    let cancel = generation_token();
    s.generation_cancel = cancel.clone();
    s.cumulative_metrics.total_requests += 1;
    let request_id = uuid::Uuid::new_v4().to_string();
    s.generation_cancels
        .insert(request_id.clone(), cancel.clone());
    let started_at = chrono::Utc::now().to_rfc3339();
    s.active_generation = Some(GenerationRequest {
        id: request_id.clone(),
        source: "api".to_string(),
        session_id: None,
        model,
        started_at: started_at.clone(),
        status: "running".to_string(),
    });
    let model = s
        .active_generation
        .as_ref()
        .map(|generation| generation.model.clone())
        .unwrap_or_default();
    let snapshot = LiveStreamSnapshot {
        request_id: request_id.clone(),
        source: "api".to_string(),
        model,
        started_at,
        status: "running".to_string(),
        raw_output: String::new(),
        visible_output: String::new(),
        reasoning_output: String::new(),
        request_data: None,
        events: Vec::new(),
    };
    s.timeline.enqueue(
        &request_id,
        "request_started",
        serde_json::json!({"model":snapshot.model,"source":snapshot.source,"started_at":snapshot.started_at}),
    );
    push_live_stream_locked(&mut s, snapshot.clone());
    if let Some(handle) = s.app_handle.clone() {
        let _ = handle.emit("llm-stream-start", snapshot);
    }
    GenerationHandle { cancel, request_id }
}

pub async fn finish_api_generation(state: &SharedState, status: &str) {
    let request_id = {
        let s = state.read().await;
        s.live_stream
            .as_ref()
            .map(|stream| stream.request_id.clone())
            .or_else(|| {
                s.active_generation
                    .as_ref()
                    .map(|generation| generation.id.clone())
            })
    };
    if let Some(request_id) = request_id {
        finish_api_generation_for_request(state, &request_id, status).await;
    }
}

pub async fn finish_api_generation_for_request(
    state: &SharedState,
    request_id: &str,
    status: &str,
) {
    finish_generation_for_request(state, request_id, status).await;
}

pub async fn finish_generation_for_request(state: &SharedState, request_id: &str, status: &str) {
    let mut s = state.write().await;
    // Deliver coalesced output before the terminal status so nothing is lost.
    flush_pending_live_locked(&mut s, request_id, true);
    s.generation_cancels.remove(request_id);
    s.generation_sessions.remove(request_id);
    let effective_status = s
        .live_streams
        .iter()
        .find(|stream| stream.request_id == request_id)
        .map(|stream| {
            if stream.status == "cancelled" {
                "cancelled"
            } else {
                status
            }
        })
        .unwrap_or(status)
        .to_string();
    if let Some(active) = s
        .active_generation
        .as_mut()
        .filter(|active| active.id == request_id)
    {
        active.status = effective_status.clone();
    }
    let finished = {
        let metrics = s
            .last_generation_metrics
            .as_ref()
            .filter(|m| m.request_id == request_id);
        serde_json::json!({"status":effective_status,"metrics":metrics})
    };
    s.timeline.enqueue(request_id, "request_finished", finished);
    let snapshot = update_live_stream_locked(&mut s, request_id, |stream| {
        stream.status = effective_status;
    });
    if let (Some(handle), Some(snapshot)) = (s.app_handle.clone(), snapshot) {
        let _ = handle.emit("llm-stream-done", snapshot);
    }
    if s.active_generation
        .as_ref()
        .map(|active| active.id == request_id)
        .unwrap_or(false)
    {
        s.active_generation = None;
    }
}

/// Repair legacy or interrupted request state before it is exposed as live.
///
/// `generation_cancels` is the authoritative registry for work that can still
/// be cancelled. A historical stream can retain a running label after an
/// abrupt client/process exit, but it must not make Runtime Status or Chat look
/// busy once its request is absent from that registry.
pub fn reconcile_orphaned_generation_state(s: &mut AppState) -> Vec<LiveStreamSnapshot> {
    let active_request_ids = s.generation_cancels.keys().cloned().collect::<HashSet<_>>();
    let mut reconciled = Vec::new();

    for stream in &mut s.live_streams {
        if matches!(stream.status.as_str(), "running" | "streaming")
            && !active_request_ids.contains(&stream.request_id)
        {
            stream.status = "disconnected".to_string();
            reconciled.push(stream.clone());
        }
    }

    if let Some(current) = s.live_stream.as_mut() {
        if let Some(snapshot) = reconciled
            .iter()
            .find(|snapshot| snapshot.request_id == current.request_id)
        {
            *current = snapshot.clone();
        } else if matches!(current.status.as_str(), "running" | "streaming")
            && !active_request_ids.contains(&current.request_id)
        {
            current.status = "disconnected".to_string();
            reconciled.push(current.clone());
        }
    }

    if s.active_generation.as_ref().is_some_and(|generation| {
        !matches!(generation.status.as_str(), "running" | "streaming")
            || !active_request_ids.contains(&generation.id)
    }) {
        s.active_generation = None;
    }
    s.generation_sessions
        .retain(|request_id, _| active_request_ids.contains(request_id));

    reconciled
}

pub async fn begin_live_generation(
    state: &SharedState,
    source: &str,
    session_id: Option<String>,
    model: String,
) -> GenerationHandle {
    let mut s = state.write().await;
    let cancel = generation_token();
    s.generation_cancel = cancel.clone();
    s.cumulative_metrics.total_requests += 1;
    let request_id = uuid::Uuid::new_v4().to_string();
    s.generation_cancels
        .insert(request_id.clone(), cancel.clone());
    if let Some(session_id) = session_id.as_ref() {
        s.generation_sessions
            .insert(request_id.clone(), session_id.clone());
    }
    let started_at = chrono::Utc::now().to_rfc3339();
    s.active_generation = Some(GenerationRequest {
        id: request_id.clone(),
        source: source.to_string(),
        session_id,
        model: model.clone(),
        started_at: started_at.clone(),
        status: "running".to_string(),
    });
    let snapshot = LiveStreamSnapshot {
        request_id: request_id.clone(),
        source: source.to_string(),
        model,
        started_at,
        status: "running".to_string(),
        raw_output: String::new(),
        visible_output: String::new(),
        reasoning_output: String::new(),
        request_data: None,
        events: Vec::new(),
    };
    s.timeline.enqueue(
        &request_id,
        "request_started",
        serde_json::json!({"model":snapshot.model,"source":snapshot.source,"started_at":snapshot.started_at}),
    );
    push_live_stream_locked(&mut s, snapshot.clone());
    if let Some(handle) = s.app_handle.clone() {
        let _ = handle.emit("llm-stream-start", snapshot);
    }
    GenerationHandle { cancel, request_id }
}

/// Image work owns a separate durable queue and must wait for inference to be idle.
/// Keep the workflow's private cancellation token alive across the GPU handoff.
pub(crate) async fn suspend_workflow_for_image(
    state: &SharedState,
    id: &str,
) -> Option<GenerationRequest> {
    let mut s = state.write().await;
    let active = if s.active_generation.as_ref().is_some_and(|g| g.id == id) {
        s.active_generation.take()
    } else {
        None
    };
    s.generation_cancels.remove(id);
    s.generation_sessions.remove(id);
    s.generation_cancel = CancellationToken::new();
    for stream in &mut s.live_streams {
        if stream.request_id == id {
            stream.status = "waiting_image_tool".into();
        }
    }
    if let Some(stream) = s
        .live_stream
        .as_mut()
        .filter(|stream| stream.request_id == id)
    {
        stream.status = "waiting_image_tool".into();
    }
    active
}

pub(crate) async fn restore_workflow_after_image(
    state: &SharedState,
    id: &str,
    session: &str,
    cancel: CancellationToken,
    active: Option<GenerationRequest>,
) {
    if cancel.is_cancelled() {
        return;
    }
    let mut s = state.write().await;
    s.generation_cancels.insert(id.into(), cancel);
    s.generation_sessions.insert(id.into(), session.into());
    if s.active_generation.is_none() {
        s.active_generation = active;
    }
    for stream in &mut s.live_streams {
        if stream.request_id == id {
            stream.status = "running".into();
        }
    }
    if let Some(stream) = s
        .live_stream
        .as_mut()
        .filter(|stream| stream.request_id == id)
    {
        stream.status = "running".into();
    }
}

pub async fn cancel_all_generations(state: &SharedState) -> usize {
    let (handle, snapshots, count) = {
        let mut s = state.write().await;
        let request_ids = s.generation_cancels.keys().cloned().collect::<Vec<_>>();
        let count = request_ids.len();
        for cancel in s.generation_cancels.values() {
            cancel.cancel();
        }
        s.generation_cancel.cancel();
        s.generation_cancels.clear();
        s.generation_sessions.clear();
        if count > 0 {
            s.cumulative_metrics.total_cancellations += count as u64;
        }
        if s.active_generation
            .as_ref()
            .is_some_and(|active| request_ids.contains(&active.id))
        {
            s.active_generation = None;
        }

        let mut snapshots = Vec::with_capacity(count);
        for request_id in &request_ids {
            flush_pending_live_locked(&mut s, request_id, false);
            if let Some(snapshot) = update_live_stream_locked(&mut s, request_id, |stream| {
                stream.status = "cancelled".to_string();
            }) {
                snapshots.push(snapshot);
            }
        }
        (s.app_handle.clone(), snapshots, count)
    };

    if let Some(handle) = handle {
        for snapshot in snapshots {
            let _ = handle.emit("llm-stream-done", snapshot);
        }
    }
    count
}

pub async fn cancel_generation_for_request(state: &SharedState, request_id: &str) -> bool {
    let request_id = request_id.trim();
    if request_id.is_empty() {
        return false;
    }

    let (handle, snapshot, cancelled) = {
        let mut s = state.write().await;
        s.generation_sessions.remove(request_id);
        let cancelled = if let Some(cancel) = s.generation_cancels.remove(request_id) {
            cancel.cancel();
            s.cumulative_metrics.total_cancellations += 1;
            true
        } else {
            false
        };
        if cancelled {
            flush_pending_live_locked(&mut s, request_id, false);
        }
        let snapshot = cancelled.then(|| {
            update_live_stream_locked(&mut s, request_id, |stream| {
                stream.status = "cancelled".to_string();
            })
        });
        if cancelled
            && s.active_generation
                .as_ref()
                .is_some_and(|active| active.id == request_id)
        {
            s.active_generation = None;
        }
        (s.app_handle.clone(), snapshot.flatten(), cancelled)
    };

    if let (Some(handle), Some(snapshot)) = (handle, snapshot) {
        let _ = handle.emit("llm-stream-done", snapshot);
    }
    cancelled
}

/// Stop only GUI work for this conversation. The Context emergency stop uses
/// `cancel_all_generations` instead and can still stop API clients deliberately.
pub async fn cancel_generation_for_session(state: &SharedState, session_id: &str) -> usize {
    let (handle, snapshots, count) = {
        let mut s = state.write().await;
        let request_ids = s
            .generation_sessions
            .iter()
            .filter_map(|(request_id, owner)| (owner == session_id).then_some(request_id.clone()))
            .collect::<Vec<_>>();
        let mut snapshots = Vec::with_capacity(request_ids.len());
        let mut count = 0;
        for request_id in &request_ids {
            s.generation_sessions.remove(request_id);
            if let Some(cancel) = s.generation_cancels.remove(request_id) {
                cancel.cancel();
                count += 1;
            }
            flush_pending_live_locked(&mut s, request_id, false);
            if let Some(snapshot) = update_live_stream_locked(&mut s, request_id, |stream| {
                stream.status = "cancelled".to_string();
            }) {
                snapshots.push(snapshot);
            }
        }
        if count > 0 {
            s.cumulative_metrics.total_cancellations += count as u64;
        }
        if s.active_generation
            .as_ref()
            .is_some_and(|active| request_ids.contains(&active.id))
        {
            s.active_generation = None;
        }
        (s.app_handle.clone(), snapshots, count)
    };
    if let Some(handle) = handle {
        for snapshot in snapshots {
            let _ = handle.emit("llm-stream-done", snapshot);
        }
    }
    count
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct LiveStreamDelta {
    pub request_id: String,
    pub timestamp: String,
    pub kind: String,
    pub text: String,
}

pub async fn append_live_stream_delta(state: &SharedState, kind: &str, text: &str) {
    let request_id = {
        let s = state.read().await;
        s.live_stream
            .as_ref()
            .map(|stream| stream.request_id.clone())
            .or_else(|| {
                s.active_generation
                    .as_ref()
                    .map(|generation| generation.id.clone())
            })
    };
    if let Some(request_id) = request_id {
        append_live_stream_delta_for_request(state, &request_id, kind, text).await;
    }
}

/// Live-stream deltas are coalesced per request so the global state lock and
/// the `llm-stream-delta` IPC event are taken/emitted at most about once per
/// `LIVE_FLUSH_INTERVAL` per stream instead of once per token. Consecutive
/// deltas of the same kind are merged into one delta (same shape, longer
/// text), and the stored snapshot events match the emitted deltas exactly.
/// Non-streaming kinds (input, errors, tool events, replacements) and the
/// first output of a request flush immediately. A timer flushes leftovers so a
/// stalled stream is never more than one interval behind, and finish/cancel
/// flush synchronously before the terminal status.
const LIVE_FLUSH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(75);
const LIVE_FLUSH_MAX_PENDING: usize = 256;

struct PendingLiveMetrics {
    status: String,
    metrics: RuntimePerformanceMetrics,
}

struct PendingLive {
    deltas: Vec<LiveStreamDelta>,
    metrics: Option<PendingLiveMetrics>,
    last_flush: std::time::Instant,
    flush_scheduled: bool,
    saw_output: bool,
}

impl PendingLive {
    fn new() -> Self {
        Self {
            deltas: Vec::new(),
            metrics: None,
            // The first event of a stream is delivered immediately.
            last_flush: std::time::Instant::now()
                .checked_sub(LIVE_FLUSH_INTERVAL)
                .unwrap_or_else(std::time::Instant::now),
            flush_scheduled: false,
            saw_output: false,
        }
    }
}

static LIVE_PENDING: std::sync::LazyLock<Mutex<HashMap<String, PendingLive>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

fn is_output_kind(kind: &str) -> bool {
    matches!(
        kind,
        "content" | "content_replace" | "reasoning" | "tool_call" | "content_buffered"
    )
}

fn is_coalescible_kind(kind: &str) -> bool {
    matches!(
        kind,
        "content" | "reasoning" | "raw" | "content_buffered" | "tool_call"
    )
}

/// Append to the pending list, merging streaming text into the latest pending
/// delta of the same kind. Each kind feeds an independent output field
/// (raw/visible/reasoning), so interleaved raw+content tokens collapse into one
/// delta per kind per flush. Merging never crosses a non-streaming delta
/// (replacement, input, error, tool event), which keeps every order-sensitive
/// transition intact. Merged deltas keep their first chunk timestamp.
fn push_merged_delta(deltas: &mut Vec<LiveStreamDelta>, delta: LiveStreamDelta) {
    if is_coalescible_kind(&delta.kind) {
        for pending in deltas.iter_mut().rev() {
            if !is_coalescible_kind(&pending.kind) {
                break;
            }
            if pending.kind == delta.kind {
                pending.text.push_str(&delta.text);
                return;
            }
        }
    } else if delta.kind == "content_replace" {
        if let Some(last) = deltas
            .last_mut()
            .filter(|last| last.kind == "content_replace")
        {
            last.text = delta.text;
            return;
        }
    }
    deltas.push(delta);
}

fn discard_pending_live_metrics(request_id: &str) {
    if let Ok(mut pending) = LIVE_PENDING.lock() {
        if let Some(entry) = pending.get_mut(request_id) {
            entry.metrics = None;
        }
    }
}

fn apply_delta_to_stream(stream: &mut LiveStreamSnapshot, delta: &LiveStreamDelta) {
    match delta.kind.as_str() {
        "content" => stream.visible_output.push_str(&delta.text),
        "content_replace" => stream.visible_output = delta.text.clone(),
        "reasoning" => stream.reasoning_output.push_str(&delta.text),
        "raw" | "error" => stream.raw_output.push_str(&delta.text),
        "content_buffered" | "input" | "tool_call" => {}
        _ => stream.raw_output.push_str(&delta.text),
    }
    stream.events.push(LiveStreamEvent {
        timestamp: delta.timestamp.clone(),
        kind: delta.kind.clone(),
        text: delta.text.clone(),
    });
    if stream.events.len() > 500 {
        let excess = stream.events.len() - 500;
        stream.events.drain(0..excess);
    }
}

/// Apply everything pending for `request_id` to the state and emit the merged
/// deltas. Must be called with the state write lock held: draining only under
/// the lock keeps the pending buffer, final metrics and emitted event order
/// consistent across concurrent flushers.
fn flush_pending_live_locked(s: &mut AppState, request_id: &str, remove: bool) {
    let (deltas, metrics) = {
        let Ok(mut pending) = LIVE_PENDING.lock() else {
            return;
        };
        let taken = match pending.get_mut(request_id) {
            Some(entry) => {
                entry.last_flush = std::time::Instant::now();
                entry.flush_scheduled = false;
                (std::mem::take(&mut entry.deltas), entry.metrics.take())
            }
            None => return,
        };
        if remove {
            pending.remove(request_id);
        }
        taken
    };

    if let Some(metrics) = metrics {
        if let Some(active) = s
            .active_generation
            .as_mut()
            .filter(|active| active.id == request_id)
        {
            active.status = metrics.status;
        }
        s.last_generation_metrics = Some(metrics.metrics);
    }
    if deltas.is_empty() {
        return;
    }

    let Some(index) = s
        .live_streams
        .iter()
        .position(|stream| stream.request_id == request_id)
    else {
        // The stream was evicted from history; nothing left to update.
        if let Ok(mut pending) = LIVE_PENDING.lock() {
            pending.remove(request_id);
        }
        return;
    };

    let mut has_output = s.live_streams[index]
        .events
        .iter()
        .any(|event| is_output_kind(&event.kind));
    for delta in &deltas {
        let first_token = is_output_kind(&delta.kind) && !has_output;
        has_output |= is_output_kind(&delta.kind);
        if first_token {
            s.timeline.enqueue(
                request_id,
                "first_token",
                serde_json::json!({"channel": delta.kind}),
            );
        } else if matches!(delta.kind.as_str(), "error" | "tool_start" | "tool_result") {
            let data = serde_json::from_str(&delta.text)
                .unwrap_or_else(|_| serde_json::json!({"message": delta.text}));
            s.timeline.enqueue(request_id, &delta.kind, data);
        }
        apply_delta_to_stream(&mut s.live_streams[index], delta);
        if let Some(current) = s
            .live_stream
            .as_mut()
            .filter(|current| current.request_id == request_id)
        {
            apply_delta_to_stream(current, delta);
        }
    }

    // Emit while still holding the lock so two flushers for the same request
    // can never deliver their batches out of order.
    if let Some(handle) = s.app_handle.as_ref() {
        for delta in &deltas {
            let _ = handle.emit("llm-stream-delta", delta);
        }
    }
}

/// Apply any coalesced live output and metrics for a request immediately.
pub async fn flush_live_stream(state: &SharedState, request_id: &str) {
    let has_pending = LIVE_PENDING
        .lock()
        .map(|pending| {
            pending
                .get(request_id)
                .is_some_and(|entry| !entry.deltas.is_empty() || entry.metrics.is_some())
        })
        .unwrap_or(false);
    if has_pending {
        let mut s = state.write().await;
        flush_pending_live_locked(&mut s, request_id, false);
    }
}

fn schedule_live_flush(state: &SharedState, request_id: &str) {
    let state = state.clone();
    let request_id = request_id.to_string();
    tokio::spawn(async move {
        tokio::time::sleep(LIVE_FLUSH_INTERVAL).await;
        flush_live_stream(&state, &request_id).await;
    });
}

/// Record in-progress token metrics without touching the global lock; they
/// are applied with the next coalesced flush.
pub fn queue_live_generation_metrics(
    state: &SharedState,
    request_id: &str,
    status: String,
    metrics: RuntimePerformanceMetrics,
) {
    let schedule = {
        let Ok(mut pending) = LIVE_PENDING.lock() else {
            return;
        };
        let entry = pending
            .entry(request_id.to_string())
            .or_insert_with(PendingLive::new);
        entry.metrics = Some(PendingLiveMetrics { status, metrics });
        if entry.flush_scheduled {
            false
        } else {
            entry.flush_scheduled = true;
            true
        }
    };
    if schedule {
        schedule_live_flush(state, request_id);
    }
}

pub async fn append_live_stream_delta_for_request(
    state: &SharedState,
    request_id: &str,
    kind: &str,
    text: &str,
) {
    if text.is_empty() && kind != "content_replace" {
        return;
    }

    let delta = LiveStreamDelta {
        request_id: request_id.to_string(),
        timestamp: chrono::Utc::now().to_rfc3339(),
        kind: kind.to_string(),
        text: text.to_string(),
    };
    let (flush_now, schedule) = {
        let Ok(mut pending) = LIVE_PENDING.lock() else {
            return;
        };
        let entry = pending
            .entry(request_id.to_string())
            .or_insert_with(PendingLive::new);
        let first_output = is_output_kind(kind) && !entry.saw_output;
        entry.saw_output |= is_output_kind(kind);
        push_merged_delta(&mut entry.deltas, delta);
        let flush_now = !is_coalescible_kind(kind)
            || first_output
            || entry.last_flush.elapsed() >= LIVE_FLUSH_INTERVAL
            || entry.deltas.len() >= LIVE_FLUSH_MAX_PENDING;
        let schedule = !flush_now && !entry.flush_scheduled;
        if schedule {
            entry.flush_scheduled = true;
        }
        (flush_now, schedule)
    };

    if flush_now {
        let mut s = state.write().await;
        flush_pending_live_locked(&mut s, request_id, false);
    } else if schedule {
        schedule_live_flush(state, request_id);
    }
}

pub(crate) fn trace_request_value(
    value: &serde_json::Value,
    key: &str,
    depth: usize,
) -> serde_json::Value {
    if depth > 12 {
        return serde_json::Value::String("[nested data omitted]".to_string());
    }
    let key = key.to_ascii_lowercase();
    if matches!(
        key.as_str(),
        "api_key"
            | "apikey"
            | "x-api-key"
            | "authorization"
            | "password"
            | "secret"
            | "client_secret"
            | "private_key"
            | "token"
            | "access_token"
            | "refresh_token"
            | "credential"
            | "credentials"
    ) || key.ends_with("_password")
        || key.ends_with("_secret")
    {
        return serde_json::Value::String("[redacted credential]".to_string());
    }
    match value {
        serde_json::Value::String(text) => {
            if text.starts_with("data:") && text.contains(";base64,") {
                return serde_json::Value::String(format!(
                    "[base64 media omitted: {} chars]",
                    text.chars().count()
                ));
            }
            let length = text.chars().count();
            if length > 16_000 {
                let preview: String = text.chars().take(16_000).collect();
                serde_json::Value::String(format!(
                    "{preview}\n[{} more characters omitted]",
                    length - 16_000
                ))
            } else {
                value.clone()
            }
        }
        serde_json::Value::Array(items) => {
            let mut output = items
                .iter()
                .take(100)
                .map(|item| trace_request_value(item, key.as_str(), depth + 1))
                .collect::<Vec<_>>();
            if items.len() > 100 {
                output.push(serde_json::Value::String(format!(
                    "[{} more items omitted]",
                    items.len() - 100
                )));
            }
            serde_json::Value::Array(output)
        }
        serde_json::Value::Object(fields) => serde_json::Value::Object(
            fields
                .iter()
                .map(|(name, value)| (name.clone(), trace_request_value(value, name, depth + 1)))
                .collect(),
        ),
        _ => value.clone(),
    }
}

/// Keep a bounded request preview for the local trace inspector. HTTP auth
/// headers are never included; saved browser archives explicitly discard it.
pub async fn capture_live_stream_request_for_request(
    state: &SharedState,
    request_id: &str,
    method: &str,
    path: &str,
    body: &serde_json::Value,
) {
    let preview = serde_json::json!({
        "method": method,
        "path": path,
        "body": trace_request_value(body, "body", 0),
    });
    let serialized = serde_json::to_string_pretty(&preview).unwrap_or_default();
    let request_data = if serialized.chars().count() > 100_000 {
        let prefix: String = serialized.chars().take(100_000).collect();
        format!("{prefix}\n[request preview truncated at 100,000 characters]")
    } else {
        serialized
    };
    let (handle, snapshot) = {
        let mut app = state.write().await;
        // The preview is redacted/size-capped by the timeline writer thread,
        // outside this lock.
        app.timeline.enqueue(request_id, "request_input", preview);
        let snapshot = update_live_stream_locked(&mut app, request_id, |stream| {
            stream.request_data = Some(request_data);
        });
        (app.app_handle.clone(), snapshot)
    };
    if let (Some(handle), Some(snapshot)) = (handle, snapshot) {
        let _ = handle.emit("llm-stream-update", snapshot);
    }
}

fn push_live_stream_locked(s: &mut AppState, snapshot: LiveStreamSnapshot) {
    if let Some(existing) = s
        .live_streams
        .iter_mut()
        .find(|stream| stream.request_id == snapshot.request_id)
    {
        *existing = snapshot.clone();
    } else {
        s.live_streams.push(snapshot.clone());
        if s.live_streams.len() > 30 {
            let excess = s.live_streams.len() - 30;
            s.live_streams.drain(0..excess);
        }
    }
    s.live_stream = Some(snapshot);
}

fn update_live_stream_locked<F>(
    s: &mut AppState,
    request_id: &str,
    update: F,
) -> Option<LiveStreamSnapshot>
where
    F: FnOnce(&mut LiveStreamSnapshot),
{
    let index = s
        .live_streams
        .iter()
        .position(|stream| stream.request_id == request_id)?;
    update(&mut s.live_streams[index]);
    let snapshot = s.live_streams[index].clone();
    if s.live_stream
        .as_ref()
        .map(|stream| stream.request_id == request_id)
        .unwrap_or(false)
    {
        s.live_stream = Some(snapshot.clone());
    }
    Some(snapshot)
}

pub fn summarize_reasoning_tokens(
    total_completion_tokens: Option<u32>,
    visible_text: &str,
    reasoning_text: &str,
) -> u32 {
    if reasoning_text.trim().is_empty() {
        return 0;
    }

    if let Some(total_completion_tokens) = total_completion_tokens {
        let visible_chars = visible_text.chars().count() as u32;
        let reasoning_chars = reasoning_text.chars().count() as u32;
        let total_chars = visible_chars + reasoning_chars;
        if total_chars > 0 {
            let estimated = ((total_completion_tokens as f64)
                * (reasoning_chars as f64 / total_chars as f64))
                .round() as u32;
            return estimated.min(total_completion_tokens);
        }
    }

    crate::normalize::think_strip::estimate_token_count(reasoning_text)
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn token_progress_stays_in_memory_and_tool_first_token_is_persisted_once() {
        let state = Arc::new(RwLock::new(AppState::new(AppConfig::default()).unwrap()));
        let generation = begin_live_generation(&state, "api", None, "fixture.gguf".into()).await;
        let started = std::time::Instant::now();
        for count in 1..=100 {
            crate::api::completions::publish_live_generation_metrics(
                &state,
                "api",
                "fixture.gguf",
                &generation.request_id,
                "2026-11-20T12:00:00Z",
                started,
                Some(started),
                count,
            )
            .await;
            append_live_stream_delta_for_request(
                &state,
                &generation.request_id,
                "tool_call",
                "fragment",
            )
            .await;
        }
        // Token deltas and live metrics are coalesced off the global lock.
        super::flush_live_stream(&state, &generation.request_id).await;
        {
            let s = state.read().await;
            let events = s
                .with_flushed_session_db(|db| db.request_timeline(&generation.request_id))
                .unwrap()
                .unwrap();
            assert_eq!(events.iter().filter(|e| e.kind == "performance").count(), 0);
            assert_eq!(events.iter().filter(|e| e.kind == "first_token").count(), 1);
            assert_eq!(
                s.last_generation_metrics
                    .as_ref()
                    .unwrap()
                    .completion_tokens,
                Some(100)
            );
        }
        let metrics = state.read().await.last_generation_metrics.clone().unwrap();
        state.write().await.record_generation_metrics(metrics);
        let s = state.read().await;
        assert_eq!(
            s.with_flushed_session_db(|db| db.request_timeline(&generation.request_id))
                .unwrap()
                .unwrap()
                .iter()
                .filter(|e| e.kind == "performance")
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn image_handoff_keeps_workflow_token_alive_and_other_inference_registered() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("isolated test state"),
        ));
        let parent =
            super::begin_live_generation(&state, "gui", Some("chat".into()), "fixture.gguf".into())
                .await;
        let other = super::begin_live_generation(&state, "api", None, "fixture.gguf".into()).await;
        let suspended = super::suspend_workflow_for_image(&state, &parent.request_id).await;
        {
            let s = state.read().await;
            assert!(!s.generation_cancels.contains_key(&parent.request_id));
            assert!(s.generation_cancels.contains_key(&other.request_id));
            assert_eq!(s.active_generation.as_ref().unwrap().id, other.request_id);
            s.generation_cancel.cancel();
        }
        assert!(!parent.cancel.is_cancelled());
        super::restore_workflow_after_image(
            &state,
            &parent.request_id,
            "chat",
            parent.cancel.clone(),
            suspended,
        )
        .await;
        assert!(state
            .read()
            .await
            .generation_cancels
            .contains_key(&parent.request_id));
        super::cancel_generation_for_session(&state, "chat").await;
        assert!(parent.cancel.is_cancelled());
    }
    use super::{
        append_live_stream_delta_for_request, begin_api_generation, begin_live_generation,
        cancel_all_generations, cancel_generation_for_request, cancel_generation_for_session,
        capture_live_stream_request_for_request, finish_generation_for_request,
        reconcile_orphaned_generation_state, AppState, GenerationDropGuard,
    };
    use crate::config::AppConfig;
    use std::sync::Arc;
    use tokio::sync::RwLock;

    #[tokio::test]
    async fn coalesced_deltas_are_merged_and_nothing_is_lost_on_finish() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));
        let generation = begin_api_generation(&state, "model-a".to_string()).await;
        let id = generation.request_id.clone();
        // First output flushes immediately so time-to-first-token stays live.
        append_live_stream_delta_for_request(&state, &id, "content", "a").await;
        assert_eq!(
            state
                .read()
                .await
                .live_stream
                .as_ref()
                .unwrap()
                .visible_output,
            "a"
        );
        for _ in 0..50 {
            append_live_stream_delta_for_request(&state, &id, "raw", "r").await;
            append_live_stream_delta_for_request(&state, &id, "content", "b").await;
        }
        finish_generation_for_request(&state, &id, "completed").await;

        let s = state.read().await;
        let stream = s
            .live_streams
            .iter()
            .find(|stream| stream.request_id == id)
            .unwrap();
        assert_eq!(stream.visible_output, format!("a{}", "b".repeat(50)));
        assert_eq!(stream.raw_output, "r".repeat(50));
        assert_eq!(stream.status, "completed");
        // Replaying the stored events reproduces the outputs exactly.
        let replayed_content: String = stream
            .events
            .iter()
            .filter(|event| event.kind == "content")
            .map(|event| event.text.as_str())
            .collect();
        assert_eq!(replayed_content, stream.visible_output);
        // The mirror of the current stream matches the history entry.
        let current = s.live_stream.as_ref().unwrap();
        assert_eq!(current.visible_output, stream.visible_output);
        assert_eq!(current.events.len(), stream.events.len());
    }

    #[tokio::test]
    async fn stalled_stream_is_flushed_by_timer() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));
        let generation = begin_api_generation(&state, "model-a".to_string()).await;
        let id = generation.request_id.clone();
        append_live_stream_delta_for_request(&state, &id, "content", "a").await;
        append_live_stream_delta_for_request(&state, &id, "content", "b").await;
        tokio::time::sleep(super::LIVE_FLUSH_INTERVAL * 3).await;
        assert_eq!(
            state
                .read()
                .await
                .live_stream
                .as_ref()
                .unwrap()
                .visible_output,
            "ab"
        );
    }

    #[test]
    fn merging_keeps_kinds_ordered_and_replacements_collapse() {
        let delta = |kind: &str, text: &str| super::LiveStreamDelta {
            request_id: "r".into(),
            timestamp: "t".into(),
            kind: kind.into(),
            text: text.into(),
        };
        let mut deltas = Vec::new();
        for (kind, text) in [
            ("content", "a"),
            ("content", "b"),
            ("reasoning", "x"),
            ("content", "c"),
            ("content_replace", "1"),
            ("content_replace", "2"),
            ("tool_start", "{}"),
            ("tool_start", "{}"),
        ] {
            super::push_merged_delta(&mut deltas, delta(kind, text));
        }
        let shape = deltas
            .iter()
            .map(|delta| (delta.kind.as_str(), delta.text.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            shape,
            vec![
                ("content", "abc"),
                ("reasoning", "x"),
                ("content_replace", "2"),
                ("tool_start", "{}"),
                ("tool_start", "{}"),
            ]
        );
    }

    #[tokio::test]
    async fn swap_gate_counts_every_in_flight_request_not_just_the_newest() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));
        let first = begin_api_generation(&state, "model-a".to_string()).await;
        let second = begin_api_generation(&state, "model-a".to_string()).await;
        // Finishing the newest request clears `active_generation`, but the
        // first one is still running and must keep blocking swaps.
        finish_generation_for_request(&state, &second.request_id, "completed").await;
        assert!(state.read().await.active_generation.is_none());
        assert!(state.read().await.inference_in_flight());
        finish_generation_for_request(&state, &first.request_id, "completed").await;
        assert!(!state.read().await.inference_in_flight());
        // A request waiting for (or holding) a scheduler slot also counts.
        let scheduler = state.read().await.request_scheduler.clone();
        let permit = scheduler.acquire().await;
        assert!(state.read().await.inference_in_flight());
        drop(permit);
        assert!(!state.read().await.inference_in_flight());
    }

    #[tokio::test]
    async fn queued_request_fails_cleanly_when_the_model_changed() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));
        {
            let mut s = state.write().await;
            s.loaded_model = Some("model-a.gguf".into());
            s.process.set_state_running();
        }
        assert!(crate::api::completions::acquire_api_slot(
            &state,
            "model-a.gguf",
            0,
            None,
            None,
            &Default::default()
        )
        .await
        .is_ok());
        state.write().await.loaded_model = Some("model-b.gguf".into());
        assert!(crate::api::completions::acquire_api_slot(
            &state,
            "model-a.gguf",
            0,
            None,
            None,
            &Default::default()
        )
        .await
        .is_err());
        // The refused request released its slot.
        assert!(!state.read().await.request_scheduler.has_in_flight());
    }

    #[tokio::test]
    async fn request_trace_exposes_prompt_but_not_credentials_or_embedded_media() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));
        let generation = begin_api_generation(&state, "test-model".into()).await;
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "hello trace"}],
            "api_key": "never-show-this-key",
            "image_url": "data:image/png;base64,AAAA",
        });
        capture_live_stream_request_for_request(
            &state,
            &generation.request_id,
            "POST",
            "/v1/chat/completions",
            &body,
        )
        .await;
        let app = state.read().await;
        let data = app
            .live_stream
            .as_ref()
            .unwrap()
            .request_data
            .as_ref()
            .unwrap();
        assert!(data.contains("hello trace"));
        assert!(data.contains("/v1/chat/completions"));
        assert!(!data.contains("never-show-this-key"));
        assert!(!data.contains("data:image/png;base64,AAAA"));
    }

    #[tokio::test]
    async fn starting_second_api_generation_does_not_cancel_first() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));

        let first = begin_api_generation(&state, "model-a".to_string()).await;
        let second = begin_api_generation(&state, "model-b".to_string()).await;

        assert!(!first.cancel.is_cancelled());
        assert!(!second.cancel.is_cancelled());

        let cancelled = cancel_all_generations(&state).await;

        assert_eq!(cancelled, 2);
        assert!(first.cancel.is_cancelled());
        assert!(second.cancel.is_cancelled());

        let s = state.read().await;
        assert!(s.generation_cancels.is_empty());
        assert!(s.active_generation.is_none());
        assert!(s
            .live_streams
            .iter()
            .all(|stream| stream.status == "cancelled"));
    }

    #[tokio::test]
    async fn orphaned_running_generation_reconciles_to_disconnected() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));
        let generation = begin_live_generation(
            &state,
            "gui",
            Some("orphaned-chat".to_string()),
            "model-a".to_string(),
        )
        .await;

        let mut s = state.write().await;
        s.generation_cancels.remove(&generation.request_id);
        let repaired = reconcile_orphaned_generation_state(&mut s);

        assert_eq!(repaired.len(), 1);
        assert_eq!(repaired[0].request_id, generation.request_id);
        assert_eq!(repaired[0].status, "disconnected");
        assert!(s.active_generation.is_none());
        assert!(s.generation_sessions.is_empty());
        assert_eq!(
            s.live_stream.as_ref().map(|stream| stream.status.as_str()),
            Some("disconnected")
        );
        assert_eq!(
            s.live_streams
                .iter()
                .find(|stream| stream.request_id == generation.request_id)
                .map(|stream| stream.status.as_str()),
            Some("disconnected")
        );
    }

    #[tokio::test]
    async fn registered_running_generation_is_not_reconciled() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));
        let generation = begin_api_generation(&state, "model-a".to_string()).await;

        let mut s = state.write().await;
        let repaired = reconcile_orphaned_generation_state(&mut s);

        assert!(repaired.is_empty());
        assert_eq!(
            s.active_generation.as_ref().map(|active| &active.id),
            Some(&generation.request_id)
        );
        assert_eq!(
            s.live_stream.as_ref().map(|stream| stream.status.as_str()),
            Some("running")
        );
    }

    #[tokio::test]
    async fn stopping_one_chat_does_not_cancel_api_or_other_chat_work() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));
        let first = begin_live_generation(
            &state,
            "gui",
            Some("chat-a".to_string()),
            "model-a".to_string(),
        )
        .await;
        let second = begin_live_generation(
            &state,
            "gui",
            Some("chat-b".to_string()),
            "model-a".to_string(),
        )
        .await;
        let api = begin_api_generation(&state, "model-a".to_string()).await;

        assert_eq!(cancel_generation_for_session(&state, "chat-a").await, 1);
        assert!(first.cancel.is_cancelled());
        assert!(!second.cancel.is_cancelled());
        assert!(!api.cancel.is_cancelled());
        let s = state.read().await;
        assert!(!s.generation_cancels.contains_key(&first.request_id));
        assert!(s.generation_cancels.contains_key(&second.request_id));
        assert!(s.generation_cancels.contains_key(&api.request_id));
        assert_eq!(
            s.live_streams
                .iter()
                .find(|stream| stream.request_id == first.request_id)
                .map(|stream| stream.status.as_str()),
            Some("cancelled")
        );
    }

    #[tokio::test]
    async fn stopping_one_request_leaves_other_requests_running() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));
        let first = begin_api_generation(&state, "model-a".to_string()).await;
        let second = begin_api_generation(&state, "model-b".to_string()).await;

        assert!(cancel_generation_for_request(&state, &first.request_id).await);
        assert!(first.cancel.is_cancelled());
        assert!(!second.cancel.is_cancelled());
        assert!(!cancel_generation_for_request(&state, "missing-request").await);

        let s = state.read().await;
        assert!(!s.generation_cancels.contains_key(&first.request_id));
        assert!(s.generation_cancels.contains_key(&second.request_id));
        assert_eq!(s.cumulative_metrics.total_cancellations, 1);
        assert_eq!(
            s.live_streams
                .iter()
                .find(|stream| stream.request_id == first.request_id)
                .map(|stream| stream.status.as_str()),
            Some("cancelled")
        );
        assert_eq!(
            s.live_streams
                .iter()
                .find(|stream| stream.request_id == second.request_id)
                .map(|stream| stream.status.as_str()),
            Some("running")
        );
    }

    #[tokio::test]
    async fn buffered_content_events_do_not_duplicate_raw_log_output() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));

        let generation = begin_api_generation(&state, "model-a".to_string()).await;
        append_live_stream_delta_for_request(&state, &generation.request_id, "raw", "Hello").await;
        append_live_stream_delta_for_request(
            &state,
            &generation.request_id,
            "content_buffered",
            "Hello",
        )
        .await;

        let s = state.read().await;
        let stream = s.live_stream.as_ref().expect("stream should exist");
        assert_eq!(stream.raw_output, "Hello");
        assert_eq!(stream.events.len(), 2);
        assert_eq!(stream.events[1].kind, "content_buffered");
    }

    #[tokio::test]
    async fn request_input_is_recorded_without_polluting_model_output() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));

        let generation = begin_live_generation(
            &state,
            "gui",
            Some("session-input".to_string()),
            "model-a".to_string(),
        )
        .await;
        append_live_stream_delta_for_request(
            &state,
            &generation.request_id,
            "input",
            "hello from the user",
        )
        .await;

        let s = state.read().await;
        let stream = s.live_stream.as_ref().expect("stream should exist");
        assert!(stream.raw_output.is_empty());
        assert!(stream.visible_output.is_empty());
        assert_eq!(stream.events.len(), 1);
        assert_eq!(stream.events[0].kind, "input");
        assert_eq!(stream.events[0].text, "hello from the user");
    }

    #[tokio::test]
    async fn request_scoped_updates_do_not_cross_interleaved_generations() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));

        let gui = begin_live_generation(
            &state,
            "gui",
            Some("session-a".to_string()),
            "model-a".to_string(),
        )
        .await;
        let api = begin_api_generation(&state, "model-b".to_string()).await;

        append_live_stream_delta_for_request(&state, &gui.request_id, "raw", "gui raw").await;
        append_live_stream_delta_for_request(&state, &gui.request_id, "content", "gui text").await;
        append_live_stream_delta_for_request(&state, &api.request_id, "raw", "api raw").await;

        let s = state.read().await;
        let gui_stream = s
            .live_streams
            .iter()
            .find(|stream| stream.request_id == gui.request_id)
            .expect("GUI stream should remain in history");
        let api_stream = s
            .live_streams
            .iter()
            .find(|stream| stream.request_id == api.request_id)
            .expect("API stream should remain in history");
        assert_eq!(gui_stream.raw_output, "gui raw");
        assert_eq!(gui_stream.visible_output, "gui text");
        assert_eq!(api_stream.raw_output, "api raw");
        assert!(api_stream.visible_output.is_empty());
        assert_eq!(
            s.live_stream.as_ref().map(|stream| &stream.request_id),
            Some(&api.request_id)
        );
    }

    #[tokio::test]
    async fn request_scoped_finish_updates_history_and_cleans_only_its_cancel() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));

        let gui = begin_live_generation(
            &state,
            "gui",
            Some("session-a".to_string()),
            "model-a".to_string(),
        )
        .await;
        let api = begin_api_generation(&state, "model-b".to_string()).await;

        finish_generation_for_request(&state, &gui.request_id, "completed").await;

        {
            let s = state.read().await;
            let gui_stream = s
                .live_streams
                .iter()
                .find(|stream| stream.request_id == gui.request_id)
                .expect("GUI stream should remain in history");
            let api_stream = s
                .live_streams
                .iter()
                .find(|stream| stream.request_id == api.request_id)
                .expect("API stream should remain in history");
            assert_eq!(gui_stream.status, "completed");
            assert_eq!(api_stream.status, "running");
            assert!(!s.generation_cancels.contains_key(&gui.request_id));
            assert!(s.generation_cancels.contains_key(&api.request_id));
            assert_eq!(
                s.live_stream.as_ref().map(|stream| &stream.request_id),
                Some(&api.request_id)
            );
            assert_eq!(
                s.active_generation.as_ref().map(|active| &active.id),
                Some(&api.request_id)
            );
        }

        finish_generation_for_request(&state, &api.request_id, "completed").await;

        let s = state.read().await;
        assert!(s.generation_cancels.is_empty());
        assert!(s.active_generation.is_none());
        assert_eq!(
            s.live_stream.as_ref().map(|stream| stream.status.as_str()),
            Some("completed")
        );
        assert!(s
            .live_streams
            .iter()
            .all(|stream| stream.status == "completed"));
    }

    #[tokio::test]
    async fn cancellation_is_terminal_when_worker_finishes_after_cancel() {
        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("state should initialize"),
        ));

        let generation = begin_live_generation(
            &state,
            "gui",
            Some("session-a".to_string()),
            "model-a".to_string(),
        )
        .await;

        assert_eq!(cancel_all_generations(&state).await, 1);
        finish_generation_for_request(&state, &generation.request_id, "completed").await;

        let s = state.read().await;
        let stream = s
            .live_streams
            .iter()
            .find(|stream| stream.request_id == generation.request_id)
            .expect("cancelled stream should remain in history");
        assert_eq!(stream.status, "cancelled");
        assert!(s.generation_cancels.is_empty());
    }

    #[tokio::test]
    async fn terminal_guard_drop_preserves_completed_and_error_statuses() {
        for terminal_status in ["completed", "error"] {
            let state = Arc::new(RwLock::new(
                AppState::new(AppConfig::default()).expect("state should initialize"),
            ));
            let generation = begin_api_generation(&state, "model-a".to_string()).await;
            let request_id = generation.request_id.clone();
            let cancellation = generation.cancel.clone();
            let guard =
                GenerationDropGuard::new(state.clone(), request_id.clone(), generation.cancel);

            // SSE producers must perform these two operations before yielding a
            // terminal frame because clients commonly drop immediately on it.
            guard.mark_completed();
            finish_generation_for_request(&state, &request_id, terminal_status).await;
            drop(guard);
            tokio::task::yield_now().await;

            assert!(!cancellation.is_cancelled());
            let state = state.read().await;
            let stream = state
                .live_streams
                .iter()
                .find(|stream| stream.request_id == request_id)
                .expect("terminal stream should remain in history");
            assert_eq!(stream.status, terminal_status);
        }
    }
}
