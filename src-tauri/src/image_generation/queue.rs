use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use tokio_util::sync::CancellationToken;

use super::{ImageGenerationProgress, ImageGenerationRequest, ImageGenerationResult};

pub const DEFAULT_MAX_QUEUED_IMAGE_JOBS: usize = 4;
pub const MAX_RECENT_IMAGE_JOBS: usize = 32;

#[derive(Debug, Clone)]
pub struct QueuedImageWork {
    pub id: String,
    pub request: ImageGenerationRequest,
    pub persist_user_turn: bool,
    pub cancel: CancellationToken,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageJobRecord {
    pub id: String,
    pub status: String,
    pub stage: String,
    pub message: String,
    pub source: String,
    pub client: Option<String>,
    pub correlation_id: Option<String>,
    pub session_id: Option<String>,
    pub prompt: String,
    pub has_reference_image: bool,
    #[serde(default)]
    pub bundle_id: Option<String>,
    #[serde(default)]
    pub profile_id: Option<String>,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub cfg_scale: Option<f32>,
    #[serde(default)]
    pub sampling_method: Option<String>,
    #[serde(default)]
    pub reference_strength: Option<f32>,
    #[serde(default = "default_visual_type")]
    pub visual_type: String,
    pub queue_position: u32,
    pub jobs_ahead: u32,
    pub progress: f32,
    pub current_step: u32,
    pub total_steps: u32,
    pub elapsed_seconds: f64,
    pub eta_seconds: Option<f64>,
    pub created_at: String,
    pub started_at: Option<String>,
    pub updated_at: String,
    pub done: bool,
    pub error: Option<String>,
    pub result: Option<ImageGenerationResult>,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    #[serde(default)]
    pub chat_restore_required: bool,
    #[serde(default = "default_chat_restore_status")]
    pub chat_restore_status: String,
}

fn default_chat_restore_status() -> String {
    "not_required".to_string()
}

fn default_visual_type() -> String {
    "image".to_string()
}

impl ImageJobRecord {
    pub fn queued(
        id: String,
        request: &ImageGenerationRequest,
        source: String,
        client: Option<String>,
        correlation_id: Option<String>,
        idempotency_key: Option<String>,
    ) -> Self {
        let now = chrono::Utc::now().to_rfc3339();
        Self {
            id,
            status: "queued".to_string(),
            stage: "queued".to_string(),
            message: "Queued".to_string(),
            source,
            client,
            correlation_id,
            session_id: request.session_id.clone(),
            prompt: request.prompt.clone(),
            has_reference_image: request.reference_image.is_some(),
            bundle_id: request.bundle_id.clone(),
            profile_id: request.profile_id.clone(),
            width: request.width.unwrap_or(0),
            height: request.height.unwrap_or(0),
            seed: request.seed,
            cfg_scale: request.cfg_scale,
            sampling_method: request.sampling_method.clone(),
            reference_strength: request.reference_strength,
            visual_type: request
                .visual_type
                .clone()
                .unwrap_or_else(default_visual_type),
            queue_position: 0,
            jobs_ahead: 0,
            progress: 0.0,
            current_step: 0,
            total_steps: request.steps.unwrap_or(0),
            elapsed_seconds: 0.0,
            eta_seconds: None,
            created_at: now.clone(),
            started_at: None,
            updated_at: now,
            done: false,
            error: None,
            result: None,
            idempotency_key,
            chat_restore_required: false,
            chat_restore_status: default_chat_restore_status(),
        }
    }

    pub fn apply_progress(&mut self, progress: &ImageGenerationProgress) {
        // The worker owns the durable terminal transition because it also
        // attaches the ImageGenerationResult. Native progress may announce a
        // terminal stage a few milliseconds earlier; keep the managed record
        // running until the result is committed atomically.
        self.status = if progress.done {
            "running".to_string()
        } else {
            progress.status.clone()
        };
        self.stage = progress.stage.clone();
        self.message = progress.message.clone();
        self.progress = progress.progress;
        self.current_step = progress.current_step;
        self.total_steps = progress.total_steps;
        self.elapsed_seconds = progress.elapsed_seconds;
        self.eta_seconds = progress.eta_seconds;
        self.updated_at = progress.updated_at.clone();
        self.done = false;
        self.error = progress.error.clone();
        if self.started_at.is_none() && self.status == "running" {
            self.started_at = Some(progress.started_at.clone());
        }
        if self.status != "queued" {
            self.queue_position = 0;
            self.jobs_ahead = 0;
        }
        match progress.stage.as_str() {
            "unloading_chat" | "loading_image" => {
                self.chat_restore_required = true;
                self.chat_restore_status = "pending".to_string();
            }
            "restoring_chat" => {
                self.chat_restore_required = true;
                self.chat_restore_status = "restoring".to_string();
            }
            _ => {}
        }
    }

    pub fn finish(&mut self, result: ImageGenerationResult) {
        self.status = result.status.clone();
        self.stage = result.status.clone();
        self.message = match result.status.as_str() {
            "completed" => "Image ready".to_string(),
            "cancelled" => "Image generation cancelled".to_string(),
            _ => result
                .error
                .clone()
                .unwrap_or_else(|| "Image generation failed".to_string()),
        };
        self.progress = if result.status == "completed" {
            1.0
        } else {
            self.progress
        };
        self.elapsed_seconds = result.elapsed_seconds;
        self.eta_seconds = None;
        self.updated_at = chrono::Utc::now().to_rfc3339();
        self.done = true;
        self.error = result.error.clone();
        self.result = Some(result);
        if let Some(result) = self.result.as_ref() {
            self.chat_restore_required = result.chat_restore_required;
            self.chat_restore_status = result.chat_restore_status.clone();
        }
        self.queue_position = 0;
        self.jobs_ahead = 0;
    }

    pub fn cancel_while_queued(&mut self) {
        self.status = "cancelled".to_string();
        self.stage = "cancelled".to_string();
        self.message = "Cancelled before generation started".to_string();
        self.updated_at = chrono::Utc::now().to_rfc3339();
        self.done = true;
        self.error = None;
        self.queue_position = 0;
        self.jobs_ahead = 0;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageQueueSnapshot {
    pub revision: u64,
    pub capacity: usize,
    #[serde(default)]
    pub blocked_reason: Option<String>,
    pub active_job: Option<ImageJobRecord>,
    pub queued_jobs: Vec<ImageJobRecord>,
    pub recent_jobs: Vec<ImageJobRecord>,
}

pub fn persist_queue_snapshot(snapshot: &ImageQueueSnapshot) -> Result<(), String> {
    let path = crate::config::app_support_dir().join("image-jobs.json");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("Could not create image job history folder: {error}"))?;
    }
    let bytes = serde_json::to_vec_pretty(snapshot)
        .map_err(|error| format!("Could not serialize image job history: {error}"))?;
    std::fs::write(path, bytes)
        .map_err(|error| format!("Could not persist image job history: {error}"))
}

pub fn load_recovered_records(capacity: usize) -> (VecDeque<ImageJobRecord>, u64) {
    let path = crate::config::app_support_dir().join("image-jobs.json");
    let Ok(bytes) = std::fs::read(path) else {
        return (VecDeque::new(), 0);
    };
    let Ok(snapshot) = serde_json::from_slice::<ImageQueueSnapshot>(&bytes) else {
        tracing::warn!("Ignoring unreadable persisted image job history");
        return (VecDeque::new(), 0);
    };
    let mut seen = HashSet::new();
    let mut records = VecDeque::new();
    let mut recent_jobs = snapshot.recent_jobs;
    // Snapshots expose recent jobs newest-first for clients. Internally records
    // stay oldest-first so bounded-history trimming removes the oldest job.
    recent_jobs.reverse();
    for mut record in recent_jobs
        .into_iter()
        .chain(snapshot.active_job)
        .chain(snapshot.queued_jobs)
    {
        if !seen.insert(record.id.clone()) {
            continue;
        }
        if !record.done {
            let was_active = record.status == "running";
            record.status = if was_active {
                "failed".to_string()
            } else {
                "cancelled".to_string()
            };
            record.stage = record.status.clone();
            record.message = if was_active {
                "Image job was interrupted when InferenceBridge stopped".to_string()
            } else {
                "Queued image job was cancelled when InferenceBridge stopped".to_string()
            };
            record.error = Some("application_restarted".to_string());
            record.done = true;
            record.queue_position = 0;
            record.jobs_ahead = 0;
            record.eta_seconds = None;
            record.updated_at = chrono::Utc::now().to_rfc3339();
        }
        records.push_back(record);
    }
    trim_terminal_history(&mut records);
    let revision = snapshot.revision.wrapping_add(1).max(1);
    let recovered = ImageQueueSnapshot {
        revision,
        capacity,
        blocked_reason: None,
        active_job: None,
        queued_jobs: Vec::new(),
        recent_jobs: records.iter().cloned().collect(),
    };
    if let Err(error) = persist_queue_snapshot(&recovered) {
        tracing::warn!(%error, "Could not persist recovered image job history");
    }
    (records, revision)
}

impl ImageQueueSnapshot {
    pub fn empty(capacity: usize) -> Self {
        Self {
            revision: 0,
            capacity,
            blocked_reason: None,
            active_job: None,
            queued_jobs: Vec::new(),
            recent_jobs: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageJobEvent {
    pub revision: u64,
    pub kind: String,
    pub job: Option<ImageJobRecord>,
    pub snapshot: ImageQueueSnapshot,
}

pub fn recompute_queue_positions(
    queue: &VecDeque<QueuedImageWork>,
    records: &mut VecDeque<ImageJobRecord>,
) {
    let has_active = records
        .iter()
        .any(|record| record.status == "running" && !record.done);
    for (index, work) in queue.iter().enumerate() {
        if let Some(record) = records.iter_mut().find(|record| record.id == work.id) {
            record.status = "queued".to_string();
            record.stage = "queued".to_string();
            record.queue_position = index as u32 + 1;
            record.jobs_ahead = index as u32 + u32::from(has_active);
            record.message = match record.jobs_ahead {
                0 => "Queued - next image job".to_string(),
                1 => "Queued - 1 image job ahead".to_string(),
                count => format!("Queued - {count} image jobs ahead"),
            };
            record.updated_at = chrono::Utc::now().to_rfc3339();
        }
    }
}

/// Atomically remove every queued image job and mark the currently running
/// job for cancellation. The caller owns cancellation of the active native
/// process token so this state transition and the process signal can be
/// coordinated with queue event publication.
pub fn request_cancel_all_image_jobs(
    queue: &mut VecDeque<QueuedImageWork>,
    records: &mut VecDeque<ImageJobRecord>,
) -> (usize, bool) {
    queue.clear();
    let mut cancelled = 0;
    let mut has_running = false;
    let now = chrono::Utc::now().to_rfc3339();

    for record in records.iter_mut().filter(|record| !record.done) {
        match record.status.as_str() {
            "queued" => {
                record.cancel_while_queued();
                cancelled += 1;
            }
            "running" => {
                record.stage = "cancelling".to_string();
                record.message = "Cancelling image generation".to_string();
                record.updated_at = now.clone();
                cancelled += 1;
                has_running = true;
            }
            _ => {}
        }
    }

    (cancelled, has_running)
}

pub fn trim_terminal_history(records: &mut VecDeque<ImageJobRecord>) {
    let terminal_count = records.iter().filter(|record| record.done).count();
    let mut remove = terminal_count.saturating_sub(MAX_RECENT_IMAGE_JOBS);
    if remove == 0 {
        return;
    }
    records.retain(|record| {
        if remove > 0 && record.done {
            remove -= 1;
            false
        } else {
            true
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{
        recompute_queue_positions, request_cancel_all_image_jobs, trim_terminal_history,
        ImageJobRecord, QueuedImageWork, MAX_RECENT_IMAGE_JOBS,
    };
    use crate::image_generation::ImageGenerationRequest;
    use std::collections::VecDeque;
    use tokio_util::sync::CancellationToken;

    fn request(prompt: &str) -> ImageGenerationRequest {
        ImageGenerationRequest {
            prompt: prompt.to_string(),
            session_id: None,
            bundle_id: None,
            profile_id: Some("quality".to_string()),
            seed: Some(1),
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

    fn queued(id: &str) -> (QueuedImageWork, ImageJobRecord) {
        let request = request(id);
        (
            QueuedImageWork {
                id: id.to_string(),
                request: request.clone(),
                persist_user_turn: false,
                cancel: CancellationToken::new(),
            },
            ImageJobRecord::queued(
                id.to_string(),
                &request,
                "api".to_string(),
                Some("mauler".to_string()),
                None,
                None,
            ),
        )
    }

    #[test]
    fn queue_positions_include_the_active_gpu_job() {
        let (first_work, first_record) = queued("first");
        let (second_work, second_record) = queued("second");
        let mut active = ImageJobRecord::queued(
            "active".to_string(),
            &request("active"),
            "desktop".to_string(),
            None,
            None,
            None,
        );
        active.status = "running".to_string();
        let queue = VecDeque::from([first_work, second_work]);
        let mut records = VecDeque::from([active, first_record, second_record]);

        recompute_queue_positions(&queue, &mut records);

        assert_eq!(records[1].queue_position, 1);
        assert_eq!(records[1].jobs_ahead, 1);
        assert_eq!(records[2].queue_position, 2);
        assert_eq!(records[2].jobs_ahead, 2);
    }

    #[test]
    fn terminal_history_is_bounded_without_removing_live_jobs() {
        let mut records = VecDeque::new();
        for index in 0..MAX_RECENT_IMAGE_JOBS + 3 {
            let (_, mut record) = queued(&format!("done-{index}"));
            record.cancel_while_queued();
            records.push_back(record);
        }
        let (_, live) = queued("live");
        records.push_back(live);

        trim_terminal_history(&mut records);

        assert_eq!(
            records.iter().filter(|record| record.done).count(),
            MAX_RECENT_IMAGE_JOBS
        );
        assert!(records
            .iter()
            .any(|record| record.id == "live" && !record.done));
    }

    #[test]
    fn universal_image_stop_cancels_queue_and_marks_the_active_job() {
        let (first_work, first_record) = queued("first");
        let (second_work, second_record) = queued("second");
        let (_, mut active) = queued("active");
        active.status = "running".to_string();
        active.stage = "diffusing".to_string();
        let mut queue = VecDeque::from([first_work, second_work]);
        let mut records = VecDeque::from([active, first_record, second_record]);

        let (cancelled, has_running) = request_cancel_all_image_jobs(&mut queue, &mut records);

        assert_eq!(cancelled, 3);
        assert!(has_running);
        assert!(queue.is_empty());
        assert_eq!(records[0].status, "running");
        assert_eq!(records[0].stage, "cancelling");
        assert!(records[1].done);
        assert_eq!(records[1].status, "cancelled");
        assert!(records[2].done);
    }
}
