//! Tauri command for model benchmarking

use crate::engine::benchmark::{
    report_benchmark_stage, test_agent_tool_loop, test_model, BenchmarkProgress,
    BenchmarkRuntimeStats, BenchmarkSamplingSettings, BenchmarkStage, ModelTestStats,
    BENCHMARK_TEST_TIMEOUT_SECS,
};
use crate::engine::benchmark_agent::AgentTask;
use crate::engine::benchmark_quality::{grade_code, CodingTask};
use crate::state::SharedState;
use std::time::Duration;
use tauri::{ipc::JavaScriptChannelId, State, Webview};

const BENCHMARK_LOAD_TIMEOUT_SECS: u64 = 240;

#[tauri::command]
pub async fn load_benchmark_data() -> Result<Option<serde_json::Value>, String> {
    let path = crate::config::app_support_dir().join("benchmark-data.json");
    match tokio::fs::read(path).await {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|error| error.to_string()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.to_string()),
    }
}

#[tauri::command]
pub async fn save_benchmark_data(data: serde_json::Value) -> Result<(), String> {
    if data.get("version").and_then(serde_json::Value::as_u64) != Some(1)
        || !data.get("results").is_some_and(serde_json::Value::is_array)
        || !data.get("history").is_some_and(serde_json::Value::is_array)
    {
        return Err("Invalid benchmark data format".to_string());
    }
    let bytes = serde_json::to_vec(&data).map_err(|error| error.to_string())?;
    if bytes.len() > 128 * 1024 * 1024 {
        return Err(
            "Benchmark history exceeds 128 MiB. Export and clear older runs before saving more."
                .to_string(),
        );
    }
    // Prevent concurrent writes from sharing the temporary path.
    static SAVE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _guard = SAVE_LOCK.lock().await;
    let root = crate::config::app_support_dir();
    tokio::fs::create_dir_all(&root)
        .await
        .map_err(|error| error.to_string())?;
    let temporary = root.join("benchmark-data.tmp");
    tokio::fs::write(&temporary, bytes)
        .await
        .map_err(|error| error.to_string())?;
    tokio::fs::rename(temporary, root.join("benchmark-data.json"))
        .await
        .map_err(|error| error.to_string())
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct BenchmarkRestorePoint {
    pub(crate) snapshot: Option<crate::commands::model::ModelRestoreSnapshot>,
    pub(crate) last_used: Option<serde_json::Value>,
}

#[tauri::command]
pub async fn capture_benchmark_runtime(
    shared_state: State<'_, SharedState>,
) -> Result<BenchmarkRestorePoint, String> {
    capture_benchmark_runtime_state(shared_state.inner()).await
}

pub(crate) async fn capture_benchmark_runtime_state(
    shared_state: &SharedState,
) -> Result<BenchmarkRestorePoint, String> {
    let state = shared_state.read().await;
    let scheduler = state.request_scheduler.snapshot();
    if state.inference_in_flight() || scheduler.active > 0 || scheduler.queued > 0 {
        return Err("Wait for active generation to finish before benchmarking.".to_string());
    }
    if matches!(
        state.process.state(),
        crate::engine::process::ProcessState::Starting
            | crate::engine::process::ProcessState::Stopping
    ) {
        return Err(
            "Wait for model loading or shutdown to finish before benchmarking.".to_string(),
        );
    }
    if state.loaded_model.is_some() && state.last_model_restore.is_none() {
        return Err("The active runtime has no restorable launch snapshot. Reload the model before benchmarking.".to_string());
    }
    Ok(BenchmarkRestorePoint {
        snapshot: state
            .loaded_model
            .as_ref()
            .and(state.last_model_restore.clone()),
        last_used: crate::models::overrides::last_used_launch(),
    })
}

#[tauri::command]
pub async fn restore_benchmark_runtime(
    shared_state: State<'_, SharedState>,
    checkpoint: BenchmarkRestorePoint,
) -> Result<(), String> {
    restore_benchmark_runtime_state(shared_state.inner().clone(), checkpoint).await
}

pub(crate) async fn restore_benchmark_runtime_state(
    shared: SharedState,
    checkpoint: BenchmarkRestorePoint,
) -> Result<(), String> {
    if let Some(mut snapshot) = checkpoint.snapshot {
        snapshot.overrides.force_reload = true;
        crate::commands::model::load_idle_model(
            shared,
            snapshot.model_path,
            snapshot.context_size,
            snapshot.overrides,
        )
        .await?;
    } else {
        crate::commands::model::unload_idle_model(shared, None).await?;
    }
    crate::models::overrides::restore_last_used_launch(checkpoint.last_used)
}

fn benchmark_model_names_match(loaded: &str, requested: &str) -> bool {
    let normalize = |value: &str| {
        std::path::Path::new(value)
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| value.to_string())
            .trim_end_matches(".gguf")
            .to_ascii_lowercase()
    };
    normalize(loaded) == normalize(requested)
}

fn benchmark_context_matches(
    requested: u32,
    launch_context: Option<u32>,
    actual_context: Option<u32>,
) -> bool {
    // llama-server can round an explicit context up to its KV-cache alignment.
    // Require the same observed launch and actual context, within one alignment
    // block, so a genuinely different context candidate is not silently reused.
    matches!((launch_context, actual_context), (Some(launch), Some(actual))
        if launch == actual && actual >= requested && actual - requested <= 256)
}

fn benchmark_expected_runtime(
    model_name: &str,
    spec_type: Option<String>,
    spec_draft_n_max: Option<u32>,
    supports_self_mtp: bool,
) -> (Option<String>, Option<u32>, String, u32) {
    match spec_type {
        Some(value)
            if matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "off" | "none" | "disabled"
            ) =>
        {
            (Some(value), Some(0), String::new(), 0)
        }
        Some(value) => {
            let n = spec_draft_n_max.unwrap_or(0);
            (Some(value.clone()), Some(n), value, n)
        }
        None if supports_self_mtp => {
            let (kind, depth) =
                crate::commands::model::qwen38_default_speculation(model_name, true);
            (Some(kind.to_string()), Some(depth), kind.to_string(), depth)
        }
        None => (Some(String::new()), Some(0), String::new(), 0),
    }
}

async fn benchmark_crash_tail(shared_state: &SharedState) -> Option<String> {
    let (stderr, exit_status, preview) = {
        let s = shared_state.read().await;
        (
            s.process.last_stderr().await,
            s.process.last_exit_status(),
            s.last_launch_preview.clone(),
        )
    };
    let report_path = crate::commands::model::write_llama_crash_report(
        "benchmark",
        exit_status.as_deref(),
        preview.as_ref(),
        &stderr,
    );
    let tail = stderr
        .iter()
        .rev()
        .take(80)
        .rev()
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    Some(format!(
        "Exit: {}. Crash report: {}\n{}",
        exit_status.as_deref().unwrap_or("unknown"),
        report_path
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "not written".to_string()),
        if tail.trim().is_empty() {
            "No llama-server stderr was captured.".to_string()
        } else {
            tail
        }
    ))
}

async fn mark_benchmark_crash_if_needed(shared_state: &SharedState) -> Option<String> {
    let crashed = {
        let mut s = shared_state.write().await;
        s.process.poll_exited()
            || (matches!(
                s.process.state(),
                crate::engine::process::ProcessState::Error
            ) && !s.process.has_child())
    };

    if crashed {
        let tail = benchmark_crash_tail(shared_state)
            .await
            .unwrap_or_else(|| "No llama-server stderr was captured.".to_string());
        Some(format!("llama-server crashed during benchmark.\n{tail}"))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
async fn load_benchmark_model(
    shared: SharedState,
    model_name: &str,
    context_size: u32,
    spec_type: Option<String>,
    spec_draft_n_max: Option<u32>,
    kv_cache_precision: Option<String>,
    warmup: bool,
    vision: bool,
    progress: BenchmarkProgress<'_>,
) -> Result<(u128, bool, BenchmarkRuntimeStats), String> {
    let cache = kv_cache_precision
        .unwrap_or_else(|| "f16".to_string())
        .trim()
        .to_ascii_lowercase();
    if !crate::engine::process::ALLOWED_CACHE_TYPES.contains(&cache.as_str()) {
        return Err(format!("Unsupported benchmark cache precision: {cache}"));
    }
    let load_start = std::time::Instant::now();
    let (possibly_reused, benchmark_spec_type, benchmark_spec_draft_n_max) = {
        let s = shared.read().await;
        let supports_self_mtp = s
            .model_registry
            .find_by_name(model_name)
            .map(|model| crate::models::gguf::has_mtp_tensors(&model.path))
            .unwrap_or(false);
        // A null spec candidate means benchmark-controlled auto detection, not
        // "inherit whatever speculative settings happen to be active globally".
        let (benchmark_spec_type, benchmark_spec_draft_n_max, expected_spec_type, expected_n) =
            benchmark_expected_runtime(model_name, spec_type, spec_draft_n_max, supports_self_mtp);
        let model_matches = s
            .loaded_model
            .as_deref()
            .is_some_and(|loaded| benchmark_model_names_match(loaded, model_name));
        let context_ok = benchmark_context_matches(
            context_size,
            s.last_launch_preview
                .as_ref()
                .and_then(|preview| preview.context_size),
            s.model_stats.as_ref().map(|stats| stats.context_size),
        );
        let runtime_ok = s.last_launch_preview.as_ref().is_some_and(|preview| {
            preview.spec_type == expected_spec_type
                && preview.spec_draft_n_max == expected_n
                && preview.cache_type_k.as_deref() == Some(cache.as_str())
                && preview.cache_type_v.as_deref() == Some(cache.as_str())
                && preview.mmproj_path.is_some() == vision
        });
        let possibly_reused = model_matches
            && context_ok
            && runtime_ok
            && matches!(
                s.process.state(),
                crate::engine::process::ProcessState::Running
            );
        (
            possibly_reused,
            benchmark_spec_type,
            benchmark_spec_draft_n_max,
        )
    };
    let stage = if possibly_reused {
        BenchmarkStage::CheckingModel
    } else {
        BenchmarkStage::LoadingModel
    };
    report_benchmark_stage(progress, stage);
    let load_result = tokio::time::timeout(
        Duration::from_secs(BENCHMARK_LOAD_TIMEOUT_SECS),
        crate::commands::model::load_idle_model(
            shared.clone(),
            model_name.to_string(),
            Some(context_size),
            crate::commands::model::RuntimeLoadOverrides {
                attach_mmproj: Some(vision),
                draft_model_path: Some(String::new()),
                spec_type: benchmark_spec_type,
                spec_draft_n_max: benchmark_spec_draft_n_max,
                kv_cache_precision: Some(cache.clone()),
                cache_type_k: Some(cache.clone()),
                cache_type_v: Some(cache),
                force_reload: !possibly_reused,
                ..Default::default()
            },
        ),
    )
    .await
    .map_err(|_| {
        format!(
            "Model load timed out after {BENCHMARK_LOAD_TIMEOUT_SECS}s before benchmark. Try a smaller model/quant or lower context."
        )
    })?;

    load_result.map_err(|e| format!("Model load failed before benchmark: {e}"))?;
    if let Some(crash) = mark_benchmark_crash_if_needed(&shared).await {
        return Err(crash);
    }

    let elapsed_load_ms = load_start.elapsed().as_millis();
    let load_reused = possibly_reused && elapsed_load_ms < 1_000;
    let load_ms = if load_reused { 0 } else { elapsed_load_ms };
    let mut runtime = {
        let s = shared.read().await;
        s.last_launch_preview
            .as_ref()
            .map(|preview| BenchmarkRuntimeStats {
                spec_type: preview.spec_type.clone(),
                spec_draft_n_max: preview.spec_draft_n_max,
                launch_args: preview.args.clone(),
                kv_cache_precision: preview.kv_cache_precision.clone(),
                cache_type_k: preview.cache_type_k.clone(),
                cache_type_v: preview.cache_type_v.clone(),
                actual_context_size: preview.context_size,
                backend_version: crate::engine::download::current_version(),
                warmup_performed: false,
                vision,
            })
            .unwrap_or_default()
    };
    if warmup && !load_reused {
        report_benchmark_stage(progress, BenchmarkStage::WarmingUp);
        tokio::time::timeout(
            Duration::from_secs(BENCHMARK_TEST_TIMEOUT_SECS),
            test_model(
                shared,
                model_name,
                context_size,
                None,
                false,
                "Reply with exactly READY.",
                8,
                false,
                BenchmarkSamplingSettings {
                    temperature: Some(0.0),
                    seed: Some(42),
                    ..Default::default()
                },
                runtime.clone(),
                None,
            ),
        )
        .await
        .map_err(|_| format!("Benchmark warm-up timed out after {BENCHMARK_TEST_TIMEOUT_SECS}s"))?
        .map_err(|error| format!("Benchmark warm-up failed: {error}"))?;
        runtime.warmup_performed = true;
    }
    Ok((load_ms, load_reused, runtime))
}

#[allow(clippy::too_many_arguments)]
fn benchmark_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<i64>,
    reasoning_effort: Option<String>,
) -> BenchmarkSamplingSettings {
    BenchmarkSamplingSettings {
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        repeat_penalty,
        seed,
        reasoning_effort,
    }
}

async fn quality_reasoning_effort(shared: &SharedState) -> Option<String> {
    // Use a moderate native effort where available and let other templates use their default.
    let capabilities = crate::engine::reasoning::capabilities(shared).await.ok()?;
    ["medium", "low"]
        .into_iter()
        .find(|effort| capabilities.levels.iter().any(|level| level == *effort))
        .map(str::to_owned)
}

#[tauri::command]
// Tauri commands keep flat arguments as part of the frontend IPC contract.
#[allow(clippy::too_many_arguments)]
pub async fn run_model_test(
    webview: Webview,
    shared_state: State<'_, SharedState>,
    model_name: String,
    context_size: u32,
    prompt: String,
    max_tokens: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<i64>,
    reasoning_effort: Option<String>,
    spec_type: Option<String>,
    spec_draft_n_max: Option<u32>,
    kv_cache_precision: Option<String>,
    warmup: Option<bool>,
    vision: Option<bool>,
    quality_check: Option<bool>,
    advanced_case: Option<String>,
    benchmark_job_id: Option<String>,
    benchmark_job_revision: Option<u64>,
    benchmark_trial_id: Option<String>,
    progress: Option<JavaScriptChannelId>,
) -> Result<ModelTestStats, String> {
    let progress = progress.map(|id| id.channel_on::<_, BenchmarkStage>(webview));
    let coding_task = advanced_case
        .as_deref()
        .map(|id| CodingTask::from_id(id).ok_or("Unknown advanced coding case"))
        .transpose()?;
    let trial_guard = match benchmark_job_id {
        Some(id) => Some(
            super::benchmark_jobs::authorize_trial(
                &id,
                benchmark_job_revision.ok_or("Missing benchmark checkpoint revision")?,
                benchmark_trial_id
                    .as_deref()
                    .ok_or("Missing benchmark trial ID")?,
            )
            .await?,
        ),
        None => None,
    };
    let shared = shared_state.inner().clone();
    let report = |stage| {
        if let Some(channel) = &progress {
            let _ = channel.send(stage);
        }
    };
    let trial_cancel = trial_guard
        .as_ref()
        .map(|guard| guard.0.clone())
        .unwrap_or_default();
    let (load_ms, load_reused, runtime) = crate::state::BENCHMARK_CANCEL
        .scope(
            trial_cancel.clone(),
            load_benchmark_model(
                shared.clone(),
                &model_name,
                context_size,
                spec_type,
                spec_draft_n_max,
                kv_cache_precision,
                warmup.unwrap_or(true),
                vision.unwrap_or(false),
                Some(&report),
            ),
        )
        .await?;
    if trial_cancel.is_cancelled() {
        return Err("Benchmark cancelled".into());
    }
    let reasoning_effort = if quality_check.unwrap_or(false) {
        quality_reasoning_effort(&shared).await
    } else {
        reasoning_effort
    };
    let sampling = benchmark_sampling(
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        repeat_penalty,
        seed,
        reasoning_effort,
    );

    let test_result = tokio::time::timeout(
        Duration::from_secs(BENCHMARK_TEST_TIMEOUT_SECS),
        crate::state::BENCHMARK_CANCEL.scope(
            trial_cancel,
            test_model(
                shared.clone(),
                &model_name,
                context_size,
                Some(load_ms),
                load_reused,
                &prompt,
                max_tokens,
                quality_check.unwrap_or(false),
                sampling,
                runtime,
                Some(&report),
            ),
        ),
    )
    .await;

    match test_result {
        Ok(Ok(mut stats)) => {
            if let Some(task) = coding_task.filter(|_| !stats.output_limit_reached) {
                report(BenchmarkStage::CheckingCode);
                let response = stats.response.clone();
                stats.quality_checks =
                    tokio::task::spawn_blocking(move || grade_code(task, &response))
                        .await
                        .map_err(|error| format!("Advanced coding grader failed: {error}"))?;
            }
            Ok(stats)
        }
        Ok(Err(error)) => {
            if let Some(crash) = mark_benchmark_crash_if_needed(&shared).await {
                Err(crash)
            } else {
                Err(format!("Model test failed: {error}"))
            }
        }
        Err(_) => {
            let crash = mark_benchmark_crash_if_needed(&shared).await;
            Err(crash.unwrap_or_else(|| {
                format!(
                    "Model test timed out after {BENCHMARK_TEST_TIMEOUT_SECS}s. Try lower context, fewer output tokens, or a smaller quant."
                )
            }))
        }
    }
}

#[tauri::command]
// Tauri commands keep flat arguments as part of the frontend IPC contract.
#[allow(clippy::too_many_arguments)]
pub async fn run_agent_tool_loop(
    webview: Webview,
    shared_state: State<'_, SharedState>,
    model_name: String,
    context_size: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<i64>,
    reasoning_effort: Option<String>,
    spec_type: Option<String>,
    spec_draft_n_max: Option<u32>,
    kv_cache_precision: Option<String>,
    warmup: Option<bool>,
    advanced_case: Option<String>,
    benchmark_job_id: Option<String>,
    benchmark_job_revision: Option<u64>,
    benchmark_trial_id: Option<String>,
    progress: Option<JavaScriptChannelId>,
) -> Result<ModelTestStats, String> {
    let progress = progress.map(|id| id.channel_on::<_, BenchmarkStage>(webview));
    let advanced_task = advanced_case
        .as_deref()
        .map(|id| AgentTask::from_id(id).ok_or("Unknown advanced agent case"))
        .transpose()?;
    let trial_guard = match benchmark_job_id {
        Some(id) => Some(
            super::benchmark_jobs::authorize_trial(
                &id,
                benchmark_job_revision.ok_or("Missing benchmark checkpoint revision")?,
                benchmark_trial_id
                    .as_deref()
                    .ok_or("Missing benchmark trial ID")?,
            )
            .await?,
        ),
        None => None,
    };
    let shared = shared_state.inner().clone();
    let report = |stage| {
        if let Some(channel) = &progress {
            let _ = channel.send(stage);
        }
    };
    let trial_cancel = trial_guard
        .as_ref()
        .map(|guard| guard.0.clone())
        .unwrap_or_default();
    let (load_ms, load_reused, runtime) = crate::state::BENCHMARK_CANCEL
        .scope(
            trial_cancel.clone(),
            load_benchmark_model(
                shared.clone(),
                &model_name,
                context_size,
                spec_type,
                spec_draft_n_max,
                kv_cache_precision,
                warmup.unwrap_or(true),
                false,
                Some(&report),
            ),
        )
        .await?;
    if trial_cancel.is_cancelled() {
        return Err("Benchmark cancelled".into());
    }
    let reasoning_effort = if advanced_task.is_some() {
        quality_reasoning_effort(&shared).await
    } else {
        reasoning_effort
    };
    let sampling = benchmark_sampling(
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        repeat_penalty,
        seed,
        reasoning_effort,
    );
    let result = tokio::time::timeout(
        Duration::from_secs(BENCHMARK_TEST_TIMEOUT_SECS),
        crate::state::BENCHMARK_CANCEL.scope(
            trial_cancel,
            test_agent_tool_loop(
                shared.clone(),
                &model_name,
                context_size,
                Some(load_ms),
                load_reused,
                sampling,
                runtime,
                advanced_task,
                Some(&report),
            ),
        ),
    )
    .await;

    match result {
        Ok(Ok(stats)) => Ok(stats),
        Ok(Err(error)) => {
            if let Some(crash) = mark_benchmark_crash_if_needed(&shared).await {
                Err(crash)
            } else {
                Err(format!("Agent tool loop failed: {error}"))
            }
        }
        Err(_) => {
            let crash = mark_benchmark_crash_if_needed(&shared).await;
            Err(crash.unwrap_or_else(|| {
                format!(
                    "Agent tool loop timed out after {BENCHMARK_TEST_TIMEOUT_SECS}s. Try lower context or a faster sampling/runtime setting."
                )
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{benchmark_context_matches, benchmark_expected_runtime};

    #[tokio::test]
    async fn benchmark_history_persists_cache_trials_and_rejects_invalid_replacements() {
        let first = serde_json::json!({"version":1,"results":[{"cacheId":"f8_e4m3","repetition":3,"timings":{"draft_n":234}}],"history":[]});
        super::save_benchmark_data(first.clone()).await.unwrap();
        assert_eq!(
            super::load_benchmark_data().await.unwrap(),
            Some(first.clone())
        );
        assert!(super::save_benchmark_data(serde_json::json!({"version":2}))
            .await
            .is_err());
        assert_eq!(super::load_benchmark_data().await.unwrap(), Some(first));
        let cleared = serde_json::json!({"version":1,"results":[],"history":[]});
        super::save_benchmark_data(cleared.clone()).await.unwrap();
        assert_eq!(super::load_benchmark_data().await.unwrap(), Some(cleared));
    }

    #[test]
    fn benchmark_off_is_a_real_non_speculative_baseline() {
        let (override_type, override_n, expected_type, expected_n) = benchmark_expected_runtime(
            "RVN-Q4_K_M-multilingual-mtp.gguf",
            Some("off".to_string()),
            Some(0),
            true,
        );
        assert_eq!(override_type.as_deref(), Some("off"));
        assert_eq!(override_n, Some(0));
        assert_eq!(expected_type, "");
        assert_eq!(expected_n, 0);
    }

    #[test]
    fn benchmark_auto_uses_embedded_mtp_only_when_verified() {
        let (_, _, supported_type, supported_n) =
            benchmark_expected_runtime("Qwen3.8-27B.gguf", None, None, true);
        let (_, _, ordinary_type, ordinary_n) =
            benchmark_expected_runtime("plain.gguf", None, None, false);
        let (rvn_override_type, rvn_override_n, rvn_type, rvn_n) =
            benchmark_expected_runtime("RVN-Q4_K_M-multilingual-mtp.gguf", None, None, true);
        assert_eq!((supported_type.as_str(), supported_n), ("draft-mtp", 2));
        assert_eq!((ordinary_type.as_str(), ordinary_n), ("", 0));
        assert_eq!((rvn_type.as_str(), rvn_n), ("draft-mtp", 3));
        assert_eq!(
            (rvn_override_type.as_deref(), rvn_override_n),
            (Some("draft-mtp"), Some(3))
        );
    }

    #[test]
    fn benchmark_context_reuse_allows_kv_alignment_not_a_different_candidate() {
        assert!(benchmark_context_matches(
            35_000,
            Some(35_072),
            Some(35_072)
        ));
        assert!(benchmark_context_matches(8_192, Some(8_192), Some(8_192)));
        assert!(!benchmark_context_matches(
            32_768,
            Some(35_072),
            Some(35_072)
        ));
        assert!(!benchmark_context_matches(
            35_000,
            Some(35_072),
            Some(34_816)
        ));
        assert!(!benchmark_context_matches(35_000, None, Some(35_072)));
    }
}
