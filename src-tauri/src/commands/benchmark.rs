//! Tauri command for model benchmarking

use crate::engine::benchmark::{
    test_agent_tool_loop, test_model, BenchmarkRuntimeStats, BenchmarkSamplingSettings,
    ModelTestStats,
};
use crate::state::SharedState;
use std::time::Duration;
use tauri::State;

const BENCHMARK_LOAD_TIMEOUT_SECS: u64 = 240;
const BENCHMARK_TEST_TIMEOUT_SECS: u64 = 240;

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
        None if supports_self_mtp => (Some(String::new()), Some(0), "draft-mtp".to_string(), 2),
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

async fn load_benchmark_model(
    shared: SharedState,
    model_name: &str,
    context_size: u32,
    spec_type: Option<String>,
    spec_draft_n_max: Option<u32>,
) -> Result<(u128, bool, BenchmarkRuntimeStats), String> {
    let load_start = std::time::Instant::now();
    let (possibly_reused, benchmark_spec_type, benchmark_spec_draft_n_max) = {
        let s = shared.read().await;
        let supports_self_mtp = s
            .model_registry
            .list()
            .iter()
            .find(|model| benchmark_model_names_match(&model.filename, model_name))
            .map(|model| crate::models::gguf::has_mtp_tensors(&model.path))
            .unwrap_or(false);
        // A null spec candidate means benchmark-controlled auto detection, not
        // "inherit whatever speculative settings happen to be active globally".
        let (benchmark_spec_type, benchmark_spec_draft_n_max, expected_spec_type, expected_n) =
            benchmark_expected_runtime(spec_type, spec_draft_n_max, supports_self_mtp);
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
            preview.spec_type == expected_spec_type && preview.spec_draft_n_max == expected_n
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
    let load_result = tokio::time::timeout(
        Duration::from_secs(BENCHMARK_LOAD_TIMEOUT_SECS),
        crate::commands::model::backend_load_model_with_overrides(
            shared.clone(),
            model_name.to_string(),
            Some(context_size),
            crate::commands::model::RuntimeLoadOverrides {
                attach_mmproj: Some(false),
                draft_model_path: Some(String::new()),
                spec_type: benchmark_spec_type,
                spec_draft_n_max: benchmark_spec_draft_n_max,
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
    let runtime = {
        let s = shared.read().await;
        s.last_launch_preview
            .as_ref()
            .map(|preview| BenchmarkRuntimeStats {
                spec_type: preview.spec_type.clone(),
                spec_draft_n_max: preview.spec_draft_n_max,
                launch_args: preview.args.clone(),
            })
            .unwrap_or_default()
    };
    Ok((load_ms, load_reused, runtime))
}

fn benchmark_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    repeat_penalty: Option<f32>,
    seed: Option<i64>,
) -> BenchmarkSamplingSettings {
    BenchmarkSamplingSettings {
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        repeat_penalty,
        seed,
    }
}

#[tauri::command]
// Tauri commands keep flat arguments as part of the frontend IPC contract.
#[allow(clippy::too_many_arguments)]
pub async fn run_model_test(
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
    spec_type: Option<String>,
    spec_draft_n_max: Option<u32>,
) -> Result<ModelTestStats, String> {
    let shared = shared_state.inner().clone();
    let (load_ms, load_reused, runtime) = load_benchmark_model(
        shared.clone(),
        &model_name,
        context_size,
        spec_type,
        spec_draft_n_max,
    )
    .await?;
    let sampling = benchmark_sampling(
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        repeat_penalty,
        seed,
    );

    let test_result = tokio::time::timeout(
        Duration::from_secs(BENCHMARK_TEST_TIMEOUT_SECS),
        test_model(
            shared.clone(),
            &model_name,
            context_size,
            Some(load_ms),
            load_reused,
            &prompt,
            max_tokens,
            sampling,
            runtime,
        ),
    )
    .await;

    match test_result {
        Ok(Ok(stats)) => Ok(stats),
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
    spec_type: Option<String>,
    spec_draft_n_max: Option<u32>,
) -> Result<ModelTestStats, String> {
    let shared = shared_state.inner().clone();
    let (load_ms, load_reused, runtime) = load_benchmark_model(
        shared.clone(),
        &model_name,
        context_size,
        spec_type,
        spec_draft_n_max,
    )
    .await?;
    let sampling = benchmark_sampling(
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        repeat_penalty,
        seed,
    );
    let result = tokio::time::timeout(
        Duration::from_secs(BENCHMARK_TEST_TIMEOUT_SECS),
        test_agent_tool_loop(
            shared.clone(),
            &model_name,
            context_size,
            Some(load_ms),
            load_reused,
            sampling,
            runtime,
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

    #[test]
    fn benchmark_off_is_a_real_non_speculative_baseline() {
        let (override_type, override_n, expected_type, expected_n) =
            benchmark_expected_runtime(Some("off".to_string()), Some(0), true);
        assert_eq!(override_type.as_deref(), Some("off"));
        assert_eq!(override_n, Some(0));
        assert_eq!(expected_type, "");
        assert_eq!(expected_n, 0);
    }

    #[test]
    fn benchmark_auto_uses_embedded_mtp_only_when_verified() {
        let (_, _, supported_type, supported_n) = benchmark_expected_runtime(None, None, true);
        let (_, _, ordinary_type, ordinary_n) = benchmark_expected_runtime(None, None, false);
        assert_eq!((supported_type.as_str(), supported_n), ("draft-mtp", 2));
        assert_eq!((ordinary_type.as_str(), ordinary_n), ("", 0));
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
