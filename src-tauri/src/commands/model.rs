/// Emit a model-load-progress event to the GUI (no-op if handle is None / headless).
fn emit_load_progress_payload(
    handle: &Option<tauri::AppHandle>,
    progress: &crate::state::LoadProgress,
) {
    use tauri::Emitter;
    if let Some(h) = handle {
        let _ = h.emit("model-load-progress", progress.clone());
    }
}

fn emit_load_progress(
    handle: &Option<tauri::AppHandle>,
    stage: &str,
    msg: &str,
    progress: f32,
    done: bool,
    error: Option<String>,
) {
    emit_load_progress_payload(
        handle,
        &crate::state::LoadProgress {
            stage: stage.to_string(),
            message: msg.to_string(),
            progress,
            done,
            error,
        },
    );
}

fn done_model_load_state(
    transition: &crate::state::ModelLoadState,
    error: Option<&str>,
) -> crate::state::ModelLoadState {
    if let Some(error) = error {
        return crate::state::ModelLoadState::Error(error.to_string());
    }

    match transition {
        crate::state::ModelLoadState::Unloading => crate::state::ModelLoadState::Idle,
        _ => crate::state::ModelLoadState::Loaded,
    }
}

pub fn write_llama_crash_report(
    phase: &str,
    exit_status: Option<&str>,
    preview: Option<&crate::engine::process::LaunchPreview>,
    stderr: &[String],
) -> Option<std::path::PathBuf> {
    let mut report = String::new();
    report.push_str("InferenceBridge llama-server crash report\n");
    report.push_str(&format!("time: {}\n", chrono::Utc::now().to_rfc3339()));
    report.push_str(&format!("phase: {phase}\n"));
    report.push_str(&format!(
        "exit_status: {}\n",
        exit_status.unwrap_or("unknown")
    ));
    if let Some(preview) = preview {
        report.push_str(&format!("runtime: {}\n", preview.runtime));
        report.push_str(&format!("server_path: {}\n", preview.server_path));
        report.push_str(&format!("model_path: {}\n", preview.model_path));
        report.push_str(&format!("hf_repo: {:?}\n", preview.hf_repo));
        report.push_str(&format!("hf_file: {:?}\n", preview.hf_file));
        report.push_str(&format!("mmproj_path: {:?}\n", preview.mmproj_path));
        report.push_str(&format!(
            "backend_preference: {}\n",
            preview.backend_preference
        ));
        report.push_str(&format!("context_size: {:?}\n", preview.context_size));
        report.push_str(&format!("port: {}\n", preview.port));
        report.push_str(&format!("parallel_slots: {}\n", preview.parallel_slots));
        report.push_str(&format!("fit_mode: {:?}\n", preview.fit_mode));
        report.push_str(&format!("cache_ram_mb: {:?}\n", preview.cache_ram_mb));
        report.push_str(&format!("slot_save_path: {}\n", preview.slot_save_path));
        report.push_str(&format!("cache_idle_slots: {}\n", preview.cache_idle_slots));
        report.push_str(&format!("lora_paths: {:?}\n", preview.lora_paths));
        report.push_str(&format!("ctxcp: {:?}\n", preview.ctxcp));
        report.push_str(&format!("use_jinja: {}\n", preview.use_jinja));
        report.push_str(&format!("reasoning_mode: {:?}\n", preview.reasoning_mode));
        report.push_str(&format!(
            "reasoning_preserve: {}\n",
            preview.reasoning_preserve
        ));
        report.push_str(&format!("template_mode: {}\n", preview.template_mode));
        report.push_str(&format!("template_source: {:?}\n", preview.template_source));
        report.push_str(&format!("template_path: {:?}\n", preview.template_path));
        report.push_str(&format!("template_name: {:?}\n", preview.template_name));
        report.push_str(&format!("draft_model_path: {}\n", preview.draft_model_path));
        report.push_str(&format!("spec_type: {}\n", preview.spec_type));
        report.push_str(&format!("spec_draft_n_max: {}\n", preview.spec_draft_n_max));
        report.push_str("command:\n");
        report.push_str(&preview.server_path);
        for arg in &preview.args {
            report.push(' ');
            if arg.contains(' ') {
                report.push('"');
                report.push_str(arg);
                report.push('"');
            } else {
                report.push_str(arg);
            }
        }
        report.push('\n');
    }
    report.push_str("\nstderr_tail:\n");
    let tail = stderr
        .iter()
        .rev()
        .take(200)
        .rev()
        .cloned()
        .collect::<Vec<_>>();
    if tail.is_empty() {
        report.push_str("(empty)\n");
    } else {
        report.push_str(&tail.join("\n"));
        report.push('\n');
    }
    crate::logging::write_llama_crash_report(&report)
}

fn load_transition_for_request(
    current_model: Option<&str>,
    requested_model: &str,
) -> crate::state::ModelLoadState {
    match current_model {
        Some(current) if !names_match(current, requested_model) => {
            crate::state::ModelLoadState::Swapping
        }
        _ => crate::state::ModelLoadState::Loading,
    }
}

fn names_match(left: &str, right: &str) -> bool {
    let left = left.to_lowercase();
    let right = right.to_lowercase();
    left == right
        || left.trim_end_matches(".gguf") == right
        || left == right.trim_end_matches(".gguf")
}

fn normalize_requested_context_size(context_size: Option<u32>) -> Option<u32> {
    context_size.filter(|value| *value > 0)
}

/// Resolve the context size to pass to llama-server.
///
/// An explicit load/request value wins, followed by the model-specific
/// practical default, then the generic server fallback.
fn resolve_launch_context_size(
    requested_context_size: Option<u32>,
    profile_default: Option<u32>,
    server_default: Option<u32>,
) -> Option<u32> {
    normalize_requested_context_size(requested_context_size)
        .or_else(|| normalize_requested_context_size(profile_default))
        .or_else(|| normalize_requested_context_size(server_default))
}

fn qwen38_default_kv_type(normalized_model_name: &str, context_size: Option<u32>) -> &'static str {
    let identity = crate::models::identity::normalized_model_identity(normalized_model_name);
    if crate::models::identity::is_qwen38(normalized_model_name)
        && identity.contains("27b")
        && identity.contains("iq4xs")
        && context_size.is_some_and(|value| value >= 65_536)
    {
        "q8_0"
    } else {
        "f16"
    }
}

pub(crate) fn qwen38_default_speculation(
    model_name: &str,
    supports_mtp: bool,
) -> (&'static str, u32) {
    if supports_mtp {
        let filename = std::path::Path::new(model_name)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(model_name);
        let depth = if crate::models::identity::normalized_model_identity(filename)
            == "rvnq4kmmultilingualmtpgguf"
        {
            3
        } else {
            2
        };
        ("draft-mtp", depth)
    } else {
        ("disabled", 0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HealthReadiness {
    Ready,
    Loading,
    Waiting,
}

fn classify_health_response(status_code: u16, body: &str) -> HealthReadiness {
    if status_code == 503 {
        return HealthReadiness::Loading;
    }
    if !(200..300).contains(&status_code) {
        return HealthReadiness::Waiting;
    }

    match serde_json::from_str::<serde_json::Value>(body) {
        Ok(value) => match value.get("status").and_then(serde_json::Value::as_str) {
            Some(status) if status.eq_ignore_ascii_case("ok") => HealthReadiness::Ready,
            Some(status) if status.eq_ignore_ascii_case("loading") => HealthReadiness::Loading,
            _ => HealthReadiness::Waiting,
        },
        Err(_) => {
            let lower = body.to_ascii_lowercase();
            if lower.contains("ok") {
                HealthReadiness::Ready
            } else if lower.contains("loading") {
                HealthReadiness::Loading
            } else {
                HealthReadiness::Waiting
            }
        }
    }
}

fn stderr_reports_port_collision(stderr: &[String]) -> bool {
    stderr.iter().any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.contains("address already in use")
            || lower.contains("only one usage of each socket address")
            || lower.contains("eaddrinuse")
            || lower.contains("os error 10048")
            || (lower.contains("bind") && lower.contains("port") && lower.contains("failed"))
    })
}

fn with_agent_stability_sampling(args: &[String]) -> Vec<String> {
    const FLAGS: &[&str] = &[
        "--temp",
        "--temperature",
        "--top-p",
        "--top_p",
        "--top-k",
        "--top_k",
        "--min-p",
        "--min_p",
        "--presence-penalty",
        "--presence_penalty",
        "--repeat-penalty",
        "--repeat_penalty",
    ];

    let mut clean = Vec::with_capacity(args.len() + 12);
    let mut index = 0;
    while index < args.len() {
        let flag = args[index]
            .split_once('=')
            .map(|(flag, _)| flag)
            .unwrap_or(&args[index]);
        if FLAGS.contains(&flag) {
            if !args[index].contains('=') && index + 1 < args.len() {
                index += 1;
            }
        } else {
            clean.push(args[index].clone());
        }
        index += 1;
    }

    clean.extend(
        [
            "--temp",
            "0.1",
            "--top-p",
            "0.95",
            "--top-k",
            "20",
            "--min-p",
            "0",
            "--presence-penalty",
            "0",
            "--repeat-penalty",
            "1",
        ]
        .map(str::to_string),
    );
    clean
}

fn sanitize_hf_cache_segment(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

async fn ensure_cached_hf_template(
    repo_id: &str,
    template_path: &str,
    hf_api_key: Option<&str>,
) -> Result<std::path::PathBuf, String> {
    let template_relative = template_path.trim().trim_start_matches('/');
    let repo_dir = crate::config::app_support_dir()
        .join("hf-templates")
        .join(sanitize_hf_cache_segment(repo_id));
    let cached_path = repo_dir.join(template_relative);

    if cached_path.exists() {
        return Ok(cached_path);
    }

    if let Some(parent) = cached_path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|error| format!("Failed to create {}: {error}", parent.display()))?;
    }

    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        repo_id.trim(),
        template_relative
    );
    let client = reqwest::Client::builder()
        .user_agent("InferenceBridge/1.0")
        .build()
        .map_err(|error| format!("Failed to create Hugging Face client: {error}"))?;
    let mut request = client.get(&url);
    if let Some(key) = hf_api_key.map(str::trim).filter(|value| !value.is_empty()) {
        request = request.bearer_auth(key);
    }
    let response = request
        .send()
        .await
        .map_err(|error| format!("Failed to fetch repo chat template from {url}: {error}"))?;
    if !response.status().is_success() {
        if response.status() == reqwest::StatusCode::UNAUTHORIZED
            || response.status() == reqwest::StatusCode::FORBIDDEN
        {
            return Err(format!(
                "Failed to fetch repo chat template from {url}: HTTP {}. Add a Hugging Face access token in Settings > Hugging Face if this repo is gated or private.",
                response.status()
            ));
        }
        return Err(format!(
            "Failed to fetch repo chat template from {url}: HTTP {}",
            response.status()
        ));
    }
    if response
        .content_length()
        .is_some_and(|length| length > crate::models::sidecars::HF_SIDECAR_MAX_BYTES as u64)
    {
        return Err(format!(
            "Blocked repo chat template from {url}: file exceeds the 2 MiB sidecar limit"
        ));
    }
    let body = response
        .bytes()
        .await
        .map_err(|error| format!("Failed to read template response from {url}: {error}"))?;
    if body.len() > crate::models::sidecars::HF_SIDECAR_MAX_BYTES {
        return Err(format!(
            "Blocked repo chat template from {url}: {} bytes exceeds the 2 MiB sidecar limit",
            body.len()
        ));
    }
    crate::models::sidecars::validate_template(template_relative, &body)?;
    tokio::fs::write(&cached_path, &body)
        .await
        .map_err(|error| format!("Failed to write {}: {error}", cached_path.display()))?;
    Ok(cached_path)
}

async fn resolve_template_selection(
    process: &ProcessConfig,
    model_filename: &str,
    hf_metadata: Option<&HfModelMetadata>,
    hf_api_key: Option<&str>,
) -> Result<
    (
        String,
        Option<String>,
        Option<std::path::PathBuf>,
        Option<String>,
        bool,
    ),
    String,
> {
    let requested_mode = process.template_mode.trim().to_lowercase();
    let custom_template = process
        .custom_template_path
        .as_ref()
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from);

    if let Some(custom_template) = custom_template {
        if custom_template.exists() {
            return Ok((
                "custom".to_string(),
                Some(format!("custom:{}", custom_template.display())),
                Some(custom_template),
                None,
                process.use_jinja || requested_mode == "custom",
            ));
        }
        tracing::warn!(
            model = %model_filename,
            path = %custom_template.display(),
            "Custom template override was configured but the file does not exist; falling back"
        );
    }

    let repo_template_path = hf_metadata
        .and_then(|metadata| metadata.template_path.as_deref())
        .filter(|value| !value.trim().is_empty())
        .unwrap_or("chat_template.jinja");

    if requested_mode != "builtin" {
        if let Some(metadata) = hf_metadata {
            if let Some(repo_id) = metadata
                .repo_id
                .as_deref()
                .filter(|value| !value.trim().is_empty())
            {
                if let Some((cached, source_repo, source)) =
                    crate::models::sidecars::effective_template_cache(
                        repo_id,
                        metadata.template_path.as_deref(),
                    )
                {
                    return Ok((
                        "repo".to_string(),
                        Some(format!("hf:{source_repo}/{source}")),
                        Some(cached),
                        None,
                        true,
                    ));
                }
                if metadata.has_repo_template {
                    match ensure_cached_hf_template(repo_id, repo_template_path, hf_api_key).await {
                        Ok(cached) => {
                            return Ok((
                                "repo".to_string(),
                                Some(format!("hf:{repo_id}/{repo_template_path}")),
                                Some(cached),
                                None,
                                true,
                            ));
                        }
                        Err(error) if error.contains("HTTP 404") => {
                            tracing::warn!(
                                model = %model_filename,
                                repo = %repo_id,
                                template = %repo_template_path,
                                "Repo chat template was not found; falling back to embedded or built-in template"
                            );
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
        }
    }

    let template_name = process
        .template_name
        .as_ref()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    Ok((
        "builtin".to_string(),
        template_name
            .as_ref()
            .map(|name| format!("builtin:{name}"))
            .or({
                if process.use_jinja {
                    Some("gguf:embedded-jinja".to_string())
                } else {
                    Some("builtin:fallback".to_string())
                }
            }),
        None,
        template_name,
        process.use_jinja,
    ))
}

fn profile_needs_jinja(profile: &crate::models::profiles::ModelProfile) -> bool {
    matches!(
        profile.tool_call_format,
        crate::models::profiles::ToolCallFormat::QwenXml
            | crate::models::profiles::ToolCallFormat::Gemma4Native
    )
}

// This comparison deliberately names every launch field to prevent silent drift.
#[allow(clippy::too_many_arguments)]
fn preview_matches_effective_launch(
    preview: &LaunchPreview,
    model_filename: &str,
    requested_context_size: Option<u32>,
    template_mode: &str,
    template_source: Option<&str>,
    template_name: Option<&str>,
    template_path: Option<&std::path::Path>,
    chat_template_kwargs_json: Option<&str>,
    fit_mode: Option<&str>,
    cache_ram_mb: Option<u32>,
    ctxcp: Option<u32>,
    use_jinja: bool,
    reasoning_mode: Option<&str>,
    reasoning_effort: Option<&str>,
    reasoning_preserve: bool,
    kv_cache_precision: &str,
    cache_type_k: &str,
    cache_type_v: &str,
    draft_model_path: &str,
    spec_type: &str,
    spec_draft_n_max: u32,
    draft_max_tokens: u32,
    draft_min_tokens: u32,
    draft_p_min: f32,
    diffusion_n_predict: u32,
    diffusion_kv_cache: &str,
    diffusion_visual: bool,
    diffusion_extra_args: &[String],
    extra_args: &[String],
) -> bool {
    let reasoning_mode = reasoning_effort
        .filter(|effort| !effort.is_empty())
        .map(|effort| if effort == "none" { "off" } else { "on" })
        .or(reasoning_mode);
    let kv_cache_matches = crate::engine::process::resolve_kv_cache_types(
        kv_cache_precision,
        cache_type_k,
        cache_type_v,
    )
    .map(|(precision, cache_type_k, cache_type_v)| {
        preview.kv_cache_precision == precision
            && preview.cache_type_k == cache_type_k
            && preview.cache_type_v == cache_type_v
    })
    .unwrap_or(false);
    let model_ok = names_match(&preview.model_path, model_filename)
        || preview
            .model_path
            .rsplit(std::path::MAIN_SEPARATOR)
            .next()
            .map(|value| names_match(value, model_filename))
            .unwrap_or(false)
        || preview
            .hf_file
            .as_deref()
            .map(|value| names_match(value, model_filename))
            .unwrap_or(false);

    model_ok
        && {
            let diffusion_ok = if preview.runtime == "diffusion-cli" {
                preview.args.contains(&"-n".to_string())
                    && preview
                        .args
                        .windows(2)
                        .any(|pair| pair[0] == "-n" && pair[1] == diffusion_n_predict.to_string())
                    && preview.args.windows(2).any(|pair| {
                        pair[0] == "--diffusion-kv-cache" && pair[1] == diffusion_kv_cache
                    })
                    && (!diffusion_visual
                        || preview.args.contains(&"--diffusion-visual".to_string()))
                    && preview
                        .args
                        .iter()
                        .rev()
                        .take(diffusion_extra_args.len())
                        .cloned()
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .eq(diffusion_extra_args.iter().cloned())
            } else {
                true
            };
            diffusion_ok
        }
        && preview.context_size == requested_context_size
        && preview.template_mode == template_mode
        && preview.template_source.as_deref() == template_source
        && preview.template_name.as_deref() == template_name
        && preview.template_path.as_deref()
            == template_path
                .map(|path| path.to_string_lossy().as_ref().to_string())
                .as_deref()
        && preview.chat_template_kwargs_json.as_deref() == chat_template_kwargs_json
        && preview.fit_mode.as_deref() == fit_mode
        && preview.cache_ram_mb == cache_ram_mb
        && preview.ctxcp == ctxcp
        && preview.use_jinja == use_jinja
        && preview.reasoning_mode.as_deref() == reasoning_mode
        && preview
            .reasoning_effort
            .as_deref()
            .filter(|s| !s.is_empty())
            == reasoning_effort.filter(|s| !s.is_empty())
        && preview.reasoning_preserve == reasoning_preserve
        && kv_cache_matches
        && preview.draft_model_path == draft_model_path
        && preview.spec_type == spec_type
        && preview.spec_draft_n_max == spec_draft_n_max
        && preview.draft_max_tokens == draft_max_tokens
        && preview.draft_min_tokens == draft_min_tokens
        && (preview.draft_p_min - draft_p_min).abs() < f32::EPSILON
        && preview
            .args
            .iter()
            .rev()
            .take(extra_args.len())
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            == extra_args
}

fn loaded_context_satisfies_request(
    requested_context_size: Option<u32>,
    loaded_context_size: Option<u32>,
) -> bool {
    requested_context_size
        .is_none_or(|requested| loaded_context_size.is_some_and(|loaded| loaded >= requested))
}

fn disable_fit_for_explicit_context(context_size: Option<u32>, fit_mode: &mut String) -> bool {
    if context_size.is_some() && fit_mode.trim().eq_ignore_ascii_case("on") {
        *fit_mode = "off".to_string();
        true
    } else {
        false
    }
}

fn stderr_reports_unsupported_bf16_cache(stderr: &[String]) -> bool {
    let text = stderr.join("\n").to_ascii_lowercase();
    text.contains("bf16")
        && (text.contains("cache-type") || text.contains("kv cache") || text.contains("cache type"))
        && (text.contains("unsupported")
            || text.contains("not support")
            || text.contains("invalid")
            || text.contains("unknown")
            || text.contains("unrecognized"))
}

fn effective_api_endpoint<'a>(
    configured_host: &'a str,
    configured_port: u16,
    active_host: Option<&'a str>,
    active_port: Option<u16>,
) -> (&'a str, u16) {
    (
        active_host.unwrap_or(configured_host),
        active_port.unwrap_or(configured_port),
    )
}

fn classify_api_port_owner(pid: u32, current_pid: u32, name: Option<&str>) -> (String, bool) {
    let lower = name.unwrap_or_default().to_lowercase();
    if pid == current_pid {
        ("self".to_string(), false)
    } else if lower.contains("llama-server") {
        ("llama-server".to_string(), true)
    } else if lower.contains("inference-bridge") {
        ("inference-bridge".to_string(), true)
    } else if lower.is_empty() {
        ("ghost".to_string(), false)
    } else {
        ("other".to_string(), false)
    }
}

fn api_port_owner_info(pid: u32, current_pid: u32, name: Option<String>) -> ApiPortOwnerInfo {
    let (kind, killable) = classify_api_port_owner(pid, current_pid, name.as_deref());
    ApiPortOwnerInfo {
        pid,
        name: Some(name.unwrap_or_else(|| "Unknown or stale Windows port owner".to_string())),
        kind,
        killable,
    }
}

fn recovery_target_matches(
    requested_pid: u32,
    expected_kind: &str,
    owner: &ApiPortOwnerInfo,
) -> bool {
    owner.pid == requested_pid && owner.kind == expected_kind
}

#[cfg(test)]
mod tests {
    use super::{
        api_port_owner_info, classify_api_port_owner, classify_health_response,
        detect_backend_from_path, disable_fit_for_explicit_context, effective_api_endpoint,
        loaded_context_satisfies_request, qwen38_default_kv_type, qwen38_default_speculation,
        recovery_target_matches, resolve_launch_context_size, snapshot_with_reasoning_mode,
        stderr_reports_port_collision, stderr_reports_unsupported_bf16_cache,
        with_agent_stability_sampling, HealthReadiness, ModelRestoreSnapshot, RuntimeLoadOverrides,
    };

    #[tokio::test]
    async fn status_poll_preserves_the_gpu_claim_while_the_loader_owns_the_transition() {
        use crate::gpu_ownership::GpuWorkload::{Idle, Llm};
        use crate::state::{AppState, ModelLoadState};

        let mut state = AppState::new(crate::config::AppConfig::default()).unwrap();
        let model_load_mutex = state.model_load_mutex.clone();
        let transition = model_load_mutex.lock().await;
        state
            .gpu_ownership
            .claim(Llm, &[Idle], None)
            .unwrap()
            .commit();
        state.model_load_state = ModelLoadState::Swapping;
        state.loaded_model = Some("previous.gguf".to_string());
        // A temporarily detached runtime is non-idle and has no child.
        state.process.set_state_running();
        super::reconcile_runtime_from_status(&mut state).await;
        assert_eq!(state.gpu_ownership.current(), Llm);
        assert!(matches!(state.model_load_state, ModelLoadState::Swapping));
        assert_eq!(state.loaded_model.as_deref(), Some("previous.gguf"));

        drop(transition);
        super::reconcile_runtime_from_status(&mut state).await;
        assert_eq!(state.gpu_ownership.current(), Idle);
        assert!(matches!(state.model_load_state, ModelLoadState::Idle));
        assert!(state.loaded_model.is_none());
    }

    #[test]
    fn passes_through_requested_context() {
        assert_eq!(
            resolve_launch_context_size(Some(32768), Some(16384), Some(8192)),
            Some(32768)
        );
    }

    #[test]
    fn remembered_launch_settings_only_fill_unspecified_request_values() {
        let mut requested = RuntimeLoadOverrides {
            gpu_layers: Some(18),
            ..RuntimeLoadOverrides::default()
        };
        let remembered = RuntimeLoadOverrides {
            gpu_layers: Some(99),
            parallel_slots: Some(1),
            kv_cache_precision: Some("q8_0".to_string()),
            ..RuntimeLoadOverrides::default()
        };

        requested.inherit_missing(remembered);

        assert_eq!(requested.gpu_layers, Some(18));
        assert_eq!(requested.parallel_slots, Some(1));
        assert_eq!(requested.kv_cache_precision.as_deref(), Some("q8_0"));
    }

    #[test]
    fn last_used_snapshot_round_trips_exact_launch_settings() {
        let snapshot = ModelRestoreSnapshot {
            model_name: "RVN-Q4_K_M-multilingual-mtp.gguf".to_string(),
            model_path: "C:\\models\\RVN-Q4_K_M-multilingual-mtp.gguf".to_string(),
            context_size: Some(35_072),
            overrides: RuntimeLoadOverrides {
                gpu_layers: Some(999),
                kv_cache_precision: Some("f16".to_string()),
                spec_type: Some("draft-mtp".to_string()),
                spec_draft_n_max: Some(2),
                attach_mmproj: Some(true),
                force_reload: true,
                ..RuntimeLoadOverrides::default()
            },
        };
        let serialized = serde_json::to_value(&snapshot).expect("serialize last-used launch");
        let restored: ModelRestoreSnapshot =
            serde_json::from_value(serialized).expect("restore last-used launch");
        assert_eq!(restored, snapshot);
    }

    #[test]
    fn chat_reasoning_reload_changes_only_reasoning_mode() {
        let snapshot = ModelRestoreSnapshot {
            model_name: "OrcaCyber-Nano.gguf".to_string(),
            model_path: "C:\\models\\OrcaCyber-Nano.gguf".to_string(),
            context_size: Some(32_768),
            overrides: RuntimeLoadOverrides {
                gpu_layers: Some(999),
                parallel_slots: Some(1),
                kv_cache_precision: Some("f16".to_string()),
                cache_type_k: Some("f16".to_string()),
                cache_type_v: Some("f16".to_string()),
                attach_mmproj: Some(true),
                reasoning_mode: Some("off".to_string()),
                force_reload: false,
                ..RuntimeLoadOverrides::default()
            },
        };
        let mut expected = snapshot.clone();
        expected.overrides.reasoning_mode = Some("on".to_string());
        expected.overrides.force_reload = true;
        expected.overrides.reasoning_effort = Some(String::new());

        assert_eq!(
            snapshot_with_reasoning_mode(snapshot, " ON ").expect("valid reasoning mode"),
            expected
        );
    }

    #[test]
    fn chat_reasoning_reload_rejects_auto_and_unknown_modes() {
        let snapshot = ModelRestoreSnapshot {
            model_name: "model.gguf".to_string(),
            model_path: "C:\\models\\model.gguf".to_string(),
            context_size: Some(8_192),
            overrides: RuntimeLoadOverrides::default(),
        };

        assert!(snapshot_with_reasoning_mode(snapshot.clone(), "auto").is_err());
        assert!(snapshot_with_reasoning_mode(snapshot, "mystery").is_err());
    }

    #[test]
    fn none_when_nothing_requested() {
        assert_eq!(resolve_launch_context_size(None, None, None), None);
    }

    #[test]
    fn recognizes_backend_rejection_of_bf16_kv_cache() {
        assert!(stderr_reports_unsupported_bf16_cache(&[
            "error: invalid value 'bf16' for '--cache-type-k'".to_string()
        ]));
        assert!(!stderr_reports_unsupported_bf16_cache(&[
            "CUDA out of memory while loading tensors".to_string()
        ]));
    }

    #[test]
    fn ignores_zero() {
        assert_eq!(resolve_launch_context_size(Some(0), None, None), None);
    }

    #[test]
    fn model_default_precedes_generic_server_context() {
        assert_eq!(
            resolve_launch_context_size(None, Some(32768), Some(16384)),
            Some(32768)
        );
    }

    #[test]
    fn qwen38_long_context_iq4_uses_q8_kv_without_changing_other_tiers() {
        assert_eq!(
            qwen38_default_kv_type("qwen3.8-27b-uncensored-iq4-xs.gguf", Some(65_536)),
            "q8_0"
        );
        assert_eq!(
            qwen38_default_kv_type("qwen3.8-27b-uncensored-iq4-xs.gguf", Some(35_000)),
            "f16"
        );
        assert_eq!(
            qwen38_default_kv_type("qwen3.8-27b-uncensored-q5-k-m.gguf", Some(16_384)),
            "f16"
        );
        assert_eq!(
            qwen38_default_kv_type("qwen3-8-27b-uncensored-iq4-xs.gguf", Some(65_536)),
            "q8_0"
        );
        assert_eq!(
            qwen38_default_kv_type("qwen3.6-27b-uncensored-iq4-xs.gguf", Some(65_536)),
            "f16"
        );
    }

    #[test]
    fn qwen38_uses_validated_rvn_depth_only_with_verified_prediction_heads() {
        assert_eq!(
            qwen38_default_speculation("RVN-Q4_K_M-multilingual-mtp.gguf", true),
            ("draft-mtp", 3)
        );
        assert_eq!(
            qwen38_default_speculation("Qwen3.8-27B-UD-Q4_K_M.gguf", true),
            ("draft-mtp", 2)
        );
        assert_eq!(
            qwen38_default_speculation("RVN-Q5_K_M-multilingual-mtp.gguf", true),
            ("draft-mtp", 2)
        );
        assert_eq!(
            qwen38_default_speculation("RVN-Q4_K_M-multilingual-mtp.gguf", false),
            ("disabled", 0)
        );
    }

    #[test]
    fn health_readiness_requires_an_explicit_ok_status() {
        assert_eq!(
            classify_health_response(200, r#"{"status":"ok"}"#),
            HealthReadiness::Ready
        );
        assert_eq!(
            classify_health_response(200, r#"{"status":"loading"}"#),
            HealthReadiness::Loading
        );
        assert_eq!(
            classify_health_response(200, r#"{"status":"not_ready"}"#),
            HealthReadiness::Waiting
        );
        assert_eq!(
            classify_health_response(200, r#"{"message":"ok-looking but not ready"}"#),
            HealthReadiness::Waiting
        );
        assert_eq!(
            classify_health_response(503, r#"{"status":"loading"}"#),
            HealthReadiness::Loading
        );
    }

    #[test]
    fn recognizes_windows_and_posix_port_collisions() {
        assert!(stderr_reports_port_collision(&[
            "bind: Only one usage of each socket address is normally permitted. (os error 10048)"
                .to_string()
        ]));
        assert!(stderr_reports_port_collision(&[
            "listen failed: Address already in use".to_string()
        ]));
        assert!(!stderr_reports_port_collision(&[
            "CUDA out of memory".to_string()
        ]));
    }

    #[test]
    fn backend_detection_does_not_label_plain_cpu_runtime_as_gpu() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-backend-detection-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create runtime directory");
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        assert_eq!(detect_backend_from_path(Some(&server)), "CPU");
        std::fs::write(dir.join("ggml-cuda.dll"), b"").expect("write CUDA marker");
        assert_eq!(detect_backend_from_path(Some(&server)), "CUDA");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn agent_stability_sampling_replaces_stale_sampler_flags() {
        let args = vec![
            "--flash-attn".to_string(),
            "--temp=0.7".to_string(),
            "--top-p".to_string(),
            "0.8".to_string(),
            "--presence_penalty".to_string(),
            "1.5".to_string(),
        ];
        let updated = with_agent_stability_sampling(&args);
        assert!(updated.contains(&"--flash-attn".to_string()));
        assert!(!updated.contains(&"0.7".to_string()));
        assert!(!updated.contains(&"0.8".to_string()));
        assert!(!updated.contains(&"1.5".to_string()));
        assert!(updated.windows(2).any(|pair| pair == ["--temp", "0.1"]));
        assert!(updated.windows(2).any(|pair| pair == ["--top-p", "0.95"]));
        assert!(updated
            .windows(2)
            .any(|pair| pair == ["--presence-penalty", "0"]));
    }

    #[test]
    fn loaded_context_satisfies_equal_or_lower_request() {
        assert!(loaded_context_satisfies_request(None, Some(32768)));
        assert!(loaded_context_satisfies_request(Some(24576), Some(32768)));
        assert!(loaded_context_satisfies_request(Some(32768), Some(32768)));
        assert!(!loaded_context_satisfies_request(Some(32768), Some(24576)));
        assert!(!loaded_context_satisfies_request(Some(24576), None));
    }

    #[test]
    fn loaded_context_does_not_satisfy_higher_request() {
        assert!(!loaded_context_satisfies_request(Some(65536), Some(32768)));
    }

    #[test]
    fn explicit_context_disables_fit_on_so_llama_cannot_silently_clamp() {
        let mut fit_mode = "on".to_string();

        assert!(disable_fit_for_explicit_context(
            Some(140_288),
            &mut fit_mode
        ));
        assert_eq!(fit_mode, "off");
    }

    #[test]
    fn missing_context_leaves_fit_mode_unchanged() {
        let mut fit_mode = "on".to_string();

        assert!(!disable_fit_for_explicit_context(None, &mut fit_mode));
        assert_eq!(fit_mode, "on");
    }

    #[test]
    fn explicit_context_leaves_manual_fit_off_unchanged() {
        let mut fit_mode = "off".to_string();

        assert!(!disable_fit_for_explicit_context(
            Some(140_288),
            &mut fit_mode
        ));
        assert_eq!(fit_mode, "off");
    }

    #[test]
    fn active_bound_api_endpoint_overrides_stale_configured_endpoint() {
        assert_eq!(
            effective_api_endpoint("127.0.0.1", 8800, Some("127.0.0.1"), Some(8802)),
            ("127.0.0.1", 8802)
        );
    }

    #[test]
    fn configured_api_endpoint_is_used_when_no_fallback_is_active() {
        assert_eq!(
            effective_api_endpoint("127.0.0.1", 8800, None, None),
            ("127.0.0.1", 8800)
        );
    }

    #[test]
    fn unknown_port_owner_is_reported_as_non_killable_ghost() {
        assert_eq!(
            classify_api_port_owner(24_752, 13_080, None),
            ("ghost".to_string(), false)
        );
    }

    #[test]
    fn unresolved_port_owner_gets_accurate_safe_display_info() {
        let owner = api_port_owner_info(24_752, 13_080, None);

        assert_eq!(owner.pid, 24_752);
        assert_eq!(
            owner.name.as_deref(),
            Some("Unknown or stale Windows port owner")
        );
        assert_eq!(owner.kind, "ghost");
        assert!(!owner.killable);
    }

    #[test]
    fn current_process_port_owner_is_not_killable() {
        assert_eq!(
            classify_api_port_owner(13_080, 13_080, Some("inference-bridge.exe")),
            ("self".to_string(), false)
        );
    }

    #[test]
    fn recovery_refuses_owner_that_changed_from_ghost_to_recognized_process() {
        let current_owner =
            api_port_owner_info(24_752, 13_080, Some("inference-bridge.exe".to_string()));

        assert_eq!(current_owner.kind, "inference-bridge");
        assert!(!recovery_target_matches(24_752, "ghost", &current_owner));
    }
}

async fn publish_model_load_progress(
    state: &SharedState,
    transition: crate::state::ModelLoadState,
    stage: &str,
    msg: &str,
    progress: f32,
    done: bool,
    error: Option<String>,
) {
    let payload = crate::state::LoadProgress {
        stage: stage.to_string(),
        message: msg.to_string(),
        progress,
        done,
        error: error.clone(),
    };

    let app_handle = {
        let mut s = state.write().await;
        s.model_load_state = if done {
            done_model_load_state(&transition, error.as_deref())
        } else {
            transition.clone()
        };
        s.model_load_progress = Some(payload.clone());
        s.app_handle.clone()
    };

    emit_load_progress_payload(&app_handle, &payload);
}

async fn mark_model_reused_loaded(
    state: &SharedState,
    model_filename: &str,
    launch_preview: LaunchPreview,
    restore_snapshot: ModelRestoreSnapshot,
) {
    let payload = crate::state::LoadProgress {
        stage: "loaded".to_string(),
        message: format!("{model_filename} already loaded; reusing running llama-server."),
        progress: 1.0,
        done: true,
        error: None,
    };
    let app_handle = {
        let mut s = state.write().await;
        let scanned = s
            .model_registry
            .find_by_path(std::path::Path::new(&launch_preview.model_path))
            .cloned();
        let mut next_ref = crate::models::runtime_ref::RuntimeModelRef::from_launch(
            model_filename,
            &launch_preview,
        );
        if let Some(model) = scanned.as_ref() {
            next_ref = next_ref.bind_scanned(model);
        }
        if s.loaded_model_ref
            .as_ref()
            .is_none_or(|current| !current.same_source(&next_ref))
        {
            s.loaded_model_ref = Some(next_ref);
        }
        s.loaded_model = Some(model_filename.to_string());
        s.last_launch_preview = Some(launch_preview);
        s.last_model_restore = Some(restore_snapshot);
        s.image_queue_blocked_reason = None;
        s.model_load_state = crate::state::ModelLoadState::Loaded;
        s.model_load_progress = Some(payload.clone());
        s.app_handle.clone()
    };

    emit_load_progress_payload(&app_handle, &payload);
}

fn model_load_state_label(state: &crate::state::ModelLoadState) -> String {
    match state {
        crate::state::ModelLoadState::Idle => "Idle".to_string(),
        crate::state::ModelLoadState::Loading => "Loading".to_string(),
        crate::state::ModelLoadState::Swapping => "Swapping".to_string(),
        crate::state::ModelLoadState::Unloading => "Unloading".to_string(),
        crate::state::ModelLoadState::Loaded => "Loaded".to_string(),
        crate::state::ModelLoadState::Error(_) => "Error".to_string(),
    }
}

async fn store_launch_preview(state: &SharedState, preview: LaunchPreview) {
    let mut s = state.write().await;
    s.last_launch_preview = Some(preview);
}

fn empty_context_status(total_tokens: u32) -> crate::context::tracker::ContextStatus {
    crate::context::tracker::ContextStatus {
        total_tokens,
        used_tokens: 0,
        fill_ratio: 0.0,
        pinned_tokens: 0,
        rolling_tokens: 0,
        compressed_tokens: 0,
        last_compaction_action: None,
    }
}

/// Stop the runtime after a timed-out or cancelled load without holding the
/// state lock during the slow shutdown.
async fn stop_runtime_after_failed_load(state: &SharedState, msg: &str) {
    let pending = state.write().await.process.begin_shutdown();
    if let Some(pending) = pending {
        pending.complete().await;
    }
    let mut s = state.write().await;
    s.process.mark_idle_if_no_child();
    clear_runtime_after_backend_exit(&mut s, Some(msg.to_string()));
}

fn clear_runtime_after_backend_exit(
    state: &mut crate::state::AppState,
    error_message: Option<String>,
) {
    state
        .gpu_ownership
        .release_if(crate::gpu_ownership::GpuWorkload::Llm);
    if let Some(loaded) = state.loaded_model.take() {
        state.previous_model = Some(loaded);
    }
    state.loaded_model_ref = None;
    state.model_stats = None;
    state.last_context_status = Some(crate::context::tracker::ContextStatus::empty());

    if let Some(error_message) = error_message {
        state.model_load_state = crate::state::ModelLoadState::Error(error_message.clone());
        state.model_load_progress = Some(crate::state::LoadProgress {
            stage: "error".to_string(),
            message: error_message.clone(),
            progress: 0.0,
            done: true,
            error: Some(error_message),
        });
    } else {
        state.model_load_state = crate::state::ModelLoadState::Idle;
        state.model_load_progress = None;
    }
}

fn effective_profile_info_from_state(
    state: &crate::state::AppState,
    requested_model: Option<&str>,
) -> Result<EffectiveProfileInfo, String> {
    let resolved_model = requested_model
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .or_else(|| state.loaded_model.clone())
        .or_else(|| {
            state
                .model_registry
                .list()
                .first()
                .map(|model| model.filename.clone())
        })
        .ok_or_else(|| "No model is available to resolve an effective profile".to_string())?;

    let canonical_model = state
        .model_registry
        .find_by_name(&resolved_model)
        .map(|model| model.filename.clone())
        .unwrap_or_else(|| resolved_model.clone());

    Ok(EffectiveProfileInfo {
        requested_model: requested_model
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty()),
        override_entry: effective_override(&canonical_model),
        profile: state.effective_profile_for_model(&resolved_model),
        resolved_model: Some(canonical_model),
    })
}

pub fn get_effective_profile_for_shared(
    state: &crate::state::AppState,
    model_name: Option<&str>,
) -> Result<EffectiveProfileInfo, String> {
    effective_profile_info_from_state(state, model_name)
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RuntimeLoadOverrides {
    pub gpu_layers: Option<i32>,
    pub threads: Option<u32>,
    pub threads_batch: Option<u32>,
    pub batch_size: Option<u32>,
    pub ubatch_size: Option<u32>,
    pub flash_attn: Option<bool>,
    pub use_mmap: Option<bool>,
    pub use_mlock: Option<bool>,
    pub cont_batching: Option<bool>,
    pub parallel_slots: Option<u32>,
    pub main_gpu: Option<i32>,
    pub defrag_thold: Option<f32>,
    pub rope_freq_scale: Option<f32>,
    pub kv_cache_precision: Option<String>,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    pub kv_unified: Option<bool>,
    pub no_warmup: Option<bool>,
    pub ctx_shift: Option<bool>,
    pub hf_repo: Option<String>,
    pub hf_file: Option<String>,
    pub fit_mode: Option<String>,
    pub cache_ram_mb: Option<u32>,
    pub ctxcp: Option<u32>,
    pub use_jinja: Option<bool>,
    pub reasoning_mode: Option<String>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    pub reasoning_preserve: Option<bool>,
    pub template_mode: Option<String>,
    pub template_name: Option<String>,
    pub custom_template_path: Option<String>,
    pub chat_template_kwargs_json: Option<String>,
    pub draft_model_path: Option<String>,
    pub spec_type: Option<String>,
    pub spec_draft_n_max: Option<u32>,
    pub draft_max_tokens: Option<u32>,
    pub draft_min_tokens: Option<u32>,
    pub draft_p_min: Option<f32>,
    pub extra_args: Option<Vec<String>>,
    pub attach_mmproj: Option<bool>,
    pub force_reload: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelRestoreSnapshot {
    pub model_name: String,
    pub model_path: String,
    pub context_size: Option<u32>,
    pub overrides: RuntimeLoadOverrides,
}

impl ModelRestoreSnapshot {
    fn from_launch_config(model_name: String, config: &LaunchConfig) -> Self {
        Self {
            model_name,
            model_path: config.model_path.to_string_lossy().to_string(),
            context_size: config.context_size,
            overrides: RuntimeLoadOverrides {
                gpu_layers: Some(config.gpu_layers),
                threads: Some(config.threads),
                threads_batch: Some(config.threads_batch),
                batch_size: Some(config.batch_size),
                ubatch_size: Some(config.ubatch_size),
                flash_attn: Some(config.flash_attn),
                use_mmap: Some(config.use_mmap),
                use_mlock: Some(config.use_mlock),
                cont_batching: Some(config.cont_batching),
                parallel_slots: Some(config.parallel_slots),
                main_gpu: Some(config.main_gpu),
                defrag_thold: Some(config.defrag_thold),
                rope_freq_scale: Some(config.rope_freq_scale),
                kv_cache_precision: Some(config.kv_cache_precision.clone()),
                cache_type_k: Some(config.cache_type_k.clone()),
                cache_type_v: Some(config.cache_type_v.clone()),
                kv_unified: Some(config.kv_unified),
                no_warmup: Some(config.no_warmup),
                ctx_shift: Some(config.ctx_shift),
                hf_repo: config.hf_repo.clone(),
                hf_file: config.hf_file.clone(),
                fit_mode: config.fit_mode.clone(),
                cache_ram_mb: config.cache_ram_mb,
                ctxcp: config.ctxcp,
                use_jinja: Some(config.use_jinja),
                reasoning_mode: config.reasoning_mode.clone(),
                reasoning_effort: config.reasoning_effort.clone(),
                reasoning_preserve: Some(config.reasoning_preserve),
                template_mode: Some(config.template_mode.clone()),
                template_name: config.template_name.clone(),
                custom_template_path: config
                    .template_file
                    .as_ref()
                    .map(|path| path.to_string_lossy().to_string()),
                chat_template_kwargs_json: config.chat_template_kwargs_json.clone(),
                draft_model_path: Some(config.draft_model_path.clone()),
                spec_type: Some(config.spec_type.clone()),
                spec_draft_n_max: Some(config.spec_draft_n_max),
                draft_max_tokens: Some(config.draft_max_tokens),
                draft_min_tokens: Some(config.draft_min_tokens),
                draft_p_min: Some(config.draft_p_min),
                extra_args: Some(config.extra_args.clone()),
                attach_mmproj: Some(config.attach_mmproj),
                force_reload: true,
            },
        }
    }
}

fn read_last_used_snapshot() -> Result<Option<ModelRestoreSnapshot>, String> {
    super::benchmark_jobs::interrupted_last_used()?
        .unwrap_or_else(crate::models::overrides::last_used_launch)
        .map(|value| {
            serde_json::from_value(value)
                .map_err(|error| format!("Saved last-used model settings are invalid: {error}"))
        })
        .transpose()
}

fn persist_last_used_snapshot(snapshot: &ModelRestoreSnapshot) {
    match serde_json::to_value(snapshot) {
        Ok(value) => {
            if let Err(error) = crate::models::overrides::set_last_used_launch(value) {
                tracing::warn!(%error, "Could not save the last-used model settings");
            }
        }
        Err(error) => tracing::warn!(%error, "Could not serialize the last-used model settings"),
    }
}

fn snapshot_with_reasoning_mode(
    mut snapshot: ModelRestoreSnapshot,
    reasoning_mode: &str,
) -> Result<ModelRestoreSnapshot, String> {
    let reasoning_mode = reasoning_mode.trim().to_ascii_lowercase();
    if !matches!(reasoning_mode.as_str(), "on" | "off") {
        return Err("Chat reasoning mode must be 'on' or 'off'.".to_string());
    }
    snapshot.overrides.reasoning_mode = Some(reasoning_mode);
    snapshot.overrides.reasoning_effort = Some(String::new());
    snapshot.overrides.force_reload = true;
    Ok(snapshot)
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeLoadRequest {
    #[serde(default)]
    pub context_size: Option<u32>,
    #[serde(default)]
    pub gpu_layers: Option<i32>,
    #[serde(default)]
    pub threads: Option<u32>,
    #[serde(default)]
    pub threads_batch: Option<u32>,
    #[serde(default)]
    pub batch_size: Option<u32>,
    #[serde(default)]
    pub ubatch_size: Option<u32>,
    #[serde(default)]
    pub flash_attn: Option<bool>,
    #[serde(default)]
    pub use_mmap: Option<bool>,
    #[serde(default)]
    pub use_mlock: Option<bool>,
    #[serde(default)]
    pub cont_batching: Option<bool>,
    #[serde(default)]
    pub parallel_slots: Option<u32>,
    #[serde(default)]
    pub main_gpu: Option<i32>,
    #[serde(default)]
    pub defrag_thold: Option<f32>,
    #[serde(default)]
    pub rope_freq_scale: Option<f32>,
    #[serde(default, alias = "kv_cache_precision")]
    pub kv_cache_precision: Option<String>,
    #[serde(
        default,
        alias = "cacheTypeK",
        alias = "cache_type_k",
        alias = "kv_cache_type_k"
    )]
    pub kv_cache_type_k: Option<String>,
    #[serde(
        default,
        alias = "cacheTypeV",
        alias = "cache_type_v",
        alias = "kv_cache_type_v"
    )]
    pub kv_cache_type_v: Option<String>,
    #[serde(default)]
    pub kv_unified: Option<bool>,
    #[serde(default)]
    pub no_warmup: Option<bool>,
    #[serde(default)]
    pub ctx_shift: Option<bool>,
    #[serde(default)]
    pub hf_repo: Option<String>,
    #[serde(default)]
    pub hf_file: Option<String>,
    #[serde(default)]
    pub fit_mode: Option<String>,
    #[serde(default)]
    pub cache_ram_mb: Option<u32>,
    #[serde(default)]
    pub ctxcp: Option<u32>,
    #[serde(default)]
    pub use_jinja: Option<bool>,
    #[serde(default)]
    pub reasoning_mode: Option<String>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub reasoning_preserve: Option<bool>,
    #[serde(default)]
    pub template_mode: Option<String>,
    #[serde(default)]
    pub template_name: Option<String>,
    #[serde(default)]
    pub custom_template_path: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs_json: Option<String>,
    #[serde(default)]
    pub draft_model_path: Option<String>,
    #[serde(default)]
    pub spec_type: Option<String>,
    #[serde(default)]
    pub spec_draft_n_max: Option<u32>,
    #[serde(default)]
    pub draft_max_tokens: Option<u32>,
    #[serde(default)]
    pub draft_min_tokens: Option<u32>,
    #[serde(default)]
    pub draft_p_min: Option<f32>,
    #[serde(default)]
    pub extra_args: Option<Vec<String>>,
    #[serde(default)]
    pub attach_mmproj: Option<bool>,
    #[serde(default)]
    pub force_reload: bool,
}

impl RuntimeLoadRequest {
    pub fn normalized_context_size(&self) -> Option<u32> {
        normalize_requested_context_size(self.context_size)
    }

    pub fn into_overrides(self) -> RuntimeLoadOverrides {
        RuntimeLoadOverrides {
            gpu_layers: self.gpu_layers,
            threads: self.threads,
            threads_batch: self.threads_batch,
            batch_size: self.batch_size,
            ubatch_size: self.ubatch_size,
            flash_attn: self.flash_attn,
            use_mmap: self.use_mmap,
            use_mlock: self.use_mlock,
            cont_batching: self.cont_batching,
            parallel_slots: self.parallel_slots,
            main_gpu: self.main_gpu,
            defrag_thold: self.defrag_thold,
            rope_freq_scale: self.rope_freq_scale,
            kv_cache_precision: self.kv_cache_precision,
            cache_type_k: self.kv_cache_type_k,
            cache_type_v: self.kv_cache_type_v,
            kv_unified: self.kv_unified,
            no_warmup: self.no_warmup,
            ctx_shift: self.ctx_shift,
            hf_repo: self.hf_repo,
            hf_file: self.hf_file,
            fit_mode: self.fit_mode,
            cache_ram_mb: self.cache_ram_mb,
            ctxcp: self.ctxcp,
            use_jinja: self.use_jinja,
            reasoning_mode: self.reasoning_mode,
            reasoning_effort: self.reasoning_effort,
            reasoning_preserve: self.reasoning_preserve,
            template_mode: self.template_mode,
            template_name: self.template_name,
            custom_template_path: self.custom_template_path,
            chat_template_kwargs_json: self.chat_template_kwargs_json,
            draft_model_path: self.draft_model_path,
            spec_type: self.spec_type,
            spec_draft_n_max: self.spec_draft_n_max,
            draft_max_tokens: self.draft_max_tokens,
            draft_min_tokens: self.draft_min_tokens,
            draft_p_min: self.draft_p_min,
            extra_args: self.extra_args,
            attach_mmproj: self.attach_mmproj,
            force_reload: self.force_reload,
        }
    }
}

impl RuntimeLoadOverrides {
    fn inherit_missing(&mut self, defaults: RuntimeLoadOverrides) {
        macro_rules! inherit {
            ($($field:ident),+ $(,)?) => {
                $(if self.$field.is_none() {
                    self.$field = defaults.$field;
                })+
            };
        }
        inherit!(
            gpu_layers,
            threads,
            threads_batch,
            batch_size,
            ubatch_size,
            flash_attn,
            use_mmap,
            use_mlock,
            cont_batching,
            parallel_slots,
            main_gpu,
            defrag_thold,
            rope_freq_scale,
            kv_cache_precision,
            cache_type_k,
            cache_type_v,
            kv_unified,
            no_warmup,
            ctx_shift,
            hf_repo,
            hf_file,
            fit_mode,
            cache_ram_mb,
            ctxcp,
            use_jinja,
            reasoning_mode,
            reasoning_effort,
            reasoning_preserve,
            template_mode,
            template_name,
            custom_template_path,
            chat_template_kwargs_json,
            draft_model_path,
            spec_type,
            spec_draft_n_max,
            draft_max_tokens,
            draft_min_tokens,
            draft_p_min,
            extra_args,
            attach_mmproj,
        );
    }
}

/// Core backend model loading logic, used by both the REST API and headless mode.
///
/// Emits `model-load-progress` Tauri events when an `app_handle` is stored in
/// AppState (GUI mode). In headless/API-only mode the handle is `None` and the
/// function is silent toward the frontend.
pub async fn backend_load_model_with_overrides(
    state: SharedState,
    model_name: String,
    context_size: Option<u32>,
    overrides: RuntimeLoadOverrides,
) -> Result<String, String> {
    backend_load_model_with_overrides_internal(
        state,
        model_name,
        context_size,
        overrides,
        false,
        false,
        None,
    )
    .await
}

pub async fn backend_restore_model_snapshot(
    state: SharedState,
    snapshot: ModelRestoreSnapshot,
) -> Result<String, String> {
    backend_load_model_with_overrides_internal(
        state,
        snapshot.model_name,
        snapshot.context_size,
        snapshot.overrides,
        true,
        true,
        None,
    )
    .await
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChatContextStep {
    pub from: u32,
    pub to: u32,
}

impl ChatContextStep {
    pub(crate) fn for_runtime(
        context: u32,
        cache_k: Option<&str>,
        cache_v: Option<&str>,
    ) -> Option<Self> {
        let to = match context {
            8_192 => 32_768,
            32_768 if cache_k == Some("q8_0") && cache_v == Some("q8_0") => 65_536,
            _ => return None,
        };
        Some(Self { from: context, to })
    }

    fn needs_vram_check(self) -> bool {
        self.to == 65_536
    }
}

struct ChatContextRecovery<'a> {
    request_id: &'a str,
    port: u16,
    step: ChatContextStep,
    prompt_tokens: Option<u64>,
}

#[derive(Debug, serde::Serialize)]
struct ChatVramBudget {
    current_kv_mib: u64,
    required_free_mib: u64,
    free_mib: u64,
}

fn q8_context_vram_budget(current_kv_mib: u64, free_mib: u64) -> Result<ChatVramBudget, String> {
    const HEADROOM_MIB: u64 = 1024;
    if current_kv_mib == 0 {
        return Err("llama-server did not report its CUDA KV allocation".into());
    }
    // 64K is twice the current 32K token capacity. Existing model weights and
    // cache allocations are already reflected in the live free-memory reading.
    let required_free_mib = current_kv_mib.saturating_add(HEADROOM_MIB);
    if free_mib < required_free_mib {
        return Err(format!("64K Q8 needs at least {required_free_mib} MiB free VRAM (including {HEADROOM_MIB} MiB headroom). Only {free_mib} MiB is free."));
    }
    Ok(ChatVramBudget {
        current_kv_mib,
        required_free_mib,
        free_mib,
    })
}

#[cfg(test)]
#[test]
fn only_q8_at_32k_can_grow_to_64k_with_measured_headroom() {
    assert_eq!(
        ChatContextStep::for_runtime(8_192, Some("f16"), Some("f16"))
            .unwrap()
            .to,
        32_768
    );
    for (key, value) in [
        (Some("f16"), Some("f16")),
        (Some("q8_0"), Some("f16")),
        (None, None),
    ] {
        assert!(ChatContextStep::for_runtime(32_768, key, value).is_none());
    }
    assert!(
        ChatContextStep::for_runtime(32_768, Some("q8_0"), Some("q8_0"))
            .unwrap()
            .needs_vram_check()
    );
    assert!(ChatContextStep::for_runtime(65_536, Some("q8_0"), Some("q8_0")).is_none());
    assert!(q8_context_vram_budget(612, 1_635).is_err());
    assert_eq!(
        q8_context_vram_budget(612, 1_636)
            .unwrap()
            .required_free_mib,
        1_636
    );
    assert!(q8_context_vram_budget(0, 24_576).is_err());
}

async fn check_q8_context_vram(state: &SharedState) -> Result<ChatVramBudget, String> {
    // A reported CUDA allocation identifies the backend without relying on
    // vendor-specific startup banners that may be suppressed.
    let current_kv_mib = state.read().await.process.cuda_kv_mib();
    let gpus = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        tokio::task::spawn_blocking(query_gpu_memory),
    )
    .await
    .map_err(|_| "Timed out reading GPU memory".to_string())?
    .map_err(|error| format!("Could not read GPU memory: {error}"))??;
    let [gpu] = gpus.as_slice() else {
        return Err("Could not match the loaded CUDA cache to one GPU's free memory".into());
    };
    q8_context_vram_budget(current_kv_mib, gpu.free_mb)
}

pub(crate) async fn reload_chat_context(
    state: &SharedState,
    request_id: &str,
    port: u16,
    step: ChatContextStep,
    prompt_tokens: Option<u64>,
) -> Result<(), String> {
    let (snapshot, launch_size) = {
        let s = state.read().await;
        let snapshot = s
            .last_model_restore
            .clone()
            .ok_or("No saved launch settings for the active model")?;
        let preview = s
            .last_launch_preview
            .as_ref()
            .ok_or("No active model launch settings")?;
        let original_launch_size = preview
            .args
            .windows(2)
            .find(|pair| pair[0] == "--ctx-size")
            .and_then(|pair| pair[1].parse::<u32>().ok())
            .unwrap_or(step.from);
        // A non-unified KV configuration may split the launched window across slots.
        let launch_size = step
            .to
            .saturating_mul((original_launch_size / step.from).max(1));
        (snapshot, launch_size)
    };
    backend_load_model_with_overrides_internal(
        state.clone(),
        snapshot.model_path,
        Some(launch_size),
        snapshot.overrides,
        false,
        true,
        Some(ChatContextRecovery {
            request_id,
            port,
            step,
            prompt_tokens,
        }),
    )
    .await?;
    let s = state.read().await;
    if s.model_stats
        .as_ref()
        .is_some_and(|stats| stats.context_size == step.to)
    {
        Ok(())
    } else {
        Err(format!(
            "The reloaded runtime did not provide a {}K chat context",
            step.to / 1024
        ))
    }
}

async fn backend_load_model_with_overrides_internal(
    state: SharedState,
    model_name: String,
    context_size: Option<u32>,
    overrides: RuntimeLoadOverrides,
    image_restore: bool,
    exact_snapshot: bool,
    chat_recovery: Option<ChatContextRecovery<'_>>,
) -> Result<String, String> {
    let mutex = state.read().await.model_load_mutex.clone();
    let _guard = mutex.lock().await;
    load_model_locked(
        state,
        model_name,
        context_size,
        overrides,
        LoadPolicy {
            image_restore,
            exact_snapshot,
            chat_recovery,
            idle_only: false,
        },
    )
    .await
}

struct LoadPolicy<'a> {
    image_restore: bool,
    exact_snapshot: bool,
    chat_recovery: Option<ChatContextRecovery<'a>>,
    idle_only: bool,
}

pub(crate) async fn load_idle_model(
    state: SharedState,
    name: String,
    context: Option<u32>,
    overrides: RuntimeLoadOverrides,
) -> Result<String, String> {
    let mutex = state.read().await.model_load_mutex.clone();
    let guard = mutex.lock().await;
    load_idle_model_locked(state, name, context, overrides, &guard).await
}

/// Callers hold the lifecycle mutex through selection, launch and inspection.
pub(crate) async fn load_idle_model_locked(
    state: SharedState,
    model_name: String,
    context_size: Option<u32>,
    overrides: RuntimeLoadOverrides,
    _transition: &tokio::sync::MutexGuard<'_, ()>,
) -> Result<String, String> {
    load_model_locked(
        state,
        model_name,
        context_size,
        overrides,
        LoadPolicy {
            image_restore: false,
            exact_snapshot: false,
            chat_recovery: None,
            idle_only: true,
        },
    )
    .await
}

async fn load_model_locked(
    state: SharedState,
    model_name: String,
    mut context_size: Option<u32>,
    mut overrides: RuntimeLoadOverrides,
    policy: LoadPolicy<'_>,
) -> Result<String, String> {
    let LoadPolicy {
        image_restore,
        exact_snapshot,
        chat_recovery,
        idle_only,
    } = policy;
    // Refuse before touching the old runtime when the larger cache will not fit.
    let vram = if chat_recovery
        .as_ref()
        .is_some_and(|recovery| recovery.step.needs_vram_check())
    {
        Some(check_q8_context_vram(&state).await?)
    } else {
        None
    };
    let gpu_ownership = {
        let s = state.read().await;
        s.gpu_ownership.clone()
    };
    let allowed_owners = if image_restore {
        &[
            crate::gpu_ownership::GpuWorkload::Idle,
            crate::gpu_ownership::GpuWorkload::Llm,
            crate::gpu_ownership::GpuWorkload::Image,
        ][..]
    } else {
        &[
            crate::gpu_ownership::GpuWorkload::Idle,
            crate::gpu_ownership::GpuWorkload::Llm,
        ][..]
    };
    let mut gpu_claim = gpu_ownership
        .claim(crate::gpu_ownership::GpuWorkload::Llm, allowed_owners, None)
        .map_err(|error| error.to_string())?;

    // Keep the original request and scheduler alive during a context-only
    // reload. Other loads still cancel the requests tied to their old runtime.
    let _reserved_slots = {
        let mut s = state.write().await;
        let slots = if let Some(recovery) = &chat_recovery {
            let parent = s
                .generation_cancels
                .get(recovery.request_id)
                .filter(|cancel| !cancel.is_cancelled())
                .cloned();
            if s.process.port() != recovery.port
                || !matches!(
                    s.process.state(),
                    crate::engine::process::ProcessState::Running
                )
                || !s
                    .model_stats
                    .as_ref()
                    .is_some_and(|stats| stats.context_size == recovery.step.from)
                || !s.last_launch_preview.as_ref().is_some_and(|preview| {
                    ChatContextStep::for_runtime(
                        recovery.step.from,
                        preview.cache_type_k.as_deref(),
                        preview.cache_type_v.as_deref(),
                    ) == Some(recovery.step)
                })
                || !s
                    .last_model_restore
                    .as_ref()
                    .is_some_and(|snapshot| snapshot.model_path == model_name)
                || s.generation_cancels.len() != 1
                || s.request_scheduler.snapshot().active != 1
            {
                return Err("The active runtime changed or another request is running".into());
            }
            let slots = s
                .request_scheduler
                .try_reserve_other_slots()
                .ok_or("Another inference has acquired a slot")?;
            s.model_load_cancel = parent
                .ok_or("Chat was cancelled before context recovery")?
                .child_token();
            Some(slots)
        } else {
            let reservation =
                if idle_only {
                    if !s.generation_cancels.is_empty() {
                        return Err("Another generation started. Retry when idle.".into());
                    }
                    Some(s.request_scheduler.try_reserve_idle().ok_or(
                        "A request is active or queued. Retry the model change when idle.",
                    )?)
                } else {
                    None
                };
            s.model_load_cancel = tokio_util::sync::CancellationToken::new();
            reservation
        };
        if !idle_only && chat_recovery.is_none() && !s.generation_cancels.is_empty() {
            let count = s.generation_cancels.len().max(1);
            for cancel in s.generation_cancels.values() {
                cancel.cancel();
            }
            s.generation_cancel.cancel();
            s.cumulative_metrics.total_cancellations += count as u64;
            tracing::info!("Cancelled active inference for new model load");
        }
        s.cumulative_metrics.total_model_loads += 1;
        slots
    };

    let transition = {
        let s = state.read().await;
        load_transition_for_request(s.loaded_model.as_deref(), &model_name)
    };

    // Grab the app handle once (no lock held after this point).
    let app_handle = {
        let s = state.read().await;
        s.app_handle.clone()
    };

    if let Some(recovery) = &chat_recovery {
        let s = state.read().await;
        if let Ok(db) = s.session_db.lock() {
            let event = serde_json::json!({"from":recovery.step.from,"to":recovery.step.to,
                "prompt_tokens":recovery.prompt_tokens,"vram":vram});
            if let Err(error) = db.timeline_event(recovery.request_id, "context_reloading", event) {
                tracing::warn!(%error, "Could not record chat context reload");
            }
        }
        if let Some(app) = &app_handle {
            use tauri::Emitter;
            let _ = app.emit(
                "stream-retrying",
                format!(
                    "{}K context limit reached. Reloading at {}K…",
                    recovery.step.from / 1024,
                    recovery.step.to / 1024
                ),
            );
        }
    }

    publish_model_load_progress(
        &state,
        transition.clone(),
        "resolving",
        "Resolving model...",
        0.0,
        false,
        None,
    )
    .await;

    // Phase 1: Resolve model info (brief lock) + claim loading generation
    let (
        config,
        model_filename,
        my_generation,
        launch_preview,
        restore_snapshot,
        reused_existing,
        forced_jinja_for_tool_profile,
    ) = {
        let model = {
            let s = state.read().await;
            s.model_registry.find_by_name(&model_name).cloned()
        };

        let model = if let Some(model) = model {
            model
        } else {
            let scan_dirs = {
                let s = state.read().await;
                s.config.models.scan_dirs.clone()
            };
            let scanned = tokio::task::spawn_blocking(move || scanner::scan_all(&scan_dirs))
                .await
                .map_err(|e| format!("Failed to rescan models: {e}"))?;

            let mut s = state.write().await;
            s.model_registry.update(scanned);
            s.model_registry
                .find_by_name(&model_name)
                .cloned()
                .ok_or_else(|| {
                    let msg = format!("Model not found: {model_name}");
                    let payload = crate::state::LoadProgress {
                        stage: "error".to_string(),
                        message: msg.clone(),
                        progress: 0.0,
                        done: true,
                        error: Some(msg.clone()),
                    };
                    emit_load_progress_payload(&app_handle, &payload);
                    msg
                })?
        };

        if !image_restore && !exact_snapshot {
            if let Some(stored) = model_launch_preferences(&model.filename).remembered_config {
                // Version 4 stores a backend-ready runtime request alongside the
                // richer UI form state. Older entries only have `config`, so keep
                // that as a migration fallback.
                let stored_config = stored
                    .get("runtime")
                    .or_else(|| stored.get("config"))
                    .cloned()
                    .unwrap_or(stored);
                match serde_json::from_value::<RuntimeLoadRequest>(stored_config) {
                    Ok(saved) => {
                        if context_size.is_none() {
                            context_size = saved.normalized_context_size();
                        }
                        overrides.inherit_missing(saved.into_overrides());
                    }
                    Err(error) => tracing::warn!(
                        model = %model.filename,
                        %error,
                        "Ignoring invalid remembered model launch settings"
                    ),
                }
            }
        }

        // Snapshot configuration under a brief read lock. Template resolution
        // (may fetch from the network) and the launch preview (may spawn
        // `llama-server --help` / `where`) run without holding any state lock.
        let (hf_api_key, default_ctx_size, base_process_config, launch_planner) = {
            let s = state.read().await;
            (
                s.config.hub.hf_api_key.clone(),
                s.config.server.default_ctx_size,
                s.config.process.clone(),
                s.process.launch_planner(),
            )
        };
        let hf_metadata = model.hf_metadata.clone();
        let architecture = model
            .gguf_meta
            .as_ref()
            .and_then(|meta| meta.architecture.as_deref());
        let effective_profile = crate::models::overrides::detect_effective_profile_with_arch(
            &model.filename,
            architecture,
        );
        let ctx = resolve_launch_context_size(
            context_size,
            effective_profile.default_context_window,
            default_ctx_size,
        );
        let mut process_config = base_process_config.clone();
        let normalized_model_name = model.filename.to_ascii_lowercase().replace('_', "-");
        let uses_agentic_qwen_defaults = crate::models::identity::is_qwen38(&model.filename);
        if uses_agentic_qwen_defaults {
            // Capability-aware defaults for headless/API loads. Explicit REST,
            // CLI or remembered UI values below always win.
            if overrides.parallel_slots.is_none() {
                process_config.parallel_slots = 1;
            }
            if overrides.kv_cache_precision.is_none()
                && overrides.cache_type_k.is_none()
                && overrides.cache_type_v.is_none()
            {
                let kv_type = qwen38_default_kv_type(&normalized_model_name, ctx);
                process_config.kv_cache_precision = kv_type.to_string();
                process_config.cache_type_k = kv_type.to_string();
                process_config.cache_type_v = kv_type.to_string();
            }
            if overrides.kv_unified.is_none() {
                process_config.kv_unified = true;
            }
            if overrides.reasoning_mode.is_none() {
                process_config.reasoning_mode = "off".to_string();
            }
            if overrides.reasoning_preserve.is_none() {
                process_config.reasoning_preserve = false;
            }
            if overrides.extra_args.is_none() {
                process_config.extra_args =
                    with_agent_stability_sampling(&process_config.extra_args);
            }
            if model.supports_mtp
                && overrides.draft_model_path.is_none()
                && overrides.spec_type.is_none()
                && overrides.spec_draft_n_max.is_none()
            {
                process_config.draft_model_path.clear();
                let (spec_type, draft_n) =
                    qwen38_default_speculation(&normalized_model_name, model.supports_mtp);
                process_config.spec_type = spec_type.to_string();
                process_config.spec_draft_n_max = draft_n;
            }
        }
        if let Some(gpu_layers) = overrides.gpu_layers {
            process_config.gpu_layers = gpu_layers;
        }
        if let Some(threads) = overrides.threads {
            process_config.threads = threads;
        }
        if let Some(threads_batch) = overrides.threads_batch {
            process_config.threads_batch = threads_batch;
        }
        if let Some(batch_size) = overrides.batch_size {
            process_config.batch_size = batch_size;
        }
        if let Some(ubatch_size) = overrides.ubatch_size {
            process_config.ubatch_size = ubatch_size;
        }
        if let Some(flash_attn) = overrides.flash_attn {
            process_config.flash_attn = flash_attn;
        }
        if let Some(use_mmap) = overrides.use_mmap {
            process_config.use_mmap = use_mmap;
        }
        if let Some(use_mlock) = overrides.use_mlock {
            process_config.use_mlock = use_mlock;
        }
        if let Some(cont_batching) = overrides.cont_batching {
            process_config.cont_batching = cont_batching;
        }
        if let Some(parallel_slots) = overrides.parallel_slots {
            process_config.parallel_slots = parallel_slots.max(1);
        }
        if let Some(main_gpu) = overrides.main_gpu {
            process_config.main_gpu = main_gpu.max(0);
        }
        if let Some(defrag_thold) = overrides.defrag_thold {
            process_config.defrag_thold = defrag_thold.max(0.0);
        }
        if let Some(rope_freq_scale) = overrides.rope_freq_scale {
            process_config.rope_freq_scale = rope_freq_scale.max(0.0);
        }
        if let Some(kv_cache_precision) = overrides.kv_cache_precision.as_ref() {
            process_config.kv_cache_precision =
                crate::engine::process::normalize_kv_cache_precision(kv_cache_precision);
        }
        if let Some(cache_type_k) = overrides.cache_type_k.as_ref() {
            process_config.cache_type_k = cache_type_k.trim().to_ascii_lowercase();
        }
        if let Some(cache_type_v) = overrides.cache_type_v.as_ref() {
            process_config.cache_type_v = cache_type_v.trim().to_ascii_lowercase();
        }
        if let Some(kv_unified) = overrides.kv_unified {
            process_config.kv_unified = kv_unified;
        }
        if let Some(no_warmup) = overrides.no_warmup {
            process_config.no_warmup = no_warmup;
        }
        if let Some(ctx_shift) = overrides.ctx_shift {
            process_config.ctx_shift = ctx_shift;
        }
        if let Some(fit_mode) = overrides.fit_mode.as_ref() {
            process_config.fit_mode = fit_mode.clone();
        }
        if disable_fit_for_explicit_context(ctx, &mut process_config.fit_mode) {
            tracing::warn!(
                requested_context_size = ?ctx,
                "Explicit context size requested; disabling --fit so llama-server does not silently reduce n_ctx"
            );
        }
        if let Some(cache_ram_mb) = overrides.cache_ram_mb {
            process_config.cache_ram_mb = Some(cache_ram_mb);
        }
        if let Some(ctxcp) = overrides.ctxcp {
            process_config.ctxcp = Some(ctxcp);
        }
        if let Some(use_jinja) = overrides.use_jinja {
            process_config.use_jinja = use_jinja;
        }
        if let Some(reasoning_mode) = overrides.reasoning_mode.as_ref() {
            process_config.reasoning_mode = reasoning_mode.clone();
        }
        if let Some(effort) = overrides.reasoning_effort.as_ref() {
            if !effort.is_empty() {
                crate::engine::reasoning::validate(effort)?;
            }
            process_config.reasoning_effort =
                Some(effort.clone()).filter(|value| !value.is_empty());
        }
        if let Some(reasoning_preserve) = overrides.reasoning_preserve {
            process_config.reasoning_preserve = reasoning_preserve;
        }
        if let Some(template_mode) = overrides.template_mode.as_ref() {
            process_config.template_mode = template_mode.clone();
        }
        if let Some(template_name) = overrides.template_name.as_ref() {
            process_config.template_name = Some(template_name.clone());
        }
        if let Some(custom_template_path) = overrides.custom_template_path.as_ref() {
            process_config.custom_template_path = Some(custom_template_path.clone());
        }
        if let Some(chat_template_kwargs_json) = overrides.chat_template_kwargs_json.as_ref() {
            process_config.chat_template_kwargs_json = Some(chat_template_kwargs_json.clone());
        }
        if let Some(draft_model_path) = overrides.draft_model_path.as_ref() {
            process_config.draft_model_path = draft_model_path.clone();
        }
        if let Some(spec_type) = overrides.spec_type.as_ref() {
            process_config.spec_type = spec_type.clone();
        }
        if let Some(spec_draft_n_max) = overrides.spec_draft_n_max {
            process_config.spec_draft_n_max = spec_draft_n_max;
        }
        if let Some(draft_max_tokens) = overrides.draft_max_tokens {
            process_config.draft_max_tokens = draft_max_tokens;
        }
        if let Some(draft_min_tokens) = overrides.draft_min_tokens {
            process_config.draft_min_tokens = draft_min_tokens;
        }
        if let Some(draft_p_min) = overrides.draft_p_min {
            process_config.draft_p_min = draft_p_min;
        }
        if let Some(extra_args) = overrides.extra_args.as_ref() {
            process_config.extra_args = crate::engine::process::strip_cache_type_args(extra_args);
        }
        process_config.extra_args =
            crate::engine::process::strip_cache_type_args(&process_config.extra_args);

        let mut forced_jinja_for_tool_profile = false;
        if profile_needs_jinja(&effective_profile) && !process_config.use_jinja {
            process_config.use_jinja = true;
            forced_jinja_for_tool_profile = true;
        }

        // Prefer the model's own embedded chat template when it ships one, unless
        // the user explicitly picked a template (custom/repo/named builtin). This
        // routes through resolve_template_selection's "gguf:embedded-jinja" path.
        let has_embedded_template = model
            .gguf_meta
            .as_ref()
            .map(|meta| meta.has_chat_template)
            .unwrap_or(false);
        let template_mode = process_config.template_mode.trim().to_lowercase();
        let explicit_template = template_mode == "custom"
            || template_mode == "repo"
            || process_config
                .custom_template_path
                .as_deref()
                .map(|value| !value.trim().is_empty())
                .unwrap_or(false)
            || process_config
                .template_name
                .as_deref()
                .map(|value| !value.trim().is_empty())
                .unwrap_or(false);
        if has_embedded_template && !explicit_template && !process_config.use_jinja {
            tracing::info!(
                model = %model.filename,
                "GGUF ships an embedded chat template; enabling --jinja to use the model's own template"
            );
            process_config.use_jinja = true;
        }

        let (template_mode, template_source, template_file, template_name, use_jinja) =
            match resolve_template_selection(
                &process_config,
                &model.filename,
                hf_metadata.as_ref(),
                hf_api_key.as_deref(),
            )
            .await
            {
                Ok(selection) => selection,
                Err(error) => {
                    let payload = crate::state::LoadProgress {
                        stage: "error".to_string(),
                        message: error.clone(),
                        progress: 0.0,
                        done: true,
                        error: Some(error.clone()),
                    };
                    {
                        let mut s = state.write().await;
                        s.model_load_state = crate::state::ModelLoadState::Error(error.clone());
                        s.model_load_progress = Some(payload.clone());
                    }
                    emit_load_progress_payload(&app_handle, &payload);
                    return Err(error);
                }
            };

        let config = LaunchConfig {
            model_path: model.path.clone(),
            // Scanned local models must launch from the local GGUF path.
            // HF metadata is still used for templates/model cards, but passing
            // it through here makes llama-server resolve the whole repo again
            // and can accidentally hit sidecar files such as mmproj GGUFs.
            // This also applies to explicit API identity hints: once IB has
            // resolved a registry entry, the local path is the sole runtime
            // source. Passing both identities through `-hf` breaks recent
            // llama.cpp fit/load planning with "exactly one ... must be defined".
            hf_repo: None,
            hf_file: None,
            context_size: ctx,
            gpu_layers: process_config.gpu_layers,
            threads: process_config.threads,
            threads_batch: process_config.threads_batch,
            port: 0, // auto-assign ephemeral port at launch
            backend_preference: base_process_config.backend_preference.clone(),
            batch_size: process_config.batch_size,
            ubatch_size: process_config.ubatch_size,
            flash_attn: process_config.flash_attn,
            use_mmap: process_config.use_mmap,
            use_mlock: process_config.use_mlock,
            cont_batching: process_config.cont_batching,
            parallel_slots: process_config.parallel_slots,
            main_gpu: process_config.main_gpu,
            defrag_thold: process_config.defrag_thold,
            rope_freq_scale: process_config.rope_freq_scale,
            fit_mode: Some(process_config.fit_mode.clone())
                .filter(|value| !value.trim().is_empty()),
            cache_ram_mb: process_config.cache_ram_mb,
            slot_save_path: process_config.slot_save_path.clone(),
            cache_idle_slots: process_config.cache_idle_slots,
            lora_paths: process_config.lora_paths.clone(),
            lora_init_without_apply: process_config.lora_init_without_apply,
            ctxcp: process_config.ctxcp,
            use_jinja,
            reasoning_mode: Some(process_config.reasoning_mode.clone())
                .filter(|value| !value.trim().is_empty()),
            reasoning_effort: process_config.reasoning_effort.clone(),
            reasoning_preserve: process_config.reasoning_preserve,
            template_mode: template_mode.clone(),
            template_source: template_source.clone(),
            template_file: template_file.clone(),
            template_name: template_name.clone(),
            chat_template_kwargs_json: process_config
                .chat_template_kwargs_json
                .clone()
                .filter(|value| !value.trim().is_empty()),
            extra_args: process_config.extra_args.clone(),
            kv_cache_precision: process_config.kv_cache_precision.clone(),
            cache_type_k: process_config.cache_type_k.clone(),
            cache_type_v: process_config.cache_type_v.clone(),
            kv_unified: process_config.kv_unified,
            no_warmup: process_config.no_warmup,
            ctx_shift: process_config.ctx_shift,
            tensor_split: process_config.tensor_split.clone(),
            draft_model_path: process_config.draft_model_path.clone(),
            spec_type: process_config.spec_type.clone(),
            spec_draft_n_max: process_config.spec_draft_n_max,
            draft_max_tokens: process_config.draft_max_tokens,
            draft_min_tokens: process_config.draft_min_tokens,
            draft_p_min: process_config.draft_p_min,
            diffusion_n_predict: process_config.diffusion_n_predict,
            diffusion_kv_cache: process_config.diffusion_kv_cache.clone(),
            diffusion_visual: process_config.diffusion_visual,
            diffusion_extra_args: process_config.diffusion_extra_args.clone(),
            attach_mmproj: overrides.attach_mmproj.unwrap_or(true),
        };

        LlamaProcess::validate_launch_config(&config).map_err(|e| {
            let msg = format!("Invalid launch configuration: {e}");
            let payload = crate::state::LoadProgress {
                stage: "error".to_string(),
                message: msg.clone(),
                progress: 0.0,
                done: true,
                error: Some(msg.clone()),
            };
            emit_load_progress_payload(&app_handle, &payload);
            msg
        })?;

        let preview = {
            let preview_config = config.clone();
            tokio::task::spawn_blocking(move || launch_planner.build_args_preview(&preview_config))
                .await
                .map_err(|e| anyhow::anyhow!("launch preview task failed: {e}"))
                .and_then(|result| result)
        }
        .map_err(|e| {
            let msg = format!("Could not build launch preview: {e}");
            let payload = crate::state::LoadProgress {
                stage: "error".to_string(),
                message: msg.clone(),
                progress: 0.0,
                done: true,
                error: Some(msg.clone()),
            };
            emit_load_progress_payload(&app_handle, &payload);
            msg
        })?;
        if preview.runtime == "diffusion-cli" {
            let msg = format!(
                "DiffusionGemma is configured with llama-diffusion-cli, but that runner does not expose a llama-server HTTP API yet. OpenAI-compatible chat proxying is disabled for this model until llama.cpp adds server support. Runner: {} Args: {}",
                preview.server_path,
                preview.args.join(" ")
            );
            let payload = crate::state::LoadProgress {
                stage: "error".to_string(),
                message: msg.clone(),
                progress: 0.0,
                done: true,
                error: Some(msg.clone()),
            };
            emit_load_progress_payload(&app_handle, &payload);
            return Err(msg);
        }

        let mut s = state.write().await;
        let reuse_existing = if !overrides.force_reload {
            if let (Some(loaded), Some(last_preview)) =
                (s.loaded_model.clone(), s.last_launch_preview.as_ref())
            {
                let model_matches = s
                    .loaded_model_ref
                    .as_ref()
                    .map(|runtime_ref| runtime_ref.matches_local_path(&model.path))
                    .unwrap_or_else(|| names_match(&loaded, &model.filename));
                let loaded_context = s.model_stats.as_ref().map(|stats| stats.context_size);
                let exact_launch_matches = preview_matches_effective_launch(
                    last_preview,
                    &model.filename,
                    ctx,
                    &template_mode,
                    template_source.as_deref(),
                    template_name.as_deref(),
                    template_file.as_deref(),
                    config.chat_template_kwargs_json.as_deref(),
                    config.fit_mode.as_deref(),
                    config.cache_ram_mb,
                    config.ctxcp,
                    config.use_jinja,
                    config.reasoning_mode.as_deref(),
                    config.reasoning_effort.as_deref(),
                    config.reasoning_preserve,
                    &config.kv_cache_precision,
                    &config.cache_type_k,
                    &config.cache_type_v,
                    &config.draft_model_path,
                    &config.spec_type,
                    config.spec_draft_n_max,
                    config.draft_max_tokens,
                    config.draft_min_tokens,
                    config.draft_p_min,
                    config.diffusion_n_predict,
                    &config.diffusion_kv_cache,
                    config.diffusion_visual,
                    &config.diffusion_extra_args,
                    &config.extra_args,
                );
                let lower_or_equal_context_request =
                    ctx.is_some() && loaded_context_satisfies_request(ctx, loaded_context);

                if model_matches && exact_launch_matches {
                    tracing::info!(
                        model = %model.filename,
                        context_size = ?ctx,
                        template_mode = %template_mode,
                        "Model already loaded with matching effective launch config"
                    );
                    Some((loaded, last_preview.clone()))
                } else if !idle_only && model_matches && lower_or_equal_context_request {
                    tracing::info!(
                        model = %model.filename,
                        requested_context_size = ?ctx,
                        loaded_context_size = ?loaded_context,
                        "Model already loaded with equal or larger context; skipping lower-context reload"
                    );
                    Some((loaded, last_preview.clone()))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            tracing::info!(
                model = %model.filename,
                context_size = ?ctx,
                "Force reload requested; skipping existing model reuse"
            );
            None
        };

        let restore_snapshot =
            ModelRestoreSnapshot::from_launch_config(model.filename.clone(), &config);
        if let Some((loaded, preview)) = reuse_existing {
            (
                config,
                loaded,
                s.loading_generation,
                preview,
                restore_snapshot,
                true,
                false,
            )
        } else {
            // If ctx is None (no one specified), use 0 as placeholder; it will be
            // updated from /slots or /props after health check succeeds.
            let provisional_ctx = ctx.unwrap_or(0);
            s.last_context_status = Some(empty_context_status(provisional_ctx));
            s.model_stats = Some(crate::state::ModelStats {
                model: model.filename.clone(),
                context_size: provisional_ctx,
                tokens_per_sec: 0.0,
                memory_mb: 0,
            });

            // Bump generation so older in-flight loads won't overwrite us
            s.loading_generation += 1;
            let gen = s.loading_generation;
            tracing::info!(
                model = %model.filename,
                generation = gen,
                ctx_size = ctx,
                "Phase 1: Resolved model (API/backend)"
            );

            (
                config,
                model.filename.clone(),
                gen,
                preview,
                restore_snapshot,
                false,
                forced_jinja_for_tool_profile,
            )
        }
    }; // write lock released

    if reused_existing {
        mark_model_reused_loaded(
            &state,
            &model_filename,
            launch_preview.clone(),
            restore_snapshot,
        )
        .await;
        gpu_claim.commit();
        return Ok(model_filename);
    }

    if forced_jinja_for_tool_profile {
        tracing::info!(
            model = %model_filename,
            "Model tool-call profile requires llama.cpp Jinja chat-template mode; enabling --jinja for this launch"
        );
    }

    store_launch_preview(&state, launch_preview.clone()).await;

    let size_info = match config.context_size {
        Some(ctx) => format!("{} (ctx: {})", model_filename, ctx),
        None => format!("{} (ctx: model-default)", model_filename),
    };

    // Phase 2: Launch process (brief write lock, then released)
    //
    publish_model_load_progress(
        &state,
        transition.clone(),
        "launching",
        &format!("Launching llama-server for {}...", model_filename),
        0.05,
        false,
        None,
    )
    .await;
    let retry_launch_config = config.clone();
    // Validate, reserve a port and build the final preview off-lock.
    let launch_planner = state.read().await.process.launch_planner();
    let prepared = match tokio::task::spawn_blocking(move || launch_planner.prepare_launch(config))
        .await
        .map_err(|e| anyhow::anyhow!("launch preparation task failed: {e}"))
        .and_then(|result| result)
    {
        Ok(prepared) => prepared,
        Err(e) => {
            let msg = format!("Failed to launch llama-server: {e}");
            emit_load_progress(&app_handle, "error", &msg, 0.0, true, Some(msg.clone()));
            let mut s = state.write().await;
            if !matches!(
                s.process.state(),
                crate::engine::process::ProcessState::Running
            ) {
                clear_runtime_after_backend_exit(&mut s, Some(msg.clone()));
            }
            return Err(msg);
        }
    };
    // Stop the previous runtime with only a brief lock to detach it; the slow
    // part (HTTP /shutdown, grace period, kill, port release) runs unlocked.
    let pending_shutdown = {
        let mut s = state.write().await;
        if s.process.crash_count() > 0 {
            // Relaunching after an unexpected backend exit.
            s.cumulative_metrics.backend_restart_count += 1;
        }
        s.process.begin_shutdown()
    };
    if let Some(pending) = pending_shutdown {
        pending.complete().await;
    }
    {
        let mut s = state.write().await;
        s.process.spawn_prepared(prepared).await.map_err(|e| {
            let msg = format!("Failed to launch llama-server: {e}");
            emit_load_progress(&app_handle, "error", &msg, 0.0, true, Some(msg.clone()));
            if !matches!(
                s.process.state(),
                crate::engine::process::ProcessState::Running
            ) {
                clear_runtime_after_backend_exit(&mut s, Some(msg.clone()));
            }
            msg
        })?;
    } // write lock released

    // Read the actual port assigned by the OS (resolved from 0 during launch).
    let mut backend_port = {
        let s = state.read().await;
        s.process.port()
    };
    tracing::info!(backend_port, "llama-server launched on auto-assigned port");

    emit_load_progress(
        &app_handle,
        "loading",
        &format!("Loading {} into memory...", model_filename),
        0.1,
        false,
        None,
    );
    let (load_timeout_secs, health_poll_ms, load_cancel) = {
        let s = state.read().await;
        (
            s.config.process.model_load_timeout_secs,
            s.config.process.health_poll_interval_ms,
            s.model_load_cancel.clone(),
        )
    };
    tracing::info!(
        port = backend_port,
        timeout_secs = load_timeout_secs,
        "Phase 3: Waiting for llama-server health check..."
    );

    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()
    {
        Ok(client) => client,
        Err(error) => {
            tracing::warn!(%error, "Falling back to default HTTP client for backend health check");
            reqwest::Client::new()
        }
    };
    let mut health_url = format!("http://127.0.0.1:{}/health", backend_port);
    let start = std::time::Instant::now();
    let timeout = std::time::Duration::from_secs(load_timeout_secs);
    let mut attempt = 0u32;
    let mut port_collision_retries = 0u8;

    // Shared handle to the real load-progress fraction parsed from llama-server
    // stderr. Captured once so we don't take the state lock every poll.
    let load_progress_handle = {
        let s = state.read().await;
        s.process.load_progress_handle()
    };

    loop {
        if start.elapsed() > timeout {
            let msg = format!("llama-server did not become healthy within {:?}", timeout);
            tracing::error!("{msg}");
            emit_load_progress(&app_handle, "error", &msg, 0.0, true, Some(msg.clone()));
            stop_runtime_after_failed_load(&state, &msg).await;
            return Err(msg);
        }

        if load_cancel.is_cancelled() {
            let msg = "Model load cancelled by new request".to_string();
            tracing::info!("{msg}");
            stop_runtime_after_failed_load(&state, &msg).await;
            return Err(msg);
        }

        // `poll_exited` is non-blocking; check every iteration so an immediate
        // startup crash is reported within one health-poll interval.
        let process_exited = {
            let mut s = state.write().await;
            s.process.poll_exited() || !s.process.has_child()
        };
        if process_exited {
            // Give the background stderr-reader task a moment to drain — outside the lock.
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            let mut s = state.write().await;
            let stderr = s.process.last_stderr().await;
            let exit_status = s.process.last_exit_status();
            if retry_launch_config.port == 0
                && port_collision_retries < 1
                && stderr_reports_port_collision(&stderr)
            {
                port_collision_retries += 1;
                tracing::warn!(
                    previous_port = backend_port,
                    retry = port_collision_retries,
                    "llama-server port was claimed before bind; retrying once on a fresh port"
                );
                // Prepare the retry (preview, port reservation) off-lock.
                drop(s);
                let planner = state.read().await.process.launch_planner();
                let retry_config = retry_launch_config.clone();
                let prepared =
                    tokio::task::spawn_blocking(move || planner.prepare_launch(retry_config))
                        .await
                        .map_err(|e| anyhow::anyhow!("launch preparation task failed: {e}"))
                        .and_then(|result| result);
                s = state.write().await;
                let relaunch = match prepared {
                    Ok(prepared) => s.process.spawn_prepared(prepared).await,
                    Err(error) => Err(error),
                };
                match relaunch {
                    Ok(()) => {
                        backend_port = s.process.port();
                        health_url = format!("http://127.0.0.1:{backend_port}/health");
                        if let Some(preview) = s.last_launch_preview.as_mut() {
                            preview.port = backend_port;
                        }
                        drop(s);
                        emit_load_progress(
                            &app_handle,
                            "launching",
                            &format!(
                                "Port collision recovered; retrying llama-server on {backend_port}..."
                            ),
                            0.06,
                            false,
                            None,
                        );
                        continue;
                    }
                    Err(error) => {
                        tracing::error!(%error, "Fresh-port llama-server retry failed");
                    }
                }
            }
            let preview = s.last_launch_preview.clone();
            let report_path = write_llama_crash_report(
                "model-load-startup",
                exit_status.as_deref(),
                preview.as_ref(),
                &stderr,
            );
            let last_lines: String = stderr
                .iter()
                .rev()
                .take(80)
                .rev()
                .cloned()
                .collect::<Vec<_>>()
                .join("\n");
            let bf16_selected = preview.as_ref().is_some_and(|preview| {
                preview.cache_type_k.as_deref() == Some("bf16")
                    || preview.cache_type_v.as_deref() == Some("bf16")
            });
            let msg = if bf16_selected && stderr_reports_unsupported_bf16_cache(&stderr) {
                "The selected backend does not support BF16 KV cache. Select FP16, Q8_0, Q4_0 or update the backend.".to_string()
            } else {
                format!(
                    "llama-server crashed on startup. Exit: {}. Crash report: {}\n{}",
                    exit_status.as_deref().unwrap_or("unknown"),
                    report_path
                        .as_ref()
                        .map(|path| path.display().to_string())
                        .unwrap_or_else(|| "not written".to_string()),
                    if last_lines.is_empty() {
                        "No stderr output captured.".to_string()
                    } else {
                        last_lines
                    }
                )
            };
            tracing::error!("{msg}");
            emit_load_progress(&app_handle, "error", &msg, 0.0, true, Some(msg.clone()));
            clear_runtime_after_backend_exit(&mut s, Some(msg.clone()));
            return Err(msg);
        }

        match client.get(&health_url).send().await {
            Ok(resp) => {
                let status_code = resp.status();
                let body = resp.text().await.unwrap_or_default();

                match classify_health_response(status_code.as_u16(), &body) {
                    HealthReadiness::Ready => {
                        tracing::info!("llama-server healthy after {}s", start.elapsed().as_secs());
                        break;
                    }
                    HealthReadiness::Loading => {
                        let elapsed = start.elapsed().as_secs();
                        let estimate = (0.1 + (elapsed as f32 * 0.01)).min(0.9);
                        // Prefer the real fraction parsed from stderr; fall back
                        // to the elapsed-time estimate until something is parsed.
                        let progress = (*load_progress_handle.lock().await)
                            .map(|p| p.max(estimate))
                            .unwrap_or(estimate);
                        emit_load_progress(
                            &app_handle,
                            "loading",
                            &format!("Loading model into GPU memory... ({}s)", elapsed),
                            progress,
                            false,
                            None,
                        );
                    }
                    HealthReadiness::Waiting => {
                        let elapsed = start.elapsed().as_secs();
                        emit_load_progress(
                            &app_handle,
                            "starting",
                            &format!(
                                "Waiting for llama-server (HTTP {})... ({}s)",
                                status_code, elapsed
                            ),
                            0.08,
                            false,
                            None,
                        );
                    }
                }
            }
            Err(_) => {
                let elapsed = start.elapsed().as_secs();
                let progress = (0.02 + (elapsed as f32 * 0.005)).min(0.09);
                emit_load_progress(
                    &app_handle,
                    "starting",
                    &format!("Waiting for llama-server to respond... ({}s)", elapsed),
                    progress,
                    false,
                    None,
                );
            }
        }

        attempt += 1;
        if attempt < 5 || attempt.is_multiple_of(10) {
            tracing::debug!(attempt, "Health check attempt");
        }
        tokio::time::sleep(std::time::Duration::from_millis(health_poll_ms)).await;
    }

    // Phase 4: Mark as loaded (brief write lock)
    {
        let mut s = state.write().await;
        if s.loading_generation != my_generation {
            tracing::warn!(
                model = %model_filename,
                our_gen = my_generation,
                current_gen = s.loading_generation,
                "Stale load — a newer swap is in progress, discarding"
            );
            return Ok(format!("Superseded by newer swap (gen {})", my_generation));
        }
        if let Some(prev) = s.loaded_model.take() {
            if prev != model_filename {
                s.previous_model = Some(prev);
            }
        }
        s.loaded_model = Some(model_filename.clone());
        let scanned = s
            .model_registry
            .find_by_path(std::path::Path::new(&launch_preview.model_path))
            .cloned();
        let mut runtime_ref = crate::models::runtime_ref::RuntimeModelRef::from_launch(
            &model_filename,
            &launch_preview,
        );
        if let Some(model) = scanned.as_ref() {
            runtime_ref = runtime_ref.bind_scanned(model);
        }
        s.loaded_model_ref = Some(runtime_ref);
        s.process.set_state_running();
        if chat_recovery.is_none() {
            // Resize in place: requests still holding permits from the old
            // runtime keep counting until they finish, so the new runtime
            // never sees more concurrent requests than it has slots.
            s.request_scheduler.set_limit(launch_preview.parallel_slots);
        }
        s.last_known_good_config = Some(launch_preview);
        s.last_model_restore = Some(restore_snapshot);
        s.image_queue_blocked_reason = None;
        s.last_startup_duration_ms = Some(start.elapsed().as_millis() as u64);
    }

    crate::context::tracker::reset_slots_warning();

    if let Ok(caps) = crate::engine::reasoning::capabilities(&state).await {
        if let Some(preview) = state.write().await.last_launch_preview.as_mut() {
            preview.reasoning_effort_levels = caps.levels;
        }
    }

    // Phase 4b: Discover actual context size from the running server.
    // When we didn't pass --ctx-size, llama-server picks the model's native
    // window.  Query /slots (or /props) to learn the real n_ctx.
    {
        let llama_client = crate::engine::client::LlamaClient::new(backend_port);
        let actual_ctx = match llama_client.get_slots().await {
            Ok(slots) if !slots.is_empty() => Some(slots[0].n_ctx),
            _ => match llama_client.get_props().await {
                Ok(props) => props
                    .default_generation_settings
                    .and_then(|s| s.n_ctx)
                    .filter(|v| *v > 0),
                Err(_) => None,
            },
        };

        if let Some(real_ctx) = actual_ctx {
            let mut s = state.write().await;
            s.last_context_status = Some(empty_context_status(real_ctx));
            if let Some(stats) = s.model_stats.as_mut() {
                stats.context_size = real_ctx;
            }
            // Sync the real context back into last_launch_preview so that
            // resolve_loaded_model can correctly detect context mismatches on
            // subsequent API requests (e.g. if no --ctx-size was explicitly
            // requested, preview.context_size was None and any explicit-ctx
            // request would always trigger an unnecessary reload).
            if let Some(preview) = s.last_launch_preview.as_mut() {
                preview.context_size = Some(real_ctx);
            }
            if let Some(snapshot) = s.last_model_restore.as_mut() {
                snapshot.context_size = Some(real_ctx);
            }
            tracing::info!(
                real_ctx,
                "Discovered actual context size from running server"
            );
        }
    }

    if !image_restore && chat_recovery.is_none() {
        if let Some(snapshot) = state.read().await.last_model_restore.clone() {
            persist_last_used_snapshot(&snapshot);
        }
    }

    let result = format!("Loaded {size_info}");
    publish_model_load_progress(
        &state,
        transition.clone(),
        "ready",
        &result,
        1.0,
        true,
        None,
    )
    .await;
    tracing::info!("{result}");
    gpu_claim.commit();
    Ok(result)
}

#[tauri::command]
pub async fn get_hf_sidecar_cache_status(
    state: tauri::State<'_, SharedState>,
) -> Result<Vec<crate::models::sidecars::HfSidecarCacheStatus>, String> {
    let targets = {
        let s = state.read().await;
        s.model_registry
            .list()
            .iter()
            .map(|model| crate::models::sidecars::SidecarTarget {
                filename: model.filename.clone(),
                repo_id: model
                    .hf_metadata
                    .as_ref()
                    .and_then(|metadata| metadata.repo_id.clone()),
                preferred_template_path: model
                    .hf_metadata
                    .as_ref()
                    .and_then(|metadata| metadata.template_path.clone()),
            })
            .collect::<Vec<_>>()
    };
    crate::models::sidecars::get_cache_status(targets)
}

async fn selected_sidecar_targets(
    state: tauri::State<'_, SharedState>,
    model_names: Option<Vec<String>>,
) -> (Vec<crate::models::sidecars::SidecarTarget>, Option<String>) {
    {
        let s = state.read().await;
        let requested = model_names.unwrap_or_default();
        let requested_lower = requested
            .iter()
            .map(|value| value.to_ascii_lowercase())
            .collect::<std::collections::HashSet<_>>();
        let models = s
            .model_registry
            .list()
            .iter()
            .filter(|model| {
                requested_lower.is_empty()
                    || requested_lower.contains(&model.filename.to_ascii_lowercase())
            })
            .map(|model| crate::models::sidecars::SidecarTarget {
                filename: model.filename.clone(),
                repo_id: model
                    .hf_metadata
                    .as_ref()
                    .and_then(|metadata| metadata.repo_id.clone()),
                preferred_template_path: model
                    .hf_metadata
                    .as_ref()
                    .and_then(|metadata| metadata.template_path.clone()),
            })
            .collect::<Vec<_>>();
        (models, s.config.hub.hf_api_key.clone())
    }
}

#[tauri::command]
pub async fn check_hf_sidecar_updates(
    state: tauri::State<'_, SharedState>,
    model_names: Option<Vec<String>>,
) -> Result<crate::models::sidecars::HfSidecarSyncSummary, String> {
    let (targets, hf_api_key) = selected_sidecar_targets(state, model_names).await;
    crate::models::sidecars::update_targets(targets, hf_api_key, false).await
}

#[tauri::command]
pub async fn sync_hf_sidecar_cache(
    state: tauri::State<'_, SharedState>,
    model_names: Option<Vec<String>>,
) -> Result<crate::models::sidecars::HfSidecarSyncSummary, String> {
    let (targets, hf_api_key) = selected_sidecar_targets(state, model_names).await;
    crate::models::sidecars::update_targets(targets, hf_api_key, true).await
}

#[tauri::command]
pub async fn rollback_hf_sidecar_cache(
    state: tauri::State<'_, SharedState>,
    model_name: String,
) -> Result<crate::models::sidecars::HfSidecarRollbackSummary, String> {
    let target = {
        let s = state.read().await;
        let model = s
            .model_registry
            .list()
            .iter()
            .find(|model| model.filename.eq_ignore_ascii_case(model_name.trim()))
            .ok_or_else(|| format!("Model not found: {model_name}"))?;
        crate::models::sidecars::SidecarTarget {
            filename: model.filename.clone(),
            repo_id: model
                .hf_metadata
                .as_ref()
                .and_then(|metadata| metadata.repo_id.clone()),
            preferred_template_path: model
                .hf_metadata
                .as_ref()
                .and_then(|metadata| metadata.template_path.clone()),
        }
    };
    crate::models::sidecars::rollback_target(target)
}

pub async fn backend_load_model(
    state: SharedState,
    model_name: String,
    context_size: Option<u32>,
) -> Result<String, String> {
    backend_load_model_with_overrides(
        state,
        model_name,
        context_size,
        RuntimeLoadOverrides::default(),
    )
    .await
}
// Tauri commands for model management.

use crate::config::ProcessConfig;
use crate::engine::download;
use crate::engine::process::{LaunchConfig, LaunchPreview, LlamaProcess};
use crate::models::overrides::{
    effective_override, model_launch_preferences, HfModelMetadata, ModelLaunchPreferences,
};
use crate::models::scanner;
use crate::state::{
    EffectiveProfileInfo, GenerationRequest, LoadProgress, RuntimePerformanceMetrics, SharedState,
};
fn command_no_window(program: &str) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    cmd
}

#[tauri::command]
pub async fn list_models(state: tauri::State<'_, SharedState>) -> Result<Vec<ModelInfo>, String> {
    if let Some(models) = list_active_external_provider_models(state.inner().clone()).await {
        return Ok(models);
    }

    let s = state.read().await;
    let loaded_model = s.loaded_model.clone();
    let loaded_context = s.model_stats.as_ref().map(|stats| stats.context_size);
    let last_launch_preview = s.last_launch_preview.clone();
    Ok(s.model_registry
        .list()
        .iter()
        .map(|m| {
            use crate::models::profiles::{ThinkTagStyle, ToolCallFormat};
            let supports_tools = !matches!(m.profile.tool_call_format, ToolCallFormat::NativeApi)
                || m.profile.supports_parallel_tools;
            let supports_reasoning = !matches!(m.profile.think_tag_style, ThinkTagStyle::None);
            let is_loaded = loaded_model
                .as_deref()
                .map(|loaded| names_match(loaded, &m.filename))
                .unwrap_or(false);
            let active_mmproj_path = is_loaded
                .then(|| {
                    last_launch_preview
                        .as_ref()
                        .and_then(|preview| preview.mmproj_path.clone())
                })
                .flatten();
            let mmproj_candidate_path = active_mmproj_path.or_else(|| {
                m.mmproj_candidate
                    .as_ref()
                    .map(|path| path.to_string_lossy().to_string())
            });
            let mmproj_available = mmproj_candidate_path.is_some();
            let mtp_companion_candidate_path = m
                .mtp_companion_candidate
                .as_ref()
                .map(|path| path.to_string_lossy().to_string());
            let mtp_companion_available = mtp_companion_candidate_path.is_some();
            let vision_runtime_ready = is_loaded
                && last_launch_preview
                    .as_ref()
                    .and_then(|preview| preview.mmproj_path.as_ref())
                    .is_some();
            let managed_template = m.template_candidate.as_ref();
            let hf_hints = m.hf_profile_hints.as_ref();
            ModelInfo {
                filename: m.filename.clone(),
                path: m.path.to_string_lossy().to_string(),
                size_gb: m.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                family: m.profile.family.to_string(),
                supports_tools,
                supports_reasoning,
                supports_mtp: m.supports_mtp,
                mtp_companion_available,
                mtp_companion_candidate_path,
                supports_vision: m.profile.supports_vision,
                supports_parallel_tools: m.profile.supports_parallel_tools,
                context_window: if is_loaded {
                    loaded_context
                } else {
                    m.profile.default_context_window
                },
                // GGUF context_length is the ground-truth training context;
                // fall back to the profile hardcode when parsing failed.
                max_context_window: m
                    .gguf_meta
                    .as_ref()
                    .and_then(|g| g.context_length)
                    .or_else(|| hf_hints.and_then(|hints| hints.context_length))
                    .or(m.profile.max_context_window),
                max_output_tokens: m.profile.default_max_output_tokens,
                default_temperature: m.profile.default_temperature,
                default_top_p: m.profile.default_top_p,
                default_top_k: m.profile.default_top_k,
                default_min_p: m.profile.default_min_p,
                default_presence_penalty: m.profile.default_presence_penalty,
                quant: extract_quant(&m.filename),
                tool_call_format: format!("{:?}", m.profile.tool_call_format),
                think_tag_style: format!("{:?}", m.profile.think_tag_style),
                hf_repo: m
                    .hf_metadata
                    .as_ref()
                    .and_then(|metadata| metadata.repo_id.clone()),
                hf_file: m
                    .hf_metadata
                    .as_ref()
                    .and_then(|metadata| metadata.file.clone()),
                hf_source_repo: hf_hints.and_then(|hints| hints.source_repo_id.clone()),
                hf_active_revision: hf_hints.and_then(|hints| hints.active_revision.clone()),
                hf_model_type: hf_hints.and_then(|hints| hints.model_type.clone()),
                hf_architectures: hf_hints
                    .map(|hints| hints.architectures.clone())
                    .unwrap_or_default(),
                hf_base_model: hf_hints.and_then(|hints| hints.base_model.clone()),
                hf_context_window: hf_hints.and_then(|hints| hints.context_length),
                hf_transformers_version: hf_hints
                    .and_then(|hints| hints.transformers_version.clone()),
                hf_generation_temperature: hf_hints.and_then(|hints| hints.generation_temperature),
                hf_generation_top_p: hf_hints.and_then(|hints| hints.generation_top_p),
                hf_generation_top_k: hf_hints.and_then(|hints| hints.generation_top_k),
                hf_generation_repetition_penalty: hf_hints
                    .and_then(|hints| hints.generation_repetition_penalty),
                hf_generation_do_sample: hf_hints.and_then(|hints| hints.generation_do_sample),
                template_mode: if is_loaded {
                    last_launch_preview
                        .as_ref()
                        .map(|preview| preview.template_mode.clone())
                } else if managed_template.is_some() {
                    Some("repo".to_string())
                } else if m
                    .gguf_meta
                    .as_ref()
                    .map(|metadata| metadata.has_chat_template)
                    .unwrap_or(false)
                {
                    Some("builtin".to_string())
                } else {
                    None
                },
                template_source: if is_loaded {
                    last_launch_preview
                        .as_ref()
                        .and_then(|preview| preview.template_source.clone())
                } else if let Some(candidate) = managed_template {
                    Some(format!("hf:{}/{}", candidate.source_repo, candidate.source))
                } else if m
                    .gguf_meta
                    .as_ref()
                    .map(|metadata| metadata.has_chat_template)
                    .unwrap_or(false)
                {
                    Some("gguf:embedded-jinja".to_string())
                } else {
                    None
                },
                vision_runtime_ready,
                mmproj_available,
                mmproj_candidate_path,
                vision_status: if !m.profile.supports_vision {
                    "Not capable".to_string()
                } else if vision_runtime_ready {
                    "Vision Ready".to_string()
                } else if is_loaded {
                    "mmproj Missing".to_string()
                } else if mmproj_available {
                    "Vision Ready to load".to_string()
                } else {
                    "mmproj Missing".to_string()
                },
                provider_type: "managed_llamacpp".to_string(),
                provider_name: "Managed llama.cpp".to_string(),
                provider_base_url: None,
                provider_managed: true,
                n_layers: m.gguf_meta.as_ref().and_then(|g| g.n_layers),
                n_kv_heads: m.gguf_meta.as_ref().and_then(|g| g.n_kv_heads),
                head_dim: m.gguf_meta.as_ref().and_then(|g| g.head_dim()),
                gguf_architecture: m.gguf_meta.as_ref().and_then(|g| g.architecture.clone()),
                has_chat_template: m
                    .gguf_meta
                    .as_ref()
                    .map(|g| g.has_chat_template)
                    .unwrap_or(false),
            }
        })
        .collect())
}

#[tauri::command]
pub async fn get_model_launch_preferences(
    state: tauri::State<'_, SharedState>,
    model_name: String,
) -> Result<ModelLaunchPreferences, String> {
    let canonical = {
        let s = state.read().await;
        s.model_registry
            .find_by_name(&model_name)
            .map(|model| model.filename.clone())
            .unwrap_or(model_name)
    };
    Ok(model_launch_preferences(&canonical))
}

#[tauri::command]
pub async fn set_model_remembered_launch_config(
    state: tauri::State<'_, SharedState>,
    model_name: String,
    config: Option<serde_json::Value>,
) -> Result<(), String> {
    let canonical = {
        let s = state.read().await;
        s.model_registry
            .find_by_name(&model_name)
            .map(|model| model.filename.clone())
            .unwrap_or(model_name)
    };
    crate::models::overrides::set_remembered_launch_config(&canonical, config)
}

#[tauri::command]
pub async fn set_model_saved_launch_configs(
    state: tauri::State<'_, SharedState>,
    model_name: String,
    configs: Vec<serde_json::Value>,
) -> Result<(), String> {
    let canonical = {
        let s = state.read().await;
        s.model_registry
            .find_by_name(&model_name)
            .map(|model| model.filename.clone())
            .unwrap_or(model_name)
    };
    crate::models::overrides::set_saved_launch_configs(&canonical, configs)
}

#[tauri::command]
pub async fn save_named_model_launch_config(
    state: tauri::State<'_, SharedState>,
    model_name: String,
    config: serde_json::Value,
) -> Result<(), String> {
    let canonical = {
        let s = state.read().await;
        s.model_registry
            .find_by_name(&model_name)
            .map(|model| model.filename.clone())
            .ok_or_else(|| "This benchmark model is not installed.".to_string())?
    };
    crate::models::overrides::save_named_launch_config(&canonical, config)
}

#[derive(serde::Deserialize)]
struct ProviderModelsResponse {
    #[serde(default)]
    data: Vec<ProviderModelObject>,
}

#[derive(serde::Deserialize)]
struct ProviderModelObject {
    id: String,
    #[serde(default)]
    max_context_length: Option<u32>,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    context_window: Option<u32>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
}

async fn list_active_external_provider_models(state: SharedState) -> Option<Vec<ModelInfo>> {
    let provider = crate::api::upstream::active_openai_provider(&state).await?;
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .ok()?;
    let mut request = client.get(format!(
        "{}/models",
        provider.base_url.trim_end_matches('/')
    ));
    if let Some(api_key) = provider
        .api_key
        .clone()
        .filter(|value| !value.trim().is_empty())
    {
        request = request.bearer_auth(api_key);
    }
    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return Some(Vec::new());
    }
    let upstream: ProviderModelsResponse = response.json().await.ok()?;
    Some(
        upstream
            .data
            .into_iter()
            .map(|model| {
                let context = model
                    .max_context_length
                    .or(model.context_length)
                    .or(model.context_window);
                ModelInfo {
                    filename: model.id,
                    path: provider.base_url.clone(),
                    size_gb: 0.0,
                    family: provider.name.clone(),
                    supports_tools: false,
                    supports_reasoning: false,
                    supports_mtp: false,
                    mtp_companion_available: false,
                    mtp_companion_candidate_path: None,
                    supports_vision: false,
                    supports_parallel_tools: false,
                    context_window: context,
                    max_context_window: context,
                    max_output_tokens: model.max_output_tokens,
                    default_temperature: None,
                    default_top_p: None,
                    default_top_k: None,
                    default_min_p: None,
                    default_presence_penalty: None,
                    quant: None,
                    tool_call_format: "ProviderNative".to_string(),
                    think_tag_style: "None".to_string(),
                    hf_repo: None,
                    hf_file: None,
                    hf_source_repo: None,
                    hf_active_revision: None,
                    hf_model_type: None,
                    hf_architectures: Vec::new(),
                    hf_base_model: None,
                    hf_context_window: None,
                    hf_transformers_version: None,
                    hf_generation_temperature: None,
                    hf_generation_top_p: None,
                    hf_generation_top_k: None,
                    hf_generation_repetition_penalty: None,
                    hf_generation_do_sample: None,
                    template_mode: None,
                    template_source: Some(provider.name.clone()),
                    vision_runtime_ready: false,
                    mmproj_available: false,
                    mmproj_candidate_path: None,
                    vision_status: "Provider managed".to_string(),
                    provider_type: provider.provider_type.clone(),
                    provider_name: provider.name.clone(),
                    provider_base_url: Some(provider.base_url.clone()),
                    provider_managed: false,
                    n_layers: None,
                    n_kv_heads: None,
                    head_dim: None,
                    gguf_architecture: None,
                    has_chat_template: false,
                }
            })
            .collect(),
    )
}

#[tauri::command]
pub async fn scan_models(state: tauri::State<'_, SharedState>) -> Result<usize, String> {
    let scan_dirs = {
        let s = state.read().await;
        s.config.models.scan_dirs.clone()
    };
    let models = tokio::task::spawn_blocking(move || scanner::scan_all(&scan_dirs))
        .await
        .map_err(|error| format!("Model scan task failed: {error}"))?;
    let count = models.len();
    state.write().await.model_registry.update(models);
    Ok(count)
}

#[tauri::command]
pub async fn load_model(
    _app: tauri::AppHandle,
    state: tauri::State<'_, SharedState>,
    model_name: String,
    options: Option<RuntimeLoadRequest>,
) -> Result<String, String> {
    let options = options.unwrap_or_default();
    backend_load_model_with_overrides(
        state.inner().clone(),
        model_name,
        options.normalized_context_size(),
        options.into_overrides(),
    )
    .await
}

#[tauri::command]
pub async fn set_active_model_reasoning(
    state: tauri::State<'_, SharedState>,
    reasoning_mode: String,
) -> Result<String, String> {
    let snapshot = {
        let s = state.read().await;
        let loaded_model = s
            .loaded_model
            .as_deref()
            .ok_or_else(|| "Load a reasoning-capable model first.".to_string())?;
        let scheduler = s.request_scheduler.snapshot();
        if s.inference_in_flight() || scheduler.active > 0 || scheduler.queued > 0 {
            return Err("Stop the active generation before changing reasoning mode.".to_string());
        }
        let snapshot = s.last_model_restore.clone().ok_or_else(|| {
            "The active model has no restorable launch configuration.".to_string()
        })?;
        if !names_match(loaded_model, &snapshot.model_name) {
            return Err(
                "The active model launch snapshot is stale; reload it from Models first."
                    .to_string(),
            );
        }
        let supports_reasoning = s
            .model_registry
            .find_by_name(&snapshot.model_name)
            .map(|model| {
                !matches!(
                    model.profile.think_tag_style,
                    crate::models::profiles::ThinkTagStyle::None
                )
            })
            .unwrap_or(false);
        if !supports_reasoning {
            return Err("The active model does not expose reasoning mode.".to_string());
        }
        snapshot
    };
    let snapshot = snapshot_with_reasoning_mode(snapshot, &reasoning_mode)?;
    backend_load_model_with_overrides_internal(
        state.inner().clone(),
        snapshot.model_name,
        snapshot.context_size,
        snapshot.overrides,
        false,
        true,
        None,
    )
    .await
}

pub async fn backend_unload_model(state: SharedState) -> Result<String, String> {
    unload_runtime(state, false, None).await
}

pub(crate) async fn unload_idle_model(
    state: SharedState,
    expected: Option<&str>,
) -> Result<String, String> {
    unload_runtime(state, true, expected).await
}

async fn unload_runtime(
    state: SharedState,
    idle_only: bool,
    expected: Option<&str>,
) -> Result<String, String> {
    // Serialize with load mutex to prevent race with concurrent loads.
    let load_mutex = {
        let s = state.read().await;
        s.model_load_mutex.clone()
    };
    let _load_guard = load_mutex.lock().await;

    // Only manual unload can stop unrelated work.
    let _reservation = {
        let mut s = state.write().await;
        let reservation = if idle_only {
            if let Some(target) = expected {
                let matches = s.loaded_model.as_deref() == Some(target)
                    || s.loaded_model_ref.as_ref().is_some_and(|r| {
                        r.instance_id == target
                            || r.matches_local_path(std::path::Path::new(target))
                    });
                if s.loaded_model.is_some() && !matches {
                    return Err("The requested model is no longer loaded.".into());
                }
            }
            if !s.generation_cancels.is_empty() {
                return Err("Another generation is active. Retry unload when idle.".into());
            }
            Some(
                s.request_scheduler
                    .try_reserve_idle()
                    .ok_or("A request is active or queued. Retry unload when idle.")?,
            )
        } else {
            None
        };
        if !s.generation_cancels.is_empty() {
            let count = s.generation_cancels.len();
            for cancel in s.generation_cancels.values() {
                cancel.cancel();
            }
            s.generation_cancel.cancel();
            s.cumulative_metrics.total_cancellations += count as u64;
            tracing::info!(count, "Cancelled active inference for model unload");
        }
        s.cumulative_metrics.total_model_unloads += 1;
        reservation
    };

    let unloaded_model = {
        let s = state.read().await;
        s.loaded_model.clone()
    };

    if unloaded_model.is_none() {
        let mut s = state.write().await;
        clear_runtime_after_backend_exit(&mut s, None);
        s.model_load_progress = None;
        s.last_context_status = Some(crate::context::tracker::ContextStatus::empty());
        return Ok("No model was loaded.".to_string());
    }

    publish_model_load_progress(
        &state,
        crate::state::ModelLoadState::Unloading,
        "unloading",
        "Unloading model...",
        0.0,
        false,
        None,
    )
    .await;

    // Take the live process resources while holding the write lock, then release the lock
    // before doing the slow async shutdown (HTTP + kill + port wait = up to ~5s).
    // This prevents the write lock from blocking frontend reads during teardown (IB-020).
    let pending = {
        let mut s = state.write().await;
        if !idle_only {
            for cancel in s.generation_cancels.values() {
                cancel.cancel();
            }
            s.generation_cancels.clear();
            s.generation_sessions.clear();
            s.generation_cancel.cancel();
            s.active_generation = None;
        }
        s.process.begin_shutdown()
        // lock released here
    };

    if let Some(shutdown) = pending {
        publish_model_load_progress(
            &state,
            crate::state::ModelLoadState::Unloading,
            "unloading",
            "Stopping llama-server and releasing the model...",
            0.35,
            false,
            None,
        )
        .await;
        shutdown.complete().await;
        publish_model_load_progress(
            &state,
            crate::state::ModelLoadState::Unloading,
            "unloading",
            "llama-server stopped; finalizing runtime state...",
            0.85,
            false,
            None,
        )
        .await;
    } else {
        tracing::info!(
            model = ?unloaded_model,
            "Model unload found no live child process; treating it as a clean stop"
        );
    }

    {
        let mut s = state.write().await;
        s.process.mark_idle_if_no_child();
        clear_runtime_after_backend_exit(&mut s, None);
        s.model_load_progress = None;
    }

    crate::context::tracker::reset_slots_warning();

    let result = format!(
        "Unloaded {}",
        unloaded_model.unwrap_or_else(|| "model".to_string())
    );
    publish_model_load_progress(
        &state,
        crate::state::ModelLoadState::Unloading,
        "ready",
        &result,
        1.0,
        true,
        None,
    )
    .await;
    Ok(result)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct UniversalStopResult {
    pub generations_cancelled: usize,
    pub image_jobs_cancelled: usize,
    pub model_load_cancelled: bool,
    pub runtime_was_active: bool,
    pub message: String,
}

pub async fn backend_universal_stop(state: SharedState) -> Result<UniversalStopResult, String> {
    // Signal long-running work before waiting on either lifecycle mutex. This
    // keeps the emergency stop responsive even when a model load or image swap
    // currently owns the GPU transition lane.
    let (model_load_cancelled, image_mutex) = {
        let app_state = state.read().await;
        let model_load_cancelled = matches!(
            app_state.model_load_state,
            crate::state::ModelLoadState::Loading | crate::state::ModelLoadState::Swapping
        );
        if model_load_cancelled {
            app_state.model_load_cancel.cancel();
        }
        (
            model_load_cancelled,
            app_state.image_generation_mutex.clone(),
        )
    };

    let generations_cancelled = crate::state::cancel_all_generations(&state).await;
    let image_jobs_cancelled = crate::commands::image::cancel_all_image_jobs(&state).await;

    // An image job restores the previous chat model as part of its cleanup.
    // Wait for that contract to complete, then unload once more so a cancelled
    // image swap cannot resurrect the model after the universal stop returns.
    if image_jobs_cancelled > 0 {
        let _image_guard = image_mutex.lock().await;
    }

    crate::engine::knowledge::shutdown(&state).await;
    let runtime_was_active = {
        let app_state = state.read().await;
        app_state.loaded_model.is_some()
            || app_state.process.has_child()
            || !matches!(
                app_state.model_load_state,
                crate::state::ModelLoadState::Idle
            )
    };
    backend_unload_model(state).await?;

    let mut stopped = Vec::new();
    if generations_cancelled > 0 {
        stopped.push(format!(
            "{generations_cancelled} generation{}",
            if generations_cancelled == 1 { "" } else { "s" }
        ));
    }
    if image_jobs_cancelled > 0 {
        stopped.push(format!(
            "{image_jobs_cancelled} image job{}",
            if image_jobs_cancelled == 1 { "" } else { "s" }
        ));
    }
    if model_load_cancelled {
        stopped.push("the active model load".to_string());
    }
    if runtime_was_active {
        stopped.push("all model runtimes".to_string());
    }
    let message = if stopped.is_empty() {
        "Everything was already stopped. The API remains running.".to_string()
    } else {
        format!("Stopped {}. The API remains running.", stopped.join(", "))
    };

    Ok(UniversalStopResult {
        generations_cancelled,
        image_jobs_cancelled,
        model_load_cancelled,
        runtime_was_active,
        message,
    })
}

pub async fn stop_model_for_binary_update(state: SharedState) -> Result<Option<String>, String> {
    let loaded_model = {
        let s = state.read().await;
        s.loaded_model.clone()
    };

    let pending = {
        let mut s = state.write().await;
        if !s.generation_cancels.is_empty() {
            let count = s.generation_cancels.len();
            for cancel in s.generation_cancels.values() {
                cancel.cancel();
            }
            s.generation_cancel.cancel();
            s.cumulative_metrics.total_cancellations += count as u64;
            tracing::info!(
                count,
                "Cancelled active inference before llama-server update"
            );
        }
        for cancel in s.generation_cancels.values() {
            cancel.cancel();
        }
        s.generation_cancels.clear();
        s.generation_sessions.clear();
        s.generation_cancel.cancel();
        s.active_generation = None;
        s.process.begin_shutdown()
        // lock released here
    };

    if let Some(shutdown) = pending {
        shutdown.complete().await;
    }

    {
        let mut s = state.write().await;
        s.process.mark_idle_if_no_child();
        clear_runtime_after_backend_exit(&mut s, None);
    }

    if let Some(model) = &loaded_model {
        tracing::info!(model = %model, "Stopped loaded model before llama-server binary update");
    }

    Ok(loaded_model)
}

#[tauri::command]
pub async fn unload_model(state: tauri::State<'_, SharedState>) -> Result<String, String> {
    backend_unload_model(state.inner().clone()).await
}

#[tauri::command]
pub async fn universal_stop(
    state: tauri::State<'_, SharedState>,
) -> Result<UniversalStopResult, String> {
    backend_universal_stop(state.inner().clone()).await
}

#[tauri::command]
pub async fn get_process_status(
    state: tauri::State<'_, SharedState>,
) -> Result<ProcessStatusInfo, String> {
    collect_process_status(state.inner().clone()).await
}

/// Watch for unexpected llama-server exits and update state promptly instead
/// of waiting for the next status poll or a failed request. Exits during a
/// model load are left to the load path (it owns startup crash reporting and
/// the port-collision retry). No automatic relaunch is performed.
pub async fn install_crash_watchdog(state: SharedState) {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<u64>();
    let model_load_mutex = {
        let mut s = state.write().await;
        s.process.set_exit_notifier(tx);
        s.model_load_mutex.clone()
    };
    tokio::spawn(async move {
        while let Some(launch_id) = rx.recv().await {
            // stderr EOF usually precedes process exit by a few milliseconds.
            for delay_ms in [50u64, 250, 1000, 3000] {
                tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                let load_guard = model_load_mutex.lock().await;
                let mut s = state.write().await;
                if s.process.launch_id() != launch_id
                    || !matches!(
                        s.process.state(),
                        crate::engine::process::ProcessState::Running
                    )
                {
                    break;
                }
                if !s.process.poll_exited() {
                    continue;
                }
                let exit_status = s.process.last_exit_status();
                let msg = format!(
                    "llama-server exited unexpectedly (exit: {}).",
                    exit_status.as_deref().unwrap_or("unknown")
                );
                tracing::error!("{msg}");
                // poll_exited already emitted `process-state-changed` (Error).
                clear_runtime_after_backend_exit(&mut s, Some(msg));
                let stderr = s.process.last_stderr().await;
                let preview = s.last_launch_preview.clone();
                drop(s);
                drop(load_guard);
                let _ = tokio::task::spawn_blocking(move || {
                    write_llama_crash_report(
                        "runtime-exit",
                        exit_status.as_deref(),
                        preview.as_ref(),
                        &stderr,
                    )
                })
                .await;
                break;
            }
        }
    });
}

async fn reconcile_runtime_from_status(s: &mut crate::state::AppState) {
    // The lifecycle owner may have detached a still-running child while it
    // stops off-lock. Only that owner can clean up during the transition.
    // A status poll must keep returning immediately while it runs.
    let model_load_mutex = s.model_load_mutex.clone();
    let Ok(_load_guard) = model_load_mutex.try_lock() else {
        return;
    };
    if s.process.check_crashed().await {
        clear_runtime_after_backend_exit(s, Some("llama-server exited unexpectedly.".to_string()));
    } else if s.process.mark_idle_if_no_child() {
        clear_runtime_after_backend_exit(s, None);
    }
}

pub async fn collect_process_status(state: SharedState) -> Result<ProcessStatusInfo, String> {
    {
        let mut s = state.write().await;
        reconcile_runtime_from_status(&mut s).await;
        let reconciled = crate::state::reconcile_orphaned_generation_state(&mut s);
        if !reconciled.is_empty() {
            tracing::warn!(
                count = reconciled.len(),
                "Reconciled orphaned generation state before reporting runtime status"
            );
        }
    }

    // Extract everything we need from the lock, then drop it before any I/O
    let (
        process_state,
        is_running,
        _port,
        loaded_model,
        loaded_model_ref,
        previous_model,
        crash_count,
        configured_server_path,
        detected_arc,
        api_state,
        api_error,
        api_url,
        api_port,
        configured_api_port,
        last_launch_preview,
        startup_duration_ms,
        parallel_slots,
        scheduler_snapshot,
        model_load_state,
        model_load_progress,
        active_generation,
        last_generation_metrics,
        live_stream,
        live_streams,
    ) = {
        let s = state.read().await;
        let live_streams = s.live_streams.clone();
        let current_live_stream = live_streams
            .iter()
            .rev()
            .find(|stream| matches!(stream.status.as_str(), "running" | "streaming"))
            .cloned()
            .or_else(|| s.live_stream.clone());
        let active_generation = s.active_generation.clone().or_else(|| {
            current_live_stream
                .as_ref()
                .filter(|stream| matches!(stream.status.as_str(), "running" | "streaming"))
                .map(|stream| crate::state::GenerationRequest {
                    id: stream.request_id.clone(),
                    source: stream.source.clone(),
                    session_id: None,
                    model: stream.model.clone(),
                    started_at: stream.started_at.clone(),
                    status: stream.status.clone(),
                })
        });
        let process_state = s.process.state();
        let is_running = process_state != crate::engine::process::ProcessState::Idle;
        let (api_host, api_port) = effective_api_endpoint(
            &s.config.server.host,
            s.config.server.port,
            s.api_server_host.as_deref(),
            s.api_server_port,
        );
        (
            process_state,
            is_running,
            s.process.port(),
            s.loaded_model.clone(),
            s.loaded_model_ref.clone(),
            s.previous_model.clone(),
            s.process.crash_count(),
            s.config.process.llama_server_path.clone(),
            s.process.detected_backend(),
            format!("{:?}", s.api_server_state),
            s.api_server_error.clone(),
            crate::api::server::reachable_api_url(api_host, api_port),
            api_port,
            s.config.server.port,
            s.last_launch_preview.clone(),
            s.last_startup_duration_ms,
            Some(s.config.process.parallel_slots),
            s.request_scheduler.snapshot(),
            s.model_load_state.clone(),
            s.model_load_progress.clone(),
            active_generation,
            s.last_generation_metrics.clone(),
            current_live_stream,
            live_streams,
        )
    }; // read lock released before any async I/O

    let server_path = last_launch_preview
        .as_ref()
        .and_then(|preview| {
            (!preview.server_path.trim().is_empty())
                .then(|| std::path::PathBuf::from(preview.server_path.trim()))
        })
        .or_else(|| {
            let explicit = configured_server_path.trim();
            (!explicit.is_empty()).then(|| std::path::PathBuf::from(explicit))
        })
        .or_else(|| {
            let managed =
                crate::engine::process::LlamaProcess::managed_binary_dir().join("llama-server.exe");
            managed.exists().then_some(managed)
        });

    let effective_loaded_model = if loaded_model.is_some() {
        loaded_model.clone()
    } else if is_running {
        last_launch_preview.as_ref().and_then(|preview| {
            std::path::Path::new(&preview.model_path)
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
        })
    } else {
        None
    };

    let state_str = format!("{process_state:?}");
    let mut effective_model_load_state = model_load_state.clone();
    let mut effective_model_load_progress = model_load_progress.clone();

    if matches!(process_state, crate::engine::process::ProcessState::Running)
        && effective_loaded_model.is_some()
    {
        effective_model_load_state = crate::state::ModelLoadState::Loaded;
        effective_model_load_progress = None;
    }

    let model_load_state_label = model_load_state_label(&effective_model_load_state);

    let transition_active = matches!(
        process_state,
        crate::engine::process::ProcessState::Starting
            | crate::engine::process::ProcessState::Stopping
    ) || matches!(
        effective_model_load_state,
        crate::state::ModelLoadState::Loading
            | crate::state::ModelLoadState::Swapping
            | crate::state::ModelLoadState::Unloading
    ) || effective_model_load_progress
        .as_ref()
        .map(|progress| !progress.done)
        .unwrap_or(false);

    let api_reachable = probe_public_api(&api_url).await;

    if api_reachable && (api_state != "Running" || api_error.is_some()) {
        let mut s = state.write().await;
        s.api_server_state = crate::state::ApiServerState::Running;
        s.api_server_error = None;
    }

    // Get backend from live detection (parsed from server stderr on startup)
    let backend = if is_running {
        let guard = detected_arc.lock().await;
        Some(
            guard
                .clone()
                .unwrap_or_else(|| detect_backend_from_path(server_path.as_deref())),
        )
    } else {
        None
    };

    // Try managed binary version file first, then query live server /props
    let server_version = tokio::task::spawn_blocking(download::current_version)
        .await
        .ok()
        .flatten();

    let api_port_owner = if (!api_reachable && !transition_active)
        || (api_reachable && api_port != configured_api_port)
    {
        tokio::task::spawn_blocking(move || detect_api_port_owner(configured_api_port))
            .await
            .ok()
            .flatten()
    } else {
        None
    };
    let api_owned_by_self = api_port_owner
        .as_ref()
        .map(|owner| owner.kind == "self")
        .unwrap_or(false);

    let effective_api_state = if api_reachable {
        "Running".to_string()
    } else if transition_active || api_owned_by_self {
        "Starting".to_string()
    } else if api_state == "Running" {
        "Error".to_string()
    } else {
        api_state.clone()
    };

    let effective_api_error = if api_reachable {
        if api_port != configured_api_port {
            Some(format!(
                "The API is running on fallback endpoint {api_url} because configured port {configured_api_port} is unavailable."
            ))
        } else {
            None
        }
    } else if transition_active || api_owned_by_self {
        None
    } else if effective_api_state == "Error" {
        if let Some(owner) = api_port_owner.as_ref() {
            if owner.kind == "self" {
                None
            } else {
                api_error.clone().or_else(|| {
                    Some(format!(
                        "The public API is not currently reachable on {api_url}. Another process appears to be holding port {api_port}."
                    ))
                })
            }
        } else {
            Some(format!(
                "The public API is not currently reachable on {api_url}. No active listener is holding port {api_port}. Retry API to start it again."
            ))
        }
    } else {
        api_error.clone()
    };

    let slot_count = if is_running {
        last_launch_preview
            .as_ref()
            .map(|preview| preview.parallel_slots)
            .filter(|slots| *slots > 0)
    } else {
        None
    };

    Ok(ProcessStatusInfo {
        state: state_str,
        model: effective_loaded_model,
        model_ref: loaded_model_ref,
        previous_model,
        crash_count,
        server_version,
        server_path: server_path.map(|p| p.to_string_lossy().to_string()),
        backend,
        api_state: effective_api_state,
        api_error: effective_api_error,
        api_url,
        api_reachable,
        api_port_owner,
        startup_duration_ms,
        parallel_slots,
        slot_count,
        active_requests: scheduler_snapshot.active,
        queued_requests: scheduler_snapshot.queued,
        scheduler_limit: Some(scheduler_snapshot.limit),
        last_launch_preview,
        model_load_state: model_load_state_label,
        model_load_progress: effective_model_load_progress,
        active_generation,
        last_generation_metrics,
        live_stream,
        live_streams,
    })
}

async fn probe_public_api(api_url: &str) -> bool {
    let health_url = format!("{}/health", api_url.trim_end_matches('/'));
    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(1200))
        .build()
    {
        Ok(client) => client,
        Err(_) => return false,
    };

    match client.get(&health_url).send().await {
        Ok(response) => response.status().is_success(),
        Err(_) => false,
    }
}

/// Detect backend by checking the binary's directory for CUDA/Vulkan DLLs.
fn detect_backend_from_path(path: Option<&std::path::Path>) -> String {
    let Some(path) = path else {
        return "Unknown".to_string();
    };
    let dir = path.parent().unwrap_or(path);

    // Check for CUDA DLLs next to the binary
    let cuda_indicators = [
        "ggml-cuda.dll",
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "cudart64_12.dll",
        "cublas64_13.dll",
        "cublasLt64_13.dll",
        "cudart64_13.dll",
    ];
    for dll in &cuda_indicators {
        if dir.join(dll).exists() {
            return "CUDA".to_string();
        }
    }

    // Check for Vulkan DLL
    if dir.join("ggml-vulkan.dll").exists() {
        return "Vulkan".to_string();
    }

    // Check path string as last resort
    let ps = path.to_string_lossy().to_lowercase();
    if ps.contains("cuda") {
        "CUDA".to_string()
    } else if ps.contains("vulkan") {
        "Vulkan".to_string()
    } else {
        "CPU".to_string()
    }
}

fn detect_api_port_owner(port: u16) -> Option<ApiPortOwnerInfo> {
    #[cfg(windows)]
    {
        return detect_api_port_owner_windows(port);
    }

    #[allow(unreachable_code)]
    None
}

#[cfg(windows)]
fn detect_api_port_owner_windows(port: u16) -> Option<ApiPortOwnerInfo> {
    let current_pid = std::process::id();
    let output = command_no_window("netstat")
        .args(["-ano", "-p", "tcp"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let port_suffix = format!(":{port}");
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let columns: Vec<&str> = line.split_whitespace().collect();
        if columns.len() < 5 {
            continue;
        }

        let proto = columns[0];
        let local_addr = columns[1];
        let state = columns[3];
        let Ok(pid) = columns[4].parse::<u32>() else {
            continue;
        };

        if !proto.eq_ignore_ascii_case("TCP")
            || !local_addr.ends_with(&port_suffix)
            || state != "LISTENING"
        {
            continue;
        }

        return Some(api_port_owner_info(
            pid,
            current_pid,
            process_name_for_pid(pid),
        ));
    }

    None
}

#[cfg(windows)]
fn process_name_for_pid(pid: u32) -> Option<String> {
    let filter = format!("PID eq {pid}");
    let output = command_no_window("tasklist")
        .args(["/FI", &filter, "/FO", "CSV", "/NH"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let line = String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    if line.is_empty() || line.starts_with("INFO:") {
        return None;
    }

    let parts: Vec<&str> = line.split(',').collect();
    let name = parts.first()?.trim_matches('"').trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

/// Info about a running llama-server process on this machine.
#[derive(serde::Serialize)]
pub struct ExternalProcess {
    pub pid: u32,
    pub name: String,
    pub command_line: String,
    pub memory_mb: f64,
}

#[tauri::command]
pub async fn list_llama_processes() -> Result<Vec<ExternalProcess>, String> {
    #[derive(serde::Deserialize)]
    struct CimProcess {
        #[serde(rename = "ProcessId")]
        process_id: Option<u32>,
        #[serde(rename = "Name")]
        name: Option<String>,
        #[serde(rename = "CommandLine")]
        command_line: Option<String>,
        #[serde(rename = "WorkingSetSize")]
        working_set_size: Option<u64>,
    }

    let output = command_no_window("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process | Where-Object { $_.Name -like '*llama*server*' -or $_.CommandLine -like '*llama-server*' } | Select-Object ProcessId,Name,CommandLine,WorkingSetSize | ConvertTo-Json -Compress",
        ])
        .output()
        .map_err(|e| format!("Failed to query processes: {e}"))?;

    if !output.status.success() {
        // Fallback: use tasklist
        return list_llama_processes_tasklist();
    }

    let text = String::from_utf8_lossy(&output.stdout);
    let text = text.trim();
    if text.is_empty() {
        return Ok(Vec::new());
    }

    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("Failed to parse process list: {e}"))?;
    let rows: Vec<CimProcess> = if value.is_array() {
        serde_json::from_value(value).map_err(|e| format!("Failed to parse process list: {e}"))?
    } else {
        vec![serde_json::from_value(value)
            .map_err(|e| format!("Failed to parse process list: {e}"))?]
    };

    let mut processes = Vec::new();
    for row in rows {
        let pid = row.process_id.unwrap_or(0);
        let name = row.name.unwrap_or_default();
        let cmd = row.command_line.unwrap_or_default();
        if pid > 0
            && (name.to_lowercase().contains("llama") || cmd.to_lowercase().contains("llama"))
        {
            processes.push(ExternalProcess {
                pid,
                name,
                command_line: cmd,
                memory_mb: row.working_set_size.unwrap_or(0) as f64 / (1024.0 * 1024.0),
            });
        }
    }
    Ok(processes)
}

fn list_llama_processes_tasklist() -> Result<Vec<ExternalProcess>, String> {
    let output = command_no_window("tasklist")
        .args(["/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"])
        .output()
        .map_err(|e| format!("Failed to query processes: {e}"))?;

    let text = String::from_utf8_lossy(&output.stdout);
    let mut processes = Vec::new();
    for line in text.lines() {
        // CSV: "name","pid","session","session#","mem"
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() >= 5 {
            let name = parts[0].trim_matches('"').to_string();
            let pid: u32 = parts[1].trim_matches('"').trim().parse().unwrap_or(0);
            let mem_str = parts[4]
                .trim_matches('"')
                .trim()
                .replace(" K", "")
                .replace(",", "")
                .replace(".", "");
            let mem_kb: f64 = mem_str.parse().unwrap_or(0.0);
            if pid > 0 {
                processes.push(ExternalProcess {
                    pid,
                    name,
                    command_line: String::new(),
                    memory_mb: mem_kb / 1024.0,
                });
            }
        }
    }
    Ok(processes)
}

#[tauri::command]
pub async fn kill_process(pid: u32) -> Result<String, String> {
    let output = command_no_window("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .output()
        .map_err(|e| format!("Failed to kill process: {e}"))?;

    if output.status.success() {
        tracing::info!(pid = pid, "Killed process");
        Ok(format!("Killed process {pid}"))
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr);
        Err(format!("Failed to kill PID {pid}: {stderr}"))
    }
}

#[tauri::command]
pub async fn recover_api_port(
    pid: u32,
    port: u16,
    expected_kind: String,
) -> Result<String, String> {
    let before = detect_api_port_owner(port)
        .ok_or_else(|| format!("No LISTENING owner found on port {port}."))?;
    if before.pid != pid {
        return Err(format!(
            "Port {port} is no longer owned by PID {pid}; current owner is PID {}.",
            before.pid
        ));
    }

    if !recovery_target_matches(pid, expected_kind.trim(), &before) {
        return Err(format!(
            "Port {port} owner classification changed from {} to {} before recovery. Nothing was terminated; refresh the status and try again.",
            expected_kind.trim(),
            before.kind
        ));
    }

    if before.kind == "ghost" {
        return Err(format!(
            "Windows reports port {port} is owned by PID {pid}, but its process name could not be resolved. It may be a stale Windows networking listener or an inaccessible/protected process. InferenceBridge will not terminate it automatically. Run an elevated PowerShell and execute: `wsl --shutdown; Restart-Service hns -Force; Restart-Service WinNAT -Force`. Then retry InferenceBridge. If Windows still reports the listener after that, restart Windows."
        ));
    }

    if !before.killable {
        return Err(format!(
            "Port {port} is owned by {} (PID {pid}), which InferenceBridge will not kill automatically.",
            before.name.unwrap_or_else(|| "an unknown process".to_string())
        ));
    }

    kill_process(pid).await?;
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;

    if let Some(after) = detect_api_port_owner(port) {
        Err(format!(
            "Killed PID {pid}, but port {port} is still held by {} (PID {}).",
            after
                .name
                .unwrap_or_else(|| "an unknown process".to_string()),
            after.pid
        ))
    } else {
        Ok(format!("Released port {port} from PID {pid}."))
    }
}

#[tauri::command]
pub async fn kill_all_llama_processes() -> Result<String, String> {
    let procs = list_llama_processes().await?;
    if procs.is_empty() {
        return Ok("No llama-server processes found".to_string());
    }

    let mut killed = 0u32;
    let mut errors = Vec::new();
    for proc in &procs {
        match kill_process(proc.pid).await {
            Ok(_) => killed += 1,
            Err(e) => errors.push(e),
        }
    }

    if errors.is_empty() {
        Ok(format!("Killed {killed} process(es)"))
    } else {
        Ok(format!("Killed {killed}, errors: {}", errors.join("; ")))
    }
}

/// GPU VRAM usage stats queried from nvidia-smi.
#[derive(serde::Serialize)]
pub struct GpuStats {
    pub name: String,
    pub used_mb: u64,
    /// Dedicated VRAM (the fast on-board memory, from nvidia-smi memory.total).
    pub dedicated_mb: u64,
    pub free_mb: u64,
    /// Total system RAM — shown as the "overflow/spill" zone beyond dedicated VRAM.
    pub system_ram_mb: u64,
}

fn get_system_ram_mb() -> u64 {
    let output = command_no_window("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
        ])
        .output();
    if let Ok(out) = output {
        let text = String::from_utf8_lossy(&out.stdout);
        if let Ok(bytes) = text.trim().parse::<u64>() {
            return bytes / 1024 / 1024;
        }
    }
    0
}

struct DedicatedGpuMemory {
    name: String,
    used_mb: u64,
    dedicated_mb: u64,
    free_mb: u64,
}

fn query_gpu_memory() -> Result<Vec<DedicatedGpuMemory>, String> {
    let output = command_no_window("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("nvidia-smi not available: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("nvidia-smi error: {stderr}"));
    }

    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .map(|line| {
            let parts: Vec<&str> = line.splitn(4, ',').collect();
            if parts.len() != 4 {
                return Err(format!("Unexpected nvidia-smi output: {line}"));
            }
            Ok(DedicatedGpuMemory {
                name: parts[0].trim().to_string(),
                used_mb: parts[1].trim().parse().unwrap_or(0),
                dedicated_mb: parts[2].trim().parse().unwrap_or(0),
                free_mb: parts[3].trim().parse().unwrap_or(0),
            })
        })
        .collect()
}

#[tauri::command]
pub async fn get_gpu_stats() -> Result<GpuStats, String> {
    let gpu = query_gpu_memory()?
        .into_iter()
        .next()
        .ok_or("No output from nvidia-smi")?;
    Ok(GpuStats {
        name: gpu.name,
        used_mb: gpu.used_mb,
        dedicated_mb: gpu.dedicated_mb,
        free_mb: gpu.free_mb,
        system_ram_mb: get_system_ram_mb(),
    })
}

/// Extract quantization level from a GGUF filename (e.g. "Q4_K_M", "Q5_0", "IQ4_XS").
fn extract_quant(filename: &str) -> Option<String> {
    let upper = filename.to_uppercase();
    // Match common GGUF quant patterns: Q4_K_M, Q5_0, IQ4_XS, F16, etc.
    let re = regex::Regex::new(
        r"[_.-]((?:I?Q\d+_[A-Z0-9]+(?:_[A-Z]+)?)|F(?:16|32)|BF16)(?:[_.-]|\.GGUF$)",
    )
    .ok()?;
    re.captures(&upper).map(|c| c[1].to_string())
}

#[derive(serde::Serialize)]
pub struct ModelInfo {
    pub filename: String,
    pub path: String,
    pub size_gb: f64,
    pub family: String,
    pub supports_tools: bool,
    pub supports_reasoning: bool,
    /// Native self-MTP capability verified from the GGUF tensor table.
    pub supports_mtp: bool,
    /// A conservative exact-family MTP-only GGUF was found beside the target.
    pub mtp_companion_available: bool,
    pub mtp_companion_candidate_path: Option<String>,
    pub supports_vision: bool,
    pub supports_parallel_tools: bool,
    pub context_window: Option<u32>,
    pub max_context_window: Option<u32>,
    pub max_output_tokens: Option<u32>,
    pub default_temperature: Option<f32>,
    pub default_top_p: Option<f32>,
    pub default_top_k: Option<i32>,
    pub default_min_p: Option<f32>,
    pub default_presence_penalty: Option<f32>,
    pub quant: Option<String>,
    pub tool_call_format: String,
    pub think_tag_style: String,
    pub hf_repo: Option<String>,
    pub hf_file: Option<String>,
    pub hf_source_repo: Option<String>,
    pub hf_active_revision: Option<String>,
    pub hf_model_type: Option<String>,
    pub hf_architectures: Vec<String>,
    pub hf_base_model: Option<String>,
    pub hf_context_window: Option<u32>,
    pub hf_transformers_version: Option<String>,
    pub hf_generation_temperature: Option<f32>,
    pub hf_generation_top_p: Option<f32>,
    pub hf_generation_top_k: Option<i32>,
    pub hf_generation_repetition_penalty: Option<f32>,
    pub hf_generation_do_sample: Option<bool>,
    pub template_mode: Option<String>,
    pub template_source: Option<String>,
    pub vision_runtime_ready: bool,
    pub mmproj_available: bool,
    pub mmproj_candidate_path: Option<String>,
    pub vision_status: String,
    pub provider_type: String,
    pub provider_name: String,
    pub provider_base_url: Option<String>,
    pub provider_managed: bool,
    // GGUF architecture metadata — populated for locally-scanned models
    pub n_layers: Option<u32>,
    pub n_kv_heads: Option<u32>,
    pub head_dim: Option<u32>,
    pub gguf_architecture: Option<String>,
    /// Whether the GGUF ships its own embedded chat template. When true, the
    /// model is loaded with `--jinja` (unless a custom/repo/named template is
    /// explicitly chosen), so it uses the model author's own template.
    pub has_chat_template: bool,
}

#[derive(serde::Serialize)]
pub struct ProcessStatusInfo {
    pub state: String,
    pub model: Option<String>,
    pub model_ref: Option<crate::models::runtime_ref::RuntimeModelRef>,
    pub previous_model: Option<String>,
    pub model_load_state: String,
    pub model_load_progress: Option<LoadProgress>,
    pub active_generation: Option<GenerationRequest>,
    pub crash_count: u32,
    pub server_version: Option<String>,
    pub server_path: Option<String>,
    pub backend: Option<String>,
    pub api_state: String,
    pub api_error: Option<String>,
    pub api_url: String,
    pub api_reachable: bool,
    pub api_port_owner: Option<ApiPortOwnerInfo>,
    pub startup_duration_ms: Option<u64>,
    pub parallel_slots: Option<u32>,
    pub slot_count: Option<u32>,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub scheduler_limit: Option<u32>,
    pub last_launch_preview: Option<LaunchPreview>,
    pub last_generation_metrics: Option<RuntimePerformanceMetrics>,
    pub live_stream: Option<crate::state::LiveStreamSnapshot>,
    pub live_streams: Vec<crate::state::LiveStreamSnapshot>,
}

#[derive(Clone, serde::Serialize)]
pub struct ApiPortOwnerInfo {
    pub pid: u32,
    pub name: Option<String>,
    pub kind: String,
    pub killable: bool,
}

#[derive(serde::Serialize)]
pub struct ServerInfo {
    pub found: bool,
    pub path: Option<String>,
    pub version: Option<String>,
}

#[tauri::command]
pub async fn get_effective_profile(
    state: tauri::State<'_, SharedState>,
    model_name: Option<String>,
) -> Result<EffectiveProfileInfo, String> {
    let s = state.read().await;
    effective_profile_info_from_state(&s, model_name.as_deref())
}

#[tauri::command]
pub async fn set_model_vision_override(
    state: tauri::State<'_, SharedState>,
    model_name: String,
    supports_vision: bool,
) -> Result<(), String> {
    crate::models::overrides::set_model_supports_vision_override(&model_name, supports_vision)?;

    // Re-scan so the in-memory registry reflects the new override immediately.
    let scan_dirs = {
        let s = state.read().await;
        s.config.models.scan_dirs.clone()
    };
    let models = tokio::task::spawn_blocking(move || crate::models::scanner::scan_all(&scan_dirs))
        .await
        .map_err(|error| format!("Model scan task failed: {error}"))?;
    state.write().await.model_registry.update(models);
    Ok(())
}

#[tauri::command]
pub async fn reload_last_known_good(
    state: tauri::State<'_, SharedState>,
) -> Result<String, String> {
    let snapshot = {
        let s = state.read().await;
        s.last_model_restore.clone()
    }
    .or(read_last_used_snapshot()?)
    .ok_or_else(|| "No last-used model settings have been recorded yet".to_string())?;
    load_saved_model_snapshot(state.inner().clone(), snapshot).await
}

#[derive(Clone, serde::Serialize)]
pub struct LastUsedModelInfo {
    pub model_name: String,
    pub model_path: String,
    pub context_size: Option<u32>,
    pub spec_type: Option<String>,
}

#[tauri::command]
pub async fn get_last_used_model() -> Result<Option<LastUsedModelInfo>, String> {
    Ok(
        read_last_used_snapshot()?.map(|snapshot| LastUsedModelInfo {
            model_name: snapshot.model_name,
            model_path: snapshot.model_path,
            context_size: snapshot.context_size,
            spec_type: snapshot.overrides.spec_type,
        }),
    )
}

async fn load_saved_model_snapshot(
    state: SharedState,
    snapshot: ModelRestoreSnapshot,
) -> Result<String, String> {
    if !std::path::Path::new(&snapshot.model_path).is_file() {
        return Err(format!(
            "The last-used model file no longer exists: {}",
            snapshot.model_path
        ));
    }
    backend_load_model_with_overrides_internal(
        state,
        snapshot.model_path,
        snapshot.context_size,
        snapshot.overrides,
        false,
        true,
        None,
    )
    .await
}

#[tauri::command]
pub async fn load_last_used_model(state: tauri::State<'_, SharedState>) -> Result<String, String> {
    let snapshot = read_last_used_snapshot()?
        .ok_or_else(|| "No last-used model settings have been recorded yet".to_string())?;
    load_saved_model_snapshot(state.inner().clone(), snapshot).await
}

#[tauri::command]
pub async fn check_llama_server(
    state: tauri::State<'_, SharedState>,
) -> Result<ServerInfo, String> {
    let s = state.read().await;
    let path = s.process.find_server_binary();
    let version = download::current_version();
    Ok(ServerInfo {
        found: path.is_some(),
        path: path.map(|p| p.to_string_lossy().to_string()),
        version,
    })
}

#[tauri::command]
pub async fn update_llama_server(
    app: tauri::AppHandle,
    state: tauri::State<'_, SharedState>,
) -> Result<String, String> {
    let desired_backend = {
        let s = state.read().await;
        match s
            .config
            .process
            .backend_preference
            .to_ascii_lowercase()
            .as_str()
        {
            "cpu" | "avx2" => "cpu",
            _ => "cuda",
        }
        .to_string()
    };
    let installed = download::ensure_current_install_metadata();
    let installed_backend_matches = installed.as_ref().is_some_and(|metadata| {
        let flavor = metadata.backend_flavor.to_ascii_lowercase();
        if desired_backend == "cuda" {
            flavor.starts_with("cuda")
        } else {
            flavor == "cpu" || flavor.starts_with("avx")
        }
    });
    let pattern = download::asset_pattern_for(&desired_backend);
    let (tag, _, _) = download::find_release_asset(&pattern)
        .await
        .map_err(|error| format!("Update check failed: {error}"))?;
    let version = download::current_version();

    if installed_backend_matches && !download::release_is_newer(version.as_deref(), &tag) {
        return Ok(format!("Already up-to-date ({desired_backend} {tag})"));
    }

    // Use the backend-specific installer so CUDA updates always include their
    // matching runtime sidecar and never fall through to a CPU-only archive.
    crate::commands::settings::download_llama_build(app, state, desired_backend).await
}

/// Swap to a different model. If no model_name is given, swaps back to the
/// previously loaded model. This is the same as load_model but with
/// swap-back semantics.
#[tauri::command]
pub async fn swap_model(
    app: tauri::AppHandle,
    state: tauri::State<'_, SharedState>,
    model_name: Option<String>,
    options: Option<RuntimeLoadRequest>,
) -> Result<String, String> {
    // Determine target: explicit name or previous model
    let target = match model_name {
        Some(name) => name,
        None => {
            let s = state.read().await;
            s.previous_model
                .clone()
                .ok_or_else(|| "No previous model to swap back to".to_string())?
        }
    };

    tracing::info!(target = %target, "Hot-swap requested");

    let _ = app;
    let options = options.unwrap_or_default();
    backend_load_model_with_overrides(
        state.inner().clone(),
        target,
        options.normalized_context_size(),
        options.into_overrides(),
    )
    .await
}
