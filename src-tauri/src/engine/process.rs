//! llama-server process lifecycle management.
//!
//! Manages a single llama-server process: spawn, health-check, restart, shutdown.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::process::{Child, Command};
use tokio::sync::{watch, Mutex as TokioMutex};
use tokio::task::JoinHandle;

use crate::models::profiles::{ModelFamily, ModelProfile};

fn system_command(program: &str) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    cmd
}

fn binary_command(program: &Path) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    cmd
}

pub const LLAMA_FLAG_DETECTION_TARGETS: &[&str] = &[
    "--load-mode",
    "--jinja",
    "--reasoning",
    "--reasoning-effort",
    "--reasoning-preserve",
    "--chat-template",
    "--chat-template-file",
    "--chat-template-kwargs",
    "--parallel",
    "--slots",
    "--ctx-size",
    "--mmproj",
    "--fit",
    "--cache-ram",
    "-ctxcp",
    "--flash-attn",
    "--cont-batching",
    "--cache-type-k",
    "--cache-type-v",
    "--kv-unified",
    "--no-warmup",
    "--ctx-shift",
    "--tensor-split",
    "-md",
    "--spec-type",
    "--spec-draft-n-max",
    "--spec-draft-n-min",
    "--spec-draft-p-min",
    "--spec-draft-p-split",
    "--spec-draft-ngl",
    "--spec-draft-type-k",
    "--spec-draft-type-v",
    "--spec-draft-sampling",
    "--spec-draft-backend-sampling",
    "--draft-max",
    "--draft-min",
    "--draft-p-min",
];

fn append_model_load_mode_args(
    args: &mut Vec<String>,
    use_mmap: bool,
    use_mlock: bool,
    supports_load_mode: bool,
    supports_mmap_mlock_mode: bool,
) {
    if supports_load_mode {
        // b10105 consolidated loading behind --load-mode and treated `mlock`
        // as mmap + lock. b10145 split lock-only (`mlock`) from the combined
        // behavior (`mmap+mlock`), so select the combined spelling when the
        // selected runtime advertises it.
        let mode = if use_mmap && use_mlock {
            if supports_mmap_mlock_mode {
                "mmap+mlock"
            } else {
                "mlock"
            }
        } else if use_mlock {
            "mlock"
        } else if use_mmap {
            "mmap"
        } else {
            "none"
        };
        args.extend(["--load-mode".to_string(), mode.to_string()]);
        return;
    }

    // Older managed and custom runtimes still use the legacy flags.
    if !use_mmap {
        args.push("--no-mmap".to_string());
    }
    if use_mlock {
        args.push("--mlock".to_string());
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LlamaFlagSupport {
    pub checked: bool,
    pub binary_path: Option<String>,
    pub supported_flags: Vec<String>,
    pub missing_critical_flags: Vec<String>,
    #[serde(default)]
    pub supports_mmap_mlock_mode: bool,
    #[serde(default)]
    pub supports_bf16_cache: bool,
    #[serde(default)]
    pub supports_fp8_cache: bool,
    pub error: Option<String>,
}

/// Cache key for flag detection: the binary is re-probed only when its
/// path, size or modification time changes (e.g. after a runtime update).
type FlagSupportKey = (PathBuf, Option<std::time::SystemTime>, u64);

static FLAG_SUPPORT_CACHE: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<PathBuf, (FlagSupportKey, LlamaFlagSupport)>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

fn flag_support_key(binary_path: &Path) -> Option<FlagSupportKey> {
    let metadata = std::fs::metadata(binary_path).ok()?;
    Some((
        binary_path.to_path_buf(),
        metadata.modified().ok(),
        metadata.len(),
    ))
}

/// Detect which llama-server flags the binary supports. Spawning
/// `llama-server --help` is slow, so successful probes are cached per
/// (path, mtime, size). Callers on async paths should still invoke this from
/// a blocking context (`spawn_blocking`) and never while holding app locks.
pub fn detect_llama_flag_support(binary_path: Option<&Path>) -> LlamaFlagSupport {
    let Some(path) = binary_path else {
        return detect_llama_flag_support_uncached(None);
    };
    let key = flag_support_key(path);
    if let Some(key) = key.as_ref() {
        if let Ok(cache) = FLAG_SUPPORT_CACHE.lock() {
            if let Some((cached_key, support)) = cache.get(path) {
                if cached_key == key {
                    return support.clone();
                }
            }
        }
    }
    let support = detect_llama_flag_support_uncached(Some(path));
    if let (Some(key), true) = (key, support.checked) {
        if let Ok(mut cache) = FLAG_SUPPORT_CACHE.lock() {
            cache.insert(path.to_path_buf(), (key, support.clone()));
        }
    }
    support
}

fn detect_llama_flag_support_uncached(binary_path: Option<&Path>) -> LlamaFlagSupport {
    let Some(binary_path) = binary_path else {
        return LlamaFlagSupport {
            checked: false,
            binary_path: None,
            supported_flags: Vec::new(),
            missing_critical_flags: LLAMA_FLAG_DETECTION_TARGETS
                .iter()
                .map(|flag| (*flag).to_string())
                .collect(),
            supports_mmap_mlock_mode: false,
            supports_bf16_cache: false,
            supports_fp8_cache: false,
            error: Some("llama-server binary not found".to_string()),
        };
    };

    let mut last_error = None;
    let help_text = ["--help", "-h"].into_iter().find_map(|help_arg| {
        match binary_command(binary_path).arg(help_arg).output() {
            Ok(output)
                if output.status.success()
                    || !output.stdout.is_empty()
                    || !output.stderr.is_empty() =>
            {
                let mut text = String::from_utf8_lossy(&output.stdout).to_string();
                text.push_str(&String::from_utf8_lossy(&output.stderr));
                Some(text)
            }
            Ok(output) => {
                last_error = Some(format!("{help_arg} exited with {}", output.status));
                None
            }
            Err(error) => {
                last_error = Some(error.to_string());
                None
            }
        }
    });

    match help_text {
        Some(text) => {
            let (supported_flags, missing_critical_flags) =
                llama_flags_from_help_text(&text, LLAMA_FLAG_DETECTION_TARGETS);
            LlamaFlagSupport {
                checked: true,
                binary_path: Some(binary_path.to_string_lossy().to_string()),
                supported_flags,
                missing_critical_flags,
                supports_mmap_mlock_mode: text.contains("mmap+mlock"),
                supports_bf16_cache: text.to_ascii_lowercase().contains("bf16"),
                supports_fp8_cache: text.contains("f8_e4m3"),
                error: None,
            }
        }
        None => LlamaFlagSupport {
            checked: false,
            binary_path: Some(binary_path.to_string_lossy().to_string()),
            supported_flags: Vec::new(),
            missing_critical_flags: Vec::new(),
            supports_mmap_mlock_mode: false,
            supports_bf16_cache: false,
            supports_fp8_cache: false,
            error: Some(format!(
                "Unable to inspect llama-server flags{}",
                last_error
                    .map(|error| format!(": {error}"))
                    .unwrap_or_default()
            )),
        },
    }
}

pub const ALLOWED_CACHE_TYPES: &[&str] = &["f16", "bf16", "f8_e4m3", "q8_0", "q4_0"];
pub const ALLOWED_KV_CACHE_PRECISIONS: &[&str] =
    &["auto", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "custom"];

pub fn normalize_kv_cache_precision(value: &str) -> String {
    let normalized = value.trim().to_ascii_lowercase();
    if ALLOWED_KV_CACHE_PRECISIONS.contains(&normalized.as_str()) {
        normalized
    } else {
        "auto".to_string()
    }
}

pub fn normalize_kv_cache_type(value: &str) -> String {
    let normalized = value.trim().to_ascii_lowercase();
    if ALLOWED_CACHE_TYPES.contains(&normalized.as_str()) {
        normalized
    } else {
        "f16".to_string()
    }
}

pub fn resolve_kv_cache_types(
    precision: &str,
    cache_type_k: &str,
    cache_type_v: &str,
) -> anyhow::Result<(String, Option<String>, Option<String>)> {
    let precision = normalize_kv_cache_precision(precision);
    match precision.as_str() {
        "auto" => Ok((precision, None, None)),
        "custom" => {
            let cache_type_k = cache_type_k.trim().to_ascii_lowercase();
            let cache_type_v = cache_type_v.trim().to_ascii_lowercase();
            if !ALLOWED_CACHE_TYPES.contains(&cache_type_k.as_str())
                || !ALLOWED_CACHE_TYPES.contains(&cache_type_v.as_str())
            {
                anyhow::bail!(
                    "Custom KV cache precision requires valid K and V values: f16, bf16, f8_e4m3, q8_0, or q4_0"
                );
            }
            Ok((precision, Some(cache_type_k), Some(cache_type_v)))
        }
        selected => Ok((
            precision.clone(),
            Some(selected.to_string()),
            Some(selected.to_string()),
        )),
    }
}

pub fn strip_cache_type_args(args: &[String]) -> Vec<String> {
    let mut stripped = Vec::with_capacity(args.len());
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let flag = arg.split('=').next().unwrap_or(arg);
        if flag == "--cache-type-k" || flag == "--cache-type-v" {
            index += if arg.contains('=') { 1 } else { 2 };
            continue;
        }
        stripped.push(arg.clone());
        index += 1;
    }
    stripped
}

fn append_resolved_kv_cache_args(
    args: &mut Vec<String>,
    cache_type_k: Option<&str>,
    cache_type_v: Option<&str>,
) {
    if let Some(cache_type_k) = cache_type_k {
        args.extend(["--cache-type-k".to_string(), cache_type_k.to_string()]);
    }
    if let Some(cache_type_v) = cache_type_v {
        args.extend(["--cache-type-v".to_string(), cache_type_v.to_string()]);
    }
}

pub fn unsupported_detected_launch_flags(
    args: &[String],
    support: &LlamaFlagSupport,
) -> Vec<String> {
    if !support.checked || support.missing_critical_flags.is_empty() {
        return Vec::new();
    }
    let missing = support
        .missing_critical_flags
        .iter()
        .map(String::as_str)
        .collect::<std::collections::HashSet<_>>();
    let mut unsupported = args
        .iter()
        .filter(|arg| missing.contains(arg.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    unsupported.sort();
    unsupported.dedup();
    unsupported
}

fn llama_flags_from_help_text(help_text: &str, flags: &[&str]) -> (Vec<String>, Vec<String>) {
    let mut supported = Vec::new();
    let mut missing = Vec::new();
    for flag in flags {
        if help_text.contains(flag) {
            supported.push((*flag).to_string());
        } else {
            missing.push((*flag).to_string());
        }
    }
    (supported, missing)
}

fn parse_last_cli_value<T>(args: &[String], names: &[&str]) -> Option<T>
where
    T: std::str::FromStr,
{
    let mut parsed = None;
    for (index, arg) in args.iter().enumerate() {
        for name in names {
            let value = if arg == name {
                args.get(index + 1).map(String::as_str)
            } else {
                arg.strip_prefix(&format!("{name}="))
            };
            if let Some(value) = value.and_then(|value| value.parse::<T>().ok()) {
                parsed = Some(value);
            }
        }
    }
    parsed
}

fn sampling_defaults_from_args(args: &[String]) -> SamplingDefaults {
    SamplingDefaults {
        temperature: parse_last_cli_value(args, &["--temp", "--temperature"]),
        top_p: parse_last_cli_value(args, &["--top-p", "--top_p"]),
        top_k: parse_last_cli_value(args, &["--top-k", "--top_k"]),
        min_p: parse_last_cli_value(args, &["--min-p", "--min_p"]),
        presence_penalty: parse_last_cli_value(args, &["--presence-penalty", "--presence_penalty"]),
        repeat_penalty: parse_last_cli_value(args, &["--repeat-penalty", "--repeat_penalty"]),
    }
}

fn effective_profile_for_model_path(path: &Path) -> ModelProfile {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let metadata = crate::models::gguf::read_gguf_meta_cached(path);
    let architecture = metadata
        .as_ref()
        .and_then(|meta| meta.architecture.as_deref());
    crate::models::overrides::detect_effective_profile_with_arch(&name, architecture)
}

const DEFAULT_SELF_MTP_SPEC_TYPE: &str = "draft-mtp";
const DEFAULT_SELF_MTP_DRAFT_N_MAX: u32 = 2;

fn parameter_scale(value: &str) -> Option<String> {
    let captures = regex::Regex::new(r"(?i)(?:^|[^\d.])(\d+(?:\.\d+)?)b(?:[^a-z]|$)")
        .ok()?
        .captures(value)?;
    Some(captures.get(1)?.as_str().to_string())
}

fn looks_like_mtp_companion(path: &Path) -> bool {
    path.file_name()
        .map(|name| name.to_string_lossy().to_ascii_lowercase())
        .is_some_and(|name| {
            name.split(|character: char| !character.is_ascii_alphanumeric())
                .any(|part| part == "mtp")
        })
}

fn validate_mtp_companion_pair(target_path: &Path, draft_path: &Path) -> anyhow::Result<()> {
    if target_path == draft_path {
        anyhow::bail!(
            "The MTP companion must be a separate MTP-only GGUF, not the target model itself"
        );
    }
    if !looks_like_mtp_companion(draft_path) {
        anyhow::bail!(
            "The selected draft does not look like an MTP-only companion GGUF. Choose a file whose name identifies it as MTP"
        );
    }

    let target_name = target_path
        .file_name()
        .map(|name| name.to_string_lossy())
        .unwrap_or_default();
    if !crate::models::identity::is_qwen38(&target_name) {
        return Ok(());
    }

    let draft_name = draft_path
        .file_name()
        .map(|name| name.to_string_lossy())
        .unwrap_or_default();
    if !crate::models::identity::is_qwen38(&draft_name) {
        anyhow::bail!(
            "Qwen3.8 requires an exact Qwen3.8 MTP companion from the same model release"
        );
    }

    if let Some(target_scale) = parameter_scale(&target_name) {
        if parameter_scale(&draft_name).as_deref() != Some(target_scale.as_str()) {
            anyhow::bail!(
                "Qwen3.8 target is {target_scale}B; choose the matching Qwen3.8 {target_scale}B MTP companion"
            );
        }
    }
    Ok(())
}

fn launch_config_supports_self_mtp(config: &LaunchConfig) -> bool {
    if !config.draft_model_path.trim().is_empty() {
        return false;
    }

    crate::models::gguf::has_mtp_tensors(&config.model_path)
}

fn effective_spec_type(config: &LaunchConfig, supports_self_mtp: bool) -> Option<String> {
    let explicit = config.spec_type.trim();
    if matches!(
        explicit.to_ascii_lowercase().as_str(),
        "disabled" | "off" | "none"
    ) {
        return None;
    }
    if !explicit.is_empty() {
        return Some(explicit.to_string());
    }

    if supports_self_mtp {
        return Some(DEFAULT_SELF_MTP_SPEC_TYPE.to_string());
    }

    None
}

fn effective_spec_draft_n_max(
    config: &LaunchConfig,
    spec_type: &str,
    supports_self_mtp: bool,
) -> u32 {
    if config.spec_draft_n_max > 0 {
        return config.spec_draft_n_max;
    }

    if spec_type == DEFAULT_SELF_MTP_SPEC_TYPE && supports_self_mtp {
        return DEFAULT_SELF_MTP_DRAFT_N_MAX;
    }

    // `draft_max_tokens` is the persisted pre-refactor field. Current
    // llama.cpp exposes the same control as `--spec-draft-n-max`; retain the
    // old setting as a migration alias instead of emitting a removed flag.
    if !config.draft_model_path.trim().is_empty() && config.draft_max_tokens > 0 {
        return config.draft_max_tokens;
    }

    0
}

fn preferred_speculative_flag<'a>(
    support: &LlamaFlagSupport,
    current: &'a str,
    legacy: &'a str,
) -> &'a str {
    if !support.checked || support.supported_flags.iter().any(|flag| flag == current) {
        current
    } else {
        legacy
    }
}

fn canonical_reasoning_mode(reasoning_mode: Option<&str>) -> anyhow::Result<Option<String>> {
    let Some(reasoning_mode) = reasoning_mode else {
        return Ok(None);
    };
    let value = reasoning_mode.trim().to_ascii_lowercase();
    if value.is_empty() {
        return Ok(None);
    }
    let canonical = match value.as_str() {
        "on" | "true" | "enabled" | "enable" | "1" | "yes" => "on",
        "off" | "false" | "none" | "disabled" | "disable" | "0" | "no" => "off",
        "auto" => "auto",
        "deepseek" | "deepseek-legacy" | "deepseek_legacy" => {
            tracing::warn!(
                configured = %value,
                "Migrating legacy reasoning mode to llama.cpp --reasoning auto"
            );
            "auto"
        }
        _ => anyhow::bail!("Invalid reasoning mode {value:?}; expected on, off, or auto"),
    };
    Ok(Some(canonical.to_string()))
}

fn normalize_reasoning_configuration(
    kwargs_json: Option<&str>,
    reasoning_mode: Option<&str>,
    profile: &ModelProfile,
) -> anyhow::Result<(Option<String>, Option<String>)> {
    let trimmed = kwargs_json.map(str::trim).filter(|value| !value.is_empty());
    let mut effective_reasoning_mode = canonical_reasoning_mode(reasoning_mode)?;
    let reasoning_capable = matches!(
        profile.family,
        ModelFamily::Gemma4 | ModelFamily::Qwen3_5 | ModelFamily::Qwen3
    );
    if effective_reasoning_mode.is_none() && profile.family == ModelFamily::Qwen3_5 {
        // Tess/qwen35 defaults to the approved direct/tool-safe mode. Thinking
        // remains available through an explicit `--reasoning on` override.
        effective_reasoning_mode = Some("off".to_string());
    }

    let Some(raw) = trimmed else {
        return Ok((effective_reasoning_mode, None));
    };
    let mut value = serde_json::from_str::<serde_json::Value>(raw)
        .map_err(|error| anyhow::anyhow!("Invalid chat_template_kwargs_json: {error}"))?;
    let Some(object) = value.as_object_mut() else {
        anyhow::bail!("chat_template_kwargs_json must be a JSON object");
    };

    if reasoning_capable {
        // Current llama.cpp exposes thinking control through --reasoning. Old
        // enable_thinking/thinking template kwargs are deprecated and can
        // conflict with the explicit flag, so translate them once and remove
        // them from the forwarded kwargs object.
        for key in ["enable_thinking", "enableThinking", "thinking"] {
            if let Some(deprecated) = object.remove(key) {
                if effective_reasoning_mode.is_none() {
                    if let Some(enabled) = deprecated.as_bool() {
                        effective_reasoning_mode = Some(if enabled { "on" } else { "off" }.into());
                    }
                }
            }
        }
    }

    let normalized_kwargs = if object.is_empty() {
        None
    } else {
        Some(serde_json::to_string(&value)?)
    };
    Ok((effective_reasoning_mode, normalized_kwargs))
}

fn is_mmproj_candidate(path: &Path) -> bool {
    let Some(filename) = path
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
    else {
        return false;
    };
    path.extension()
        .map(|ext| ext.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
        && (filename.starts_with("mmproj")
            || filename.contains("-mmproj")
            || filename.contains("_mmproj")
            || filename.contains(".mmproj")
            || filename.contains("mmproj-model")
            // JonathanColetti's Qwen3.8 conversions publish the vision
            // projector as `Qwen3.8-27B-...-vision-f16.gguf` rather than
            // using the conventional mmproj prefix.
            || (filename.starts_with("qwen3.8-") && filename.ends_with("-vision-f16.gguf")))
}

fn shared_token_score(model_path: &Path, candidate: &Path) -> usize {
    let model_tokens = model_path
        .file_stem()
        .map(|stem| {
            stem.to_string_lossy()
                .to_lowercase()
                .split(|ch: char| !ch.is_ascii_alphanumeric())
                .filter(|token| token.len() > 2)
                .map(|token| token.to_string())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let candidate_name = candidate
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
        .unwrap_or_default();

    model_tokens
        .iter()
        .filter(|token| candidate_name.contains(token.as_str()))
        .count()
}

fn model_family_token(path: &Path) -> Option<&'static str> {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
        .unwrap_or_default();

    [
        "orcacyber",
        "tess",
        "gemma",
        "qwen",
        "llava",
        "mistral",
        "phi",
        "internvl",
        "minicpm",
    ]
    .into_iter()
    .find(|family| name.contains(family))
}

fn collect_mmproj_candidates(dir: &Path, recursive: bool, candidates: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && is_mmproj_candidate(&path) {
            candidates.push(path);
        } else if recursive && path.is_dir() {
            collect_mmproj_candidates(&path, true, candidates);
        }
    }
}

fn model_scan_root(model_path: &Path) -> Option<PathBuf> {
    // LM Studio-style layout: <scan-root>/<publisher>/<repo>/<file.gguf>.
    let repo = model_path.parent()?;
    let publisher = repo.parent()?;
    // A directly-colocated model in the OS temp directory is not an LM
    // Studio-style cache. Walking three parents from that shape reaches a very
    // broad system directory (for example AppData\Local) and can stall loads
    // and tests while searching unrelated files.
    if publisher == std::env::temp_dir() {
        return None;
    }
    publisher.parent().map(Path::to_path_buf)
}

fn best_mmproj_candidate(model_path: &Path, candidates: &[PathBuf]) -> Option<PathBuf> {
    let model_family = model_family_token(model_path);
    // Tess's canonical projector name (`mmproj-Tess-4-27B-F16.gguf`)
    // shares only the stable `tess` and `27b` tokens with a quantized main
    // model. Requiring the family token keeps that lower threshold precise.
    let model_name = model_path
        .file_name()
        .map(|name| name.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let is_rvn_qwen38 = model_name.starts_with("rvn-");
    let colocated_is_unambiguous = colocated_mmproj_is_unambiguous(model_path);
    let cross_repository_min_score = if model_family == Some("tess") {
        2
    } else if crate::models::identity::is_qwen38(&model_name) {
        // The canonical uncensored sidecar shares qwen3, 27b, and
        // uncensored with its main model. Requiring all three prevents a
        // projector from an adjacent Qwen3.8 repository being borrowed.
        3
    } else {
        4
    };
    let mut scored = candidates
        .iter()
        .filter_map(|candidate| {
            // RVN's main artifacts omit the Qwen family name while its
            // published projector is `mmproj-Qwen3.8-27B-Q8_0.gguf`. Pair it
            // only when colocated so an unrelated repository is never used.
            let candidate_name = candidate
                .file_name()
                .map(|name| name.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if is_rvn_qwen38
                && candidate.parent() == model_path.parent()
                && candidate_name.starts_with("mmproj-qwen3.8-27b-")
            {
                return Some((usize::MAX, candidate.clone()));
            }
            let score = shared_token_score(model_path, candidate);
            // A named projector beside its model only needs a stable identity
            // match when that directory contains one unambiguous main model.
            // This supports newly published vision families without requiring
            // a hard-coded family list. Candidates found by the wider
            // model-cache walk keep the stricter threshold so a neighbouring
            // repository cannot donate the wrong projector.
            let min_score = if candidate.parent() == model_path.parent()
                && (model_family.is_some() || colocated_is_unambiguous)
            {
                2
            } else {
                cross_repository_min_score
            };
            if score < min_score {
                return None;
            }
            let family_matches = model_family.is_none_or(|family| {
                candidate
                    .file_name()
                    .map(|name| name.to_string_lossy().to_lowercase().contains(family))
                    .unwrap_or(false)
            });
            family_matches.then_some((score, candidate.clone()))
        })
        .collect::<Vec<_>>();

    scored.sort_by_key(|(score, candidate)| {
        (
            std::cmp::Reverse(*score),
            candidate.to_string_lossy().to_lowercase(),
        )
    });
    scored.into_iter().map(|(_, candidate)| candidate).next()
}

fn is_generic_mmproj_candidate(path: &Path) -> bool {
    let filename = path
        .file_name()
        .map(|name| name.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let Some(suffix) = filename
        .strip_prefix("mmproj-")
        .and_then(|name| name.strip_suffix(".gguf"))
    else {
        return false;
    };

    // Hugging Face conversions commonly use `mmproj-model-f16.gguf`
    // instead of the shorter `mmproj-f16.gguf`. It is safe to accept both
    // here because generic projectors are only selected when colocated with
    // one unambiguous main model.
    let format = suffix.strip_prefix("model-").unwrap_or(suffix);
    let is_q_quant = format
        .strip_prefix('q')
        .and_then(|tail| tail.chars().next())
        .is_some_and(|digit| digit.is_ascii_digit());
    let is_iq_quant = format
        .strip_prefix("iq")
        .and_then(|tail| tail.chars().next())
        .is_some_and(|digit| digit.is_ascii_digit());

    matches!(format, "bf16" | "f16" | "f32") || is_q_quant || is_iq_quant
}

fn colocated_mmproj_is_unambiguous(model_path: &Path) -> bool {
    let Some(parent) = model_path.parent() else {
        return false;
    };

    let parent_matches_model = model_family_token(model_path).is_some_and(|family| {
        parent
            .file_name()
            .map(|name| name.to_string_lossy().to_ascii_lowercase().contains(family))
            .unwrap_or(false)
            && shared_token_score(model_path, parent) >= 2
    });
    if parent_matches_model {
        return true;
    }

    let mut standalone_models = 0usize;
    let Ok(entries) = std::fs::read_dir(parent) else {
        return false;
    };
    for path in entries.flatten().map(|entry| entry.path()) {
        if path.is_file()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            && !is_mmproj_candidate(&path)
        {
            standalone_models += 1;
            if standalone_models > 1 {
                return false;
            }
        }
    }

    standalone_models == 1
}

fn best_colocated_generic_mmproj(model_path: &Path, candidates: &[PathBuf]) -> Option<PathBuf> {
    if !colocated_mmproj_is_unambiguous(model_path) {
        return None;
    }

    let mut generic = candidates
        .iter()
        .filter(|candidate| is_generic_mmproj_candidate(candidate))
        .cloned()
        .collect::<Vec<_>>();
    generic.sort_by_key(|candidate| candidate.to_string_lossy().to_ascii_lowercase());
    generic.into_iter().next()
}

pub(crate) fn find_mmproj_for_model(model_path: &Path) -> Option<PathBuf> {
    let parent = model_path.parent()?;
    let mut candidates = Vec::new();
    collect_mmproj_candidates(parent, false, &mut candidates);

    if let Some(best) = best_mmproj_candidate(model_path, &candidates) {
        return Some(best);
    }
    if let Some(best) = best_colocated_generic_mmproj(model_path, &candidates) {
        return Some(best);
    }

    let root = model_scan_root(model_path)?;
    let mut candidates = Vec::new();
    collect_mmproj_candidates(&root, true, &mut candidates);
    best_mmproj_candidate(model_path, &candidates)
}

#[cfg(test)]
mod tests {
    use super::{
        append_model_load_mode_args, append_resolved_kv_cache_args,
        effective_profile_for_model_path, find_mmproj_for_model, llama_flags_from_help_text,
        normalize_reasoning_configuration, parse_llama_load_progress, preferred_speculative_flag,
        resolve_kv_cache_types, sampling_defaults_from_args, strip_cache_type_args, LaunchConfig,
        LlamaFlagSupport, LlamaProcess, SamplingDefaults,
    };
    use crate::models::profiles::ModelProfile;

    #[test]
    fn kv_cache_precision_modes_resolve_to_expected_types() {
        for (precision, expected_k, expected_v) in [
            ("auto", None, None),
            ("f16", Some("f16"), Some("f16")),
            ("bf16", Some("bf16"), Some("bf16")),
            ("f8_e4m3", Some("f8_e4m3"), Some("f8_e4m3")),
            ("q8_0", Some("q8_0"), Some("q8_0")),
            ("q4_0", Some("q4_0"), Some("q4_0")),
        ] {
            let (resolved_precision, cache_type_k, cache_type_v) =
                resolve_kv_cache_types(precision, "q4_0", "f16").unwrap();
            let mut args = Vec::new();
            append_resolved_kv_cache_args(
                &mut args,
                cache_type_k.as_deref(),
                cache_type_v.as_deref(),
            );
            let expected_args = match (expected_k, expected_v) {
                (Some(k), Some(v)) => vec!["--cache-type-k", k, "--cache-type-v", v],
                _ => Vec::new(),
            };
            assert_eq!(resolved_precision, precision);
            assert_eq!(args, expected_args);
        }
        let (precision, cache_type_k, cache_type_v) =
            resolve_kv_cache_types("custom", "q8_0", "f16").unwrap();
        let mut args = Vec::new();
        append_resolved_kv_cache_args(&mut args, cache_type_k.as_deref(), cache_type_v.as_deref());
        assert_eq!(precision, "custom");
        assert_eq!(args, ["--cache-type-k", "q8_0", "--cache-type-v", "f16"]);
        let (precision, cache_type_k, cache_type_v) =
            resolve_kv_cache_types("custom", " F8_E4M3 ", "f16").unwrap();
        let mut args = Vec::new();
        append_resolved_kv_cache_args(&mut args, cache_type_k.as_deref(), cache_type_v.as_deref());
        assert_eq!(precision, "custom");
        assert_eq!(args, ["--cache-type-k", "f8_e4m3", "--cache-type-v", "f16"]);
    }

    #[test]
    fn invalid_kv_precision_falls_back_to_auto_and_invalid_custom_types_fail() {
        assert_eq!(
            resolve_kv_cache_types("q2_k", "q2_k", "q2_k").unwrap(),
            ("auto".to_string(), None, None)
        );
        assert!(resolve_kv_cache_types("custom", "f32", "q4_1").is_err());
    }

    #[test]
    fn manual_cache_arguments_are_removed_before_module_values_are_applied() {
        let manual = vec![
            "--temp".to_string(),
            "0.7".to_string(),
            "--cache-type-k".to_string(),
            "q8_0".to_string(),
            "--cache-type-v=f16".to_string(),
        ];
        let mut args = strip_cache_type_args(&manual);
        let (_, cache_type_k, cache_type_v) = resolve_kv_cache_types("q4_0", "f16", "f16").unwrap();
        append_resolved_kv_cache_args(&mut args, cache_type_k.as_deref(), cache_type_v.as_deref());

        assert_eq!(
            args,
            [
                "--temp",
                "0.7",
                "--cache-type-k",
                "q4_0",
                "--cache-type-v",
                "q4_0"
            ]
        );
    }

    #[test]
    fn gemma4_12b_filename_is_vision_capable() {
        assert!(
            effective_profile_for_model_path(std::path::Path::new("gemma-4-12B-it-Q4_K_M.gguf"))
                .supports_vision
        );
    }

    #[test]
    fn detects_missing_llama_flags_from_help_text() {
        let help = r#"
            --jinja
            --reasoning MODE
            --chat-template-kwargs JSON
            --cache-type-k TYPE
        "#;
        let (supported, missing) =
            llama_flags_from_help_text(help, &["--jinja", "--reasoning", "--kv-unified"]);

        assert_eq!(supported, vec!["--jinja", "--reasoning"]);
        assert_eq!(missing, vec!["--kv-unified"]);
    }

    #[test]
    fn speculative_flag_selection_prefers_current_spelling_with_legacy_fallback() {
        let unchecked = LlamaFlagSupport {
            checked: false,
            binary_path: None,
            supported_flags: Vec::new(),
            missing_critical_flags: Vec::new(),
            supports_mmap_mlock_mode: false,
            supports_bf16_cache: false,
            supports_fp8_cache: false,
            error: None,
        };
        assert_eq!(
            preferred_speculative_flag(&unchecked, "--spec-draft-n-max", "--draft-max"),
            "--spec-draft-n-max"
        );

        let legacy_runtime = LlamaFlagSupport {
            checked: true,
            supported_flags: vec!["--draft-max".to_string()],
            ..unchecked
        };
        assert_eq!(
            preferred_speculative_flag(&legacy_runtime, "--spec-draft-n-max", "--draft-max"),
            "--draft-max"
        );
    }

    #[test]
    fn b10105_load_mode_maps_existing_memory_settings() {
        let cases = [
            ((true, false), "mmap"),
            ((false, false), "none"),
            ((true, true), "mlock"),
            ((false, true), "mlock"),
        ];

        for ((use_mmap, use_mlock), expected) in cases {
            let mut args = Vec::new();
            append_model_load_mode_args(&mut args, use_mmap, use_mlock, true, false);
            assert_eq!(args, vec!["--load-mode", expected]);
        }
    }

    #[test]
    fn b10145_load_mode_distinguishes_mmap_plus_mlock() {
        let mut combined_args = Vec::new();
        append_model_load_mode_args(&mut combined_args, true, true, true, true);
        assert_eq!(combined_args, vec!["--load-mode", "mmap+mlock"]);

        let mut lock_only_args = Vec::new();
        append_model_load_mode_args(&mut lock_only_args, false, true, true, true);
        assert_eq!(lock_only_args, vec!["--load-mode", "mlock"]);
    }

    #[test]
    fn legacy_load_flags_remain_compatible() {
        let mut args = Vec::new();
        append_model_load_mode_args(&mut args, false, true, false, false);
        assert_eq!(args, vec!["--no-mmap", "--mlock"]);
    }

    #[test]
    fn gemma4_reasoning_off_uses_authoritative_reasoning_flag() {
        let profile = ModelProfile::detect("gemma-4-26B-A4B-it-QAT-Q4_0.gguf");
        let (reasoning, kwargs) =
            normalize_reasoning_configuration(None, Some("off"), &profile).unwrap();

        assert_eq!(reasoning.as_deref(), Some("off"));
        assert_eq!(kwargs, None);
    }

    #[test]
    fn qwen35_reasoning_off_preserves_non_conflicting_kwargs() {
        let profile = ModelProfile::detect_with_arch("Tess-4-27B-Q4_K_M.gguf", Some("qwen35"));
        let (reasoning, kwargs) = normalize_reasoning_configuration(
            Some(r#"{"preserve_thinking":false}"#),
            Some("none"),
            &profile,
        )
        .unwrap();
        let kwargs = kwargs.expect("kwargs should exist");
        let parsed: serde_json::Value = serde_json::from_str(&kwargs).unwrap();

        assert_eq!(reasoning.as_deref(), Some("off"));
        assert!(parsed.get("enable_thinking").is_none());
        assert_eq!(parsed["preserve_thinking"], false);
    }

    #[test]
    fn explicit_reasoning_wins_and_deprecated_kwargs_are_removed() {
        let profile = ModelProfile::detect_with_arch("Tess-4-27B-Q4_K_M.gguf", Some("qwen35"));
        let (reasoning, kwargs) = normalize_reasoning_configuration(
            Some(r#"{"enable_thinking":true,"preserve_thinking":false}"#),
            Some("off"),
            &profile,
        )
        .unwrap();

        assert_eq!(reasoning.as_deref(), Some("off"));
        let parsed: serde_json::Value = serde_json::from_str(&kwargs.unwrap()).unwrap();
        assert!(parsed.get("enable_thinking").is_none());
        assert_eq!(parsed["preserve_thinking"], false);
    }

    #[test]
    fn qwen35_default_reasoning_overrides_deprecated_thinking_kwarg() {
        let profile = ModelProfile::detect_with_arch("Tess-4-27B-Q4_K_M.gguf", Some("qwen3_5"));
        let (reasoning, kwargs) =
            normalize_reasoning_configuration(Some(r#"{"enable_thinking":true}"#), None, &profile)
                .unwrap();

        assert_eq!(reasoning.as_deref(), Some("off"));
        assert_eq!(kwargs, None);
    }

    #[test]
    fn legacy_deepseek_reasoning_mode_migrates_to_auto() {
        let profile = ModelProfile::detect("Qwen3-8B-Q4_K_M.gguf");
        let (reasoning, _) =
            normalize_reasoning_configuration(None, Some("deepseek-legacy"), &profile).unwrap();
        assert_eq!(reasoning.as_deref(), Some("auto"));
    }

    #[test]
    fn unknown_reasoning_mode_is_rejected_before_launch() {
        let profile = ModelProfile::detect("Qwen3-8B-Q4_K_M.gguf");
        let error = normalize_reasoning_configuration(None, Some("mystery"), &profile)
            .expect_err("unknown mode must fail")
            .to_string();
        assert!(error.contains("expected on, off, or auto"));
    }

    #[test]
    fn parses_active_launch_sampling_defaults_with_last_value_winning() {
        let args = [
            "--temp",
            "0.7",
            "--top-p=0.8",
            "--top-k",
            "20",
            "--min-p",
            "0",
            "--presence-penalty",
            "1.5",
            "--repeat-penalty",
            "1",
            "--temp",
            "0.6",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();

        assert_eq!(
            sampling_defaults_from_args(&args),
            SamplingDefaults {
                temperature: Some(0.6),
                top_p: Some(0.8),
                top_k: Some(20),
                min_p: Some(0.0),
                presence_penalty: Some(1.5),
                repeat_penalty: Some(1.0),
            }
        );
    }

    #[test]
    fn finds_gemma4_mmproj_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp model dir");
        let model = dir.join("gemma-4-12B-it-Q4_K_M.gguf");
        let mmproj = dir.join("mmproj-gemma-4-12B-it-BF16.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        std::fs::write(&mmproj, b"").expect("write mmproj placeholder");

        let found = find_mmproj_for_model(&model).expect("mmproj should be found");
        assert_eq!(found.file_name(), mmproj.file_name());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_orcacyber_mmproj_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-orcacyber-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create OrcaCyber model dir");
        let model = dir.join("OrcaCyber-Nano-1.0-AI-Defense-Mix-15.7G.gguf");
        let mmproj = dir.join("mmproj-OrcaCyber-Nano-1.0-AI-Defense-F16.gguf");
        let unrelated_model = dir.join("unrelated-model-Q4_K_M.gguf");
        std::fs::write(&model, b"").expect("write OrcaCyber model placeholder");
        std::fs::write(&mmproj, b"").expect("write OrcaCyber mmproj placeholder");
        std::fs::write(&unrelated_model, b"").expect("write unrelated model placeholder");

        assert_eq!(find_mmproj_for_model(&model), Some(mmproj));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_official_tess_4_27b_mmproj_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-tess-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create Tess model dir");
        let model = dir.join("Tess-4-27B-Q4_K_M.gguf");
        let mmproj = dir.join("mmproj-Tess-4-27B-F16.gguf");
        std::fs::write(&model, b"").expect("write Tess model placeholder");
        std::fs::write(&mmproj, b"").expect("write Tess mmproj placeholder");

        assert_eq!(find_mmproj_for_model(&model), Some(mmproj));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_official_qwen3_8_27b_mmproj_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-qwen38-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create Qwen3.8 model dir");
        let model = dir.join("Qwen3.8-27B-Q4_K_M.gguf");
        let mmproj = dir.join("mmproj-Qwen3.8-27B-BF16.gguf");
        std::fs::write(&model, b"").expect("write Qwen3.8 model placeholder");
        std::fs::write(&mmproj, b"").expect("write Qwen3.8 mmproj placeholder");

        assert_eq!(find_mmproj_for_model(&model), Some(mmproj));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_qwen3_8_uncensored_vision_named_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-qwen38-uncensored-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create Qwen3.8 uncensored model dir");
        let model = dir.join("Qwen3.8-27B-Uncensored-Q4_K_M.gguf");
        let mmproj = dir.join("Qwen3.8-27B-Uncensored-vision-f16.gguf");
        std::fs::write(&model, b"").expect("write Qwen3.8 uncensored model placeholder");
        std::fs::write(&mmproj, b"").expect("write Qwen3.8 uncensored projector placeholder");

        assert_eq!(find_mmproj_for_model(&model), Some(mmproj));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_rvn_qwen3_8_colocated_projector() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-rvn-qwen38-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create RVN model dir");
        let model = dir.join("RVN-Q4_K_M-multilingual-mtp.gguf");
        let mmproj = dir.join("mmproj-Qwen3.8-27B-Q8_0.gguf");
        std::fs::write(&model, b"").expect("write RVN model placeholder");
        std::fs::write(&mmproj, b"").expect("write RVN projector placeholder");

        assert_eq!(find_mmproj_for_model(&model), Some(mmproj));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_dot_mmproj_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp model dir");
        let model = dir.join("Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved.Q4_K_S.gguf");
        let mmproj =
            dir.join("Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved.mmproj-f16.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        std::fs::write(&mmproj, b"").expect("write mmproj placeholder");

        let found = find_mmproj_for_model(&model).expect("dot mmproj should be found");
        assert_eq!(found.file_name(), mmproj.file_name());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_generic_mmproj_in_dedicated_model_directory() {
        let root = std::env::temp_dir().join(format!(
            "inference-bridge-generic-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        let dir = root.join("unsloth").join("Qwen3.6-27B-GGUF");
        std::fs::create_dir_all(&dir).expect("create model dir");
        let model = dir.join("Qwen3.6-27B-UD-IQ3_XXS.gguf");
        let mmproj = dir.join("mmproj-F32.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        std::fs::write(&mmproj, b"").expect("write mmproj placeholder");

        let found = find_mmproj_for_model(&model).expect("generic mmproj should be found");
        assert_eq!(found, mmproj);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn finds_huihui_model_named_mmproj_in_dedicated_directory() {
        let root = std::env::temp_dir().join(format!(
            "inference-bridge-huihui-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        let dir = root
            .join("huihui-ai")
            .join("Huihui-Qwen3.6-27B-abliterated-MTP-GGUF");
        std::fs::create_dir_all(&dir).expect("create Huihui model dir");
        let model = dir.join("Huihui-Qwen3.6-27B-abliterated-ggml-model-Q4_K.gguf");
        let mmproj = dir.join("mmproj-model-f16.gguf");
        std::fs::write(&model, b"").expect("write Huihui model placeholder");
        std::fs::write(&mmproj, b"").expect("write Huihui mmproj placeholder");

        assert_eq!(find_mmproj_for_model(&model), Some(mmproj));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ignores_generic_mmproj_in_ambiguous_mixed_directory() {
        let root = std::env::temp_dir().join(format!(
            "inference-bridge-ambiguous-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        let dir = root.join("publisher").join("mixed-models");
        std::fs::create_dir_all(&dir).expect("create mixed model dir");
        let qwen = dir.join("Qwen3.6-27B-Q4_K_M.gguf");
        let gemma = dir.join("gemma-4-12B-Q4_K_M.gguf");
        let mmproj = dir.join("mmproj-F32.gguf");
        std::fs::write(&qwen, b"").expect("write qwen placeholder");
        std::fs::write(&gemma, b"").expect("write gemma placeholder");
        std::fs::write(&mmproj, b"").expect("write mmproj placeholder");

        assert!(find_mmproj_for_model(&qwen).is_none());
        assert!(find_mmproj_for_model(&gemma).is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn finds_matching_mmproj_in_sibling_cache_repo() {
        let root = std::env::temp_dir().join(format!(
            "inference-bridge-cross-repo-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        let model_dir = root
            .join("mradermacher")
            .join("Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF");
        let projector_dir = root
            .join("llmfan46")
            .join("Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        std::fs::create_dir_all(&projector_dir).expect("create projector dir");
        let model =
            model_dir.join("Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved.Q4_K_M.gguf");
        let mmproj = projector_dir
            .join("Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved.mmproj-f16.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        std::fs::write(&mmproj, b"").expect("write mmproj placeholder");

        let found = find_mmproj_for_model(&model).expect("cross-repo mmproj should be found");
        assert_eq!(found, mmproj);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parses_real_load_progress_from_stderr() {
        // GPU-offload counter → real fraction in the 0.20–0.65 band.
        let p = parse_llama_load_progress("load_tensors: offloaded 49/49 layers to GPU").unwrap();
        assert!((p - 0.65).abs() < 1e-4, "got {p}");
        let half = parse_llama_load_progress("offloaded 24/48 layers to GPU").unwrap();
        assert!((half - 0.425).abs() < 1e-3, "got {half}");

        // Milestones are monotonic checkpoints.
        assert_eq!(
            parse_llama_load_progress(
                "load_tensors: loading model tensors, this can take a while..."
            ),
            Some(0.15)
        );
        assert_eq!(
            parse_llama_load_progress("main: server is listening on 127.0.0.1:8080"),
            Some(0.95)
        );

        // Explicit percentage if a build prints one.
        let pct = parse_llama_load_progress("loading: 50%").unwrap();
        assert!((pct - 0.525).abs() < 1e-3, "got {pct}");

        // Unrelated lines carry no signal.
        assert_eq!(
            parse_llama_load_progress("ggml_cuda_init: found 1 CUDA device"),
            None
        );
    }

    #[test]
    fn ignores_unrelated_mmproj_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-mmproj-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp model dir");
        let model = dir.join("gemma-4-12B-it-Q4_K_M.gguf");
        let mmproj = dir.join("mmproj-qwen2-vl-7B-BF16.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        std::fs::write(&mmproj, b"").expect("write mmproj placeholder");

        assert!(find_mmproj_for_model(&model).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn diffusion_gemma_preview_uses_diffusion_cli_runner() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-diffusion-preview-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("diffusiongemma-26B-A4B-it-Q4_K_M.gguf");
        let runner = dir.join(if cfg!(windows) {
            "llama-diffusion-cli.exe"
        } else {
            "llama-diffusion-cli"
        });
        std::fs::write(&model, b"").expect("write model placeholder");
        std::fs::write(&runner, b"").expect("write runner placeholder");

        let mut process = LlamaProcess::new();
        process.set_diffusion_cli_path(runner.clone());
        let preview = process
            .build_args_preview(&LaunchConfig {
                model_path: model.clone(),
                hf_repo: None,
                hf_file: None,
                context_size: None,
                gpu_layers: -1,
                threads: 0,
                threads_batch: 0,
                port: 8800,
                backend_preference: "auto".to_string(),
                batch_size: 0,
                ubatch_size: 0,
                flash_attn: true,
                use_mmap: true,
                use_mlock: false,
                cont_batching: true,
                parallel_slots: 1,
                main_gpu: 0,
                defrag_thold: 0.1,
                rope_freq_scale: 0.0,
                fit_mode: None,
                cache_ram_mb: None,
                slot_save_path: String::new(),
                cache_idle_slots: false,
                lora_paths: Vec::new(),
                lora_init_without_apply: true,
                ctxcp: None,
                use_jinja: false,
                reasoning_mode: None,
                reasoning_effort: None,
                reasoning_preserve: false,
                template_mode: "repo".to_string(),
                template_source: None,
                template_file: None,
                template_name: None,
                chat_template_kwargs_json: None,
                extra_args: vec![],
                kv_cache_precision: "auto".to_string(),
                cache_type_k: "q8_0".to_string(),
                cache_type_v: "q8_0".to_string(),
                kv_unified: true,
                no_warmup: false,
                ctx_shift: false,
                tensor_split: vec![],
                draft_model_path: String::new(),
                spec_type: String::new(),
                spec_draft_n_max: 0,
                draft_max_tokens: 0,
                draft_min_tokens: 0,
                draft_p_min: 0.0,
                diffusion_n_predict: 2048,
                diffusion_kv_cache: "auto".to_string(),
                diffusion_visual: true,
                diffusion_extra_args: vec!["--diffusion-max-steps".to_string(), "48".to_string()],
                attach_mmproj: true,
            })
            .expect("build diffusion preview");

        assert_eq!(preview.runtime, "diffusion-cli");
        assert_eq!(preview.server_path, runner.to_string_lossy());
        assert_eq!(preview.port, 0);
        assert!(preview
            .args
            .windows(2)
            .any(|pair| pair[0] == "-m" && pair[1] == model.to_string_lossy()));
        assert!(preview
            .args
            .windows(2)
            .any(|pair| pair[0] == "-ngl" && pair[1] == "999"));
        assert!(preview.args.contains(&"-cnv".to_string()));
        assert!(preview
            .args
            .windows(2)
            .any(|pair| pair[0] == "-n" && pair[1] == "2048"));
        assert!(preview
            .args
            .windows(2)
            .any(|pair| { pair[0] == "--diffusion-kv-cache" && pair[1] == "auto" }));
        assert!(preview.args.contains(&"--diffusion-visual".to_string()));
        assert!(preview
            .args
            .windows(2)
            .any(|pair| pair[0] == "--diffusion-max-steps" && pair[1] == "48"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn test_launch_config(model_path: std::path::PathBuf) -> LaunchConfig {
        LaunchConfig {
            model_path,
            hf_repo: None,
            hf_file: None,
            context_size: None,
            gpu_layers: -1,
            threads: 0,
            threads_batch: 0,
            port: 8800,
            backend_preference: "auto".to_string(),
            batch_size: 0,
            ubatch_size: 0,
            flash_attn: true,
            use_mmap: true,
            use_mlock: false,
            cont_batching: true,
            parallel_slots: 1,
            main_gpu: 0,
            defrag_thold: 0.1,
            rope_freq_scale: 0.0,
            fit_mode: None,
            cache_ram_mb: None,
            slot_save_path: String::new(),
            cache_idle_slots: false,
            lora_paths: Vec::new(),
            lora_init_without_apply: true,
            ctxcp: None,
            use_jinja: false,
            reasoning_mode: None,
            reasoning_effort: None,
            reasoning_preserve: false,
            template_mode: "repo".to_string(),
            template_source: None,
            template_file: None,
            template_name: None,
            chat_template_kwargs_json: None,
            extra_args: vec![],
            kv_cache_precision: "auto".to_string(),
            cache_type_k: "q8_0".to_string(),
            cache_type_v: "q8_0".to_string(),
            kv_unified: true,
            no_warmup: false,
            ctx_shift: false,
            tensor_split: vec![],
            draft_model_path: String::new(),
            spec_type: String::new(),
            spec_draft_n_max: 0,
            draft_max_tokens: 0,
            draft_min_tokens: 0,
            draft_p_min: 0.0,
            diffusion_n_predict: 2048,
            diffusion_kv_cache: "auto".to_string(),
            diffusion_visual: true,
            diffusion_extra_args: vec![],
            attach_mmproj: true,
        }
    }

    fn write_test_gguf(path: &std::path::Path, tensor_names: &[&str]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensor_names.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // no metadata entries
        for name in tensor_names {
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&1u32.to_le_bytes()); // n_dims
            bytes.extend_from_slice(&1u64.to_le_bytes()); // dimensions[0]
            bytes.extend_from_slice(&0u32.to_le_bytes()); // ggml tensor type
            bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor data offset
        }
        std::fs::write(path, bytes).expect("write test GGUF");
    }

    fn write_test_gguf_with_arch(path: &std::path::Path, architecture: &str) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // no tensors
        bytes.extend_from_slice(&1u64.to_le_bytes()); // one metadata entry
        let key = "general.architecture";
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key.as_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes()); // GGUF string
        bytes.extend_from_slice(&(architecture.len() as u64).to_le_bytes());
        bytes.extend_from_slice(architecture.as_bytes());
        std::fs::write(path, bytes).expect("write architecture test GGUF");
    }

    #[test]
    fn saved_effort_defaults_override_off_and_none_returns_to_direct_answers() {
        let dir = std::env::temp_dir().join(format!("ib-effort-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("Qwen3.8-27B.gguf");
        write_test_gguf_with_arch(&model, "qwen35");
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").unwrap();
        let mut process = LlamaProcess::new();
        process.set_server_path(server);
        let mut config = test_launch_config(model);
        config.reasoning_mode = Some("off".into());
        config.reasoning_effort = Some("low".into());
        let preview = process.build_args_preview(&config).unwrap();
        assert_eq!(preview.reasoning_mode.as_deref(), Some("on"));
        assert_eq!(preview.reasoning_effort.as_deref(), Some("low"));
        assert!(preview
            .args
            .windows(2)
            .any(|pair| pair == ["--reasoning-effort", "low"]));
        config.reasoning_effort = Some("none".into());
        let preview = process.build_args_preview(&config).unwrap();
        assert_eq!(preview.reasoning_mode.as_deref(), Some("off"));
        assert!(!preview.args.iter().any(|arg| arg == "--reasoning-effort"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn tess_qwen35_preview_defaults_to_reasoning_off_without_deprecated_kwargs() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-tess-reasoning-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Tess-4-27B-Q4_K_M.gguf");
        write_test_gguf_with_arch(&model, "qwen35");
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);
        let preview = process
            .build_args_preview(&test_launch_config(model))
            .expect("build Tess preview");

        assert_eq!(preview.reasoning_mode.as_deref(), Some("off"));
        let reasoning_index = preview
            .args
            .iter()
            .position(|arg| arg == "--reasoning")
            .expect("reasoning flag");
        assert_eq!(
            preview.args.get(reasoning_index + 1).map(String::as_str),
            Some("off")
        );
        assert_eq!(
            preview
                .args
                .iter()
                .filter(|arg| *arg == "--reasoning")
                .count(),
            1
        );
        assert!(!preview
            .args
            .iter()
            .any(|arg| arg == "--chat-template-kwargs"));
        assert!(!preview.args.iter().any(|arg| arg == "--defrag-thold"));
        assert_eq!(preview.spec_type, "");
        assert!(!preview.args.iter().any(|arg| arg == "--spec-type"));
        assert_eq!(preview.chat_template_kwargs_json, None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validates_missing_draft_model_before_launch() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-missing-draft-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("gemma-4-26B-A4B-it-QAT-Q4_0.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");

        let missing_draft = dir.join("missing-draft.gguf");
        let mut config = test_launch_config(model);
        config.draft_model_path = missing_draft.to_string_lossy().to_string();
        config.spec_type = "draft-mtp".to_string();

        let error = LlamaProcess::validate_launch_config(&config)
            .expect_err("missing draft model should fail validation")
            .to_string();

        assert!(error.contains("Draft model file does not exist"));
        assert!(error.contains("missing-draft.gguf"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen38_mtp_companion_must_match_generation_and_parameter_scale() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-qwen38-mtp-pair-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Qwen3.8-27B-Q4_K_M.gguf");
        let wrong_generation = dir.join("mtp-Qwen3.6-27B-Q4_0.gguf");
        let wrong_scale = dir.join("mtp-Qwen3.8-9B-Q4_0.gguf");
        let matching = dir.join("mtp-Qwen3.8-27B-Q4_0.gguf");
        for path in [&model, &wrong_generation, &wrong_scale, &matching] {
            std::fs::write(path, b"placeholder").expect("write placeholder");
        }

        let mut config = test_launch_config(model);
        config.spec_type = "draft-mtp".to_string();
        config.draft_model_path = wrong_generation.to_string_lossy().to_string();
        let error = LlamaProcess::validate_launch_config(&config)
            .expect_err("wrong Qwen generation must fail")
            .to_string();
        assert!(error.contains("exact Qwen3.8 MTP companion"));

        config.draft_model_path = wrong_scale.to_string_lossy().to_string();
        let error = LlamaProcess::validate_launch_config(&config)
            .expect_err("wrong parameter scale must fail")
            .to_string();
        assert!(error.contains("27B"));

        config.draft_model_path = matching.to_string_lossy().to_string();
        LlamaProcess::validate_launch_config(&config)
            .expect("matching Qwen3.8 MTP companion should pass");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn self_mtp_emits_spec_type_without_draft_model() {
        // A single MTP GGUF (no separate -md draft model) must still produce
        // --spec-type / --spec-draft-n-max, otherwise self-MTP never activates.
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-self-mtp-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf");
        write_test_gguf(&model, &["blk.64.nextn.shared_head_norm.weight"]);
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server.clone());

        let mut config = test_launch_config(model);
        config.spec_type = "draft-mtp".to_string();
        config.spec_draft_n_max = 3;
        // draft_model_path intentionally left empty (self-MTP).

        let preview = process
            .build_args_preview(&config)
            .expect("build self-MTP preview");

        assert!(
            preview
                .args
                .windows(2)
                .any(|pair| pair[0] == "--spec-type" && pair[1] == "draft-mtp"),
            "expected --spec-type draft-mtp, got {:?}",
            preview.args
        );
        assert!(
            preview
                .args
                .windows(2)
                .any(|pair| pair[0] == "--spec-draft-n-max" && pair[1] == "3"),
            "expected --spec-draft-n-max 3, got {:?}",
            preview.args
        );
        assert!(
            !preview.args.iter().any(|arg| arg == "-md"),
            "self-MTP must not emit a -md draft model, got {:?}",
            preview.args
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn embedded_mtp_tensors_auto_enable_orcacyber_derivative_without_filename_dependency() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-auto-mtp-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("OrcaCyber-Nano-1.0-AI-Defense-Mix-15.7G.gguf");
        write_test_gguf(&model, &["blk.40.nextn.shared_head_norm.weight"]);
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);

        let config = test_launch_config(model);
        let preview = process
            .build_args_preview(&config)
            .expect("build auto-MTP preview");

        assert!(!preview.args.iter().any(|arg| arg == "-md"));
        assert_eq!(preview.spec_type, "draft-mtp");
        assert_eq!(preview.spec_draft_n_max, 2);
        assert!(
            preview
                .args
                .windows(2)
                .any(|pair| pair[0] == "--spec-type" && pair[1] == "draft-mtp"),
            "expected auto --spec-type draft-mtp, got {:?}",
            preview.args
        );
        assert!(
            preview
                .args
                .windows(2)
                .any(|pair| pair[0] == "--spec-draft-n-max" && pair[1] == "2"),
            "expected auto --spec-draft-n-max 2, got {:?}",
            preview.args
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_disabled_spec_type_suppresses_auto_mtp() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-disabled-mtp-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Qwen3.8-27B-Q4_K_M.gguf");
        write_test_gguf(&model, &["blk.64.nextn.shared_head_norm.weight"]);
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);
        let mut config = test_launch_config(model);
        config.spec_type = "disabled".to_string();

        let preview = process
            .build_args_preview(&config)
            .expect("build no-speculation preview");
        assert!(preview.spec_type.is_empty());
        assert_eq!(preview.spec_draft_n_max, 0);
        assert!(!preview.args.iter().any(|arg| arg == "--spec-type"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_mtp_filename_does_not_emit_spec_flags_when_blank() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-non-mtp-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("gemma-4-26B-A4B-it-QAT-Q4_0.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);

        let config = test_launch_config(model);
        let preview = process
            .build_args_preview(&config)
            .expect("build non-MTP preview");

        assert_eq!(preview.spec_type, "");
        assert_eq!(preview.spec_draft_n_max, 0);
        assert!(
            !preview.args.iter().any(|arg| arg == "--spec-type"),
            "non-MTP model should not emit speculative flags, got {:?}",
            preview.args
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mtp_parent_and_repo_names_do_not_enable_speculation_for_regular_gguf() {
        let dir = std::env::temp_dir()
            .join(format!(
                "inference-bridge-false-mtp-parent-test-{}",
                uuid::Uuid::new_v4()
            ))
            .join("Gemma4-Balanced-MTP");
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Gemma4-Balanced-Q4_K_M.gguf");
        write_test_gguf(&model, &["blk.0.attn_q.weight"]);
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);

        let mut config = test_launch_config(model);
        config.hf_repo = Some("publisher/Gemma4-Balanced-MTP".to_string());
        config.hf_file = Some("Gemma4-Balanced-MTP-Q4_K_M.gguf".to_string());
        let preview = process
            .build_args_preview(&config)
            .expect("build regular GGUF preview");

        assert_eq!(preview.spec_type, "");
        assert_eq!(preview.spec_draft_n_max, 0);
        assert!(
            !preview.args.iter().any(|arg| arg == "--spec-type"),
            "directory/repository naming must not enable MTP, got {:?}",
            preview.args
        );

        let _ = std::fs::remove_dir_all(dir.parent().expect("test parent"));
    }

    #[test]
    fn explicit_self_mtp_rejects_regular_gguf_before_launch() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-incompatible-self-mtp-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Gemma4-Balanced-Q4_K_M.gguf");
        write_test_gguf(&model, &["blk.0.attn_q.weight"]);

        let mut config = test_launch_config(model);
        config.spec_type = "draft-mtp".to_string();
        let error = LlamaProcess::validate_launch_config(&config)
            .expect_err("regular GGUF must reject self-MTP")
            .to_string();

        assert!(error.contains("does not contain MTP prediction-head tensors"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reasoning_preserve_emits_llama_server_flag() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-reasoning-preserve-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Qwen3.6-27B-Q4_K_M.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);

        let mut config = test_launch_config(model);
        config.reasoning_preserve = true;

        let preview = process
            .build_args_preview(&config)
            .expect("build reasoning preserve preview");

        assert!(
            preview.args.contains(&"--reasoning-preserve".to_string()),
            "expected --reasoning-preserve, got {:?}",
            preview.args
        );
        assert!(preview.reasoning_preserve);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persistent_slots_and_loras_emit_current_llama_server_flags() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-slot-lora-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Qwen3.8-27B-Q4_K_M.gguf");
        let adapter = dir.join("coding-lora.gguf");
        let slots = dir.join("slots");
        let server = dir.join("llama-server.exe");
        std::fs::write(&model, b"").expect("write model placeholder");
        std::fs::write(&adapter, b"").expect("write adapter placeholder");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);
        let mut config = test_launch_config(model);
        config.slot_save_path = slots.to_string_lossy().to_string();
        config.cache_idle_slots = true;
        config.lora_paths = vec![adapter.to_string_lossy().to_string()];
        config.lora_init_without_apply = true;

        let preview = process
            .build_args_preview(&config)
            .expect("build persistent-session preview");
        assert!(preview.args.contains(&"--slot-save-path".to_string()));
        assert!(preview.args.contains(&"--cache-idle-slots".to_string()));
        assert!(preview.args.contains(&"--lora".to_string()));
        assert!(preview
            .args
            .contains(&"--lora-init-without-apply".to_string()));
        assert_eq!(preview.slot_save_path, slots.to_string_lossy());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fresh_reasoning_emits_negative_preserve_flag() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-no-reasoning-preserve-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Qwen3.8-27B-Q4_K_M.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);

        let mut config = test_launch_config(model);
        config.reasoning_preserve = false;

        let preview = process
            .build_args_preview(&config)
            .expect("build fresh-reasoning preview");

        assert!(
            preview
                .args
                .contains(&"--no-reasoning-preserve".to_string()),
            "expected --no-reasoning-preserve, got {:?}",
            preview.args
        );
        assert!(!preview.reasoning_preserve);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dflash_emits_spec_type_with_draft_model() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-dflash-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Qwen3.6-27B-Q4_K_M.gguf");
        let draft = dir.join("Qwen3.6-27B-DFlash-draft.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        std::fs::write(&draft, b"").expect("write draft placeholder");
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);

        let mut config = test_launch_config(model);
        config.draft_model_path = draft.to_string_lossy().to_string();
        config.spec_type = "draft-dflash".to_string();
        config.spec_draft_n_max = 8;

        let preview = process
            .build_args_preview(&config)
            .expect("build DFlash preview");

        assert!(
            preview
                .args
                .windows(2)
                .any(|pair| pair[0] == "-md" && pair[1] == draft.to_string_lossy()),
            "expected -md draft model, got {:?}",
            preview.args
        );
        assert!(
            preview
                .args
                .windows(2)
                .any(|pair| pair[0] == "--spec-type" && pair[1] == "draft-dflash"),
            "expected --spec-type draft-dflash, got {:?}",
            preview.args
        );
        assert!(
            preview
                .args
                .windows(2)
                .any(|pair| pair[0] == "--spec-draft-n-max" && pair[1] == "8"),
            "expected --spec-draft-n-max 8, got {:?}",
            preview.args
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_external_draft_settings_emit_current_speculative_flags() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-draft-flag-migration-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Qwen3.6-27B-Q4_K_M.gguf");
        let draft = dir.join("Qwen3.6-27B-DFlash-draft.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");
        std::fs::write(&draft, b"").expect("write draft placeholder");
        let server = dir.join("llama-server.exe");
        std::fs::write(&server, b"").expect("write server placeholder");

        let mut process = LlamaProcess::new();
        process.set_server_path(server);

        let mut config = test_launch_config(model);
        config.draft_model_path = draft.to_string_lossy().to_string();
        config.spec_type = "draft-dflash".to_string();
        config.draft_max_tokens = 7;
        config.draft_min_tokens = 2;
        config.draft_p_min = 0.75;

        let preview = process
            .build_args_preview(&config)
            .expect("build migrated draft preview");

        for (flag, value) in [
            ("--spec-draft-n-max", "7"),
            ("--spec-draft-n-min", "2"),
            ("--spec-draft-p-min", "0.7500"),
        ] {
            assert!(
                preview
                    .args
                    .windows(2)
                    .any(|pair| pair[0] == flag && pair[1] == value),
                "expected {flag} {value}, got {:?}",
                preview.args
            );
        }
        assert!(!preview.args.iter().any(|arg| matches!(
            arg.as_str(),
            "--draft-max" | "--draft-min" | "--draft-p-min"
        )));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dflash_requires_draft_model_path() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-dflash-missing-draft-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let model = dir.join("Qwen3.6-27B-Q4_K_M.gguf");
        std::fs::write(&model, b"").expect("write model placeholder");

        let mut config = test_launch_config(model);
        config.spec_type = "draft-dflash".to_string();

        let error = LlamaProcess::validate_launch_config(&config)
            .expect_err("DFlash without a draft model should fail")
            .to_string();

        assert!(error.contains("DFlash speculative decoding requires a draft model path"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Process state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum ProcessState {
    Idle,
    Starting,
    Running,
    Stopping,
    Error,
}

/// Configuration for launching llama-server.
#[derive(Debug, Clone)]
pub struct LaunchConfig {
    pub model_path: PathBuf,
    pub hf_repo: Option<String>,
    pub hf_file: Option<String>,
    /// When `None`, llama-server uses the model's native context window.
    pub context_size: Option<u32>,
    pub gpu_layers: i32,
    pub threads: u32,
    pub threads_batch: u32,
    pub port: u16,
    pub backend_preference: String,
    pub batch_size: u32,
    pub ubatch_size: u32,
    pub flash_attn: bool,
    pub use_mmap: bool,
    pub use_mlock: bool,
    pub cont_batching: bool,
    pub parallel_slots: u32,
    pub main_gpu: i32,
    pub defrag_thold: f32,
    pub rope_freq_scale: f32,
    pub fit_mode: Option<String>,
    pub cache_ram_mb: Option<u32>,
    pub slot_save_path: String,
    pub cache_idle_slots: bool,
    pub lora_paths: Vec<String>,
    pub lora_init_without_apply: bool,
    pub ctxcp: Option<u32>,
    pub use_jinja: bool,
    pub reasoning_mode: Option<String>,
    pub reasoning_effort: Option<String>,
    pub reasoning_preserve: bool,
    pub template_mode: String,
    pub template_source: Option<String>,
    pub template_file: Option<PathBuf>,
    pub template_name: Option<String>,
    pub chat_template_kwargs_json: Option<String>,
    pub extra_args: Vec<String>,
    pub kv_cache_precision: String,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub kv_unified: bool,
    pub no_warmup: bool,
    pub ctx_shift: bool,
    pub tensor_split: Vec<f32>,
    /// Draft model path for speculative decoding (-md). Empty = disabled.
    pub draft_model_path: String,
    pub spec_type: String,
    pub spec_draft_n_max: u32,
    pub draft_max_tokens: u32,
    pub draft_min_tokens: u32,
    pub draft_p_min: f32,
    pub diffusion_n_predict: u32,
    pub diffusion_kv_cache: String,
    pub diffusion_visual: bool,
    pub diffusion_extra_args: Vec<String>,
    pub attach_mmproj: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LaunchPreview {
    pub reasoning_effort_levels: Vec<String>,
    pub runtime: String,
    pub server_path: String,
    pub model_path: String,
    pub hf_repo: Option<String>,
    pub hf_file: Option<String>,
    pub mmproj_path: Option<String>,
    pub backend_preference: String,
    /// Actual context size: either explicitly requested or discovered from server after launch.
    pub context_size: Option<u32>,
    pub port: u16,
    pub parallel_slots: u32,
    pub fit_mode: Option<String>,
    pub cache_ram_mb: Option<u32>,
    pub slot_save_path: String,
    pub cache_idle_slots: bool,
    pub lora_paths: Vec<String>,
    pub lora_init_without_apply: bool,
    pub ctxcp: Option<u32>,
    pub use_mmap: bool,
    pub use_mlock: bool,
    pub use_jinja: bool,
    pub reasoning_mode: Option<String>,
    pub reasoning_effort: Option<String>,
    pub reasoning_preserve: bool,
    pub template_mode: String,
    pub template_source: Option<String>,
    pub template_path: Option<String>,
    pub template_name: Option<String>,
    pub chat_template_kwargs_json: Option<String>,
    #[serde(default = "default_kv_cache_precision")]
    pub kv_cache_precision: String,
    #[serde(default)]
    pub cache_type_k: Option<String>,
    #[serde(default)]
    pub cache_type_v: Option<String>,
    pub draft_model_path: String,
    pub spec_type: String,
    pub spec_draft_n_max: u32,
    pub draft_max_tokens: u32,
    pub draft_min_tokens: u32,
    pub draft_p_min: f32,
    /// Sampler defaults selected for this active launch. Request-time callers
    /// use these when a client omits the corresponding value.
    #[serde(default)]
    pub sampling_defaults: SamplingDefaults,
    pub args: Vec<String>,
}

fn default_kv_cache_precision() -> String {
    "auto".to_string()
}

#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repeat_penalty: Option<f32>,
}

/// Batching window for `llama-server-log` GUI events.
const LOG_BATCH_INTERVAL: Duration = Duration::from_millis(200);
/// Max lines buffered per batch; older lines are dropped from the GUI event
/// (they remain in tracing and the stderr ring).
const LOG_BATCH_MAX_LINES: usize = 2_000;

/// A validated launch with its argument preview and (optional) reserved port,
/// produced off-lock by `LlamaProcess::prepare_launch`.
pub struct PreparedLaunch {
    config: LaunchConfig,
    preview: LaunchPreview,
    port_reservation: Option<std::net::TcpListener>,
}

impl PreparedLaunch {
    pub fn port(&self) -> u16 {
        self.config.port
    }
}

/// Resources extracted from a live LlamaProcess for async shutdown outside the AppState lock.
/// Produced by `LlamaProcess::begin_shutdown()`; consumed by `PendingShutdown::complete()`.
pub struct PendingShutdown {
    child: Child,
    port: u16,
    pid: Option<u32>,
    io_tasks: Vec<JoinHandle<()>>,
    detected_backend: Arc<TokioMutex<Option<String>>>,
    stderr_lines: Arc<TokioMutex<VecDeque<String>>>,
    load_progress: Arc<TokioMutex<Option<f32>>>,
}

impl PendingShutdown {
    /// Perform the slow async portion of shutdown (HTTP graceful stop, kill, port-release
    /// wait) without holding the AppState write lock.
    pub async fn complete(mut self) {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()
            .unwrap_or_default();
        let shutdown_url = format!("http://127.0.0.1:{}/shutdown", self.port);
        let _ = client.post(&shutdown_url).send().await;

        if terminate_child_after_grace(&mut self.child, Duration::from_secs(2)).await {
            tracing::info!(pid = ?self.pid, "llama-server exited gracefully");
        } else {
            tracing::warn!(pid = ?self.pid, "llama-server did not exit gracefully and was force-killed");
        }
        // No PID-based kill after the child has been reaped: the PID may
        // already belong to an unrelated process. The process tree is killed
        // inside `terminate_child_after_grace` while the handle is still open.

        *self.detected_backend.lock().await = None;
        self.stderr_lines.lock().await.clear();
        *self.load_progress.lock().await = None;

        for handle in self.io_tasks.drain(..) {
            handle.abort();
        }

        if !LlamaProcess::wait_for_port_release(self.port, Duration::from_millis(1500)).await {
            tracing::warn!(
                port = self.port,
                "llama-server port remained occupied after shutdown"
            );
        }
    }
}

/// Return true for a graceful exit and false when the child exceeded the grace
/// period and had to be killed. Always reaps the child before returning.
async fn terminate_child_after_grace(child: &mut Child, grace: Duration) -> bool {
    match tokio::time::timeout(grace, child.wait()).await {
        Ok(_) => true,
        Err(_) => {
            // The child is still running and unreaped, so its PID cannot have
            // been reused yet: kill its whole tree first, then the child.
            if let Some(pid) = child.id() {
                let _ =
                    tokio::task::spawn_blocking(move || LlamaProcess::force_kill_process_tree(pid))
                        .await;
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
            false
        }
    }
}

#[cfg(test)]
mod lifecycle_regression_tests {
    use super::{terminate_child_after_grace, LlamaProcess};
    use std::time::Duration;

    #[tokio::test]
    async fn delayed_port_release_is_observed_before_deadline() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind test port");
        let port = listener.local_addr().expect("local addr").port();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            drop(listener);
        });
        assert!(LlamaProcess::wait_for_port_release(port, Duration::from_secs(2)).await);
    }

    #[tokio::test]
    async fn occupied_port_reports_failure_instead_of_silent_success() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind test port");
        let port = listener.local_addr().expect("local addr").port();
        assert!(!LlamaProcess::wait_for_port_release(port, Duration::from_millis(180)).await);
        drop(listener);
        assert!(LlamaProcess::wait_for_port_release(port, Duration::from_secs(1)).await);
    }

    #[tokio::test]
    async fn slow_child_is_force_killed_and_reaped_without_a_ghost() {
        #[cfg(windows)]
        let mut child = {
            let mut command = tokio::process::Command::new("powershell.exe");
            command.args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Start-Sleep -Seconds 30",
            ]);
            command.creation_flags(0x08000000);
            command.spawn().expect("spawn slow child")
        };
        #[cfg(not(windows))]
        let mut child = tokio::process::Command::new("sh")
            .args(["-c", "sleep 30"])
            .spawn()
            .expect("spawn slow child");

        assert!(!terminate_child_after_grace(&mut child, Duration::from_millis(100)).await);
        assert!(child.try_wait().expect("child state").is_some());
    }
}

/// Manages the llama-server child process.
pub struct LlamaProcess {
    child: Option<Child>,
    state: ProcessState,
    llama_server_path: Option<PathBuf>,
    llama_diffusion_cli_path: Option<PathBuf>,
    current_model: Option<String>,
    current_pid: Option<u32>,
    current_port: u16,
    crash_count: u32,
    last_exit_status: Option<String>,
    state_tx: watch::Sender<ProcessState>,
    state_rx: watch::Receiver<ProcessState>,
    /// GPU backend detected from server stderr (e.g. "CUDA", "Vulkan", "CPU").
    detected_backend: Arc<TokioMutex<Option<String>>>,
    /// Recent stderr lines captured from llama-server (ring buffer for crash diagnostics).
    stderr_lines: Arc<TokioMutex<VecDeque<String>>>,
    /// Handles for background I/O reader tasks — aborted on shutdown to prevent leaks.
    io_tasks: Vec<JoinHandle<()>>,
    /// GPU KV allocations reported by the current server, including its draft context.
    cuda_kv_mib: Arc<AtomicU64>,
    /// App handle for pushing live GUI events (llama-server output + state
    /// changes) so the UI updates in real time instead of polling.
    app_handle: Option<tauri::AppHandle>,
    /// Real load progress (0.0–1.0) parsed from llama-server stderr during the
    /// current launch. Monotonic; reset to `None` on each launch/shutdown.
    load_progress: Arc<TokioMutex<Option<f32>>>,
    /// Crash watchdog channel; receives `launch_id` when stderr hits EOF.
    exit_notifier: Option<tokio::sync::mpsc::UnboundedSender<u64>>,
    launch_id: u64,
}

fn cuda_kv_buffer_mib(line: &str) -> Option<u64> {
    let (device, size) = line.split_once(" KV buffer size =")?;
    if !device.contains("llama_kv_cache") {
        return None;
    }
    let index = device.split_whitespace().last()?.strip_prefix("CUDA")?;
    index.parse::<u32>().ok()?;
    let mut parts = size.split_whitespace();
    let mib: f64 = parts.next()?.parse().ok()?;
    (parts.next()? == "MiB" && mib.is_finite() && mib > 0.0).then(|| mib.ceil() as u64)
}

#[cfg(test)]
#[test]
fn only_cuda_kv_buffers_count_toward_context_growth() {
    assert_eq!(
        cuda_kv_buffer_mib("llama_kv_cache:        CUDA0 KV buffer size =   552.50 MiB"),
        Some(553)
    );
    assert_eq!(
        cuda_kv_buffer_mib("llama_kv_cache:        CUDA1 KV buffer size =    34.00 MiB"),
        Some(34)
    );
    assert_eq!(
        cuda_kv_buffer_mib("llama_kv_cache:          CPU KV buffer size =    34.00 MiB"),
        None
    );
    assert_eq!(
        cuda_kv_buffer_mib("llama_context:        CUDA0 compute buffer size =    78.00 MiB"),
        None
    );
    assert_eq!(
        cuda_kv_buffer_mib("llama_kv_cache:        CUDA0 KV buffer size = NaN MiB"),
        None
    );
}

/// Parse a coarse load-progress fraction (0.0–1.0) from a single llama-server
/// stderr line, or `None` if the line carries no progress signal.
///
/// llama.cpp doesn't print a continuous percentage during mmap loads, so we map
/// its stable milestone lines to checkpoints and extract a real fraction from
/// the GPU-offload counter (`offloaded X/Y layers`) — the slow part of a load.
/// Callers keep the maximum so the reported progress is monotonic.
pub fn parse_llama_load_progress(line: &str) -> Option<f32> {
    let lower = line.to_lowercase();

    // Real sub-progress during GPU offload, e.g. "offloaded 33/49 layers to GPU".
    if let Some(rest) = lower.split("offloaded ").nth(1) {
        if let Some(frac) = rest.split(" layers").next() {
            if let Some((done, total)) = frac.split_once('/') {
                if let (Ok(done), Ok(total)) =
                    (done.trim().parse::<f32>(), total.trim().parse::<f32>())
                {
                    if total > 0.0 {
                        return Some(0.20 + 0.45 * (done / total).clamp(0.0, 1.0));
                    }
                }
            }
        }
    }

    // Explicit percentage if a build happens to print one (e.g. "... 42%").
    if let Some(pct) = extract_trailing_percent(&lower) {
        return Some(0.10 + 0.85 * (pct / 100.0).clamp(0.0, 1.0));
    }

    // Stable milestone lines → coarse checkpoints.
    let checkpoint = if lower.contains("loading model tensors") {
        0.15
    } else if lower.contains("model buffer size") {
        0.68
    } else if lower.contains("kv cache") || lower.contains("kv self size") {
        0.82
    } else if lower.contains("warming up") || lower.contains("warmup") {
        0.90
    } else if lower.contains("model loaded")
        || lower.contains("server is listening")
        || lower.contains("starting the main loop")
    {
        0.95
    } else {
        return None;
    };
    Some(checkpoint)
}

/// Extract a number immediately preceding a `%` sign, e.g. `"42%"` → `42.0`.
fn extract_trailing_percent(s: &str) -> Option<f32> {
    let pos = s.find('%')?;
    let bytes = s.as_bytes();
    let mut start = pos;
    while start > 0 {
        let c = bytes[start - 1];
        if c.is_ascii_digit() || c == b'.' {
            start -= 1;
        } else {
            break;
        }
    }
    let token = s[start..pos].trim_matches('.');
    if token.is_empty() {
        return None;
    }
    token.parse::<f32>().ok()
}

impl LlamaProcess {
    async fn wait_for_port_release(port: u16, timeout: Duration) -> bool {
        let started = std::time::Instant::now();
        while started.elapsed() < timeout {
            if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        false
    }

    pub fn validate_launch_config(config: &LaunchConfig) -> anyhow::Result<()> {
        if config.hf_repo.as_deref().unwrap_or("").trim().is_empty() && !config.model_path.exists()
        {
            anyhow::bail!("Model file does not exist: {}", config.model_path.display());
        }
        let draft_model_path = config.draft_model_path.trim();
        let spec_type = config.spec_type.trim().to_ascii_lowercase();
        if spec_type == "draft-dflash" && draft_model_path.is_empty() {
            anyhow::bail!("DFlash speculative decoding requires a draft model path (-md)");
        }
        if spec_type == DEFAULT_SELF_MTP_SPEC_TYPE
            && draft_model_path.is_empty()
            && config.model_path.is_file()
            && !crate::models::gguf::has_mtp_tensors(&config.model_path)
        {
            anyhow::bail!(
                "Self-MTP speculative decoding was requested, but this GGUF does not contain MTP prediction-head tensors. Disable speculative decoding or choose a native MTP-preserved GGUF"
            );
        }
        if !draft_model_path.is_empty() {
            let draft_path = Path::new(draft_model_path);
            if !draft_path.exists() {
                anyhow::bail!("Draft model file does not exist: {}", draft_path.display());
            }
            if !draft_path.is_file() {
                anyhow::bail!("Draft model path is not a file: {}", draft_path.display());
            }
            if spec_type == DEFAULT_SELF_MTP_SPEC_TYPE {
                validate_mtp_companion_pair(&config.model_path, draft_path)?;
            }
        }
        if config.context_size == Some(0) {
            anyhow::bail!("Context size must be greater than 0 when specified");
        }
        if config.parallel_slots == 0 {
            anyhow::bail!("Parallel slots must be at least 1");
        }
        // port == 0 is valid: means "auto-assign a free ephemeral port at launch time"
        if config.main_gpu < 0 {
            anyhow::bail!("Main GPU index cannot be negative");
        }
        if config.defrag_thold < 0.0 {
            anyhow::bail!("Defrag threshold cannot be negative");
        }
        if config.rope_freq_scale < 0.0 {
            anyhow::bail!("RoPE frequency scale cannot be negative");
        }
        if let Some(cache_ram_mb) = config.cache_ram_mb {
            if cache_ram_mb == 0 {
                anyhow::bail!("cache_ram_mb must be greater than 0 when specified");
            }
        }
        if let Some(ctxcp) = config.ctxcp {
            if ctxcp == 0 {
                anyhow::bail!("ctxcp must be greater than 0 when specified");
            }
        }
        resolve_kv_cache_types(
            &config.kv_cache_precision,
            &config.cache_type_k,
            &config.cache_type_v,
        )?;
        Ok(())
    }

    pub fn build_args_preview(&self, config: &LaunchConfig) -> anyhow::Result<LaunchPreview> {
        Self::validate_launch_config(config)?;

        let profile_name = format!(
            "{} {} {}",
            config.model_path.to_string_lossy(),
            config.hf_repo.as_deref().unwrap_or_default(),
            config.hf_file.as_deref().unwrap_or_default()
        );
        let model_metadata = crate::models::gguf::read_gguf_meta_cached(&config.model_path);
        let architecture = model_metadata
            .as_ref()
            .and_then(|metadata| metadata.architecture.as_deref());
        let profile = crate::models::overrides::detect_effective_profile_with_arch(
            &profile_name,
            architecture,
        );

        if matches!(profile.family, ModelFamily::DiffusionGemma) {
            return self.build_diffusion_args_preview(config);
        }

        let server_path = self
            .find_server_binary_with_preference(&config.backend_preference)
            .ok_or_else(|| anyhow::anyhow!("llama-server binary not found"))?;
        let flag_support = detect_llama_flag_support(Some(&server_path));
        let supports_load_mode = flag_support
            .supported_flags
            .iter()
            .any(|flag| flag == "--load-mode");
        let supports_mmap_mlock_mode = flag_support.supports_mmap_mlock_mode;

        // Sidecar discovery is deliberately independent of filename/profile
        // heuristics. Derivative names such as Tess do not advertise `vision`
        // even though their qwen35 GGUF is multimodal.
        let mmproj_path = if config.attach_mmproj {
            find_mmproj_for_model(&config.model_path)
        } else {
            None
        };

        let reasoning_effort = config
            .reasoning_effort
            .as_deref()
            .filter(|value| !value.is_empty());
        if let Some(effort) = reasoning_effort {
            crate::engine::reasoning::validate(effort).map_err(anyhow::Error::msg)?;
        }
        let (mut reasoning_mode, chat_template_kwargs_json) = normalize_reasoning_configuration(
            config.chat_template_kwargs_json.as_deref(),
            config.reasoning_mode.as_deref(),
            &profile,
        )?;
        let (kv_cache_precision, cache_type_k, cache_type_v) = resolve_kv_cache_types(
            &config.kv_cache_precision,
            &config.cache_type_k,
            &config.cache_type_v,
        )?;
        if (cache_type_k.as_deref() == Some("f8_e4m3")
            || cache_type_v.as_deref() == Some("f8_e4m3"))
            && flag_support.checked
            && !flag_support.supports_fp8_cache
        {
            anyhow::bail!(
                "The configured llama.cpp runtime does not advertise FP8 (f8_e4m3) KV cache support. Update the runtime or choose another cache precision."
            );
        }
        let extra_args = strip_cache_type_args(&config.extra_args);

        let mut args = vec![];

        if let Some(hf_repo) = config
            .hf_repo
            .as_ref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("-hf".to_string());
            let hf_ref = match config
                .hf_file
                .as_ref()
                .filter(|value| !value.trim().is_empty())
            {
                Some(file) => format!("{hf_repo}:{file}"),
                None => hf_repo.clone(),
            };
            args.push(hf_ref);
        } else {
            args.push("--model".to_string());
            args.push(config.model_path.to_string_lossy().to_string());
        }

        args.extend([
            "--port".to_string(),
            config.port.to_string(),
            "--parallel".to_string(),
            config.parallel_slots.max(1).to_string(),
            "--slots".to_string(),
        ]);

        // Only pass --ctx-size when explicitly specified; otherwise let
        // llama-server use the model's native context window.
        if let Some(ctx) = config.context_size {
            args.push("--ctx-size".to_string());
            args.push(ctx.to_string());
        }

        if let Some(mmproj) = &mmproj_path {
            args.push("--mmproj".to_string());
            args.push(mmproj.to_string_lossy().to_string());
        }
        if let Some(fit_mode) = config
            .fit_mode
            .as_ref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--fit".to_string());
            args.push(fit_mode.clone());
        }
        if let Some(cache_ram_mb) = config.cache_ram_mb {
            args.push("--cache-ram".to_string());
            args.push(cache_ram_mb.to_string());
        }
        if !config.slot_save_path.trim().is_empty() {
            args.push("--slot-save-path".to_string());
            args.push(config.slot_save_path.trim().to_string());
        }
        if config.cache_idle_slots {
            args.push("--cache-idle-slots".to_string());
        }
        for lora_path in config
            .lora_paths
            .iter()
            .filter(|path| !path.trim().is_empty())
        {
            args.push("--lora".to_string());
            args.push(lora_path.trim().to_string());
        }
        if !config.lora_paths.is_empty() && config.lora_init_without_apply {
            args.push("--lora-init-without-apply".to_string());
        }
        if let Some(ctxcp) = config.ctxcp {
            args.push("-ctxcp".to_string());
            args.push(ctxcp.to_string());
        }
        if config.use_jinja {
            args.push("--jinja".to_string());
        }
        if let Some(effort) = reasoning_effort {
            reasoning_mode = Some(if effort == "none" { "off" } else { "on" }.into());
        }
        if let Some(effort) = reasoning_effort.filter(|effort| *effort != "none") {
            args.extend(["--reasoning-effort".to_string(), effort.to_string()]);
        }
        if let Some(reasoning_mode) = reasoning_mode.as_ref() {
            args.push("--reasoning".to_string());
            args.push(reasoning_mode.clone());
        }
        // llama.cpp v0.4.1 enables reasoning preservation by default. Always
        // emit the selected polarity so IB's "Fresh each turn" setting remains
        // truthful on new runtimes while older compatible builds keep the same
        // explicit behavior.
        args.push(if config.reasoning_preserve {
            "--reasoning-preserve".to_string()
        } else {
            "--no-reasoning-preserve".to_string()
        });
        if let Some(template_name) = config
            .template_name
            .as_ref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--chat-template".to_string());
            args.push(template_name.clone());
        }
        if let Some(template_file) = config.template_file.as_ref() {
            args.push("--chat-template-file".to_string());
            args.push(template_file.to_string_lossy().to_string());
        }
        if let Some(kwargs_json) = chat_template_kwargs_json
            .as_ref()
            .filter(|value| !value.trim().is_empty())
        {
            args.push("--chat-template-kwargs".to_string());
            args.push(kwargs_json.clone());
        }

        if config.gpu_layers != 0 {
            args.push("--n-gpu-layers".to_string());
            args.push(if config.gpu_layers < 0 {
                "999".to_string()
            } else {
                config.gpu_layers.to_string()
            });
        }
        if config.threads > 0 {
            args.push("--threads".to_string());
            args.push(config.threads.to_string());
        }
        if config.threads_batch > 0 {
            args.push("--threads-batch".to_string());
            args.push(config.threads_batch.to_string());
        }
        if config.batch_size > 0 {
            args.push("--batch-size".to_string());
            args.push(config.batch_size.to_string());
        }
        if config.ubatch_size > 0 {
            args.push("--ubatch-size".to_string());
            args.push(config.ubatch_size.to_string());
        }
        if config.flash_attn {
            args.push("--flash-attn".to_string());
            args.push("on".to_string());
        }
        append_model_load_mode_args(
            &mut args,
            config.use_mmap,
            config.use_mlock,
            supports_load_mode,
            supports_mmap_mlock_mode,
        );
        if config.cont_batching {
            args.push("--cont-batching".to_string());
        }
        if config.main_gpu != 0 {
            args.push("--main-gpu".to_string());
            args.push(config.main_gpu.to_string());
        }
        // Recent llama.cpp builds no longer require --defrag-thold and emit a
        // deprecation warning when it is supplied. Keep the persisted field
        // readable for backwards-compatible settings files, but deliberately
        // do not forward it to the server.
        if config.rope_freq_scale > 0.0 {
            args.push("--rope-freq-scale".to_string());
            args.push(format!("{:.6}", config.rope_freq_scale));
        }
        append_resolved_kv_cache_args(&mut args, cache_type_k.as_deref(), cache_type_v.as_deref());
        if config.kv_unified {
            args.push("--kv-unified".to_string());
        }
        if config.no_warmup {
            args.push("--no-warmup".to_string());
        }
        if config.ctx_shift {
            args.push("--ctx-shift".to_string());
        }
        if !config.tensor_split.is_empty() {
            args.push("--tensor-split".to_string());
            args.push(
                config
                    .tensor_split
                    .iter()
                    .map(|v| format!("{v}"))
                    .collect::<Vec<_>>()
                    .join(","),
            );
        }
        // A separate draft model (-md) enables traditional, draft-model-based
        // speculative decoding. This is OPTIONAL: self-MTP (e.g. draft-mtp on a
        // Qwen3.6-27B-MTP GGUF) drafts from the main model's own MTP heads and
        // needs no -md at all.
        let has_draft_model = !config.draft_model_path.is_empty();
        if has_draft_model {
            args.push("-md".to_string());
            args.push(config.draft_model_path.clone());
        }
        // --spec-type drives BOTH self-MTP (no draft model) and draft-model modes.
        // It must be emitted whenever a spec type is configured, independent of -md,
        // otherwise self-MTP never activates. --spec-draft-n-max pairs with it.
        let supports_self_mtp = launch_config_supports_self_mtp(config);
        let spec_type = effective_spec_type(config, supports_self_mtp);
        let spec_draft_n_max = spec_type
            .as_deref()
            .map(|spec_type| effective_spec_draft_n_max(config, spec_type, supports_self_mtp))
            .unwrap_or(0);

        if let Some(spec_type) = spec_type.as_deref() {
            args.push("--spec-type".to_string());
            args.push(spec_type.to_string());
            if spec_draft_n_max > 0 {
                args.push(
                    preferred_speculative_flag(&flag_support, "--spec-draft-n-max", "--draft-max")
                        .to_string(),
                );
                args.push(spec_draft_n_max.to_string());
            }
        }
        // The remaining thresholds apply only to a separate draft model.
        // llama.cpp renamed them to --spec-draft-* in 2026; use the current
        // spelling when advertised and retain a probed fallback for older
        // managed/custom runtimes.
        if has_draft_model {
            if config.draft_min_tokens > 0 {
                args.push(
                    preferred_speculative_flag(&flag_support, "--spec-draft-n-min", "--draft-min")
                        .to_string(),
                );
                args.push(config.draft_min_tokens.to_string());
            }
            if config.draft_p_min > 0.0 {
                args.push(
                    preferred_speculative_flag(
                        &flag_support,
                        "--spec-draft-p-min",
                        "--draft-p-min",
                    )
                    .to_string(),
                );
                args.push(format!("{:.4}", config.draft_p_min));
            }
        }
        args.extend(extra_args);

        let sampling_defaults = sampling_defaults_from_args(&args);

        Ok(LaunchPreview {
            runtime: "llama-server".to_string(),
            server_path: server_path.to_string_lossy().to_string(),
            model_path: config.model_path.to_string_lossy().to_string(),
            hf_repo: config.hf_repo.clone(),
            hf_file: config.hf_file.clone(),
            mmproj_path: mmproj_path.map(|path| path.to_string_lossy().to_string()),
            backend_preference: config.backend_preference.clone(),
            context_size: config.context_size,
            port: config.port,
            parallel_slots: config.parallel_slots.max(1),
            fit_mode: config.fit_mode.clone(),
            cache_ram_mb: config.cache_ram_mb,
            slot_save_path: config.slot_save_path.clone(),
            cache_idle_slots: config.cache_idle_slots,
            lora_paths: config.lora_paths.clone(),
            lora_init_without_apply: config.lora_init_without_apply,
            ctxcp: config.ctxcp,
            use_mmap: config.use_mmap,
            use_mlock: config.use_mlock,
            use_jinja: config.use_jinja,
            reasoning_mode,
            reasoning_effort: config.reasoning_effort.clone(),
            reasoning_effort_levels: vec![],
            reasoning_preserve: config.reasoning_preserve,
            template_mode: config.template_mode.clone(),
            template_source: config.template_source.clone(),
            template_path: config
                .template_file
                .as_ref()
                .map(|path| path.to_string_lossy().to_string()),
            template_name: config.template_name.clone(),
            chat_template_kwargs_json,
            kv_cache_precision,
            cache_type_k,
            cache_type_v,
            draft_model_path: config.draft_model_path.clone(),
            spec_type: spec_type.unwrap_or_default(),
            spec_draft_n_max,
            draft_max_tokens: config.draft_max_tokens,
            draft_min_tokens: config.draft_min_tokens,
            draft_p_min: config.draft_p_min,
            sampling_defaults,
            args,
        })
    }

    fn build_diffusion_args_preview(&self, config: &LaunchConfig) -> anyhow::Result<LaunchPreview> {
        if config
            .hf_repo
            .as_ref()
            .map(|value| !value.trim().is_empty())
            .unwrap_or(false)
        {
            anyhow::bail!(
                "DiffusionGemma currently requires a local GGUF file for llama-diffusion-cli; HF repo loading is not supported by the bridge yet"
            );
        }

        let runner_path = self
            .find_diffusion_cli_binary_with_preference(&config.backend_preference)
            .ok_or_else(|| anyhow::anyhow!("llama-diffusion-cli binary not found"))?;

        let n_predict = config.diffusion_n_predict.max(1);
        let kv_cache = config.diffusion_kv_cache.trim();
        let mut args = vec![
            "-m".to_string(),
            config.model_path.to_string_lossy().to_string(),
            "-ngl".to_string(),
            if config.gpu_layers < 0 {
                "999".to_string()
            } else {
                config.gpu_layers.to_string()
            },
            "-cnv".to_string(),
            "-n".to_string(),
            n_predict.to_string(),
        ];

        if !kv_cache.is_empty() {
            args.push("--diffusion-kv-cache".to_string());
            args.push(kv_cache.to_string());
        }
        if config.diffusion_visual {
            args.push("--diffusion-visual".to_string());
        }
        args.extend(config.diffusion_extra_args.iter().cloned());

        Ok(LaunchPreview {
            runtime: "diffusion-cli".to_string(),
            server_path: runner_path.to_string_lossy().to_string(),
            model_path: config.model_path.to_string_lossy().to_string(),
            hf_repo: config.hf_repo.clone(),
            hf_file: config.hf_file.clone(),
            mmproj_path: None,
            backend_preference: config.backend_preference.clone(),
            context_size: config.context_size,
            port: 0,
            parallel_slots: 1,
            fit_mode: config.fit_mode.clone(),
            cache_ram_mb: config.cache_ram_mb,
            slot_save_path: String::new(),
            cache_idle_slots: false,
            lora_paths: Vec::new(),
            lora_init_without_apply: true,
            ctxcp: config.ctxcp,
            use_mmap: config.use_mmap,
            use_mlock: config.use_mlock,
            use_jinja: false,
            reasoning_mode: config.reasoning_mode.clone(),
            reasoning_effort: config.reasoning_effort.clone(),
            reasoning_effort_levels: vec![],
            reasoning_preserve: false,
            template_mode: "diffusion-cli".to_string(),
            template_source: Some("llama-diffusion-cli:-cnv".to_string()),
            template_path: None,
            template_name: None,
            chat_template_kwargs_json: None,
            kv_cache_precision: "auto".to_string(),
            cache_type_k: None,
            cache_type_v: None,
            draft_model_path: String::new(),
            spec_type: String::new(),
            spec_draft_n_max: 0,
            draft_max_tokens: 0,
            draft_min_tokens: 0,
            draft_p_min: 0.0,
            sampling_defaults: SamplingDefaults::default(),
            args,
        })
    }

    fn path_looks_cuda(path: &Path) -> bool {
        let path_lower = path.to_string_lossy().to_lowercase();
        if path_lower.contains("cuda") {
            return true;
        }
        let dir = path.parent().unwrap_or(path);
        let cuda_indicators = [
            "ggml-cuda.dll",
            "cublas64_12.dll",
            "cublasLt64_12.dll",
            "cudart64_12.dll",
            "cublas64_13.dll",
            "cublasLt64_13.dll",
            "cudart64_13.dll",
        ];
        cuda_indicators.iter().any(|dll| dir.join(dll).exists())
    }

    fn matches_backend_preference(path: &Path, backend_preference: &str) -> bool {
        match backend_preference {
            "cuda" => Self::path_looks_cuda(path),
            "cpu" | "avx2" => !Self::path_looks_cuda(path),
            _ => true,
        }
    }

    pub fn find_server_binary_with_preference(&self, backend_preference: &str) -> Option<PathBuf> {
        // Explicit path is user-provided, always honor it.
        if let Some(ref path) = self.llama_server_path {
            if Path::new(path).exists() {
                return Some(path.clone());
            }
        }

        // Our managed install location (usually CUDA build).
        let our_dir = Self::managed_binary_dir();
        let our_exe = our_dir.join("llama-server.exe");
        if our_exe.exists() && Self::matches_backend_preference(&our_exe, backend_preference) {
            tracing::debug!(
                path = %our_exe.display(),
                backend_preference,
                "Using managed llama-server"
            );
            return Some(our_exe);
        }

        let mut candidates: Vec<PathBuf> = Vec::new();

        // Check PATH
        if let Ok(output) = system_command("where").arg("llama-server").output() {
            if output.status.success() {
                for line in String::from_utf8_lossy(&output.stdout).lines() {
                    let p = PathBuf::from(line.trim());
                    if p.exists() {
                        candidates.push(p);
                    }
                }
            }
        }

        // Also check for llama-server.exe on PATH
        if let Ok(output) = system_command("where").arg("llama-server.exe").output() {
            if output.status.success() {
                for line in String::from_utf8_lossy(&output.stdout).lines() {
                    let p = PathBuf::from(line.trim());
                    if p.exists() {
                        candidates.push(p);
                    }
                }
            }
        }

        // WinGet install location
        if let Some(local_app_data) = dirs::data_local_dir() {
            let winget_base = local_app_data
                .join("Microsoft")
                .join("WinGet")
                .join("Packages");
            if winget_base.is_dir() {
                if let Ok(entries) = std::fs::read_dir(&winget_base) {
                    for entry in entries.flatten() {
                        let name = entry.file_name().to_string_lossy().to_string();
                        if name.contains("llamacpp")
                            || name.contains("llama.cpp")
                            || name.contains("ggml")
                        {
                            let exe = entry.path().join("llama-server.exe");
                            if exe.exists() {
                                candidates.push(exe);
                            }
                            for sub in &["bin", "build/bin/Release"] {
                                let exe = entry.path().join(sub).join("llama-server.exe");
                                if exe.exists() {
                                    candidates.push(exe);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Common Windows locations
        let common = [
            dirs::home_dir().map(|h| h.join(".local/bin/llama-server.exe")),
            dirs::home_dir().map(|h| h.join("llama.cpp/build/bin/Release/llama-server.exe")),
            Some(PathBuf::from("C:/llama.cpp/llama-server.exe")),
            Some(PathBuf::from(
                "C:/llama.cpp/build/bin/Release/llama-server.exe",
            )),
        ];
        for candidate in common.into_iter().flatten() {
            if candidate.exists() {
                candidates.push(candidate);
            }
        }

        candidates
            .into_iter()
            .find(|p| Self::matches_backend_preference(p, backend_preference))
    }

    pub fn find_diffusion_cli_binary_with_preference(
        &self,
        backend_preference: &str,
    ) -> Option<PathBuf> {
        if let Some(ref path) = self.llama_diffusion_cli_path {
            if Path::new(path).exists() {
                return Some(path.clone());
            }
        }

        let our_dir = Self::managed_binary_dir();
        let our_exe = our_dir.join("llama-diffusion-cli.exe");
        if our_exe.exists() && Self::matches_backend_preference(&our_exe, backend_preference) {
            return Some(our_exe);
        }

        let mut candidates: Vec<PathBuf> = Vec::new();
        for binary in ["llama-diffusion-cli", "llama-diffusion-cli.exe"] {
            if let Ok(output) = system_command("where").arg(binary).output() {
                if output.status.success() {
                    for line in String::from_utf8_lossy(&output.stdout).lines() {
                        let p = PathBuf::from(line.trim());
                        if p.exists() {
                            candidates.push(p);
                        }
                    }
                }
            }
        }

        if let Some(local_app_data) = dirs::data_local_dir() {
            let winget_base = local_app_data
                .join("Microsoft")
                .join("WinGet")
                .join("Packages");
            if winget_base.is_dir() {
                if let Ok(entries) = std::fs::read_dir(&winget_base) {
                    for entry in entries.flatten() {
                        let name = entry.file_name().to_string_lossy().to_string();
                        if name.contains("llamacpp")
                            || name.contains("llama.cpp")
                            || name.contains("ggml")
                        {
                            for sub in ["", "bin", "build/bin", "build/bin/Release"] {
                                let exe = entry.path().join(sub).join("llama-diffusion-cli.exe");
                                if exe.exists() {
                                    candidates.push(exe);
                                }
                            }
                        }
                    }
                }
            }
        }

        let common = [
            dirs::home_dir().map(|h| h.join(".local/bin/llama-diffusion-cli.exe")),
            dirs::home_dir().map(|h| h.join("llama.cpp/build/bin/llama-diffusion-cli.exe")),
            dirs::home_dir().map(|h| h.join("llama.cpp/build/bin/Release/llama-diffusion-cli.exe")),
            Some(PathBuf::from("C:/llama.cpp/llama-diffusion-cli.exe")),
            Some(PathBuf::from(
                "C:/llama.cpp/build/bin/llama-diffusion-cli.exe",
            )),
            Some(PathBuf::from(
                "C:/llama.cpp/build/bin/Release/llama-diffusion-cli.exe",
            )),
        ];
        for candidate in common.into_iter().flatten() {
            if candidate.exists() {
                candidates.push(candidate);
            }
        }

        candidates
            .into_iter()
            .find(|p| Self::matches_backend_preference(p, backend_preference))
    }

    /// Reserve a free TCP port by binding to port 0 and holding the listener
    /// until immediately before spawning llama-server. This narrows the race
    /// window compared with dropping the listener before process launch.
    fn reserve_free_port() -> anyhow::Result<(std::net::TcpListener, u16)> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        Ok((listener, port))
    }

    pub fn new() -> Self {
        let (state_tx, state_rx) = watch::channel(ProcessState::Idle);
        Self {
            child: None,
            state: ProcessState::Idle,
            llama_server_path: None,
            llama_diffusion_cli_path: None,
            current_model: None,
            current_pid: None,
            current_port: 0,
            crash_count: 0,
            last_exit_status: None,
            state_tx,
            state_rx,
            detected_backend: Arc::new(TokioMutex::new(None)),
            stderr_lines: Arc::new(TokioMutex::new(VecDeque::new())),
            io_tasks: Vec::new(),
            cuda_kv_mib: Arc::new(AtomicU64::new(0)),
            app_handle: None,
            load_progress: Arc::new(TokioMutex::new(None)),
            exit_notifier: None,
            launch_id: 0,
        }
    }

    /// Returns the GPU backend detected from the server's startup logs.
    pub fn detected_backend(&self) -> Arc<TokioMutex<Option<String>>> {
        self.detected_backend.clone()
    }

    pub(crate) fn cuda_kv_mib(&self) -> u64 {
        self.cuda_kv_mib.load(Ordering::Relaxed)
    }

    /// Shared handle to the live load-progress fraction parsed from stderr.
    /// Callers can read `*handle.lock().await` each poll without touching the
    /// state lock.
    pub fn load_progress_handle(&self) -> Arc<TokioMutex<Option<f32>>> {
        self.load_progress.clone()
    }

    /// Get a receiver for state change notifications.
    pub fn state_watch(&self) -> watch::Receiver<ProcessState> {
        self.state_rx.clone()
    }

    pub fn state(&self) -> ProcessState {
        self.state
    }

    pub fn has_child(&self) -> bool {
        self.child.is_some()
    }

    pub fn mark_idle_if_no_child(&mut self) -> bool {
        if self.child.is_some() || self.state == ProcessState::Idle {
            return false;
        }

        tracing::warn!(
            state = ?self.state,
            pid = self.current_pid,
            port = self.current_port,
            "Repairing stale llama-server process state with no child process"
        );
        self.current_model = None;
        self.current_pid = None;
        self.current_port = 0;
        self.set_state(ProcessState::Idle);
        true
    }

    pub fn current_model(&self) -> Option<&str> {
        self.current_model.as_deref()
    }

    /// The port the llama-server is listening on.
    pub fn port(&self) -> u16 {
        self.current_port
    }

    /// Set the path to the llama-server binary.
    pub fn set_server_path(&mut self, path: PathBuf) {
        self.llama_server_path = Some(path);
    }

    pub fn set_diffusion_cli_path(&mut self, path: PathBuf) {
        self.llama_diffusion_cli_path = Some(path);
    }

    fn set_state(&mut self, state: ProcessState) {
        self.state = state;
        // Push the transition to the GUI immediately so status panels don't
        // wait for the next background poll.
        if let Some(handle) = &self.app_handle {
            use tauri::Emitter;
            let _ = handle.emit("process-state-changed", format!("{state:?}"));
        }
        let _ = self.state_tx.send(state);
    }

    /// Store the app handle used to push live `llama-server-log` and
    /// `process-state-changed` events to the GUI. Set once at startup.
    pub fn set_app_handle(&mut self, handle: tauri::AppHandle) {
        self.app_handle = Some(handle);
    }

    /// Externally mark the process as running (called after health check passes).
    pub fn set_state_running(&mut self) {
        self.set_state(ProcessState::Running);
    }

    /// Find llama-server binary — checks explicit path, then our managed CUDA build,
    /// then PATH, then common locations.
    pub fn find_server_binary(&self) -> Option<PathBuf> {
        self.find_server_binary_with_preference("auto")
    }

    /// Directory where we store our own managed llama-server binary.
    pub fn managed_binary_dir() -> PathBuf {
        dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("InferenceBridge")
            .join("bin")
    }

    /// Copy of the binary-path configuration only, so launch previews (which
    /// may spawn `llama-server --help` and `where`) can be built on a blocking
    /// thread without holding the AppState lock.
    pub fn launch_planner(&self) -> LlamaProcess {
        let mut planner = LlamaProcess::new();
        planner.llama_server_path = self.llama_server_path.clone();
        planner.llama_diffusion_cli_path = self.llama_diffusion_cli_path.clone();
        planner
    }

    /// Blocking preparation for a launch: validates the configuration,
    /// reserves an ephemeral port when `config.port == 0`, and builds the
    /// argument preview. Does not touch the running child.
    pub fn prepare_launch(&self, mut config: LaunchConfig) -> anyhow::Result<PreparedLaunch> {
        Self::validate_launch_config(&config)?;

        // Auto-assign a free ephemeral port when port is 0, and keep the
        // reservation open until just before the child is spawned.
        let mut port_reservation = None;
        if config.port == 0 {
            let (listener, port) = Self::reserve_free_port()?;
            config.port = port;
            port_reservation = Some(listener);
            tracing::info!(
                port = config.port,
                "Auto-assigned free port for llama-server"
            );
        }

        let preview = self.build_args_preview(&config)?;
        if preview.runtime == "diffusion-cli" {
            anyhow::bail!(
                "DiffusionGemma GGUFs require llama-diffusion-cli and do not expose a llama-server HTTP API yet. Launch preview is ready, but OpenAI-compatible /v1 chat proxying is disabled until llama.cpp provides server support for DiffusionGemma. Runner: {} Args: {}",
                preview.server_path,
                preview.args.join(" ")
            );
        }
        Ok(PreparedLaunch {
            config,
            preview,
            port_reservation,
        })
    }

    /// Launch llama-server with the given configuration.
    ///
    /// When `config.port` is 0, an ephemeral port is auto-assigned by the OS.
    /// This convenience wrapper prepares, shuts down the old child and spawns
    /// in one call; latency-sensitive callers holding the global AppState
    /// lock should instead use `launch_planner` + `prepare_launch` (off-lock),
    /// `begin_shutdown` + `PendingShutdown::complete` (off-lock), and only take
    /// the lock for `spawn_prepared`.
    pub async fn launch(&mut self, config: LaunchConfig) -> anyhow::Result<()> {
        let prepared = self.prepare_launch(config)?;
        // Shutdown any existing process only after the new launch is known to be valid.
        self.shutdown().await?;
        self.spawn_prepared(prepared).await
    }

    /// Spawn a prepared launch. The previous child should already have been
    /// shut down; if one is still present it is detached and stopped in the
    /// background so this call never blocks on teardown.
    pub async fn spawn_prepared(&mut self, prepared: PreparedLaunch) -> anyhow::Result<()> {
        let PreparedLaunch {
            config,
            preview,
            port_reservation,
        } = prepared;
        if let Some(pending) = self.begin_shutdown() {
            tracing::warn!("Replacing a still-running llama-server; stopping it in the background");
            tokio::spawn(pending.complete());
        }
        for handle in self.io_tasks.drain(..) {
            handle.abort();
        }
        let server_path = PathBuf::from(&preview.server_path);

        self.current_port = config.port;
        self.set_state(ProcessState::Starting);

        let mut cmd = Command::new(&server_path);
        cmd.args(&preview.args);
        // Q8 context growth (check_q8_context_vram) needs the real CUDA KV
        // allocations, which some runtimes only log at trace verbosity.
        // Respect explicit log overrides. The extra post-startup trace lines
        // are demoted to debug tracing and batched for the GUI below.
        let verbosity_forced = preview.cache_type_k.as_deref() == Some("q8_0")
            && preview.cache_type_v.as_deref() == Some("q8_0")
            && std::env::var_os("LLAMA_ARG_LOG_VERBOSITY").is_none();
        if verbosity_forced {
            cmd.env("LLAMA_ARG_LOG_VERBOSITY", "4");
        }

        if let Some(mmproj_path) = &preview.mmproj_path {
            tracing::info!(
                model = %config.model_path.display(),
                mmproj = %mmproj_path,
                "Using multimodal projection sidecar for vision model"
            );
        } else if config.attach_mmproj
            && effective_profile_for_model_path(&config.model_path).supports_vision
        {
            tracing::warn!(
                model = %config.model_path.display(),
                "Vision-capable model detected but no mmproj sidecar was found nearby; image understanding may fail"
            );
        } else if !config.attach_mmproj
            && effective_profile_for_model_path(&config.model_path).supports_vision
        {
            tracing::info!(
                model = %config.model_path.display(),
                "Skipping mmproj attachment for this text-only launch"
            );
        }

        // Suppress console window on Windows
        #[cfg(windows)]
        {
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }

        // Add the server binary's directory to PATH so CUDA runtime DLLs are found
        if let Some(bin_dir) = server_path.parent() {
            let current_path = std::env::var("PATH").unwrap_or_default();
            let new_path = format!("{};{}", bin_dir.display(), current_path);
            cmd.env("PATH", new_path);
        }

        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        // Belt and braces with the job object: never leave a child behind if
        // the handle is dropped without an explicit shutdown.
        cmd.kill_on_drop(true);

        tracing::info!(
            server = %server_path.display(),
            model = %config.model_path.display(),
            ctx = ?config.context_size,
            port = config.port,
            gpu_layers = config.gpu_layers,
            args = ?preview.args,
            "Launching llama-server"
        );
        // Explicit, greppable record of the speculative-decoding mode so MTP
        // activation (self-MTP or draft-model) is obvious in the bridge logs.
        if !preview.spec_type.trim().is_empty() {
            tracing::info!(
                target: "speculative",
                spec_type = %preview.spec_type,
                spec_draft_n_max = preview.spec_draft_n_max,
                draft_model = %config.draft_model_path,
                self_mtp = config.draft_model_path.trim().is_empty(),
                auto_detected = config.spec_type.trim().is_empty(),
                "Speculative decoding enabled"
            );
        }

        drop(port_reservation);
        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(error) => {
                self.current_port = 0;
                self.current_model = None;
                self.current_pid = None;
                self.set_state(ProcessState::Error);
                return Err(error.into());
            }
        };
        // Kill llama-server with the app even if InferenceBridge crashes.
        super::job_object::assign_child(&child);
        let child_pid = child.id();
        self.launch_id = self.launch_id.wrapping_add(1);
        let launch_id = self.launch_id;

        // Each child has its own allocation counter, independent of the
        // stderr ring and any readers that belonged to the previous child.
        self.cuda_kv_mib = Arc::new(AtomicU64::new(0));
        // Live log lines are pushed to the GUI in batches (one
        // `llama-server-log` event per LOG_BATCH_INTERVAL carrying the
        // newline-joined lines) instead of one IPC event per line.
        let log_batch = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        if let Some(app_handle) = self.app_handle.clone() {
            let log_batch = log_batch.clone();
            let handle = tokio::spawn(async move {
                let mut interval = tokio::time::interval(LOG_BATCH_INTERVAL);
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    interval.tick().await;
                    let lines = log_batch
                        .lock()
                        .map(|mut lines| std::mem::take(&mut *lines))
                        .unwrap_or_default();
                    if !lines.is_empty() {
                        use tauri::Emitter;
                        let _ = app_handle.emit("llama-server-log", lines.join("\n"));
                    }
                }
            });
            self.io_tasks.push(handle);
        }
        let push_log_line = {
            let log_batch = log_batch.clone();
            let enabled = self.app_handle.is_some();
            move |line: &str| {
                if !enabled {
                    return;
                }
                if let Ok(mut lines) = log_batch.lock() {
                    if lines.len() >= LOG_BATCH_MAX_LINES {
                        lines.remove(0);
                    }
                    lines.push(line.to_string());
                }
            }
        };
        // After startup, lines that only exist because we forced trace
        // verbosity are logged at debug level so they do not flood the logs.
        let startup_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        // Spawn background tasks to stream stdout/stderr to tracing.
        if let Some(stdout) = child.stdout.take() {
            let cuda_kv_mib = self.cuda_kv_mib.clone();
            let push_log_line = push_log_line.clone();
            let startup_done = startup_done.clone();
            let handle = tokio::spawn(async move {
                use tokio::io::{AsyncBufReadExt, BufReader};
                let mut reader = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    if let Some(mib) = cuda_kv_buffer_mib(&line) {
                        cuda_kv_mib.fetch_add(mib, Ordering::Relaxed);
                    }
                    push_log_line(&line);
                    if verbosity_forced && startup_done.load(Ordering::Relaxed) {
                        tracing::debug!(target: "llama_server", "{}", line);
                    } else {
                        tracing::info!(target: "llama_server", "{}", line);
                    }
                }
            });
            self.io_tasks.push(handle);
        }
        if let Some(stderr) = child.stderr.take() {
            let backend_handle = self.detected_backend.clone();
            let stderr_buf = self.stderr_lines.clone();
            let load_progress = self.load_progress.clone();
            let cuda_kv_mib = self.cuda_kv_mib.clone();
            let exit_notifier = self.exit_notifier.clone();
            let startup_done = startup_done.clone();
            // Clear previous stderr
            stderr_buf.lock().await.clear();
            // Fresh load — reset parsed progress to unknown.
            *load_progress.lock().await = None;
            let handle = tokio::spawn(async move {
                use tokio::io::{AsyncBufReadExt, BufReader};
                let mut reader = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    if let Some(mib) = cuda_kv_buffer_mib(&line) {
                        cuda_kv_mib.fetch_add(mib, Ordering::Relaxed);
                    }
                    // Detect GPU backend from startup logs
                    // CUDA takes priority — once detected, don't overwrite with Vulkan
                    let lower = line.to_lowercase();
                    if !startup_done.load(Ordering::Relaxed)
                        && (lower.contains("server is listening")
                            || lower.contains("all slots are idle"))
                    {
                        startup_done.store(true, Ordering::Relaxed);
                    }
                    {
                        let mut guard = backend_handle.lock().await;
                        let is_cuda = guard.as_deref() == Some("CUDA");
                        if lower.contains("ggml_cuda_init") || lower.contains("using cuda") {
                            *guard = Some("CUDA".to_string());
                        } else if !is_cuda
                            && (lower.contains("ggml_vulkan_init")
                                || lower.contains("using vulkan"))
                        {
                            *guard = Some("Vulkan".to_string());
                        } else if !is_cuda && guard.is_none() && lower.contains("ggml_metal_init") {
                            *guard = Some("Metal".to_string());
                        }
                    }
                    // Keep a generous stderr tail for crash diagnostics; llama
                    // startup can emit many metadata lines before the actual error.
                    {
                        let mut buf = stderr_buf.lock().await;
                        buf.push_back(line.clone());
                        if buf.len() > 500 {
                            buf.pop_front();
                        }
                    }
                    // Track real load progress (monotonic) for the progress bar.
                    if let Some(p) = parse_llama_load_progress(&line) {
                        let mut guard = load_progress.lock().await;
                        if guard.is_none_or(|current| p > current) {
                            *guard = Some(p);
                        }
                    }
                    // Push the line to the GUI (batched) so the console tracks
                    // llama-server instead of waiting for the log poll.
                    push_log_line(&line);
                    // llama-server logs almost everything to stderr
                    if verbosity_forced && startup_done.load(Ordering::Relaxed) {
                        tracing::debug!(target: "llama_server", "{}", line);
                    } else {
                        tracing::info!(target: "llama_server", "{}", line);
                    }
                }
                // EOF: the child closed stderr, normally because it exited.
                // Wake the crash watchdog; deliberate shutdowns abort this
                // task before it can get here.
                if let Some(notifier) = exit_notifier {
                    let _ = notifier.send(launch_id);
                }
            });
            self.io_tasks.push(handle);
        }

        self.child = Some(child);
        self.current_pid = child_pid;
        self.current_model = config
            .model_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string());
        self.crash_count = 0;
        self.last_exit_status = None;

        Ok(())
    }

    /// Identifier of the most recent spawn; carried by exit notifications so
    /// the watchdog ignores stale signals from replaced children.
    pub fn launch_id(&self) -> u64 {
        self.launch_id
    }

    /// Receive a launch id whenever a child's stderr reaches EOF (normally
    /// because it exited). Set once at startup by the crash watchdog.
    pub fn set_exit_notifier(&mut self, notifier: tokio::sync::mpsc::UnboundedSender<u64>) {
        self.exit_notifier = Some(notifier);
    }

    /// Wait for the server to become healthy (responds to /health).
    pub async fn wait_for_healthy(&mut self, timeout: Duration) -> anyhow::Result<()> {
        // Per-request timeouts keep a hung /health from overrunning the
        // overall deadline (callers may hold an async mutex meanwhile).
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_default();
        let url = format!("http://127.0.0.1:{}/health", self.current_port);
        let start = std::time::Instant::now();

        loop {
            if self.poll_exited() {
                return Err(anyhow::anyhow!(
                    "llama-server exited before becoming healthy"
                ));
            }
            if start.elapsed() > timeout {
                return Err(anyhow::anyhow!(
                    "llama-server did not become healthy within {:?}",
                    timeout
                ));
            }
            let remaining = timeout.saturating_sub(start.elapsed());
            let attempt = tokio::time::timeout(
                remaining.min(Duration::from_secs(5)),
                client.get(&url).send(),
            )
            .await;
            match attempt {
                Ok(Ok(resp)) if resp.status().is_success() => return Ok(()),
                _ => {
                    let remaining = timeout.saturating_sub(start.elapsed());
                    tokio::time::sleep(remaining.min(Duration::from_millis(500))).await
                }
            }
        }
    }

    /// Check if the server is currently healthy.
    pub async fn check_health(&self) -> bool {
        if self.child.is_none() {
            return false;
        }
        let client = match reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
        {
            Ok(client) => client,
            Err(error) => {
                tracing::warn!(%error, "Falling back to default HTTP client for health check");
                reqwest::Client::new()
            }
        };
        let url = format!("http://127.0.0.1:{}/health", self.current_port);
        matches!(client.get(&url).send().await, Ok(r) if r.status().is_success())
    }

    /// Extract live process resources for shutdown without holding the AppState write lock.
    ///
    /// Call this while holding the write lock to atomically take the child, PID, port, and
    /// IO tasks out of LlamaProcess, then release the lock. Pass the returned
    /// `PendingShutdown` to `complete_shutdown()` which does the slow async work (HTTP
    /// graceful stop, kill, port-release wait) without blocking readers.
    pub fn begin_shutdown(&mut self) -> Option<PendingShutdown> {
        let child = self.child.take()?;
        let port = self.current_port;
        let pid = self.current_pid.take();
        self.current_model = None;
        self.current_port = 0;
        self.set_state(ProcessState::Stopping);
        let io_tasks = std::mem::take(&mut self.io_tasks);
        let detected_backend = self.detected_backend.clone();
        let stderr_lines = self.stderr_lines.clone();
        let load_progress = self.load_progress.clone();
        Some(PendingShutdown {
            child,
            port,
            pid,
            io_tasks,
            detected_backend,
            stderr_lines,
            load_progress,
        })
    }

    /// Gracefully shutdown the llama-server process.
    pub async fn shutdown(&mut self) -> anyhow::Result<()> {
        if let Some(mut child) = self.child.take() {
            self.set_state(ProcessState::Stopping);
            tracing::info!(
                model = ?self.current_model,
                pid = self.current_pid,
                port = self.current_port,
                "Shutting down llama-server"
            );

            // Try graceful shutdown via /shutdown endpoint
            let client = match reqwest::Client::builder()
                .timeout(Duration::from_secs(3))
                .build()
            {
                Ok(client) => client,
                Err(error) => {
                    tracing::warn!(%error, "Falling back to default HTTP client for shutdown");
                    reqwest::Client::new()
                }
            };
            let shutdown_url = format!("http://127.0.0.1:{}/shutdown", self.current_port);
            match client.post(&shutdown_url).send().await {
                Ok(_) => tracing::debug!("Graceful shutdown request sent"),
                Err(e) => {
                    tracing::debug!(error = %e, "Graceful shutdown request failed (process may already be stopped)")
                }
            }

            // Give graceful shutdown a short head start, then force-kill to keep swaps snappy.
            // The tree kill happens inside while the child is still unreaped,
            // never afterwards (PID reuse).
            if terminate_child_after_grace(&mut child, Duration::from_secs(2)).await {
                tracing::info!("llama-server exited gracefully");
            } else {
                tracing::warn!("llama-server did not exit gracefully and was force-killed");
            }

            let released_port = self.current_port;
            self.current_model = None;
            self.current_pid = None;
            *self.detected_backend.lock().await = None;
            self.stderr_lines.lock().await.clear();
            *self.load_progress.lock().await = None;

            // Abort background I/O reader tasks before waiting on the port so
            // lingering pipes/handles do not slow teardown.
            for handle in self.io_tasks.drain(..) {
                handle.abort();
            }

            if !Self::wait_for_port_release(released_port, Duration::from_millis(1500)).await {
                tracing::warn!(
                    port = released_port,
                    "llama-server port remained occupied after shutdown"
                );
            }
            self.current_port = 0;
            self.set_state(ProcessState::Idle);
        }
        // Abort background I/O reader tasks for the no-child path too.
        for handle in self.io_tasks.drain(..) {
            handle.abort();
        }
        self.mark_idle_if_no_child();
        Ok(())
    }

    /// Check if the process has crashed and record it.
    /// Non-blocking crash check: calls `try_wait()` and updates internal state if the
    /// process has exited, but does **not** sleep.  Returns `true` if the process is gone.
    ///
    /// Use this inside a write-lock critical section so the lock is not held during any
    /// subsequent sleep (see health-poll loop in `commands/model.rs`).
    pub fn poll_exited(&mut self) -> bool {
        if let Some(ref mut child) = self.child {
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.child = None;
                    self.current_pid = None;
                    self.crash_count += 1;
                    self.last_exit_status = Some(status.to_string());
                    self.set_state(ProcessState::Error);
                    true
                }
                Ok(None) => false, // Still running
                Err(e) => {
                    tracing::error!(error = %e, "Failed to check llama-server status");
                    false
                }
            }
        } else {
            false
        }
    }

    /// Crash check that logs the captured stderr tail. Never sleeps, so it is
    /// safe under the AppState lock; the stderr tail may miss the last few
    /// lines if the reader has not drained them yet.
    pub async fn check_crashed(&mut self) -> bool {
        if !self.poll_exited() {
            return false;
        }
        let last_lines = {
            let lines = self.stderr_lines.lock().await;
            lines
                .iter()
                .rev()
                .take(20)
                .rev()
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        };
        tracing::error!(stderr = %last_lines, "llama-server process exited unexpectedly");
        true
    }

    /// Get captured stderr lines (for crash diagnostics).
    pub async fn last_stderr(&self) -> Vec<String> {
        self.stderr_lines.lock().await.iter().cloned().collect()
    }

    pub fn last_exit_status(&self) -> Option<String> {
        self.last_exit_status.clone()
    }

    pub fn crash_count(&self) -> u32 {
        self.crash_count
    }

    #[cfg(windows)]
    fn normalize_windows_path(path: &str) -> String {
        path.trim_matches('"')
            .trim()
            .replace('/', "\\")
            .to_lowercase()
    }

    #[cfg(windows)]
    fn force_kill_process_tree(pid: u32) -> anyhow::Result<()> {
        let output = system_command("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .output()?;
        if output.status.success() {
            return Ok(());
        }

        let stderr = String::from_utf8_lossy(&output.stderr).to_lowercase();
        if stderr.contains("not found") || stderr.contains("there is no running instance") {
            Ok(())
        } else {
            anyhow::bail!("Failed to kill PID {pid}: {}", stderr.trim())
        }
    }

    #[cfg(not(windows))]
    fn force_kill_process_tree(pid: u32) -> anyhow::Result<()> {
        use std::process::Command;
        // Kill the process group (negative PID) to get all children.
        let _ = Command::new("kill")
            .args(["-9", &format!("-{pid}")])
            .output();
        // Also kill the PID directly in case it's not a process group leader.
        let _ = Command::new("kill").args(["-9", &pid.to_string()]).output();
        Ok(())
    }

    /// Kill llama-server processes left behind by an InferenceBridge process
    /// that no longer exists.
    ///
    /// A process is only killed when all of these hold:
    /// - its executable is IB's managed `llama-server.exe` or one of
    ///   `extra_server_paths` (e.g. a configured custom `llama_server_path`);
    /// - its parent process is gone, or the parent PID now belongs to a process
    ///   created after the llama-server (PID reuse), i.e. it is orphaned.
    ///
    /// Runtimes owned by a live IB instance (another GUI or a headless `serve`)
    /// still have a live parent and are never touched.
    #[cfg(windows)]
    pub fn kill_orphaned_managed_processes(extra_server_paths: &[PathBuf]) -> anyhow::Result<u32> {
        #[derive(serde::Deserialize)]
        struct CimProcess {
            #[serde(rename = "ProcessId")]
            process_id: Option<u32>,
            #[serde(rename = "ExecutablePath")]
            executable_path: Option<String>,
            #[serde(rename = "Orphaned")]
            orphaned: Option<bool>,
        }

        let mut server_exes = vec![Self::normalize_windows_path(
            &Self::managed_binary_dir()
                .join("llama-server.exe")
                .to_string_lossy(),
        )];
        for path in extra_server_paths {
            let normalized = Self::normalize_windows_path(&path.to_string_lossy());
            if !normalized.is_empty() && !server_exes.contains(&normalized) {
                server_exes.push(normalized);
            }
        }

        // One CIM snapshot of all processes so the parent lookup and the
        // creation-time comparison (PID reuse guard) are consistent.
        const SCRIPT: &str = "$all = Get-CimInstance Win32_Process;             $byId = @{}; foreach ($p in $all) { $byId[[uint32]$p.ProcessId] = $p };             @($all | Where-Object { $_.Name -eq 'llama-server.exe' } | ForEach-Object {                 $parent = $byId[[uint32]$_.ParentProcessId];                 $orphan = ($null -eq $parent) -or ($parent.CreationDate -gt $_.CreationDate);                 [pscustomobject]@{ ProcessId = $_.ProcessId; ExecutablePath = $_.ExecutablePath; Orphaned = $orphan }             }) | ConvertTo-Json -Compress";

        let output = system_command("powershell")
            .args(["-NoProfile", "-Command", SCRIPT])
            .output()?;

        if !output.status.success() {
            anyhow::bail!(
                "Failed to query llama-server processes: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }

        let text = String::from_utf8_lossy(&output.stdout);
        let text = text.trim();
        if text.is_empty() {
            return Ok(0);
        }

        let value: serde_json::Value = serde_json::from_str(text)?;
        let rows: Vec<CimProcess> = if value.is_array() {
            serde_json::from_value(value)?
        } else {
            vec![serde_json::from_value(value)?]
        };

        let mut killed = 0u32;
        for row in rows {
            let Some(pid) = row.process_id else {
                continue;
            };
            if row.orphaned != Some(true) {
                continue;
            }
            let executable_path =
                Self::normalize_windows_path(row.executable_path.as_deref().unwrap_or_default());
            if executable_path.is_empty() || !server_exes.contains(&executable_path) {
                continue;
            }

            match Self::force_kill_process_tree(pid) {
                Ok(_) => {
                    tracing::warn!(pid, exe = %executable_path, "Killed orphaned llama-server process");
                    killed += 1;
                }
                Err(error) => {
                    tracing::warn!(pid, error = %error, "Failed to kill orphaned llama-server process");
                }
            }
        }

        Ok(killed)
    }

    #[cfg(not(windows))]
    pub fn kill_orphaned_managed_processes(_extra_server_paths: &[PathBuf]) -> anyhow::Result<u32> {
        Ok(0)
    }
}

impl Default for LlamaProcess {
    fn default() -> Self {
        Self::new()
    }
}
