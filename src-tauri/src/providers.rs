use crate::state::SharedState;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::time::Duration;

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeDoctorReport {
    pub checked_at: String,
    pub app_api: AppApiDoctor,
    pub active_runtime: ActiveRuntimeDoctor,
    pub providers: Vec<ProviderProbe>,
    pub summary: RuntimeDoctorSummary,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeDoctorSummary {
    pub reachable_providers: usize,
    pub total_providers: usize,
    pub loaded_model: Option<String>,
    pub preferred_next_step: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AppApiDoctor {
    pub state: String,
    pub url: String,
    pub reachable: bool,
    pub authentication_required: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveRuntimeDoctor {
    pub managed: bool,
    pub state: String,
    pub model: Option<String>,
    pub port: Option<u16>,
    pub backend: Option<String>,
    pub launch_context_size: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderProbe {
    pub id: String,
    pub provider_type: ProviderType,
    pub name: String,
    pub base_url: String,
    pub managed: bool,
    pub reachable: bool,
    pub status: String,
    pub models: Vec<ProviderModelInfo>,
    pub model_count: usize,
    pub context_limit: Option<u32>,
    pub output_limit: Option<u32>,
    pub endpoints: ProviderEndpointSupport,
    pub build_info: Option<String>,
    /// Stable machine-readable state; never contains credential material.
    pub diagnostic_code: Option<String>,
    /// Whether the provider has a non-empty credential configured. The secret
    /// itself is never returned.
    pub credential_configured: Option<bool>,
    pub error: Option<String>,
    pub hints: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderType {
    ManagedLlamaCpp,
    ExternalLlamaCpp,
    LmStudio,
    SgLang,
    OpenAi,
    Ollama,
    OpenAiCompatible,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderEndpointSupport {
    pub health: bool,
    pub props: bool,
    pub slots: bool,
    pub openai_models: bool,
    pub ollama_tags: bool,
}

impl ProviderEndpointSupport {
    fn empty() -> Self {
        Self {
            health: false,
            props: false,
            slots: false,
            openai_models: false,
            ollama_tags: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderModelInfo {
    pub id: String,
    pub name: Option<String>,
    pub context_limit: Option<u32>,
    pub output_limit: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelsResponse {
    #[serde(default)]
    data: Vec<OpenAiModelObject>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelObject {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    max_context_length: Option<u32>,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    context_window: Option<u32>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaModelObject>,
}

#[derive(Debug, Deserialize)]
struct OllamaModelObject {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Debug)]
enum ProviderProbeFailure {
    Unauthorized,
    Network(String),
    Http(u16, String),
    InvalidResponse(String),
}

impl fmt::Display for ProviderProbeFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unauthorized => {
                formatter.write_str("Provider rejected authentication (HTTP 401/403).")
            }
            Self::Network(error) => write!(formatter, "Provider network failure: {error}"),
            Self::Http(status, reason) => {
                write!(formatter, "Provider returned HTTP {status} {reason}.")
            }
            Self::InvalidResponse(error) => write!(
                formatter,
                "Provider returned an invalid model response: {error}"
            ),
        }
    }
}

fn provider_failure_code(
    failure: &ProviderProbeFailure,
    credential_configured: bool,
) -> &'static str {
    match failure {
        ProviderProbeFailure::Unauthorized if credential_configured => "invalid_api_key",
        ProviderProbeFailure::Unauthorized => "missing_api_key",
        ProviderProbeFailure::Network(_) => "network_failure",
        ProviderProbeFailure::Http(_, _) | ProviderProbeFailure::InvalidResponse(_) => {
            "provider_error"
        }
    }
}

pub async fn collect_runtime_doctor(state: SharedState) -> RuntimeDoctorReport {
    // Binary discovery spawns `where`; keep it off the runtime and the lock.
    let planner = state.read().await.process.launch_planner();
    let discovered_binary = tokio::task::spawn_blocking(move || planner.find_server_binary())
        .await
        .ok()
        .flatten();
    let snapshot = {
        let s = state.read().await;
        let api_url =
            crate::api::server::reachable_api_url(&s.config.server.host, s.config.server.port);
        let detected_backend = s.process.detected_backend();
        let server_binary = discovered_binary.clone();
        (
            format!("{:?}", s.api_server_state),
            api_url,
            s.api_server_error.clone(),
            s.api_server_state.clone(),
            s.loaded_model.clone(),
            s.process.port(),
            s.process.state(),
            s.last_launch_preview.clone(),
            server_binary.clone(),
            server_binary.is_some(),
            detected_backend,
            s.config
                .server
                .api_key
                .as_deref()
                .is_some_and(|key| !key.trim().is_empty()),
            s.model_registry.list().len(),
        )
    };

    let backend = snapshot.10.lock().await.clone();
    let app_api_reachable = probe_ok(&format!("{}/health", snapshot.1.trim_end_matches('/'))).await;
    let app_api = AppApiDoctor {
        state: snapshot.0,
        url: snapshot.1,
        reachable: app_api_reachable,
        authentication_required: snapshot.11,
        error: snapshot.2,
    };

    let active_runtime = ActiveRuntimeDoctor {
        managed: snapshot.9,
        state: format!("{:?}", snapshot.6),
        model: snapshot.4.clone(),
        port: (snapshot.5 > 0).then_some(snapshot.5),
        backend,
        launch_context_size: snapshot.7.as_ref().and_then(|preview| preview.context_size),
    };

    let mut providers = Vec::new();
    providers.push(
        probe_managed_provider(
            active_runtime.port,
            snapshot.4.clone(),
            snapshot.7.as_ref().and_then(|preview| preview.context_size),
            snapshot.7.clone(),
            snapshot.9,
            snapshot.12,
        )
        .await,
    );

    let skip_port = active_runtime.port;
    providers.push(
        probe_llamacpp_endpoint(
            "external-llamacpp-8080",
            "Standalone llama.cpp",
            8080,
            skip_port,
        )
        .await,
    );
    providers.push(probe_ollama_endpoint().await);
    let configured_openai_providers = {
        let s = state.read().await;
        crate::api::upstream::configured_openai_providers(&s.config.providers)
    };

    for provider in configured_openai_providers
        .iter()
        .filter(|provider| provider.enabled)
    {
        providers.push(probe_openai_provider_config(provider, "configured").await);
    }

    for (id, provider_type, name, base_url) in [
        (
            "lm-studio-1234",
            ProviderType::LmStudio,
            "LM Studio",
            "http://127.0.0.1:1234",
        ),
        (
            "lm-studio-1235",
            ProviderType::LmStudio,
            "LM Studio alternate",
            "http://127.0.0.1:1235",
        ),
        (
            "sglang-30000",
            ProviderType::SgLang,
            "SGLang",
            "http://127.0.0.1:30000",
        ),
    ] {
        providers
            .push(probe_openai_compatible_endpoint(id, provider_type, name, base_url, None).await);
    }

    let reachable_providers = providers
        .iter()
        .filter(|provider| provider.reachable)
        .count();
    let preferred_next_step = if reachable_providers == 0 {
        "Start InferenceBridge managed llama.cpp, an external OpenAI-compatible provider, Ollama, or a standalone llama-server."
            .to_string()
    } else if active_runtime.model.is_none() {
        "Select or load a model, then re-run doctor to confirm context and endpoint support."
            .to_string()
    } else {
        "Runtime is discoverable. Use /v1/runtime/status for live state and /v1/context/status for KV pressure.".to_string()
    };

    RuntimeDoctorReport {
        checked_at: chrono::Utc::now().to_rfc3339(),
        app_api,
        active_runtime,
        summary: RuntimeDoctorSummary {
            reachable_providers,
            total_providers: providers.len(),
            loaded_model: snapshot.4,
            preferred_next_step,
        },
        providers,
    }
}

async fn probe_openai_provider_config(
    provider: &crate::api::upstream::OpenAiProvider,
    suffix: &str,
) -> ProviderProbe {
    let provider_type = provider_type_from_key(&provider.provider_type);
    probe_openai_compatible_endpoint(
        &format!("{}-{suffix}", provider.id.replace('_', "-")),
        provider_type,
        &format!("{} configured", provider.name),
        &provider.base_url,
        provider.api_key.as_deref(),
    )
    .await
}

fn provider_type_from_key(key: &str) -> ProviderType {
    match key {
        "lm_studio" => ProviderType::LmStudio,
        "sglang" => ProviderType::SgLang,
        "openai" => ProviderType::OpenAi,
        _ => ProviderType::OpenAiCompatible,
    }
}

async fn probe_managed_provider(
    port: Option<u16>,
    loaded_model: Option<String>,
    context_limit: Option<u32>,
    launch_preview: Option<crate::engine::process::LaunchPreview>,
    has_binary: bool,
    installed_model_count: usize,
) -> ProviderProbe {
    let Some(port) = port else {
        let models = loaded_model
            .map(|id| {
                vec![ProviderModelInfo {
                    id,
                    name: None,
                    context_limit,
                    output_limit: None,
                }]
            })
            .unwrap_or_default();
        let model_count = models.len();
        let (status, diagnostic_code, hint) = if !has_binary {
            (
                "missing-binary",
                "missing_runtime",
                "Download a managed llama-server build from Settings.",
            )
        } else if installed_model_count == 0 {
            (
                "missing-model",
                "missing_model",
                "No scanned model is available. Add an exact GGUF to a configured scan directory and rescan.",
            )
        } else {
            (
                "model-not-loaded",
                "model_not_loaded",
                "Managed llama-server is installed and models are scanned, but no backend is currently loaded.",
            )
        };
        return ProviderProbe {
            id: "managed-llamacpp".to_string(),
            provider_type: ProviderType::ManagedLlamaCpp,
            name: "Managed llama.cpp".to_string(),
            base_url: "internal".to_string(),
            managed: true,
            reachable: false,
            status: status.to_string(),
            models,
            model_count,
            context_limit,
            output_limit: None,
            endpoints: ProviderEndpointSupport::empty(),
            build_info: None,
            diagnostic_code: Some(diagnostic_code.to_string()),
            credential_configured: None,
            error: None,
            hints: vec![hint.to_string()],
        };
    };

    let base_url = format!("http://127.0.0.1:{port}");
    let mut probe = probe_llamacpp_base(
        "managed-llamacpp",
        ProviderType::ManagedLlamaCpp,
        "Managed llama.cpp",
        &base_url,
    )
    .await;
    probe.managed = true;
    if probe.models.is_empty() {
        if let Some(id) = loaded_model.as_deref() {
            probe.models.push(ProviderModelInfo {
                id: id.to_string(),
                name: None,
                context_limit,
                output_limit: None,
            });
            probe.model_count = probe.models.len();
        }
    }
    if probe.context_limit.is_none() {
        probe.context_limit = context_limit;
    }
    apply_managed_llamacpp_known_good_checks(
        &mut probe,
        loaded_model.as_deref(),
        launch_preview.as_ref(),
    );
    probe
}

fn apply_managed_llamacpp_known_good_checks(
    probe: &mut ProviderProbe,
    loaded_model: Option<&str>,
    launch_preview: Option<&crate::engine::process::LaunchPreview>,
) {
    let mut warnings = Vec::new();
    let mut checks = Vec::new();

    let Some(preview) = launch_preview else {
        if probe.reachable {
            warnings.push("WARN: Managed llama.cpp is reachable but no launch preview is available, so template/context settings cannot be verified.".to_string());
            mark_probe_warn(probe);
        }
        probe.hints.extend(warnings);
        return;
    };

    let model_label = loaded_model
        .or_else(|| {
            std::path::Path::new(&preview.model_path)
                .file_name()
                .and_then(|name| name.to_str())
        })
        .unwrap_or("");
    let model_lower = model_label.to_ascii_lowercase();
    let is_qwen = model_lower.contains("qwen");
    let is_gemma = model_lower.contains("gemma");
    let template_sensitive = is_qwen || is_gemma;

    if let (Some(requested), Some(actual)) = (preview.context_size, probe.context_limit) {
        if actual < requested {
            warnings.push(format!(
                "WARN: llama.cpp reports n_ctx={actual}, below requested context {requested}."
            ));
        } else {
            checks.push(format!("OK: context loaded at n_ctx={actual}."));
        }
    } else if preview.context_size.is_some() && probe.context_limit.is_none() {
        warnings.push(
            "WARN: requested context is set, but /props did not report actual n_ctx.".to_string(),
        );
    }

    if template_sensitive && !preview.use_jinja {
        warnings.push(format!(
            "WARN: {model_label} looks template-sensitive but launched without --jinja."
        ));
    } else if preview.use_jinja {
        checks.push("OK: llama.cpp Jinja template mode is enabled.".to_string());
    }

    let template_source = preview
        .template_source
        .as_deref()
        .or(preview.template_path.as_deref())
        .or(preview.template_name.as_deref());
    if preview.use_jinja && template_source.is_none() {
        warnings.push(
            "WARN: Jinja mode is enabled but Doctor cannot identify the active template source."
                .to_string(),
        );
    } else if let Some(source) = template_source {
        checks.push(format!("OK: template source is {source}."));
    }

    if is_qwen
        && preview
            .reasoning_mode
            .as_deref()
            .unwrap_or("")
            .trim()
            .is_empty()
    {
        warnings.push(
            "WARN: Qwen model launched without an explicit llama.cpp --reasoning mode.".to_string(),
        );
    } else if let Some(reasoning) = preview.reasoning_mode.as_deref() {
        if !reasoning.trim().is_empty() {
            checks.push(format!("OK: reasoning mode is {reasoning}."));
        }
    }

    if is_qwen
        && preview.use_jinja
        && preview
            .chat_template_kwargs_json
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .is_none()
    {
        warnings.push(
            "WARN: Qwen Jinja launch has no chat_template_kwargs_json; thinking/tool behavior may depend on template defaults."
                .to_string(),
        );
    }

    if is_qwen && preview.parallel_slots > 1 {
        warnings.push(format!(
            "WARN: Qwen tool reliability is usually best with one slot; launched with {} parallel slots.",
            preview.parallel_slots
        ));
    } else {
        checks.push(format!("OK: parallel slots = {}.", preview.parallel_slots));
    }

    if has_arg_value(&preview.args, "--cache-type-k", "q8_0")
        && has_arg_value(&preview.args, "--cache-type-v", "q8_0")
    {
        checks.push("OK: KV cache uses q8_0 for keys and values.".to_string());
    } else if preview
        .args
        .iter()
        .any(|arg| arg == "--cache-type-k" || arg == "--cache-type-v")
    {
        warnings.push(
            "WARN: KV cache quantization differs from the q8_0 24GB-friendly default.".to_string(),
        );
    }

    if preview.args.iter().any(|arg| arg == "--kv-unified") {
        checks.push("OK: unified KV cache is enabled.".to_string());
    }

    let flag_support = crate::engine::process::detect_llama_flag_support(Some(
        std::path::Path::new(&preview.server_path),
    ));
    let unsupported_launch_flags =
        crate::engine::process::unsupported_detected_launch_flags(&preview.args, &flag_support);
    if !unsupported_launch_flags.is_empty() {
        warnings.push(format!(
            "WARN: installed llama-server help does not advertise launched flag(s): {}.",
            unsupported_launch_flags.join(", ")
        ));
    } else if flag_support.checked {
        checks.push(format!(
            "OK: installed llama-server advertises all {} detected reliability flags used by this launch.",
            preview
                .args
                .iter()
                .filter(|arg| flag_support.supported_flags.iter().any(|flag| flag == *arg))
                .count()
        ));
    } else if let Some(error) = flag_support.error {
        warnings.push(format!("WARN: {error}."));
    }

    if warnings.is_empty() && probe.reachable {
        probe.hints.push(
            "Known-good check: managed llama.cpp launch settings match the current reliability expectations."
                .to_string(),
        );
    } else if !warnings.is_empty() {
        mark_probe_warn(probe);
    }
    probe.hints.extend(warnings);
    probe.hints.extend(checks);
}

fn has_arg_value(args: &[String], flag: &str, expected: &str) -> bool {
    args.windows(2)
        .any(|pair| pair[0] == flag && pair[1].eq_ignore_ascii_case(expected))
}

fn mark_probe_warn(probe: &mut ProviderProbe) {
    if probe.reachable {
        probe.status = "warn".to_string();
    }
}

async fn probe_llamacpp_endpoint(
    id: &str,
    name: &str,
    port: u16,
    skip_port: Option<u16>,
) -> ProviderProbe {
    if skip_port == Some(port) {
        return ProviderProbe {
            id: id.to_string(),
            provider_type: ProviderType::ExternalLlamaCpp,
            name: name.to_string(),
            base_url: format!("http://127.0.0.1:{port}"),
            managed: false,
            reachable: false,
            status: "skipped-managed-port".to_string(),
            models: Vec::new(),
            model_count: 0,
            context_limit: None,
            output_limit: None,
            endpoints: ProviderEndpointSupport::empty(),
            build_info: None,
            diagnostic_code: None,
            credential_configured: None,
            error: None,
            hints: vec!["This port is currently used by the managed backend.".to_string()],
        };
    }

    probe_llamacpp_base(
        id,
        ProviderType::ExternalLlamaCpp,
        name,
        &format!("http://127.0.0.1:{port}"),
    )
    .await
}

async fn probe_llamacpp_base(
    id: &str,
    provider_type: ProviderType,
    name: &str,
    base_url: &str,
) -> ProviderProbe {
    let mut endpoints = ProviderEndpointSupport::empty();
    endpoints.health = probe_ok(&format!("{base_url}/health")).await;

    let props = get_json(&format!("{base_url}/props")).await;
    endpoints.props = props.is_ok();
    let props_value = props.ok();
    let context_limit = props_value
        .as_ref()
        .and_then(|value| value.pointer("/default_generation_settings/n_ctx"))
        .and_then(|value| value.as_u64())
        .map(|value| value as u32);
    let build_info = props_value
        .as_ref()
        .and_then(|value| value.get("build_info"))
        .and_then(|value| value.as_str())
        .map(|value| value.to_string());

    endpoints.slots = get_json(&format!("{base_url}/slots")).await.is_ok();
    let model_result = get_openai_models(&format!("{base_url}/v1/models"), None).await;
    endpoints.openai_models = model_result.is_ok();
    let models = model_result.unwrap_or_default();

    let reachable = endpoints.health || endpoints.props || endpoints.openai_models;
    ProviderProbe {
        id: id.to_string(),
        provider_type,
        name: name.to_string(),
        base_url: base_url.to_string(),
        managed: false,
        reachable,
        status: if reachable {
            "reachable".to_string()
        } else {
            "unreachable".to_string()
        },
        model_count: models.len(),
        models,
        context_limit,
        output_limit: None,
        endpoints,
        build_info,
        diagnostic_code: (!reachable).then(|| "network_failure".to_string()),
        credential_configured: None,
        error: (!reachable).then(|| "No llama.cpp-compatible endpoint responded.".to_string()),
        hints: if reachable {
            vec!["llama.cpp endpoint responded to health, props, or model probes.".to_string()]
        } else {
            vec![
                "Start llama-server on this port or configure InferenceBridge to manage one."
                    .to_string(),
            ]
        },
    }
}

async fn probe_ollama_endpoint() -> ProviderProbe {
    let base_url = "http://127.0.0.1:11434";
    let mut probe = probe_openai_compatible_endpoint(
        "ollama-11434",
        ProviderType::Ollama,
        "Ollama",
        base_url,
        None,
    )
    .await;

    match get_json(&format!("{base_url}/api/tags")).await {
        Ok(value) => {
            probe.endpoints.ollama_tags = true;
            if probe.models.is_empty() {
                probe.models = parse_ollama_tags(value);
                probe.model_count = probe.models.len();
            }
            probe.reachable = true;
            probe.status = "reachable".to_string();
            probe.diagnostic_code = None;
            probe.error = None;
        }
        Err(error) => {
            if !probe.reachable {
                probe.error = Some(format!(
                    "Ollama did not respond on /v1/models or /api/tags: {error}"
                ));
            }
        }
    }

    if probe.reachable {
        probe.hints = vec![
            "Ollama is reachable. Model context is usually controlled with options.num_ctx."
                .to_string(),
        ];
    }
    probe
}

async fn probe_openai_compatible_endpoint(
    id: &str,
    provider_type: ProviderType,
    name: &str,
    base_url: &str,
    api_key: Option<&str>,
) -> ProviderProbe {
    let mut endpoints = ProviderEndpointSupport::empty();
    let normalized_base = normalize_openai_base_url(base_url);
    let models_result = get_openai_models(&format!("{normalized_base}/models"), api_key).await;
    endpoints.openai_models = models_result.is_ok();
    let credential_configured = api_key.is_some_and(|value| !value.trim().is_empty());
    let diagnostic_code = match models_result.as_ref() {
        Ok(models) if models.is_empty() => Some("missing_model".to_string()),
        Ok(_) => None,
        Err(failure) => Some(provider_failure_code(failure, credential_configured).to_string()),
    };
    let diagnostic_error = models_result.as_ref().err().map(ToString::to_string);
    let models = models_result.unwrap_or_default();
    let reachable = endpoints.openai_models;
    let context_limit = models.iter().filter_map(|model| model.context_limit).max();
    let output_limit = models.iter().filter_map(|model| model.output_limit).max();

    ProviderProbe {
        id: id.to_string(),
        provider_type,
        name: name.to_string(),
        base_url: normalized_base,
        managed: false,
        reachable,
        status: if reachable && models.is_empty() {
            "missing-model".to_string()
        } else if reachable {
            "reachable".to_string()
        } else {
            diagnostic_code
                .clone()
                .unwrap_or_else(|| "unreachable".to_string())
        },
        model_count: models.len(),
        models,
        context_limit,
        output_limit,
        endpoints,
        build_info: None,
        diagnostic_code,
        credential_configured: Some(credential_configured),
        error: diagnostic_error.or_else(|| {
            (!reachable).then(|| "No OpenAI-compatible /v1/models response.".to_string())
        }),
        hints: if reachable {
            vec!["OpenAI-compatible model listing is reachable.".to_string()]
        } else {
            vec![
                "Start this provider or update its base URL in the future provider settings."
                    .to_string(),
            ]
        },
    }
}

pub fn normalize_openai_base_url(base_url: &str) -> String {
    let mut value = base_url.trim().trim_end_matches('/').to_string();
    if value.ends_with("/v1") {
        return value;
    }
    value.push_str("/v1");
    value
}

async fn probe_ok(url: &str) -> bool {
    get_json(url).await.is_ok()
}

async fn get_json(url: &str) -> anyhow::Result<Value> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(1200))
        .connect_timeout(Duration::from_millis(500))
        .build()?;
    let response = client.get(url).send().await?;
    if !response.status().is_success() {
        anyhow::bail!("HTTP {}", response.status());
    }
    Ok(response.json::<Value>().await?)
}

async fn get_openai_models(
    url: &str,
    api_key: Option<&str>,
) -> Result<Vec<ProviderModelInfo>, ProviderProbeFailure> {
    let value = get_json_with_auth(url, api_key).await?;
    parse_openai_models(value)
        .map_err(|error| ProviderProbeFailure::InvalidResponse(error.to_string()))
}

async fn get_json_with_auth(
    url: &str,
    api_key: Option<&str>,
) -> Result<Value, ProviderProbeFailure> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(2500))
        .connect_timeout(Duration::from_millis(1000))
        .build()
        .map_err(|error| ProviderProbeFailure::Network(error.to_string()))?;
    let mut request = client.get(url);
    if let Some(api_key) = api_key.filter(|value| !value.trim().is_empty()) {
        request = request.bearer_auth(api_key);
    }
    let response = request
        .send()
        .await
        .map_err(|error| ProviderProbeFailure::Network(error.to_string()))?;
    if matches!(
        response.status(),
        reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
    ) {
        return Err(ProviderProbeFailure::Unauthorized);
    }
    if !response.status().is_success() {
        return Err(ProviderProbeFailure::Http(
            response.status().as_u16(),
            response
                .status()
                .canonical_reason()
                .unwrap_or("request failed")
                .to_string(),
        ));
    }
    response
        .json::<Value>()
        .await
        .map_err(|error| ProviderProbeFailure::InvalidResponse(error.to_string()))
}

fn parse_openai_models(value: Value) -> anyhow::Result<Vec<ProviderModelInfo>> {
    let parsed: OpenAiModelsResponse = serde_json::from_value(value)?;
    Ok(parsed
        .data
        .into_iter()
        .map(|model| ProviderModelInfo {
            id: model.id,
            name: model.name,
            context_limit: model
                .max_context_length
                .or(model.context_length)
                .or(model.context_window),
            output_limit: model.max_output_tokens,
        })
        .collect())
}

fn parse_ollama_tags(value: Value) -> Vec<ProviderModelInfo> {
    serde_json::from_value::<OllamaTagsResponse>(value)
        .map(|response| {
            response
                .models
                .into_iter()
                .filter_map(|model| model.name.or(model.model))
                .map(|id| ProviderModelInfo {
                    id,
                    name: None,
                    context_limit: None,
                    output_limit: None,
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::{
        parse_ollama_tags, parse_openai_models, provider_failure_code, ProviderProbeFailure,
    };
    use serde_json::json;

    #[test]
    fn parses_openai_model_limits() {
        let models = parse_openai_models(json!({
            "object": "list",
            "data": [{
                "id": "qwen3",
                "max_context_length": 32768,
                "max_output_tokens": 4096
            }]
        }))
        .expect("models should parse");

        assert_eq!(models[0].id, "qwen3");
        assert_eq!(models[0].context_limit, Some(32768));
        assert_eq!(models[0].output_limit, Some(4096));
    }

    #[test]
    fn parses_ollama_tags() {
        let models = parse_ollama_tags(json!({
            "models": [{ "name": "llama3.2:latest" }]
        }));

        assert_eq!(models[0].id, "llama3.2:latest");
    }

    #[test]
    fn provider_auth_diagnostic_never_conflates_missing_and_invalid_keys() {
        assert_eq!(
            provider_failure_code(&ProviderProbeFailure::Unauthorized, false),
            "missing_api_key"
        );
        assert_eq!(
            provider_failure_code(&ProviderProbeFailure::Unauthorized, true),
            "invalid_api_key"
        );
        assert_eq!(
            provider_failure_code(&ProviderProbeFailure::Network("offline".to_string()), true),
            "network_failure"
        );
    }
}
