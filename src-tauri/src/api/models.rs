use crate::api::errors::{ApiErrorResponse, ApiResult};
use crate::state::{LoadProgress, ModelLoadState, ModelStats, SharedState};
use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::Json,
};
use serde::Serialize;
use std::collections::HashMap;
use tokio::task;

// ── Load / Unload ──────────────────────────────────────────────────────

/// Resolve an `ib:*` contract through the shared exact alias manifest.  A
/// targeted rescan makes aliases reliable in headless mode before the Models
/// screen has populated the registry.
pub(crate) async fn resolve_managed_alias_for_api(
    state: &SharedState,
    requested: &str,
) -> Result<Option<String>, ApiErrorResponse> {
    let Some(spec) = crate::models::aliases::alias_spec(requested) else {
        return Ok(None);
    };

    if let Some(model) = {
        let app = state.read().await;
        crate::models::aliases::resolve_alias(app.model_registry.list(), requested).cloned()
    } {
        return Ok(Some(model.filename));
    }

    let scan_dirs = {
        let app = state.read().await;
        app.config.models.scan_dirs.clone()
    };
    let scanned = task::spawn_blocking(move || crate::models::scanner::scan_all(&scan_dirs))
        .await
        .map_err(|error| {
            ApiErrorResponse::service_unavailable(format!(
                "Could not scan models while resolving '{}': {error}",
                spec.alias
            ))
        })?;
    let resolved = crate::models::aliases::resolve_alias(&scanned, requested)
        .map(|model| model.filename.clone());
    state.write().await.model_registry.update(scanned);

    resolved.map(Some).ok_or_else(|| {
        ApiErrorResponse::coded(
            StatusCode::NOT_FOUND,
            format!(
                "Managed alias '{}' is unavailable. Install or scan one of the exact reviewed files: {}.",
                spec.alias,
                spec.candidates
                    .iter()
                    .map(|candidate| candidate.filename)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            "missing_model",
        )
    })
}

#[derive(serde::Deserialize)]
pub struct LoadModelRequest {
    pub model: String,
    #[serde(
        default,
        alias = "context_size",
        alias = "contextLength",
        alias = "context_length",
        alias = "contextlength",
        alias = "ctx_size",
        alias = "n_ctx",
        alias = "maxContextLength",
        alias = "num_ctx",
        alias = "numCtx"
    )]
    pub context_size: Option<u32>,
    #[serde(
        default,
        alias = "gpuLayers",
        alias = "gpu_layers",
        alias = "n_gpu_layers"
    )]
    pub gpu_layers: Option<i32>,
    #[serde(default)]
    pub threads: Option<u32>,
    #[serde(default, alias = "threadsBatch", alias = "threads_batch")]
    pub threads_batch: Option<u32>,
    #[serde(default, alias = "batchSize", alias = "batch_size")]
    pub batch_size: Option<u32>,
    #[serde(default, alias = "ubatchSize", alias = "ubatch_size")]
    pub ubatch_size: Option<u32>,
    #[serde(default, alias = "flashAttn", alias = "flash_attn")]
    pub flash_attn: Option<bool>,
    #[serde(default, alias = "useMmap", alias = "use_mmap")]
    pub use_mmap: Option<bool>,
    #[serde(default, alias = "useMlock", alias = "use_mlock")]
    pub use_mlock: Option<bool>,
    #[serde(default, alias = "contBatching", alias = "cont_batching")]
    pub cont_batching: Option<bool>,
    #[serde(default, alias = "parallelSlots", alias = "parallel_slots")]
    pub parallel_slots: Option<u32>,
    #[serde(default, alias = "mainGpu", alias = "main_gpu")]
    pub main_gpu: Option<i32>,
    #[serde(default, alias = "kvCachePrecision", alias = "kv_cache_precision")]
    pub kv_cache_precision: Option<String>,
    #[serde(
        default,
        alias = "kvCacheTypeK",
        alias = "kv_cache_type_k",
        alias = "cacheTypeK",
        alias = "cache_type_k"
    )]
    pub kv_cache_type_k: Option<String>,
    #[serde(
        default,
        alias = "kvCacheTypeV",
        alias = "kv_cache_type_v",
        alias = "cacheTypeV",
        alias = "cache_type_v"
    )]
    pub kv_cache_type_v: Option<String>,
    #[serde(default, alias = "kvUnified", alias = "kv_unified")]
    pub kv_unified: Option<bool>,
    #[serde(default, alias = "noWarmup", alias = "no_warmup")]
    pub no_warmup: Option<bool>,
    #[serde(default, alias = "ctxShift", alias = "ctx_shift")]
    pub ctx_shift: Option<bool>,
    #[serde(default, alias = "hfRepo", alias = "hf_repo", alias = "repo_id")]
    pub hf_repo: Option<String>,
    #[serde(default, alias = "hfFile", alias = "hf_file", alias = "file")]
    pub hf_file: Option<String>,
    #[serde(default, alias = "fit", alias = "fit_mode")]
    pub fit_mode: Option<String>,
    #[serde(
        default,
        alias = "cacheRam",
        alias = "cache_ram",
        alias = "cache_ram_mb"
    )]
    pub cache_ram_mb: Option<u32>,
    #[serde(default)]
    pub ctxcp: Option<u32>,
    #[serde(default, alias = "jinja", alias = "use_jinja")]
    pub use_jinja: Option<bool>,
    #[serde(default, alias = "reasoning", alias = "reasoning_mode")]
    pub reasoning_mode: Option<String>,
    #[serde(default, alias = "reasoningEffort")]
    pub reasoning_effort: Option<String>,
    #[serde(default, alias = "reasoningPreserve", alias = "reasoning_preserve")]
    pub reasoning_preserve: Option<bool>,
    #[serde(default, alias = "templateMode", alias = "template_mode")]
    pub template_mode: Option<String>,
    #[serde(default, alias = "templateName", alias = "template_name")]
    pub template_name: Option<String>,
    #[serde(default, alias = "customTemplatePath", alias = "custom_template_path")]
    pub custom_template_path: Option<String>,
    #[serde(
        default,
        alias = "chatTemplateKwargs",
        alias = "chat_template_kwargs",
        alias = "chat_template_kwargs_json"
    )]
    pub chat_template_kwargs_json: Option<String>,
    #[serde(
        default,
        alias = "draftModelPath",
        alias = "draft_model",
        alias = "draftModel",
        alias = "spec_draft_model",
        alias = "specDraftModel"
    )]
    pub draft_model_path: Option<String>,
    #[serde(default, alias = "specType", alias = "spec_type")]
    pub spec_type: Option<String>,
    #[serde(
        default,
        alias = "specDraftNMax",
        alias = "spec_draft_n_max",
        alias = "spec_draft_tokens",
        alias = "draftNMax"
    )]
    pub spec_draft_n_max: Option<u32>,
    #[serde(
        default,
        alias = "draftMaxTokens",
        alias = "draft_max",
        alias = "draftMax"
    )]
    pub draft_max_tokens: Option<u32>,
    #[serde(
        default,
        alias = "draftMinTokens",
        alias = "draft_min",
        alias = "draftMin"
    )]
    pub draft_min_tokens: Option<u32>,
    #[serde(default, alias = "draftPMin", alias = "draft_p_min")]
    pub draft_p_min: Option<f32>,
    #[serde(default, alias = "extraArgs", alias = "extra_args")]
    pub extra_args: Option<Vec<String>>,
    #[serde(default, alias = "attachMmproj", alias = "attach_mmproj")]
    pub attach_mmproj: Option<bool>,
    #[serde(default)]
    pub echo_load_config: bool,
    #[serde(default, alias = "forceReload", alias = "force_reload")]
    pub force_reload: bool,
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

impl LoadModelRequest {
    fn requested_context_size(&self) -> Option<u32> {
        self.context_size
            .filter(|value| *value > 0)
            .or_else(|| {
                self.extra
                    .get("load_config")
                    .or_else(|| self.extra.get("loadConfig"))
                    .and_then(crate::api::completions::extract_context_size_from_value)
            })
            .or_else(|| crate::api::completions::extract_context_size_from_hash_map(&self.extra))
    }
}

/// LM Studio-compatible load response.
#[derive(serde::Serialize)]
pub struct LoadModelResponse {
    /// Always `"llm"` for GGUF models.
    #[serde(rename = "type")]
    pub model_type: String,
    /// Identifier of the loaded instance (matches the model filename).
    pub instance_id: String,
    /// Time taken to load the model in seconds.
    pub load_time_seconds: f64,
    /// `"loaded"` on success.
    pub status: String,
    /// Echoed load config (only when `echo_load_config: true` in request).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_config: Option<LoadConfig>,
    // InferenceBridge extensions
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<LoadProgress>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_info: Option<ModelStats>,
}

#[derive(serde::Serialize)]
pub struct LoadConfig {
    pub context_length: u32,
}

pub async fn load_model(
    State(state): State<SharedState>,
    Json(req): Json<LoadModelRequest>,
) -> ApiResult<Json<LoadModelResponse>> {
    let model_name = resolve_managed_alias_for_api(&state, &req.model)
        .await?
        .unwrap_or_else(|| req.model.clone());
    let context_size = req.requested_context_size();
    let echo_load_config = req.echo_load_config;

    tracing::info!(
        model = %model_name,
        requested_context_size = context_size,
        "Native model load requested"
    );

    let load_start = std::time::Instant::now();
    let mutex = state.read().await.model_load_mutex.clone();
    let transition = mutex.lock().await;
    crate::commands::model::load_idle_model_locked(
        state.clone(),
        model_name.clone(),
        context_size,
        crate::commands::model::RuntimeLoadOverrides {
            gpu_layers: req.gpu_layers,
            threads: req.threads,
            threads_batch: req.threads_batch,
            batch_size: req.batch_size,
            ubatch_size: req.ubatch_size,
            flash_attn: req.flash_attn,
            use_mmap: req.use_mmap,
            use_mlock: req.use_mlock,
            cont_batching: req.cont_batching,
            parallel_slots: req.parallel_slots,
            main_gpu: req.main_gpu,
            kv_cache_precision: req.kv_cache_precision.clone(),
            cache_type_k: req.kv_cache_type_k.clone(),
            cache_type_v: req.kv_cache_type_v.clone(),
            kv_unified: req.kv_unified,
            no_warmup: req.no_warmup,
            ctx_shift: req.ctx_shift,
            hf_repo: req.hf_repo.clone(),
            hf_file: req.hf_file.clone(),
            fit_mode: req.fit_mode.clone(),
            cache_ram_mb: req.cache_ram_mb,
            ctxcp: req.ctxcp,
            use_jinja: req.use_jinja,
            reasoning_mode: req.reasoning_mode.clone(),
            reasoning_effort: req.reasoning_effort.clone(),
            reasoning_preserve: req.reasoning_preserve,
            template_mode: req.template_mode.clone(),
            template_name: req.template_name.clone(),
            custom_template_path: req.custom_template_path.clone(),
            chat_template_kwargs_json: req.chat_template_kwargs_json.clone(),
            draft_model_path: req.draft_model_path.clone(),
            spec_type: req.spec_type.clone(),
            spec_draft_n_max: req.spec_draft_n_max,
            draft_max_tokens: req.draft_max_tokens,
            draft_min_tokens: req.draft_min_tokens,
            draft_p_min: req.draft_p_min,
            extra_args: req.extra_args.clone(),
            attach_mmproj: req.attach_mmproj,
            force_reload: req.force_reload,
            ..Default::default()
        },
        &transition,
    )
    .await
    .map_err(|error| {
        ApiErrorResponse::service_unavailable(format!(
            "Failed to load model '{model_name}': {error}"
        ))
    })?;
    let load_time_seconds = load_start.elapsed().as_secs_f64();

    let s = state.read().await;
    let loaded_name = s.loaded_model.clone().unwrap_or_else(|| model_name.clone());
    let actual_ctx = s
        .model_stats
        .as_ref()
        .map(|st| st.context_size)
        .or_else(|| {
            s.last_launch_preview
                .as_ref()
                .and_then(|preview| preview.context_size)
        })
        .or(context_size)
        .unwrap_or(0);

    Ok(Json(LoadModelResponse {
        model_type: "llm".to_string(),
        instance_id: loaded_name,
        load_time_seconds,
        status: "loaded".to_string(),
        load_config: echo_load_config.then_some(LoadConfig {
            context_length: actual_ctx,
        }),
        progress: s.model_load_progress.clone(),
        model_info: s.model_stats.clone(),
    }))
}

#[cfg(test)]
mod tests {
    use super::{LoadModelRequest, ModelArchitecture};

    #[test]
    fn model_architecture_advertises_image_input_only_for_vision_models() {
        assert_eq!(
            ModelArchitecture::for_vision_capability(false),
            ModelArchitecture {
                input_modalities: vec!["text".to_string()],
                output_modalities: vec!["text".to_string()],
            }
        );
        assert_eq!(
            ModelArchitecture::for_vision_capability(true),
            ModelArchitecture {
                input_modalities: vec!["text".to_string(), "image".to_string()],
                output_modalities: vec!["text".to_string()],
            }
        );
    }

    #[test]
    fn model_architecture_accepts_upstream_modality_metadata() {
        let architecture: ModelArchitecture = serde_json::from_str(
            r#"{"input_modalities":["text","image"],"output_modalities":["text"]}"#,
        )
        .expect("architecture should deserialize");

        assert!(architecture
            .input_modalities
            .iter()
            .any(|modality| modality == "image"));
    }

    #[test]
    fn deserializes_context_length_alias_for_model_load() {
        let request: LoadModelRequest = serde_json::from_str(
            r#"{
                "model": "Qwen3.5-9B-Q4_K_S.gguf",
                "contextLength": 32768
            }"#,
        )
        .expect("request should deserialize");

        assert_eq!(request.requested_context_size(), Some(32768));
    }

    #[test]
    fn deserializes_force_reload_alias_for_model_load() {
        let request: LoadModelRequest = serde_json::from_str(
            r#"{
                "model": "Qwen3.6-35B.gguf",
                "context_size": 16384,
                "force_reload": true
            }"#,
        )
        .expect("load request should parse force_reload");

        assert!(request.force_reload);
        assert_eq!(request.requested_context_size(), Some(16384));
    }

    #[test]
    fn deserializes_attach_mmproj_alias_for_model_load() {
        let request: LoadModelRequest = serde_json::from_str(
            r#"{
                "model": "Tess-4-27B-Q4_K_M.gguf",
                "attachMmproj": false
            }"#,
        )
        .expect("load request should parse attachMmproj");

        assert_eq!(request.attach_mmproj, Some(false));
    }

    #[test]
    fn deserializes_tess_runtime_load_controls() {
        let request: LoadModelRequest = serde_json::from_str(
            r#"{
                "model": "Tess-4-27B-Q4_K_M.gguf",
                "contextLength": 32768,
                "gpuLayers": -1,
                "parallel_slots": 1,
                "flashAttn": true,
                "kvCachePrecision": "custom",
                "cache_type_k": "q8_0",
                "kvCacheTypeV": "f16",
                "kvUnified": true,
                "cont_batching": true,
                "threads": 8,
                "batchSize": 2048,
                "ubatch_size": 512,
                "ctxShift": false,
                "attachMmproj": true
            }"#,
        )
        .expect("Tess load controls should deserialize");

        assert_eq!(request.requested_context_size(), Some(32_768));
        assert_eq!(request.gpu_layers, Some(-1));
        assert_eq!(request.parallel_slots, Some(1));
        assert_eq!(request.flash_attn, Some(true));
        assert_eq!(request.kv_cache_precision.as_deref(), Some("custom"));
        assert_eq!(request.kv_cache_type_k.as_deref(), Some("q8_0"));
        assert_eq!(request.kv_cache_type_v.as_deref(), Some("f16"));
        assert_eq!(request.kv_unified, Some(true));
        assert_eq!(request.cont_batching, Some(true));
        assert_eq!(request.threads, Some(8));
        assert_eq!(request.batch_size, Some(2048));
        assert_eq!(request.ubatch_size, Some(512));
        assert_eq!(request.ctx_shift, Some(false));
        assert_eq!(request.attach_mmproj, Some(true));
    }

    #[test]
    fn deserializes_helixclaw_snake_case_context_length() {
        // Exact payload HelixClaw sends: {"context_length":32768,"model":"qwen/qwen3.5-4b"}
        let request: LoadModelRequest = serde_json::from_str(
            r#"{
                "model": "qwen/qwen3.5-4b",
                "context_length": 32768
            }"#,
        )
        .expect("request should deserialize");

        assert_eq!(
            request.requested_context_size(),
            Some(32768),
            "context_length should be picked up as context_size"
        );
        // Also verify it's not swallowed by flatten extra
        assert!(
            !request.extra.contains_key("context_length"),
            "context_length should NOT end up in extra (flatten)"
        );
    }

    #[test]
    fn deserializes_draft_mtp_load_options() {
        let request: LoadModelRequest = serde_json::from_str(
            r#"{
                "model": "gemma-4-26B-A4B-it-QAT-Q4_0.gguf",
                "context_size": 49152,
                "draft_model_path": "C:\\models\\gemma-draft.gguf",
                "spec_type": "draft-mtp",
                "spec_draft_n_max": 3
            }"#,
        )
        .expect("request should deserialize");

        assert_eq!(
            request.draft_model_path.as_deref(),
            Some("C:\\models\\gemma-draft.gguf")
        );
        assert_eq!(request.spec_type.as_deref(), Some("draft-mtp"));
        assert_eq!(request.spec_draft_n_max, Some(3));
    }

    #[test]
    fn path_style_model_name_find_resolves() {
        // Test that "qwen/qwen3.5-4b" matches "Qwen3.5-4B-Q4_K_M.gguf"
        // This uses the completions helper
        assert!(
            crate::api::completions::loaded_model_matches_request_pub(
                "Qwen3.5-4B-Q4_K_M.gguf",
                "qwen/qwen3.5-4b"
            ),
            "path-style name should match loaded model"
        );
    }

    #[test]
    fn deserializes_nested_context_length_alias_for_model_load() {
        let request: LoadModelRequest = serde_json::from_str(
            r#"{
                "model": "Qwen3.5-9B-Q4_K_S.gguf",
                "load_config": {
                    "context_size": 32768
                }
            }"#,
        )
        .expect("request should deserialize");

        assert_eq!(request.requested_context_size(), Some(32768));
    }
}

/// LM Studio-compatible unload.  Accepts `{"instance_id": "..."}` or
/// `{"model": "..."}` — both are treated as the model identifier.
#[derive(serde::Deserialize, Default)]
pub struct UnloadModelRequest {
    #[serde(default)]
    pub instance_id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

pub async fn unload_model(
    State(state): State<SharedState>,
    body: Option<Json<UnloadModelRequest>>,
) -> ApiResult<Json<serde_json::Value>> {
    let instance_id = body.and_then(|b| b.instance_id.clone().or_else(|| b.model.clone()));

    // Fall back to the currently loaded model if no body was sent.
    let instance_id = match instance_id {
        Some(id) => Some(id),
        None => {
            let s = state.read().await;
            s.loaded_model.clone()
        }
    };

    crate::commands::model::unload_idle_model(state, instance_id.as_deref())
        .await
        .map_err(ApiErrorResponse::service_unavailable)?;
    Ok(Json(serde_json::json!({
        "instance_id": instance_id,
        "status": "unloaded"
    })))
}

// ── OpenAI-compatible /v1/models ────────────────────────────────────────

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Serialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}

/// OpenAI-spec model object.  Required fields: id, object, created, owned_by.
#[derive(Serialize, Clone)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    /// Modern llama.cpp/LM Studio-compatible modality discovery.  Keep this
    /// separate from runtime readiness: an image-capable model can still be
    /// unavailable for images when its projector is not attached.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<ModelArchitecture>,
    // LM Studio / InferenceBridge extensions — always included so HelixClaw
    // and similar clients can discover context window & load state.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub active: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_context_length: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
    pub reasoning: ReasoningCapability,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub template_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub template_source: Option<String>,
    /// Static model capability, distinct from whether the currently loaded
    /// runtime actually attached its projector.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_vision: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision_runtime_ready: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_repo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_source_repo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_active_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_model_type: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hf_architectures: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_base_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_context_window: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_transformers_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_generation_temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_generation_top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_generation_top_k: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_generation_repetition_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_generation_do_sample: Option<bool>,
    pub provider_type: String,
    pub provider_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_base_url: Option<String>,
    pub provider_managed: bool,
}

#[derive(Debug, Serialize, serde::Deserialize, Clone, PartialEq, Eq)]
pub struct ModelArchitecture {
    pub input_modalities: Vec<String>,
    pub output_modalities: Vec<String>,
}

impl ModelArchitecture {
    fn text_only() -> Self {
        Self {
            input_modalities: vec!["text".to_string()],
            output_modalities: vec!["text".to_string()],
        }
    }

    fn for_vision_capability(supports_vision: bool) -> Self {
        let mut architecture = Self::text_only();
        if supports_vision {
            architecture.input_modalities.push("image".to_string());
        }
        architecture
    }
}

#[derive(Serialize, Clone)]
pub struct ModelDetailResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    pub active: bool,
    pub path: String,
    pub size_bytes: u64,
    pub size_gb: f64,
    pub family: String,
    pub supports_tools: bool,
    pub supports_reasoning: bool,
    pub supports_vision: bool,
    pub context_window: Option<u32>,
    pub max_context_length: Option<u32>,
    pub max_output_tokens: Option<u32>,
    pub quant: Option<String>,
    pub tool_call_format: String,
    pub think_tag_style: String,
    pub reasoning: ReasoningCapability,
    pub template_mode: Option<String>,
    pub template_source: Option<String>,
    pub vision_runtime_ready: bool,
    pub mmproj_status: String,
    pub vision_block_reason: Option<String>,
    pub hf_repo: Option<String>,
    pub hf_file: Option<String>,
    pub hf_has_repo_template: bool,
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
}

#[derive(Serialize, Clone)]
pub struct ReasoningCapability {
    pub supported: bool,
    pub separates_content: bool,
    pub effort_values: Vec<String>,
    pub supports_reasoning_tokens: bool,
    pub default_effort: Option<String>,
}

// ── Model stats ─────────────────────────────────────────────────────────

#[derive(serde::Deserialize)]
pub struct ModelStatsRequest {
    pub model: Option<String>,
}

#[derive(Serialize)]
pub struct ModelStatsResponse {
    pub requested_model: Option<String>,
    pub active_model: Option<String>,
    pub matches_active_model: bool,
    pub state: ModelLoadState,
    pub progress: Option<LoadProgress>,
    pub stats: Option<ModelStats>,
    pub model: Option<ModelDetailResponse>,
}

// ── Handlers ────────────────────────────────────────────────────────────

pub async fn list_models(State(state): State<SharedState>) -> Json<ModelsResponse> {
    if let Some(response) = list_active_upstream_models(&state).await {
        return Json(response);
    }

    let snapshot = get_or_scan_models(&state).await;
    let loaded = snapshot.loaded_model.as_deref();
    let loaded_ctx = snapshot.loaded_context_size;

    let data: Vec<ModelObject> = snapshot
        .models
        .iter()
        .map(|model| {
            model_object_from_scanned(model, loaded, loaded_ctx, snapshot.launch_preview.as_ref())
        })
        .collect();

    Json(ModelsResponse {
        object: "list".to_string(),
        data,
    })
}

#[derive(serde::Deserialize)]
struct UpstreamModelsResponse {
    #[serde(default)]
    data: Vec<UpstreamModelObject>,
}

#[derive(serde::Deserialize)]
struct UpstreamModelObject {
    id: String,
    #[serde(default)]
    created: Option<u64>,
    #[serde(default)]
    owned_by: Option<String>,
    #[serde(default)]
    max_context_length: Option<u32>,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    context_window: Option<u32>,
    #[serde(default)]
    architecture: Option<ModelArchitecture>,
}

async fn list_active_upstream_models(state: &SharedState) -> Option<ModelsResponse> {
    let (active, lm_studio, sglang) = {
        let s = state.read().await;
        (
            s.config.providers.active.clone(),
            s.config.providers.lm_studio.clone(),
            s.config.providers.sglang.clone(),
        )
    };

    let (provider_name, provider_type, base_url, api_key) = match active.as_str() {
        "lm_studio" if lm_studio.enabled => (
            "LM Studio",
            "lm_studio",
            lm_studio.base_url,
            lm_studio.api_key,
        ),
        "sglang" if sglang.enabled => ("SGLang", "sglang", sglang.base_url, sglang.api_key),
        _ => return None,
    };

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .ok()?;
    let mut request = client.get(format!(
        "{}/models",
        crate::providers::normalize_openai_base_url(&base_url)
    ));
    if let Some(api_key) = api_key.filter(|value| !value.trim().is_empty()) {
        request = request.bearer_auth(api_key);
    }
    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    let upstream: UpstreamModelsResponse = response.json().await.ok()?;
    let now = now_unix_secs();
    let data = upstream
        .data
        .into_iter()
        .map(|model| {
            let supports_vision = model.architecture.as_ref().map(|architecture| {
                architecture
                    .input_modalities
                    .iter()
                    .any(|modality| modality.eq_ignore_ascii_case("image"))
            });
            ModelObject {
                id: model.id,
                object: "model".to_string(),
                created: model.created.unwrap_or(now),
                owned_by: model.owned_by.unwrap_or_else(|| provider_type.to_string()),
                architecture: model.architecture,
                active: true,
                max_context_length: model
                    .max_context_length
                    .or(model.context_length)
                    .or(model.context_window),
                state: Some("external".to_string()),
                reasoning: ReasoningCapability {
                    supported: false,
                    separates_content: false,
                    effort_values: Vec::new(),
                    supports_reasoning_tokens: false,
                    default_effort: None,
                },
                template_mode: None,
                template_source: Some(provider_type.to_string()),
                supports_vision,
                vision_runtime_ready: None,
                mmproj_status: None,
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
                provider_type: provider_type.to_string(),
                provider_name: provider_name.to_string(),
                provider_base_url: Some(crate::providers::normalize_openai_base_url(&base_url)),
                provider_managed: false,
            }
        })
        .collect();

    Some(ModelsResponse {
        object: "list".to_string(),
        data,
    })
}

pub async fn get_model(
    State(state): State<SharedState>,
    Path(model_name): Path<String>,
) -> Result<Json<ModelDetailResponse>, StatusCode> {
    let snapshot = get_or_scan_models(&state).await;
    let loaded = snapshot.loaded_model.as_deref();
    let loaded_ctx = snapshot.loaded_context_size;
    let Some(model) = find_model_in_snapshot(&snapshot.models, &model_name) else {
        return Err(StatusCode::NOT_FOUND);
    };

    Ok(Json(model_detail_from_scanned(
        model,
        loaded,
        loaded_ctx,
        snapshot.launch_preview.as_ref(),
    )))
}

pub async fn model_stats(
    State(state): State<SharedState>,
    Json(req): Json<ModelStatsRequest>,
) -> Result<Json<ModelStatsResponse>, StatusCode> {
    model_stats_inner(state, req.model).await
}

pub async fn current_model_stats(
    State(state): State<SharedState>,
) -> Result<Json<ModelStatsResponse>, StatusCode> {
    model_stats_inner(state, None).await
}

async fn model_stats_inner(
    state: SharedState,
    requested_model: Option<String>,
) -> Result<Json<ModelStatsResponse>, StatusCode> {
    let requested_model = requested_model
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());

    if requested_model.is_none() {
        let s = state.read().await;
        let active_model = s.loaded_model.clone();
        let matches_active_model = active_model.is_some();
        let (state_value, progress, stats, _) =
            effective_model_stats_state(&s, matches_active_model);
        return Ok(Json(ModelStatsResponse {
            requested_model: active_model.clone(),
            active_model,
            matches_active_model,
            state: state_value,
            progress,
            stats,
            model: None,
        }));
    }

    let snapshot = get_or_scan_models(&state).await;
    let active_model = snapshot.loaded_model.clone();
    let loaded_ctx = snapshot.loaded_context_size;

    let model = requested_model
        .as_ref()
        .and_then(|name| find_model_in_snapshot(&snapshot.models, name))
        .cloned();

    if requested_model.is_some() && model.is_none() {
        return Err(StatusCode::NOT_FOUND);
    }

    let (state_value, progress, stats, matches_active_model) = {
        let s = state.read().await;
        let matches_active = requested_model
            .as_deref()
            .and_then(|name| {
                model
                    .as_ref()
                    .map(|model| model_matches_runtime(name, &model.filename, &s))
            })
            .unwrap_or(false);

        if requested_model.is_none() || matches_active {
            effective_model_stats_state(&s, matches_active)
        } else {
            (ModelLoadState::Idle, None, None, false)
        }
    };

    Ok(Json(ModelStatsResponse {
        requested_model: requested_model.clone(),
        active_model: active_model.clone(),
        matches_active_model,
        state: state_value,
        progress,
        stats,
        model: model.map(|model| {
            model_detail_from_scanned(
                &model,
                active_model.as_deref(),
                loaded_ctx,
                snapshot.launch_preview.as_ref(),
            )
        }),
    }))
}

// ── Snapshot / scanning ─────────────────────────────────────────────────

fn effective_model_stats_state(
    state: &crate::state::AppState,
    matches_active_model: bool,
) -> (
    ModelLoadState,
    Option<LoadProgress>,
    Option<ModelStats>,
    bool,
) {
    let running = matches!(
        state.process.state(),
        crate::engine::process::ProcessState::Running
    );
    let has_loaded_model = state.loaded_model.is_some() || state.model_stats.is_some();
    if running && has_loaded_model && matches_active_model {
        return (
            ModelLoadState::Loaded,
            state
                .model_load_progress
                .as_ref()
                .filter(|progress| progress.done)
                .cloned(),
            state.model_stats.clone(),
            matches_active_model,
        );
    }

    (
        state.model_load_state.clone(),
        state.model_load_progress.clone(),
        state.model_stats.clone(),
        matches_active_model,
    )
}

#[derive(Clone)]
struct ModelRegistrySnapshot {
    models: Vec<crate::models::scanner::ScannedModel>,
    loaded_model: Option<String>,
    loaded_context_size: Option<u32>,
    launch_preview: Option<crate::engine::process::LaunchPreview>,
}

async fn get_or_scan_models(state: &SharedState) -> ModelRegistrySnapshot {
    {
        let s = state.read().await;
        if !s.model_registry.list().is_empty() {
            return ModelRegistrySnapshot {
                models: s.model_registry.list().to_vec(),
                loaded_model: s.loaded_model.clone(),
                loaded_context_size: s
                    .model_stats
                    .as_ref()
                    .map(|st| st.context_size)
                    .filter(|v| *v > 0),
                launch_preview: s.last_launch_preview.clone(),
            };
        }
    }

    let scan_dirs = {
        let s = state.read().await;
        s.config.models.scan_dirs.clone()
    };
    let scanned = task::spawn_blocking(move || crate::models::scanner::scan_all(&scan_dirs))
        .await
        .unwrap_or_default();
    let count = scanned.len();

    let mut s = state.write().await;
    if s.model_registry.list().is_empty() {
        s.model_registry.update(scanned.clone());
        tracing::info!(count, "API model listing triggered registry auto-scan");
    }

    ModelRegistrySnapshot {
        models: s.model_registry.list().to_vec(),
        loaded_model: s.loaded_model.clone(),
        loaded_context_size: s
            .model_stats
            .as_ref()
            .map(|st| st.context_size)
            .filter(|v| *v > 0),
        launch_preview: s.last_launch_preview.clone(),
    }
}

// ── Helpers ─────────────────────────────────────────────────────────────

fn find_model_in_snapshot<'a>(
    models: &'a [crate::models::scanner::ScannedModel],
    name: &str,
) -> Option<&'a crate::models::scanner::ScannedModel> {
    let lower = name.to_lowercase();

    if let Some(model) = models.iter().find(|model| {
        let filename = model.filename.to_lowercase();
        filename == lower || filename.trim_end_matches(".gguf") == lower
    }) {
        return Some(model);
    }

    models
        .iter()
        .find(|model| model.filename.to_lowercase().contains(&lower))
}

fn model_matches_runtime(requested: &str, canonical: &str, state: &crate::state::AppState) -> bool {
    let requested_matches_loaded = state
        .loaded_model
        .as_deref()
        .map(|loaded| names_match(loaded, requested) || names_match(loaded, canonical))
        .unwrap_or(false);

    if requested_matches_loaded {
        return true;
    }

    let progress_mentions_model = state.model_load_progress.as_ref().map(|progress| {
        let message = progress.message.to_lowercase();
        let requested = requested.to_lowercase();
        let canonical = canonical.to_lowercase();
        message.contains(&requested) || message.contains(&canonical)
    });

    if progress_mentions_model.unwrap_or(false) {
        return true;
    }

    state
        .model_stats
        .as_ref()
        .map(|stats| names_match(&stats.model, requested) || names_match(&stats.model, canonical))
        .unwrap_or(false)
}

fn names_match(left: &str, right: &str) -> bool {
    let left = left.to_lowercase();
    let right = right.to_lowercase();
    left == right
        || left.trim_end_matches(".gguf") == right
        || left == right.trim_end_matches(".gguf")
}

fn model_object_from_scanned(
    model: &crate::models::scanner::ScannedModel,
    loaded_model: Option<&str>,
    _loaded_ctx: Option<u32>,
    launch_preview: Option<&crate::engine::process::LaunchPreview>,
) -> ModelObject {
    let is_active = loaded_model
        .map(|loaded| names_match(loaded, &model.filename))
        .unwrap_or(false);
    let (vision_runtime_ready, mmproj_status, _vision_block_reason) =
        vision_runtime_info(model, is_active, launch_preview);

    ModelObject {
        id: model.filename.clone(),
        object: "model".to_string(),
        created: now_unix_secs(),
        owned_by: "inference-bridge".to_string(),
        architecture: Some(ModelArchitecture::for_vision_capability(
            model.profile.supports_vision,
        )),
        active: is_active,
        max_context_length: model.profile.max_context_window,
        state: Some(if is_active { "loaded" } else { "not-loaded" }.to_string()),
        reasoning: reasoning_capability(&model.profile),
        template_mode: launch_preview
            .filter(|_| is_active)
            .map(|preview| preview.template_mode.clone()),
        template_source: launch_preview
            .filter(|_| is_active)
            .and_then(|preview| preview.template_source.clone()),
        supports_vision: Some(model.profile.supports_vision),
        vision_runtime_ready: Some(vision_runtime_ready),
        mmproj_status: Some(mmproj_status),
        hf_repo: model
            .hf_metadata
            .as_ref()
            .and_then(|metadata| metadata.repo_id.clone()),
        hf_file: model
            .hf_metadata
            .as_ref()
            .and_then(|metadata| metadata.file.clone()),
        hf_source_repo: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.source_repo_id.clone()),
        hf_active_revision: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.active_revision.clone()),
        hf_model_type: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.model_type.clone()),
        hf_architectures: model
            .hf_profile_hints
            .as_ref()
            .map(|hints| hints.architectures.clone())
            .unwrap_or_default(),
        hf_base_model: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.base_model.clone()),
        hf_context_window: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.context_length),
        hf_transformers_version: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.transformers_version.clone()),
        hf_generation_temperature: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_temperature),
        hf_generation_top_p: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_top_p),
        hf_generation_top_k: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_top_k),
        hf_generation_repetition_penalty: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_repetition_penalty),
        hf_generation_do_sample: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_do_sample),
        provider_type: "managed_llamacpp".to_string(),
        provider_name: "Managed llama.cpp".to_string(),
        provider_base_url: None,
        provider_managed: true,
    }
}

fn model_detail_from_scanned(
    model: &crate::models::scanner::ScannedModel,
    loaded_model: Option<&str>,
    loaded_ctx: Option<u32>,
    launch_preview: Option<&crate::engine::process::LaunchPreview>,
) -> ModelDetailResponse {
    use crate::models::profiles::ThinkTagStyle;

    let supports_tools = true;
    let _ = &model.profile.supports_parallel_tools;
    let supports_reasoning = !matches!(model.profile.think_tag_style, ThinkTagStyle::None);
    let is_active = loaded_model
        .map(|loaded| names_match(loaded, &model.filename))
        .unwrap_or(false);
    let (vision_runtime_ready, mmproj_status, vision_block_reason) =
        vision_runtime_info(model, is_active, launch_preview);

    ModelDetailResponse {
        id: model.filename.clone(),
        object: "model".to_string(),
        created: now_unix_secs(),
        owned_by: "inference-bridge".to_string(),
        active: is_active,
        path: model.path.to_string_lossy().to_string(),
        size_bytes: model.size_bytes,
        size_gb: model.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        family: model.profile.family.to_string(),
        supports_tools,
        supports_reasoning,
        supports_vision: model.profile.supports_vision,
        context_window: if is_active {
            loaded_ctx
        } else {
            model.profile.default_context_window
        },
        max_context_length: model.profile.max_context_window,
        max_output_tokens: model.profile.default_max_output_tokens,
        quant: extract_quant(&model.filename),
        tool_call_format: format!("{:?}", model.profile.tool_call_format),
        think_tag_style: format!("{:?}", model.profile.think_tag_style),
        reasoning: reasoning_capability(&model.profile),
        template_mode: launch_preview
            .filter(|_| is_active)
            .map(|preview| preview.template_mode.clone()),
        template_source: launch_preview
            .filter(|_| is_active)
            .and_then(|preview| preview.template_source.clone()),
        vision_runtime_ready,
        mmproj_status,
        vision_block_reason,
        hf_repo: model
            .hf_metadata
            .as_ref()
            .and_then(|metadata| metadata.repo_id.clone()),
        hf_file: model
            .hf_metadata
            .as_ref()
            .and_then(|metadata| metadata.file.clone()),
        hf_has_repo_template: model
            .hf_metadata
            .as_ref()
            .map(|metadata| metadata.has_repo_template)
            .unwrap_or(false),
        hf_source_repo: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.source_repo_id.clone()),
        hf_active_revision: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.active_revision.clone()),
        hf_model_type: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.model_type.clone()),
        hf_architectures: model
            .hf_profile_hints
            .as_ref()
            .map(|hints| hints.architectures.clone())
            .unwrap_or_default(),
        hf_base_model: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.base_model.clone()),
        hf_context_window: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.context_length),
        hf_transformers_version: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.transformers_version.clone()),
        hf_generation_temperature: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_temperature),
        hf_generation_top_p: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_top_p),
        hf_generation_top_k: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_top_k),
        hf_generation_repetition_penalty: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_repetition_penalty),
        hf_generation_do_sample: model
            .hf_profile_hints
            .as_ref()
            .and_then(|hints| hints.generation_do_sample),
    }
}

fn vision_runtime_info(
    model: &crate::models::scanner::ScannedModel,
    is_active: bool,
    launch_preview: Option<&crate::engine::process::LaunchPreview>,
) -> (bool, String, Option<String>) {
    if !model.profile.supports_vision {
        return (
            false,
            "not-capable".to_string(),
            Some("Model metadata does not advertise vision support".to_string()),
        );
    }

    if !is_active {
        return (
            false,
            "vision-capable".to_string(),
            Some("Model supports vision but is not the active runtime".to_string()),
        );
    }

    if launch_preview
        .and_then(|preview| preview.mmproj_path.as_ref())
        .is_some()
    {
        return (true, "vision-ready".to_string(), None);
    }

    (
        false,
        "mmproj-missing".to_string(),
        Some("Runtime is missing a matching mmproj sidecar".to_string()),
    )
}

fn reasoning_capability(profile: &crate::models::profiles::ModelProfile) -> ReasoningCapability {
    let supported = !matches!(
        profile.think_tag_style,
        crate::models::profiles::ThinkTagStyle::None
    );

    ReasoningCapability {
        supported,
        separates_content: supported,
        effort_values: if supported {
            vec![
                "none".to_string(),
                "low".to_string(),
                "medium".to_string(),
                "high".to_string(),
                "xhigh".to_string(),
            ]
        } else {
            Vec::new()
        },
        supports_reasoning_tokens: supported,
        default_effort: supported.then(|| "medium".to_string()),
    }
}

fn extract_quant(filename: &str) -> Option<String> {
    let upper = filename.to_uppercase();
    let re = regex::Regex::new(
        r"[_.-]((?:I?Q\d+_[A-Z0-9]+(?:_[A-Z]+)?)|F(?:16|32)|BF16)(?:[_.-]|\.GGUF$)",
    )
    .ok()?;
    re.captures(&upper).map(|c| c[1].to_string())
}
