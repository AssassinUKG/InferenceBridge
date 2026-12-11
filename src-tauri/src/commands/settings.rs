use crate::engine::download;
use crate::engine::process::{detect_llama_flag_support, LlamaFlagSupport, LlamaProcess};
use crate::state::SharedState;
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, UdpSocket};
use tauri::Emitter;

/// Settings exposed to the frontend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSettings {
    pub api_autostart: bool,
    pub kill_on_exit: bool,
    pub gpu_layers: i32,
    pub threads: u32,
    pub threads_batch: u32,
    pub theme: String,
    pub backend_preference: String,
    pub server_host: String,
    pub server_port: u16,
    pub permissive_cors: bool,
    pub allowed_origins: Vec<String>,
    pub api_model_autoload_enabled: bool,
    /// Directories scanned for .gguf model files (absolute paths as strings).
    pub scan_dirs: Vec<String>,
    // llama.cpp inference settings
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
    pub fit_mode: String,
    pub cache_ram_mb: Option<u32>,
    pub slot_save_path: String,
    pub cache_idle_slots: bool,
    pub lora_paths: Vec<String>,
    pub lora_init_without_apply: bool,
    pub ctxcp: Option<u32>,
    pub use_jinja: bool,
    pub reasoning_mode: String,
    pub reasoning_preserve: bool,
    pub template_mode: String,
    pub template_name: Option<String>,
    pub custom_template_path: Option<String>,
    pub chat_template_kwargs_json: Option<String>,
    pub kv_cache_precision: String,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub draft_model_path: String,
    pub spec_type: String,
    pub spec_draft_n_max: u32,
    pub draft_max_tokens: u32,
    pub draft_min_tokens: u32,
    pub draft_p_min: f32,
    pub extra_args: Vec<String>,
    pub llama_diffusion_cli_path: String,
    pub diffusion_n_predict: u32,
    pub diffusion_kv_cache: String,
    pub diffusion_visual: bool,
    pub diffusion_extra_args: Vec<String>,
    pub image_generation_enabled: bool,
    pub image_runner_path: String,
    pub image_output_dir: String,
    pub image_default_profile: String,
    pub image_transformer_path: String,
    pub image_text_encoder_path: String,
    pub image_vision_encoder_path: String,
    pub image_vae_path: String,
    pub image_warn_temperature_c: f32,
    pub image_cooldown_temperature_c: f32,
    pub image_max_queued_jobs: usize,
    pub knowledge_enabled: bool,
    pub knowledge_embedding_model_path: String,
    pub knowledge_reranker_model_path: String,
    pub knowledge_gpu_layers: i32,
    pub knowledge_threads: u32,
    pub knowledge_context_size: u32,
    pub knowledge_batch_size: u32,
    pub knowledge_candidate_multiplier: usize,
    pub knowledge_semantic_weight: f32,
    /// API key for Bearer token auth. None / empty string = no auth required.
    pub api_key: Option<String>,
    pub active_provider: String,
    pub lm_studio_enabled: bool,
    pub lm_studio_base_url: String,
    pub lm_studio_api_key: Option<String>,
    pub sglang_enabled: bool,
    pub sglang_base_url: String,
    pub sglang_api_key: Option<String>,
    pub openai_enabled: bool,
    pub openai_base_url: String,
    pub openai_api_key: Option<String>,
    pub hf_api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ApiAccessInfo {
    pub bind_host: String,
    pub loopback_url: String,
    pub lan_host: Option<String>,
    pub lan_url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimePackInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub backend: String,
    pub installed_version: Option<String>,
    pub latest_version: Option<String>,
    pub update_available: bool,
    pub size_bytes: Option<u64>,
    pub available: bool,
    pub error: Option<String>,
}

#[tauri::command]
pub async fn get_settings(state: tauri::State<'_, SharedState>) -> Result<AppSettings, String> {
    let s = state.read().await;
    let image_bundle = s
        .config
        .image_generation
        .bundles
        .iter()
        .find(|bundle| bundle.id == s.config.image_generation.default_bundle);
    Ok(AppSettings {
        api_autostart: s.config.server.autostart,
        kill_on_exit: s.config.process.kill_on_exit,
        gpu_layers: s.config.process.gpu_layers,
        threads: s.config.process.threads,
        threads_batch: s.config.process.threads_batch,
        theme: s.config.ui.theme.clone(),
        backend_preference: s.config.process.backend_preference.clone(),
        server_host: s.config.server.host.clone(),
        server_port: s.config.server.port,
        permissive_cors: s.config.server.permissive_cors,
        allowed_origins: s.config.server.allowed_origins.clone(),
        api_model_autoload_enabled: s.config.server.api_model_autoload_enabled,
        scan_dirs: s
            .config
            .models
            .scan_dirs
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect(),
        batch_size: s.config.process.batch_size,
        ubatch_size: s.config.process.ubatch_size,
        flash_attn: s.config.process.flash_attn,
        use_mmap: s.config.process.use_mmap,
        use_mlock: s.config.process.use_mlock,
        cont_batching: s.config.process.cont_batching,
        parallel_slots: s.config.process.parallel_slots,
        main_gpu: s.config.process.main_gpu,
        defrag_thold: s.config.process.defrag_thold,
        rope_freq_scale: s.config.process.rope_freq_scale,
        fit_mode: s.config.process.fit_mode.clone(),
        cache_ram_mb: s.config.process.cache_ram_mb,
        slot_save_path: s.config.process.slot_save_path.clone(),
        cache_idle_slots: s.config.process.cache_idle_slots,
        lora_paths: s.config.process.lora_paths.clone(),
        lora_init_without_apply: s.config.process.lora_init_without_apply,
        ctxcp: s.config.process.ctxcp,
        use_jinja: s.config.process.use_jinja,
        reasoning_mode: s.config.process.reasoning_mode.clone(),
        reasoning_preserve: s.config.process.reasoning_preserve,
        template_mode: s.config.process.template_mode.clone(),
        template_name: s.config.process.template_name.clone(),
        custom_template_path: s.config.process.custom_template_path.clone(),
        chat_template_kwargs_json: s.config.process.chat_template_kwargs_json.clone(),
        kv_cache_precision: s.config.process.kv_cache_precision.clone(),
        cache_type_k: s.config.process.cache_type_k.clone(),
        cache_type_v: s.config.process.cache_type_v.clone(),
        draft_model_path: s.config.process.draft_model_path.clone(),
        spec_type: s.config.process.spec_type.clone(),
        spec_draft_n_max: s.config.process.spec_draft_n_max,
        draft_max_tokens: s.config.process.draft_max_tokens,
        draft_min_tokens: s.config.process.draft_min_tokens,
        draft_p_min: s.config.process.draft_p_min,
        extra_args: s.config.process.extra_args.clone(),
        llama_diffusion_cli_path: s.config.process.llama_diffusion_cli_path.clone(),
        diffusion_n_predict: s.config.process.diffusion_n_predict,
        diffusion_kv_cache: s.config.process.diffusion_kv_cache.clone(),
        diffusion_visual: s.config.process.diffusion_visual,
        diffusion_extra_args: s.config.process.diffusion_extra_args.clone(),
        image_generation_enabled: s.config.image_generation.enabled,
        image_runner_path: s.config.image_generation.runner_path.clone(),
        image_output_dir: s.config.image_generation.output_dir.clone(),
        image_default_profile: s.config.image_generation.default_profile.clone(),
        image_transformer_path: image_bundle
            .map(|bundle| bundle.transformer_path.clone())
            .unwrap_or_default(),
        image_text_encoder_path: image_bundle
            .map(|bundle| bundle.text_encoder_path.clone())
            .unwrap_or_default(),
        image_vision_encoder_path: image_bundle
            .map(|bundle| bundle.vision_encoder_path.clone())
            .unwrap_or_default(),
        image_vae_path: image_bundle
            .map(|bundle| bundle.vae_path.clone())
            .unwrap_or_default(),
        image_warn_temperature_c: s.config.image_generation.warn_temperature_c,
        image_cooldown_temperature_c: s.config.image_generation.cooldown_temperature_c,
        image_max_queued_jobs: s.config.image_generation.max_queued_jobs,
        knowledge_enabled: s.config.knowledge.enabled,
        knowledge_embedding_model_path: s.config.knowledge.embedding_model_path.clone(),
        knowledge_reranker_model_path: s.config.knowledge.reranker_model_path.clone(),
        knowledge_gpu_layers: s.config.knowledge.gpu_layers,
        knowledge_threads: s.config.knowledge.threads,
        knowledge_context_size: s.config.knowledge.context_size,
        knowledge_batch_size: s.config.knowledge.batch_size,
        knowledge_candidate_multiplier: s.config.knowledge.candidate_multiplier,
        knowledge_semantic_weight: s.config.knowledge.semantic_weight,
        api_key: s.config.server.api_key.clone(),
        active_provider: s.config.providers.active.clone(),
        lm_studio_enabled: s.config.providers.lm_studio.enabled,
        lm_studio_base_url: s.config.providers.lm_studio.base_url.clone(),
        lm_studio_api_key: s.config.providers.lm_studio.api_key.clone(),
        sglang_enabled: s.config.providers.sglang.enabled,
        sglang_base_url: s.config.providers.sglang.base_url.clone(),
        sglang_api_key: s.config.providers.sglang.api_key.clone(),
        openai_enabled: s.config.providers.openai.enabled,
        openai_base_url: s.config.providers.openai.base_url.clone(),
        openai_api_key: s.config.providers.openai.api_key.clone(),
        hf_api_key: s.config.hub.hf_api_key.clone(),
    })
}

#[tauri::command]
pub async fn get_api_access_info(
    state: tauri::State<'_, SharedState>,
) -> Result<ApiAccessInfo, String> {
    let s = state.read().await;
    let bind_host = s.config.server.host.clone();
    let port = s.config.server.port;
    let loopback_url = format!("http://127.0.0.1:{port}/v1");
    let lan_host = detect_primary_lan_ipv4();
    let lan_url = lan_host
        .as_ref()
        .map(|host| format!("http://{host}:{port}/v1"));

    Ok(ApiAccessInfo {
        bind_host,
        loopback_url,
        lan_host,
        lan_url,
    })
}

#[tauri::command]
pub async fn get_config_file_path() -> Result<String, String> {
    Ok(crate::config::AppConfig::config_file_path()
        .to_string_lossy()
        .to_string())
}

#[tauri::command]
pub async fn update_settings(
    state: tauri::State<'_, SharedState>,
    settings: AppSettings,
) -> Result<(), String> {
    let shared = state.inner().clone();
    {
        let app_state = shared.read().await;
        if app_state
            .gpu_ownership
            .is_owned_by(crate::gpu_ownership::GpuWorkload::Image)
        {
            return Err(
                "Wait for image generation and chat restoration to finish before changing settings"
                    .to_string(),
            );
        }
    }
    let host = settings.server_host.clone();
    let normalized_api_key = settings.api_key.clone().filter(|k| !k.trim().is_empty());
    let active_provider = match settings.active_provider.trim() {
        "lm_studio" if settings.lm_studio_enabled => "lm_studio".to_string(),
        "sglang" if settings.sglang_enabled => "sglang".to_string(),
        "openai" if settings.openai_enabled => "openai".to_string(),
        _ => "managed_llamacpp".to_string(),
    };
    let lm_studio_base_url =
        crate::providers::normalize_openai_base_url(&settings.lm_studio_base_url);
    let lm_studio_api_key = settings
        .lm_studio_api_key
        .clone()
        .filter(|key| !key.trim().is_empty());
    let sglang_base_url = crate::providers::normalize_openai_base_url(&settings.sglang_base_url);
    let sglang_api_key = settings
        .sglang_api_key
        .clone()
        .filter(|key| !key.trim().is_empty());
    let openai_base_url = crate::providers::normalize_openai_base_url(&settings.openai_base_url);
    let openai_api_key = settings
        .openai_api_key
        .clone()
        .filter(|key| !key.trim().is_empty());
    let hf_api_key = settings
        .hf_api_key
        .clone()
        .filter(|key| !key.trim().is_empty());
    let mut image_generation = {
        let s = shared.read().await;
        s.config.image_generation.clone()
    };
    image_generation.enabled = settings.image_generation_enabled;
    image_generation.runner_path = settings.image_runner_path.trim().to_string();
    image_generation.output_dir = settings.image_output_dir.trim().to_string();
    image_generation.default_profile = settings.image_default_profile.trim().to_string();
    image_generation.warn_temperature_c = settings.image_warn_temperature_c;
    image_generation.cooldown_temperature_c = settings.image_cooldown_temperature_c;
    image_generation.max_queued_jobs = settings.image_max_queued_jobs.clamp(1, 32);
    let is_qwen_image_2_1 = settings
        .image_transformer_path
        .to_ascii_lowercase()
        .contains("qwen-image-2.1");
    let (default_bundle_id, bundle_name, architecture, quantization) = if is_qwen_image_2_1 {
        image_generation.default_profile = "quality".to_string();
        image_generation.profiles = crate::config::ImageGenerationConfig::default().profiles;
        (
            "qwen-image-2.1-q4-k-m".to_string(),
            "Qwen-Image 2.1".to_string(),
            "qwen_image_2_1".to_string(),
            "Q4_K_M".to_string(),
        )
    } else {
        (
            image_generation.default_bundle.clone(),
            "Qwen-Image-2512 Q6".to_string(),
            "qwen_image".to_string(),
            "Q6_K".to_string(),
        )
    };
    image_generation.default_bundle = default_bundle_id.clone();
    let configured_bundle = crate::config::ImageModelBundleConfig {
        id: default_bundle_id.clone(),
        name: bundle_name,
        architecture,
        quantization,
        transformer_path: settings.image_transformer_path.trim().to_string(),
        text_encoder_path: settings.image_text_encoder_path.trim().to_string(),
        vision_encoder_path: settings.image_vision_encoder_path.trim().to_string(),
        vae_path: settings.image_vae_path.trim().to_string(),
    };
    if let Some(bundle) = image_generation
        .bundles
        .iter_mut()
        .find(|bundle| bundle.id == default_bundle_id)
    {
        *bundle = configured_bundle;
    } else {
        image_generation.bundles.push(configured_bundle);
    }
    if image_generation.enabled {
        let status = crate::image_generation::capability_status(&image_generation, None);
        if !status.ready {
            return Err(format!(
                "Image generation setup is incomplete: {}",
                status.reasons.join("; ")
            ));
        }
    }
    let (
        should_restart_api,
        should_start_api,
        previous_host,
        previous_port,
        previous_api_key,
        previous_permissive_cors,
        previous_allowed_origins,
        previous_lm_studio_api_key,
        previous_sglang_api_key,
        previous_openai_api_key,
        previous_hf_api_key,
        knowledge_runtime_changed,
    ) = {
        let mut s = shared.write().await;
        let previous_host = s.config.server.host.clone();
        let previous_port = s.config.server.port;
        let previous_api_key = s.config.server.api_key.clone();
        let previous_permissive_cors = s.config.server.permissive_cors;
        let previous_allowed_origins = s.config.server.allowed_origins.clone();
        let previous_lm_studio_api_key = s.config.providers.lm_studio.api_key.clone();
        let previous_sglang_api_key = s.config.providers.sglang.api_key.clone();
        let previous_openai_api_key = s.config.providers.openai.api_key.clone();
        let previous_hf_api_key = s.config.hub.hf_api_key.clone();
        let previous_knowledge = s.config.knowledge.clone();
        let previous_autostart = s.config.server.autostart;
        let previous_api_state = s.api_server_state.clone();

        s.config.server.autostart = settings.api_autostart;
        s.config.process.kill_on_exit = settings.kill_on_exit;
        s.config.process.gpu_layers = settings.gpu_layers;
        s.config.process.threads = settings.threads;
        s.config.process.threads_batch = settings.threads_batch;
        s.config.ui.theme = settings.theme;
        s.config.process.backend_preference = settings.backend_preference;
        s.config.server.host = host.clone();
        s.config.server.port = settings.server_port;
        s.config.server.permissive_cors = settings.permissive_cors;
        s.config.server.allowed_origins = settings
            .allowed_origins
            .iter()
            .map(|origin| origin.trim().trim_end_matches('/').to_string())
            .filter(|origin| !origin.is_empty())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        s.config.server.api_model_autoload_enabled = settings.api_model_autoload_enabled;
        // Update model scan directories (deduplicate, filter non-empty paths).
        s.config.models.scan_dirs = settings
            .scan_dirs
            .iter()
            .filter(|p| !p.trim().is_empty())
            .map(std::path::PathBuf::from)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        // Force a re-scan so the new dirs are reflected immediately.
        let rescan_dirs = s.config.models.scan_dirs.clone();
        let scanned = crate::models::scanner::scan_all(&rescan_dirs);
        let count = scanned.len();
        s.model_registry.update(scanned);
        tracing::info!(count, "Re-scanned models after scan_dirs update");
        s.config.process.batch_size = settings.batch_size;
        s.config.process.ubatch_size = settings.ubatch_size;
        s.config.process.flash_attn = settings.flash_attn;
        s.config.process.use_mmap = settings.use_mmap;
        s.config.process.use_mlock = settings.use_mlock;
        s.config.process.cont_batching = settings.cont_batching;
        s.config.process.parallel_slots = settings.parallel_slots;
        s.request_scheduler.set_limit(settings.parallel_slots);
        s.config.process.main_gpu = settings.main_gpu;
        s.config.process.defrag_thold = settings.defrag_thold;
        s.config.process.rope_freq_scale = settings.rope_freq_scale;
        s.config.process.fit_mode = settings.fit_mode.trim().to_string();
        s.config.process.cache_ram_mb = settings.cache_ram_mb.filter(|value| *value > 0);
        s.config.process.slot_save_path = settings.slot_save_path.trim().to_string();
        s.config.process.cache_idle_slots = settings.cache_idle_slots;
        s.config.process.lora_paths = settings
            .lora_paths
            .iter()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .collect();
        s.config.process.lora_init_without_apply = settings.lora_init_without_apply;
        s.config.process.ctxcp = settings.ctxcp.filter(|value| *value > 0);
        s.config.process.use_jinja = settings.use_jinja;
        s.config.process.reasoning_mode = settings.reasoning_mode.trim().to_string();
        s.config.process.reasoning_preserve = settings.reasoning_preserve;
        s.config.process.template_mode = settings.template_mode.trim().to_lowercase();
        s.config.process.template_name = settings
            .template_name
            .clone()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        s.config.process.custom_template_path = settings
            .custom_template_path
            .clone()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        s.config.process.chat_template_kwargs_json = settings
            .chat_template_kwargs_json
            .clone()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        s.config.process.kv_cache_precision =
            crate::engine::process::normalize_kv_cache_precision(&settings.kv_cache_precision);
        s.config.process.cache_type_k =
            crate::engine::process::normalize_kv_cache_type(&settings.cache_type_k);
        s.config.process.cache_type_v =
            crate::engine::process::normalize_kv_cache_type(&settings.cache_type_v);
        s.config.process.draft_model_path = settings.draft_model_path.trim().to_string();
        s.config.process.spec_type = settings.spec_type.trim().to_string();
        s.config.process.spec_draft_n_max = settings.spec_draft_n_max;
        s.config.process.draft_max_tokens = settings.draft_max_tokens;
        s.config.process.draft_min_tokens = settings.draft_min_tokens;
        s.config.process.draft_p_min = settings.draft_p_min.max(0.0);
        s.config.process.extra_args = settings
            .extra_args
            .iter()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .collect();
        s.config.process.llama_diffusion_cli_path =
            settings.llama_diffusion_cli_path.trim().to_string();
        let diffusion_cli_path = s.config.process.llama_diffusion_cli_path.clone();
        if !diffusion_cli_path.is_empty() {
            s.process.set_diffusion_cli_path(diffusion_cli_path.into());
        }
        s.config.process.diffusion_n_predict = settings.diffusion_n_predict.max(1);
        let kv_cache = settings.diffusion_kv_cache.trim().to_ascii_lowercase();
        s.config.process.diffusion_kv_cache = match kv_cache.as_str() {
            "on" | "off" => kv_cache,
            _ => "auto".to_string(),
        };
        s.config.process.diffusion_visual = settings.diffusion_visual;
        s.config.process.diffusion_extra_args = settings
            .diffusion_extra_args
            .iter()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .collect();
        s.config.image_generation = image_generation.clone();
        s.config.knowledge.enabled = settings.knowledge_enabled;
        s.config.knowledge.embedding_model_path =
            settings.knowledge_embedding_model_path.trim().to_string();
        s.config.knowledge.reranker_model_path =
            settings.knowledge_reranker_model_path.trim().to_string();
        s.config.knowledge.gpu_layers = settings.knowledge_gpu_layers.max(0);
        s.config.knowledge.threads = settings.knowledge_threads;
        s.config.knowledge.context_size = settings.knowledge_context_size.clamp(512, 32_768);
        s.config.knowledge.batch_size = settings.knowledge_batch_size.clamp(32, 4_096);
        s.config.knowledge.candidate_multiplier =
            settings.knowledge_candidate_multiplier.clamp(1, 10);
        s.config.knowledge.semantic_weight = settings.knowledge_semantic_weight.clamp(0.0, 1.0);
        s.config.server.api_key = normalized_api_key.clone();
        s.config.providers.active = active_provider.clone();
        s.config.providers.lm_studio.enabled = settings.lm_studio_enabled;
        s.config.providers.lm_studio.base_url = lm_studio_base_url.clone();
        s.config.providers.lm_studio.api_key = lm_studio_api_key.clone();
        s.config.providers.sglang.enabled = settings.sglang_enabled;
        s.config.providers.sglang.base_url = sglang_base_url.clone();
        s.config.providers.sglang.api_key = sglang_api_key.clone();
        s.config.providers.openai.enabled = settings.openai_enabled;
        s.config.providers.openai.base_url = openai_base_url.clone();
        s.config.providers.openai.api_key = openai_api_key.clone();
        s.config.hub.hf_api_key = hf_api_key.clone();

        // Persist to disk.
        s.config
            .save()
            .map_err(|e| format!("Failed to save settings: {e}"))?;

        let api_settings_changed = previous_host != host
            || previous_port != settings.server_port
            || previous_api_key != normalized_api_key
            || previous_permissive_cors != settings.permissive_cors
            || previous_allowed_origins != s.config.server.allowed_origins;
        let api_was_active = !matches!(previous_api_state, crate::state::ApiServerState::Idle);
        let should_restart_api = api_settings_changed && (api_was_active || previous_autostart);
        let should_start_api = settings.api_autostart || api_was_active;

        (
            should_restart_api,
            should_start_api,
            previous_host,
            previous_port,
            previous_api_key,
            previous_permissive_cors,
            previous_allowed_origins,
            previous_lm_studio_api_key,
            previous_sglang_api_key,
            previous_openai_api_key,
            previous_hf_api_key,
            previous_knowledge != s.config.knowledge,
        )
    };

    if knowledge_runtime_changed {
        crate::engine::knowledge::shutdown(&shared).await;
    }

    if should_restart_api {
        tracing::info!(
            previous_host = %previous_host,
            previous_port,
            host = %host,
            port = settings.server_port,
            "API settings changed; restarting managed API server"
        );
        let _ = crate::api::runtime::stop_managed(shared.clone()).await;
        if should_start_api {
            crate::api::runtime::start_managed(
                shared.clone(),
                host.clone(),
                settings.server_port,
                "settings-save",
            )
            .await;
        }
    }

    tracing::info!(
        kill_on_exit = settings.kill_on_exit,
        api_autostart = settings.api_autostart,
        host = %host,
        port = settings.server_port,
        previous_host = %previous_host,
        previous_port,
        api_key_changed = previous_api_key != normalized_api_key,
        cors_policy_changed = previous_permissive_cors != settings.permissive_cors
            || previous_allowed_origins != settings.allowed_origins,
        lm_studio_api_key_changed = previous_lm_studio_api_key != lm_studio_api_key,
        sglang_api_key_changed = previous_sglang_api_key != sglang_api_key,
        openai_api_key_changed = previous_openai_api_key != openai_api_key,
        hf_api_key_changed = previous_hf_api_key != hf_api_key,
        "Settings updated"
    );
    Ok(())
}

#[tauri::command]
pub async fn set_api_server_running(
    state: tauri::State<'_, SharedState>,
    running: bool,
) -> Result<String, String> {
    let shared = state.inner().clone();
    let (host, port) = {
        let s = shared.read().await;
        (s.config.server.host.clone(), s.config.server.port)
    };

    if running {
        let started =
            crate::api::runtime::start_managed(shared, host.clone(), port, "gui-toggle").await;
        if started {
            Ok(format!("Starting API server on http://{host}:{port}/v1"))
        } else {
            Ok(format!(
                "API server already running on http://{host}:{port}/v1"
            ))
        }
    } else {
        let stopped = crate::api::runtime::stop_managed(shared).await;
        if stopped {
            Ok("API server stopped".to_string())
        } else {
            Ok("API server already stopped".to_string())
        }
    }
}

fn detect_primary_lan_ipv4() -> Option<String> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("8.8.8.8:80").ok()?;
    match socket.local_addr().ok()?.ip() {
        IpAddr::V4(ip) if !ip.is_loopback() => Some(ip.to_string()),
        _ => None,
    }
}

/// Info about the current llama-server installation.
#[derive(Debug, Clone, Serialize)]
pub struct LlamaServerInfo {
    /// Currently installed version tag (e.g. "b8502").
    pub version: Option<String>,
    /// Path to the binary that would be used.
    pub binary_path: Option<String>,
    /// Whether our managed CUDA binary exists.
    pub has_managed_binary: bool,
    /// Directory where managed binaries are stored.
    pub managed_dir: String,
    /// Latest version available on GitHub (None if check failed / not checked).
    pub latest_version: Option<String>,
    /// Whether an update is available.
    pub update_available: bool,
    /// llama-server CLI flag support detected from --help / -h.
    pub flag_support: LlamaFlagSupport,
    /// Verifiable details recorded for the active managed install.
    pub install_metadata: Option<download::ManagedRuntimeInstall>,
    /// Details for the build that can be restored without downloading.
    pub previous_install: Option<download::ManagedRuntimeInstall>,
    /// Whether a complete previous runtime snapshot is ready to restore.
    pub rollback_available: bool,
    /// Verifiable details for the isolated, non-active qualification build.
    pub candidate_install: Option<download::ManagedRuntimeInstall>,
    /// Candidate executable path, when the isolated slot is complete.
    pub candidate_binary_path: Option<String>,
    /// Whether the candidate slot contains a complete server executable.
    pub candidate_available: bool,
}

fn managed_backend_family(
    metadata: Option<&download::ManagedRuntimeInstall>,
) -> Option<&'static str> {
    let flavor = metadata?.backend_flavor.to_ascii_lowercase();
    if flavor.starts_with("cuda") {
        Some("cuda")
    } else if flavor == "cpu" || flavor.starts_with("avx") {
        Some("cpu")
    } else {
        None
    }
}

#[tauri::command]
pub async fn get_llama_info(
    state: tauri::State<'_, SharedState>,
) -> Result<LlamaServerInfo, String> {
    let (planner, desired_backend) = {
        let s = state.read().await;
        let desired_backend = match s
            .config
            .process
            .backend_preference
            .to_ascii_lowercase()
            .as_str()
        {
            "cpu" | "avx2" => "cpu",
            _ => "cuda",
        };
        (s.process.launch_planner(), desired_backend.to_string())
    };
    // `where llama-server` and `llama-server --help` are blocking process
    // spawns; run them off the async runtime and without the state lock.
    let (binary_path, flag_support) = tokio::task::spawn_blocking(move || {
        let binary_path = planner.find_server_binary();
        let flag_support = detect_llama_flag_support(binary_path.as_deref());
        (binary_path, flag_support)
    })
    .await
    .map_err(|e| e.to_string())?;
    let managed_dir = LlamaProcess::managed_binary_dir();
    let has_managed = managed_dir.join("llama-server.exe").exists();
    let version = download::current_version();
    let install_metadata = download::ensure_current_install_metadata();
    let previous_install = download::previous_install_metadata();
    let rollback_available = download::rollback_available();
    let candidate_install = download::candidate_install_metadata();
    let candidate_available = download::candidate_available();
    let candidate_binary_path = candidate_available.then(|| {
        download::candidate_runtime_dir()
            .join("llama-server.exe")
            .to_string_lossy()
            .to_string()
    });

    // Check the configured backend rather than a mixed CPU/CUDA asset list.
    // A backend mismatch is an actionable repair even when the desired CUDA
    // package briefly has a lower build number than a CPU-only release.
    let pattern = download::asset_pattern_for(&desired_backend);
    let installed_backend = managed_backend_family(install_metadata.as_ref());
    let (latest_version, update_available) = match download::find_release_asset(&pattern).await {
        Ok((tag, _, _)) => {
            let update_available = installed_backend != Some(desired_backend.as_str())
                || download::release_is_newer(version.as_deref(), &tag);
            (Some(tag), update_available)
        }
        Err(_) => (None, false),
    };

    Ok(LlamaServerInfo {
        version,
        binary_path: binary_path.map(|p| p.to_string_lossy().to_string()),
        has_managed_binary: has_managed,
        managed_dir: managed_dir.to_string_lossy().to_string(),
        latest_version,
        update_available,
        flag_support,
        install_metadata,
        previous_install,
        rollback_available,
        candidate_install,
        candidate_binary_path,
        candidate_available,
    })
}

#[tauri::command]
pub async fn list_runtime_packs() -> Result<Vec<RuntimePackInfo>, String> {
    let installed_version = download::current_version();
    let install_metadata = download::ensure_current_install_metadata();
    let installed_backend = managed_backend_family(install_metadata.as_ref());
    let mut packs = Vec::new();

    for (backend, name, description) in [
        (
            "cuda",
            "CUDA llama.cpp (Windows)",
            "NVIDIA CUDA accelerated llama.cpp engine",
        ),
        (
            "cpu",
            "CPU llama.cpp (Windows)",
            "CPU-only llama.cpp engine",
        ),
    ] {
        let pattern = download::asset_pattern_for(backend);
        let result = download::find_release_asset(&pattern).await;
        let pack_installed_version = (installed_backend == Some(backend))
            .then(|| installed_version.clone())
            .flatten();
        match result {
            Ok((tag, _url, size)) => {
                let update_available = pack_installed_version.is_some()
                    && download::release_is_newer(pack_installed_version.as_deref(), &tag);
                packs.push(RuntimePackInfo {
                    id: backend.to_string(),
                    name: name.to_string(),
                    description: description.to_string(),
                    backend: backend.to_string(),
                    installed_version: pack_installed_version,
                    latest_version: Some(tag),
                    update_available,
                    size_bytes: Some(size),
                    available: true,
                    error: None,
                });
            }
            Err(error) => packs.push(RuntimePackInfo {
                id: backend.to_string(),
                name: name.to_string(),
                description: description.to_string(),
                backend: backend.to_string(),
                installed_version: pack_installed_version,
                latest_version: None,
                update_available: false,
                size_bytes: None,
                available: false,
                error: Some(error.to_string()),
            }),
        }
    }

    Ok(packs)
}

/// Download a specific backend build of llama-server.
/// `backend` should be "cuda" or "cpu".
/// For CUDA: downloads the server binary and the CUDA runtime DLLs (if available separately).
#[tauri::command]
pub async fn download_llama_build(
    app: tauri::AppHandle,
    state: tauri::State<'_, SharedState>,
    backend: String,
) -> Result<String, String> {
    let pattern = match backend.to_lowercase().as_str() {
        "cuda" => download::asset_pattern_for("cuda"),
        "cpu" | "avx2" => download::asset_pattern_for("cpu"),
        other => return Err(format!("Unknown backend: {other}. Use 'cuda' or 'cpu'.")),
    };

    // Find server binary (may scan multiple releases).
    let (tag, url, size) = download::find_release_asset(&pattern)
        .await
        .map_err(|e| format!("Failed to find {backend} build: {e}"))?;

    tracing::info!(
        backend = %backend,
        version = %tag,
        "Downloading llama-server build"
    );

    let load_mutex = {
        let s = state.read().await;
        s.model_load_mutex.clone()
    };
    let _load_guard = load_mutex.lock().await;

    let stopped_model =
        crate::commands::model::stop_model_for_binary_update(state.inner().clone()).await?;
    crate::engine::knowledge::shutdown(state.inner()).await;
    if let Some(model) = stopped_model {
        let _ = app.emit(
            "model-load-progress",
            crate::state::LoadProgress {
                stage: "downloading".to_string(),
                message: format!("Stopped {model} before installing llama-server {tag}"),
                progress: 0.02,
                done: false,
                error: None,
            },
        );
    }

    let server_path = download::download_llama_server(&app, &url, &tag, size)
        .await
        .map_err(|e| format!("Download failed: {e}"))?;

    // For CUDA: also download CUDA runtime DLLs if available (cudart-* packages).
    if backend.to_lowercase() == "cuda" {
        match download::find_cuda_runtime_asset(&tag, &url).await {
            Ok(Some((rt_tag, rt_url, rt_size))) => {
                tracing::info!(
                    version = %rt_tag,
                    "Also downloading CUDA runtime DLLs"
                );
                // Download and extract into the same directory (DLLs alongside llama-server.exe).
                match download::download_llama_server(&app, &rt_url, &rt_tag, rt_size).await {
                    Ok(_) => tracing::info!("CUDA runtime DLLs installed"),
                    Err(e) => tracing::warn!(
                        error = %e,
                        "Failed to download CUDA runtime DLLs (server binary is still usable)"
                    ),
                }
            }
            Ok(None) => tracing::debug!("No separate CUDA runtime package found"),
            Err(e) => tracing::warn!(error = %e, "Could not check for CUDA runtime package"),
        }
    }

    // Update the process to use the new binary.
    let (embedding_process, reranker_process) = {
        let mut s = state.write().await;
        s.process.set_server_path(server_path.clone());
        (
            s.knowledge_embedding_process.clone(),
            s.knowledge_reranker_process.clone(),
        )
    };
    embedding_process
        .lock()
        .await
        .set_server_path(server_path.clone());
    reranker_process
        .lock()
        .await
        .set_server_path(server_path.clone());
    let _ = app.emit(
        "model-load-progress",
        crate::state::LoadProgress {
            stage: "ready".to_string(),
            message: format!("Installed {backend} llama-server {tag}"),
            progress: 1.0,
            done: true,
            error: None,
        },
    );
    Ok(format!(
        "Installed {backend} build {} at {}",
        tag,
        server_path.display()
    ))
}

/// Stage the newest compatible runtime in an isolated candidate directory.
/// This deliberately leaves the active model, active binary, rollback slot,
/// and all live settings untouched until qualification is complete.
#[tauri::command]
pub async fn stage_llama_candidate(
    app: tauri::AppHandle,
    backend: String,
) -> Result<String, String> {
    let pattern = match backend.to_lowercase().as_str() {
        "cuda" => download::asset_pattern_for("cuda"),
        "cpu" | "avx2" => download::asset_pattern_for("cpu"),
        other => return Err(format!("Unknown backend: {other}. Use 'cuda' or 'cpu'.")),
    };
    let (tag, url, size) = download::find_release_asset(&pattern)
        .await
        .map_err(|error| format!("Failed to find {backend} candidate: {error}"))?;

    let server_path = download::stage_llama_server_candidate(&app, &url, &tag, size)
        .await
        .map_err(|error| format!("Candidate download failed: {error}"))?;

    if backend.eq_ignore_ascii_case("cuda") {
        match download::find_cuda_runtime_asset(&tag, &url).await {
            Ok(Some((runtime_tag, runtime_url, runtime_size))) => {
                download::stage_llama_server_candidate(
                    &app,
                    &runtime_url,
                    &runtime_tag,
                    runtime_size,
                )
                .await
                .map_err(|error| format!("Candidate CUDA runtime download failed: {error}"))?;
            }
            Ok(None) => tracing::debug!(%tag, "Candidate has no separate CUDA runtime package"),
            Err(error) => {
                return Err(format!(
                    "Candidate server was staged, but its matching CUDA runtime could not be resolved: {error}"
                ));
            }
        }
    }

    let message = format!(
        "Staged {backend} llama.cpp {tag} candidate at {}. The active and rollback runtimes were not changed.",
        server_path.display()
    );
    let _ = app.emit(
        "model-load-progress",
        crate::state::LoadProgress {
            stage: "ready".to_string(),
            message: message.clone(),
            progress: 1.0,
            done: true,
            error: None,
        },
    );
    Ok(message)
}

/// Restore the previously preserved managed llama.cpp runtime. The currently
/// installed runtime becomes the next rollback target.
#[tauri::command]
pub async fn rollback_llama_build(
    app: tauri::AppHandle,
    state: tauri::State<'_, SharedState>,
) -> Result<String, String> {
    let load_mutex = {
        let s = state.read().await;
        s.model_load_mutex.clone()
    };
    let _load_guard = load_mutex.lock().await;

    let stopped_model =
        crate::commands::model::stop_model_for_binary_update(state.inner().clone()).await?;
    crate::engine::knowledge::shutdown(state.inner()).await;
    if let Some(model) = stopped_model {
        let _ = app.emit(
            "model-load-progress",
            crate::state::LoadProgress {
                stage: "downloading".to_string(),
                message: format!("Stopped {model} before restoring the previous llama.cpp build"),
                progress: 0.2,
                done: false,
                error: None,
            },
        );
    }

    let _ = app.emit(
        "model-load-progress",
        crate::state::LoadProgress {
            stage: "downloading".to_string(),
            message: "Restoring the previous managed llama.cpp build...".to_string(),
            progress: 0.5,
            done: false,
            error: None,
        },
    );
    let restored = download::rollback_managed_runtime(&app)
        .await
        .map_err(|error| format!("Rollback failed: {error}"))?;
    let server_path = LlamaProcess::managed_binary_dir().join("llama-server.exe");
    let (embedding_process, reranker_process) = {
        let mut s = state.write().await;
        s.process.set_server_path(server_path.clone());
        (
            s.knowledge_embedding_process.clone(),
            s.knowledge_reranker_process.clone(),
        )
    };
    embedding_process
        .lock()
        .await
        .set_server_path(server_path.clone());
    reranker_process.lock().await.set_server_path(server_path);

    let _ = app.emit(
        "model-load-progress",
        crate::state::LoadProgress {
            stage: "ready".to_string(),
            message: format!("Restored llama.cpp {}", restored.tag),
            progress: 1.0,
            done: true,
            error: None,
        },
    );
    Ok(format!(
        "Restored llama.cpp {} ({})",
        restored.tag, restored.backend_flavor
    ))
}
