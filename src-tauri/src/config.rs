use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::PathBuf;

/// InferenceBridge configuration loaded from `inference-bridge.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct AppConfig {
    pub server: ServerConfig,
    pub models: ModelsConfig,
    pub process: ProcessConfig,
    pub knowledge: KnowledgeConfig,
    pub desktop_tools: DesktopToolsConfig,
    pub image_generation: ImageGenerationConfig,
    pub providers: ProvidersConfig,
    pub hub: HubConfig,
    pub ui: UiConfig,
}

/// Optional auxiliary retrieval runtimes. These stay CPU-first by default so
/// the primary chat model can keep the RTX 3090 VRAM allocation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct KnowledgeConfig {
    /// Enable semantic retrieval when a valid embedding GGUF is configured.
    pub enabled: bool,
    /// Dedicated embedding model launched with llama-server --embeddings.
    pub embedding_model_path: String,
    /// Optional cross-encoder launched separately with --reranking.
    pub reranker_model_path: String,
    /// GPU layers for both auxiliary runtimes. Zero keeps them in system RAM.
    pub gpu_layers: i32,
    /// CPU threads for auxiliary inference. Zero lets llama.cpp decide.
    pub threads: u32,
    pub context_size: u32,
    pub batch_size: u32,
    /// Lexical candidates retained before semantic scoring.
    pub candidate_multiplier: usize,
    /// Blend applied when a learned reranker is not configured.
    pub semantic_weight: f32,
}

/// Permission policy for tools that may be executed by the built-in desktop
/// chat. API callers keep owning/executing the tools they submit themselves.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DesktopToolsConfig {
    /// off | read_only | developer | custom
    pub mode: String,
    /// Canonical workspace roots exposed to local filesystem tools.
    pub allowed_roots: Vec<PathBuf>,
    /// Explicit escape hatch. Sensitive-file and confirmation rules still apply.
    pub allow_outside_roots: bool,
    /// Explicit autonomous override. All built-in tools and paths are enabled
    /// and per-call confirmations are skipped until the user turns it off.
    pub full_access_override: bool,
    pub max_file_bytes: u64,
    pub max_tool_calls: u32,
    pub timeout_seconds: u64,
    /// Select a small prompt-relevant subset of enabled tools instead of
    /// exposing every schema on every turn.
    pub smart_routing: bool,
    /// Maximum schemas exposed by smart routing (execution call limits remain
    /// controlled separately by max_tool_calls).
    pub max_routed_tools: usize,
    pub read_file: bool,
    pub list_directory: bool,
    pub search_files: bool,
    pub inspect_json: bool,
    pub fetch_url: bool,
    /// Search the public web through the configured provider. Queries and
    /// result URLs are recorded in the normal desktop-tool audit trail.
    pub web_search: bool,
    /// Currently supported: "brave". Empty keeps search unavailable.
    pub web_search_provider: String,
    /// Provider credential. Kept in the local IB config and never returned in
    /// tool results or exposed to the model.
    pub web_search_api_key: Option<String>,
    /// Optional domain allow/deny controls applied to both the request and the
    /// returned result set.
    pub web_search_allowed_domains: Vec<String>,
    pub web_search_blocked_domains: Vec<String>,
    pub git_tools: bool,
    pub write_file: bool,
    pub terminal: bool,
    pub mcp_enabled: bool,
    pub mcp_servers: Vec<McpServerConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub enabled: bool,
    /// Only these discovered tools are exposed to the model. An empty list
    /// means the server is configured but grants no tool access.
    pub allowed_tools: Vec<String>,
    /// Preserve a human-in-the-loop boundary for every MCP call by default.
    pub require_approval: bool,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            command: String::new(),
            args: Vec::new(),
            enabled: false,
            allowed_tools: Vec::new(),
            require_approval: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub port: u16,
    pub host: String,
    pub autostart: bool,
    /// Opt back into the legacy allow-any-origin API behavior.
    pub permissive_cors: bool,
    /// Additional exact browser origins allowed alongside localhost origins.
    pub allowed_origins: Vec<String>,
    /// Server-level default temperature (overridden by per-request value).
    pub default_temperature: Option<f32>,
    /// Server-level default top-p.
    pub default_top_p: Option<f32>,
    /// Server-level default top-k.
    pub default_top_k: Option<i32>,
    /// Server-level default max output tokens.
    pub default_max_tokens: Option<u32>,
    /// Server-level default context size for model loading (0 = use model profile default).
    pub default_ctx_size: Option<u32>,
    /// Allow one bounded local LLM repair pass when tool-call arguments fail schema validation.
    pub tool_argument_repair_enabled: bool,
    /// Permit ordinary completion requests to load or swap the managed model.
    /// Explicit `/v1/models/load` calls remain available when this is false.
    pub api_model_autoload_enabled: bool,
    /// Optional API key required on all public API requests (Bearer token).
    /// Empty string or None = no authentication required.
    pub api_key: Option<String>,
    /// Maximum number of API inference requests allowed to wait for a slot.
    /// Further requests are refused with HTTP 429. 0 = unbounded.
    pub max_queued_requests: u32,
    /// Maximum seconds an API inference request may wait for a slot before it
    /// is refused with HTTP 503. 0 = wait indefinitely.
    pub queue_wait_timeout_secs: u64,
    /// Delete request timeline rows older than this many days. 0 = keep forever.
    pub request_timeline_retention_days: u32,
    /// Keep at most this many request timeline rows (oldest pruned first).
    /// 0 = no row cap.
    pub request_timeline_max_rows: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct ModelsConfig {
    /// Directories to scan for .gguf model files.
    pub scan_dirs: Vec<PathBuf>,
    /// Optional exact GGUF path to load in the desktop app after scanning.
    /// Uses the model's remembered settings. Headless launches use --model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub startup_model: Option<PathBuf>,
}

/// Native image-generation runtime configuration.
///
/// This is separate from `ProcessConfig` because image models have multiple
/// components and a different lifecycle from llama-server chat models.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ImageGenerationConfig {
    /// Capability truth stays false unless this is enabled and validation passes.
    pub enabled: bool,
    /// Safety gate for the chat unload -> image job -> exact chat restore cycle.
    /// Keep false until the recovery acceptance suite is certified on the host.
    pub automatic_model_swap_enabled: bool,
    /// Absolute path to the pinned stable-diffusion.cpp `sd-cli` executable.
    pub runner_path: String,
    /// Absolute output directory. Empty uses the app support `images` directory.
    pub output_dir: String,
    pub default_bundle: String,
    pub default_profile: String,
    /// Warn the UI when a sampled GPU temperature reaches this value.
    pub warn_temperature_c: f32,
    /// Do not begin another unattended queued job until temperature is below this.
    pub cooldown_temperature_c: f32,
    /// Maximum number of waiting image jobs. The active GPU job is separate.
    pub max_queued_jobs: usize,
    pub bundles: Vec<ImageModelBundleConfig>,
    pub profiles: Vec<ImageGenerationProfileConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ImageModelBundleConfig {
    pub id: String,
    pub name: String,
    pub architecture: String,
    pub quantization: String,
    pub transformer_path: String,
    pub text_encoder_path: String,
    /// Optional multimodal projector used by Qwen-Image 2.1 image editing.
    /// Text-to-image generation does not require it.
    pub vision_encoder_path: String,
    pub vae_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ImageGenerationProfileConfig {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub flow_shift: f32,
    pub sampling_method: String,
    /// Negative values reserve that many GiB from currently free VRAM.
    pub max_vram_gib: f32,
    pub auto_fit: bool,
    pub diffusion_flash_attention: bool,
    pub timeout_seconds: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProvidersConfig {
    /// Active runtime provider. Supported now: "managed_llamacpp", "lm_studio", "sglang", "openai".
    pub active: String,
    pub lm_studio: ExternalProviderConfig,
    #[serde(default = "default_sglang_provider")]
    pub sglang: ExternalProviderConfig,
    #[serde(default = "default_openai_provider")]
    pub openai: ExternalProviderConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct ExternalProviderConfig {
    pub enabled: bool,
    /// OpenAI-compatible base URL, normally ending in /v1.
    pub base_url: String,
    pub api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct HubConfig {
    /// Optional Hugging Face access token used for search, gated metadata, and downloads.
    pub hf_api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcessConfig {
    /// Path to llama-server binary. Empty = auto-detect.
    pub llama_server_path: String,
    /// Path to llama-diffusion-cli binary for DiffusionGemma GGUFs. Empty = auto-detect.
    pub llama_diffusion_cli_path: String,
    /// Number of GPU layers. -1 = all layers on GPU.
    pub gpu_layers: i32,
    /// Number of threads for generation. 0 = auto-detect.
    pub threads: u32,
    /// Number of threads for batch processing. 0 = same as threads.
    pub threads_batch: u32,
    /// Kill managed llama-server processes when the app exits.
    pub kill_on_exit: bool,
    /// Backend preference: "auto", "cuda", "cpu".
    pub backend_preference: String,
    /// Logical batch size for prompt processing (-b). 0 = default (2048).
    pub batch_size: u32,
    /// Physical micro-batch size (-ub). 0 = default (512).
    pub ubatch_size: u32,
    /// Enable Flash Attention (-fa).
    pub flash_attn: bool,
    /// Use memory-mapped model files (--mmap). Default true.
    pub use_mmap: bool,
    /// Force model to stay in RAM with mlock (--mlock).
    pub use_mlock: bool,
    /// Enable continuous batching (-cb). Default true.
    pub cont_batching: bool,
    /// Number of parallel inference slots (--parallel). Default 1.
    pub parallel_slots: u32,
    /// Primary GPU device index for multi-GPU (--main-gpu). Default 0.
    pub main_gpu: i32,
    /// KV cache defragmentation threshold (--defrag-thold). 0 = disabled.
    pub defrag_thold: f32,
    /// RoPE frequency scaling factor (--rope-freq-scale). 0 = auto.
    pub rope_freq_scale: f32,
    /// Fit mode passed to llama-server (--fit). Empty = unset.
    pub fit_mode: String,
    /// Optional KV cache RAM in MiB (--cache-ram).
    pub cache_ram_mb: Option<u32>,
    /// Directory used by llama.cpp's slot save/restore endpoints.
    pub slot_save_path: String,
    /// Persist idle slot KV data through llama.cpp's cache-idle-slots support.
    pub cache_idle_slots: bool,
    /// GGUF LoRA adapters registered at launch. They can be selected through
    /// llama.cpp's live /lora-adapters endpoint without reloading the base.
    pub lora_paths: Vec<String>,
    /// Register LoRAs without applying them to every request by default.
    pub lora_init_without_apply: bool,
    /// Optional context copy checkpoints (-ctk/--ctxc? exposed here as ctxcp).
    pub ctxcp: Option<u32>,
    /// Enable llama.cpp Jinja template mode (--jinja).
    pub use_jinja: bool,
    /// Reasoning mode passed to llama-server (--reasoning). Empty = unset.
    pub reasoning_mode: String,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Preserve reasoning in llama.cpp Jinja output when supported (--reasoning-preserve).
    pub reasoning_preserve: bool,
    /// Template selection mode: "builtin", "repo", or "custom".
    pub template_mode: String,
    /// Optional built-in chat template name when using bridge/builtin templates.
    pub template_name: Option<String>,
    /// Optional custom chat template file path.
    pub custom_template_path: Option<String>,
    /// Optional JSON object passed to --chat-template-kwargs.
    pub chat_template_kwargs_json: Option<String>,
    /// KV cache precision mode: "auto", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", or "custom".
    /// "auto" leaves both cache types to the configured backend.
    pub kv_cache_precision: String,
    /// Custom KV key cache type. Used only when kv_cache_precision is "custom".
    pub cache_type_k: String,
    /// Custom KV value cache type. Used only when kv_cache_precision is "custom".
    pub cache_type_v: String,
    /// Merge all parallel-slot KV caches into one contiguous buffer (--kv-unified).
    /// Reduces fragmentation; improves reuse across parallel HelixClaw agent requests.
    pub kv_unified: bool,
    /// Skip KV cache warmup on load (--no-warmup). Shaves 10-30 s off startup at the cost
    /// of a slightly slower first request.
    pub no_warmup: bool,
    /// Enable context-shift extension (--ctx-shift). Discards oldest tokens when the
    /// KV context fills, enabling "infinite" generation beyond ctx_size.
    pub ctx_shift: bool,
    /// GPU tensor-split ratios for multi-GPU setups (--tensor-split).
    /// e.g. [3.0, 2.0] for a 60/40 split across two GPUs. Empty = single GPU.
    pub tensor_split: Vec<f32>,
    /// Path to a GGUF draft model for speculative decoding (-md). Empty = disabled.
    /// Use a matching draft or assistant model from the same family.
    pub draft_model_path: String,
    /// llama.cpp MTP speculative decoding mode (--spec-type). Empty = disabled.
    /// Common value for Gemma/Qwen MTP draft models: "draft-mtp".
    pub spec_type: String,
    /// Draft tokens per MTP step (--spec-draft-n-max). 0 = server default.
    pub spec_draft_n_max: u32,
    /// Legacy persisted alias for max draft tokens per speculative step.
    /// Emitted as current --spec-draft-n-max when spec_draft_n_max is unset.
    pub draft_max_tokens: u32,
    /// Min draft tokens before verification (--spec-draft-n-min). 0 = server default.
    pub draft_min_tokens: u32,
    /// Min draft acceptance probability (--spec-draft-p-min). 0.0 = server default.
    pub draft_p_min: f32,
    /// Extra raw llama-server args appended after curated settings.
    pub extra_args: Vec<String>,
    /// DiffusionGemma output token budget passed to llama-diffusion-cli (-n).
    pub diffusion_n_predict: u32,
    /// DiffusionGemma KV cache mode: "auto", "on", or "off".
    pub diffusion_kv_cache: String,
    /// Show llama-diffusion-cli visual diffusion progress.
    pub diffusion_visual: bool,
    /// Extra raw llama-diffusion-cli args appended after curated settings.
    pub diffusion_extra_args: Vec<String>,
    /// Maximum time (seconds) to wait for a model to load. Default 300 (5 min).
    pub model_load_timeout_secs: u64,
    /// Maximum time (seconds) to wait for the first token during inference. Default 300.
    pub first_token_timeout_secs: u64,
    /// Maximum time (seconds) to wait between tokens during inference. Default 120.
    pub inter_token_timeout_secs: u64,
    /// Health check polling interval (milliseconds) during model load. Default 150.
    pub health_poll_interval_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub theme: String,
}

impl Default for KnowledgeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            embedding_model_path: String::new(),
            reranker_model_path: String::new(),
            gpu_layers: 0,
            threads: 0,
            context_size: 2_048,
            batch_size: 512,
            candidate_multiplier: 4,
            semantic_weight: 0.75,
        }
    }
}

impl Default for DesktopToolsConfig {
    fn default() -> Self {
        Self {
            mode: "off".to_string(),
            allowed_roots: Vec::new(),
            allow_outside_roots: false,
            full_access_override: false,
            max_file_bytes: 1_048_576,
            max_tool_calls: 8,
            timeout_seconds: 30,
            smart_routing: true,
            max_routed_tools: 6,
            read_file: true,
            list_directory: true,
            search_files: true,
            inspect_json: true,
            fetch_url: false,
            web_search: false,
            web_search_provider: "brave".to_string(),
            web_search_api_key: None,
            web_search_allowed_domains: Vec::new(),
            web_search_blocked_domains: Vec::new(),
            git_tools: true,
            write_file: false,
            terminal: false,
            mcp_enabled: false,
            mcp_servers: Vec::new(),
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            port: 8800,
            host: "127.0.0.1".to_string(),
            autostart: true,
            permissive_cors: false,
            allowed_origins: vec![
                "tauri://localhost".to_string(),
                "http://tauri.localhost".to_string(),
                "https://tauri.localhost".to_string(),
            ],
            default_temperature: None,
            default_top_p: None,
            default_top_k: None,
            default_max_tokens: None,
            default_ctx_size: Some(16384),
            tool_argument_repair_enabled: true,
            api_model_autoload_enabled: false,
            api_key: None,
            max_queued_requests: 64,
            queue_wait_timeout_secs: 900,
            request_timeline_retention_days: 14,
            request_timeline_max_rows: 200_000,
        }
    }
}

impl Default for ImageGenerationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            automatic_model_swap_enabled: false,
            runner_path: String::new(),
            output_dir: String::new(),
            default_bundle: "qwen-image-2.1-q4-k-m".to_string(),
            default_profile: "quality".to_string(),
            warn_temperature_c: 85.0,
            cooldown_temperature_c: 70.0,
            max_queued_jobs: crate::image_generation::queue::DEFAULT_MAX_QUEUED_IMAGE_JOBS,
            bundles: Vec::new(),
            profiles: vec![
                ImageGenerationProfileConfig::preview(),
                ImageGenerationProfileConfig::quality(),
                ImageGenerationProfileConfig::max_quality(),
            ],
        }
    }
}

impl Default for ImageModelBundleConfig {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            architecture: "qwen_image".to_string(),
            quantization: String::new(),
            transformer_path: String::new(),
            text_encoder_path: String::new(),
            vision_encoder_path: String::new(),
            vae_path: String::new(),
        }
    }
}

impl ImageGenerationProfileConfig {
    fn preview() -> Self {
        Self {
            id: "preview".to_string(),
            name: "Preview".to_string(),
            width: 512,
            height: 512,
            steps: 8,
            cfg_scale: 6.0,
            flow_shift: 0.0,
            sampling_method: "euler".to_string(),
            max_vram_gib: -1.0,
            auto_fit: true,
            diffusion_flash_attention: true,
            timeout_seconds: 1_800,
        }
    }

    fn quality() -> Self {
        Self {
            id: "quality".to_string(),
            name: "Quality".to_string(),
            width: 1024,
            height: 1024,
            steps: 20,
            cfg_scale: 6.0,
            flow_shift: 0.0,
            sampling_method: "euler".to_string(),
            max_vram_gib: -1.0,
            auto_fit: true,
            diffusion_flash_attention: true,
            timeout_seconds: 5_400,
        }
    }

    fn max_quality() -> Self {
        Self {
            id: "max_quality".to_string(),
            name: "Max Quality".to_string(),
            width: 2048,
            height: 2048,
            steps: 40,
            cfg_scale: 6.0,
            flow_shift: 0.0,
            sampling_method: "euler".to_string(),
            max_vram_gib: -1.0,
            auto_fit: true,
            diffusion_flash_attention: true,
            timeout_seconds: 7_200,
        }
    }
}

impl Default for ImageGenerationProfileConfig {
    fn default() -> Self {
        Self::quality()
    }
}

impl Default for ProvidersConfig {
    fn default() -> Self {
        Self {
            active: "managed_llamacpp".to_string(),
            lm_studio: ExternalProviderConfig {
                enabled: false,
                base_url: "http://127.0.0.1:1234/v1".to_string(),
                api_key: None,
            },
            sglang: ExternalProviderConfig {
                enabled: false,
                base_url: "http://127.0.0.1:30000/v1".to_string(),
                api_key: None,
            },
            openai: ExternalProviderConfig {
                enabled: false,
                base_url: "https://api.openai.com/v1".to_string(),
                api_key: None,
            },
        }
    }
}

fn default_sglang_provider() -> ExternalProviderConfig {
    ExternalProviderConfig {
        enabled: false,
        base_url: "http://127.0.0.1:30000/v1".to_string(),
        api_key: None,
    }
}

fn default_openai_provider() -> ExternalProviderConfig {
    ExternalProviderConfig {
        enabled: false,
        base_url: "https://api.openai.com/v1".to_string(),
        api_key: None,
    }
}

impl Default for ProcessConfig {
    fn default() -> Self {
        Self {
            llama_server_path: String::new(),
            llama_diffusion_cli_path: String::new(),
            gpu_layers: -1,
            threads: 0,
            threads_batch: 0,
            kill_on_exit: true,
            backend_preference: "auto".to_string(),
            batch_size: 0,
            ubatch_size: 0,
            flash_attn: true,
            use_mmap: true,
            use_mlock: false,
            cont_batching: true,
            parallel_slots: 1,
            main_gpu: 0,
            // Retained for settings-file compatibility only; current
            // llama.cpp builds deprecate the corresponding launch flag.
            defrag_thold: 0.0,
            rope_freq_scale: 0.0,
            fit_mode: String::new(),
            cache_ram_mb: None,
            slot_save_path: String::new(),
            cache_idle_slots: false,
            lora_paths: Vec::new(),
            lora_init_without_apply: true,
            ctxcp: None,
            use_jinja: false,
            reasoning_mode: String::new(),
            reasoning_effort: None,
            reasoning_preserve: false,
            template_mode: "repo".to_string(),
            template_name: None,
            custom_template_path: None,
            chat_template_kwargs_json: None,
            kv_cache_precision: "f16".to_string(),
            cache_type_k: "f16".to_string(),
            cache_type_v: "f16".to_string(),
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
            extra_args: Vec::new(),
            diffusion_n_predict: 2048,
            diffusion_kv_cache: "auto".to_string(),
            diffusion_visual: false,
            diffusion_extra_args: Vec::new(),
            model_load_timeout_secs: 300,
            first_token_timeout_secs: 300,
            inter_token_timeout_secs: 120,
            health_poll_interval_ms: 150,
        }
    }
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            theme: "dark".to_string(),
        }
    }
}

// Test state must never open the operator's sessions/download/job databases.
// Windows known-folder APIs do not honor an APPDATA environment override.
#[cfg(test)]
pub fn app_support_dir() -> PathBuf {
    static TEST_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    TEST_DIR
        .get_or_init(|| {
            let path = std::env::temp_dir()
                .join(format!("inferencebridge-tests-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&path).expect("create isolated test support directory");
            path
        })
        .clone()
}

#[cfg(not(test))]
pub fn app_support_dir() -> PathBuf {
    let mut candidates = Vec::new();

    if let Some(local) = dirs::data_local_dir() {
        candidates.push(local.join("InferenceBridge"));
    }
    if let Some(data) = dirs::data_dir() {
        candidates.push(data.join("InferenceBridge"));
    }
    if let Some(config) = dirs::config_dir() {
        candidates.push(config.join("InferenceBridge"));
    }
    candidates.push(PathBuf::from(".inference-bridge"));

    for candidate in &candidates {
        if directory_is_writable(candidate) {
            return candidate.clone();
        }
    }

    PathBuf::from(".")
}

#[cfg(not(test))]
fn directory_is_writable(path: &PathBuf) -> bool {
    if std::fs::create_dir_all(path).is_err() {
        return false;
    }

    let probe = path.join(".write-test");
    match std::fs::write(&probe, b"ok") {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

impl AppConfig {
    fn image_setup_files_exist(&self) -> bool {
        let Some(bundle) = self
            .image_generation
            .bundles
            .iter()
            .find(|bundle| bundle.id == self.image_generation.default_bundle)
        else {
            return false;
        };
        PathBuf::from(&self.image_generation.runner_path).is_file()
            && PathBuf::from(&bundle.transformer_path).is_file()
            && PathBuf::from(&bundle.text_encoder_path).is_file()
            && PathBuf::from(&bundle.vae_path).is_file()
    }

    /// Adopt a complete local Qwen-Image 2.1 lab bundle when the configured
    /// image stack is missing. A valid custom/legacy setup is never replaced.
    fn migrate_local_qwen_image_2_1(&mut self) -> bool {
        if self.image_setup_files_exist() {
            return false;
        }
        let mut search_roots = Vec::new();
        if let Ok(current_dir) = std::env::current_dir() {
            search_roots.push(current_dir);
        }
        if let Ok(executable) = std::env::current_exe() {
            if let Some(parent) = executable.parent() {
                search_roots.push(parent.to_path_buf());
            }
        }
        let Some(lab_root) = search_roots
            .iter()
            .flat_map(|root| root.ancestors())
            .map(|ancestor| ancestor.join("image-gen-lab"))
            .find(|candidate| candidate.is_dir())
        else {
            return false;
        };
        let models_root = lab_root
            .join("artifacts")
            .join("models")
            .join("qwen-image-2.1");
        let transformer = models_root.join("qwen-image-2.1-Q4_K_M.gguf");
        let text_encoder = models_root.join("Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf");
        let vision_encoder = models_root.join("mmproj-F16.gguf");
        let vae = models_root
            .join("vae")
            .join("qwen_image_2.1_vae_bf16.safetensors");
        if ![&transformer, &text_encoder, &vision_encoder, &vae]
            .into_iter()
            .all(|path| path.is_file())
        {
            return false;
        }
        let runtime_root = lab_root.join("artifacts").join("runtime");
        let Some(runner) = crate::image_generation::select_image_runner(
            &runtime_root,
            &self.image_generation.runner_path,
        ) else {
            return false;
        };

        let bundle = ImageModelBundleConfig {
            id: "qwen-image-2.1-q4-k-m".to_string(),
            name: "Qwen-Image 2.1".to_string(),
            architecture: "qwen_image_2_1".to_string(),
            quantization: "Q4_K_M".to_string(),
            transformer_path: transformer.to_string_lossy().to_string(),
            text_encoder_path: text_encoder.to_string_lossy().to_string(),
            vision_encoder_path: vision_encoder.to_string_lossy().to_string(),
            vae_path: vae.to_string_lossy().to_string(),
        };
        self.image_generation.enabled = true;
        self.image_generation.runner_path = runner.to_string_lossy().to_string();
        self.image_generation.output_dir = lab_root
            .join("ib-generated-images")
            .to_string_lossy()
            .to_string();
        self.image_generation.default_bundle = bundle.id.clone();
        self.image_generation.default_profile = "quality".to_string();
        self.image_generation.profiles = ImageGenerationConfig::default().profiles;
        self.image_generation
            .bundles
            .retain(|candidate| candidate.id != bundle.id);
        self.image_generation.bundles.push(bundle);
        true
    }

    /// Load config from the stable app support location first.
    ///
    /// Repository and working-directory files are never discovered implicitly.
    /// Release builds can start with different current directories depending on
    /// how the exe is launched; treating a checkout file as live configuration
    /// makes saved network settings appear to vanish after restart. CLI/dev users
    /// can opt into a specific fallback with `INFERENCE_BRIDGE_CONFIG`.
    ///
    /// If no config file is found anywhere, falls back to defaults with
    /// auto-detected LM Studio model cache as a scan directory.
    pub fn load() -> Self {
        let candidates = Self::config_candidates();
        for path in &candidates {
            if path.exists() {
                tracing::info!("Loading config from: {}", path.display());
                match std::fs::read_to_string(path) {
                    Ok(contents) => match toml::from_str::<AppConfig>(&contents) {
                        Ok(mut config) => {
                            config.process.kv_cache_precision =
                                crate::engine::process::normalize_kv_cache_precision(
                                    &config.process.kv_cache_precision,
                                );
                            if config.models.scan_dirs.is_empty() {
                                config.models.scan_dirs = Self::detect_model_dirs();
                                if !config.models.scan_dirs.is_empty() {
                                    tracing::info!(
                                        "Auto-detected model directories: {:?}",
                                        config.models.scan_dirs
                                    );
                                }
                            }
                            if config.migrate_local_qwen_image_2_1() {
                                tracing::info!(
                                    "Migrated missing image setup to local Qwen-Image 2.1 bundle"
                                );
                                if let Err(error) = config.save() {
                                    tracing::warn!(
                                        "Failed to persist Qwen-Image 2.1 migration: {error}"
                                    );
                                }
                            }
                            return config;
                        }
                        Err(e) => {
                            tracing::warn!("Failed to parse config at {}: {e}", path.display());
                        }
                    },
                    Err(e) => {
                        tracing::warn!("Failed to read config at {}: {e}", path.display());
                    }
                }
            }
        }

        tracing::warn!(
            "No config file found. Searched locations:\n{}",
            candidates
                .iter()
                .map(|p| format!("  - {}", p.display()))
                .collect::<Vec<_>>()
                .join("\n")
        );
        tracing::warn!(
            "Create one at {} or explicitly set INFERENCE_BRIDGE_CONFIG.",
            Self::appdata_config_path().display()
        );

        let mut config = Self::default();
        config.models.scan_dirs = Self::detect_model_dirs();
        if config.models.scan_dirs.is_empty() {
            tracing::warn!(
                "No model directories detected. Configure scan_dirs in your config file."
            );
        } else {
            tracing::info!(
                "Auto-detected model directories: {:?}",
                config.models.scan_dirs
            );
        }
        config
    }

    /// Save config to the stable app support location.
    pub fn save(&self) -> anyhow::Result<()> {
        let path = Self::appdata_config_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let contents = toml::to_string_pretty(self)?;
        std::fs::write(&path, contents)?;
        Ok(())
    }

    fn config_candidates() -> Vec<PathBuf> {
        let mut candidates = Vec::new();

        let appdata = Self::appdata_config_path();
        candidates.push(appdata.clone());

        if let Some(data) = dirs::data_dir() {
            let roaming = data.join("InferenceBridge").join("inference-bridge.toml");
            if !candidates.contains(&roaming) {
                candidates.push(roaming);
            }
        }
        if let Some(config) = dirs::config_dir() {
            let config_path = config.join("InferenceBridge").join("inference-bridge.toml");
            if !candidates.contains(&config_path) {
                candidates.push(config_path);
            }
        }

        if let Some(explicit) = std::env::var_os("INFERENCE_BRIDGE_CONFIG")
            .map(PathBuf::from)
            .filter(|path| !path.as_os_str().is_empty())
        {
            if !candidates.contains(&explicit) {
                candidates.push(explicit);
            }
        }
        candidates
    }

    fn appdata_config_path() -> PathBuf {
        app_support_dir().join("inference-bridge.toml")
    }

    pub fn config_file_path() -> PathBuf {
        Self::appdata_config_path()
    }

    fn detect_model_dirs() -> Vec<PathBuf> {
        let mut dirs_found = BTreeSet::new();

        for candidate in Self::candidate_model_dirs() {
            if candidate.is_dir() {
                tracing::info!("Found model directory candidate: {}", candidate.display());
                dirs_found.insert(candidate);
            }
        }

        for discovered in Self::discover_model_dirs_with_gguf() {
            tracing::info!("Found GGUF model directory: {}", discovered.display());
            dirs_found.insert(discovered);
        }

        dirs_found.into_iter().collect()
    }

    fn candidate_model_dirs() -> Vec<PathBuf> {
        let mut candidates = Vec::new();

        if let Some(home) = dirs::home_dir() {
            candidates.push(home.join(".cache").join("lm-studio").join("models"));
            candidates.push(home.join(".lmstudio").join("models"));
            candidates.push(home.join("models"));
            candidates.push(home.join("Models"));
            candidates.push(home.join("gguf-models"));
            candidates.push(home.join("Documents").join("models"));
            candidates.push(home.join("Documents").join("Models"));
            candidates.push(home.join("Documents").join("gguf-models"));
            candidates.push(home.join("Downloads").join("models"));
            candidates.push(home.join("Downloads").join("Models"));
            candidates.push(home.join("Downloads").join("gguf-models"));
            candidates.push(home.join("Desktop").join("models"));
            candidates.push(home.join("Desktop").join("Models"));
        }

        if let Some(local) = dirs::data_local_dir() {
            candidates.push(local.join("LM Studio").join("models"));
            candidates.push(local.join("lm-studio").join("models"));
            candidates.push(local.join("nomic.ai").join("GPT4All").join("models"));
            candidates.push(local.join("Ollama").join("models"));
        }

        if let Some(data) = dirs::data_dir() {
            candidates.push(data.join("LM Studio").join("models"));
            candidates.push(data.join("lm-studio").join("models"));
        }

        candidates
    }

    fn discover_model_dirs_with_gguf() -> Vec<PathBuf> {
        let mut roots = Vec::new();

        if let Some(home) = dirs::home_dir() {
            roots.push(home.join("Documents"));
            roots.push(home.join("Downloads"));
            roots.push(home.join("Desktop"));
            roots.push(home.join(".cache").join("lm-studio"));
        }

        if let Some(local) = dirs::data_local_dir() {
            roots.push(local.join("LM Studio"));
            roots.push(local.join("lm-studio"));
            roots.push(local.join("nomic.ai").join("GPT4All"));
        }

        let mut found = BTreeSet::new();
        for root in roots {
            Self::collect_gguf_dirs(&root, 0, 3, &mut found);
        }

        found.into_iter().collect()
    }

    fn collect_gguf_dirs(
        dir: &PathBuf,
        depth: usize,
        max_depth: usize,
        found: &mut BTreeSet<PathBuf>,
    ) {
        if depth > max_depth || !dir.is_dir() {
            return;
        }

        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(_) => return,
        };

        let mut has_gguf = false;
        let mut child_dirs = Vec::new();

        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                child_dirs.push(path);
                continue;
            }

            if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            {
                has_gguf = true;
            }
        }

        if has_gguf {
            found.insert(dir.clone());
        }

        for child in child_dirs {
            Self::collect_gguf_dirs(&child, depth + 1, max_depth, found);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AppConfig;

    #[test]
    fn desktop_startup_model_is_opt_in_and_survives_a_config_save() {
        let mut models: super::ModelsConfig = toml::from_str("scan_dirs = []").unwrap();
        assert!(models.startup_model.is_none());
        assert!(!toml::to_string(&models).unwrap().contains("startup_model"));
        let path = std::env::temp_dir().join("chat models").join("test.gguf");
        models.startup_model = Some(path.clone());
        let restored: super::ModelsConfig =
            toml::from_str(&toml::to_string(&models).unwrap()).unwrap();
        assert_eq!(restored.startup_model.as_deref(), Some(path.as_path()));
    }

    #[test]
    fn legacy_config_without_kv_precision_uses_the_fp16_default() {
        let config: AppConfig = toml::from_str(
            r#"
[process]
gpu_layers = -1
cache_type_k = "q8_0"
cache_type_v = "q8_0"
"#,
        )
        .expect("legacy configuration should deserialize");

        assert_eq!(config.process.kv_cache_precision, "f16");
    }
}
