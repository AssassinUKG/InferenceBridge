use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{OnceLock, RwLock};

use serde::{Deserialize, Serialize};

use super::profiles::{ModelProfile, ParserType, RendererType, ThinkTagStyle, ToolCallFormat};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelProfileOverride {
    /// Versioned GUI launch settings. Kept as JSON so new controls remain
    /// backward-compatible without forcing a migration of this store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remembered_launch_config: Option<serde_json::Value>,
    /// User-named launch presets shown by the model inspector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saved_launch_configs: Option<Vec<serde_json::Value>>,
    /// Capability hint learned from repository metadata. A positive hint may
    /// promote a model, but a negative hint must not override stronger local
    /// evidence such as the GGUF architecture, filename family, or mmproj.
    pub supports_vision: Option<bool>,
    /// Explicit user choice from the model inspector. Kept separate from the
    /// repository hint so incomplete conversion metadata cannot silently
    /// demote a multimodal model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_vision_override: Option<bool>,
    pub hf_repo_id: Option<String>,
    pub hf_file: Option<String>,
    pub hf_source_revision: Option<String>,
    pub hf_file_oid: Option<String>,
    pub hf_file_size: Option<u64>,
    pub hf_template_path: Option<String>,
    pub hf_has_repo_template: Option<bool>,
    pub tool_call_format: Option<ToolCallFormat>,
    pub think_tag_style: Option<ThinkTagStyle>,
    pub interleaved_think_tool: Option<bool>,
    pub supports_parallel_tools: Option<bool>,
    pub default_max_output_tokens: Option<Option<u32>>,
    pub default_context_window: Option<Option<u32>>,
    pub max_context_window: Option<Option<u32>>,
    pub parser_type: Option<ParserType>,
    pub renderer_type: Option<RendererType>,
    pub stop_markers: Option<Vec<String>>,
    pub allow_fallback_extraction: Option<bool>,
    pub default_presence_penalty: Option<Option<f32>>,
    pub default_temperature: Option<Option<f32>>,
    pub default_top_p: Option<Option<f32>>,
    pub default_top_k: Option<Option<i32>>,
    pub default_min_p: Option<Option<f32>>,
    pub disable_thinking_for_tools: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelOverrideStore {
    #[serde(default)]
    pub models: HashMap<String, ModelProfileOverride>,
    /// Exact settings from the most recent successful managed model load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used_launch: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HfModelMetadata {
    pub repo_id: Option<String>,
    pub file: Option<String>,
    pub source_revision: Option<String>,
    pub file_oid: Option<String>,
    pub file_size: Option<u64>,
    pub template_path: Option<String>,
    pub has_repo_template: bool,
    pub supports_vision: Option<bool>,
}

impl ModelProfileOverride {
    pub fn apply(&self, profile: &mut ModelProfile) {
        if self.supports_vision == Some(true) {
            profile.supports_vision = true;
        }
        if let Some(value) = self.tool_call_format {
            profile.tool_call_format = value;
        }
        if let Some(value) = self.think_tag_style {
            profile.think_tag_style = value;
        }
        if let Some(value) = self.interleaved_think_tool {
            profile.interleaved_think_tool = value;
        }
        if let Some(value) = self.supports_parallel_tools {
            profile.supports_parallel_tools = value;
        }
        if let Some(value) = self.default_max_output_tokens {
            profile.default_max_output_tokens = value;
        }
        if let Some(value) = self.default_context_window {
            profile.default_context_window = value;
        }
        if let Some(value) = self.max_context_window {
            profile.max_context_window = value;
        }
        if let Some(value) = self.parser_type {
            profile.parser_type = value;
        }
        if let Some(value) = self.renderer_type {
            profile.renderer_type = value;
        }
        if let Some(value) = self.stop_markers.clone() {
            profile.stop_markers = value;
        }
        if let Some(value) = self.allow_fallback_extraction {
            profile.allow_fallback_extraction = value;
        }
        if let Some(value) = self.default_presence_penalty {
            profile.default_presence_penalty = value;
        }
        if let Some(value) = self.default_temperature {
            profile.default_temperature = value;
        }
        if let Some(value) = self.default_top_p {
            profile.default_top_p = value;
        }
        if let Some(value) = self.default_top_k {
            profile.default_top_k = value;
        }
        if let Some(value) = self.default_min_p {
            profile.default_min_p = value;
        }
        if let Some(value) = self.disable_thinking_for_tools {
            profile.disable_thinking_for_tools = value;
        }
        if let Some(value) = self.supports_vision_override {
            profile.supports_vision = value;
        }
    }
}

impl ModelOverrideStore {
    pub fn matching_override(&self, model_name: &str) -> Option<&ModelProfileOverride> {
        let lower = model_name.to_lowercase();

        self.models.get(&lower).or_else(|| {
            self.models.iter().find_map(|(key, value)| {
                let key_lower = key.to_lowercase();
                if lower == key_lower
                    || lower.trim_end_matches(".gguf") == key_lower.trim_end_matches(".gguf")
                    || lower.contains(&key_lower)
                {
                    Some(value)
                } else {
                    None
                }
            })
        })
    }
}

/// Recommended-settings defaults keyed by GGUF `general.architecture`.
///
/// This is the runtime-editable surface for keeping sampler/profile defaults
/// current with what model authors publish — edit `model-defaults.json` and
/// reload, no recompile. Applied *after* the base profile but *before* the
/// per-model overrides in `model-overrides.json`, so a per-model entry always
/// wins.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ArchDefaultsStore {
    #[serde(default)]
    pub architectures: HashMap<String, ModelProfileOverride>,
}

impl ArchDefaultsStore {
    pub fn matching(&self, architecture: &str) -> Option<&ModelProfileOverride> {
        self.architectures.get(&architecture.to_lowercase())
    }
}

fn overrides_path() -> PathBuf {
    crate::config::app_support_dir().join("model-overrides.json")
}

fn overrides_store_lock() -> &'static RwLock<()> {
    static LOCK: OnceLock<RwLock<()>> = OnceLock::new();
    LOCK.get_or_init(|| RwLock::new(()))
}

fn arch_defaults_path() -> PathBuf {
    crate::config::app_support_dir().join("model-defaults.json")
}

/// Load architecture-keyed recommended defaults. Missing file = no defaults.
pub fn load_arch_defaults() -> ArchDefaultsStore {
    let path = arch_defaults_path();
    let contents = match std::fs::read_to_string(&path) {
        Ok(contents) => contents,
        Err(_) => return ArchDefaultsStore::default(),
    };

    match serde_json::from_str::<ArchDefaultsStore>(&contents) {
        Ok(store) => store,
        Err(error) => {
            tracing::warn!(path = %path.display(), error = %error, "Failed to parse model defaults");
            ArchDefaultsStore::default()
        }
    }
}

fn save_overrides(store: &ModelOverrideStore) -> Result<(), String> {
    let path = overrides_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("Failed to create {}: {error}", parent.display()))?;
    }

    let contents = serde_json::to_string_pretty(store)
        .map_err(|error| format!("Failed to serialize model overrides: {error}"))?;
    std::fs::write(&path, contents)
        .map_err(|error| format!("Failed to write {}: {error}", path.display()))?;
    Ok(())
}

fn load_overrides_unlocked() -> ModelOverrideStore {
    let path = overrides_path();
    let contents = match std::fs::read_to_string(&path) {
        Ok(contents) => contents,
        Err(_) => return ModelOverrideStore::default(),
    };

    match serde_json::from_str::<ModelOverrideStore>(&contents) {
        Ok(store) => store,
        Err(error) => {
            tracing::warn!(path = %path.display(), error = %error, "Failed to parse model overrides");
            ModelOverrideStore::default()
        }
    }
}

pub fn load_overrides() -> ModelOverrideStore {
    let _guard = overrides_store_lock()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    load_overrides_unlocked()
}

pub fn last_used_launch() -> Option<serde_json::Value> {
    load_overrides().last_used_launch
}

pub fn set_last_used_launch(config: serde_json::Value) -> Result<(), String> {
    restore_last_used_launch(Some(config))
}

pub fn restore_last_used_launch(config: Option<serde_json::Value>) -> Result<(), String> {
    let _guard = overrides_store_lock()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut store = load_overrides_unlocked();
    store.last_used_launch = config;
    save_overrides(&store)
}

pub fn detect_effective_profile(model_name: &str) -> ModelProfile {
    detect_effective_profile_with_arch(model_name, None)
}

/// Build the effective profile, layering (highest precedence last):
/// base profile (name + architecture) → architecture defaults
/// (`model-defaults.json`) → per-model overrides (`model-overrides.json`).
pub fn detect_effective_profile_with_arch(
    model_name: &str,
    architecture: Option<&str>,
) -> ModelProfile {
    let mut profile = ModelProfile::detect_with_arch(model_name, architecture);
    if let Some(arch) = architecture {
        if let Some(defaults) = load_arch_defaults().matching(arch) {
            defaults.apply(&mut profile);
        }
    }
    if let Some(override_entry) = load_overrides().matching_override(model_name) {
        override_entry.apply(&mut profile);
    }
    profile
}

pub fn effective_override(model_name: &str) -> Option<ModelProfileOverride> {
    load_overrides().matching_override(model_name).cloned()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelLaunchPreferences {
    pub remembered_config: Option<serde_json::Value>,
    #[serde(default)]
    pub saved_configs: Vec<serde_json::Value>,
}

fn normalized_model_key(model_name: &str) -> Result<String, String> {
    let key = model_name.trim().to_ascii_lowercase();
    if key.is_empty() {
        return Err("Model name cannot be empty when saving launch settings".to_string());
    }
    Ok(key)
}

pub fn model_launch_preferences(model_name: &str) -> ModelLaunchPreferences {
    let key = model_name.trim().to_ascii_lowercase();
    let Some(entry) = load_overrides().models.get(&key).cloned() else {
        return ModelLaunchPreferences::default();
    };
    ModelLaunchPreferences {
        remembered_config: entry.remembered_launch_config,
        saved_configs: entry.saved_launch_configs.unwrap_or_default(),
    }
}

pub fn set_remembered_launch_config(
    model_name: &str,
    config: Option<serde_json::Value>,
) -> Result<(), String> {
    let key = normalized_model_key(model_name)?;
    let _guard = overrides_store_lock()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut store = load_overrides_unlocked();
    store
        .models
        .entry(key)
        .or_default()
        .remembered_launch_config = config;
    save_overrides(&store)
}

pub fn set_saved_launch_configs(
    model_name: &str,
    configs: Vec<serde_json::Value>,
) -> Result<(), String> {
    let key = normalized_model_key(model_name)?;
    let _guard = overrides_store_lock()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut store = load_overrides_unlocked();
    store.models.entry(key).or_default().saved_launch_configs = if configs.is_empty() {
        None
    } else {
        Some(configs)
    };
    save_overrides(&store)
}

pub fn save_named_launch_config(model_name: &str, config: serde_json::Value) -> Result<(), String> {
    let name = config
        .get("name")
        .and_then(serde_json::Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .ok_or_else(|| "A model profile name is required.".to_string())?;
    let key = normalized_model_key(model_name)?;
    let _guard = overrides_store_lock()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut store = load_overrides_unlocked();
    let configs = store
        .models
        .entry(key)
        .or_default()
        .saved_launch_configs
        .get_or_insert_with(Vec::new);
    if let Some(existing) = configs
        .iter_mut()
        .find(|entry| entry.get("name").and_then(serde_json::Value::as_str) == Some(name))
    {
        *existing = config;
    } else {
        configs.push(config);
    }
    save_overrides(&store)
}

pub fn effective_hf_metadata(model_name: &str) -> Option<HfModelMetadata> {
    let override_entry = load_overrides().matching_override(model_name)?.clone();
    if override_entry.hf_repo_id.is_none()
        && override_entry.hf_file.is_none()
        && override_entry.hf_source_revision.is_none()
        && override_entry.hf_file_oid.is_none()
        && override_entry.hf_file_size.is_none()
        && override_entry.hf_template_path.is_none()
        && override_entry.hf_has_repo_template.is_none()
        && override_entry.supports_vision.is_none()
    {
        return None;
    }

    Some(HfModelMetadata {
        repo_id: override_entry.hf_repo_id,
        file: override_entry.hf_file,
        source_revision: override_entry.hf_source_revision,
        file_oid: override_entry.hf_file_oid,
        file_size: override_entry.hf_file_size,
        template_path: override_entry.hf_template_path,
        has_repo_template: override_entry.hf_has_repo_template.unwrap_or(false),
        supports_vision: override_entry.supports_vision,
    })
}

pub fn set_model_supports_vision_override(
    model_name: &str,
    supports_vision: bool,
) -> Result<(), String> {
    let normalized_name = model_name.trim().to_lowercase();
    if normalized_name.is_empty() {
        return Err("Model name cannot be empty when saving overrides".to_string());
    }

    let _guard = overrides_store_lock()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut store = load_overrides_unlocked();
    let entry = store.models.entry(normalized_name).or_default();
    entry.supports_vision_override = Some(supports_vision);
    save_overrides(&store)
}

pub fn set_model_hf_metadata_override(
    model_name: &str,
    metadata: HfModelMetadata,
) -> Result<(), String> {
    let normalized_name = model_name.trim().to_lowercase();
    if normalized_name.is_empty() {
        return Err("Model name cannot be empty when saving overrides".to_string());
    }

    let _guard = overrides_store_lock()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut store = load_overrides_unlocked();
    let entry = store.models.entry(normalized_name).or_default();
    let same_source = entry.hf_repo_id == metadata.repo_id && entry.hf_file == metadata.file;
    entry.hf_repo_id = metadata.repo_id;
    entry.hf_file = metadata.file;
    if same_source {
        if metadata.source_revision.is_some() {
            entry.hf_source_revision = metadata.source_revision;
        }
        if metadata.file_oid.is_some() {
            entry.hf_file_oid = metadata.file_oid;
        }
        if metadata.file_size.is_some() {
            entry.hf_file_size = metadata.file_size;
        }
    } else {
        entry.hf_source_revision = metadata.source_revision;
        entry.hf_file_oid = metadata.file_oid;
        entry.hf_file_size = metadata.file_size;
    }
    entry.hf_template_path = metadata.template_path;
    entry.hf_has_repo_template = Some(metadata.has_repo_template);
    if let Some(supports_vision) = metadata.supports_vision {
        entry.supports_vision = Some(supports_vision);
    }
    save_overrides(&store)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_repository_hint_does_not_demote_detected_qwen_vision() {
        let mut profile = ModelProfile::detect("Qwen3.5-4B-Q4_K_M.gguf");
        assert!(profile.supports_vision);

        ModelProfileOverride {
            supports_vision: Some(false),
            ..Default::default()
        }
        .apply(&mut profile);

        assert!(profile.supports_vision);
    }

    #[test]
    fn positive_repository_hint_promotes_an_ambiguous_model() {
        let mut profile = ModelProfile::detect("renamed-local-model.gguf");
        assert!(!profile.supports_vision);

        ModelProfileOverride {
            supports_vision: Some(true),
            ..Default::default()
        }
        .apply(&mut profile);

        assert!(profile.supports_vision);
    }

    #[test]
    fn explicit_user_override_can_disable_detected_vision() {
        let mut profile = ModelProfile::detect("Qwen3.8-27B-Q4_K_M.gguf");
        ModelProfileOverride {
            supports_vision_override: Some(false),
            ..Default::default()
        }
        .apply(&mut profile);

        assert!(!profile.supports_vision);
    }
}
