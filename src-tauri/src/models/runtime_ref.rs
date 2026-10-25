use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::engine::process::LaunchPreview;
use crate::models::scanner::ScannedModel;

/// Canonical identity for the model instance currently serving requests.
/// Display names remain user-friendly, while reuse and swap decisions can use
/// stable local/Hugging Face/provider identifiers instead of filename guesses.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RuntimeModelRef {
    pub source_kind: String,
    pub local_path: Option<String>,
    pub hf_repo: Option<String>,
    pub hf_file: Option<String>,
    pub provider: Option<String>,
    pub provider_model_id: Option<String>,
    pub display_name: String,
    pub instance_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_sha256: Option<String>,
}

impl RuntimeModelRef {
    pub fn from_launch(display_name: impl Into<String>, preview: &LaunchPreview) -> Self {
        let display_name = display_name.into();
        let hf_repo = preview.hf_repo.as_deref().map(normalize_repo);
        let hf_file = preview.hf_file.as_deref().map(normalize_slashes);
        let source_kind = if hf_repo.is_some() && hf_file.is_some() {
            "hugging_face"
        } else {
            "local_file"
        };
        Self {
            source_kind: source_kind.to_string(),
            local_path: Some(normalize_local_path(Path::new(&preview.model_path))),
            hf_repo,
            hf_file,
            provider: None,
            provider_model_id: None,
            display_name,
            instance_id: uuid::Uuid::new_v4().to_string(),
            content_sha256: None,
            profile_sha256: None,
        }
    }

    pub fn provider(
        provider: impl Into<String>,
        model_id: impl Into<String>,
        display_name: impl Into<String>,
    ) -> Self {
        let provider = provider.into();
        let model_id = model_id.into();
        Self {
            source_kind: "provider".to_string(),
            local_path: None,
            hf_repo: None,
            hf_file: None,
            provider: Some(provider.trim().to_ascii_lowercase()),
            provider_model_id: Some(model_id.trim().to_string()),
            display_name: display_name.into(),
            instance_id: uuid::Uuid::new_v4().to_string(),
            content_sha256: None,
            profile_sha256: None,
        }
    }

    pub fn bind_scanned(mut self, model: &ScannedModel) -> Self {
        self.content_sha256 = scanned_content_sha256(model);
        self.profile_sha256 = Some(profile_sha256(model));
        self
    }

    pub fn same_source(&self, other: &Self) -> bool {
        match (self.source_kind.as_str(), other.source_kind.as_str()) {
            ("provider", "provider") => {
                self.provider == other.provider && self.provider_model_id == other.provider_model_id
            }
            ("hugging_face", "hugging_face") => {
                self.hf_repo == other.hf_repo && self.hf_file == other.hf_file
            }
            _ => self.local_path.is_some() && self.local_path == other.local_path,
        }
    }

    pub fn matches_local_path(&self, path: &Path) -> bool {
        self.local_path
            .as_deref()
            .is_some_and(|current| current == normalize_local_path(path))
    }

    pub fn matches_scanned_identity(&self, model: &ScannedModel) -> bool {
        let content_sha256 = scanned_content_sha256(model);
        self.matches_local_path(&model.path)
            && content_sha256.is_some()
            && self.content_sha256 == content_sha256
            && self.profile_sha256.as_deref() == Some(profile_sha256(model).as_str())
    }
}

pub fn scanned_content_sha256(model: &ScannedModel) -> Option<String> {
    model
        .hf_metadata
        .as_ref()
        .and_then(|metadata| metadata.file_oid.as_deref())
        .map(|value| {
            value
                .trim()
                .trim_start_matches("sha256:")
                .to_ascii_lowercase()
        })
        .filter(|value| value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

pub fn profile_sha256(model: &ScannedModel) -> String {
    let profile = serde_json::to_vec(&model.profile).unwrap_or_default();
    format!("{:x}", Sha256::digest(profile))
}

fn normalize_repo(value: &str) -> String {
    value.trim().trim_matches('/').to_ascii_lowercase()
}

fn normalize_slashes(value: &str) -> String {
    value.trim().replace('\\', "/")
}

fn normalize_local_path(path: &Path) -> String {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(path)
        }
    });
    let value = normalize_slashes(&resolved.to_string_lossy());
    if cfg!(target_os = "windows") {
        value.to_ascii_lowercase()
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::RuntimeModelRef;

    #[test]
    fn provider_identity_requires_provider_and_exact_model_id() {
        let first = RuntimeModelRef::provider("lm_studio", "qwen/qwen-27b", "Qwen");
        let same = RuntimeModelRef::provider("LM_STUDIO", "qwen/qwen-27b", "Alias");
        let different_quant = RuntimeModelRef::provider("lm_studio", "qwen/qwen-27b-q8", "Qwen Q8");
        assert!(first.same_source(&same));
        assert!(!first.same_source(&different_quant));
    }
}
