//! Scan directories for .gguf model files and extract metadata.

use std::path::{Path, PathBuf};

use super::{gguf::GgufMeta, overrides::HfModelMetadata, profiles::ModelProfile};

/// Information about a discovered model file.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ScannedModel {
    pub path: PathBuf,
    pub filename: String,
    pub size_bytes: u64,
    pub profile: ModelProfile,
    pub hf_metadata: Option<HfModelMetadata>,
    /// Architecture metadata read directly from the GGUF header.
    /// `None` if the file could not be parsed (e.g. during a fast rescan).
    pub gguf_meta: Option<GgufMeta>,
    /// True only when the GGUF tensor table contains native MTP/next-token
    /// prediction heads. Directory and repository names are not trusted.
    pub supports_mtp: bool,
}

/// Scan a directory recursively for .gguf files.
pub fn scan_directory(dir: &Path) -> Vec<ScannedModel> {
    if !dir.is_dir() {
        tracing::warn!(?dir, "Model scan directory does not exist");
        return Vec::new();
    }
    let mut paths = Vec::new();
    collect_gguf_paths(dir, &mut paths);
    let mut models = parse_paths(&paths);
    models.sort_by(|a, b| a.filename.cmp(&b.filename));
    models
}

/// Walk `dir` recursively and collect paths to standalone `.gguf` model files.
///
/// Auxiliary files (mmproj sidecars, tokenizers, control vectors) are filtered
/// out here — by filename alone — so their headers are never parsed.
fn collect_gguf_paths(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            tracing::warn!(?dir, error = %e, "Failed to read model directory");
            return;
        }
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_gguf_paths(&path, out);
        } else if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            let is_aux = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_auxiliary_file);
            if !is_aux {
                out.push(path);
            }
        }
    }
}

/// Parse a batch of GGUF paths in parallel, then flush the metadata cache once.
///
/// Header parsing is I/O-bound and independent per file, so it fans out across
/// the rayon thread pool. The `(size, mtime) → GgufMeta` cache means unchanged
/// files on a rescan skip parsing entirely.
fn parse_paths(paths: &[PathBuf]) -> Vec<ScannedModel> {
    use rayon::prelude::*;
    let models: Vec<ScannedModel> = paths
        .par_iter()
        .filter_map(|p| parse_model_file(p))
        .collect();
    super::gguf::flush_gguf_cache();
    models
}

fn parse_model_file(path: &Path) -> Option<ScannedModel> {
    let filename = path.file_name()?.to_string_lossy().to_string();
    let metadata = std::fs::metadata(path).ok()?;
    let gguf_meta = super::gguf::read_gguf_meta_cached(path);
    let architecture = gguf_meta
        .as_ref()
        .and_then(|meta| meta.architecture.as_deref());
    let profile = super::overrides::detect_effective_profile_with_arch(&filename, architecture);
    let hf_metadata = super::overrides::effective_hf_metadata(&filename);
    let supports_mtp = super::gguf::has_mtp_tensors(path);
    Some(ScannedModel {
        path: path.to_path_buf(),
        filename,
        size_bytes: metadata.len(),
        profile,
        hf_metadata,
        gguf_meta,
        supports_mtp,
    })
}

/// Check if a GGUF file is an auxiliary file (not a standalone model).
/// Filters out multimodal projection files, tokenizers, etc.
fn is_auxiliary_file(filename: &str) -> bool {
    let lower = filename.to_lowercase();
    // Multimodal projection files (vision adapters)
    if lower.starts_with("mmproj")
        || lower.contains("-mmproj")
        || lower.contains("_mmproj")
        || lower.contains(".mmproj")
    {
        return true;
    }
    // Tokenizer / vocab-only files
    if lower.contains("tokenizer") || lower.contains("vocab-only") {
        return true;
    }
    // Control vectors / LoRA adapters
    if lower.contains("control-vector") || lower.contains("control_vector") {
        return true;
    }
    // Standalone MTP prediction heads are draft companions, not chat models.
    // The official Qwen3.8 llama.cpp repositories use names such as
    // `mtp-Qwen3.8-27B-Q4_0.gguf`. Keep them out of the main model picker while
    // still allowing the load dialog to discover and attach them explicitly.
    if is_mtp_companion_filename(&lower) {
        return true;
    }
    false
}

fn normalized_model_name(value: &str) -> String {
    value
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn is_mtp_companion_filename(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.starts_with("mtp-")
        || lower.starts_with("mtp_")
        || lower.starts_with("mtp.")
        || lower.starts_with("draft-mtp-")
        || lower.contains("-mtp-only-")
        || lower.contains("_mtp_only_")
}

fn qwen38_27b_name(filename: &str) -> bool {
    let normalized = normalized_model_name(filename);
    normalized.contains("qwen3827b")
}

/// Find a conservative, exact-family MTP companion beside a Qwen3.8 target.
/// Unsloth keeps current companions in an `MTP/` subdirectory, so inspect that
/// one well-known level as well as the target directory. Do not recurse more
/// broadly: a draft head from a different model release must never be paired
/// merely because it exists somewhere below the same model root.
/// Q4_0 is preferred because speculative heads should be small and fast; Q8_0
/// and BF16 remain selectable manually when the user has more memory.
pub fn find_mtp_companion_for_model(model_path: &Path) -> Option<PathBuf> {
    let model_name = model_path.file_name()?.to_string_lossy();
    if !qwen38_27b_name(&model_name) {
        return None;
    }

    let parent = model_path.parent()?;
    let mut search_dirs = vec![parent.to_path_buf()];
    if let Ok(entries) = std::fs::read_dir(parent) {
        search_dirs.extend(entries.flatten().map(|entry| entry.path()).filter(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.eq_ignore_ascii_case("mtp"))
        }));
    }

    let mut candidates = search_dirs
        .into_iter()
        .filter_map(|directory| std::fs::read_dir(directory).ok())
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
        })
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| is_mtp_companion_filename(name) && qwen38_27b_name(name))
        })
        .collect::<Vec<_>>();

    candidates.sort_by_key(|path| {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if name.contains("q4_0") {
            0
        } else if name.contains("q8_0") {
            1
        } else if name.contains("bf16") || name.contains("f16") {
            2
        } else {
            3
        }
    });
    candidates.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::{find_mtp_companion_for_model, is_auxiliary_file};

    #[test]
    fn treats_dot_mmproj_files_as_auxiliary() {
        assert!(is_auxiliary_file(
            "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved.mmproj-f16.gguf"
        ));
    }

    #[test]
    fn keeps_regular_models_visible() {
        assert!(!is_auxiliary_file(
            "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved.Q4_K_S.gguf"
        ));
    }

    #[test]
    fn hides_official_qwen38_mtp_companions_from_the_model_list() {
        assert!(is_auxiliary_file("mtp-Qwen3.8-27B-Q4_0.gguf"));
        assert!(is_auxiliary_file("draft-mtp-Qwen3.8-27B-Q8_0.gguf"));
    }

    #[test]
    fn finds_the_small_qwen38_mtp_companion_beside_the_target() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-qwen38-mtp-sidecar-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp model directory");
        let target = dir.join("Qwen3.8-27B-Q4_K_M.gguf");
        let q8 = dir.join("mtp-Qwen3.8-27B-Q8_0.gguf");
        let q4 = dir.join("mtp-Qwen3.8-27B-Q4_0.gguf");
        std::fs::write(&target, b"target").expect("write target");
        std::fs::write(&q8, b"draft q8").expect("write q8 draft");
        std::fs::write(&q4, b"draft q4").expect("write q4 draft");

        assert_eq!(find_mtp_companion_for_model(&target), Some(q4));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn finds_unsloth_qwen38_mtp_companion_in_mtp_subdirectory() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-qwen38-mtp-subdirectory-test-{}",
            uuid::Uuid::new_v4()
        ));
        let mtp_dir = dir.join("MTP");
        std::fs::create_dir_all(&mtp_dir).expect("create Unsloth MTP directory");
        let target = dir.join("Qwen3.8-27B-UD-Q4_K_M.gguf");
        let companion = mtp_dir.join("mtp-Qwen3.8-27B-Q4_0.gguf");
        std::fs::write(&target, b"target").expect("write target");
        std::fs::write(&companion, b"draft q4").expect("write draft");

        assert_eq!(find_mtp_companion_for_model(&target), Some(companion));

        let _ = std::fs::remove_dir_all(dir);
    }
}

/// Scan all configured directories and return all found models.
///
/// Paths are collected across every directory and de-duplicated *before*
/// parsing, so overlapping scan dirs never parse the same file twice and the
/// whole batch is parsed in one parallel pass with a single cache flush.
pub fn scan_all(dirs: &[PathBuf]) -> Vec<ScannedModel> {
    let mut paths = Vec::new();
    for dir in dirs {
        if dir.is_dir() {
            collect_gguf_paths(dir, &mut paths);
        } else {
            tracing::warn!(?dir, "Model scan directory does not exist");
        }
    }
    paths.sort();
    paths.dedup();

    let mut all = parse_paths(&paths);
    all.sort_by(|a, b| a.path.cmp(&b.path));
    all.dedup_by(|a, b| a.path == b.path);
    all
}
