//! Scan directories for .gguf model files and extract metadata.

use std::path::{Path, PathBuf};

use super::{gguf::GgufMeta, overrides::HfModelMetadata, profiles::ModelProfile};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CachedTemplateCandidate {
    pub path: PathBuf,
    pub source_repo: String,
    pub source: String,
}

/// Information about a discovered model file.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ScannedModel {
    pub path: PathBuf,
    pub filename: String,
    pub size_bytes: u64,
    pub profile: ModelProfile,
    pub hf_metadata: Option<HfModelMetadata>,
    /// Cached repository facts parsed during the scan. This is deliberately
    /// separate from the effective runtime profile so the UI can distinguish
    /// author metadata from IB defaults and GGUF ground truth.
    pub hf_profile_hints: Option<super::sidecars::HfProfileHints>,
    /// Architecture metadata read directly from the GGUF header.
    /// `None` if the file could not be parsed (e.g. during a fast rescan).
    pub gguf_meta: Option<GgufMeta>,
    /// True only when the GGUF tensor table contains native MTP/next-token
    /// prediction heads. Directory and repository names are not trusted.
    pub supports_mtp: bool,
    /// Sidecars and managed templates are resolved once during the scan. The
    /// UI-facing model list must remain an in-memory projection with no file I/O.
    pub mmproj_candidate: Option<PathBuf>,
    pub mtp_companion_candidate: Option<PathBuf>,
    pub template_candidate: Option<CachedTemplateCandidate>,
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
    super::gguf::flush_gguf_cache();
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
    models
}

fn parse_model_file(path: &Path) -> Option<ScannedModel> {
    let filename = path.file_name()?.to_string_lossy().to_string();
    let metadata = std::fs::metadata(path).ok()?;
    let gguf_meta = super::gguf::read_gguf_meta_cached(path);
    let architecture = gguf_meta
        .as_ref()
        .and_then(|meta| meta.architecture.as_deref());
    let hf_metadata = super::overrides::effective_hf_metadata(&filename)
        .or_else(|| infer_hf_metadata_from_model_path(path));
    let hf_profile_hints = hf_metadata
        .as_ref()
        .and_then(|metadata| metadata.repo_id.as_deref())
        .and_then(super::sidecars::cached_profile_hints);
    let explicit_vision_override = super::overrides::effective_override(&filename)
        .and_then(|override_entry| override_entry.supports_vision_override);
    let mut profile = super::overrides::detect_effective_profile_with_arch(&filename, architecture);
    // A cached vision_config can safely promote a filename-ambiguous model to
    // vision-capable. Never demote a GGUF/profile capability from sidecars.
    if hf_profile_hints
        .as_ref()
        .is_some_and(|hints| hints.supports_vision)
    {
        profile.supports_vision = true;
    }
    let mmproj_candidate = crate::engine::process::find_mmproj_for_model(path);
    // A safely matched local projector is direct capability evidence. This
    // also rescues derivative/renamed models whose repository omitted vision
    // tags or whose filename is not yet in the family heuristics.
    if mmproj_candidate.is_some() {
        profile.supports_vision = true;
    }
    // Repository and sidecar evidence are automatic hints. An explicit user
    // override remains the final authority when a model was deliberately
    // forced into vision or text-only mode.
    if let Some(value) = explicit_vision_override {
        profile.supports_vision = value;
    }
    let supports_mtp = super::gguf::has_mtp_tensors(path);
    let mtp_companion_candidate = find_mtp_companion_for_model(path);
    let template_candidate = hf_metadata.as_ref().and_then(|metadata| {
        let repo_id = metadata.repo_id.as_deref()?;
        let (path, source_repo, source) =
            super::sidecars::effective_template_cache(repo_id, metadata.template_path.as_deref())?;
        Some(CachedTemplateCandidate {
            path,
            source_repo,
            source,
        })
    });
    Some(ScannedModel {
        path: path.to_path_buf(),
        filename,
        size_bytes: metadata.len(),
        profile,
        hf_metadata,
        hf_profile_hints,
        gguf_meta,
        supports_mtp,
        mmproj_candidate,
        mtp_companion_candidate,
        template_candidate,
    })
}

/// Recover Hugging Face identity from the conventional LM Studio layout:
/// `.../models/<owner>/<repo>/<file>.gguf`.
///
/// This deliberately accepts only that exact shape. Arbitrary local folders
/// must not be presented as remote repositories merely because their parent
/// directories happen to resemble an owner and repository name.
fn infer_hf_metadata_from_model_path(path: &Path) -> Option<HfModelMetadata> {
    let filename = path.file_name()?.to_str()?.trim();
    let repo_dir = path.parent()?;
    let owner_dir = repo_dir.parent()?;
    let models_dir = owner_dir.parent()?;
    if !models_dir
        .file_name()?
        .to_str()?
        .eq_ignore_ascii_case("models")
    {
        return None;
    }

    let repo = repo_dir.file_name()?.to_str()?.trim();
    let owner = owner_dir.file_name()?.to_str()?.trim();
    if filename.is_empty()
        || repo.is_empty()
        || owner.is_empty()
        || repo.starts_with('.')
        || owner.starts_with('.')
    {
        return None;
    }

    Some(HfModelMetadata {
        repo_id: Some(format!("{owner}/{repo}")),
        file: Some(filename.to_string()),
        source_revision: None,
        file_oid: None,
        file_size: None,
        template_path: None,
        has_repo_template: false,
        supports_vision: None,
    })
}

/// Check if a GGUF file is an auxiliary file (not a standalone model).
/// Filters out multimodal projection files, tokenizers, etc.
fn is_auxiliary_file(filename: &str) -> bool {
    let lower = filename.to_lowercase();
    // llama.cpp opens the first shard and resolves its siblings from the same directory.
    let split_indices = lower
        .strip_suffix(".gguf")
        .and_then(|stem| stem.rsplit_once("-of-"))
        .and_then(|(name, total)| name.rsplit_once('-').map(|(_, index)| (index, total)));
    if split_indices.is_some_and(|(index, total)| {
        index != "00001"
            && [index, total]
                .iter()
                .all(|part| part.len() == 5 && part.bytes().all(|byte| byte.is_ascii_digit()))
    }) {
        return true;
    }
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
    // Dedicated retrieval models have incompatible pooling/classifier output
    // and must never be offered as conversational models. They remain
    // selectable through Settings > Knowledge & RAG.
    if lower.contains("embedding")
        || lower.contains("-embed-")
        || lower.starts_with("embed-")
        || lower.contains("embed-text")
        || lower.contains("reranker")
        || lower.contains("rerank")
    {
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
    crate::models::identity::is_qwen38_27b(filename)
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
    super::gguf::prune_gguf_cache(&paths);
    super::gguf::flush_gguf_cache();
    all.sort_by(|a, b| a.path.cmp(&b.path));
    all.dedup_by(|a, b| a.path == b.path);
    all
}

#[cfg(test)]
mod tests {
    use super::{
        find_mtp_companion_for_model, infer_hf_metadata_from_model_path, is_auxiliary_file,
        scan_directory,
    };
    use std::path::Path;

    #[test]
    fn infers_hugging_face_identity_from_lm_studio_model_layout() {
        let path = Path::new(
            r"C:\cache\lm-studio\models\unsloth\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf",
        );
        let metadata = infer_hf_metadata_from_model_path(path).expect("infer HF metadata");
        assert_eq!(
            metadata.repo_id.as_deref(),
            Some("unsloth/Qwen3.8-27B-GGUF")
        );
        assert_eq!(metadata.file.as_deref(), Some("Qwen3.8-27B-UD-Q4_K_M.gguf"));
    }

    #[test]
    fn leaves_arbitrary_local_model_paths_unlinked() {
        assert!(infer_hf_metadata_from_model_path(Path::new(r"C:\models\loose.gguf")).is_none());
    }

    #[test]
    fn treats_dot_mmproj_files_as_auxiliary() {
        assert!(is_auxiliary_file(
            "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved.mmproj-f16.gguf"
        ));
    }

    #[test]
    fn only_first_split_gguf_shard_is_a_model_choice() {
        assert!(!is_auxiliary_file("Qwen4-35B-00001-of-00002.gguf"));
        assert!(is_auxiliary_file("Qwen4-35B-00002-of-00002.gguf"));
        assert!(!is_auxiliary_file("Sample-2-of-3.gguf"));
    }

    #[test]
    fn keeps_regular_models_visible() {
        assert!(!is_auxiliary_file(
            "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved.Q4_K_S.gguf"
        ));
    }

    #[test]
    fn matching_mmproj_promotes_an_unknown_model_to_vision_capable() {
        let dir = std::env::temp_dir().join(format!(
            "inference-bridge-scanner-vision-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create model directory");
        let model = dir.join("Mystery-Model-7B-Q4_K_M.gguf");
        let projector = dir.join("mmproj-Mystery-Model-7B-F16.gguf");
        std::fs::write(&model, b"model").expect("write model placeholder");
        std::fs::write(&projector, b"projector").expect("write projector placeholder");

        let scanned = scan_directory(&dir);
        assert_eq!(scanned.len(), 1);
        assert!(scanned[0].profile.supports_vision);
        assert_eq!(scanned[0].mmproj_candidate.as_ref(), Some(&projector));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn hides_official_qwen38_mtp_companions_from_the_model_list() {
        assert!(is_auxiliary_file("mtp-Qwen3.8-27B-Q4_0.gguf"));
        assert!(is_auxiliary_file("draft-mtp-Qwen3.8-27B-Q8_0.gguf"));
    }

    #[test]
    fn hides_embedding_and_reranker_ggufs_from_the_chat_model_list() {
        assert!(is_auxiliary_file("Qwen3-Embedding-0.6B-Q8_0.gguf"));
        assert!(is_auxiliary_file("mxbai-embed-large-v1-f16.gguf"));
        assert!(is_auxiliary_file("Qwen3-Reranker-4B-Q4_K_M.gguf"));
        assert!(!is_auxiliary_file("Qwen3.8-27B-UD-Q4_K_M.gguf"));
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
