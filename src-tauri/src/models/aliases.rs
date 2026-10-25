//! Stable model aliases shared by every public API surface.
//!
//! Alias resolution is deliberately exact.  A candidate is accepted only
//! when its complete filename matches (case-insensitively), and conflicting
//! Hugging Face provenance is rejected.  This prevents a similarly named
//! quant, sidecar, or fine-tune from silently satisfying another app's model
//! contract.

use super::scanner::ScannedModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AliasCandidate {
    pub filename: &'static str,
    pub hf_repo: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelAlias {
    pub alias: &'static str,
    pub lane: &'static str,
    pub candidates: &'static [AliasCandidate],
}

const QUALITY_CANDIDATES: &[AliasCandidate] = &[
    AliasCandidate {
        filename: "Qwen3.8-27B-UD-Q4_K_M.gguf",
        hf_repo: Some("unsloth/Qwen3.8-27B-GGUF"),
    },
    AliasCandidate {
        filename: "Qwen3.8-27B-Q4_K_M.gguf",
        hf_repo: Some("lmstudio-community/Qwen3.8-27B-GGUF"),
    },
];

const UNRESTRICTED_CANDIDATES: &[AliasCandidate] = &[AliasCandidate {
    filename: "RVN-Q4_K_M-multilingual-mtp.gguf",
    hf_repo: Some("0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF"),
}];

const FAST_CANDIDATES: &[AliasCandidate] = &[
    AliasCandidate {
        filename: "Qwen3.5-4B-Q4_K_M.gguf",
        hf_repo: None,
    },
    AliasCandidate {
        filename: "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
        hf_repo: Some("HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive"),
    },
];

pub const MODEL_ALIASES: &[ModelAlias] = &[
    ModelAlias {
        alias: "ib:auto",
        lane: "quality",
        candidates: QUALITY_CANDIDATES,
    },
    ModelAlias {
        alias: "ib:quality",
        lane: "quality",
        candidates: QUALITY_CANDIDATES,
    },
    ModelAlias {
        alias: "ib:agent",
        lane: "agent",
        candidates: QUALITY_CANDIDATES,
    },
    ModelAlias {
        alias: "ib:coder",
        lane: "coder",
        candidates: QUALITY_CANDIDATES,
    },
    ModelAlias {
        alias: "ib:unrestricted",
        lane: "unrestricted",
        candidates: UNRESTRICTED_CANDIDATES,
    },
    ModelAlias {
        alias: "ib:fast",
        lane: "fast",
        candidates: FAST_CANDIDATES,
    },
];

pub fn alias_spec(requested: &str) -> Option<&'static ModelAlias> {
    let requested = requested.trim();
    MODEL_ALIASES
        .iter()
        .find(|entry| entry.alias.eq_ignore_ascii_case(requested))
}

pub fn resolve_alias<'a>(models: &'a [ScannedModel], requested: &str) -> Option<&'a ScannedModel> {
    let alias = alias_spec(requested)?;
    alias
        .candidates
        .iter()
        .find_map(|candidate| resolve_candidate(models, candidate))
}

fn resolve_candidate<'a>(
    models: &'a [ScannedModel],
    candidate: &AliasCandidate,
) -> Option<&'a ScannedModel> {
    let mut matches = models
        .iter()
        .filter(|model| model.filename.eq_ignore_ascii_case(candidate.filename))
        .filter(|model| {
            let Some(expected_repo) = candidate.hf_repo else {
                return true;
            };
            model
                .hf_metadata
                .as_ref()
                .and_then(|metadata| metadata.repo_id.as_deref())
                .is_none_or(|actual_repo| actual_repo.eq_ignore_ascii_case(expected_repo))
        })
        .collect::<Vec<_>>();

    matches.sort_by(|left, right| {
        left.path
            .to_string_lossy()
            .to_ascii_lowercase()
            .cmp(&right.path.to_string_lossy().to_ascii_lowercase())
    });
    matches.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::{alias_spec, resolve_alias};
    use crate::models::{
        overrides::HfModelMetadata, profiles::ModelProfile, scanner::ScannedModel,
    };

    fn model(name: &str, repo: Option<&str>) -> ScannedModel {
        ScannedModel {
            path: std::path::PathBuf::from(name),
            filename: name.to_string(),
            size_bytes: 1,
            profile: ModelProfile::detect(name),
            hf_metadata: repo.map(|repo_id| HfModelMetadata {
                repo_id: Some(repo_id.to_string()),
                ..Default::default()
            }),
            hf_profile_hints: None,
            gguf_meta: None,
            supports_mtp: false,
            mmproj_candidate: None,
            mtp_companion_candidate: None,
            template_candidate: None,
        }
    }

    #[test]
    fn resolves_only_reviewed_exact_filenames() {
        let models = vec![
            model(
                "Qwen3.8-27B-UD-Q4_K_M.gguf",
                Some("unsloth/Qwen3.8-27B-GGUF"),
            ),
            model(
                "Qwen3.8-27B-UD-Q4_K_S.gguf",
                Some("unsloth/Qwen3.8-27B-GGUF"),
            ),
        ];
        assert_eq!(
            resolve_alias(&models, "IB:QUALITY").map(|model| model.filename.as_str()),
            Some("Qwen3.8-27B-UD-Q4_K_M.gguf")
        );
        assert!(resolve_alias(&models[1..], "ib:quality").is_none());
    }

    #[test]
    fn rejects_conflicting_provenance_for_an_exact_name() {
        let models = vec![model(
            "RVN-Q4_K_M-multilingual-mtp.gguf",
            Some("someone-else/lookalike"),
        )];
        assert!(resolve_alias(&models, "ib:unrestricted").is_none());
    }

    #[test]
    fn aliases_are_explicit_and_unknown_names_are_not_lanes() {
        assert_eq!(alias_spec("ib:fast").map(|spec| spec.lane), Some("fast"));
        assert!(alias_spec("Qwen3.8-27B-Q4_K_M.gguf").is_none());
        assert!(alias_spec("ib:whatever").is_none());
    }
}
