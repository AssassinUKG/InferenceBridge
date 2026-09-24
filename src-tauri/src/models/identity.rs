//! Canonical model-name identity helpers shared across scan, load, and launch.

/// Normalize punctuation and casing so equivalent release spellings such as
/// `Qwen3.8`, `Qwen3_8`, and `Qwen3-8` make the same runtime decisions.
pub fn normalized_model_identity(value: &str) -> String {
    value
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Return true for a Qwen3.8 model identity.
///
/// The current RVN unrestricted conversion uses compact `RVN-Q4_*` filenames
/// that omit the upstream family name. `rvnq` is kept as the narrow published
/// artifact prefix; arbitrary files beginning with `rvn` are not classified as
/// Qwen3.8.
pub fn is_qwen38(value: &str) -> bool {
    let normalized = normalized_model_identity(value);
    normalized.contains("qwen38") || normalized.starts_with("rvnq")
}

/// Exact family/scale predicate used for external Qwen3.8 MTP companions.
pub fn is_qwen38_27b(value: &str) -> bool {
    normalized_model_identity(value).contains("qwen3827b")
}

#[cfg(test)]
mod tests {
    use super::{is_qwen38, is_qwen38_27b};

    #[test]
    fn recognizes_all_supported_qwen38_spellings() {
        for name in [
            "Qwen3.8-27B-Q4_K_M.gguf",
            "Qwen3_8-27B-Q4_K_M.gguf",
            "Qwen3-8-27B-Q4_K_M.gguf",
        ] {
            assert!(is_qwen38(name), "{name}");
            assert!(is_qwen38_27b(name), "{name}");
        }
    }

    #[test]
    fn keeps_older_qwen_generations_out_of_qwen38_defaults() {
        assert!(!is_qwen38("Qwen3.6-27B-Q4_K_M.gguf"));
        assert!(!is_qwen38("Qwen3.7-27B-Q4_K_M.gguf"));
        assert!(is_qwen38("RVN-Q4_K_M-multilingual-mtp.gguf"));
    }
}
