use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

use crate::normalize::tool_extract::ToolCall;

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct CheckEvidence {
    pub key: String,
    pub label: String,
    pub paths: Vec<PathBuf>,
    pub fingerprint: Option<String>,
    #[serde(default)]
    pub scope_unavailable: bool,
}

impl CheckEvidence {
    pub fn new(call: &ToolCall, paths: Vec<PathBuf>) -> Self {
        let mut identity = call.arguments.clone();
        if let Some(args) = identity.as_object_mut() {
            for field in ["verification", "verification_root", "check_id"] {
                args.remove(field);
            }
        }
        let source = if call.name == "mcp_call" {
            format!(
                "{} / {}",
                call.arguments["server"].as_str().unwrap_or("MCP"),
                call.arguments["tool"].as_str().unwrap_or("check")
            )
        } else {
            call.name.clone()
        };
        let declared = call.arguments["check_id"]
            .as_str()
            .map(str::trim)
            .filter(|id| !id.is_empty());
        let label = declared
            .map(|id| format!("{source} / {id}"))
            .unwrap_or_else(|| source.clone());
        let key = if let Some(id) = declared {
            // An explicit suite name allows a pre-edit baseline and a
            // post-edit verification to use different arguments.
            serde_json::json!([source, id, paths])
        } else {
            serde_json::json!([source, identity])
        };
        Self {
            key: format!("{:x}", Sha256::digest(key.to_string().as_bytes())),
            label,
            paths,
            fingerprint: None,
            scope_unavailable: false,
        }
    }

    pub fn current(&self) -> bool {
        !self.scope_unavailable
            && (self.paths.is_empty()
                || self.fingerprint.as_deref().is_some_and(|saved| {
                    workspace_fingerprint(&self.paths).as_deref() == Some(saved)
                }))
    }
}

/// Hash the inputs of a check without opening symlinks, credential files or
/// generated dependency and compiler caches. An incomplete scan cannot
/// establish a passing fingerprint.
pub(crate) fn workspace_fingerprint(paths: &[PathBuf]) -> Option<String> {
    let mut state = WorkspaceHash {
        digest: Sha256::new(),
        bytes_left: 128 * 1024 * 1024,
        entries_left: 16_384,
    };
    for path in paths {
        state.visit(path, 0).ok()?;
    }
    Some(format!("{:x}", state.digest.finalize()))
}

struct WorkspaceHash {
    digest: Sha256,
    bytes_left: u64,
    entries_left: usize,
}

impl WorkspaceHash {
    fn visit(&mut self, path: &Path, depth: u8) -> io::Result<()> {
        if self.entries_left == 0 || depth >= 64 {
            return Err(io::Error::other("Verification scope is too large"));
        }
        self.entries_left -= 1;
        let meta = fs::symlink_metadata(path)?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if meta.file_attributes() & 0x400 != 0 {
                return Ok(());
            }
        }
        if meta.file_type().is_symlink() || crate::desktop_tools::sensitive_path(path) {
            return Ok(());
        }
        let name = path.to_string_lossy();
        self.digest.update((name.len() as u64).to_le_bytes());
        self.digest.update(name.as_bytes());
        if meta.is_dir() {
            self.digest.update(b"directory");
            let mut children = fs::read_dir(path)?.collect::<io::Result<Vec<_>>>()?;
            children.sort_by_key(|entry| entry.file_name());
            for child in children {
                let name = child.file_name();
                if matches!(
                    name.to_str(),
                    Some(
                        ".git"
                            | "node_modules"
                            | "target"
                            | "__pycache__"
                            | ".venv"
                            | ".pytest_cache"
                    )
                ) {
                    continue;
                }
                self.visit(&child.path(), depth + 1)?;
            }
        } else if meta.is_file() {
            if meta.len() > self.bytes_left {
                return Err(io::Error::other("Verification scope is too large"));
            }
            self.digest.update(meta.len().to_le_bytes());
            let mut file = fs::File::open(path)?.take(meta.len() + 1);
            let mut buffer = [0; 16 * 1024];
            let mut read = 0;
            loop {
                let count = file.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                self.digest.update(&buffer[..count]);
                read += count as u64;
            }
            if read != meta.len() || fs::metadata(path)?.modified()? != meta.modified()? {
                return Err(io::Error::other(
                    "File changed while taking the verification snapshot",
                ));
            }
            self.bytes_left -= read;
        }
        Ok(())
    }
}
