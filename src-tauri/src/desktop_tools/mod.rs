use crate::config::DesktopToolsConfig;
use crate::normalize::tool_extract::ToolCall;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Read;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use tauri::Emitter;
use tokio::sync::oneshot;

const MAX_DIRECTORY_ENTRIES: usize = 400;
const MAX_SEARCH_FILES: usize = 4_000;
const MAX_SEARCH_RESULTS: usize = 120;
const MAX_TOOL_OUTPUT_BYTES: usize = 256 * 1024;

struct PendingApproval {
    sender: oneshot::Sender<bool>,
    session_id: String,
    call_id: String,
}

pub struct PendingApprovalResponse {
    pending: PendingApproval,
}

impl PendingApprovalResponse {
    pub fn session_id(&self) -> &str {
        &self.pending.session_id
    }

    pub fn call_id(&self) -> &str {
        &self.pending.call_id
    }

    pub fn respond(self, approved: bool) -> Result<(), String> {
        self.pending
            .sender
            .send(approved)
            .map_err(|_| "The tool request already ended".to_string())
    }
}

static PENDING_APPROVALS: OnceLock<Mutex<HashMap<String, PendingApproval>>> = OnceLock::new();

fn pending_approvals() -> &'static Mutex<HashMap<String, PendingApproval>> {
    PENDING_APPROVALS.get_or_init(|| Mutex::new(HashMap::new()))
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolApprovalRequest {
    pub request_id: String,
    pub session_id: String,
    pub call_id: String,
    pub tool_name: String,
    pub arguments: Value,
    pub summary: String,
    pub preview: Option<String>,
    pub risk: String,
}

#[derive(Debug, Clone)]
pub struct ToolExecutionResult {
    pub model_content: String,
    pub stored_result: String,
    pub succeeded: bool,
}

impl ToolExecutionResult {
    pub(crate) fn completed(content: Value) -> Self {
        let model_content = serde_json::to_string(&content).unwrap_or_else(|_| content.to_string());
        let stored_result = json!({
            "status": "completed",
            "content": content,
        })
        .to_string();
        Self {
            model_content,
            stored_result,
            succeeded: true,
        }
    }

    pub(crate) fn failed(message: impl Into<String>) -> Self {
        let message = message.into();
        Self {
            model_content: json!({ "error": message }).to_string(),
            stored_result: json!({ "status": "failed", "error": message }).to_string(),
            succeeded: false,
        }
    }

    pub(crate) fn rejected(message: impl Into<String>) -> Self {
        let message = message.into();
        Self {
            model_content: json!({ "error": message }).to_string(),
            stored_result: json!({ "status": "rejected", "error": message }).to_string(),
            succeeded: false,
        }
    }
}

fn clean_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix("\\\\?\\UNC\\") {
            return PathBuf::from(format!("\\\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix("\\\\?\\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn canonical_path(path: &Path) -> Result<PathBuf, std::io::Error> {
    path.canonicalize().map(clean_windows_verbatim_prefix)
}

pub fn normalize_settings(mut settings: DesktopToolsConfig) -> Result<DesktopToolsConfig, String> {
    settings.mode = settings.mode.trim().to_ascii_lowercase();
    if !["off", "read_only", "developer", "custom"].contains(&settings.mode.as_str()) {
        return Err("Tool mode must be Off, Read-only, Developer, or Custom".to_string());
    }
    settings.max_file_bytes = settings.max_file_bytes.clamp(4_096, 8 * 1024 * 1024);
    settings.max_tool_calls = settings.max_tool_calls.clamp(1, 16);
    settings.timeout_seconds = settings.timeout_seconds.clamp(5, 300);

    let mut roots = Vec::new();
    for root in settings.allowed_roots {
        let text = root.to_string_lossy();
        if text.trim().is_empty() {
            continue;
        }
        let canonical = canonical_path(&root).map_err(|error| {
            format!(
                "Approved folder `{}` is unavailable: {error}",
                root.display()
            )
        })?;
        if !canonical.is_dir() {
            return Err(format!(
                "Approved path is not a folder: {}",
                canonical.display()
            ));
        }
        if !roots.contains(&canonical) {
            roots.push(canonical);
        }
    }
    settings.allowed_roots = roots;
    Ok(settings)
}

fn profile_flag(config: &DesktopToolsConfig, tool: &str) -> bool {
    if config.full_access_override {
        return matches!(
            tool,
            "read_file"
                | "list_directory"
                | "search_files"
                | "inspect_json"
                | "fetch_url"
                | "git_status"
                | "git_diff"
                | "write_file"
                | "run_command"
        );
    }
    let enabled_by_profile = match config.mode.as_str() {
        "off" => false,
        "read_only" => matches!(
            tool,
            "read_file"
                | "list_directory"
                | "search_files"
                | "inspect_json"
                | "git_status"
                | "git_diff"
        ),
        "developer" => matches!(
            tool,
            "read_file"
                | "list_directory"
                | "search_files"
                | "inspect_json"
                | "fetch_url"
                | "git_status"
                | "git_diff"
                | "write_file"
                | "run_command"
        ),
        "custom" => match tool {
            "read_file" => config.read_file,
            "list_directory" => config.list_directory,
            "search_files" => config.search_files,
            "inspect_json" => config.inspect_json,
            "fetch_url" => config.fetch_url,
            "git_status" | "git_diff" => config.git_tools,
            "write_file" => config.write_file,
            "run_command" => config.terminal,
            _ => false,
        },
        _ => false,
    };
    let needs_folder = matches!(
        tool,
        "read_file"
            | "list_directory"
            | "search_files"
            | "inspect_json"
            | "git_status"
            | "git_diff"
            | "write_file"
            | "run_command"
    );
    enabled_by_profile
        && (!needs_folder || config.allow_outside_roots || !config.allowed_roots.is_empty())
}

pub fn enabled_tool_names(config: &DesktopToolsConfig) -> Vec<&'static str> {
    [
        "read_file",
        "list_directory",
        "search_files",
        "inspect_json",
        "fetch_url",
        "git_status",
        "git_diff",
        "write_file",
        "run_command",
    ]
    .into_iter()
    .filter(|name| profile_flag(config, name))
    .collect()
}

pub fn tool_schemas(config: &DesktopToolsConfig) -> Vec<Value> {
    enabled_tool_names(config)
        .into_iter()
        .filter_map(|name| tool_schema(name, config))
        .collect()
}

fn function_schema(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "additionalProperties": false,
                "properties": properties,
                "required": required,
            }
        }
    })
}

fn approved_path_description(config: &DesktopToolsConfig, target: &str) -> String {
    if config.allowed_roots.is_empty() {
        return format!("Absolute {target} path.");
    }

    let roots = config
        .allowed_roots
        .iter()
        .map(|root| root.display().to_string())
        .collect::<Vec<_>>()
        .join("; ");
    let alias = if cfg!(windows) {
        "Use `/` or `.` for the primary approved folder, or provide an absolute/approved-folder-relative path."
    } else {
        "Use `.` for the primary approved folder, or provide an absolute/approved-folder-relative path."
    };
    format!("{target} path. {alias} Approved folders: {roots}")
}

fn tool_schema(name: &str, config: &DesktopToolsConfig) -> Option<Value> {
    Some(match name {
        "read_file" => function_schema(
            name,
            "Read a UTF-8 text file from an approved folder. Use this when the user supplies a local path or asks about a local file.",
            json!({
                "path": { "type": "string", "description": approved_path_description(config, "File") },
                "start_line": { "type": "integer", "minimum": 1 },
                "end_line": { "type": "integer", "minimum": 1 }
            }),
            &["path"],
        ),
        "list_directory" => function_schema(
            name,
            "List files and folders inside an approved directory.",
            json!({
                "path": { "type": "string", "description": approved_path_description(config, "Directory") },
                "recursive": { "type": "boolean", "description": "Recurse into child folders; defaults to false." }
            }),
            &["path"],
        ),
        "search_files" => function_schema(
            name,
            "Search filenames and UTF-8 file contents under an approved folder.",
            json!({
                "path": { "type": "string", "description": approved_path_description(config, "Directory") },
                "query": { "type": "string", "description": "Literal text to find." },
                "file_pattern": { "type": "string", "description": "Optional glob such as *.rs or *.json." }
            }),
            &["path", "query"],
        ),
        "inspect_json" => function_schema(
            name,
            "Parse and validate a JSON, Swagger, or OpenAPI file from an approved folder and report structural errors.",
            json!({ "path": { "type": "string", "description": approved_path_description(config, "JSON file") } }),
            &["path"],
        ),
        "fetch_url" => function_schema(
            name,
            "Fetch bounded public HTTP/HTTPS text under the active tool permission policy. Local/private hosts and redirects are blocked.",
            json!({ "url": { "type": "string", "description": "Public HTTP or HTTPS URL." } }),
            &["url"],
        ),
        "git_status" => function_schema(
            name,
            "Read Git branch and working-tree status in an approved folder.",
            json!({ "path": { "type": "string", "description": approved_path_description(config, "Repository or child") } }),
            &["path"],
        ),
        "git_diff" => function_schema(
            name,
            "Read the current unstaged Git diff in an approved folder without modifying the repository.",
            json!({ "path": { "type": "string", "description": approved_path_description(config, "Repository or child") } }),
            &["path"],
        ),
        "write_file" => function_schema(
            name,
            "Create or replace a UTF-8 text file under the active tool permission policy.",
            json!({
                "path": { "type": "string", "description": approved_path_description(config, "Destination") },
                "content": { "type": "string", "description": "Complete replacement content." }
            }),
            &["path", "content"],
        ),
        "run_command" => function_schema(
            name,
            "Run one terminal command under the active tool permission policy.",
            json!({
                "command": { "type": "string" },
                "cwd": { "type": "string", "description": "Absolute approved working directory." }
            }),
            &["command", "cwd"],
        ),
        _ => return None,
    })
}

pub fn tool_instruction(config: &DesktopToolsConfig) -> Option<String> {
    let schemas = tool_schemas(config);
    if schemas.is_empty() {
        return None;
    }
    Some(format!(
        "InferenceBridge has connected local tools. Use them instead of claiming local files are inaccessible. Only call tools needed for the user's request. Tool calls are serial. Output a tool call as <tool_call>{{\"name\":\"tool_name\",\"arguments\":{{...}}}}</tool_call>, then wait for the tool result. Available tool definitions: {}",
        serde_json::to_string(&schemas).unwrap_or_default()
    ))
}

pub fn take_approval(request_id: &str) -> Result<PendingApprovalResponse, String> {
    let pending = pending_approvals()
        .lock()
        .map_err(|error| error.to_string())?
        .remove(request_id)
        .ok_or_else(|| "This tool approval is no longer pending".to_string())?;
    Ok(PendingApprovalResponse { pending })
}

pub fn tool_requires_approval(config: &DesktopToolsConfig, name: &str) -> bool {
    !config.full_access_override && matches!(name, "fetch_url" | "write_file" | "run_command")
}

async fn request_approval(
    app: &tauri::AppHandle,
    config: &DesktopToolsConfig,
    session_id: &str,
    call: &ToolCall,
    summary: String,
    preview: Option<String>,
    risk: &str,
) -> Result<bool, String> {
    let request_id = uuid::Uuid::new_v4().to_string();
    let (sender, receiver) = oneshot::channel();
    pending_approvals()
        .lock()
        .map_err(|error| error.to_string())?
        .insert(
            request_id.clone(),
            PendingApproval {
                sender,
                session_id: session_id.to_string(),
                call_id: call.id.clone(),
            },
        );
    app.emit(
        "tool-approval-requested",
        ToolApprovalRequest {
            request_id: request_id.clone(),
            session_id: session_id.to_string(),
            call_id: call.id.clone(),
            tool_name: call.name.clone(),
            arguments: call.arguments.clone(),
            summary,
            preview,
            risk: risk.to_string(),
        },
    )
    .map_err(|error| error.to_string())?;

    match tokio::time::timeout(Duration::from_secs(config.timeout_seconds), receiver).await {
        Ok(Ok(approved)) => Ok(approved),
        Ok(Err(_)) => Err("Tool approval was cancelled".to_string()),
        Err(_) => {
            if let Ok(mut pending) = pending_approvals().lock() {
                pending.remove(&request_id);
            }
            Err(format!(
                "Tool approval timed out after {} seconds",
                config.timeout_seconds
            ))
        }
    }
}

pub async fn execute_tool(
    app: &tauri::AppHandle,
    config: &DesktopToolsConfig,
    session_id: &str,
    call: &ToolCall,
) -> ToolExecutionResult {
    if !profile_flag(config, &call.name) {
        return ToolExecutionResult::rejected(format!(
            "The `{}` tool is not enabled in the current chat tool profile",
            call.name
        ));
    }

    let result = match call.name.as_str() {
        "read_file" => read_file(config, &call.arguments),
        "list_directory" => list_directory(config, &call.arguments),
        "search_files" => search_files(config, &call.arguments),
        "inspect_json" => inspect_json(config, &call.arguments),
        "git_status" => git_command(config, &call.arguments, false).await,
        "git_diff" => git_command(config, &call.arguments, true).await,
        "fetch_url" => fetch_url(app, config, session_id, call).await,
        "write_file" => write_file(app, config, session_id, call).await,
        "run_command" => run_command(app, config, session_id, call).await,
        _ => Err(format!("Unknown desktop tool: {}", call.name)),
    };

    match result {
        Ok(value) => ToolExecutionResult::completed(value),
        Err(error) if error.starts_with("User denied") => ToolExecutionResult::rejected(error),
        Err(error) => ToolExecutionResult::failed(error),
    }
}

fn string_arg<'a>(arguments: &'a Value, key: &str) -> Result<&'a str, String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("Missing non-empty `{key}` argument"))
}

fn sensitive_path(path: &Path) -> bool {
    path.components().any(|component| {
        let name = component.as_os_str().to_string_lossy().to_ascii_lowercase();
        name == ".ssh"
            || name == ".aws"
            || name == ".azure"
            || name == ".gnupg"
            || name == ".kube"
            || name == "credentials"
            || name == "credentials.json"
            || name == "id_rsa"
            || name == "id_ed25519"
            || name == "secrets.json"
            || name == "secrets.toml"
            || name == ".npmrc"
            || name == ".pypirc"
            || name == ".netrc"
            || name == ".git-credentials"
            || name == ".env"
            || name.starts_with(".env.")
    })
}

fn permitted(config: &DesktopToolsConfig, canonical: &Path) -> bool {
    config.full_access_override
        || config.allow_outside_roots
        || config.allowed_roots.iter().any(|root| {
            canonical_path(root)
                .map(|root| canonical.starts_with(root))
                .unwrap_or(false)
        })
}

fn resolve_input_path(config: &DesktopToolsConfig, input: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(input);
    if path.is_absolute() {
        return Ok(path);
    }

    let Some(primary_root) = config.allowed_roots.first() else {
        return Err(
            "Tool paths must be absolute when no approved folder is configured".to_string(),
        );
    };
    let trimmed = input.trim();
    let relative = if matches!(trimmed, "." | "./" | ".\\" | "/" | "\\") {
        ""
    } else {
        trimmed
            .strip_prefix("./")
            .or_else(|| trimmed.strip_prefix(".\\"))
            .unwrap_or(trimmed)
            .trim_start_matches(['/', '\\'])
    };
    if relative.is_empty() {
        Ok(primary_root.clone())
    } else {
        Ok(primary_root.join(relative))
    }
}

fn resolve_existing(config: &DesktopToolsConfig, input: &str) -> Result<PathBuf, String> {
    if config.allowed_roots.is_empty()
        && !config.allow_outside_roots
        && !config.full_access_override
    {
        return Err(
            "No folders are approved. Open Tools and add an allowed folder first.".to_string(),
        );
    }
    let path = resolve_input_path(config, input)?;
    let canonical = canonical_path(&path)
        .map_err(|error| format!("Cannot open `{}`: {error}", path.display()))?;
    if sensitive_path(&canonical) {
        return Err("Sensitive credential and environment files are blocked".to_string());
    }
    if !permitted(config, &canonical) {
        return Err(format!(
            "Path is outside the approved folders: {}",
            canonical.display()
        ));
    }
    Ok(canonical)
}

fn resolve_writable(config: &DesktopToolsConfig, input: &str) -> Result<PathBuf, String> {
    let path = resolve_input_path(config, input)?;
    let canonical = if path.exists() {
        canonical_path(&path)
            .map_err(|error| format!("Cannot open `{}`: {error}", path.display()))?
    } else {
        let parent = canonical_path(
            path.parent()
                .ok_or_else(|| "Destination has no parent folder".to_string())?,
        )
        .map_err(|error| format!("Destination folder is unavailable: {error}"))?;
        parent.join(
            path.file_name()
                .ok_or_else(|| "Destination has no file name".to_string())?,
        )
    };
    if sensitive_path(&canonical) {
        return Err("Sensitive credential and environment files are blocked".to_string());
    }
    if config.allowed_roots.is_empty()
        && !config.allow_outside_roots
        && !config.full_access_override
    {
        return Err(
            "No folders are approved. Open Tools and add an allowed folder first.".to_string(),
        );
    }
    if !permitted(config, &canonical) {
        return Err(format!(
            "Path is outside the approved folders: {}",
            canonical.display()
        ));
    }
    Ok(canonical)
}

fn read_text(config: &DesktopToolsConfig, path: &Path) -> Result<String, String> {
    let metadata = std::fs::metadata(path).map_err(|error| error.to_string())?;
    if !metadata.is_file() {
        return Err(format!("Not a file: {}", path.display()));
    }
    if metadata.len() > config.max_file_bytes {
        return Err(format!(
            "File is too large ({} bytes; limit is {} bytes)",
            metadata.len(),
            config.max_file_bytes
        ));
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    std::fs::File::open(path)
        .and_then(|mut file| file.read_to_end(&mut bytes))
        .map_err(|error| error.to_string())?;
    if bytes.contains(&0) {
        return Err("Binary files are not supported by local text tools".to_string());
    }
    String::from_utf8(bytes).map_err(|_| "File is not valid UTF-8 text".to_string())
}

fn read_file(config: &DesktopToolsConfig, arguments: &Value) -> Result<Value, String> {
    let path = resolve_existing(config, string_arg(arguments, "path")?)?;
    let text = read_text(config, &path)?;
    let lines = text.lines().collect::<Vec<_>>();
    let start = arguments
        .get("start_line")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    let requested_end = arguments
        .get("end_line")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| (start + 399) as u64) as usize;
    let end = requested_end.min(lines.len()).min(start + 399);
    let content = if start <= lines.len() && end >= start {
        lines[start - 1..end].join("\n")
    } else {
        String::new()
    };
    Ok(json!({
        "path": path,
        "start_line": start,
        "end_line": end,
        "total_lines": lines.len(),
        "content": content,
        "truncated": end < lines.len(),
    }))
}

fn walk_directory(path: &Path, recursive: bool, output: &mut Vec<Value>) -> Result<(), String> {
    if output.len() >= MAX_DIRECTORY_ENTRIES {
        return Ok(());
    }
    let mut entries = std::fs::read_dir(path)
        .map_err(|error| error.to_string())?
        .filter_map(Result::ok)
        .collect::<Vec<_>>();
    entries.sort_by_key(|entry| entry.file_name().to_string_lossy().to_ascii_lowercase());
    for entry in entries {
        if output.len() >= MAX_DIRECTORY_ENTRIES {
            break;
        }
        let entry_path = entry.path();
        if sensitive_path(&entry_path) {
            continue;
        }
        let file_type = entry.file_type().map_err(|error| error.to_string())?;
        if file_type.is_symlink() {
            continue;
        }
        let metadata = entry.metadata().map_err(|error| error.to_string())?;
        output.push(json!({
            "path": entry_path,
            "name": entry.file_name(),
            "type": if metadata.is_dir() { "directory" } else { "file" },
            "size_bytes": if metadata.is_file() { Some(metadata.len()) } else { None },
        }));
        if recursive && metadata.is_dir() {
            walk_directory(&entry.path(), true, output)?;
        }
    }
    Ok(())
}

fn list_directory(config: &DesktopToolsConfig, arguments: &Value) -> Result<Value, String> {
    let path = resolve_existing(config, string_arg(arguments, "path")?)?;
    if !path.is_dir() {
        return Err(format!("Not a directory: {}", path.display()));
    }
    let recursive = arguments
        .get("recursive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut entries = Vec::new();
    walk_directory(&path, recursive, &mut entries)?;
    Ok(json!({
        "path": path,
        "entries": entries,
        "truncated": entries.len() >= MAX_DIRECTORY_ENTRIES,
    }))
}

fn search_files(config: &DesktopToolsConfig, arguments: &Value) -> Result<Value, String> {
    let root = resolve_existing(config, string_arg(arguments, "path")?)?;
    if !root.is_dir() {
        return Err(format!("Not a directory: {}", root.display()));
    }
    let query = string_arg(arguments, "query")?;
    if query.chars().count() > 200 {
        return Err("Search query is too long".to_string());
    }
    let query_lower = query.to_lowercase();
    let pattern = arguments
        .get("file_pattern")
        .and_then(Value::as_str)
        .map(glob::Pattern::new)
        .transpose()
        .map_err(|error| format!("Invalid file pattern: {error}"))?;
    let mut pending = vec![root.clone()];
    let mut visited = 0usize;
    let mut results = Vec::new();
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory)
            .map_err(|error| error.to_string())?
            .filter_map(Result::ok)
        {
            if visited >= MAX_SEARCH_FILES || results.len() >= MAX_SEARCH_RESULTS {
                break;
            }
            let path = entry.path();
            if sensitive_path(&path) {
                continue;
            }
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() {
                continue;
            }
            let metadata = match entry.metadata() {
                Ok(metadata) => metadata,
                Err(_) => continue,
            };
            if metadata.is_dir() {
                pending.push(path);
                continue;
            }
            visited += 1;
            let file_name = entry.file_name().to_string_lossy().to_string();
            if pattern
                .as_ref()
                .is_some_and(|pattern| !pattern.matches(&file_name))
            {
                continue;
            }
            if file_name.to_lowercase().contains(&query_lower) {
                results.push(json!({ "path": path, "kind": "filename" }));
                continue;
            }
            if metadata.len() > config.max_file_bytes {
                continue;
            }
            let Ok(text) = read_text(config, &path) else {
                continue;
            };
            for (index, line) in text.lines().enumerate() {
                if line.to_lowercase().contains(&query_lower) {
                    results.push(json!({
                        "path": path,
                        "kind": "content",
                        "line": index + 1,
                        "preview": line.chars().take(300).collect::<String>(),
                    }));
                    if results.len() >= MAX_SEARCH_RESULTS {
                        break;
                    }
                }
            }
        }
        if visited >= MAX_SEARCH_FILES || results.len() >= MAX_SEARCH_RESULTS {
            break;
        }
    }
    Ok(json!({
        "path": root,
        "query": query,
        "results": results,
        "files_scanned": visited,
        "truncated": visited >= MAX_SEARCH_FILES || results.len() >= MAX_SEARCH_RESULTS,
    }))
}

fn inspect_json(config: &DesktopToolsConfig, arguments: &Value) -> Result<Value, String> {
    let path = resolve_existing(config, string_arg(arguments, "path")?)?;
    let text = read_text(config, &path)?;
    let value: Value = serde_json::from_str(&text).map_err(|error| {
        format!(
            "Invalid JSON at line {}, column {}: {}",
            error.line(),
            error.column(),
            error
        )
    })?;
    let mut findings = Vec::new();
    let kind = if value.get("openapi").is_some() {
        "OpenAPI"
    } else if value.get("swagger").is_some() {
        "Swagger"
    } else {
        "JSON"
    };
    if kind != "JSON" {
        if !value.get("info").is_some_and(Value::is_object) {
            findings.push("Missing top-level `info` object");
        }
        if !value.get("paths").is_some_and(Value::is_object) {
            findings.push("Missing top-level `paths` object");
        }
    }
    let top_level_keys = value
        .as_object()
        .map(|object| object.keys().cloned().collect::<Vec<_>>())
        .unwrap_or_default();
    let path_count = value
        .get("paths")
        .and_then(Value::as_object)
        .map_or(0, serde_json::Map::len);
    Ok(json!({
        "path": path,
        "valid_json": true,
        "document_type": kind,
        "version": value.get("openapi").or_else(|| value.get("swagger")),
        "title": value.pointer("/info/title"),
        "top_level_keys": top_level_keys,
        "path_count": path_count,
        "findings": findings,
    }))
}

async fn git_command(
    config: &DesktopToolsConfig,
    arguments: &Value,
    diff: bool,
) -> Result<Value, String> {
    let path = resolve_existing(config, string_arg(arguments, "path")?)?;
    let cwd = if path.is_dir() {
        path
    } else {
        path.parent()
            .ok_or_else(|| "Path has no parent directory".to_string())?
            .to_path_buf()
    };
    let mut command = tokio::process::Command::new("git");
    command.arg("-C").arg(&cwd);
    if diff {
        command.args(["diff", "--no-ext-diff", "--"]);
    } else {
        command.args(["status", "--short", "--branch"]);
    }
    let output = run_bounded_process(command, config.timeout_seconds).await?;
    Ok(json!({
        "path": cwd,
        "command": if diff { "git diff" } else { "git status" },
        "output": output,
    }))
}

fn blocked_network_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => {
            ip.is_private()
                || ip.is_loopback()
                || ip.is_link_local()
                || ip.is_broadcast()
                || ip.is_documentation()
                || ip.is_multicast()
                || ip.is_unspecified()
        }
        IpAddr::V6(ip) => {
            ip.is_loopback()
                || ip.is_unspecified()
                || ip.is_unique_local()
                || ip.is_unicast_link_local()
                || ip.is_multicast()
        }
    }
}

fn public_url(input: &str) -> Result<reqwest::Url, String> {
    let url = reqwest::Url::parse(input).map_err(|error| format!("Invalid URL: {error}"))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err("Only HTTP and HTTPS URLs are supported".to_string());
    }
    let host = url
        .host_str()
        .ok_or_else(|| "URL has no host".to_string())?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host == "localhost" || host.ends_with(".localhost") || host.ends_with(".local") {
        return Err("Local and private network URLs are blocked".to_string());
    }
    if host.parse::<IpAddr>().is_ok_and(blocked_network_address) {
        return Err("Local and private network URLs are blocked".to_string());
    }
    Ok(url)
}

async fn pinned_public_addresses(url: &reqwest::Url) -> Result<Vec<std::net::SocketAddr>, String> {
    let host = url
        .host_str()
        .ok_or_else(|| "URL has no host".to_string())?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| "URL has no usable port".to_string())?;
    let mut addresses = tokio::net::lookup_host((host, port))
        .await
        .map_err(|error| format!("Could not resolve URL host: {error}"))?
        .collect::<Vec<_>>();
    addresses.sort_unstable();
    addresses.dedup();
    if addresses.is_empty() {
        return Err("URL host resolved to no addresses".to_string());
    }
    if addresses
        .iter()
        .any(|address| blocked_network_address(address.ip()))
    {
        return Err("URL host resolves to a local or private network address".to_string());
    }
    Ok(addresses)
}

async fn fetch_url(
    app: &tauri::AppHandle,
    config: &DesktopToolsConfig,
    session_id: &str,
    call: &ToolCall,
) -> Result<Value, String> {
    let url = public_url(string_arg(&call.arguments, "url")?)?;
    let approved = if config.full_access_override {
        true
    } else {
        request_approval(
            app,
            config,
            session_id,
            call,
            format!("Fetch public content from {}", url),
            None,
            "network",
        )
        .await?
    };
    if !approved {
        return Err("User denied the network request".to_string());
    }
    let addresses = pinned_public_addresses(&url).await?;
    let host = url
        .host_str()
        .ok_or_else(|| "URL has no host".to_string())?
        .to_string();
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(config.timeout_seconds))
        .resolve_to_addrs(&host, &addresses)
        .build()
        .map_err(|error| error.to_string())?;
    let response = client
        .get(url.clone())
        .header(reqwest::header::USER_AGENT, "InferenceBridge/0.1")
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if response.status().is_redirection() {
        return Err("URL redirects are blocked; approve the final URL directly".to_string());
    }
    if !response.status().is_success() {
        return Err(format!("URL returned HTTP {}", response.status()));
    }
    if response
        .content_length()
        .is_some_and(|length| length > MAX_TOOL_OUTPUT_BYTES as u64)
    {
        return Err("Response is larger than the safe fetch limit".to_string());
    }
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();
    if !content_type.is_empty()
        && !content_type.starts_with("text/")
        && !content_type.contains("json")
        && !content_type.contains("xml")
    {
        return Err(format!("Unsupported response content type: {content_type}"));
    }
    let bytes = response.bytes().await.map_err(|error| error.to_string())?;
    if bytes.len() > MAX_TOOL_OUTPUT_BYTES {
        return Err("Response is larger than the safe fetch limit".to_string());
    }
    let text = String::from_utf8(bytes.to_vec())
        .map_err(|_| "Fetched response is not valid UTF-8 text".to_string())?;
    Ok(json!({ "url": url, "content_type": content_type, "content": text }))
}

fn write_preview(path: &Path, previous: &str, next: &str) -> String {
    let old = previous.lines().take(80).collect::<Vec<_>>().join("\n");
    let new = next.lines().take(80).collect::<Vec<_>>().join("\n");
    format!(
        "--- {} (current)\n+++ {} (proposed)\n@@ replacement preview @@\n-{}\n+{}{}",
        path.display(),
        path.display(),
        old.replace('\n', "\n-"),
        new.replace('\n', "\n+"),
        if previous.lines().count() > 80 || next.lines().count() > 80 {
            "\n… preview truncated"
        } else {
            ""
        }
    )
}

async fn write_file(
    app: &tauri::AppHandle,
    config: &DesktopToolsConfig,
    session_id: &str,
    call: &ToolCall,
) -> Result<Value, String> {
    let path = resolve_writable(config, string_arg(&call.arguments, "path")?)?;
    let content = string_arg(&call.arguments, "content")?;
    if content.len() as u64 > config.max_file_bytes {
        return Err("Proposed file is larger than the configured file limit".to_string());
    }
    let previous = if path.exists() {
        read_text(config, &path)?
    } else {
        String::new()
    };
    let preview = write_preview(&path, &previous, content);
    let approved = if config.full_access_override {
        true
    } else {
        request_approval(
            app,
            config,
            session_id,
            call,
            format!(
                "{} {}",
                if path.exists() { "Replace" } else { "Create" },
                path.display()
            ),
            Some(preview),
            "write",
        )
        .await?
    };
    if !approved {
        return Err("User denied the file write".to_string());
    }
    std::fs::write(&path, content.as_bytes()).map_err(|error| error.to_string())?;
    Ok(json!({
        "path": path,
        "bytes_written": content.len(),
        "created": previous.is_empty(),
    }))
}

async fn run_command(
    app: &tauri::AppHandle,
    config: &DesktopToolsConfig,
    session_id: &str,
    call: &ToolCall,
) -> Result<Value, String> {
    let command_text = string_arg(&call.arguments, "command")?;
    if command_text.chars().count() > 4_000 {
        return Err("Terminal command is too long".to_string());
    }
    let cwd = resolve_existing(config, string_arg(&call.arguments, "cwd")?)?;
    if !cwd.is_dir() {
        return Err("Terminal working path must be a directory".to_string());
    }
    let approved = if config.full_access_override {
        true
    } else {
        request_approval(
            app,
            config,
            session_id,
            call,
            format!("Run a terminal command in {}", cwd.display()),
            Some(command_text.to_string()),
            "terminal",
        )
        .await?
    };
    if !approved {
        return Err("User denied the terminal command".to_string());
    }

    #[cfg(windows)]
    let mut command = {
        let mut command = tokio::process::Command::new("powershell.exe");
        command.args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            command_text,
        ]);
        command
    };
    #[cfg(not(windows))]
    let mut command = {
        let mut command = tokio::process::Command::new("sh");
        command.args(["-lc", command_text]);
        command
    };
    command.current_dir(&cwd);
    let output = run_bounded_process(command, config.timeout_seconds).await?;
    Ok(json!({ "cwd": cwd, "output": output }))
}

async fn run_bounded_process(
    mut command: tokio::process::Command,
    timeout_seconds: u64,
) -> Result<String, String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.as_std_mut().creation_flags(0x08000000);
    }
    command.kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(timeout_seconds), command.output())
        .await
        .map_err(|_| format!("Command timed out after {timeout_seconds} seconds"))?
        .map_err(|error| error.to_string())?;
    let mut text = String::from_utf8_lossy(&output.stdout).to_string();
    if !output.stderr.is_empty() {
        if !text.is_empty() {
            text.push_str("\n[stderr]\n");
        }
        text.push_str(&String::from_utf8_lossy(&output.stderr));
    }
    if text.len() > MAX_TOOL_OUTPUT_BYTES {
        text.truncate(MAX_TOOL_OUTPUT_BYTES);
        text.push_str("\n… output truncated");
    }
    if !output.status.success() {
        return Err(format!("Command exited with {}\n{}", output.status, text));
    }
    Ok(text)
}

pub fn tool_call_from_openai(value: &Value, fallback_index: usize) -> Option<ToolCall> {
    let function = value.get("function").unwrap_or(value);
    let name = function
        .get("name")
        .or_else(|| value.get("name"))?
        .as_str()?
        .trim();
    if name.is_empty() {
        return None;
    }
    let arguments_value = function
        .get("arguments")
        .or_else(|| value.get("arguments"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let arguments = match arguments_value {
        Value::String(text) => serde_json::from_str(&text).unwrap_or_else(|_| json!({})),
        value => value,
    };
    Some(ToolCall {
        id: value
            .get("id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("call_desktop_{fallback_index}")),
        name: name.to_string(),
        arguments,
        raw_text: Some(value.to_string()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_expose_only_the_expected_risk_level() {
        let mut config = DesktopToolsConfig::default();
        assert!(enabled_tool_names(&config).is_empty());
        config.allow_outside_roots = true;
        config.mode = "read_only".to_string();
        let names = enabled_tool_names(&config);
        assert!(names.contains(&"read_file"));
        assert!(names.contains(&"git_diff"));
        assert!(!names.contains(&"write_file"));
        assert!(!names.contains(&"run_command"));
        config.mode = "developer".to_string();
        assert!(enabled_tool_names(&config).contains(&"run_command"));
    }

    #[test]
    fn full_access_override_exposes_all_tools_without_folders_or_approvals() {
        let mut config = DesktopToolsConfig::default();
        config.full_access_override = true;
        assert_eq!(enabled_tool_names(&config).len(), 9);
        assert!(enabled_tool_names(&config).contains(&"run_command"));
        assert!(!tool_requires_approval(&config, "run_command"));
        assert!(!tool_requires_approval(&config, "write_file"));
    }

    #[test]
    fn relative_tool_paths_resolve_inside_the_primary_approved_folder() {
        let root = canonical_path(&std::env::current_dir().expect("current directory"))
            .expect("canonical current directory");
        let mut config = DesktopToolsConfig::default();
        config.allowed_roots = vec![root.clone()];

        assert_eq!(resolve_existing(&config, ".").expect("dot alias"), root);
        let error = resolve_existing(&config, "..").expect_err("parent escape must be blocked");
        assert!(error.contains("outside the approved folders"));
    }

    #[cfg(windows)]
    #[test]
    fn slash_alias_resolves_to_the_primary_windows_approved_folder() {
        let root = canonical_path(&std::env::current_dir().expect("current directory"))
            .expect("canonical current directory");
        let mut config = DesktopToolsConfig::default();
        config.mode = "read_only".to_string();
        config.allowed_roots = vec![root.clone()];

        assert_eq!(resolve_existing(&config, "/").expect("slash alias"), root);
        let schemas = tool_schemas(&config);
        let list_directory = schemas
            .iter()
            .find(|schema| schema["function"]["name"] == "list_directory")
            .expect("list_directory schema");
        let description = list_directory["function"]["parameters"]["properties"]["path"]
            ["description"]
            .as_str()
            .expect("path description");
        assert!(description.contains("Use `/`"));
        assert!(description.contains(&root.display().to_string()));
    }

    #[cfg(windows)]
    #[test]
    fn hides_windows_verbatim_prefixes() {
        assert_eq!(
            clean_windows_verbatim_prefix(PathBuf::from(r"\\?\C:\work\project")),
            PathBuf::from(r"C:\work\project")
        );
        assert_eq!(
            clean_windows_verbatim_prefix(PathBuf::from(r"\\?\UNC\server\share")),
            PathBuf::from(r"\\server\share")
        );
    }

    #[test]
    fn sensitive_files_are_blocked_even_with_outside_access() {
        assert!(sensitive_path(Path::new("C:\\work\\.env")));
        assert!(sensitive_path(Path::new("C:\\Users\\me\\.ssh\\id_rsa")));
        assert!(!sensitive_path(Path::new("C:\\work\\swagger.json")));
    }

    #[test]
    fn parses_openai_tool_arguments() {
        let call = tool_call_from_openai(
            &json!({
                "id": "call_1",
                "function": { "name": "read_file", "arguments": "{\"path\":\"C:/work/a.txt\"}" }
            }),
            0,
        )
        .expect("tool call");
        assert_eq!(call.name, "read_file");
        assert_eq!(call.arguments["path"], "C:/work/a.txt");
    }

    #[test]
    fn blocks_private_network_targets() {
        assert!(blocked_network_address("127.0.0.1".parse().unwrap()));
        assert!(blocked_network_address("10.1.2.3".parse().unwrap()));
        assert!(blocked_network_address("::1".parse().unwrap()));
        assert!(!blocked_network_address("1.1.1.1".parse().unwrap()));
    }
}
