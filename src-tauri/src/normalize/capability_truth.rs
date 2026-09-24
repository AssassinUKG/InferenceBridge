use std::collections::HashSet;

use serde::Serialize;

use super::tool_extract::ToolCall;

/// Capabilities that the current request can actually execute.
///
/// Desktop chat does not execute tools. API requests may expose an explicit set
/// of tools supplied by the caller; only those names are considered available.
#[derive(Debug, Clone, Default)]
pub struct RuntimeCapabilities {
    available_tools: HashSet<String>,
    image_generation: bool,
}

impl RuntimeCapabilities {
    pub fn desktop_chat() -> Self {
        Self::default()
    }

    pub fn desktop_chat_with_image_generation(enabled: bool) -> Self {
        if !enabled {
            return Self::desktop_chat();
        }
        Self {
            available_tools: HashSet::from([normalize_tool_name(
                crate::image_generation::IMAGE_GENERATION_TOOL_NAME,
            )]),
            image_generation: true,
        }
    }

    pub fn from_requested_tools(tools: Option<&[serde_json::Value]>) -> Self {
        let available_tools = tools
            .into_iter()
            .flatten()
            .filter_map(requested_tool_name)
            .map(normalize_tool_name)
            .collect::<HashSet<_>>();
        let image_generation = available_tools
            .iter()
            .any(|name| is_image_generation_tool(name));
        Self {
            available_tools,
            image_generation,
        }
    }

    fn supports_tool(&self, name: &str) -> bool {
        self.available_tools.contains(&normalize_tool_name(name))
            || (self.image_generation && is_image_generation_tool(name))
    }
}

/// Short-circuit requests for capabilities the desktop runtime cannot provide.
/// This avoids spending prompt tokens asking a language model about an app-level
/// fact that the runtime already knows with certainty.
pub fn unavailable_request_response(
    input: &str,
    capabilities: &RuntimeCapabilities,
) -> Option<String> {
    if !capabilities.image_generation && looks_like_image_generation_request(input) {
        return Some(
            "Image generation is not connected to this InferenceBridge runtime, so I can’t create or return an image here. No image was created. You can still ask for help writing an image prompt, or analyse an attached image when the loaded model supports vision."
                .to_string(),
        );
    }
    None
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MissingCapability {
    ImageGeneration,
    ToolExecution,
}

#[derive(Debug, Clone)]
pub struct RejectedToolCall {
    pub call: ToolCall,
    pub capability: MissingCapability,
    pub message: String,
}

impl RejectedToolCall {
    pub fn result_json(&self) -> String {
        serde_json::json!({
            "status": "rejected",
            "code": "capability_unavailable",
            "capability": self.capability,
            "tool": self.call.name,
            "message": self.message,
        })
        .to_string()
    }
}

#[derive(Debug, Clone)]
pub struct CapabilityEnforcement {
    pub accepted: Vec<ToolCall>,
    pub rejected: Vec<RejectedToolCall>,
    pub display_text: String,
}

/// Enforce capability truth after model output parsing and before anything is
/// presented, persisted as assistant content, or returned as an API tool call.
pub fn enforce_tool_calls(
    calls: Vec<ToolCall>,
    visible_text: String,
    capabilities: &RuntimeCapabilities,
) -> CapabilityEnforcement {
    let mut accepted = Vec::new();
    let mut rejected = Vec::new();

    for call in calls {
        if capabilities.supports_tool(&call.name) {
            accepted.push(call);
            continue;
        }

        let capability = if is_image_generation_tool(&call.name) {
            MissingCapability::ImageGeneration
        } else {
            MissingCapability::ToolExecution
        };
        let message = rejection_message(&call.name, capability);
        tracing::warn!(
            tool = %call.name,
            ?capability,
            "Rejected model tool call because the capability is unavailable"
        );
        rejected.push(RejectedToolCall {
            call,
            capability,
            message,
        });
    }

    let mut display_parts = Vec::new();
    let visible_text = visible_text.trim();
    if has_meaningful_visible_text(visible_text) {
        display_parts.push(visible_text.to_string());
    }
    display_parts.extend(rejected.iter().map(|item| item.message.clone()));

    CapabilityEnforcement {
        accepted,
        rejected,
        display_text: display_parts.join("\n\n"),
    }
}

fn requested_tool_name(value: &serde_json::Value) -> Option<String> {
    value
        .get("function")
        .and_then(|function| function.get("name"))
        .or_else(|| value.get("name"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
}

fn normalize_tool_name(name: impl AsRef<str>) -> String {
    name.as_ref().trim().to_ascii_lowercase()
}

pub fn is_image_generation_tool(name: &str) -> bool {
    let normalized = normalize_tool_name(name).replace([' ', '-'], "_");
    [
        "dall",
        "text2im",
        "text_to_image",
        "generate_image",
        "image_generation",
        "image.generate",
        "image_gen",
        "create_image",
    ]
    .iter()
    .any(|needle| normalized.contains(needle))
        && !normalized.contains("image_search")
}

fn rejection_message(name: &str, capability: MissingCapability) -> String {
    match capability {
        MissingCapability::ImageGeneration => format!(
            "Image generation is not available in this InferenceBridge runtime, so no image was created. The model attempted to use the unavailable tool `{name}`."
        ),
        MissingCapability::ToolExecution => format!(
            "The model attempted to use the unavailable tool `{name}`. InferenceBridge did not execute it."
        ),
    }
}

fn has_meaningful_visible_text(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

fn looks_like_image_generation_request(input: &str) -> bool {
    let normalized = input
        .to_ascii_lowercase()
        .replace(['\n', '\r', '\t', '-', '_'], " ");
    let normalized = normalized.split_whitespace().collect::<Vec<_>>().join(" ");

    let direct_phrases = [
        "generate an image",
        "generate a image",
        "generate images",
        "generate a picture",
        "generate pictures",
        "create an image",
        "create a image",
        "create images",
        "create a picture",
        "create pictures",
        "make an image",
        "make a image",
        "make images",
        "make a picture",
        "make pictures",
        "produce an image",
        "produce images",
        "draw me",
        "illustrate this",
        "render an image",
    ];
    if direct_phrases
        .iter()
        .any(|phrase| normalized.contains(phrase))
    {
        return true;
    }

    let asks_ability = [
        "can you",
        "could you",
        "are you able to",
        "do you",
        "will you",
    ]
    .iter()
    .any(|phrase| normalized.contains(phrase));
    let mentions_images = [" image", " images", " picture", " pictures", " artwork"]
        .iter()
        .any(|term| normalized.contains(term));
    let generation_verb = [
        " make",
        " create",
        " generate",
        " draw",
        " produce",
        " render",
    ]
    .iter()
    .any(|term| normalized.contains(term));

    asks_ability && mentions_images && generation_verb
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamGateMode {
    Undecided,
    Passthrough,
    Buffered,
    PassthroughThenBuffered,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamPrefixDecision {
    Wait,
    Passthrough,
    Buffered,
}

const STREAM_TOOL_MARKERS: &[&str] = &[
    "<tool_call>",
    "<|tool_call>",
    "<function=",
    "<div class=\"tool_code\"",
    "[tool_call]",
    "<channel|>",
    "<|channel>",
];

const STREAM_JSON_TOOL_KEYS: &[&str] = &[
    "action",
    "name",
    "tool",
    "tool_call",
    "tool_calls",
    "tool_name",
];

fn first_json_object_key(value: &str) -> Option<&str> {
    let object = value.strip_prefix('{')?.trim_start();
    let key_body = object.strip_prefix('"')?;
    let mut escaped = false;
    for (index, ch) in key_body.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '"' => return Some(&key_body[..index]),
            _ => {}
        }
    }
    None
}

fn classify_stream_prefix(value: &str) -> StreamPrefixDecision {
    let normalized = value.trim_start().to_ascii_lowercase();
    if normalized.is_empty() {
        return StreamPrefixDecision::Wait;
    }

    for marker in STREAM_TOOL_MARKERS {
        if normalized.starts_with(marker) {
            return StreamPrefixDecision::Buffered;
        }
        if marker.starts_with(&normalized) {
            return StreamPrefixDecision::Wait;
        }
    }

    if normalized.starts_with('[') && !normalized.starts_with("[{") {
        let array_body = normalized[1..].trim_start();
        let starts_as_json_array = array_body.starts_with(|ch: char| {
            ch == '"' || ch == '-' || ch == '[' || ch == ']' || ch.is_ascii_digit()
        }) || array_body.starts_with("true")
            || array_body.starts_with("false")
            || array_body.starts_with("null");
        if starts_as_json_array {
            return StreamPrefixDecision::Passthrough;
        }
        let Some(close) = normalized.find(']') else {
            return if normalized.len() < 128 {
                StreamPrefixDecision::Wait
            } else {
                StreamPrefixDecision::Passthrough
            };
        };
        let after_label = normalized[close + 1..].trim_start();
        if after_label.is_empty() {
            return StreamPrefixDecision::Wait;
        }
        return if after_label.starts_with('{') {
            StreamPrefixDecision::Buffered
        } else {
            StreamPrefixDecision::Passthrough
        };
    }

    let json_object = if normalized.starts_with('{') {
        Some(normalized.as_str())
    } else if normalized.starts_with("[{") {
        Some(&normalized[1..])
    } else {
        None
    };
    if let Some(json_object) = json_object {
        let object_body = json_object[1..].trim_start();
        if !object_body.is_empty() && !object_body.starts_with('"') {
            return StreamPrefixDecision::Passthrough;
        }
        if let Some(key) = first_json_object_key(json_object) {
            return if STREAM_JSON_TOOL_KEYS.contains(&key) {
                StreamPrefixDecision::Buffered
            } else {
                StreamPrefixDecision::Passthrough
            };
        }

        // Hold only long enough to identify the first object key. Ordinary
        // Markdown and JSON should never be delayed for the whole response.
        return if json_object.len() < 128 {
            StreamPrefixDecision::Wait
        } else {
            StreamPrefixDecision::Passthrough
        };
    }

    StreamPrefixDecision::Passthrough
}

/// Prevent structured tool envelopes from flashing as ordinary assistant text
/// while preserving token-by-token streaming for normal prose.
#[derive(Debug, Clone)]
pub struct ToolOutputStreamGate {
    mode: StreamGateMode,
    pending: String,
}

impl ToolOutputStreamGate {
    pub fn new(force_buffer: bool) -> Self {
        Self {
            mode: if force_buffer {
                StreamGateMode::Buffered
            } else {
                StreamGateMode::Undecided
            },
            pending: String::new(),
        }
    }

    pub fn push(&mut self, delta: &str) -> Option<String> {
        match self.mode {
            StreamGateMode::Passthrough => self.push_passthrough(delta),
            StreamGateMode::Buffered | StreamGateMode::PassthroughThenBuffered => None,
            StreamGateMode::Undecided => {
                self.pending.push_str(delta);
                match classify_stream_prefix(&self.pending) {
                    StreamPrefixDecision::Wait => None,
                    StreamPrefixDecision::Buffered => {
                        self.mode = StreamGateMode::Buffered;
                        None
                    }
                    StreamPrefixDecision::Passthrough => {
                        self.mode = StreamGateMode::Passthrough;
                        let pending = std::mem::take(&mut self.pending);
                        self.push_passthrough(&pending)
                    }
                }
            }
        }
    }

    fn push_passthrough(&mut self, delta: &str) -> Option<String> {
        let combined = format!("{}{}", self.pending, delta);
        self.pending.clear();
        let normalized = combined.to_ascii_lowercase();
        if let Some(index) = STREAM_TOOL_MARKERS
            .iter()
            .filter_map(|marker| normalized.find(marker))
            .min()
        {
            self.mode = StreamGateMode::PassthroughThenBuffered;
            let visible = combined[..index].to_string();
            return (!visible.is_empty()).then_some(visible);
        }

        let mut held_suffix = 0;
        for marker in STREAM_TOOL_MARKERS {
            for length in 1..marker.len() {
                if normalized.ends_with(&marker[..length]) {
                    held_suffix = held_suffix.max(length);
                }
            }
        }
        let split = combined.len().saturating_sub(held_suffix);
        let visible = combined[..split].to_string();
        self.pending.push_str(&combined[split..]);
        (!visible.is_empty()).then_some(visible)
    }

    /// Flush a harmless partial-marker tail at the end of ordinary prose.
    /// Bytes following a detected tool marker are deliberately never returned.
    pub fn finish(&mut self) -> Option<String> {
        match self.mode {
            StreamGateMode::Passthrough => {
                let pending = std::mem::take(&mut self.pending);
                (!pending.is_empty()).then_some(pending)
            }
            StreamGateMode::Undecided => {
                let pending = std::mem::take(&mut self.pending);
                (!pending.trim().is_empty()).then_some(pending)
            }
            StreamGateMode::Buffered | StreamGateMode::PassthroughThenBuffered => None,
        }
    }

    pub fn should_emit_final(&self) -> bool {
        matches!(
            self.mode,
            StreamGateMode::Undecided | StreamGateMode::Buffered
        )
    }
}

impl Default for ToolOutputStreamGate {
    fn default() -> Self {
        Self::new(false)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn call(name: &str) -> ToolCall {
        ToolCall {
            id: "call-1".to_string(),
            name: name.to_string(),
            arguments: json!({"prompt": "a lighthouse"}),
            raw_text: None,
        }
    }

    #[test]
    fn desktop_rejects_invented_image_generation() {
        let result = enforce_tool_calls(
            vec![call("dalle.text2im")],
            ".".to_string(),
            &RuntimeCapabilities::desktop_chat(),
        );

        assert!(result.accepted.is_empty());
        assert_eq!(result.rejected.len(), 1);
        assert_eq!(
            result.rejected[0].capability,
            MissingCapability::ImageGeneration
        );
        assert!(result.display_text.contains("no image was created"));
        assert!(!result.display_text.starts_with('.'));
    }

    #[test]
    fn certified_desktop_accepts_only_image_generation_aliases() {
        let capabilities = RuntimeCapabilities::desktop_chat_with_image_generation(true);
        let result = enforce_tool_calls(
            vec![call("generate_image"), call("dalle.text2im"), call("shell")],
            String::new(),
            &capabilities,
        );

        assert_eq!(result.accepted.len(), 2);
        assert_eq!(result.rejected.len(), 1);
        assert_eq!(result.rejected[0].call.name, "shell");
        assert!(
            unavailable_request_response("Make an image of a lighthouse", &capabilities).is_none()
        );
    }

    #[test]
    fn api_only_accepts_tools_declared_by_the_caller() {
        let tools = vec![json!({
            "type": "function",
            "function": { "name": "get_weather" }
        })];
        let capabilities = RuntimeCapabilities::from_requested_tools(Some(&tools));
        let result = enforce_tool_calls(
            vec![call("get_weather"), call("shell")],
            String::new(),
            &capabilities,
        );

        assert_eq!(result.accepted.len(), 1);
        assert_eq!(result.accepted[0].name, "get_weather");
        assert_eq!(result.rejected.len(), 1);
        assert_eq!(result.rejected[0].call.name, "shell");
    }

    #[test]
    fn anthropic_flat_tool_names_are_supported() {
        let tools = vec![json!({ "name": "lookup_docs" })];
        let capabilities = RuntimeCapabilities::from_requested_tools(Some(&tools));
        assert!(capabilities.supports_tool("LOOKUP_DOCS"));
    }

    #[test]
    fn image_generation_requests_are_answered_by_runtime_truth() {
        let capabilities = RuntimeCapabilities::desktop_chat();
        assert!(unavailable_request_response("Can you make images?", &capabilities).is_some());
        assert!(unavailable_request_response(
            "Please generate an image of a lighthouse",
            &capabilities
        )
        .is_some());
        assert!(
            unavailable_request_response("Can you analyse this image?", &capabilities).is_none()
        );
        assert!(
            unavailable_request_response("Write a prompt for an image", &capabilities).is_none()
        );
    }

    #[test]
    fn stream_gate_buffers_structured_candidates_only() {
        let mut json_gate = ToolOutputStreamGate::default();
        assert_eq!(json_gate.push(" \n"), None);
        assert_eq!(json_gate.push("{\"action\":"), None);
        assert!(json_gate.should_emit_final());

        let mut prose_gate = ToolOutputStreamGate::default();
        assert_eq!(prose_gate.push("Hello"), Some("Hello".to_string()));
        assert_eq!(prose_gate.push(" world"), Some(" world".to_string()));
        assert!(!prose_gate.should_emit_final());
    }

    #[test]
    fn stream_gate_streams_markdown_and_normal_json_without_waiting_for_completion() {
        let mut code_gate = ToolOutputStreamGate::default();
        assert_eq!(
            code_gate.push("```python\nprint('hello')\n"),
            Some("```python\nprint('hello')\n".to_string())
        );
        assert!(!code_gate.should_emit_final());

        let mut markdown_gate = ToolOutputStreamGate::default();
        assert_eq!(markdown_gate.push("["), None);
        assert_eq!(
            markdown_gate.push("Read the docs](https://example.com)"),
            Some("[Read the docs](https://example.com)".to_string())
        );
        assert!(!markdown_gate.should_emit_final());

        let mut checkbox_gate = ToolOutputStreamGate::default();
        assert_eq!(checkbox_gate.push("[x]"), None);
        assert_eq!(
            checkbox_gate.push(" completed"),
            Some("[x] completed".to_string())
        );

        let mut json_gate = ToolOutputStreamGate::default();
        assert_eq!(
            json_gate.push("{\"message\":\"hello\","),
            Some("{\"message\":\"hello\",".to_string())
        );
        assert_eq!(
            json_gate.push("\"ok\":true}"),
            Some("\"ok\":true}".to_string())
        );
        assert!(!json_gate.should_emit_final());

        let mut config_gate = ToolOutputStreamGate::default();
        assert_eq!(
            config_gate.push("{\"path\":\"C:/models\","),
            Some("{\"path\":\"C:/models\",".to_string())
        );
        assert!(!config_gate.should_emit_final());

        let mut array_gate = ToolOutputStreamGate::default();
        assert_eq!(array_gate.push("[1, 2,"), Some("[1, 2,".to_string()));
        assert_eq!(array_gate.push(" 3]"), Some(" 3]".to_string()));
        assert!(!array_gate.should_emit_final());
    }

    #[test]
    fn stream_gate_waits_only_for_an_actual_fragmented_tool_marker() {
        let mut gate = ToolOutputStreamGate::default();
        assert_eq!(gate.push("<tool_"), None);
        assert_eq!(gate.push("call>{\"name\":\"read_file\"}"), None);
        assert!(gate.should_emit_final());

        let mut square_gate = ToolOutputStreamGate::default();
        assert_eq!(square_gate.push("[read_file]"), None);
        assert_eq!(square_gate.push("{\"path\":\"README.md\"}"), None);
        assert!(square_gate.should_emit_final());

        let mut html_gate = ToolOutputStreamGate::default();
        assert_eq!(html_gate.push("<"), None);
        assert_eq!(
            html_gate.push("p>Visible HTML</p>"),
            Some("<p>Visible HTML</p>".to_string())
        );
        assert!(!html_gate.should_emit_final());
    }

    #[test]
    fn stream_gate_hides_tool_envelope_after_visible_prose() {
        let mut gate = ToolOutputStreamGate::default();
        assert_eq!(
            gate.push("Got it - corrected image.\n\n<tool_"),
            Some("Got it - corrected image.\n\n".to_string())
        );
        assert_eq!(
            gate.push("call>{\"name\":\"generate_image\"}</tool_call>"),
            None
        );
        assert_eq!(gate.finish(), None);
        assert!(!gate.should_emit_final());
    }

    #[test]
    fn stream_gate_preserves_ordinary_comparison_text() {
        let mut gate = ToolOutputStreamGate::default();
        assert_eq!(gate.push("Use x < y"), Some("Use x < y".to_string()));
        assert_eq!(gate.finish(), None);
    }
}
