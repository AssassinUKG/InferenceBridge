//! HTTP client for llama-server's /completion endpoint.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Image attached to a completion request (for vision models).
/// llama-server expects base64-encoded image data (no data-URI prefix) plus an
/// integer id that is referenced in the prompt as `[img-{id}]`.
#[derive(Debug, Clone, Serialize)]
pub struct ImageData {
    pub data: String, // raw base64, no "data:image/...;base64," prefix
    pub id: u32,
}

/// Request to llama-server's /completion endpoint.
#[derive(Debug, Clone, Serialize)]
pub struct CompletionRequest {
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_predict: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    /// Enable parsing of special tokens (e.g. <|im_start|>) in the prompt text.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub special: bool,
    /// Images to include (vision models). Each entry contains raw base64 data
    /// and an id that must appear as `[img-{id}]` somewhere in the prompt.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub image_data: Vec<ImageData>,
    /// GBNF grammar string for constrained generation (e.g. tool call enforcement).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,
    /// Raw JSON Schema for constrained decoding. llama-server converts it to a
    /// grammar server-side. Mutually exclusive with `grammar`; schema wins.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<Value>,
}

/// Response from llama-server's /completion endpoint (non-streaming).
#[derive(Debug, Deserialize)]
pub struct CompletionResponse {
    pub content: String,
    pub stop: bool,
    #[serde(default)]
    pub stopped_limit: Option<bool>,
    #[serde(default)]
    pub stop_type: Option<String>,
    pub tokens_predicted: Option<u32>,
    pub tokens_evaluated: Option<u32>,
    pub timings: Option<Timings>,
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, Deserialize)]
#[serde(default)]
pub struct Timings {
    pub predicted_per_second: Option<f64>,
    pub prompt_per_second: Option<f64>,
    pub prompt_ms: Option<f64>,
    pub predicted_ms: Option<f64>,
    pub prompt_n: Option<u32>,
    pub predicted_n: Option<u32>,
    pub cache_n: Option<u32>,
    pub draft_n: Option<u32>,
    pub draft_n_accepted: Option<u32>,
}

impl Timings {
    /// Timing extensions can arrive separately from the final usage chunk.
    pub fn merge_response(&mut self, value: &Value) {
        if let Some(cached) = value
            .pointer("/usage/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .and_then(|tokens| tokens.try_into().ok())
        {
            self.cache_n = Some(cached);
        }
        let Some(value) = value
            .get("timings")
            .or_else(|| value.pointer("/usage/timings"))
        else {
            return;
        };
        let Ok(next) = serde_json::from_value::<Self>(value.clone()) else {
            return;
        };
        self.predicted_per_second = next.predicted_per_second.or(self.predicted_per_second);
        self.prompt_per_second = next.prompt_per_second.or(self.prompt_per_second);
        self.prompt_ms = next.prompt_ms.or(self.prompt_ms);
        self.predicted_ms = next.predicted_ms.or(self.predicted_ms);
        self.prompt_n = next.prompt_n.or(self.prompt_n);
        self.predicted_n = next.predicted_n.or(self.predicted_n);
        self.cache_n = next.cache_n.or(self.cache_n);
        self.draft_n = next.draft_n.or(self.draft_n);
        self.draft_n_accepted = next.draft_n_accepted.or(self.draft_n_accepted);
    }
}

/// Slot status from llama-server's /slots endpoint.
#[derive(Debug, Deserialize)]
pub struct SlotInfo {
    pub id: u32,
    pub n_ctx: u32,
    /// Total tokens currently occupying the slot in newer llama-server builds.
    #[serde(default)]
    pub n_prompt_tokens: u32,
    /// May be absent in newer llama-server versions.
    #[serde(default)]
    pub n_past: u32,
    /// May be absent in newer llama-server versions.
    #[serde(default)]
    pub state: u32,
    /// Nested token info (newer builds). Some llama.cpp builds return this as a
    /// single object, while others wrap it in a one-element array.
    #[serde(default, deserialize_with = "deserialize_next_token")]
    pub next_token: Option<NextTokenInfo>,
    #[serde(default)]
    pub is_processing: bool,
}

impl SlotInfo {
    /// Return current slot occupancy across old, current, and partial schemas.
    pub fn used_tokens(&self) -> u32 {
        let decoded = self.next_token.as_ref().map_or(0, |token| token.n_decoded);
        self.n_prompt_tokens.max(self.n_past).max(decoded)
    }
}

#[derive(Debug, Deserialize)]
pub struct NextTokenInfo {
    #[serde(default)]
    pub n_decoded: u32,
    #[serde(default)]
    pub n_remain: i64,
}

fn deserialize_next_token<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<NextTokenInfo>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    let Some(value) = value else {
        return Ok(None);
    };

    match value {
        Value::Object(_) => serde_json::from_value(value)
            .map(Some)
            .map_err(serde::de::Error::custom),
        Value::Array(values) => values
            .into_iter()
            .find(|entry| !entry.is_null())
            .map(|entry| serde_json::from_value(entry).map_err(serde::de::Error::custom))
            .transpose(),
        _ => Ok(None),
    }
}

/// Server properties from /props endpoint (always available).
#[derive(Debug, Deserialize)]
pub struct ServerProps {
    #[serde(default)]
    pub chat_template_caps: serde_json::Value,
    pub default_generation_settings: Option<GenerationSettings>,
    #[serde(default)]
    pub build_info: Option<String>,
    #[serde(default)]
    pub total_slots: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub struct GenerationSettings {
    pub n_ctx: Option<u32>,
}

static SHARED_HTTP_CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
const NON_STREAM_HTTP_TIMEOUT_SECS: u64 = 600;

fn shared_http_client() -> reqwest::Client {
    SHARED_HTTP_CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(10))
                .pool_max_idle_per_host(8)
                .build()
                .unwrap_or_default()
        })
        .clone()
}

/// Client for communicating with a local llama-server instance.
pub struct LlamaClient {
    client: reqwest::Client,
    base_url: String,
}

impl LlamaClient {
    pub fn new(port: u16) -> Self {
        Self {
            client: shared_http_client(),
            base_url: format!("http://127.0.0.1:{}", port),
        }
    }

    pub fn set_port(&mut self, port: u16) {
        self.base_url = format!("http://127.0.0.1:{}", port);
    }

    /// Send a non-streaming completion request.
    pub async fn complete(&self, request: &CompletionRequest) -> Result<CompletionResponse> {
        tokio::time::timeout(
            std::time::Duration::from_secs(NON_STREAM_HTTP_TIMEOUT_SECS),
            async {
                let url = format!("{}/completion", self.base_url);
                let resp = self.client.post(&url).json(request).send().await?;
                if !resp.status().is_success() {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    anyhow::bail!("llama-server returned {status}: {body}");
                }
                Ok(resp.json().await?)
            },
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "llama-server non-streaming completion timed out after {} seconds",
                NON_STREAM_HTTP_TIMEOUT_SECS
            )
        })?
    }

    /// Send a streaming completion request, returning an SSE stream.
    pub async fn complete_stream(&self, request: &CompletionRequest) -> Result<reqwest::Response> {
        let resp = self.completion_response(request).await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("llama-server returned {status}: {body}");
        }
        Ok(resp)
    }

    pub(crate) async fn completion_response(
        &self,
        request: &CompletionRequest,
    ) -> Result<reqwest::Response> {
        let url = format!("{}/completion", self.base_url);
        Ok(self.client.post(&url).json(request).send().await?)
    }

    /// Proxy an OpenAI-shaped embeddings request to llama-server's /v1/embeddings.
    pub async fn embeddings(&self, body: &Value) -> Result<Value> {
        tokio::time::timeout(
            std::time::Duration::from_secs(NON_STREAM_HTTP_TIMEOUT_SECS),
            async {
                let url = format!("{}/v1/embeddings", self.base_url);
                let resp = self.client.post(&url).json(body).send().await?;
                if !resp.status().is_success() {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    anyhow::bail!("llama-server /v1/embeddings returned {status}: {body}");
                }
                Ok(resp.json().await?)
            },
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "llama-server embeddings request timed out after {} seconds",
                NON_STREAM_HTTP_TIMEOUT_SECS
            )
        })?
    }

    /// Send an OpenAI-compatible chat completion request.
    ///
    /// Current llama.cpp multimodal support is most reliable through
    /// `/v1/chat/completions` with content parts (`text` + `image_url`), while
    /// the legacy `/completion` image_data path can leave literal `[img-N]`
    /// markers in the prompt on newer libmtmd builds.
    pub async fn chat_completion(&self, request: &serde_json::Value) -> Result<serde_json::Value> {
        tokio::time::timeout(
            std::time::Duration::from_secs(NON_STREAM_HTTP_TIMEOUT_SECS),
            async {
                let resp = self.chat_completion_response(request).await?;
                if !resp.status().is_success() {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    anyhow::bail!("llama-server returned {status}: {body}");
                }
                Ok(resp.json().await?)
            },
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "llama-server non-streaming chat completion timed out after {} seconds",
                NON_STREAM_HTTP_TIMEOUT_SECS
            )
        })?
    }

    /// Send an OpenAI-compatible chat request without buffering its response.
    /// This keeps llama.cpp's native multimodal SSE/JSON shape intact for the
    /// public API proxy while still sharing the configured HTTP connection pool.
    pub async fn chat_completion_response(
        &self,
        request: &serde_json::Value,
    ) -> Result<reqwest::Response> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let outgoing = super::chat_recovery::guide_file_reads(request);
        if matches!(outgoing, std::borrow::Cow::Owned(_)) {
            tracing::debug!("Paused read_file for this request after repeated failed reads");
        }
        Ok(self.client.post(&url).json(outgoing.as_ref()).send().await?)
    }

    /// Ask the loaded model to count the fully templated chat request, including
    /// tool schemas and multimodal content, without starting generation.
    pub async fn chat_input_tokens(&self, request: &serde_json::Value) -> Result<u32> {
        let url = format!("{}/v1/chat/completions/input_tokens", self.base_url);
        // Count the same temporary instructions and tools used for generation.
        let outgoing = super::chat_recovery::guide_file_reads(request);
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            self.client.post(&url).json(outgoing.as_ref()).send(),
        )
        .await??;
        if !response.status().is_success() {
            anyhow::bail!("llama-server token count returned {}", response.status());
        }
        let value: Value = response.json().await?;
        let count = value
            .get("input_tokens")
            .and_then(Value::as_u64)
            .and_then(|count| u32::try_from(count).ok())
            .ok_or_else(|| anyhow::anyhow!("llama-server token count omitted input_tokens"))?;
        Ok(count)
    }

    /// Query slot information for context/KV monitoring.
    pub async fn get_slots(&self) -> Result<Vec<SlotInfo>> {
        let url = format!("{}/slots", self.base_url);
        let resp = self.client.get(&url).send().await?;
        if !resp.status().is_success() {
            anyhow::bail!("Failed to get slots: {}", resp.status());
        }
        Ok(resp.json().await?)
    }

    /// Query server properties (always available, provides n_ctx).
    pub async fn get_props(&self) -> Result<ServerProps> {
        let url = format!("{}/props", self.base_url);
        let resp = self.client.get(&url).send().await?;
        if !resp.status().is_success() {
            anyhow::bail!("Failed to get props: {}", resp.status());
        }
        Ok(resp.json().await?)
    }

    /// Check health status.
    pub async fn health(&self) -> Result<bool> {
        let url = format!("{}/health", self.base_url);
        match self.client.get(&url).send().await {
            Ok(resp) => Ok(resp.status().is_success()),
            Err(_) => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SlotInfo;

    #[test]
    fn deserializes_slot_info_when_next_token_is_array() {
        let payload = r#"[{"id":0,"n_ctx":8192,"n_past":0,"state":0,"is_processing":false,"next_token":[{"has_next_token":false,"has_new_line":false,"n_remain":11619,"n_decoded":669}]}]"#;
        let slots: Vec<SlotInfo> =
            serde_json::from_str(payload).expect("slot payload should deserialize");
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].n_ctx, 8192);
        assert_eq!(
            slots[0].next_token.as_ref().map(|token| token.n_decoded),
            Some(669)
        );
        assert_eq!(slots[0].used_tokens(), 669);
    }

    #[test]
    fn deserializes_slot_info_when_next_token_is_object() {
        let payload = r#"[{"id":0,"n_ctx":4096,"n_past":128,"state":0,"is_processing":true,"next_token":{"n_remain":12,"n_decoded":12}}]"#;
        let slots: Vec<SlotInfo> =
            serde_json::from_str(payload).expect("slot payload should deserialize");
        assert_eq!(
            slots[0].next_token.as_ref().map(|token| token.n_decoded),
            Some(12)
        );
        assert_eq!(slots[0].used_tokens(), 128);
    }

    #[test]
    fn current_slot_schema_uses_total_prompt_tokens_for_context_occupancy() {
        let payload = r#"[{"id":0,"n_ctx":32768,"n_prompt_tokens":5773,"n_prompt_tokens_processed":5762,"n_prompt_tokens_cache":0,"is_processing":false,"next_token":{"n_remain":4085,"n_decoded":11}}]"#;
        let slots: Vec<SlotInfo> =
            serde_json::from_str(payload).expect("current slot payload should deserialize");

        assert_eq!(slots[0].n_prompt_tokens, 5773);
        assert_eq!(slots[0].used_tokens(), 5773);
    }
}
