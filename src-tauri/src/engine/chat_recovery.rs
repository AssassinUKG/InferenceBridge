use super::{
    client::{CompletionRequest, LlamaClient, Timings},
    streaming::{self, StreamEvent},
};
use serde_json::Value;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const CONTEXT_MARGIN: u32 = 256;
const MIN_RETRY_GROWTH: u32 = 512;

#[derive(Clone, Copy)]
pub enum ChatRequest<'a> {
    Native(&'a Value),
    Legacy(&'a CompletionRequest),
}

impl ChatRequest<'_> {
    fn output_limit(self) -> Option<u32> {
        match self {
            Self::Native(body) => body["max_tokens"].as_u64().and_then(|n| n.try_into().ok()),
            Self::Legacy(body) => body.n_predict.and_then(|n| n.try_into().ok()),
        }
    }
}

#[derive(Default)]
pub struct BufferedReply {
    pub full_text: String,
    pub reasoning: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub decode_rate: f64,
    pub prefill_rate: Option<f64>,
    pub timings: Option<Timings>,
    pub cutoff: bool,
}

pub fn stopped_at_output_limit(stopped_limit: Option<bool>, stop_type: Option<&str>) -> bool {
    stopped_limit == Some(true) || matches!(stop_type, Some("length" | "limit"))
}

fn recovery_budget(
    requested: Option<u32>,
    generated: u32,
    prompt: u32,
    context: u32,
) -> Option<u32> {
    if prompt == 0 || generated == 0 {
        return None;
    }
    let first = requested.unwrap_or(generated).max(generated);
    let available = context
        .saturating_sub(prompt)
        .saturating_sub(CONTEXT_MARGIN);
    let larger = first
        .saturating_mul(2)
        .max(first.saturating_add(MIN_RETRY_GROWTH))
        .min(available);
    (larger > first).then_some(larger)
}

pub fn next_output_budget(
    request: ChatRequest<'_>,
    generated: u32,
    prompt: u32,
    context: Option<u32>,
) -> Option<u32> {
    recovery_budget(request.output_limit(), generated, prompt, context?)
}

/// Collect a fresh model turn before publishing any of its output. No tool is
/// dispatched here, including when the backend emits a valid-looking tool delta.
pub async fn buffered_reply(
    client: &LlamaClient,
    request: ChatRequest<'_>,
    output_limit: Option<u32>,
    parent: &CancellationToken,
    timeout: Duration,
) -> anyhow::Result<BufferedReply> {
    let cancel = parent.child_token();
    let _guard = cancel.clone().drop_guard();
    let native = matches!(request, ChatRequest::Native(_));
    let response = tokio::select! {
        biased;
        _ = cancel.cancelled() => anyhow::bail!("Generation cancelled"),
        result = tokio::time::timeout(timeout, async {
            match request {
                ChatRequest::Native(original) => {
                    let mut body = original.clone();
                    body["stream"] = true.into();
                    body["stream_options"] = serde_json::json!({"include_usage":true});
                    if let Some(limit) = output_limit {
                        body["max_tokens"] = limit.into();
                    }
                    client.chat_completion_response(&body).await
                }
                ChatRequest::Legacy(original) => {
                    let mut body = original.clone();
                    body.stream = true;
                    if let Some(limit) = output_limit {
                        body.n_predict = Some(i32::try_from(limit)?);
                    }
                    client.complete_stream(&body).await
                }
            }
        }) => result??,
    };
    if !response.status().is_success() {
        anyhow::bail!(
            "llama-server returned {} during reply recovery",
            response.status()
        );
    }
    let (tx, mut rx) = mpsc::channel(64);
    let stream_cancel = cancel.clone();
    let seconds = timeout.as_secs().max(1);
    tokio::spawn(async move {
        if native {
            let _ = streaming::consume_chat_sse_stream_with_timeouts(
                response,
                tx,
                stream_cancel,
                seconds,
                seconds,
            )
            .await;
        } else {
            let _ = streaming::consume_sse_stream_with_timeouts(
                response,
                tx,
                stream_cancel,
                seconds,
                seconds,
            )
            .await;
        }
    });
    let mut reasoning = String::new();
    loop {
        match rx.recv().await {
            Some(StreamEvent::ReasoningDelta(text)) => reasoning.push_str(&text),
            Some(StreamEvent::Done {
                full_text,
                tokens_evaluated,
                tokens_predicted,
                decode_tokens_per_second,
                prompt_tokens_per_second,
                timings,
                stopped_limit,
                stop_type,
            }) => {
                anyhow::ensure!(!parent.is_cancelled(), "Generation cancelled");
                return Ok(BufferedReply {
                    full_text,
                    reasoning,
                    prompt_tokens: tokens_evaluated,
                    completion_tokens: tokens_predicted,
                    decode_rate: decode_tokens_per_second,
                    prefill_rate: prompt_tokens_per_second,
                    timings,
                    cutoff: stopped_at_output_limit(stopped_limit, stop_type.as_deref()),
                });
            }
            Some(StreamEvent::Error(error)) => anyhow::bail!(error),
            Some(_) => {}
            None => anyhow::bail!("Reply recovery ended before a completion marker"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_requires_measured_context_headroom() {
        assert_eq!(recovery_budget(Some(64), 64, 40, 8192), Some(576));
        assert_eq!(recovery_budget(Some(3072), 3072, 205, 8192), Some(6144));
        assert_eq!(recovery_budget(Some(64), 64, 8000, 8192), None);
        assert_eq!(recovery_budget(None, 64, 0, 8192), None);
        assert!(stopped_at_output_limit(None, Some("limit")));
        assert!(stopped_at_output_limit(None, Some("length")));
        assert!(!stopped_at_output_limit(None, Some("stop")));
    }
}
