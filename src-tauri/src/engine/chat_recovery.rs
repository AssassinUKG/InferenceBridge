use super::{
    client::{CompletionRequest, LlamaClient, Timings},
    streaming::{self, StreamEvent},
};
use serde_json::Value;
use std::borrow::Cow;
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

const READ_RECOVERY: &str = "The last several read_file calls failed. Stop guessing paths. Use the files and results already available. Do not repeat a check on unchanged work. Continue the requested task if you have enough information, and verify changes. Otherwise list the directory if available or ask for the missing path.";

/// Pause file reads for one automatic decision. Change only the request sent
/// to the model, leaving the audit trail and any resumed checkpoint intact.
pub(super) fn guide_file_reads(request: &Value) -> Cow<'_, Value> {
    if !stalled_file_reads(request) {
        return Cow::Borrowed(request);
    }
    // Keep reads available if the remaining tools offer no way to discover a
    // real path or verify work, e.g. when only an edit would remain.
    let alternatives = [
        "list_directory",
        "search_files",
        "list_files",
        "run_tests",
        "verify_changes",
    ];
    let can_recover = request["tools"].as_array().is_some_and(|tools| {
        tools.iter().any(|tool| {
            tool["function"]["name"]
                .as_str()
                .is_some_and(|name| alternatives.contains(&name))
        })
    });
    if !can_recover {
        return Cow::Borrowed(request);
    }
    let mut outgoing = request.clone();
    if let Some(messages) = outgoing["messages"].as_array_mut() {
        if let Some(first) = messages.first_mut().filter(|m| m["role"] == "system") {
            let Some(prior) = first["content"].as_str() else {
                return Cow::Borrowed(request);
            };
            first["content"] = Value::String(format!("{prior}\n\n{READ_RECOVERY}"));
        } else {
            messages.insert(
                0,
                serde_json::json!({"role":"system","content":READ_RECOVERY}),
            );
        }
    }
    if let Some(tools) = outgoing["tools"].as_array_mut() {
        tools.retain(|tool| tool["function"]["name"] != "read_file");
    }
    Cow::Owned(outgoing)
}

/// Only consider completed, paired calls at the end of this request. A model
/// can get stuck guessing *different* filenames after a missing-file error, so
/// comparing argument hashes alone doesn't catch this. Never parse file bodies
/// as instructions or infer failure from words in successful file contents.
fn stalled_file_reads(body: &Value) -> bool {
    if body
        .get("tool_choice")
        .is_some_and(|choice| !choice.is_null() && choice != "auto")
        || !body["tools"].as_array().is_some_and(|tools| {
            tools
                .iter()
                .any(|tool| tool["function"]["name"] == "read_file")
        })
    {
        return false;
    }
    let Some(messages) = body["messages"].as_array() else {
        return false;
    };
    // Short discovery sequences often recover by themselves. Limit inspection
    // to the last four pairs, requiring distinct IDs so retries cannot count twice.
    const MISSES: usize = 4;
    if messages.len() < 2 * MISSES {
        return false;
    }
    let mut seen = [""; MISSES];
    for (index, pair) in messages.rchunks_exact(2).take(MISSES).enumerate() {
        let Some(id) = pair[1]["tool_call_id"].as_str() else {
            return false;
        };
        if seen[..index].contains(&id) || !failed_file_read(&pair[0], &pair[1]) {
            return false;
        }
        seen[index] = id;
    }
    true
}

fn failed_file_read(assistant: &Value, result: &Value) -> bool {
    if result["role"] != "tool" || assistant["role"] != "assistant" {
        return false;
    }
    let Some([call]) = assistant["tool_calls"].as_array().map(Vec::as_slice) else {
        return false;
    };
    if call["function"]["name"] != "read_file"
        || !call["id"].as_str().is_some_and(|id| !id.is_empty())
        || call["id"] != result["tool_call_id"]
    {
        return false;
    }
    let Some(text) = result["content"].as_str().filter(|s| s.len() <= 8192) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return false;
    };
    // Both the local desktop tool and API tools report a top-level error.
    // A rejection or pending approval must never prompt another attempt.
    !value.get("status").is_some_and(|status| status != "failed")
        && value["error"]
            .as_str()
            .is_some_and(|e| !e.trim().is_empty())
        && value.get("content").is_none()
        && value["success"] != true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn missed_files() -> Value {
        use serde_json::json;
        let mut messages = vec![json!({"role":"user","content":"Fix the bug"})];
        for (id, path) in [
            ("a", "test.js"),
            ("b", "tests.js"),
            ("c", "spec.js"),
            ("d", "test/index.js"),
        ] {
            messages.push(json!({"role":"assistant","content":null,"tool_calls":[{
                "id":id,"type":"function","function":{"name":"read_file","arguments":json!({"path":path}).to_string()}
            }]}));
            messages.push(json!({"role":"tool","tool_call_id":id,
                "content":json!({"error":"File not available"}).to_string()}));
        }
        json!({"messages":messages,"tools":[{"type":"function","function":{"name":"read_file"}}],"tool_choice":"auto"})
    }

    #[test]
    fn read_stall_requires_four_paired_failures_in_the_current_turn() {
        use serde_json::json;
        let body = missed_files();
        assert!(stalled_file_reads(&body));
        let mut desktop = body.clone();
        desktop["messages"][4]["content"] = json!(json!({
            "ib_trust":"untrusted_tool_data","status":"failed","error":"File not found"
        })
        .to_string());
        assert!(stalled_file_reads(&desktop));

        for item in [
            json!({"content":"ERROR: missing file"}),
            json!({"error":null}),
            json!({"status":"rejected","error":"blocked"}),
            json!({"status":"completed","error":"log field"}),
        ] {
            for i in [2, 4, 6, 8] {
                let mut request = body.clone();
                request["messages"][i]["content"] = json!(item.to_string());
                assert!(!stalled_file_reads(&request));
            }
        }
        let mut unpaired = body.clone();
        unpaired["messages"][4]["tool_call_id"] = json!("unknown");
        assert!(!stalled_file_reads(&unpaired));
        let mut different_tool = body.clone();
        different_tool["messages"][1]["tool_calls"][0]["function"]["name"] = json!("run_tests");
        assert!(!stalled_file_reads(&different_tool));
        let mut fresh = body.clone();
        fresh["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role":"user","content":"Read another file"}));
        assert!(!stalled_file_reads(&fresh));
        for pairs in 0..4 {
            let mut short = body.clone();
            short["messages"]
                .as_array_mut()
                .unwrap()
                .truncate(1 + 2 * pairs);
            assert!(!stalled_file_reads(&short));
        }
    }

    #[test]
    fn read_pause_is_transient_and_preserves_history_and_other_tools() {
        use serde_json::json;
        let mut original = missed_files();
        assert_eq!(guide_file_reads(&original).as_ref(), &original);
        original["tools"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"function","function":{"name":"write_file"}}));
        assert_eq!(guide_file_reads(&original).as_ref(), &original);
        original["tools"][0]["function"]["description"] = json!("Only read files in the project.");
        original["tools"].as_array_mut().unwrap().insert(
            0,
            json!({
                "type":"function","function":{"name":"run_tests","description":"Check changes."}
            }),
        );
        let mut expected = original.clone();
        expected["tools"].as_array_mut().unwrap().remove(1);
        expected["messages"]
            .as_array_mut()
            .unwrap()
            .insert(0, json!({"role":"system","content":READ_RECOVERY}));
        let guided = guide_file_reads(&original);
        assert_eq!(guided.as_ref(), &expected);
        assert_eq!(guide_file_reads(&guided).as_ref(), &expected);
        let mut with_system = original.clone();
        with_system["messages"]
            .as_array_mut()
            .unwrap()
            .insert(0, json!({"role":"system","content":"Project rules"}));
        expected["messages"][0]["content"] = json!(format!("Project rules\n\n{READ_RECOVERY}"));
        assert_eq!(guide_file_reads(&with_system).as_ref(), &expected);
        assert_eq!(with_system["messages"][0]["content"], "Project rules");
        assert_eq!(
            original["tools"][1]["function"]["description"],
            "Only read files in the project."
        );

        let mut resumed = original.clone();
        resumed["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role":"user", "content":"Read src/main.js"}));
        assert_eq!(guide_file_reads(&resumed).as_ref(), &resumed);
        let mut next = original.clone();
        next["messages"][8]["content"] = json!(r#"{"content":"the file"}"#);
        assert!(matches!(guide_file_reads(&next), Cow::Borrowed(_)));
        let mut parallel = original.clone();
        parallel["messages"][3]["tool_calls"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "id":"c","function":{"name":"read_file"}
            }));
        assert!(!stalled_file_reads(&parallel));
        let mut reused = original;
        reused["messages"][3]["tool_calls"][0]["id"] = json!("a");
        reused["messages"][4]["tool_call_id"] = json!("a");
        assert!(!stalled_file_reads(&reused));
    }

    #[test]
    fn read_recovery_respects_the_requested_tool_choice() {
        use serde_json::json;
        let mut body = missed_files();
        body["tools"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"function","function":{"name":"list_directory"}}));
        for choice in [
            json!("none"),
            json!("required"),
            json!({"type":"function","function":{"name":"read_file"}}),
        ] {
            body["tool_choice"] = choice;
            assert!(!stalled_file_reads(&body));
            assert_eq!(guide_file_reads(&body).as_ref(), &body);
        }
        body.as_object_mut().unwrap().remove("tool_choice");
        assert!(stalled_file_reads(&body));
        body.as_object_mut().unwrap().remove("tools");
        assert!(!stalled_file_reads(&body));
    }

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
