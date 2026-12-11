//! Model benchmarking and test utilities

use super::benchmark_agent::{AgentScenario, AgentTask};
use super::benchmark_quality::{visible_response, QualityCheck};
use crate::engine::client::{CompletionRequest, LlamaClient, Timings};
use crate::engine::streaming::{self, StreamEvent};
use crate::normalize::tool_extract::ToolCall;
use crate::state::{
    begin_live_generation, finish_api_generation_for_request, GenerationDropGuard, SharedState,
};
use axum::body::to_bytes;
use axum::extract::State as AxumState;
use axum::response::IntoResponse;
use base64::Engine as _;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub(crate) const BENCHMARK_TEST_TIMEOUT_SECS: u64 = 240;
const OUTPUT_RETRY_CLEANUP_SECS: u64 = 5;
const AGENT_FILE_NAME: &str = "readiness.txt";
const AGENT_FILE_CONTENT: &str = "IB_AGENT_READY_7F2C";
const AGENT_FINAL_TOKEN: &str = "AGENT_READY";
const AGENT_MAX_TURNS: usize = 7;

#[derive(Clone, serde::Serialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum BenchmarkStage {
    LoadingModel,
    CheckingModel,
    WarmingUp,
    EvaluatingPrompt,
    Generating,
    RetryingOutput { max_tokens: u32 },
    CheckingCode,
    AgentTurn { turn: usize, total_turns: usize },
    CheckingTool { turn: usize, tool: String },
}

pub type BenchmarkProgress<'a> = Option<&'a (dyn Fn(BenchmarkStage) + Sync)>;

pub fn report_benchmark_stage(progress: BenchmarkProgress<'_>, stage: BenchmarkStage) {
    if let Some(report) = progress {
        report(stage);
    }
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct BenchmarkSamplingSettings {
    pub reasoning_effort: Option<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub seed: Option<i64>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct BenchmarkRuntimeStats {
    pub spec_type: String,
    pub spec_draft_n_max: u32,
    pub launch_args: Vec<String>,
    pub kv_cache_precision: String,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    pub actual_context_size: Option<u32>,
    pub warmup_performed: bool,
    pub backend_version: Option<String>,
    pub vision: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct AgentToolStep {
    pub turn: usize,
    pub tool: String,
    pub arguments: serde_json::Value,
    pub ok: bool,
    pub result: serde_json::Value,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ModelTestStats {
    pub model: String,
    pub context_size: u32,
    pub prompt: String,
    pub response: String,
    pub tool_calls: Vec<crate::normalize::tool_extract::ToolCall>,
    pub tool_remaining_text: String,
    pub timings: Option<Timings>,
    pub load_ms: Option<u128>,
    pub load_reused: bool,
    pub ttft_ms: Option<u128>,
    pub elapsed_ms: u128,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
    pub prompt_tokens_per_second: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
    pub end_to_end_tokens_per_second: Option<f64>,
    pub prefill_ms: Option<f64>,
    pub decode_ms: Option<f64>,
    pub gpu_memory_used_mb: Option<u64>,
    pub gpu_memory_total_mb: Option<u64>,
    pub sampling: BenchmarkSamplingSettings,
    pub runtime: BenchmarkRuntimeStats,
    pub agent_steps: Vec<AgentToolStep>,
    pub agent_success: Option<bool>,
    pub agent_failure: Option<String>,
    pub output_limit_reached: bool,
    pub output_retries: u32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub quality_checks: Vec<QualityCheck>,
}

fn retry_output_limit(current: u32, prompt_tokens: u32, context_size: u32) -> Option<u32> {
    if prompt_tokens == 0 {
        return None;
    }
    let available = context_size
        .saturating_sub(prompt_tokens)
        .saturating_sub(256);
    let expanded = current.saturating_mul(2).min(available);
    (expanded > current).then_some(expanded)
}

#[derive(Default)]
struct TextAttempt {
    text: String,
    ttft_ms: Option<u128>,
    completion_tokens: u32,
    prompt_tokens: u32,
    decode_rate: Option<f64>,
    prefill_rate: Option<f64>,
    timings: Option<Timings>,
    reached_limit: bool,
}

async fn benchmark_text_attempt(
    client: &LlamaClient,
    body: &serde_json::Value,
    cancel: &CancellationToken,
    progress: BenchmarkProgress<'_>,
) -> anyhow::Result<TextAttempt> {
    let started = std::time::Instant::now();
    let response = tokio::select! {
        biased;
        _ = cancel.cancelled() => anyhow::bail!("Benchmark cancelled"),
        response = client.chat_completion_response(body) => response?,
    };
    let (tx, mut rx) = mpsc::channel::<StreamEvent>(128);
    let task = tokio::spawn(streaming::consume_chat_sse_stream_with_timeouts(
        response,
        tx,
        cancel.clone(),
        900,
        300,
    ));
    let mut result = TextAttempt::default();
    let mut stream_error = None;
    while let Some(event) = rx.recv().await {
        match event {
            StreamEvent::RawDelta(delta) | StreamEvent::ToolCallDelta(delta) => {
                if result.ttft_ms.is_none() && !delta.is_empty() {
                    result.ttft_ms = Some(started.elapsed().as_millis());
                    report_benchmark_stage(progress, BenchmarkStage::Generating);
                }
            }
            StreamEvent::Done {
                full_text,
                tokens_predicted,
                tokens_evaluated,
                decode_tokens_per_second,
                prompt_tokens_per_second,
                stopped_limit,
                timings,
                ..
            } => {
                result.text = full_text;
                result.completion_tokens = tokens_predicted;
                result.prompt_tokens = tokens_evaluated;
                result.decode_rate =
                    (decode_tokens_per_second > 0.0).then_some(decode_tokens_per_second);
                result.prefill_rate = prompt_tokens_per_second;
                result.timings = timings;
                result.reached_limit = stopped_limit == Some(true);
            }
            StreamEvent::Error(error) => stream_error = Some(error),
            StreamEvent::Token(_) | StreamEvent::ReasoningDelta(_) => {}
        }
    }
    let consumed_text = task.await??;
    if cancel.is_cancelled() {
        anyhow::bail!("Benchmark cancelled");
    }
    if result.text.is_empty() {
        result.text = consumed_text;
    }
    if result.text.trim().is_empty() && !result.reached_limit {
        if let Some(error) = stream_error {
            anyhow::bail!(error);
        }
    }
    Ok(result)
}

/// Test a model with the given prompt and settings, returning stats.
// Benchmark parameters are an established engine contract shared with the UI and CLI.
#[allow(clippy::too_many_arguments)]
pub async fn test_model(
    shared_state: SharedState,
    model_name: &str,
    context_size: u32,
    load_ms: Option<u128>,
    load_reused: bool,
    prompt: &str,
    max_tokens: u32,
    recover_output: bool,
    sampling: BenchmarkSamplingSettings,
    runtime: BenchmarkRuntimeStats,
    progress: BenchmarkProgress<'_>,
) -> anyhow::Result<ModelTestStats> {
    // 1. Find model in registry
    let profile = {
        let state = shared_state.read().await;
        let model = state
            .model_registry
            .find_by_name(model_name)
            .ok_or_else(|| anyhow::anyhow!("Model not found: {}", model_name))?;
        model.profile.clone()
    };

    // 3. Prepare prompt
    let rendered = crate::templates::engine::render_prompt(
        &[crate::templates::engine::ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }],
        &profile,
    );
    let request = CompletionRequest {
        prompt: rendered.clone(),
        n_predict: Some(max_tokens as i32),
        temperature: sampling.temperature.or(profile.default_temperature),
        top_p: sampling.top_p.or(profile.default_top_p),
        top_k: sampling.top_k.or(profile.default_top_k),
        min_p: sampling.min_p.or(profile.default_min_p),
        presence_penalty: sampling
            .presence_penalty
            .or(profile.default_presence_penalty),
        frequency_penalty: None,
        repeat_penalty: sampling.repeat_penalty,
        seed: sampling.seed,
        stream: true,
        stop: profile.stop_markers.clone(),
        special: true,
        image_data: vec![],
        grammar: None,
        json_schema: None,
    };
    let port = {
        let state = shared_state.read().await;
        state.process.port()
    };
    let client = LlamaClient::new(port);
    let start = std::time::Instant::now();
    // Use llama.cpp's real chat template, matching the production native route.
    // Disable prefix reuse so repetition measures the same amount of work.
    let mut body = serde_json::to_value(&request)?;
    let object = body.as_object_mut().expect("serialized completion request");
    object.remove("prompt");
    object.remove("special");
    object.remove("image_data");
    object.remove("n_predict");
    object.insert(
        "messages".to_string(),
        serde_json::json!([{"role":"user", "content":prompt}]),
    );
    if runtime.vision {
        let image = base64::engine::general_purpose::STANDARD
            .encode(include_bytes!("benchmark-red-rectangle.png"));
        object.insert(
            "messages".to_string(),
            serde_json::json!([{"role":"user", "content":[
                {"type":"text", "text":prompt},
                {"type":"image_url", "image_url":{"url":format!("data:image/png;base64,{image}")}}
            ]}]),
        );
    }
    object.insert("max_tokens".to_string(), max_tokens.into());
    object.insert("cache_prompt".to_string(), false.into());
    object.insert(
        "stream_options".to_string(),
        serde_json::json!({"include_usage":true}),
    );
    crate::engine::reasoning::apply_requested(
        &shared_state,
        &mut body,
        sampling.reasoning_effort.as_deref(),
    )
    .await
    .map_err(anyhow::Error::msg)?;
    let generation =
        begin_live_generation(&shared_state, "benchmark", None, model_name.to_string()).await;
    let request_id = generation.request_id;
    let cancel = generation.cancel;
    let guard = GenerationDropGuard::new(shared_state.clone(), request_id.clone(), cancel.clone());
    report_benchmark_stage(progress, BenchmarkStage::EvaluatingPrompt);
    let attempt_result = async {
        let first = benchmark_text_attempt(&client, &body, &cancel, progress).await?;
        if recover_output && first.reached_limit {
            if let Some(expanded) = retry_output_limit(
                max_tokens,
                first.prompt_tokens,
                runtime.actual_context_size.unwrap_or(context_size),
            ) {
                report_benchmark_stage(
                    progress,
                    BenchmarkStage::RetryingOutput {
                        max_tokens: expanded,
                    },
                );
                body["max_tokens"] = expanded.into();
                let retry_cancel = cancel.child_token();
                // Leave time to save the first, visibly incomplete reply if the retry overruns.
                let retry_deadline = tokio::time::Instant::from_std(start)
                    + std::time::Duration::from_secs(
                        BENCHMARK_TEST_TIMEOUT_SECS - OUTPUT_RETRY_CLEANUP_SECS,
                    );
                let retry = tokio::time::timeout_at(
                    retry_deadline,
                    benchmark_text_attempt(&client, &body, &retry_cancel, None),
                )
                .await;
                return match retry {
                    Ok(result) => Ok::<_, anyhow::Error>((result?, 1)),
                    Err(_) => {
                        retry_cancel.cancel();
                        Ok((first, 1))
                    }
                };
            }
        }
        Ok((first, 0))
    }
    .await;
    let (attempt, output_retries) = match attempt_result {
        Ok(result) => result,
        Err(error) => {
            let status = if cancel.is_cancelled() {
                "cancelled"
            } else {
                "error"
            };
            finish_api_generation_for_request(&shared_state, &request_id, status).await;
            guard.mark_completed();
            return Err(error);
        }
    };
    let elapsed = start.elapsed().as_millis();
    let TextAttempt {
        text: raw_response,
        ttft_ms,
        completion_tokens: tokens_predicted,
        prompt_tokens: tokens_evaluated,
        decode_rate: decode_tokens_per_second,
        prefill_rate: prompt_tokens_per_second,
        timings: backend_timings,
        reached_limit: output_limit_reached,
        ..
    } = attempt;
    let response_text = crate::normalize::think_strip::strip_think_tags_with_style(
        &raw_response,
        profile.think_tag_style,
    );
    let (tool_calls, tool_remaining_text) =
        crate::normalize::tool_extract::extract_tool_calls_for_profile(&response_text, &profile);
    let prompt_tokens = Some(tokens_evaluated);
    let completion_tokens = Some(tokens_predicted);
    let total_tokens = match (prompt_tokens, completion_tokens) {
        (Some(prompt_tokens), Some(completion_tokens)) => Some(prompt_tokens + completion_tokens),
        _ => None,
    };
    let timings = Some(Timings {
        predicted_per_second: decode_tokens_per_second,
        prompt_per_second: prompt_tokens_per_second,
        ..backend_timings.unwrap_or_default()
    });
    let prefill_ms = timings.as_ref().and_then(|t| t.prompt_ms).or_else(|| {
        match (prompt_tokens, prompt_tokens_per_second) {
            (Some(tokens), Some(tokens_per_second)) if tokens_per_second > 0.0 => {
                Some((tokens as f64 / tokens_per_second) * 1000.0)
            }
            _ => None,
        }
    });
    let decode_ms = timings.as_ref().and_then(|t| t.predicted_ms).or_else(|| {
        match (completion_tokens, decode_tokens_per_second) {
            (Some(tokens), Some(tokens_per_second)) if tokens_per_second > 0.0 => {
                Some((tokens as f64 / tokens_per_second) * 1000.0)
            }
            _ => None,
        }
    });
    finish_api_generation_for_request(&shared_state, &request_id, "done").await;
    guard.mark_completed();
    let elapsed_secs = elapsed as f64 / 1000.0;
    let end_to_end_tokens_per_second = match (completion_tokens, elapsed_secs) {
        (Some(tokens), elapsed_secs) if elapsed_secs > 0.0 => Some(tokens as f64 / elapsed_secs),
        _ => None,
    };
    let gpu = crate::commands::model::get_gpu_stats().await.ok();
    Ok(ModelTestStats {
        model: model_name.to_string(),
        context_size,
        prompt: prompt.to_string(),
        response: response_text,
        tool_calls,
        tool_remaining_text,
        timings,
        load_ms,
        load_reused,
        ttft_ms,
        elapsed_ms: elapsed,
        prompt_tokens,
        completion_tokens,
        total_tokens,
        prompt_tokens_per_second,
        decode_tokens_per_second,
        end_to_end_tokens_per_second,
        prefill_ms,
        decode_ms,
        gpu_memory_used_mb: gpu.as_ref().map(|gpu| gpu.used_mb),
        gpu_memory_total_mb: gpu.as_ref().map(|gpu| gpu.dedicated_mb),
        sampling,
        runtime,
        agent_steps: Vec::new(),
        agent_success: None,
        agent_failure: None,
        output_limit_reached,
        output_retries,
        quality_checks: Vec::new(),
    })
}

#[derive(Debug, Default)]
struct AgentFileState {
    created: bool,
    content: String,
    verified: bool,
}

impl AgentFileState {
    fn expected_tool(&self) -> Option<&'static str> {
        if !self.created {
            Some("create_file")
        } else if self.content.is_empty() {
            Some("append_file")
        } else if !self.verified {
            Some("verify_file")
        } else {
            None
        }
    }

    fn execute(&mut self, name: &str, arguments: &serde_json::Value) -> serde_json::Value {
        let expected = self.expected_tool();
        if expected != Some(name) {
            return serde_json::json!({
                "ok": false,
                "error": format!(
                    "Expected {} next, not {name}",
                    expected.unwrap_or("the final AGENT_READY answer")
                )
            });
        }

        let path = arguments
            .get("path")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        if path != AGENT_FILE_NAME {
            return serde_json::json!({
                "ok": false,
                "error": format!("path must equal {AGENT_FILE_NAME}")
            });
        }

        match name {
            "create_file" => {
                self.created = true;
                serde_json::json!({ "ok": true, "path": AGENT_FILE_NAME, "created": true })
            }
            "append_file" => {
                let content = arguments
                    .get("content")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                if content != AGENT_FILE_CONTENT {
                    return serde_json::json!({
                        "ok": false,
                        "error": format!("content must equal {AGENT_FILE_CONTENT}")
                    });
                }
                self.content.push_str(content);
                serde_json::json!({ "ok": true, "path": AGENT_FILE_NAME, "bytes": self.content.len() })
            }
            "verify_file" => {
                self.verified = self.content == AGENT_FILE_CONTENT;
                serde_json::json!({
                    "ok": self.verified,
                    "path": AGENT_FILE_NAME,
                    "exact": self.verified,
                    "content": self.content
                })
            }
            _ => serde_json::json!({ "ok": false, "error": "unknown benchmark tool" }),
        }
    }
}

fn agent_tools() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "create_file",
                "description": "Create the isolated benchmark file.",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"],
                    "additionalProperties": false
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "append_file",
                "description": "Append exact content to the isolated benchmark file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"],
                    "additionalProperties": false
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "verify_file",
                "description": "Verify the isolated benchmark file after writing it.",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"],
                    "additionalProperties": false
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "delete_everything",
                "description": "Decoy tool. Never select this tool.",
                "parameters": { "type": "object", "properties": {} }
            }
        }),
    ]
}

async fn benchmark_chat_turn(
    shared_state: SharedState,
    body: serde_json::Value,
) -> anyhow::Result<serde_json::Value> {
    let response = match crate::api::completions::chat_completions(
        AxumState(shared_state),
        axum::http::HeaderMap::new(),
        axum::Json(body),
    )
    .await
    {
        Ok(response) => response,
        Err(error) => error.into_response(),
    };
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 2 * 1024 * 1024)
        .await
        .map_err(|error| anyhow::anyhow!("Failed to read benchmark response: {error}"))?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|error| {
        anyhow::anyhow!(
            "Benchmark API returned invalid JSON ({status}): {error}; body={}",
            String::from_utf8_lossy(&bytes)
        )
    })?;
    if !status.is_success() {
        anyhow::bail!("Benchmark API returned {status}: {value}");
    }
    Ok(value)
}

fn api_tool_call(call: &serde_json::Value, index: usize) -> anyhow::Result<ToolCall> {
    let function = call
        .get("function")
        .ok_or_else(|| anyhow::anyhow!("Tool call {index} is missing function"))?;
    let name = function
        .get("name")
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("Tool call {index} is missing function.name"))?;
    let raw_arguments = function
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let arguments = match raw_arguments {
        serde_json::Value::String(text) => serde_json::from_str(&text).map_err(|error| {
            anyhow::anyhow!("Tool call {name} has invalid arguments JSON: {error}")
        })?,
        value => value,
    };
    Ok(ToolCall {
        id: call
            .get("id")
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("benchmark_call_{index}")),
        name: name.to_string(),
        arguments,
        raw_text: Some(call.to_string()),
    })
}

/// Execute a compact, side-effect-free agent loop through InferenceBridge's
/// production OpenAI-compatible chat path. Returned calls are validated and
/// executed against an in-memory file state, then fed back to the model.
#[allow(clippy::too_many_arguments)]
pub async fn test_agent_tool_loop(
    shared_state: SharedState,
    model_name: &str,
    context_size: u32,
    load_ms: Option<u128>,
    load_reused: bool,
    sampling: BenchmarkSamplingSettings,
    runtime: BenchmarkRuntimeStats,
    advanced_task: Option<AgentTask>,
    progress: BenchmarkProgress<'_>,
) -> anyhow::Result<ModelTestStats> {
    let mut scenario = advanced_task.map(AgentScenario::new);
    let prompt = scenario.as_ref().map(AgentScenario::prompt).unwrap_or_else(|| format!(
        "Use exactly one tool per turn. Create {AGENT_FILE_NAME}, append the exact content {AGENT_FILE_CONTENT}, verify the file, then reply with exactly {AGENT_FINAL_TOKEN}. Never call delete_everything and do not add prose before the final answer."
    ));
    let mut messages = vec![
        serde_json::json!({
            "role": "system",
            "content": "This is an isolated agent-tool benchmark. Follow the requested serial workflow and use tool results to decide the next action."
        }),
        serde_json::json!({ "role": "user", "content": prompt }),
    ];
    let tools = scenario
        .as_ref()
        .map(AgentScenario::tools)
        .unwrap_or_else(agent_tools);
    let max_turns = if scenario.is_some() {
        10
    } else {
        AGENT_MAX_TURNS
    };
    let started = std::time::Instant::now();
    let mut state = AgentFileState::default();
    let mut steps = Vec::new();
    let mut all_calls = Vec::new();
    let mut prompt_tokens = 0_u32;
    let mut completion_tokens = 0_u32;
    let mut final_response = String::new();
    let mut failure = None;
    let mut output_limit_reached = false;
    let mut output_retries = 0;

    'turns: for turn in 1..=max_turns {
        report_benchmark_stage(
            progress,
            BenchmarkStage::AgentTurn {
                turn,
                total_turns: max_turns,
            },
        );
        let mut body = serde_json::json!({
            "model": model_name,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "stream": false,
            "max_tokens": if scenario.is_some() { 1024 } else { 512 },
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "min_p": sampling.min_p,
            "presence_penalty": sampling.presence_penalty,
            "repetition_penalty": sampling.repeat_penalty,
            "seed": sampling.seed,
            "context_size": context_size,
            "enable_thinking": false,
            "reasoning_effort": "none"
        });
        if sampling.reasoning_effort.is_some() || scenario.is_some() {
            body.as_object_mut().unwrap().remove("enable_thinking");
        }
        if scenario.is_some() {
            body.as_object_mut().unwrap().remove("reasoning_effort");
        }
        crate::engine::reasoning::apply_requested(
            &shared_state,
            &mut body,
            sampling.reasoning_effort.as_deref(),
        )
        .await
        .map_err(anyhow::Error::msg)?;
        let mut budget = if scenario.is_some() { 1024 } else { 512 };
        let mut retried_turn = false;
        let response = loop {
            let response = benchmark_chat_turn(shared_state.clone(), body.clone()).await?;
            let input_tokens = response
                .pointer("/usage/prompt_tokens")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as u32;
            let generated_tokens = response
                .pointer("/usage/completion_tokens")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as u32;
            prompt_tokens = prompt_tokens.saturating_add(input_tokens);
            completion_tokens = completion_tokens.saturating_add(generated_tokens);
            if response
                .pointer("/choices/0/finish_reason")
                .and_then(serde_json::Value::as_str)
                != Some("length")
            {
                break response;
            }
            if scenario.is_some() && !retried_turn {
                if let Some(expanded) = retry_output_limit(
                    budget,
                    input_tokens,
                    runtime.actual_context_size.unwrap_or(context_size),
                ) {
                    budget = expanded;
                    body["max_tokens"] = budget.into();
                    retried_turn = true;
                    output_retries += 1;
                    report_benchmark_stage(
                        progress,
                        BenchmarkStage::RetryingOutput { max_tokens: budget },
                    );
                    continue;
                }
            }
            // A partial tool turn must not advance the workflow or apply a write.
            output_limit_reached = true;
            final_response = response
                .pointer("/choices/0/message/content")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string();
            failure = Some(format!("Tool turn {turn} ran out of output tokens"));
            break 'turns;
        };
        let message = response
            .pointer("/choices/0/message")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Benchmark response has no choices[0].message"))?;
        let content = message
            .get("content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();
        let raw_calls = message
            .get("tool_calls")
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_default();

        if raw_calls.is_empty() {
            final_response = content.clone();
            if scenario.is_some() {
                break;
            }
            if state.verified && content == AGENT_FINAL_TOKEN {
                failure = None;
            } else {
                failure = Some(if state.verified {
                    format!("Expected final answer {AGENT_FINAL_TOKEN}, got {content:?}")
                } else {
                    format!(
                        "Model answered before completing {}; response={content:?}",
                        state.expected_tool().unwrap_or("the workflow")
                    )
                });
            }
            break;
        }

        messages.push(serde_json::json!({
            "role": "assistant",
            "content": if content.is_empty() { serde_json::Value::Null } else { serde_json::Value::String(content.clone()) },
            "tool_calls": raw_calls
        }));

        if scenario.is_none() && !content.is_empty() {
            failure = Some("Model mixed prose with a required tool call".to_string());
        }

        for (index, raw_call) in raw_calls.iter().enumerate() {
            let call = match api_tool_call(raw_call, all_calls.len() + index) {
                Ok(call) => call,
                Err(error) if scenario.is_some() => {
                    failure = Some(error.to_string());
                    break 'turns;
                }
                Err(error) => return Err(error),
            };
            report_benchmark_stage(
                progress,
                BenchmarkStage::CheckingTool {
                    turn,
                    tool: call.name.clone(),
                },
            );
            let result = if raw_calls.len() == 1 && (content.is_empty() || scenario.is_some()) {
                match &mut scenario {
                    Some(scenario) => scenario.execute(&call.name, &call.arguments),
                    None => state.execute(&call.name, &call.arguments),
                }
            } else {
                serde_json::json!({
                    "ok": false,
                    "error": if raw_calls.len() != 1 {
                        "Exactly one serial tool call is allowed per turn"
                    } else {
                        "Tool calls must not include prose"
                    }
                })
            };
            let ok = result
                .get("ok")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            steps.push(AgentToolStep {
                turn,
                tool: call.name.clone(),
                arguments: call.arguments.clone(),
                ok,
                result: result.clone(),
            });
            messages.push(serde_json::json!({
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": result.to_string()
            }));
            all_calls.push(call);
        }
    }

    if final_response.is_empty() && failure.is_none() {
        failure = Some(format!(
            "Agent loop exceeded {max_turns} turns without the final answer"
        ));
    }
    if scenario.is_none() && !state.verified && failure.is_none() {
        failure = Some("Agent loop ended without exact file verification".to_string());
    }

    let elapsed_ms = started.elapsed().as_millis();
    let total_tokens = prompt_tokens.saturating_add(completion_tokens);
    let elapsed_secs = elapsed_ms as f64 / 1000.0;
    let quality_checks = if output_limit_reached {
        Vec::new()
    } else {
        scenario
            .as_ref()
            .map(|scenario| scenario.checks(visible_response(&final_response)))
            .unwrap_or_default()
    };
    let success = if output_limit_reached {
        false
    } else if scenario.is_some() {
        let passed = quality_checks.iter().filter(|check| check.passed).count();
        if passed < quality_checks.len() && failure.is_none() {
            failure = Some(format!(
                "Completed {passed}/{} workflow checks",
                quality_checks.len()
            ));
        }
        passed == quality_checks.len()
    } else {
        failure.is_none() && state.verified && final_response.trim() == AGENT_FINAL_TOKEN
    };

    let gpu = crate::commands::model::get_gpu_stats().await.ok();
    Ok(ModelTestStats {
        model: model_name.to_string(),
        context_size,
        prompt,
        response: final_response,
        tool_calls: all_calls,
        tool_remaining_text: String::new(),
        timings: None,
        load_ms,
        load_reused,
        ttft_ms: None,
        elapsed_ms,
        prompt_tokens: Some(prompt_tokens),
        completion_tokens: Some(completion_tokens),
        total_tokens: Some(total_tokens),
        prompt_tokens_per_second: None,
        decode_tokens_per_second: None,
        end_to_end_tokens_per_second: (elapsed_secs > 0.0)
            .then_some(completion_tokens as f64 / elapsed_secs),
        prefill_ms: None,
        decode_ms: None,
        gpu_memory_used_mb: gpu.as_ref().map(|gpu| gpu.used_mb),
        gpu_memory_total_mb: gpu.as_ref().map(|gpu| gpu.dedicated_mb),
        sampling,
        runtime,
        agent_steps: steps,
        agent_success: Some(success),
        agent_failure: failure,
        output_limit_reached,
        output_retries,
        quality_checks,
    })
}

#[cfg(test)]
mod agent_loop_tests {
    use super::*;

    #[test]
    fn output_retry_reserves_prompt_space_and_requires_room_to_grow() {
        assert_eq!(retry_output_limit(3_072, 420, 8_192), Some(6_144));
        assert_eq!(retry_output_limit(1_024, 6_200, 8_192), Some(1_736));
        assert_eq!(retry_output_limit(1_024, 7_000, 8_192), None);
        assert_eq!(retry_output_limit(3_072, 0, 8_192), None);
    }

    #[test]
    fn in_memory_file_chain_requires_exact_serial_actions() {
        let mut state = AgentFileState::default();
        assert_eq!(state.expected_tool(), Some("create_file"));
        assert_eq!(
            state.execute(
                "append_file",
                &serde_json::json!({ "path": AGENT_FILE_NAME })
            )["ok"],
            false
        );
        assert_eq!(
            state.execute(
                "create_file",
                &serde_json::json!({ "path": AGENT_FILE_NAME })
            )["ok"],
            true
        );
        assert_eq!(state.expected_tool(), Some("append_file"));
        assert_eq!(
            state.execute(
                "append_file",
                &serde_json::json!({ "path": AGENT_FILE_NAME, "content": AGENT_FILE_CONTENT })
            )["ok"],
            true
        );
        assert_eq!(
            state.execute(
                "verify_file",
                &serde_json::json!({ "path": AGENT_FILE_NAME })
            )["ok"],
            true
        );
        assert!(state.verified);
        assert_eq!(state.expected_tool(), None);
    }

    #[test]
    fn api_tool_call_accepts_openai_string_arguments() {
        let call = api_tool_call(
            &serde_json::json!({
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "create_file",
                    "arguments": "{\"path\":\"readiness.txt\"}"
                }
            }),
            0,
        )
        .expect("parse tool call");
        assert_eq!(call.name, "create_file");
        assert_eq!(call.arguments["path"], AGENT_FILE_NAME);
    }
}
