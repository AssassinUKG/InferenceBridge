//! Local inspection/recovery. Regression replay talks only to inference and
//! substitutes recorded tool results; it never calls a tool executor.
use crate::session::workflows::{TimelineEvent, WorkflowActionInfo, WorkflowInfo};
use crate::state::SharedState;
use serde_json::{json, Value};
use tauri::State;

#[tauri::command]
pub async fn list_tool_workflows(
    state: State<'_, SharedState>,
    refresh_verification: Option<bool>,
) -> Result<Vec<WorkflowInfo>, String> {
    if refresh_verification.unwrap_or(false) {
        tokio::task::spawn_blocking(|| {
            let db = crate::session::db::SessionDb::open()?;
            db.refresh_workspace_verification()
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    }
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.list_workflows().map_err(|e| e.to_string())
}
#[tauri::command]
pub async fn list_workflow_actions(
    state: State<'_, SharedState>,
    id: String,
) -> Result<Vec<WorkflowActionInfo>, String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.workflow_actions(&id).map_err(|e| e.to_string())
}
#[tauri::command]
pub async fn end_tool_workflow(
    state: State<'_, SharedState>,
    id: String,
    revision: u64,
) -> Result<(), String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.end_workflow(&id, revision).map_err(|e| e.to_string())
}
#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn review_workflow_action(
    state: State<'_, SharedState>,
    id: String,
    revision: u64,
    turn: u32,
    ordinal: u32,
    not_run: bool,
    result: Option<String>,
    success: Option<bool>,
) -> Result<(), String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.resolve_uncertain_action(
        &id,
        revision,
        turn,
        ordinal,
        not_run,
        result,
        success.unwrap_or(false),
    )
    .map_err(|e| e.to_string())
}
#[tauri::command]
pub async fn get_timeline_warning(state: State<'_, SharedState>) -> Result<Option<String>, String> {
    Ok(state.read().await.timeline.warning())
}
#[tauri::command]
pub async fn list_request_timelines(state: State<'_, SharedState>) -> Result<Vec<Value>, String> {
    let s = state.read().await;
    s.with_flushed_session_db(|db| db.recent_timeline_requests())?
        .map_err(|e| e.to_string())
}
#[tauri::command]
pub async fn get_request_timeline(
    state: State<'_, SharedState>,
    id: String,
) -> Result<Vec<TimelineEvent>, String> {
    let s = state.read().await;
    s.with_flushed_session_db(|db| db.request_timeline(&id))?
        .map_err(|e| e.to_string())
}

pub fn export_case(id: &str, events: &[TimelineEvent]) -> Value {
    let mut blockers = Vec::new();
    let mut request = events
        .iter()
        .find(|e| e.kind == "request_input")
        .map(|e| e.data["body"].clone())
        .unwrap_or(Value::Null);
    if !request.is_object() {
        blockers.push("The original native request was not recorded".to_string());
    }
    if request["messages"].as_array().is_none() {
        blockers.push("Only native chat requests can be replayed".into());
    }
    let model = events
        .iter()
        .find(|e| e.kind == "request_started")
        .map(|e| e.data["model"].clone())
        .unwrap_or(Value::Null);
    if request.is_object() {
        request["model"] = model;
    }
    let mut turns = std::collections::BTreeMap::<u64, Vec<Value>>::new();
    for intent in events.iter().filter(|e| e.kind == "tool_intent") {
        let result = events.iter().find(|e| {
            matches!(e.kind.as_str(), "tool_completed" | "tool_result_verified")
                && e.data["turn"] == intent.data["turn"]
                && e.data["ordinal"] == intent.data["ordinal"]
        });
        if let Some(result) = result {
            if result.data["has_images"] == true {
                blockers.push("Tool images require explicit fixture artifacts".into());
            }
            turns.entry(intent.data["turn"].as_u64().unwrap_or(0)).or_default().push(json!({"name":intent.data["name"],"arguments":intent.data["arguments"],"result":result.data["model_content"]}));
        } else {
            blockers.push("A tool action has no committed result".into());
        }
    }
    let payload = json!({"request":request,"turns":turns.into_values().collect::<Vec<_>>()});
    if has_incomplete_input(&payload) {
        blockers.push(
            "A credential, media block or oversized input was omitted; supply a reviewed fixture"
                .into(),
        );
    }
    json!({"schema_version":1,"kind":"inferencebridge.regression_case","source_request_id":id,"request":payload["request"],"turns":payload["turns"],
        "assertions":{"final_contains":[]},"replayable":blockers.is_empty(),"blockers":blockers,
        "scope":"Recorded tool sequence and explicit final-answer checks. Tools are simulated; this does not re-execute their real effects."})
}

fn has_incomplete_input(value: &Value) -> bool {
    match value {
        Value::String(s) => [
            "[redacted credential]",
            "[base64 media omitted:",
            "more characters omitted]",
            "more items omitted]",
            "[nested data omitted]",
            "[request preview truncated",
        ]
        .iter()
        .any(|m| s.contains(m)),
        Value::Array(a) => a.iter().any(has_incomplete_input),
        Value::Object(o) => o.iter().any(|(key, v)| {
            matches!(key.as_str(), "image_url" | "input_audio" | "audio_url")
                || has_incomplete_input(v)
        }),
        _ => false,
    }
}

#[tauri::command]
pub async fn export_request_regression(
    state: State<'_, SharedState>,
    id: String,
) -> Result<Value, String> {
    let s = state.read().await;
    let events = s
        .with_flushed_session_db(|db| db.request_timeline(&id))?
        .map_err(|e| e.to_string())?;
    Ok(export_case(&id, &events))
}

fn check_calls(expected: &[Value], message: &Value) -> Result<(), String> {
    if message
        .get("tool_calls")
        .is_some_and(|calls| !calls.is_null() && !calls.is_array())
    {
        return Err("Model returned malformed tool_calls; regression did not pass".into());
    }
    let calls = message["tool_calls"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if calls.len() != expected.len() {
        return Err(format!(
            "Expected {} fixture tool calls, model requested {}",
            expected.len(),
            calls.len()
        ));
    }
    for (fixture, call) in expected.iter().zip(calls) {
        let args = call["function"]["arguments"]
            .as_str()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .unwrap_or_else(|| call["function"]["arguments"].clone());
        if call["function"]["name"] != fixture["name"] || args != fixture["arguments"] {
            return Err(
                "Model tool call differs from the recorded fixture; no real tool was executed"
                    .into(),
            );
        }
    }
    Ok(())
}

fn validate_assertions(case: &Value) -> Result<(), String> {
    if let Some(checks) = case.pointer("/assertions/final_contains") {
        if checks.as_array().is_none_or(|items| {
            items.len() > 32
                || items
                    .iter()
                    .any(|item| item.as_str().is_none_or(|text| text.len() > 4096))
        }) {
            return Err("final_contains must be an array of at most 32 text assertions".into());
        }
    }
    Ok(())
}

#[tauri::command]
pub async fn replay_request_regression(
    state: State<'_, SharedState>,
    case: Value,
) -> Result<Value, String> {
    if case["schema_version"] != 1
        || case["kind"] != "inferencebridge.regression_case"
        || has_incomplete_input(&case)
    {
        return Err("Invalid or incomplete regression fixture".into());
    }
    if serde_json::to_vec(&case).map_err(|e| e.to_string())?.len() > 1024 * 1024 {
        return Err("Regression fixture exceeds 1 MiB".into());
    }
    validate_assertions(&case)?;
    let turns = case["turns"]
        .as_array()
        .ok_or("Fixture turns must be an array")?;
    if turns.len() > 32
        || turns.iter().any(|turn| {
            turn.as_array().is_none_or(|calls| {
                calls.is_empty()
                    || calls.len() > 32
                    || calls.iter().any(|call| {
                        call["result"].as_str().is_none()
                            || call["name"].as_str().is_none_or(|name| name.is_empty())
                            || !call["arguments"].is_object()
                    })
            })
        })
    {
        return Err("Invalid fixture tool results or too many turns".into());
    }
    let mut body = case["request"].clone();
    let mut messages = body["messages"]
        .as_array()
        .cloned()
        .ok_or("Fixture must contain native messages")?;
    if messages.is_empty()
        || messages.iter().any(|message| {
            message["content"].as_array().is_some_and(|parts| {
                parts
                    .iter()
                    .any(|part| part["type"] != "text" || part["text"].as_str().is_none())
            })
        })
    {
        return Err("Regression replay requires text-only native messages; use explicit text fixtures for media".into());
    }
    let (port, model, scheduler) = {
        let s = state.read().await;
        if !s.generation_cancels.is_empty() {
            return Err("Finish active inference before replaying a regression".into());
        }
        let model = s
            .loaded_model
            .clone()
            .ok_or("Load the fixture's model first")?;
        if body["model"].as_str() != Some(model.as_str()) {
            return Err("Load the fixture's original model before replaying".into());
        }
        (s.process.port(), model, s.request_scheduler.clone())
    };
    if body["max_tokens"].as_u64().is_some_and(|n| n > 8192) {
        return Err("Regression output is limited to 8192 tokens per turn".into());
    }
    body["max_tokens"] = body["max_tokens"].as_u64().unwrap_or(512).into();
    body["stream"] = false.into();
    body["cache_prompt"] = false.into();
    let generation =
        crate::state::begin_live_generation(state.inner(), "regression-replay", None, model).await;
    let guard = crate::state::GenerationDropGuard::new(
        state.inner().clone(),
        generation.request_id.clone(),
        generation.cancel.clone(),
    );
    let result=async {
        let _permit=tokio::select! { p=scheduler.acquire()=>p,_=generation.cancel.cancelled()=>return Err("Regression cancelled".into()) };
        let client=crate::engine::client::LlamaClient::new(port);
        let started=std::time::Instant::now();
        for turn in 0..=turns.len() {
            body["messages"]=Value::Array(messages.clone());
            let response=tokio::select! {
                _=generation.cancel.cancelled()=>return Err("Regression cancelled".into()),
                response=tokio::time::timeout(std::time::Duration::from_secs(120),client.chat_completion_response(&body))=>response.map_err(|_|"Regression inference timed out")?.map_err(|e|e.to_string())?
            };
            if !response.status().is_success() {return Err(format!("Regression inference returned {}",response.status()));}
            let response:Value=tokio::select! { _=generation.cancel.cancelled()=>return Err("Regression cancelled".into()),r=tokio::time::timeout(std::time::Duration::from_secs(120),response.json())=>r.map_err(|_|"Regression response stalled")?.map_err(|e|e.to_string())? };
            let message=response.pointer("/choices/0/message").ok_or("Model returned no regression message")?;
            if let Some(fixtures)=turns.get(turn) {
                let fixtures=fixtures.as_array().unwrap();check_calls(fixtures,message)?;
                messages.push(message.clone());
                body["tool_choice"]=json!("auto");
                for (fixture,call) in fixtures.iter().zip(message["tool_calls"].as_array().unwrap()) {
                    messages.push(json!({"role":"tool","tool_call_id":call["id"],"name":fixture["name"],"content":fixture["result"]}));
                }
            } else {
                check_calls(&[],message)?;
                let answer=message["content"].as_str().filter(|text|!text.trim().is_empty()).ok_or("Regression returned no final answer")?;
                if let Some(checks)=case.pointer("/assertions/final_contains").and_then(Value::as_array) {for check in checks {let text=check.as_str().ok_or("Invalid final_contains assertion")?;if !answer.contains(text){return Err(format!("Final answer did not contain {text:?}"));}}}
                return Ok(json!({"passed":true,"turns":turn+1,"elapsed_ms":started.elapsed().as_millis(),"answer":answer,"real_tools_executed":0}));
            }
        }
        Err("Regression did not finish within its recorded turns".into())
    }.await;
    crate::state::finish_generation_for_request(
        state.inner(),
        &generation.request_id,
        if result.is_ok() { "completed" } else { "error" },
    )
    .await;
    guard.mark_completed();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn malformed_assertions_and_tool_payloads_cannot_be_reported_as_passed() {
        assert!(
            validate_assertions(&json!({"assertions":{"final_contains":"not-an-array"}})).is_err()
        );
        assert!(validate_assertions(&json!({"assertions":{"final_contains":["READY"]}})).is_ok());
        assert!(check_calls(&[], &json!({"content":"answer","tool_calls":"malformed"})).is_err());
    }
    #[test]
    fn regression_rejects_tool_drift_and_missing_media() {
        let fixtures = vec![
            json!({"name":"write_file","arguments":{"path":"a","content":"one"},"result":"ok"}),
        ];
        let message = json!({"tool_calls":[{"function":{"name":"write_file","arguments":"{\"content\":\"one\",\"path\":\"a\"}"}}]});
        assert!(check_calls(&fixtures, &message).is_ok());
        assert!(check_calls(&[], &message).is_err());
        assert!(has_incomplete_input(
            &json!({"image_url":{"url":"https://example.com/image"}})
        ));
        assert!(has_incomplete_input(
            &json!({"api_key":"[redacted credential]"})
        ));
    }
}
