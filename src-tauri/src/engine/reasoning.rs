//! Native template effort controls. Never invent levels a template ignores.
use crate::{engine::client::LlamaClient, state::SharedState};
use serde_json::{json, Value};

pub const EFFORTS: [&str; 5] = ["none", "low", "medium", "high", "xhigh"];

pub fn validate(effort: &str) -> Result<&str, String> {
    if EFFORTS.contains(&effort) {
        Ok(effort)
    } else {
        Err(format!(
            "Invalid reasoning effort {effort:?}; expected none, low, medium, high, or xhigh"
        ))
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ReasoningCapabilities {
    pub model: String,
    pub levels: Vec<String>,
}

pub async fn capabilities(shared: &SharedState) -> Result<ReasoningCapabilities, String> {
    let (model, port, native) = {
        let state = shared.read().await;
        let model = state.loaded_model.clone().ok_or("No model loaded")?;
        // The desktop native chat route currently supports Qwen3.5 and descendants.
        let native = state.effective_profile_for_model(&model).family
            == crate::models::profiles::ModelFamily::Qwen3_5;
        (model, state.process.port(), native)
    };
    let props = LlamaClient::new(port)
        .get_props()
        .await
        .map_err(|error| error.to_string())?;
    let mut levels = vec!["none".to_string()];
    if native {
        if let Some(advertised) = props
            .chat_template_caps
            .get("reasoning_effort_levels")
            .and_then(Value::as_array)
        {
            for effort in EFFORTS.iter().skip(1) {
                if advertised
                    .iter()
                    .any(|value| value.as_str() == Some(effort))
                {
                    levels.push((*effort).to_string());
                }
            }
        }
    }
    Ok(ReasoningCapabilities { model, levels })
}

pub fn apply(body: &mut Value, effort: &str, levels: &[String]) -> Result<(), String> {
    validate(effort)?;
    if !levels.iter().any(|level| level == effort) {
        return Err(format!(
            "Unsupported reasoning effort: {effort}. This template supports {}",
            levels.join(", ")
        ));
    }
    body["reasoning_effort"] = json!(effort);
    if !body
        .get("chat_template_kwargs")
        .is_some_and(Value::is_object)
    {
        body["chat_template_kwargs"] = json!({});
    }
    // Non-none effort alone does not override a launch-time --reasoning off.
    body["chat_template_kwargs"]["enable_thinking"] = json!(effort != "none");
    Ok(())
}

pub async fn apply_requested(
    shared: &SharedState,
    body: &mut Value,
    effort: Option<&str>,
) -> Result<(), String> {
    if let Some(effort) = effort.filter(|effort| !effort.is_empty()) {
        let caps = capabilities(shared).await?;
        apply(body, effort, &caps.levels)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn effort_overrides_launch_off_and_preserves_other_template_options() {
        let mut body = json!({"chat_template_kwargs":{"enable_thinking":false,"other":42}});
        apply(&mut body, "xhigh", &["none".into(), "xhigh".into()]).unwrap();
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(body["chat_template_kwargs"]["other"], 42);
        apply(&mut body, "none", &["none".into()]).unwrap();
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    }
    #[test]
    fn ignored_and_unknown_efforts_are_rejected() {
        let mut body = json!({});
        assert!(apply(&mut body, "high", &["none".into(), "medium".into()]).is_err());
        assert!(validate("max").is_err());
    }
}
