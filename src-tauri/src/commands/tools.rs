use crate::config::DesktopToolsConfig;
use crate::state::SharedState;
use tauri::Emitter;

#[tauri::command]
pub async fn get_desktop_tool_settings(
    state: tauri::State<'_, SharedState>,
) -> Result<DesktopToolsConfig, String> {
    Ok(state.read().await.config.desktop_tools.clone())
}

#[tauri::command]
pub async fn update_desktop_tool_settings(
    state: tauri::State<'_, SharedState>,
    settings: DesktopToolsConfig,
) -> Result<DesktopToolsConfig, String> {
    let settings = crate::desktop_tools::normalize_settings(settings)?;
    let mut shared = state.write().await;
    shared.config.desktop_tools = settings.clone();
    shared
        .config
        .save()
        .map_err(|error| format!("Failed to save tool settings: {error}"))?;
    Ok(settings)
}

#[tauri::command]
pub async fn get_session_desktop_tool_settings(
    state: tauri::State<'_, SharedState>,
    session_id: String,
) -> Result<Option<DesktopToolsConfig>, String> {
    let shared = state.read().await;
    let raw = shared
        .session_db
        .lock()
        .map_err(|error| error.to_string())?
        .session_tool_policy_override(&session_id)
        .map_err(|error| error.to_string())?;
    raw.map(|value| {
        serde_json::from_str::<DesktopToolsConfig>(&value)
            .map_err(|error| format!("Invalid saved chat tool policy: {error}"))
            .and_then(|settings| {
                crate::desktop_tools::merge_session_settings(
                    &shared.config.desktop_tools,
                    Some(settings),
                )
            })
    })
    .transpose()
}

#[tauri::command]
pub async fn update_session_desktop_tool_settings(
    state: tauri::State<'_, SharedState>,
    session_id: String,
    settings: Option<DesktopToolsConfig>,
) -> Result<Option<DesktopToolsConfig>, String> {
    let shared = state.read().await;
    let stored = settings
        .map(crate::desktop_tools::session_settings_for_storage)
        .transpose()?;
    let serialized = stored
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(|error| format!("Could not serialize chat tool policy: {error}"))?;
    shared
        .session_db
        .lock()
        .map_err(|error| error.to_string())?
        .set_session_tool_policy_override(&session_id, serialized.as_deref())
        .map_err(|error| error.to_string())?;
    stored
        .map(|settings| {
            crate::desktop_tools::merge_session_settings(
                &shared.config.desktop_tools,
                Some(settings),
            )
        })
        .transpose()
}

#[tauri::command]
pub async fn list_desktop_tool_audit(
    state: tauri::State<'_, SharedState>,
    query: Option<String>,
    limit: Option<u32>,
) -> Result<Vec<crate::session::db::ToolAuditInfo>, String> {
    let shared = state.read().await;
    let db = shared
        .session_db
        .lock()
        .map_err(|error| error.to_string())?;
    db.list_tool_audit(query.as_deref(), limit.unwrap_or(200))
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn clear_desktop_tool_audit(state: tauri::State<'_, SharedState>) -> Result<u64, String> {
    let shared = state.read().await;
    let db = shared
        .session_db
        .lock()
        .map_err(|error| error.to_string())?;
    db.clear_tool_audit_view()
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn inspect_mcp_server_tools(
    server: crate::config::McpServerConfig,
    timeout_seconds: u64,
) -> Result<Vec<crate::desktop_tools::McpToolDescriptor>, String> {
    crate::desktop_tools::discover_mcp_server_tools(&server, timeout_seconds).await
}

#[tauri::command]
pub async fn respond_desktop_tool_approval(
    state: tauri::State<'_, SharedState>,
    app: tauri::AppHandle,
    request_id: String,
    approved: bool,
    selected_hunks: Option<Vec<usize>>,
) -> Result<(), String> {
    let pending = crate::desktop_tools::take_approval(&request_id)?;
    let session_id = pending.session_id().to_string();
    let call_id = pending.call_id().to_string();
    {
        let shared = state.read().await;
        let db = shared
            .session_db
            .lock()
            .map_err(|error| error.to_string())?;
        let status = if approved { "approved" } else { "rejected" };
        db.update_tool_call_result_by_call_id(
            &session_id,
            &call_id,
            &serde_json::json!({
                "status": status,
                "selected_hunks": selected_hunks,
            })
            .to_string(),
        )
        .map_err(|error| error.to_string())?;
    }
    let _ = app.emit("session-messages-changed", session_id);
    pending.respond(approved, selected_hunks)
}
