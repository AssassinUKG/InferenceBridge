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
pub async fn respond_desktop_tool_approval(
    state: tauri::State<'_, SharedState>,
    app: tauri::AppHandle,
    request_id: String,
    approved: bool,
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
            &serde_json::json!({ "status": status }).to_string(),
        )
        .map_err(|error| error.to_string())?;
    }
    let _ = app.emit("session-messages-changed", session_id);
    pending.respond(approved)
}
