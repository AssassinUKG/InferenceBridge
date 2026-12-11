//! Tauri commands for session management.

use crate::session::db::{SavedPromptInfo, SessionInfo};
use crate::state::SharedState;

#[tauri::command]
pub async fn create_session(
    state: tauri::State<'_, SharedState>,
    name: String,
) -> Result<String, String> {
    // The frontend-supplied name is only a display hint. Allocate the final
    // count-based title atomically in the database so rapid creates and stale
    // UI state cannot produce gaps or duplicates.
    let _ = name;
    let s = state.read().await;
    let model_id = s.loaded_model.as_deref();
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.create_automatic_session(model_id)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn list_sessions(
    state: tauri::State<'_, SharedState>,
) -> Result<Vec<SessionInfo>, String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.list_sessions().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn search_sessions(
    state: tauri::State<'_, SharedState>,
    query: String,
) -> Result<Vec<SessionInfo>, String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.search_sessions(&query).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_session(
    state: tauri::State<'_, SharedState>,
    session_id: String,
) -> Result<(), String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.delete_session(&session_id).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn rename_session(
    state: tauri::State<'_, SharedState>,
    session_id: String,
    name: String,
) -> Result<(), String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.rename_session(&session_id, &name)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_session_pinned(
    state: tauri::State<'_, SharedState>,
    session_id: String,
    pinned: bool,
) -> Result<(), String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.set_session_pinned(&session_id, pinned)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_session_messages(
    state: tauri::State<'_, SharedState>,
    session_id: String,
) -> Result<Vec<crate::session::workflows::ChatMessageInfo>, String> {
    let s = state.read().await;
    // Turn usage reads request_timeline; persist queued events first.
    s.with_flushed_session_db(|db| db.get_chat_messages(&session_id))?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_message(
    state: tauri::State<'_, SharedState>,
    session_id: String,
    message_id: i64,
) -> Result<(), String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.delete_message(&session_id, message_id)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn truncate_messages_from(
    state: tauri::State<'_, SharedState>,
    session_id: String,
    message_id: i64,
) -> Result<(), String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.truncate_messages_from(&session_id, message_id)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_session_system_prompt(
    state: tauri::State<'_, SharedState>,
    session_id: String,
    content: Option<String>,
) -> Result<(), String> {
    let s = state.read().await;
    let app_handle = s.app_handle.clone();
    {
        let db = s.session_db.lock().map_err(|e| e.to_string())?;
        db.set_session_system_prompt(&session_id, content.as_deref())
            .map_err(|e| e.to_string())?;
    }
    drop(s);
    if let Some(handle) = app_handle {
        use tauri::Emitter;
        let _ = handle.emit("session-messages-changed", session_id);
    }
    Ok(())
}

#[tauri::command]
pub async fn list_saved_prompts(
    state: tauri::State<'_, SharedState>,
) -> Result<Vec<SavedPromptInfo>, String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.list_saved_prompts().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn save_prompt(
    state: tauri::State<'_, SharedState>,
    id: Option<String>,
    name: String,
    content: String,
) -> Result<String, String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.save_prompt(id.as_deref(), &name, &content)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_saved_prompt(
    state: tauri::State<'_, SharedState>,
    id: String,
) -> Result<(), String> {
    let s = state.read().await;
    let db = s.session_db.lock().map_err(|e| e.to_string())?;
    db.delete_saved_prompt(&id).map_err(|e| e.to_string())
}
