use crate::engine::knowledge::{KnowledgeBenchmarkReport, KnowledgeRuntimeStatus};
use crate::state::SharedState;

#[tauri::command]
pub async fn list_chat_knowledge_documents() -> Result<Vec<serde_json::Value>, String> {
    Ok(crate::api::advanced::knowledge_document_summaries())
}

#[tauri::command]
pub async fn add_chat_knowledge_document(
    name: String,
    content: String,
    source: Option<String>,
) -> Result<serde_json::Value, String> {
    crate::api::advanced::add_knowledge_text(name, content, source)
}

#[tauri::command]
pub async fn delete_chat_knowledge_document(id: String) -> Result<(), String> {
    if crate::api::advanced::remove_knowledge_text(&id) {
        Ok(())
    } else {
        Err("Knowledge document not found".to_string())
    }
}

#[tauri::command]
pub async fn get_knowledge_runtime_status(
    state: tauri::State<'_, SharedState>,
) -> Result<KnowledgeRuntimeStatus, String> {
    Ok(crate::engine::knowledge::runtime_status(state.inner()).await)
}

#[tauri::command]
pub async fn benchmark_knowledge_runtime(
    state: tauri::State<'_, SharedState>,
) -> Result<KnowledgeBenchmarkReport, String> {
    crate::engine::knowledge::benchmark(state.inner()).await
}

#[tauri::command]
pub async fn stop_knowledge_runtime(state: tauri::State<'_, SharedState>) -> Result<(), String> {
    crate::engine::knowledge::shutdown(state.inner()).await;
    Ok(())
}
