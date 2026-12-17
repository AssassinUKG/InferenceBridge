//! Durable benchmark plans and per-trial checkpoints. Execution is explicit in
//! the desktop; reopening the app never silently starts a GPU workload.

use super::benchmark::{
    capture_benchmark_runtime_state, restore_benchmark_runtime_state, BenchmarkRestorePoint,
};
use crate::state::SharedState;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tokio_util::sync::CancellationToken;

static STORE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static ACTIVE_TRIAL: Mutex<Option<ActiveTrial>> = Mutex::new(None);

struct ActiveTrial {
    job: String,
    revision: u64,
    trial: String,
    cancel: CancellationToken,
}

fn active_trial() -> std::sync::MutexGuard<'static, Option<ActiveTrial>> {
    ACTIVE_TRIAL.lock().unwrap_or_else(|err| err.into_inner())
}

#[tauri::command]
pub fn pause_benchmark_trial(id: String, revision: u64, trial_id: String) -> bool {
    let cancel = active_trial()
        .as_ref()
        .filter(|run| run.job == id && run.revision == revision && run.trial == trial_id)
        .map(|run| run.cancel.clone());
    if let Some(token) = cancel {
        token.cancel();
        return true;
    }
    false
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
struct FileIdentity {
    path: PathBuf,
    size: u64,
    modified: u128,
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
struct ModelIdentity {
    filename: String,
    files: Vec<FileIdentity>,
    profile: String,
    content: Option<String>,
    launch_preferences: Option<Value>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkJob {
    version: u32,
    id: String,
    revision: u64,
    status: String,
    created_at: String,
    updated_at: String,
    plan: Value,
    results: Vec<Value>,
    #[serde(default)]
    prompt_table: Vec<String>,
    checkpoint: BenchmarkRestorePoint,
    identities: Vec<ModelIdentity>,
    backend_version: Option<String>,
}

fn store_path() -> PathBuf {
    crate::config::app_support_dir().join("benchmark-run.sqlite3")
}

fn database(path: &Path) -> Result<Connection, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let db = Connection::open(path).map_err(|e| e.to_string())?;
    db.busy_timeout(std::time::Duration::from_secs(5))
        .map_err(|e| e.to_string())?;
    db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS metadata (singleton INTEGER PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS progress (singleton INTEGER PRIMARY KEY, revision INTEGER NOT NULL, status TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS prompts (id INTEGER PRIMARY KEY, body TEXT NOT NULL UNIQUE);
        CREATE TABLE IF NOT EXISTS trials (id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL);")
        .map_err(|e| e.to_string())?;
    Ok(db)
}

fn read_job(path: &Path, with_results: bool) -> Result<Option<BenchmarkJob>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let db = database(path)?;
    let body: Option<String> = db
        .query_row("SELECT body FROM metadata WHERE singleton=1", [], |row| {
            row.get(0)
        })
        .optional()
        .map_err(|e| e.to_string())?;
    let Some(body) = body else {
        return Ok(None);
    };
    let mut job: BenchmarkJob = serde_json::from_str(&body).map_err(|error| {
        format!("Saved benchmark run is invalid; it has been left intact: {error}")
    })?;
    if job.version != 1 {
        return Err("Unsupported saved benchmark run version".to_string());
    }
    validate_plan(&job.plan)?;
    (job.revision, job.status, job.updated_at) = db
        .query_row(
            "SELECT revision,status,updated_at FROM progress WHERE singleton=1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .map_err(|e| e.to_string())?;
    if with_results {
        let mut statement = db.prepare("SELECT t.body,p.body FROM trials t LEFT JOIN prompts p ON p.id=json_extract(t.body,'$.promptIndex') ORDER BY t.ordinal").map_err(|e| e.to_string())?;
        let rows = statement
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
            })
            .map_err(|e| e.to_string())?;
        for row in rows {
            let (body, prompt) = row.map_err(|e| e.to_string())?;
            let mut result: Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
            if let Some(prompt) = prompt {
                result["stats"]["prompt"] = Value::String(prompt);
                result.as_object_mut().unwrap().remove("promptIndex");
            }
            job.results.push(result);
        }
    }
    Ok(Some(job))
}

fn write_job(path: &Path, job: &BenchmarkJob) -> Result<(), String> {
    let mut db = database(path)?;
    let tx = db.transaction().map_err(|e| e.to_string())?;
    let current: Option<String> = tx
        .query_row(
            "SELECT json_extract(body,'$.id') FROM metadata WHERE singleton=1",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| e.to_string())?;
    if current.as_deref() != Some(job.id.as_str()) {
        let mut header = job.clone();
        header.results.clear();
        header.prompt_table.clear();
        tx.execute_batch("DELETE FROM trials; DELETE FROM prompts;")
            .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT OR REPLACE INTO metadata VALUES(1,?1)",
            [serde_json::to_string(&header).map_err(|e| e.to_string())?],
        )
        .map_err(|e| e.to_string())?;
    }
    tx.execute(
        "INSERT OR REPLACE INTO progress VALUES(1,?1,?2,?3)",
        params![job.revision, job.status, job.updated_at],
    )
    .map_err(|e| e.to_string())?;
    tx.commit().map_err(|e| e.to_string())
}

fn write_trial(path: &Path, job: &BenchmarkJob, mut row: Value) -> Result<(), String> {
    validate_progress(job, std::slice::from_ref(&row), &[])?;
    let id = row["id"].as_str().unwrap().to_string();
    let ordinal = job.plan["trials"]
        .as_array()
        .unwrap()
        .iter()
        .position(|trial| trial["id"] == id)
        .unwrap();
    let mut db = database(path)?;
    let tx = db.transaction().map_err(|e| e.to_string())?;
    let old_status: Option<String> = tx
        .query_row("SELECT status FROM trials WHERE id=?1", [&id], |row| {
            row.get(0)
        })
        .optional()
        .map_err(|e| e.to_string())?;
    if old_status
        .as_deref()
        .is_some_and(|status| matches!(status, "passed" | "failed" | "skipped"))
    {
        return Err("Completed benchmark trials cannot be requeued or overwritten".to_string());
    }
    if row["status"] == "running" {
        let other: u64 = tx
            .query_row(
                "SELECT count(*) FROM trials WHERE status='running' AND id<>?1",
                [&id],
                |row| row.get(0),
            )
            .map_err(|e| e.to_string())?;
        if other > 0 {
            return Err("Another benchmark trial is still marked running".to_string());
        }
    }
    if let Some(prompt) = row
        .pointer("/stats/prompt")
        .and_then(Value::as_str)
        .map(str::to_string)
    {
        tx.execute("INSERT OR IGNORE INTO prompts(body) VALUES(?1)", [&prompt])
            .map_err(|e| e.to_string())?;
        let index: i64 = tx
            .query_row("SELECT id FROM prompts WHERE body=?1", [&prompt], |row| {
                row.get(0)
            })
            .map_err(|e| e.to_string())?;
        row["stats"]["prompt"] = Value::String(String::new());
        row["promptIndex"] = index.into();
    }
    tx.execute(
        "INSERT OR REPLACE INTO trials VALUES(?1,?2,?3,?4)",
        params![
            id,
            ordinal,
            row["status"].as_str().unwrap(),
            serde_json::to_string(&row).map_err(|e| e.to_string())?
        ],
    )
    .map_err(|e| e.to_string())?;
    let changed = tx.execute("UPDATE progress SET revision=revision+1,updated_at=?1 WHERE singleton=1 AND revision=?2", params![chrono::Utc::now().to_rfc3339(),job.revision]).map_err(|e| e.to_string())?;
    if changed != 1 {
        return Err("Benchmark checkpoint revision changed".to_string());
    }
    tx.commit().map_err(|e| e.to_string())
}

fn pending(job: &BenchmarkJob) -> bool {
    matches!(job.status.as_str(), "running" | "paused")
}

fn completed(row: &Value) -> bool {
    matches!(
        row["status"].as_str(),
        Some("passed" | "failed" | "skipped")
    )
}

fn validate_plan(plan: &Value) -> Result<(), String> {
    let fail = || "Invalid benchmark plan; no saved run was changed".to_string();
    if plan["suiteVersion"].as_str().is_none() || plan["warmup"].as_bool().is_none() {
        return Err(fail());
    }
    let models = plan["models"].as_array().ok_or_else(fail)?;
    let inputs = plan["inputs"].as_array().ok_or_else(fail)?;
    let samplings = plan["samplings"].as_array().ok_or_else(fail)?;
    let runtimes = plan["runtimes"].as_array().ok_or_else(fail)?;
    let trials = plan["trials"].as_array().ok_or_else(fail)?;
    if models.is_empty() || models.len() > 100 || trials.is_empty() || trials.len() > 100_000 {
        return Err(fail());
    }
    let mut ids = HashSet::new();
    for trial in trials {
        let id = trial["id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or_else(fail)?;
        if !ids.insert(id) {
            return Err(fail());
        }
        for (key, limit) in [
            ("modelIndex", models.len()),
            ("inputIndex", inputs.len()),
            ("samplingIndex", samplings.len()),
            ("runtimeIndex", runtimes.len()),
        ] {
            if trial[key]
                .as_u64()
                .is_none_or(|index| index >= limit as u64)
            {
                return Err(fail());
            }
        }
        if let Some(effort) = trial.get("reasoningEffort") {
            crate::engine::reasoning::validate(effort.as_str().ok_or_else(fail)?)?;
        }
        if !crate::engine::process::ALLOWED_CACHE_TYPES
            .contains(&trial["cacheId"].as_str().unwrap_or(""))
            || trial["repetition"]
                .as_u64()
                .is_none_or(|value| !(1..=10).contains(&value))
            || trial["repetitions"]
                .as_u64()
                .is_none_or(|value| !(1..=10).contains(&value))
            || trial["repetition"].as_u64() > trial["repetitions"].as_u64()
        {
            return Err(fail());
        }
    }
    for input in inputs {
        if input["testId"].as_str().is_none()
            || input["prompt"].as_str().is_none()
            || input["contextSize"].as_u64().is_none_or(|size| size < 512)
            || input["maxTokens"].as_u64().is_none_or(|size| size == 0)
            || !matches!(
                input["execution"].as_str(),
                Some("single" | "agent-tool-loop" | "vision")
            )
        {
            return Err(fail());
        }
    }
    Ok(())
}

fn validate_progress(
    job: &BenchmarkJob,
    results: &[Value],
    prompts: &[String],
) -> Result<(), String> {
    let ids: HashSet<_> = job.plan["trials"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|trial| trial["id"].as_str())
        .collect();
    let mut seen = HashSet::new();
    let mut running = 0;
    for row in results {
        let id = row["id"].as_str().ok_or("Checkpoint row has no trial ID")?;
        if !ids.contains(id) || !seen.insert(id) {
            return Err("Checkpoint contains an unknown or duplicate trial".to_string());
        }
        if !matches!(
            row["status"].as_str(),
            Some("running" | "passed" | "failed" | "cancelled" | "skipped")
        ) {
            return Err("Invalid checkpoint trial status".to_string());
        }
        let trial = job.plan["trials"]
            .as_array()
            .unwrap()
            .iter()
            .find(|trial| trial["id"] == id)
            .unwrap();
        if row["reasoningEffort"] != trial["reasoningEffort"] {
            return Err("Checkpoint reasoning effort differs from the frozen trial".to_string());
        }
        running += usize::from(row["status"] == "running");
        if row.get("promptIndex").is_some()
            && row["promptIndex"]
                .as_u64()
                .is_none_or(|index| index >= prompts.len() as u64)
        {
            return Err("Invalid checkpoint prompt reference".to_string());
        }
    }
    if running > 1 {
        return Err("Only one benchmark trial may run at a time".to_string());
    }
    for old in job.results.iter().filter(|row| completed(row)) {
        if !results
            .iter()
            .any(|row| row["id"] == old["id"] && row["status"] == old["status"])
        {
            return Err("Completed benchmark trials cannot be removed or requeued".to_string());
        }
    }
    Ok(())
}

fn checked_job(id: &str, revision: u64) -> Result<BenchmarkJob, String> {
    let job = read_job(&store_path(), false)?.ok_or("No saved benchmark run")?;
    if job.id != id || job.revision != revision {
        return Err(
            "The saved benchmark changed. Reopen Benchmarks before continuing.".to_string(),
        );
    }
    Ok(job)
}

async fn identities(shared: &SharedState, plan: &Value) -> Result<Vec<ModelIdentity>, String> {
    let models = {
        let state = shared.read().await;
        plan["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|requested| {
                let path = requested["path"]
                    .as_str()
                    .ok_or("Benchmark model has no path")?;
                let model = state
                    .model_registry
                    .find_by_name(path)
                    .ok_or_else(|| format!("Benchmark model is missing: {path}"))?;
                if requested["filename"].as_str() != Some(model.filename.as_str()) {
                    return Err("Benchmark model identity changed".to_string());
                }
                Ok(model.clone())
            })
            .collect::<Result<Vec<_>, String>>()?
    };
    models
        .iter()
        .map(|model| {
            let mut paths = vec![model.path.clone()];
            if let Some(path) = &model.mmproj_candidate {
                paths.push(path.clone());
            }
            if let Some(template) = &model.template_candidate {
                paths.push(template.path.clone());
            }
            let files = paths
                .into_iter()
                .map(|path| {
                    let metadata = std::fs::metadata(&path)
                        .map_err(|error| format!("Cannot verify {}: {error}", path.display()))?;
                    let modified = metadata
                        .modified()
                        .map_err(|error| error.to_string())?
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_err(|error| error.to_string())?
                        .as_nanos();
                    Ok(FileIdentity {
                        path,
                        size: metadata.len(),
                        modified,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(ModelIdentity {
                filename: model.filename.clone(),
                files,
                profile: crate::models::runtime_ref::profile_sha256(model),
                content: crate::models::runtime_ref::scanned_content_sha256(model),
                launch_preferences: crate::models::overrides::model_launch_preferences(
                    &model.filename,
                )
                .remembered_config,
            })
        })
        .collect()
}

#[tauri::command]
pub async fn load_benchmark_job() -> Result<Option<BenchmarkJob>, String> {
    let _lock = STORE_LOCK.lock().await;
    read_job(&store_path(), true)
}

#[tauri::command]
pub async fn create_benchmark_job(
    shared_state: tauri::State<'_, SharedState>,
    plan: Value,
) -> Result<BenchmarkJob, String> {
    let _lock = STORE_LOCK.lock().await;
    if read_job(&store_path(), false)?.is_some_and(|job| pending(&job) || job.status != "archived")
    {
        return Err("Resume or end the saved benchmark before starting another run".to_string());
    }
    validate_plan(&plan)?;
    let checkpoint = capture_benchmark_runtime_state(shared_state.inner()).await?;
    let model_identities = identities(shared_state.inner(), &plan).await?;
    let now = chrono::Utc::now().to_rfc3339();
    let job = BenchmarkJob {
        version: 1,
        id: uuid::Uuid::new_v4().to_string(),
        revision: 1,
        status: "running".to_string(),
        created_at: now.clone(),
        updated_at: now,
        plan,
        results: vec![],
        prompt_table: vec![],
        checkpoint,
        identities: model_identities,
        backend_version: crate::engine::download::current_version(),
    };
    write_job(&store_path(), &job)?;
    Ok(job)
}

#[tauri::command]
pub async fn resume_benchmark_job(
    shared_state: tauri::State<'_, SharedState>,
    id: String,
    revision: u64,
) -> Result<BenchmarkJob, String> {
    let _lock = STORE_LOCK.lock().await;
    let mut job = checked_job(&id, revision)?;
    if !pending(&job) {
        return Err("This benchmark run has already ended".to_string());
    }
    if active_trial().is_some() {
        return Err(
            "The previous benchmark trial is still finishing. Wait before resuming.".to_string(),
        );
    }
    capture_benchmark_runtime_state(shared_state.inner()).await?;
    if job.backend_version != crate::engine::download::current_version()
        || job.identities != identities(shared_state.inner(), &job.plan).await?
    {
        return Err("The runtime, model, projector, template or model profile changed. Start a new benchmark to avoid mixing different setups.".to_string());
    }
    job.status = "running".to_string();
    job.revision += 1;
    job.updated_at = chrono::Utc::now().to_rfc3339();
    let db = database(&store_path())?;
    db.execute("UPDATE trials SET status='cancelled',body=json_set(body,'$.status','cancelled','$.stats',NULL,'$.score',NULL,'$.passed',NULL,'$.reliability',NULL) WHERE status='running'", []).map_err(|e| e.to_string())?;
    write_job(&store_path(), &job)?;
    read_job(&store_path(), true)?.ok_or("No saved benchmark run".to_string())
}

#[tauri::command]
pub async fn save_benchmark_job_progress(
    id: String,
    revision: u64,
    result: Value,
) -> Result<u64, String> {
    let _lock = STORE_LOCK.lock().await;
    let job = checked_job(&id, revision)?;
    if !pending(&job) {
        return Err("This benchmark run has already ended".to_string());
    }
    write_trial(&store_path(), &job, result)?;
    Ok(job.revision + 1)
}

#[tauri::command]
pub async fn finish_benchmark_job(
    shared_state: tauri::State<'_, SharedState>,
    id: String,
    revision: u64,
    outcome: String,
) -> Result<BenchmarkJob, String> {
    let _lock = STORE_LOCK.lock().await;
    let mut job = checked_job(&id, revision)?;
    if !pending(&job) || !matches!(outcome.as_str(), "paused" | "completed" | "cancelled") {
        return Err("Invalid benchmark completion state".to_string());
    }
    if active_trial().is_some() {
        return Err(
            "Wait for the current benchmark trial to finish before restoring the runtime"
                .to_string(),
        );
    }
    let db = database(&store_path())?;
    let finished: usize = db
        .query_row(
            "SELECT count(*) FROM trials WHERE status IN ('passed','failed','skipped')",
            [],
            |row| row.get(0),
        )
        .map_err(|e| e.to_string())?;
    if outcome == "completed" && finished != job.plan["trials"].as_array().unwrap().len() {
        return Err("Benchmark still has unfinished trials".to_string());
    }
    capture_benchmark_runtime_state(shared_state.inner()).await?;
    restore_benchmark_runtime_state(shared_state.inner().clone(), job.checkpoint.clone()).await?;
    job.status = outcome;
    job.revision += 1;
    job.updated_at = chrono::Utc::now().to_rfc3339();
    write_job(&store_path(), &job)?;
    read_job(&store_path(), true)?.ok_or("No saved benchmark run".to_string())
}

#[tauri::command]
pub async fn archive_benchmark_job(id: String, revision: u64) -> Result<u64, String> {
    let _lock = STORE_LOCK.lock().await;
    let mut job = checked_job(&id, revision)?;
    if !matches!(job.status.as_str(), "completed" | "cancelled") {
        return Err("Only an ended benchmark may be archived".to_string());
    }
    job.status = "archived".to_string();
    job.revision += 1;
    write_job(&store_path(), &job)?;
    Ok(job.revision)
}

pub struct BenchmarkTrialGuard(pub(crate) CancellationToken);
impl Drop for BenchmarkTrialGuard {
    fn drop(&mut self) {
        *active_trial() = None;
    }
}

pub(crate) async fn authorize_trial(
    id: &str,
    revision: u64,
    trial_id: &str,
) -> Result<BenchmarkTrialGuard, String> {
    let _lock = STORE_LOCK.lock().await;
    let job = checked_job(id, revision)?;
    let db = database(&store_path())?;
    let running: bool = db
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM trials WHERE id=?1 AND status='running')",
            [trial_id],
            |row| row.get(0),
        )
        .map_err(|e| e.to_string())?;
    if job.status != "running" || !running {
        return Err("This benchmark trial has no durable running checkpoint".to_string());
    }
    register_trial(id, revision, trial_id)
}

fn register_trial(id: &str, revision: u64, trial_id: &str) -> Result<BenchmarkTrialGuard, String> {
    let mut active = active_trial();
    if active.is_some() {
        return Err("Another benchmark trial is already running".into());
    }
    let cancel = CancellationToken::new();
    *active = Some(ActiveTrial {
        job: id.into(),
        revision,
        trial: trial_id.into(),
        cancel: cancel.clone(),
    });
    Ok(BenchmarkTrialGuard(cancel))
}

/// During recovery, temporary benchmark settings must not become the user's
/// last-used startup profile. A paused run has already restored that profile.
pub(crate) fn interrupted_last_used() -> Result<Option<Option<Value>>, String> {
    Ok(read_job(&store_path(), false)?
        .filter(|job| job.status == "running")
        .map(|job| job.checkpoint.last_used))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn pause_only_cancels_the_matching_trial_and_its_nested_requests() {
        use crate::state::{generation_token, BENCHMARK_CANCEL};
        let external = generation_token();
        let guard = register_trial("a", 4, "t").unwrap();
        let nested = BENCHMARK_CANCEL
            .scope(guard.0.clone(), async { generation_token() })
            .await;
        assert!(!pause_benchmark_trial("a".into(), 3, "t".into()));
        assert!(!pause_benchmark_trial("a".into(), 4, "other".into()));
        assert!(!nested.is_cancelled());
        assert!(pause_benchmark_trial("a".into(), 4, "t".into()));
        assert!(nested.is_cancelled());
        assert!(!external.is_cancelled());
        drop(guard);
        assert!(!pause_benchmark_trial("a".into(), 4, "t".into()));
    }

    fn fixture() -> (PathBuf, BenchmarkJob) {
        let folder =
            std::env::temp_dir().join(format!("ib-benchmark-journal-{}", uuid::Uuid::new_v4()));
        let plan = json!({"suiteVersion":"test-v1","warmup":true,"models":[{"filename":"fixture.gguf","path":"fixture.gguf"}],
            "inputs":[{"testId":"decode_controlled","contextSize":8192,"prompt":"original prompt","maxTokens":512,"execution":"single"}],
            "samplings":[{"id":"deterministic"}],"runtimes":[{"id":"mtp-3"}],
            "trials":[{"id":"first","modelIndex":0,"inputIndex":0,"samplingIndex":0,"runtimeIndex":0,"cacheId":"f16","repetition":1,"repetitions":2},
                      {"id":"second","modelIndex":0,"inputIndex":0,"samplingIndex":0,"runtimeIndex":0,"cacheId":"f16","repetition":2,"repetitions":2}]});
        let job = BenchmarkJob {
            version: 1,
            id: "run-1".to_string(),
            revision: 1,
            status: "running".to_string(),
            created_at: "created".to_string(),
            updated_at: "updated".to_string(),
            plan,
            results: vec![],
            prompt_table: vec![],
            checkpoint: BenchmarkRestorePoint {
                snapshot: None,
                last_used: Some(json!({"original":"35K FP16 MTP3"})),
            },
            identities: vec![],
            backend_version: Some("test-runtime".to_string()),
        };
        (folder.join("run.sqlite3"), job)
    }

    #[test]
    fn restart_retains_completed_rows_and_the_exact_original_restore_point() {
        let (path, mut job) = fixture();
        write_job(&path, &job).unwrap();
        write_trial(
            &path,
            &job,
            json!({"id":"first","status":"running","stats":null}),
        )
        .unwrap();
        job.revision += 1;
        let prompt = "large original prompt\n".repeat(1000);
        write_trial(&path,&job,json!({"id":"first","status":"passed","stats":{"prompt":prompt,"response":"verified","timings":{"draft_n":234}}})).unwrap();
        job.revision += 1;
        write_trial(
            &path,
            &job,
            json!({"id":"second","status":"running","stats":null}),
        )
        .unwrap();
        let restored = read_job(&path, true).unwrap().unwrap();
        assert_eq!(restored.revision, 4);
        assert_eq!(restored.results.len(), 2);
        assert_eq!(restored.results[0]["status"], "passed");
        assert_eq!(restored.results[0]["stats"]["prompt"], prompt);
        assert_eq!(restored.results[1]["status"], "running");
        assert_eq!(restored.plan, job.plan);
        assert_eq!(restored.checkpoint.last_used, job.checkpoint.last_used);
        assert!(write_trial(&path, &restored, json!({"id":"first","status":"running"})).is_err());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn stale_checkpoints_rollback_result_and_prompt_updates_atomically() {
        let (path, mut job) = fixture();
        write_job(&path, &job).unwrap();
        write_trial(&path, &job, json!({"id":"first","status":"running"})).unwrap();
        let stale = write_trial(
            &path,
            &job,
            json!({"id":"first","status":"passed","stats":{"prompt":"must roll back"}}),
        );
        assert!(stale.is_err());
        let recovered = read_job(&path, true).unwrap().unwrap();
        assert_eq!(recovered.revision, 2);
        assert_eq!(recovered.results[0]["status"], "running");
        let db = database(&path).unwrap();
        assert_eq!(
            db.query_row("SELECT count(*) FROM prompts", [], |row| row
                .get::<_, u64>(0))
                .unwrap(),
            0
        );
        drop(db);
        job.revision = 2;
        assert!(write_trial(&path, &job, json!({"id":"not-in-plan","status":"passed"})).is_err());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn plan_validation_rejects_duplicates_and_invalid_references() {
        let (_, job) = fixture();
        assert!(validate_plan(&job.plan).is_ok());
        let mut plan = job.plan.clone();
        plan["trials"][1]["id"] = json!("first");
        assert!(validate_plan(&plan).is_err());
        let mut plan = job.plan.clone();
        plan["trials"][1]["inputIndex"] = json!(99);
        assert!(validate_plan(&plan).is_err());
        let mut plan = job.plan.clone();
        plan["trials"][0]["repetition"] = json!(3);
        assert!(validate_plan(&plan).is_err());
    }
}
