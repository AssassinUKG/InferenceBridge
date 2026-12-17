//! Durable intent/result journal. An external effect cannot share SQLite's commit.
//! Interrupted intents are uncertain, never invitations to execute again.
use anyhow::{ensure, Result};
use rusqlite::{params, Connection, OptionalExtension, Transaction, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::db::{MessageInfo, SessionDb};
use super::verification::CheckEvidence;
use crate::{
    desktop_tools::{is_verification_call, ToolExecutionResult},
    normalize::tool_extract::ToolCall,
};

pub(super) fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch("CREATE TABLE IF NOT EXISTS workflow_runs (
        id TEXT PRIMARY KEY, session_id TEXT NOT NULL, message_id INTEGER NOT NULL,
        model TEXT NOT NULL, status TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0,
        checkpoint TEXT NOT NULL, error TEXT, updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
        verification_status TEXT);
        CREATE INDEX IF NOT EXISTS workflow_session ON workflow_runs(session_id,status);
        CREATE TABLE IF NOT EXISTS workflow_actions (
        workflow_id TEXT NOT NULL, turn INTEGER NOT NULL, ordinal INTEGER NOT NULL,
        call TEXT NOT NULL, tool_row_id INTEGER NOT NULL, status TEXT NOT NULL, result TEXT, check_evidence TEXT,
        PRIMARY KEY(workflow_id,turn,ordinal));
        CREATE TABLE IF NOT EXISTS request_timeline (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL,
        kind TEXT NOT NULL, at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), data TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS timeline_request ON request_timeline(request_id,sequence);
        CREATE TABLE IF NOT EXISTS timeline_links(child_id TEXT PRIMARY KEY,parent_id TEXT NOT NULL);")?;
    let has_event_id = |db: &Connection| -> rusqlite::Result<bool> {
        db.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_table_info('request_timeline') WHERE name='event_id')",
            [], |row| row.get(0),
        )
    };
    if !has_event_id(conn)? {
        let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
        if !has_event_id(&tx)? {
            tx.execute_batch("ALTER TABLE request_timeline ADD COLUMN event_id TEXT;
                CREATE UNIQUE INDEX timeline_event_id ON request_timeline(event_id) WHERE event_id IS NOT NULL")?;
        }
        tx.commit()?;
    }
    let has_check_evidence = |db: &Connection| -> rusqlite::Result<bool> {
        db.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_table_info('workflow_actions') WHERE name='check_evidence')",
            [], |row| row.get(0),
        )
    };
    if !has_check_evidence(conn)? {
        let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
        if !has_check_evidence(&tx)? {
            tx.execute_batch("ALTER TABLE workflow_actions ADD COLUMN check_evidence TEXT")?;
        }
        tx.commit()?;
    }
    let has_verification_status = |db: &Connection| -> rusqlite::Result<bool> {
        db.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_table_info('workflow_runs') WHERE name='verification_status')",
            [],
            |row| row.get(0),
        )
    };
    if !has_verification_status(conn)? {
        let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
        if has_verification_status(&tx)? {
            return Ok(());
        }
        tx.execute_batch("ALTER TABLE workflow_runs ADD COLUMN verification_status TEXT")?;
        let completed = {
            let mut stmt = tx.prepare("SELECT id FROM workflow_runs WHERE status='completed'")?;
            let ids = stmt.query_map([], |row| row.get::<_, String>(0))?;
            ids.collect::<rusqlite::Result<Vec<_>>>()?
        };
        for id in completed {
            let verification = recorded_verification(&tx, &id)?;
            tx.execute(
                "UPDATE workflow_runs SET status=?2,verification_status=?3,error=?4 WHERE id=?1",
                params![
                    id,
                    verification.status(),
                    verification.as_str(),
                    verification.message()
                ],
            )?;
            if verification.message().is_some() {
                event(
                    &tx,
                    &id,
                    "workflow_status_corrected",
                    json!({
                        "status": verification.status(), "verification": verification.as_str(),
                    }),
                )?;
            }
        }
        tx.commit()?;
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowInfo {
    pub id: String,
    pub session_id: String,
    pub message_id: i64,
    pub model: String,
    pub status: String,
    pub revision: u64,
    #[serde(skip_serializing)]
    pub checkpoint: Value,
    pub error: Option<String>,
    pub verification_status: Option<String>,
    pub updated_at: String,
    pub uncertain_actions: u32,
    pub completed_actions: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct TimelineEvent {
    pub sequence: i64,
    pub request_id: String,
    pub kind: String,
    pub at: String,
    pub data: Value,
}

#[derive(Debug, Serialize)]
pub struct ChatMessageInfo {
    #[serde(flatten)]
    message: MessageInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    turn_usage: Option<ChatTurnUsage>,
}

#[derive(Debug, Default, Serialize)]
struct ChatTurnUsage {
    prompt_tokens: Option<u64>,
    cached_prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    tool_calls: u64,
    tool_time_ms: Option<u64>,
    partial: bool,
}

impl ChatTurnUsage {
    fn add_pass(&mut self, prompt: Option<u64>, completion: Option<u64>, cached: Option<u64>) {
        let prompt = prompt.filter(|&tokens| tokens > 0);
        self.partial |= prompt.is_none() || completion.is_none();
        if let Some(prompt) = prompt {
            *self.prompt_tokens.get_or_insert(0) += prompt;
        }
        if let Some(completion) = completion {
            *self.completion_tokens.get_or_insert(0) += completion;
        }
        self.cached_prompt_tokens = self
            .cached_prompt_tokens
            .zip(cached.zip(prompt))
            .map(|(total, (cached, prompt))| total + cached.min(prompt));
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkflowActionInfo {
    pub turn: u32,
    pub ordinal: u32,
    pub call: Value,
    pub status: String,
}

pub enum ActionAdmission {
    Execute(i64),
    Reuse(i64, ToolExecutionResult),
}

#[derive(Debug, PartialEq, Eq)]
enum VerificationOutcome {
    NotRequired,
    Required,
    Failed,
    Passed,
}

impl VerificationOutcome {
    fn as_str(&self) -> &'static str {
        match self {
            Self::NotRequired => "not_required",
            Self::Required => "required",
            Self::Failed => "failed",
            Self::Passed => "passed",
        }
    }

    fn status(&self) -> &'static str {
        match self {
            Self::Required => "verification_required",
            Self::Failed => "verification_failed",
            Self::NotRequired | Self::Passed => "completed",
        }
    }

    fn message(&self) -> Option<&'static str> {
        match self {
            Self::Required => {
                Some("A passing check is required for the current workspace revision.")
            }
            Self::Failed => Some("A verification check failed for the current workspace revision."),
            Self::NotRequired | Self::Passed => None,
        }
    }
}

fn verification_checks(conn: &Connection, id: &str) -> Result<(VerificationOutcome, Vec<Value>)> {
    let mut stmt = conn.prepare(
        "WITH entries AS (
             SELECT a.call,a.status,a.turn,a.ordinal,a.check_evidence,
                 CASE WHEN json_valid(a.result) THEN a.result END AS saved,
                 CASE WHEN json_valid(t.result) THEN t.result END AS audit
             FROM workflow_actions a LEFT JOIN tool_calls t ON t.id=a.tool_row_id
             WHERE a.workflow_id=?1
         )
         SELECT call, CASE WHEN status='completed' THEN CASE
             WHEN json_extract(audit,'$.status')='rejected' THEN NULL
             ELSE COALESCE(
                 json_extract(saved,'$.succeeded'),
                 CASE json_extract(audit,'$.status')
                     WHEN 'completed' THEN 1
                     WHEN 'failed' THEN 0
                     WHEN 'reviewed_completed' THEN json_extract(audit,'$.succeeded')
                 END
             ) END
         END, CASE WHEN json_type(audit,'$.content.result')='object'
             THEN json_extract(audit,'$.content.result') END, check_evidence,
             COALESCE(json_extract(audit,'$.status')='reviewed_completed',0)
         FROM entries ORDER BY turn,ordinal",
    )?;
    let mut rows = stmt.query([id])?;
    let mut required = false;
    let mut checks = std::collections::BTreeMap::<
        String,
        (String, VerificationOutcome, Option<CheckEvidence>),
    >::new();
    while let Some(row) = rows.next()? {
        let serialized: String = row.get(0)?;
        let Ok(call) = serde_json::from_str::<ToolCall>(&serialized) else {
            required = true;
            checks.insert(
                String::new(),
                ("Unknown check".into(), VerificationOutcome::Required, None),
            );
            continue;
        };
        let succeeded: Option<bool> = row.get(1)?;
        if is_verification_call(&call) {
            required = true;
            // Successful transport only confirms that the MCP server replied.
            // An explicit human review is independent evidence of the outcome.
            let reviewed: bool = row.get(4)?;
            let succeeded = if call.name == "mcp_call" && succeeded == Some(true) && !reviewed {
                let payload: Option<String> = row.get(2)?;
                payload
                    .as_deref()
                    .map(serde_json::from_str::<Value>)
                    .transpose()?
                    .as_ref()
                    .and_then(mcp_result_verdict)
            } else {
                succeeded
            };
            let evidence: Option<String> = row.get(3)?;
            let evidence = evidence
                .map(|data| serde_json::from_str::<CheckEvidence>(&data))
                .transpose()?;
            let key = evidence
                .as_ref()
                .map(|check| check.key.clone())
                .unwrap_or_else(|| "legacy verification".into());
            let label = evidence
                .as_ref()
                .map(|check| check.label.clone())
                .unwrap_or_else(|| "Recorded verification".into());
            let outcome = match succeeded {
                Some(true) => VerificationOutcome::Passed,
                Some(false) => VerificationOutcome::Failed,
                None => VerificationOutcome::Required,
            };
            if !checks
                .get(&key)
                .is_some_and(|(_, prior, _)| *prior == VerificationOutcome::Failed)
            {
                checks.insert(key, (label, outcome, evidence));
            }
        } else if call.name == "write_file" && succeeded == Some(true)
            || matches!(call.name.as_str(), "run_command" | "mcp_call") && succeeded.is_some()
        {
            // An unclassified terminal or MCP operation can change the
            // workspace even on failure. A file write always needs a check.
            required |= call.name == "write_file";
            for (_, outcome, _) in checks.values_mut() {
                *outcome = VerificationOutcome::Required;
            }
        }
    }
    for (_, outcome, proof) in checks.values_mut() {
        if *outcome == VerificationOutcome::Passed && proof.as_ref().is_some_and(|e| !e.current()) {
            *outcome = VerificationOutcome::Required;
        }
    }
    let outcome = if checks
        .values()
        .any(|(_, status, _)| *status == VerificationOutcome::Failed)
    {
        VerificationOutcome::Failed
    } else if !checks.is_empty()
        && checks
            .values()
            .all(|(_, status, _)| *status == VerificationOutcome::Passed)
    {
        VerificationOutcome::Passed
    } else if required {
        VerificationOutcome::Required
    } else {
        VerificationOutcome::NotRequired
    };
    Ok((
        outcome,
        checks
            .into_values()
            .map(|(label, state, _)| {
                json!({
                    "check": label, "verification": state.as_str()
                })
            })
            .collect(),
    ))
}

fn recorded_verification(conn: &Connection, id: &str) -> Result<VerificationOutcome> {
    Ok(verification_checks(conn, id)?.0)
}

fn mcp_result_verdict(result: &Value) -> Option<bool> {
    if result["isError"] == true {
        return Some(false);
    }
    let structured = result.get("structuredContent");
    let mut verdict = structured.and_then(mcp_verification_outcome);
    let mut text_blocks = result["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|block| block["text"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .peekable();
    let mut first = true;
    while let Some(text) = text_blocks.next() {
        // Older verifiers put a JSON verdict on line one followed by test logs.
        let header = text.lines().next().unwrap_or_default();
        let parsed = serde_json::from_str::<Value>(text)
            .or_else(|_| serde_json::from_str::<Value>(header))
            .ok();
        let text_verdict = parsed.as_ref().and_then(mcp_verification_outcome);
        if text_verdict == Some(false)
            || text.lines().any(|line| {
                let line = line.trim().to_ascii_lowercase();
                matches!(
                    line.split([' ', ':', '(', ',']).next(),
                    Some("fail" | "failed" | "error")
                ) || line
                    .split_whitespace()
                    .zip(line.split_whitespace().skip(1))
                    .any(|(count, word)| {
                        word.trim_matches([',', '.']) == "failed"
                            && count.parse::<u64>().is_ok_and(|n| n > 0)
                    })
            })
        {
            return Some(false);
        }
        if first && text_blocks.peek().is_none() && structured.is_none() {
            verdict = text_verdict.or_else(|| {
                matches!(text.to_ascii_lowercase().as_str(), "pass" | "passed").then_some(true)
            });
        }
        first = false;
    }
    verdict
}

fn mcp_verification_outcome(result: &Value) -> Option<bool> {
    let status = result["status"]
        .as_str()
        .unwrap_or_default()
        .to_ascii_lowercase();
    if matches!(status.as_str(), "fail" | "failed" | "error")
        || ["passed", "verified", "success", "succeeded"]
            .iter()
            .any(|field| result[*field] == false)
        || result["exit_code"].as_i64().is_some_and(|code| code != 0)
        || result["failed"] == true
        || ["failed", "errors"]
            .iter()
            .any(|key| result[*key].as_u64().is_some_and(|n| n > 0))
    {
        Some(false)
    } else if matches!(
        status.as_str(),
        "pending" | "skipped" | "not_run" | "unverified" | "unresolved"
    ) || result["checks"].as_u64() == Some(0)
    {
        None
    } else if matches!(status.as_str(), "pass" | "passed" | "success" | "verified")
        || ["passed", "verified", "success", "succeeded"]
            .iter()
            .any(|field| result[*field] == true)
        || result["exit_code"].as_i64() == Some(0)
    {
        Some(true)
    } else {
        None
    }
}

fn event(conn: &Connection, id: &str, kind: &str, data: Value) -> Result<()> {
    conn.execute(
        "INSERT INTO request_timeline(request_id,kind,data) VALUES(?1,?2,?3)",
        params![id, kind, event_preview(kind, &data).to_string()],
    )?;
    Ok(())
}

pub(super) fn event_preview(kind: &str, data: &Value) -> Value {
    // Apply identical preview limits to the primary database and recovery queue.
    let mut data = crate::state::trace_request_value(data, "event", 0);
    if data.to_string().len() > 256 * 1024 {
        let duration_ms = data
            .get("duration_ms")
            .cloned()
            .filter(|_| kind == "tool_completed");
        data = json!({"preview_truncated":true,"reason":"Event preview exceeded 256 KiB; use a reviewed regression fixture"});
        if let Some(duration_ms) = duration_ms {
            data["duration_ms"] = duration_ms;
        }
    }
    data
}

fn checkpoint_json(checkpoint: &Value) -> Result<String> {
    let value = serde_json::to_string(checkpoint)?;
    ensure!(
        value.len() <= 64 * 1024 * 1024,
        "Workflow checkpoint exceeds 64 MiB; no further actions ran"
    );
    Ok(value)
}

impl SessionDb {
    /// Separate path entry point for isolated failure qualification; never uses the user's DB.
    pub fn open_workflow_test_database(path: &std::path::Path) -> Result<Self> {
        let db = Self {
            conn: Connection::open(path)?,
        };
        db.init_schema()?;
        Ok(db)
    }

    pub fn timeline_event(&self, id: &str, kind: &str, data: Value) -> Result<()> {
        event(&self.conn, id, kind, data)
    }

    /// Insert several timeline events in one transaction (one WAL commit).
    pub(super) fn timeline_events_batch(
        &self,
        events: &[super::timeline_queue::PendingTimelineEvent],
    ) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO request_timeline(event_id,request_id,kind,at,data) VALUES(?1,?2,?3,?4,?5)
                 ON CONFLICT(event_id) WHERE event_id IS NOT NULL DO NOTHING"
            )?;
            for event in events {
                stmt.execute(params![
                    event.event_id,
                    event.request_id,
                    event.kind,
                    event.at,
                    event.data.to_string()
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn conn_for_tests(&self) -> &Connection {
        &self.conn
    }

    pub fn get_chat_messages(&self, session_id: &str) -> Result<Vec<ChatMessageInfo>> {
        self.get_messages(session_id)?
            .into_iter()
            .map(|message| {
                let turn_usage = match (message.role.as_str(), message.request_id.as_deref()) {
                    ("assistant", Some(request_id)) => {
                        self.chat_turn_usage(request_id, &message)?
                    }
                    _ => None,
                };
                Ok(ChatMessageInfo {
                    message,
                    turn_usage,
                })
            })
            .collect()
    }

    fn chat_turn_usage(
        &self,
        request_id: &str,
        message: &MessageInfo,
    ) -> Result<Option<ChatTurnUsage>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT kind, json_extract(data,'$.initial'),
                    COALESCE(NULLIF(json_extract(data,'$.prompt_tokens'),0),
                             json_extract(data,'$.timings.prompt_n') + COALESCE(json_extract(data,'$.timings.cache_n'),0)),
                    COALESCE(NULLIF(json_extract(data,'$.completion_tokens'),0),json_extract(data,'$.timings.predicted_n'),
                             json_extract(data,'$.completion_tokens')),
                    COALESCE(json_extract(data,'$.cached_tokens'),json_extract(data,'$.timings.cache_n')),
                    json_extract(data,'$.duration_ms')
             FROM request_timeline
             WHERE (request_id=?1 OR request_id IN (SELECT child_id FROM timeline_links WHERE parent_id=?1))
               AND kind IN ('chat_pass_usage','inference_completed','inference_cutoff','performance','tool_completed','reply_retry','tool_proposal_retry')
               AND (kind <> 'performance' OR request_id=?1)
               AND json_valid(data)",
        )?;
        let mut rows = stmt.query([request_id])?;
        let mut usage = ChatTurnUsage {
            cached_prompt_tokens: Some(0),
            tool_time_ms: Some(0),
            ..Default::default()
        };
        let mut initial_recorded = false;
        let mut legacy_retry = false;
        let mut legacy_initial = (
            message.tokens_evaluated.map(u64::from),
            message.tokens_predicted.map(u64::from),
            None,
        );
        while let Some(row) = rows.next()? {
            match row.get_ref(0)?.as_str()? {
                "chat_pass_usage" | "inference_completed" | "inference_cutoff" => {
                    initial_recorded |= row.get::<_, Option<bool>>(1)?.unwrap_or(false);
                    usage.add_pass(row.get(2)?, row.get(3)?, row.get(4)?);
                }
                "performance" => {
                    legacy_initial = (
                        row.get::<_, Option<u64>>(2)?.or(legacy_initial.0),
                        row.get::<_, Option<u64>>(3)?.or(legacy_initial.1),
                        row.get(4)?,
                    );
                }
                "tool_completed" => {
                    usage.tool_calls += 1;
                    usage.tool_time_ms = usage
                        .tool_time_ms
                        .zip(row.get(5)?)
                        .map(|(total, duration): (u64, u64)| total + duration);
                }
                "reply_retry" | "tool_proposal_retry" => legacy_retry = true,
                _ => {}
            }
        }
        if !initial_recorded {
            let (prompt, completion, cached) = legacy_initial;
            usage.add_pass(prompt, completion, cached);
            usage.partial |=
                legacy_retry || (usage.tool_calls == 0 && !message.tool_calls.is_empty());
        }
        usage.partial |= usage.tool_time_ms.is_none();
        Ok((usage.prompt_tokens.is_some()
            || usage.completion_tokens.is_some()
            || usage.tool_calls > 0)
            .then_some(usage))
    }

    pub fn request_timeline(&self, id: &str) -> Result<Vec<TimelineEvent>> {
        let root: String = self.conn.query_row(
            "SELECT COALESCE((SELECT parent_id FROM timeline_links WHERE child_id=?1),?1)",
            [id],
            |r| r.get(0),
        )?;
        let mut stmt = self.conn.prepare("SELECT sequence,request_id,kind,at,data FROM request_timeline WHERE request_id=?1 OR request_id IN (SELECT child_id FROM timeline_links WHERE parent_id=?1) ORDER BY sequence LIMIT 5000")?;
        let rows = stmt
            .query_map([root], |row| {
                Ok(TimelineEvent {
                    sequence: row.get(0)?,
                    request_id: row.get(1)?,
                    kind: row.get(2)?,
                    at: row.get(3)?,
                    data: serde_json::from_str(&row.get::<_, String>(4)?).unwrap_or(Value::Null),
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn link_timeline_request(&self, child: &str, parent: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO timeline_links(child_id,parent_id) VALUES(?1,?2)",
            params![child, parent],
        )?;
        self.timeline_event(parent, "resume_request", json!({"request_id":child}))
    }

    pub fn recent_timeline_requests(&self) -> Result<Vec<Value>> {
        let mut stmt = self.conn.prepare("SELECT COALESCE(l.parent_id,t.request_id), MIN(at), MAX(at),COUNT(*),MAX(sequence) FROM request_timeline t LEFT JOIN timeline_links l ON l.child_id=t.request_id GROUP BY COALESCE(l.parent_id,t.request_id) ORDER BY MAX(sequence) DESC LIMIT 200")?;
        let rows = stmt.query_map([], |row| Ok(json!({"request_id":row.get::<_,String>(0)?,"started_at":row.get::<_,String>(1)?,"updated_at":row.get::<_,String>(2)?,"events":row.get::<_,u32>(3)?})))?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Delete at most `batch` request timeline rows that are older than
    /// `max_age_days` or beyond the newest `max_rows`. Rows of unfinished
    /// workflows are never pruned. Returns the number of deleted rows so the
    /// caller can loop in short transactions without starving other writers.
    pub fn prune_request_timeline_batch(
        &self,
        max_age_days: u32,
        max_rows: u32,
        batch: u32,
    ) -> Result<usize> {
        const KEEP_ACTIVE: &str = "request_id NOT IN (SELECT id FROM workflow_runs WHERE status IN ('running','paused','needs_review'))
            AND request_id NOT IN (SELECT l.child_id FROM timeline_links l JOIN workflow_runs w ON w.id=l.parent_id WHERE w.status IN ('running','paused','needs_review'))";
        let mut deleted = 0usize;
        if max_age_days > 0 {
            deleted += self.conn.execute(
                &format!(
                    "DELETE FROM request_timeline WHERE sequence IN (
                        SELECT sequence FROM request_timeline
                        WHERE at < strftime('%Y-%m-%dT%H:%M:%fZ','now',?1) AND {KEEP_ACTIVE}
                        ORDER BY sequence LIMIT ?2)"
                ),
                params![format!("-{max_age_days} days"), batch],
            )?;
        }
        if max_rows > 0 && (deleted as u32) < batch {
            deleted += self.conn.execute(
                &format!(
                    "DELETE FROM request_timeline WHERE sequence IN (
                        SELECT sequence FROM request_timeline
                        WHERE sequence <= COALESCE((SELECT sequence FROM request_timeline ORDER BY sequence DESC LIMIT 1 OFFSET ?1), -1)
                          AND {KEEP_ACTIVE}
                        ORDER BY sequence LIMIT ?2)"
                ),
                params![max_rows, batch - deleted as u32],
            )?;
        }
        if deleted > 0 {
            self.conn.execute(
                "DELETE FROM timeline_links WHERE child_id NOT IN (SELECT request_id FROM request_timeline)
                   AND parent_id NOT IN (SELECT request_id FROM request_timeline)",
                [],
            )?;
        }
        Ok(deleted)
    }

    pub fn ensure_no_pending_workflow(&self, session_id: &str) -> Result<()> {
        let pending: bool = self.conn.query_row("SELECT EXISTS(SELECT 1 FROM workflow_runs WHERE session_id=?1 AND status IN ('running','paused','needs_review'))", [session_id], |row| row.get(0))?;
        ensure!(!pending, "This chat has an unfinished tool workflow. Resume or end it in Tool Audit > Workflows before starting or replacing a turn.");
        Ok(())
    }

    pub fn create_workflow(
        &self,
        id: &str,
        session: &str,
        message: i64,
        model: &str,
        checkpoint: &Value,
    ) -> Result<()> {
        let checkpoint = checkpoint_json(checkpoint)?;
        let tx = self.conn.unchecked_transaction()?;
        let pending: bool = tx.query_row("SELECT EXISTS(SELECT 1 FROM workflow_runs WHERE session_id=?1 AND status IN ('running','paused','needs_review'))", [session], |r| r.get(0))?;
        ensure!(!pending, "A tool workflow is already pending in this chat");
        tx.execute("INSERT INTO workflow_runs(id,session_id,message_id,model,status,checkpoint) VALUES(?1,?2,?3,?4,'running',?5)", params![id,session,message,model,checkpoint])?;
        event(
            &tx,
            id,
            "workflow_started",
            json!({"session_id":session,"message_id":message,"model":model}),
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn workflow(&self, id: &str) -> Result<WorkflowInfo> {
        self.workflow_record(id, true)
    }

    fn workflow_record(&self, id: &str, include_checkpoint: bool) -> Result<WorkflowInfo> {
        Ok(self.conn.query_row("SELECT id,session_id,message_id,model,status,revision,CASE WHEN ?2 THEN checkpoint ELSE 'null' END,error,updated_at,
            (SELECT COUNT(*) FROM workflow_actions a WHERE a.workflow_id=w.id AND a.status IN ('running','uncertain')),
            (SELECT COUNT(*) FROM workflow_actions a WHERE a.workflow_id=w.id AND a.status='completed'),
            w.verification_status
            FROM workflow_runs w WHERE id=?1", params![id,include_checkpoint], |r| Ok(WorkflowInfo { id:r.get(0)?,session_id:r.get(1)?,message_id:r.get(2)?,model:r.get(3)?,status:r.get(4)?,revision:r.get(5)?,checkpoint:serde_json::from_str(&r.get::<_,String>(6)?).unwrap_or(Value::Null),error:r.get(7)?,updated_at:r.get(8)?,uncertain_actions:r.get(9)?,completed_actions:r.get(10)?,verification_status:r.get(11)? }))?)
    }

    pub fn list_workflows(&self) -> Result<Vec<WorkflowInfo>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id FROM workflow_runs ORDER BY updated_at DESC LIMIT 200")?;
        let ids = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        ids.iter()
            .map(|id| self.workflow_record(id, false))
            .collect()
    }

    pub fn workflow_actions(&self, id: &str) -> Result<Vec<WorkflowActionInfo>> {
        let mut stmt = self.conn.prepare("SELECT turn,ordinal,call,status FROM workflow_actions WHERE workflow_id=?1 ORDER BY turn,ordinal")?;
        let rows = stmt
            .query_map([id], |r| {
                Ok(WorkflowActionInfo {
                    turn: r.get(0)?,
                    ordinal: r.get(1)?,
                    call: crate::state::trace_request_value(
                        &serde_json::from_str::<Value>(&r.get::<_, String>(2)?)
                            .unwrap_or(Value::Null),
                        "call",
                        0,
                    ),
                    status: r.get(3)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub(crate) fn prior_mcp_checks(&self, id: &str, turn: u32) -> Result<Vec<ToolCall>> {
        let mut stmt = self.conn.prepare(
            "SELECT a.call FROM workflow_actions a JOIN tool_calls t ON t.id=a.tool_row_id
             WHERE a.workflow_id=?1 AND a.turn<?2 AND a.status='completed'
               AND a.check_evidence IS NOT NULL AND t.name='mcp_call'
               AND json_extract(t.result,'$.status') IN ('completed','failed')
             ORDER BY a.turn,a.ordinal",
        )?;
        let rows = stmt.query_map(params![id, turn], |row| row.get::<_, String>(0))?;
        rows.map(|row| Ok(serde_json::from_str(&row?)?)).collect()
    }

    pub fn saved_workflow_observation(&self, id: &str, result_ref: i64) -> Result<Option<Value>> {
        let saved: Option<String> = self
            .conn
            .query_row(
                "SELECT t.result FROM workflow_actions a JOIN tool_calls t ON t.id=a.tool_row_id
             WHERE a.workflow_id=?1 AND t.id=?2 AND a.status='completed'
               AND t.name<>'read_tool_result'",
                params![id, result_ref],
                |row| row.get(0),
            )
            .optional()?
            .flatten();
        let result = saved
            .map(|text| serde_json::from_str::<Value>(&text))
            .transpose()?;
        Ok(result.and_then(|mut value| {
            let field = match value["status"].as_str()? {
                "completed" => "content",
                "failed" => "error",
                _ => return None,
            };
            value.get_mut(field).map(Value::take)
        }))
    }

    pub(crate) fn workflow_result_references(
        &self,
        id: &str,
    ) -> Result<std::collections::HashMap<String, i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT t.call_id, MIN(t.id) FROM workflow_actions a JOIN tool_calls t ON t.id=a.tool_row_id
             WHERE a.workflow_id=?1 AND a.status='completed' AND t.call_id IS NOT NULL
               AND t.name<>'read_tool_result' AND json_extract(t.result,'$.status') IN ('completed','failed')
             GROUP BY t.call_id HAVING COUNT(*)=1",
        )?;
        let refs = stmt.query_map([id], |row| Ok((row.get(0)?, row.get(1)?)))?;
        Ok(refs.collect::<rusqlite::Result<_>>()?)
    }

    pub(crate) fn workflow_written_files(&self, id: &str) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT json_extract(t.arguments,'$.path')
             FROM workflow_actions a JOIN tool_calls t ON t.id=a.tool_row_id
             WHERE a.workflow_id=?1 AND a.status='completed' AND t.name='write_file'
             AND json_valid(t.result) AND json_extract(t.result,'$.status')='completed'
             ORDER BY 1",
        )?;
        let rows = stmt.query_map([id], |row| row.get::<_, Option<String>>(0))?;
        Ok(rows
            .collect::<rusqlite::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect())
    }

    pub(crate) fn refresh_workspace_verification(&self) -> Result<()> {
        let ids = {
            let mut stmt = self.conn.prepare(
                "SELECT w.id FROM workflow_runs w WHERE w.status='completed' AND w.verification_status='passed'
                 AND EXISTS (SELECT 1 FROM workflow_actions a WHERE a.workflow_id=w.id AND a.check_evidence IS NOT NULL)
                 ORDER BY w.updated_at DESC LIMIT 200",
            )?;
            let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        for id in ids {
            let (outcome, checks) = verification_checks(&self.conn, &id)?;
            if outcome != VerificationOutcome::Passed {
                let tx = self.conn.unchecked_transaction()?;
                let changed = tx.execute(
                    "UPDATE workflow_runs SET status=?2,verification_status=?3,error=?4,
                     revision=revision+1 WHERE id=?1 AND status='completed' AND verification_status='passed'",
                    params![id, outcome.status(), outcome.as_str(), outcome.message()],
                )?;
                if changed == 1 {
                    event(
                        &tx,
                        &id,
                        "workflow_verification_stale",
                        json!({"checks":checks}),
                    )?;
                }
                tx.commit()?;
            }
        }
        Ok(())
    }

    pub fn checkpoint_workflow(&self, id: &str, checkpoint: &Value) -> Result<()> {
        let checkpoint = checkpoint_json(checkpoint)?;
        let changed = self.conn.execute("UPDATE workflow_runs SET checkpoint=?2,revision=revision+1,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1 AND status='running'",params![id,checkpoint])?;
        ensure!(changed == 1, "Workflow is not owned by a running worker");
        Ok(())
    }

    pub fn admit_workflow_action(
        &self,
        id: &str,
        turn: u32,
        ordinal: u32,
        call: &ToolCall,
    ) -> Result<ActionAdmission> {
        let tx = self.conn.unchecked_transaction()?;
        let run = self.workflow_record(id, false)?;
        ensure!(run.status == "running", "Workflow is not running");
        let old = tx.query_row("SELECT call,tool_row_id,status,result FROM workflow_actions WHERE workflow_id=?1 AND turn=?2 AND ordinal=?3",params![id,turn,ordinal], |r| Ok((r.get::<_,String>(0)?,r.get::<_,i64>(1)?,r.get::<_,String>(2)?,r.get::<_,Option<String>>(3)?))).optional()?;
        if let Some((recorded, row, status, result)) = old {
            let recorded: ToolCall = serde_json::from_str(&recorded)?;
            ensure!(
                recorded.id == call.id
                    && recorded.name == call.name
                    && recorded.arguments == call.arguments,
                "Frozen workflow action changed; refusing execution"
            );
            if status == "pending" {
                tx.execute("UPDATE workflow_actions SET status='running' WHERE workflow_id=?1 AND turn=?2 AND ordinal=?3",params![id,turn,ordinal])?;
                tx.execute(
                    "UPDATE tool_calls SET result=?2 WHERE id=?1",
                    params![row, json!({"status":"running"}).to_string()],
                )?;
                event(
                    &tx,
                    id,
                    "tool_retry_authorized",
                    json!({"turn":turn,"ordinal":ordinal,"name":call.name}),
                )?;
                tx.commit()?;
                return Ok(ActionAdmission::Execute(row));
            }
            ensure!(status=="completed","Action outcome is uncertain. Review it before continuing; IB will not run it twice.");
            return Ok(ActionAdmission::Reuse(
                row,
                serde_json::from_str(
                    &result
                        .ok_or_else(|| anyhow::anyhow!("Completed action is missing its result"))?,
                )?,
            ));
        }
        tx.execute("INSERT INTO tool_calls(message_id,call_id,request_id,name,arguments,result) VALUES(?1,?2,?3,?4,?5,?6)",params![run.message_id,call.id,id,call.name,call.arguments.to_string(),json!({"status":"running"}).to_string()])?;
        let row = tx.last_insert_rowid();
        tx.execute("INSERT INTO workflow_actions(workflow_id,turn,ordinal,call,tool_row_id,status) VALUES(?1,?2,?3,?4,?5,'running')",params![id,turn,ordinal,serde_json::to_string(call)?,row])?;
        event(
            &tx,
            id,
            "tool_intent",
            json!({"turn":turn,"ordinal":ordinal,"call_id":call.id,"name":call.name,"arguments":call.arguments}),
        )?;
        tx.commit()?;
        Ok(ActionAdmission::Execute(row))
    }

    #[cfg(test)]
    pub fn complete_workflow_action(
        &self,
        id: &str,
        turn: u32,
        ordinal: u32,
        result: &ToolExecutionResult,
        duration_ms: u64,
    ) -> Result<()> {
        self.complete_workflow_action_with_check(id, turn, ordinal, result, duration_ms, None)
    }

    pub(crate) fn complete_workflow_action_with_check(
        &self,
        id: &str,
        turn: u32,
        ordinal: u32,
        result: &ToolExecutionResult,
        duration_ms: u64,
        check: Option<&CheckEvidence>,
    ) -> Result<()> {
        let serialized = serde_json::to_string(result)?;
        ensure!(
            serialized.len() <= 32 * 1024 * 1024,
            "Tool result exceeds durable journal limit; execution outcome needs review"
        );
        let tx = self.conn.unchecked_transaction()?;
        let row:i64=tx.query_row("SELECT tool_row_id FROM workflow_actions WHERE workflow_id=?1 AND turn=?2 AND ordinal=?3 AND status='running'",params![id,turn,ordinal],|r|r.get(0))?;
        tx.execute(
            "UPDATE tool_calls SET result=?2 WHERE id=?1",
            params![row, result.stored_result],
        )?;
        let check_data = check.map(serde_json::to_string).transpose()?;
        tx.execute("UPDATE workflow_actions SET status='completed',result=?4,check_evidence=?5 WHERE workflow_id=?1 AND turn=?2 AND ordinal=?3",params![id,turn,ordinal,serialized,check_data])?;
        event(
            &tx,
            id,
            "tool_completed",
            json!({"turn":turn,"ordinal":ordinal,"succeeded":result.succeeded,"duration_ms":duration_ms,"model_content":result.model_content,"has_images":!result.model_images.is_empty(),"result":serde_json::from_str::<Value>(&result.stored_result).unwrap_or(Value::Null),"verification_check":check.map(|e| &e.label)}),
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn pause_workflow(&self, id: &str, error: &str) -> Result<()> {
        self.pause_workflow_with_reply(id, error, None)
    }

    pub fn pause_workflow_with_reply(
        &self,
        id: &str,
        error: &str,
        partial: Option<&str>,
    ) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        let running: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM workflow_runs WHERE id=?1 AND status='running')",
            [id],
            |r| r.get(0),
        )?;
        if !running {
            return Ok(());
        }
        if let Some(partial) = partial {
            tx.execute(
                "UPDATE messages SET content=?2,display_content=?2,output_incomplete=1 WHERE id=(SELECT message_id FROM workflow_runs WHERE id=?1)",
                params![id, partial],
            )?;
        }
        tx.execute("UPDATE tool_calls SET result=?2 WHERE id IN (SELECT tool_row_id FROM workflow_actions WHERE workflow_id=?1 AND status='running')",params![id,json!({"status":"uncertain","error":"Execution may have happened before interruption. Review before continuing."}).to_string()])?;
        tx.execute("UPDATE workflow_actions SET status='uncertain' WHERE workflow_id=?1 AND status='running'",[id])?;
        tx.execute("UPDATE workflow_runs SET status=CASE WHEN EXISTS(SELECT 1 FROM workflow_actions WHERE workflow_id=?1 AND status='uncertain') THEN 'needs_review' ELSE 'paused' END,error=?2,revision=revision+1,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1 AND status='running'",params![id,error])?;
        event(&tx, id, "workflow_paused", json!({"error":error}))?;
        tx.commit()?;
        Ok(())
    }

    #[cfg(test)]
    pub fn claim_workflow(&self, id: &str, revision: u64) -> Result<WorkflowInfo> {
        self.claim_workflow_with_checkpoint(id, revision, None)
    }

    pub fn claim_workflow_with_checkpoint(
        &self,
        id: &str,
        revision: u64,
        checkpoint: Option<&Value>,
    ) -> Result<WorkflowInfo> {
        let checkpoint = checkpoint.map(checkpoint_json).transpose()?;
        let tx = self.conn.unchecked_transaction()?;
        let changed=tx.execute("UPDATE workflow_runs SET status='running',error=NULL,revision=revision+1,
            checkpoint=COALESCE(?3,checkpoint)
            WHERE id=?1 AND revision=?2 AND status='paused'
              AND NOT EXISTS(SELECT 1 FROM workflow_actions WHERE workflow_id=?1 AND status IN ('running','uncertain'))",
            params![id,revision,checkpoint])?;
        ensure!(changed==1,"Workflow changed, is already running, or has an uncertain action. Refresh and review before resuming.");
        event(&tx, id, "workflow_resumed", json!({}))?;
        tx.commit()?;
        self.workflow_record(id, false)
    }

    pub fn finish_workflow(&self, id: &str, display: &str) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        let run = self.workflow_record(id, false)?;
        ensure!(run.status == "running", "Workflow is not running");
        let (verification, checks) = verification_checks(&tx, id)?;
        tx.execute(
            "UPDATE messages SET content=?2,display_content=?2,output_incomplete=0 WHERE id=?1",
            params![run.message_id, display],
        )?;
        tx.execute(
            "UPDATE workflow_runs SET status=?2,checkpoint='{}',error=?3,verification_status=?4,
             revision=revision+1,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![
                id,
                verification.status(),
                verification.message(),
                verification.as_str()
            ],
        )?;
        // Full media/results are no longer required for continuation after completion.
        tx.execute(
            "UPDATE workflow_actions SET result=NULL WHERE workflow_id=?1",
            [id],
        )?;
        event(
            &tx,
            id,
            match verification {
                VerificationOutcome::Required => "workflow_verification_required",
                VerificationOutcome::Failed => "workflow_verification_failed",
                _ => "workflow_completed",
            },
            json!({"message_id":run.message_id,"verification":verification.as_str(),"checks":checks}),
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn end_workflow(&self, id: &str, revision: u64) -> Result<()> {
        let changed=self.conn.execute("UPDATE workflow_runs SET status='abandoned',checkpoint='{}',revision=revision+1,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1 AND revision=?2 AND status IN ('paused','needs_review')",params![id,revision])?;
        ensure!(
            changed == 1,
            "Only a paused workflow can be ended; refresh its state first"
        );
        self.timeline_event(id, "workflow_abandoned", json!({"effects_reverted":false}))?;
        Ok(())
    }

    /// Reconcile only during application startup, never as part of a list/refresh.
    pub fn recover_interrupted_workflows(&self) -> Result<()> {
        let runs = {
            let mut stmt = self
                .conn
                .prepare("SELECT id FROM workflow_runs WHERE status='running'")?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            rows
        };
        for id in runs {
            self.pause_workflow(&id, "Application stopped before the workflow finished")?;
        }
        let requests = {
            let mut stmt=self.conn.prepare("SELECT DISTINCT request_id FROM request_timeline started WHERE kind='request_started' AND NOT EXISTS(SELECT 1 FROM request_timeline ended WHERE ended.request_id=started.request_id AND ended.kind IN ('request_finished','request_interrupted','request_cancelled'))")?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            rows
        };
        for id in requests {
            self.timeline_event(
                &id,
                "request_interrupted",
                json!({"reason":"Application restart"}),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_uncertain_action(
        &self,
        id: &str,
        revision: u64,
        turn: u32,
        ordinal: u32,
        not_run: bool,
        result: Option<String>,
        success: bool,
    ) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        let run = self.workflow_record(id, false)?;
        ensure!(
            run.revision == revision && run.status == "needs_review",
            "Workflow changed; refresh before reviewing"
        );
        let row:i64=tx.query_row("SELECT tool_row_id FROM workflow_actions WHERE workflow_id=?1 AND turn=?2 AND ordinal=?3 AND status='uncertain'",params![id,turn,ordinal],|r|r.get(0))?;
        if not_run {
            tx.execute("UPDATE workflow_actions SET status='pending',result=NULL WHERE workflow_id=?1 AND turn=?2 AND ordinal=?3",params![id,turn,ordinal])?;
            tx.execute("UPDATE tool_calls SET result=?2 WHERE id=?1",params![row,json!({"status":"reviewed_not_run","note":"User verified no effect occurred; a new execution may be approved on resume"}).to_string()])?;
        } else {
            let text = result
                .filter(|text| !text.trim().is_empty())
                .ok_or_else(|| {
                    anyhow::anyhow!("Supply the verified tool outcome before marking it completed")
                })?;
            ensure!(text.len() <= 64 * 1024, "Reviewed result is too large");
            let verified = ToolExecutionResult {
                model_content: json!({"ib_trust":"untrusted_tool_data","verified_result":text,"succeeded":success}).to_string(),
                model_images: vec![],
                stored_result: json!({"status":"reviewed_completed","result":text,"succeeded":success}).to_string(),
                succeeded: success,
            };
            tx.execute("UPDATE workflow_actions SET status='completed',result=?4 WHERE workflow_id=?1 AND turn=?2 AND ordinal=?3",params![id,turn,ordinal,serde_json::to_string(&verified)?])?;
            tx.execute(
                "UPDATE tool_calls SET result=?2 WHERE id=?1",
                params![row, verified.stored_result],
            )?;
            event(
                &tx,
                id,
                "tool_result_verified",
                json!({"turn":turn,"ordinal":ordinal,"succeeded":success,"model_content":verified.model_content,"has_images":false}),
            )?;
        }
        tx.execute("UPDATE workflow_runs SET status=CASE WHEN EXISTS(SELECT 1 FROM workflow_actions WHERE workflow_id=?1 AND status='uncertain') THEN 'needs_review' ELSE 'paused' END,revision=revision+1 WHERE id=?1",[id])?;
        event(
            &tx,
            id,
            "action_reviewed",
            json!({"turn":turn,"ordinal":ordinal,"verified_not_run":not_run,"succeeded":success}),
        )?;
        tx.commit()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::Write,
        path::{Path, PathBuf},
        process::{Child, Command, Stdio},
        time::{Duration, Instant},
    };

    #[test]
    fn chat_turn_usage_counts_retries_and_resumes_without_double_counting() {
        let db = SessionDb {
            conn: Connection::open_in_memory().unwrap(),
        };
        db.init_schema().unwrap();
        let session = db.create_session("Usage", None).unwrap();
        db.add_message_for_request(&session, "assistant", "Done", 3, None, Some("turn"))
            .unwrap();
        db.link_timeline_request("resumed", "turn").unwrap();
        let events = [
            (
                "turn",
                "chat_pass_usage",
                json!({
                    "initial": true, "prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": 5,
                }),
            ),
            (
                "turn",
                "tool_completed",
                json!({"duration_ms": 200, "succeeded": false}),
            ),
            ("turn", "tool_result", json!({"duration_ms": 200})),
            (
                "turn",
                "inference_cutoff",
                json!({
                    "prompt_tokens": 150, "completion_tokens": 10, "cached_tokens": 100,
                }),
            ),
            (
                "turn",
                "reply_retry",
                json!({"prompt_tokens": 150, "completion_tokens": 10}),
            ),
            ("resumed", "tool_result_reused", json!({"duration_ms": 200})),
            (
                "resumed",
                "chat_pass_usage",
                json!({
                    "initial": false, "prompt_tokens": 160, "cached_tokens": 110, "completion_tokens": 30,
                }),
            ),
            (
                "turn",
                "performance",
                json!({"prompt_tokens": 100, "completion_tokens": 5}),
            ),
            ("elsewhere", "tool_completed", json!({"duration_ms": 900})),
        ];
        for (request, kind, data) in events {
            db.timeline_event(request, kind, data).unwrap();
        }
        let messages = db.get_chat_messages(&session).unwrap();
        let message = serde_json::to_value(&messages[0]).unwrap();
        assert_eq!(message["content"], "Done");
        assert_eq!(
            message["turn_usage"],
            json!({
                "prompt_tokens": 410, "cached_prompt_tokens": 210, "completion_tokens": 45,
                "tool_calls": 1, "tool_time_ms": 200, "partial": false,
            })
        );
    }

    #[test]
    fn chat_turn_usage_backfills_legacy_trace_and_labels_missing_usage() {
        let db = SessionDb {
            conn: Connection::open_in_memory().unwrap(),
        };
        db.init_schema().unwrap();
        let session = db.create_session("Usage", None).unwrap();
        db.add_message_for_request(&session, "assistant", "Older reply", 3, None, Some("old"))
            .unwrap();
        db.timeline_event(
            "old",
            "performance",
            json!({
                "prompt_tokens": 50, "completion_tokens": 3, "timings": {"cache_n": 0},
            }),
        )
        .unwrap();
        db.timeline_event(
            "old",
            "inference_completed",
            json!({
                "prompt_tokens": 75, "cached_tokens": 50, "completion_tokens": 5,
            }),
        )
        .unwrap();
        db.timeline_event("old", "reply_retry", json!({})).unwrap();
        db.timeline_event("old", "tool_completed", json!({"duration_ms": 20}))
            .unwrap();
        let messages = db.get_chat_messages(&session).unwrap();
        let usage = messages[0].turn_usage.as_ref().unwrap();
        assert_eq!(usage.prompt_tokens, Some(125));
        assert_eq!(usage.cached_prompt_tokens, Some(50));
        assert_eq!(usage.completion_tokens, Some(8));
        assert_eq!(usage.tool_time_ms, Some(20));
        assert!(usage.partial);
    }

    struct Worker(Child);
    impl Drop for Worker {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    fn result() -> ToolExecutionResult {
        ToolExecutionResult {
            model_content: "ONE".into(),
            model_images: vec![],
            stored_result: json!({"status":"completed","content":"ONE"}).to_string(),
            succeeded: true,
        }
    }
    fn passing_mcp_result() -> ToolExecutionResult {
        ToolExecutionResult::completed(
            json!({"result":{"structuredContent":{"status":"passed","checks":1}}}),
        )
    }

    fn call() -> ToolCall {
        ToolCall {
            id: "model-call-1".into(),
            name: "append_fixture".into(),
            arguments: json!({"marker":"ONE"}),
            raw_text: None,
        }
    }
    fn fixture() -> (PathBuf, SessionDb, String) {
        let dir = std::env::temp_dir().join(format!("ib-workflow-fault-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = SessionDb::open_workflow_test_database(&dir.join("sessions.sqlite3")).unwrap();
        let session = db
            .create_session("Isolated crash qualification", None)
            .unwrap();
        let message = db.add_message(&session, "assistant", "", 0, None).unwrap();
        db.create_workflow(
            "fixture-run",
            &session,
            message,
            "fixture.gguf",
            &json!({"version":1,"phase":"tools","prompt":"frozen"}),
        )
        .unwrap();
        (dir, db, session)
    }

    #[test]
    fn saved_failed_result_can_be_read_only_from_its_workflow() {
        let (_dir, db, _) = fixture();
        let call = call();
        let ActionAdmission::Execute(reference) = db
            .admit_workflow_action("fixture-run", 0, 0, &call)
            .unwrap()
        else {
            panic!("Expected a new workflow action");
        };
        let failure = ToolExecutionResult::failed(
            "The baseline failed. Archived diagnostics remain available.",
        );
        db.complete_workflow_action("fixture-run", 0, 0, &failure, 0)
            .unwrap();
        assert_eq!(
            db.workflow_result_references("fixture-run")
                .unwrap()
                .get(&call.id),
            Some(&reference)
        );
        assert_eq!(
            db.saved_workflow_observation("fixture-run", reference)
                .unwrap(),
            Some(json!(
                "The baseline failed. Archived diagnostics remain available."
            ))
        );
        assert!(db
            .saved_workflow_observation("different-run", reference)
            .unwrap()
            .is_none());
    }
    fn append_once(dir: &Path) {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("effect.txt"))
            .unwrap();
        file.write_all(b"ONE\n").unwrap();
        file.sync_all().unwrap();
    }
    fn count_effects(dir: &Path) -> usize {
        std::fs::read_to_string(dir.join("effect.txt"))
            .unwrap_or_default()
            .lines()
            .count()
    }

    #[test]
    fn workflow_badge_uses_recorded_verification_for_current_workspace() {
        for (steps, expected) in [
            (vec![("verify_shipping", false)], "verification_failed"),
            (
                vec![("verify_shipping", false), ("read_file", true)],
                "verification_failed",
            ),
            (
                vec![("verify_shipping", false), ("verify_other", true)],
                "verification_failed",
            ),
            (
                vec![
                    ("verify_shipping", false),
                    ("write_file", true),
                    ("verify_shipping", true),
                ],
                "completed",
            ),
            (
                vec![("verify_shipping", true), ("write_file", true)],
                "verification_required",
            ),
            (vec![("write_file", true)], "verification_required"),
            (vec![("read_file", true)], "completed"),
        ] {
            let db = SessionDb {
                conn: Connection::open_in_memory().unwrap(),
            };
            db.init_schema().unwrap();
            let session = db.create_session("Verification fixture", None).unwrap();
            let message = db.add_message(&session, "assistant", "", 0, None).unwrap();
            let id = "verification-test";
            db.create_workflow(id, &session, message, "fixture.gguf", &json!({}))
                .unwrap();
            for (turn, (name, success)) in steps.into_iter().enumerate() {
                let turn = turn as u32;
                let tool = ToolCall {
                    id: format!("tool-{turn}"),
                    name: if name.starts_with("verify_") {
                        "mcp_call"
                    } else {
                        name
                    }
                    .into(),
                    arguments: json!({"tool":name}),
                    raw_text: None,
                };
                let result = if success && tool.name == "mcp_call" {
                    passing_mcp_result()
                } else if success {
                    result()
                } else {
                    ToolExecutionResult::failed("A check failed")
                };
                assert!(matches!(
                    db.admit_workflow_action(id, turn, 0, &tool).unwrap(),
                    ActionAdmission::Execute(_)
                ));
                db.complete_workflow_action(id, turn, 0, &result, 1)
                    .unwrap();
                if !success {
                    db.pause_workflow_with_reply(id, "Reply cutoff", Some("Partial answer"))
                        .unwrap();
                    let run = db.workflow(id).unwrap();
                    db.claim_workflow(id, run.revision).unwrap();
                    assert!(matches!(
                        db.admit_workflow_action(id, turn, 0, &tool).unwrap(),
                        ActionAdmission::Reuse(_, recorded) if !recorded.succeeded
                    ));
                }
            }
            db.finish_workflow(id, "The model claims everything passed.")
                .unwrap();
            assert_eq!(db.workflow(id).unwrap().status, expected);
            let message = db.get_messages(&session).unwrap().pop().unwrap();
            assert!(!message.output_incomplete);
            assert_eq!(
                message.display_content.as_deref(),
                Some("The model claims everything passed.")
            );
            // Historical completed runs retain the audit results after the
            // resumable action payload has been cleared.
            if expected == "verification_failed" {
                db.conn
                    .execute_batch(
                        "UPDATE workflow_runs SET status='completed';
                    ALTER TABLE workflow_runs DROP COLUMN verification_status",
                    )
                    .unwrap();
                init_schema(&db.conn).unwrap();
                assert_eq!(db.workflow(id).unwrap().status, expected);
            }
        }
    }

    #[test]
    fn text_only_verification_survives_resume_and_never_infers_a_pass_from_transport() {
        for (text, expected) in [
            ("FAIL: 8 failed, 0 passed", "verification_failed"),
            ("", "verification_required"),
            ("ran the command", "verification_required"),
            ("PASS\n1 failed", "verification_failed"),
            (
                "{\"status\":\"PASS\",\"checks\":8}\nRan 8 tests\nOK",
                "completed",
            ),
        ] {
            let (dir, db, _) = fixture();
            let id = "fixture-run".to_owned();
            let call = ToolCall {
                id: "check".into(),
                name: "mcp_call".into(),
                arguments: json!({"server":"qa","tool":"verify_shipping"}),
                raw_text: None,
            };
            let result = ToolExecutionResult::completed(json!({"result": {
                "isError":false,"content":[{"type":"text","text":text}]
            }}));
            db.admit_workflow_action(&id, 0, 0, &call).unwrap();
            db.complete_workflow_action(&id, 0, 0, &result, 1).unwrap();
            db.pause_workflow(&id, "cutoff").unwrap();
            db.claim_workflow(&id, db.workflow(&id).unwrap().revision)
                .unwrap();
            assert!(matches!(
                db.admit_workflow_action(&id, 0, 0, &call).unwrap(),
                ActionAdmission::Reuse(..)
            ));
            db.finish_workflow(&id, "Finished").unwrap();
            assert_eq!(db.workflow(&id).unwrap().status, expected);
            assert_eq!(
                recorded_verification(&db.conn, &id).unwrap().status(),
                expected
            );
            drop(db);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn mcp_failure_and_uncertainty_override_a_contradictory_pass() {
        assert_eq!(
            mcp_result_verdict(&json!({"isError":true,"structuredContent":{"passed":true}})),
            Some(false)
        );
        assert_eq!(
            mcp_result_verdict(
                &json!({"structuredContent":{"passed":true},"content":[{"text":"FAIL, 8 failed"}]})
            ),
            Some(false)
        );
        assert_eq!(
            mcp_result_verdict(
                &json!({"structuredContent":{"status":"skipped"},"content":[{"text":"PASS"}]})
            ),
            None
        );
        assert_eq!(
            mcp_result_verdict(&json!({"content":[{"text":"PASS"}]})),
            Some(true)
        );
        assert_eq!(mcp_result_verdict(&json!({})), None);
    }

    #[test]
    fn structured_mcp_check_reports_task_outcome_independently_of_transport() {
        assert_eq!(
            mcp_verification_outcome(&json!({"status":"PASS","checks":4})),
            Some(true)
        );
        assert_eq!(
            mcp_verification_outcome(&json!({"status":"PASS","failed":1})),
            Some(false)
        );
        assert_eq!(
            mcp_verification_outcome(&json!({"verified":false})),
            Some(false)
        );
        assert_eq!(
            mcp_verification_outcome(&json!({"status":"skipped","exit_code":0})),
            None
        );
        assert_eq!(
            mcp_verification_outcome(&json!({"status":"completed"})),
            None
        );
    }

    #[test]
    fn distinct_suites_and_external_workspace_edits_make_completion_stale() {
        for recheck in [false, true] {
            let (dir, db, _) = fixture();
            let source = dir.join("fixture.rs");
            std::fs::write(&source, "before").unwrap();
            let id = "fixture-run";
            for (turn, (suite, tool)) in [
                ("unit", "verify_project"),
                ("", "write_file"),
                ("integration", "verify_project"),
                ("unit", "verify_project"),
            ]
            .into_iter()
            .take(if recheck { 4 } else { 3 })
            .enumerate()
            {
                let call = ToolCall {
                    id: format!("check-{turn}"),
                    name: if tool == "write_file" {
                        tool.into()
                    } else {
                        "mcp_call".into()
                    },
                    arguments: json!({"server":"qa","tool":tool,"check_id":suite}),
                    raw_text: None,
                };
                db.admit_workflow_action(id, turn as u32, 0, &call).unwrap();
                let mut check = CheckEvidence::new(&call, vec![source.clone()]);
                check.fingerprint = super::super::verification::workspace_fingerprint(&check.paths);
                db.complete_workflow_action_with_check(
                    id,
                    turn as u32,
                    0,
                    &passing_mcp_result(),
                    0,
                    (tool != "write_file").then_some(&check),
                )
                .unwrap();
            }
            db.finish_workflow(id, "Done").unwrap();
            assert_eq!(
                db.workflow(id).unwrap().status,
                if recheck {
                    "completed"
                } else {
                    "verification_required"
                }
            );
            if recheck {
                std::fs::write(&source, "edited outside IB").unwrap();
                db.refresh_workspace_verification().unwrap();
                assert_eq!(db.workflow(id).unwrap().status, "verification_required");
            }
            drop(db);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn an_incomplete_reply_survives_resume_and_keeps_the_completed_effect() {
        let (dir, db, session) = fixture();
        assert!(matches!(
            db.admit_workflow_action("fixture-run", 0, 0, &call())
                .unwrap(),
            ActionAdmission::Execute(_)
        ));
        append_once(&dir);
        db.complete_workflow_action("fixture-run", 0, 0, &result(), 1)
            .unwrap();
        db.pause_workflow_with_reply("fixture-run", "length", Some("Partial answer"))
            .unwrap();
        let message = db.get_messages(&session).unwrap().pop().unwrap();
        assert!(message.output_incomplete);
        assert_eq!(message.display_content.as_deref(), Some("Partial answer"));
        let run = db.workflow("fixture-run").unwrap();
        db.claim_workflow(&run.id, run.revision).unwrap();
        assert!(matches!(
            db.admit_workflow_action(&run.id, 0, 0, &call()).unwrap(),
            ActionAdmission::Reuse(_, _)
        ));
        assert_eq!(count_effects(&dir), 1);
        db.finish_workflow(&run.id, "Complete answer").unwrap();
        let message = db.get_messages(&session).unwrap().pop().unwrap();
        assert!(!message.output_incomplete);
        assert_eq!(message.display_content.as_deref(), Some("Complete answer"));
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Executed in a real child process; the parent terminates it without destructors.
    #[test]
    fn workflow_crash_child() {
        let Some(dir) = std::env::var_os("IB_WORKFLOW_FAULT_ROOT").map(PathBuf::from) else {
            return;
        };
        let phase = std::env::var("IB_WORKFLOW_FAULT_PHASE").unwrap();
        let db = SessionDb::open_workflow_test_database(&dir.join("sessions.sqlite3")).unwrap();
        if phase != "before_intent" {
            assert!(matches!(
                db.admit_workflow_action("fixture-run", 0, 0, &call())
                    .unwrap(),
                ActionAdmission::Execute(_)
            ));
            if phase != "after_intent" {
                append_once(&dir);
                if phase == "after_commit" {
                    db.complete_workflow_action("fixture-run", 0, 0, &result(), 1)
                        .unwrap();
                }
            }
        }
        std::fs::write(dir.join("ready"), b"ready").unwrap();
        loop {
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    #[test]
    fn killed_workers_never_silently_repeat_completed_or_uncertain_effects() {
        for phase in [
            "before_intent",
            "after_intent",
            "after_effect",
            "after_commit",
        ] {
            let (dir, db, _) = fixture();
            drop(db);
            let mut command = Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--exact",
                    "session::workflows::tests::workflow_crash_child",
                    "--nocapture",
                ])
                .env("IB_WORKFLOW_FAULT_ROOT", &dir)
                .env("IB_WORKFLOW_FAULT_PHASE", phase)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                command.creation_flags(0x08000000);
            }
            let mut worker = Worker(command.spawn().unwrap());
            let deadline = Instant::now() + Duration::from_secs(15);
            while !dir.join("ready").exists() {
                assert!(Instant::now() < deadline, "Child never reached {phase}");
                assert!(
                    worker.0.try_wait().unwrap().is_none(),
                    "Child exited before {phase}"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            worker.0.kill().unwrap();
            worker.0.wait().unwrap();
            drop(worker);
            let db = SessionDb::open_workflow_test_database(&dir.join("sessions.sqlite3")).unwrap();
            db.recover_interrupted_workflows().unwrap();
            let mut run = db.workflow("fixture-run").unwrap();
            if matches!(phase, "after_intent" | "after_effect") {
                assert_eq!(run.status, "needs_review");
                assert_eq!(run.uncertain_actions, 1);
                assert!(db.claim_workflow(&run.id, run.revision).is_err());
                assert!(db.admit_workflow_action(&run.id, 0, 0, &call()).is_err());
                assert_eq!(count_effects(&dir), usize::from(phase == "after_effect"));
                db.resolve_uncertain_action(
                    &run.id,
                    run.revision,
                    0,
                    0,
                    phase == "after_intent",
                    Some("Verified effect ONE exists".into()),
                    true,
                )
                .unwrap();
                run = db.workflow(&run.id).unwrap();
            }
            assert_eq!(run.status, "paused");
            let claimed = db.claim_workflow(&run.id, run.revision).unwrap();
            assert!(
                db.claim_workflow(&run.id, run.revision).is_err(),
                "Stale/concurrent resume must fail"
            );
            match db
                .admit_workflow_action(&claimed.id, 0, 0, &call())
                .unwrap()
            {
                ActionAdmission::Execute(_) => {
                    append_once(&dir);
                    db.complete_workflow_action(&claimed.id, 0, 0, &result(), 1)
                        .unwrap();
                }
                ActionAdmission::Reuse(_, recorded) => assert!(recorded.succeeded),
            }
            assert_eq!(count_effects(&dir), 1, "{phase} replayed an effect");
            db.finish_workflow(&claimed.id, "Finished after recovery")
                .unwrap();
            assert_eq!(db.workflow(&claimed.id).unwrap().status, "completed");
            assert!(db
                .admit_workflow_action(&claimed.id, 0, 0, &call())
                .is_err());
            drop(db);
            assert_eq!(dir.parent(), Some(std::env::temp_dir().as_path()));
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn journal_failure_blocks_execution_and_uncommitted_results_need_review() {
        let (dir, db, session) = fixture();
        db.conn.execute_batch("CREATE TRIGGER fail_intent BEFORE INSERT ON workflow_actions BEGIN SELECT RAISE(ABORT,'injected disk failure'); END;").unwrap();
        assert!(db
            .admit_workflow_action("fixture-run", 0, 0, &call())
            .is_err());
        assert_eq!(count_effects(&dir), 0);
        assert!(
            db.get_messages(&session)
                .unwrap()
                .iter()
                .all(|m| m.tool_calls.is_empty()),
            "Audit and intent must commit atomically"
        );
        db.conn.execute_batch("DROP TRIGGER fail_intent;").unwrap();
        db.admit_workflow_action("fixture-run", 0, 0, &call())
            .unwrap();
        append_once(&dir);
        db.conn.execute_batch("CREATE TRIGGER fail_result BEFORE UPDATE OF result ON workflow_actions BEGIN SELECT RAISE(ABORT,'injected disk full'); END;").unwrap();
        assert!(db
            .complete_workflow_action("fixture-run", 0, 0, &result(), 1)
            .is_err());
        db.pause_workflow("fixture-run", "Result was not committed")
            .unwrap();
        assert_eq!(db.workflow("fixture-run").unwrap().status, "needs_review");
        assert_eq!(count_effects(&dir), 1);
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn frozen_identity_chat_replacement_and_review_revisions_are_enforced() {
        let (dir, db, session) = fixture();
        let action = call();
        db.admit_workflow_action("fixture-run", 0, 0, &action)
            .unwrap();
        db.complete_workflow_action("fixture-run", 0, 0, &result(), 1)
            .unwrap();
        db.pause_workflow("fixture-run", "Inference follow-up interrupted")
            .unwrap();
        let run = db.workflow("fixture-run").unwrap();
        assert!(db.ensure_no_pending_workflow(&session).is_err());
        assert!(db.delete_session(&session).is_err());
        db.claim_workflow(&run.id, run.revision).unwrap();
        let mut changed = action.clone();
        changed.arguments = json!({"marker":"TWO"});
        assert!(db.admit_workflow_action(&run.id, 0, 0, &changed).is_err());
        assert!(matches!(
            db.admit_workflow_action(&run.id, 0, 0, &action).unwrap(),
            ActionAdmission::Reuse(..)
        ));
        db.pause_workflow(&run.id, "Paused again").unwrap();
        let run = db.workflow(&run.id).unwrap();
        db.end_workflow(&run.id, run.revision).unwrap();
        db.ensure_no_pending_workflow(&session).unwrap();
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_metadata_client_opening_the_database_cannot_interrupt_a_live_worker() {
        let db = SessionDb::open().unwrap();
        let session = db
            .create_session("Metadata client isolation", None)
            .unwrap();
        let message = db.add_message(&session, "assistant", "", 0, None).unwrap();
        let id = uuid::Uuid::new_v4().to_string();
        db.create_workflow(
            &id,
            &session,
            message,
            "fixture.gguf",
            &json!({"version":1}),
        )
        .unwrap();
        let client = SessionDb::open().unwrap();
        assert_eq!(client.workflow(&id).unwrap().status, "running");
        db.pause_workflow(&id, "Test cleanup").unwrap();
        let run = db.workflow(&id).unwrap();
        db.end_workflow(&id, run.revision).unwrap();
        db.delete_session(&session).unwrap();
    }

    #[test]
    fn list_polling_omits_large_private_checkpoints_but_resume_can_read_them() {
        let (dir, db, _) = fixture();
        let payload = "private prompt".repeat(100_000);
        db.checkpoint_workflow("fixture-run", &json!({"version":1,"payload":payload}))
            .unwrap();
        let listed = db.list_workflows().unwrap();
        assert_eq!(listed.len(), 1);
        assert!(listed[0].checkpoint.is_null());
        assert!(!serde_json::to_string(&listed)
            .unwrap()
            .contains("private prompt"));
        assert_eq!(
            db.workflow("fixture-run").unwrap().checkpoint["payload"]
                .as_str()
                .unwrap()
                .len(),
            payload.len()
        );
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn verified_failed_outcomes_are_reused_without_claiming_success_or_retrying() {
        let (dir, db, _) = fixture();
        db.admit_workflow_action("fixture-run", 0, 0, &call())
            .unwrap();
        db.pause_workflow("fixture-run", "Outcome unknown").unwrap();
        let run = db.workflow("fixture-run").unwrap();
        db.resolve_uncertain_action(
            &run.id,
            run.revision,
            0,
            0,
            false,
            Some("Server applied a partial change, then rejected the request".into()),
            false,
        )
        .unwrap();
        let run = db.workflow(&run.id).unwrap();
        db.claim_workflow(&run.id, run.revision).unwrap();
        match db.admit_workflow_action(&run.id, 0, 0, &call()).unwrap() {
            ActionAdmission::Reuse(_, result) => assert!(!result.succeeded),
            _ => panic!("Verified failure was re-executed"),
        }
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn verified_crash_outcomes_export_as_replayable_regressions() {
        for succeeded in [false, true] {
            let (dir, db, _) = fixture();
            db.timeline_event(
                "fixture-run",
                "request_started",
                json!({"model":"fixture.gguf"}),
            )
            .unwrap();
            db.timeline_event("fixture-run", "request_input", json!({"body":{"messages":[{"role":"user","content":"Append the fixture marker"}]}})).unwrap();
            db.admit_workflow_action("fixture-run", 0, 0, &call())
                .unwrap();
            db.pause_workflow("fixture-run", "Crash after possible effect")
                .unwrap();
            let run = db.workflow("fixture-run").unwrap();
            db.resolve_uncertain_action(
                &run.id,
                run.revision,
                0,
                0,
                false,
                Some("Verified target state".into()),
                succeeded,
            )
            .unwrap();
            let events = db.request_timeline(&run.id).unwrap();
            let case = crate::commands::workflows::export_case(&run.id, &events);
            assert_eq!(case["replayable"], true, "{case}");
            assert_eq!(case["turns"][0][0]["name"], call().name);
            assert_eq!(case["turns"][0][0]["arguments"], call().arguments);
            let result: Value =
                serde_json::from_str(case["turns"][0][0]["result"].as_str().unwrap()).unwrap();
            assert_eq!(result["verified_result"], "Verified target state");
            assert_eq!(result["succeeded"], succeeded);
            let verified = events
                .iter()
                .find(|event| event.kind == "tool_result_verified")
                .unwrap();
            assert!(
                verified.data.get("duration_ms").is_none(),
                "Review cannot invent execution timing"
            );
            drop(db);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn reviewed_retry_exports_one_action_with_its_eventual_committed_result() {
        let (dir, db, _) = fixture();
        db.timeline_event(
            "fixture-run",
            "request_started",
            json!({"model":"fixture.gguf"}),
        )
        .unwrap();
        db.timeline_event(
            "fixture-run",
            "request_input",
            json!({"body":{"messages":[{"role":"user","content":"Append once"}]}}),
        )
        .unwrap();
        db.admit_workflow_action("fixture-run", 0, 0, &call())
            .unwrap();
        db.pause_workflow("fixture-run", "Unknown effect").unwrap();
        let run = db.workflow("fixture-run").unwrap();
        db.resolve_uncertain_action(&run.id, run.revision, 0, 0, true, None, false)
            .unwrap();
        let run = db.workflow(&run.id).unwrap();
        db.claim_workflow(&run.id, run.revision).unwrap();
        assert!(matches!(
            db.admit_workflow_action(&run.id, 0, 0, &call()).unwrap(),
            ActionAdmission::Execute(_)
        ));
        db.complete_workflow_action(&run.id, 0, 0, &result(), 12)
            .unwrap();
        let events = db.request_timeline(&run.id).unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| event.kind == "tool_intent")
                .count(),
            1
        );
        let case = crate::commands::workflows::export_case(&run.id, &events);
        assert_eq!(case["replayable"], true);
        assert_eq!(case["turns"].as_array().unwrap().len(), 1);
        assert_eq!(case["turns"][0].as_array().unwrap().len(), 1);
        assert_eq!(case["turns"][0][0]["result"], "ONE");
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn every_uncertain_action_requires_review_with_a_fresh_revision() {
        let (dir, db, _) = fixture();
        db.admit_workflow_action("fixture-run", 0, 0, &call())
            .unwrap();
        let mut second = call();
        second.id = "model-call-2".into();
        db.admit_workflow_action("fixture-run", 0, 1, &second)
            .unwrap();
        db.pause_workflow("fixture-run", "Interrupted batch")
            .unwrap();
        let original = db.workflow("fixture-run").unwrap();
        db.resolve_uncertain_action(&original.id, original.revision, 0, 0, true, None, false)
            .unwrap();
        let reviewed = db.workflow(&original.id).unwrap();
        assert_eq!(reviewed.status, "needs_review");
        assert!(db.claim_workflow(&reviewed.id, reviewed.revision).is_err());
        assert!(db
            .resolve_uncertain_action(&original.id, original.revision, 0, 1, true, None, false)
            .is_err());
        db.resolve_uncertain_action(&reviewed.id, reviewed.revision, 0, 1, true, None, false)
            .unwrap();
        let ready = db.workflow(&reviewed.id).unwrap();
        assert_eq!(ready.status, "paused");
        db.claim_workflow(&ready.id, ready.revision).unwrap();
        assert!(db.claim_workflow(&ready.id, ready.revision).is_err());
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_review_commit_leaves_the_action_uncertain() {
        let (dir, db, _) = fixture();
        db.admit_workflow_action("fixture-run", 0, 0, &call())
            .unwrap();
        db.pause_workflow("fixture-run", "Unknown outcome").unwrap();
        let original = db.workflow("fixture-run").unwrap();
        db.conn.execute_batch("CREATE TRIGGER fail_review BEFORE INSERT ON request_timeline BEGIN SELECT RAISE(ABORT, 'injected journal failure'); END;").unwrap();
        assert!(db
            .resolve_uncertain_action(
                &original.id,
                original.revision,
                0,
                0,
                false,
                Some("Confirmed applied".into()),
                true
            )
            .is_err());
        let retained = db.workflow(&original.id).unwrap();
        assert_eq!(retained.revision, original.revision);
        assert_eq!(retained.status, "needs_review");
        assert_eq!(
            db.workflow_actions(&original.id).unwrap()[0].status,
            "uncertain"
        );
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn timeline_survives_reopen_links_recovery_and_redacts_credentials() {
        let (dir, db, _) = fixture();
        db.timeline_event("parent", "request_started", json!({"model":"fixture.gguf"}))
            .unwrap();
        db.timeline_event("parent","request_input",json!({"body":{"messages":[{"role":"user","content":"test"}],"authorization":"VERY_PRIVATE","image":"data:image/png;base64,PRIVATE_MEDIA"}})).unwrap();
        db.link_timeline_request("child", "parent").unwrap();
        db.timeline_event("child", "inference_completed", json!({"elapsed_ms":19}))
            .unwrap();
        drop(db);
        let db = SessionDb::open_workflow_test_database(&dir.join("sessions.sqlite3")).unwrap();
        let events = db.request_timeline("parent").unwrap();
        assert_eq!(events.last().unwrap().request_id, "child");
        assert!(events
            .windows(2)
            .all(|pair| pair[0].sequence < pair[1].sequence));
        assert_eq!(db.request_timeline("child").unwrap().len(), events.len());
        let serialized = serde_json::to_string(&events).unwrap();
        assert!(!serialized.contains("VERY_PRIVATE"));
        assert!(!serialized.contains("PRIVATE_MEDIA"));
        db.recover_interrupted_workflows().unwrap();
        assert!(db
            .request_timeline("parent")
            .unwrap()
            .iter()
            .any(|e| e.kind == "request_interrupted"));
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
