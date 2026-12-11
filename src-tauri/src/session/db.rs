use anyhow::Result;
use rusqlite::Connection;
use std::path::PathBuf;

const AUTOMATIC_CHAT_PREFIX: &str = "Chat ";

fn is_legacy_automatic_chat_name(name: &str) -> bool {
    let Some(number) = name.strip_prefix(AUTOMATIC_CHAT_PREFIX) else {
        return false;
    };

    !number.is_empty()
        && !number.starts_with('0')
        && number.bytes().all(|character| character.is_ascii_digit())
}

pub struct SessionDb {
    pub(super) conn: Connection,
}

impl SessionDb {
    pub fn open() -> Result<Self> {
        let path = Self::db_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(&path)?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    fn db_path() -> PathBuf {
        crate::config::app_support_dir().join("sessions.db")
    }

    /// Switch to WAL. Changing the journal mode can report SQLITE_BUSY without
    /// consulting the busy handler while another connection is closing or
    /// checkpointing, so retry briefly; skip entirely when already in WAL.
    fn enable_wal(&self) -> Result<()> {
        let mut attempt = 0;
        loop {
            let result = self
                .conn
                .query_row("PRAGMA journal_mode", [], |row| row.get::<_, String>(0))
                .and_then(|mode| {
                    if mode.eq_ignore_ascii_case("wal") {
                        Ok(())
                    } else {
                        self.conn.execute_batch("PRAGMA journal_mode=WAL;")
                    }
                });
            match result {
                Err(rusqlite::Error::SqliteFailure(error, _))
                    if error.code == rusqlite::ErrorCode::DatabaseBusy && attempt < 50 =>
                {
                    attempt += 1;
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                other => return Ok(other?),
            }
        }
    }

    pub(super) fn init_schema(&self) -> Result<()> {
        self.conn.busy_timeout(std::time::Duration::from_secs(5))?;
        self.enable_wal()?;
        // Workflow intent must survive a system crash once a tool is allowed
        // to run. Keep WAL commits durable. Timeline writes still batch
        // multiple events into one commit on the background writer.
        self.conn.execute_batch("PRAGMA synchronous=FULL;")?;
        self.conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS sessions (
                id          TEXT PRIMARY KEY,
                name        TEXT,
                model_id    TEXT,
                tool_policy_override TEXT,
                automatic_name INTEGER NOT NULL DEFAULT 0,
                pinned      INTEGER NOT NULL DEFAULT 0,
                created_at  TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS messages (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id        TEXT NOT NULL REFERENCES sessions(id),
                role              TEXT NOT NULL,
                request_id        TEXT,
                content           TEXT,
                display_content   TEXT,
                reasoning_content TEXT,
                image_base64      TEXT,
                additional_images_json TEXT,
                image_path        TEXT,
                image_metadata    TEXT,
                token_count       INTEGER DEFAULT 0,
                tokens_evaluated  INTEGER,
                tokens_predicted  INTEGER,
                output_incomplete INTEGER NOT NULL DEFAULT 0,
                created_at        TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS tool_calls (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id  INTEGER NOT NULL REFERENCES messages(id),
                call_id     TEXT,
                request_id  TEXT,
                name        TEXT NOT NULL,
                arguments   TEXT,
                result      TEXT
            );

            CREATE TABLE IF NOT EXISTS tool_audit_view_state (
                singleton         INTEGER PRIMARY KEY CHECK(singleton = 1),
                hidden_through_id INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS context_snapshots (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL REFERENCES sessions(id),
                snapshot    TEXT NOT NULL,
                kv_tokens   INTEGER DEFAULT 0,
                created_at  TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
            CREATE INDEX IF NOT EXISTS idx_tool_calls_message ON tool_calls(message_id);
            CREATE INDEX IF NOT EXISTS idx_context_snapshots_session ON context_snapshots(session_id);

            CREATE TABLE IF NOT EXISTS prompt_library (
                id          TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                content     TEXT NOT NULL,
                created_at  TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
            );
            ",
        )?;
        self.ensure_session_columns()?;
        self.ensure_message_columns()?;
        self.ensure_tool_call_columns()?;
        self.renumber_automatic_sessions()?;
        super::workflows::init_schema(&self.conn)?;
        Ok(())
    }

    fn ensure_session_columns(&self) -> Result<()> {
        let names = {
            let mut stmt = self.conn.prepare("PRAGMA table_info(sessions)")?;
            let columns = stmt.query_map([], |row| row.get::<_, String>(1))?;
            columns.collect::<rusqlite::Result<Vec<_>>>()?
        };

        if !names.iter().any(|column| column == "automatic_name") {
            let transaction = self.conn.unchecked_transaction()?;
            transaction.execute(
                "ALTER TABLE sessions ADD COLUMN automatic_name INTEGER NOT NULL DEFAULT 0",
                [],
            )?;

            // Existing versions only created automatic chats as exact `Chat N`
            // titles. Mark those legacy rows once; all future rows carry an
            // explicit marker so custom names remain untouched.
            let legacy_rows = {
                let mut stmt = transaction.prepare("SELECT id, name FROM sessions")?;
                let rows = stmt.query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
                })?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };

            for (id, name) in legacy_rows {
                if name.as_deref().is_some_and(is_legacy_automatic_chat_name) {
                    transaction.execute(
                        "UPDATE sessions SET automatic_name = 1 WHERE id = ?1",
                        rusqlite::params![id],
                    )?;
                }
            }
            transaction.commit()?;
        }

        if !names.iter().any(|column| column == "pinned") {
            self.conn.execute(
                "ALTER TABLE sessions ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        if !names.iter().any(|column| column == "system_prompt") {
            self.conn
                .execute("ALTER TABLE sessions ADD COLUMN system_prompt TEXT", [])?;
        }
        if !names.iter().any(|column| column == "tool_policy_override") {
            self.conn.execute(
                "ALTER TABLE sessions ADD COLUMN tool_policy_override TEXT",
                [],
            )?;
        }

        Ok(())
    }

    fn ensure_message_columns(&self) -> Result<()> {
        let mut stmt = self.conn.prepare("PRAGMA table_info(messages)")?;
        let columns = stmt.query_map([], |row| row.get::<_, String>(1))?;
        let names = columns.filter_map(|col| col.ok()).collect::<Vec<_>>();

        if !names.iter().any(|col| col == "image_base64") {
            self.conn
                .execute("ALTER TABLE messages ADD COLUMN image_base64 TEXT", [])?;
        }
        if !names.iter().any(|col| col == "additional_images_json") {
            self.conn.execute(
                "ALTER TABLE messages ADD COLUMN additional_images_json TEXT",
                [],
            )?;
        }
        if !names.iter().any(|col| col == "image_path") {
            self.conn
                .execute("ALTER TABLE messages ADD COLUMN image_path TEXT", [])?;
        }
        if !names.iter().any(|col| col == "image_metadata") {
            self.conn
                .execute("ALTER TABLE messages ADD COLUMN image_metadata TEXT", [])?;
        }
        if !names.iter().any(|col| col == "tokens_evaluated") {
            self.conn.execute(
                "ALTER TABLE messages ADD COLUMN tokens_evaluated INTEGER",
                [],
            )?;
        }
        if !names.iter().any(|col| col == "tokens_predicted") {
            self.conn.execute(
                "ALTER TABLE messages ADD COLUMN tokens_predicted INTEGER",
                [],
            )?;
        }
        if !names.iter().any(|col| col == "display_content") {
            self.conn
                .execute("ALTER TABLE messages ADD COLUMN display_content TEXT", [])?;
        }
        if !names.iter().any(|col| col == "reasoning_content") {
            self.conn
                .execute("ALTER TABLE messages ADD COLUMN reasoning_content TEXT", [])?;
        }
        if !names.iter().any(|col| col == "request_id") {
            self.conn
                .execute("ALTER TABLE messages ADD COLUMN request_id TEXT", [])?;
        }
        if !names.iter().any(|col| col == "output_incomplete") {
            self.conn.execute(
                "ALTER TABLE messages ADD COLUMN output_incomplete INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }

        Ok(())
    }

    fn ensure_tool_call_columns(&self) -> Result<()> {
        let mut stmt = self.conn.prepare("PRAGMA table_info(tool_calls)")?;
        let columns = stmt.query_map([], |row| row.get::<_, String>(1))?;
        let names = columns.filter_map(|column| column.ok()).collect::<Vec<_>>();
        if !names.iter().any(|column| column == "request_id") {
            self.conn
                .execute("ALTER TABLE tool_calls ADD COLUMN request_id TEXT", [])?;
        }
        Ok(())
    }

    pub fn create_session(&self, name: &str, model_id: Option<&str>) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        self.conn.execute(
            "INSERT INTO sessions (id, name, model_id, automatic_name) VALUES (?1, ?2, ?3, 0)",
            rusqlite::params![id, name, model_id],
        )?;
        Ok(id)
    }

    pub fn create_automatic_session(&self, model_id: Option<&str>) -> Result<String> {
        let transaction = self.conn.unchecked_transaction()?;
        let automatic_count = Self::renumber_automatic_sessions_in(&transaction)?;
        let id = uuid::Uuid::new_v4().to_string();
        let name = format!("{AUTOMATIC_CHAT_PREFIX}{}", automatic_count + 1);
        transaction.execute(
            "INSERT INTO sessions (id, name, model_id, automatic_name) VALUES (?1, ?2, ?3, 1)",
            rusqlite::params![id, name, model_id],
        )?;
        transaction.commit()?;
        Ok(id)
    }

    fn renumber_automatic_sessions_in(transaction: &rusqlite::Transaction<'_>) -> Result<usize> {
        let session_ids = {
            let mut stmt = transaction.prepare(
                "SELECT id FROM sessions WHERE automatic_name = 1 ORDER BY created_at ASC, rowid ASC",
            )?;
            let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };

        for (index, session_id) in session_ids.iter().enumerate() {
            let name = format!("{AUTOMATIC_CHAT_PREFIX}{}", index + 1);
            transaction.execute(
                "UPDATE sessions SET name = ?2 WHERE id = ?1 AND name IS NOT ?2",
                rusqlite::params![session_id, name],
            )?;
        }

        Ok(session_ids.len())
    }

    fn renumber_automatic_sessions(&self) -> Result<()> {
        let transaction = self.conn.unchecked_transaction()?;
        Self::renumber_automatic_sessions_in(&transaction)?;
        transaction.commit()?;
        Ok(())
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionInfo>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, model_id, pinned, created_at, updated_at FROM sessions ORDER BY pinned DESC, updated_at DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(SessionInfo {
                id: row.get(0)?,
                name: row.get(1)?,
                model_id: row.get(2)?,
                pinned: row.get::<_, i64>(3)? != 0,
                created_at: row.get(4)?,
                updated_at: row.get(5)?,
            })
        })?;
        Ok(rows.filter_map(|row| row.ok()).collect())
    }

    pub fn search_sessions(&self, query: &str) -> Result<Vec<SessionInfo>> {
        let query = query.trim();
        if query.is_empty() {
            return self.list_sessions();
        }

        let needle = query.to_lowercase();
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT s.id, s.name, s.model_id, s.pinned, s.created_at, s.updated_at
             FROM sessions s
             LEFT JOIN messages m ON m.session_id = s.id
             WHERE instr(lower(COALESCE(s.name, '')), ?1) > 0
                OR instr(lower(COALESCE(s.system_prompt, '')), ?1) > 0
                OR instr(lower(COALESCE(m.content, '')), ?1) > 0
                OR instr(lower(COALESCE(m.display_content, '')), ?1) > 0
             ORDER BY s.pinned DESC, s.updated_at DESC",
        )?;
        let rows = stmt.query_map(rusqlite::params![needle], |row| {
            Ok(SessionInfo {
                id: row.get(0)?,
                name: row.get(1)?,
                model_id: row.get(2)?,
                pinned: row.get::<_, i64>(3)? != 0,
                created_at: row.get(4)?,
                updated_at: row.get(5)?,
            })
        })?;
        Ok(rows.filter_map(|row| row.ok()).collect())
    }

    pub fn rename_session(&self, session_id: &str, name: &str) -> Result<()> {
        let name = name.trim();
        anyhow::ensure!(!name.is_empty(), "Conversation title cannot be empty");
        anyhow::ensure!(
            name.chars().count() <= 120,
            "Conversation title is too long"
        );
        let changed = self.conn.execute(
            "UPDATE sessions SET name = ?2, automatic_name = 0, updated_at = datetime('now') WHERE id = ?1",
            rusqlite::params![session_id, name],
        )?;
        anyhow::ensure!(changed == 1, "Conversation not found");
        Ok(())
    }

    pub fn set_session_pinned(&self, session_id: &str, pinned: bool) -> Result<()> {
        let changed = self.conn.execute(
            "UPDATE sessions SET pinned = ?2, updated_at = datetime('now') WHERE id = ?1",
            rusqlite::params![session_id, i64::from(pinned)],
        )?;
        anyhow::ensure!(changed == 1, "Conversation not found");
        Ok(())
    }

    pub fn add_message(
        &self,
        session_id: &str,
        role: &str,
        content: &str,
        token_count: u32,
        image_base64: Option<&str>,
    ) -> Result<i64> {
        self.add_message_for_request(session_id, role, content, token_count, image_base64, None)
    }

    pub fn add_message_for_request(
        &self,
        session_id: &str,
        role: &str,
        content: &str,
        token_count: u32,
        image_base64: Option<&str>,
        request_id: Option<&str>,
    ) -> Result<i64> {
        self.add_message_with_images(
            session_id,
            role,
            content,
            token_count,
            image_base64.as_slice(),
            request_id,
        )
    }

    pub fn add_message_with_images(
        &self,
        session_id: &str,
        role: &str,
        content: &str,
        token_count: u32,
        images: &[&str],
        request_id: Option<&str>,
    ) -> Result<i64> {
        let additional_images_json = images
            .get(1..)
            .filter(|additional| !additional.is_empty())
            .map(serde_json::to_string)
            .transpose()?;
        self.conn.execute(
            "INSERT INTO messages (session_id, role, content, image_base64, token_count, request_id, additional_images_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![session_id, role, content, images.first(), token_count, request_id, additional_images_json],
        )?;
        let message_id = self.conn.last_insert_rowid();
        self.conn.execute(
            "UPDATE sessions SET updated_at = datetime('now') WHERE id = ?1",
            rusqlite::params![session_id],
        )?;
        Ok(message_id)
    }

    pub fn set_message_request_id(&self, message_id: i64, request_id: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE messages SET request_id = ?2 WHERE id = ?1",
            rusqlite::params![message_id, request_id],
        )?;
        Ok(())
    }

    pub fn update_message_generation_stats(
        &self,
        message_id: i64,
        token_count: u32,
        tokens_evaluated: Option<u32>,
        tokens_predicted: Option<u32>,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE messages SET token_count = ?2, tokens_evaluated = ?3, tokens_predicted = ?4 WHERE id = ?1",
            rusqlite::params![message_id, token_count, tokens_evaluated, tokens_predicted],
        )?;
        Ok(())
    }

    pub fn add_generated_image_message(
        &self,
        session_id: &str,
        content: &str,
        image_path: &str,
        image_metadata: &str,
    ) -> Result<i64> {
        let session_exists = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
            rusqlite::params![session_id],
            |row| row.get::<_, bool>(0),
        )?;
        anyhow::ensure!(session_exists, "Conversation not found");
        self.conn.execute(
            "INSERT INTO messages (session_id, role, content, image_path, image_metadata, token_count) VALUES (?1, 'assistant', ?2, ?3, ?4, 0)",
            rusqlite::params![session_id, content, image_path, image_metadata],
        )?;
        let message_id = self.conn.last_insert_rowid();
        self.conn.execute(
            "UPDATE sessions SET updated_at = datetime('now') WHERE id = ?1",
            rusqlite::params![session_id],
        )?;
        Ok(message_id)
    }

    pub fn update_message_presentation(
        &self,
        message_id: i64,
        display_content: Option<&str>,
        reasoning_content: Option<&str>,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE messages SET display_content = ?2, reasoning_content = ?3 WHERE id = ?1",
            rusqlite::params![message_id, display_content, reasoning_content],
        )?;
        Ok(())
    }

    pub fn mark_message_output_incomplete(&self, message_id: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE messages SET output_incomplete=1 WHERE id=?1",
            [message_id],
        )?;
        Ok(())
    }

    pub fn update_message_content(
        &self,
        message_id: i64,
        content: &str,
        display_content: Option<&str>,
        reasoning_content: Option<&str>,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE messages SET content = ?2, display_content = ?3, reasoning_content = ?4 WHERE id = ?1",
            rusqlite::params![message_id, content, display_content, reasoning_content],
        )?;
        Ok(())
    }

    pub fn get_messages(&self, session_id: &str) -> Result<Vec<MessageInfo>> {
        let mut messages = {
            let mut stmt = self.conn.prepare(
                "SELECT id, role, request_id, content, display_content, reasoning_content, image_base64, image_path, image_metadata, token_count, tokens_evaluated, tokens_predicted, created_at, output_incomplete, additional_images_json FROM messages WHERE session_id = ?1 ORDER BY id",
            )?;
            let rows = stmt.query_map(rusqlite::params![session_id], |row| {
                Ok(MessageInfo {
                    id: row.get(0)?,
                    role: row.get(1)?,
                    request_id: row.get(2)?,
                    content: row.get(3)?,
                    display_content: row.get(4)?,
                    reasoning_content: row.get(5)?,
                    image_base64: row.get(6)?,
                    additional_images: row
                        .get::<_, Option<String>>(14)?
                        .map(|json| {
                            serde_json::from_str(&json).map_err(|error| {
                                rusqlite::Error::FromSqlConversionFailure(
                                    14,
                                    rusqlite::types::Type::Text,
                                    Box::new(error),
                                )
                            })
                        })
                        .transpose()?
                        .unwrap_or_default(),
                    image_path: row.get(7)?,
                    image_metadata: row.get(8)?,
                    token_count: row.get(9)?,
                    tokens_evaluated: row.get(10)?,
                    tokens_predicted: row.get(11)?,
                    created_at: row.get(12)?,
                    output_incomplete: row.get(13)?,
                    tool_calls: Vec::new(),
                })
            })?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };

        let system_prompt = self.conn.query_row(
            "SELECT system_prompt FROM sessions WHERE id = ?1",
            rusqlite::params![session_id],
            |row| row.get::<_, Option<String>>(0),
        )?;
        if let Some(prompt) = system_prompt.filter(|prompt| !prompt.trim().is_empty()) {
            messages.insert(
                0,
                MessageInfo {
                    id: 0,
                    role: "system".to_string(),
                    request_id: None,
                    content: Some(prompt),
                    display_content: None,
                    reasoning_content: None,
                    image_base64: None,
                    additional_images: Vec::new(),
                    image_path: None,
                    image_metadata: None,
                    token_count: None,
                    tokens_evaluated: None,
                    tokens_predicted: None,
                    created_at: String::new(),
                    output_incomplete: false,
                    tool_calls: Vec::new(),
                },
            );
        }

        let mut tool_stmt = self.conn.prepare(
            "SELECT id, call_id, request_id, name, arguments, result FROM tool_calls WHERE message_id = ?1 ORDER BY id",
        )?;
        for message in &mut messages {
            let calls = tool_stmt.query_map(rusqlite::params![message.id], |row| {
                Ok(ToolCallInfo {
                    id: row.get(0)?,
                    call_id: row.get(1)?,
                    request_id: row.get(2)?,
                    name: row.get(3)?,
                    arguments: row.get(4)?,
                    result: row.get(5)?,
                })
            })?;
            message.tool_calls = calls.collect::<rusqlite::Result<Vec<_>>>()?;
        }
        Ok(messages)
    }

    pub fn set_session_system_prompt(&self, session_id: &str, content: Option<&str>) -> Result<()> {
        let normalized = content.map(str::trim).filter(|value| !value.is_empty());
        let changed = self.conn.execute(
            "UPDATE sessions SET system_prompt = ?2, updated_at = datetime('now') WHERE id = ?1",
            rusqlite::params![session_id, normalized],
        )?;
        anyhow::ensure!(changed == 1, "Conversation not found");
        self.conn.execute(
            "DELETE FROM context_snapshots WHERE session_id = ?1",
            rusqlite::params![session_id],
        )?;
        Ok(())
    }

    pub fn session_tool_policy_override(&self, session_id: &str) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT tool_policy_override FROM sessions WHERE id = ?1",
                rusqlite::params![session_id],
                |row| row.get(0),
            )
            .map_err(Into::into)
    }

    pub fn set_session_tool_policy_override(
        &self,
        session_id: &str,
        settings: Option<&str>,
    ) -> Result<()> {
        let changed = self.conn.execute(
            "UPDATE sessions
             SET tool_policy_override = ?2, updated_at = datetime('now')
             WHERE id = ?1",
            rusqlite::params![session_id, settings],
        )?;
        anyhow::ensure!(changed == 1, "Conversation not found");
        Ok(())
    }

    pub fn list_tool_audit(&self, query: Option<&str>, limit: u32) -> Result<Vec<ToolAuditInfo>> {
        let needle = query.map(str::trim).filter(|value| !value.is_empty());
        let limit = limit.clamp(1, 500) as i64;
        let mut stmt = self.conn.prepare(
            "SELECT tc.id, m.session_id, s.name, m.id, tc.call_id, tc.request_id,
                    tc.name, tc.arguments, tc.result, m.created_at
             FROM tool_calls tc
             JOIN messages m ON m.id = tc.message_id
             JOIN sessions s ON s.id = m.session_id
             WHERE tc.id > COALESCE((SELECT hidden_through_id FROM tool_audit_view_state WHERE singleton = 1), 0)
               AND (?1 IS NULL
                 OR instr(lower(COALESCE(s.name, '')), lower(?1)) > 0
                 OR instr(lower(COALESCE(tc.name, '')), lower(?1)) > 0
                 OR instr(lower(COALESCE(tc.call_id, '')), lower(?1)) > 0
                 OR instr(lower(COALESCE(tc.request_id, '')), lower(?1)) > 0
                 OR instr(lower(COALESCE(tc.arguments, '')), lower(?1)) > 0
                 OR instr(lower(COALESCE(tc.result, '')), lower(?1)) > 0)
             ORDER BY tc.id DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(rusqlite::params![needle, limit], |row| {
            Ok(ToolAuditInfo {
                id: row.get(0)?,
                session_id: row.get(1)?,
                session_name: row.get(2)?,
                message_id: row.get(3)?,
                call_id: row.get(4)?,
                request_id: row.get(5)?,
                name: row.get(6)?,
                arguments: row.get(7)?,
                result: row.get(8)?,
                created_at: row.get(9)?,
            })
        })?;
        Ok(rows.filter_map(|row| row.ok()).collect())
    }

    /// Hide existing tool calls from the audit view without removing chat tool cards.
    pub fn clear_tool_audit_view(&self) -> Result<u64> {
        let transaction = self.conn.unchecked_transaction()?;
        let hidden_count: i64 = transaction.query_row(
            "SELECT COUNT(*) FROM tool_calls
             WHERE id > COALESCE((SELECT hidden_through_id FROM tool_audit_view_state WHERE singleton = 1), 0)",
            [],
            |row| row.get(0),
        )?;
        transaction.execute(
            "INSERT INTO tool_audit_view_state (singleton, hidden_through_id)
             VALUES (1, (SELECT COALESCE(MAX(id), 0) FROM tool_calls))
             ON CONFLICT(singleton) DO UPDATE SET hidden_through_id = excluded.hidden_through_id",
            [],
        )?;
        transaction.commit()?;
        Ok(hidden_count as u64)
    }

    pub fn list_saved_prompts(&self) -> Result<Vec<SavedPromptInfo>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, content, created_at, updated_at FROM prompt_library ORDER BY lower(name)",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(SavedPromptInfo {
                id: row.get(0)?,
                name: row.get(1)?,
                content: row.get(2)?,
                created_at: row.get(3)?,
                updated_at: row.get(4)?,
            })
        })?;
        Ok(rows.filter_map(|row| row.ok()).collect())
    }

    pub fn save_prompt(&self, id: Option<&str>, name: &str, content: &str) -> Result<String> {
        let name = name.trim();
        let content = content.trim();
        anyhow::ensure!(!name.is_empty(), "Prompt name cannot be empty");
        anyhow::ensure!(!content.is_empty(), "Prompt content cannot be empty");
        let id = id
            .filter(|id| !id.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        self.conn.execute(
            "INSERT INTO prompt_library (id, name, content) VALUES (?1, ?2, ?3)
             ON CONFLICT(id) DO UPDATE SET name = excluded.name, content = excluded.content, updated_at = datetime('now')",
            rusqlite::params![id, name, content],
        )?;
        Ok(id)
    }

    pub fn delete_saved_prompt(&self, id: &str) -> Result<()> {
        let changed = self.conn.execute(
            "DELETE FROM prompt_library WHERE id = ?1",
            rusqlite::params![id],
        )?;
        anyhow::ensure!(changed == 1, "Saved prompt not found");
        Ok(())
    }

    pub fn delete_message(&self, session_id: &str, message_id: i64) -> Result<()> {
        self.ensure_no_pending_workflow(session_id)?;
        let transaction = self.conn.unchecked_transaction()?;
        let belongs = transaction.query_row(
            "SELECT EXISTS(SELECT 1 FROM messages WHERE id = ?1 AND session_id = ?2)",
            rusqlite::params![message_id, session_id],
            |row| row.get::<_, bool>(0),
        )?;
        anyhow::ensure!(belongs, "Message not found in this conversation");
        transaction.execute(
            "DELETE FROM tool_calls WHERE message_id = ?1",
            rusqlite::params![message_id],
        )?;
        transaction.execute(
            "DELETE FROM messages WHERE id = ?1 AND session_id = ?2",
            rusqlite::params![message_id, session_id],
        )?;
        // Snapshots represent the old transcript and must never survive an edit.
        transaction.execute(
            "DELETE FROM context_snapshots WHERE session_id = ?1",
            rusqlite::params![session_id],
        )?;
        transaction.execute(
            "UPDATE sessions SET updated_at = datetime('now') WHERE id = ?1",
            rusqlite::params![session_id],
        )?;
        transaction.commit()?;
        Ok(())
    }

    pub fn truncate_messages_from(&self, session_id: &str, message_id: i64) -> Result<()> {
        self.ensure_no_pending_workflow(session_id)?;
        let transaction = self.conn.unchecked_transaction()?;
        let belongs = transaction.query_row(
            "SELECT EXISTS(SELECT 1 FROM messages WHERE id = ?1 AND session_id = ?2)",
            rusqlite::params![message_id, session_id],
            |row| row.get::<_, bool>(0),
        )?;
        anyhow::ensure!(belongs, "Message not found in this conversation");
        transaction.execute(
            "DELETE FROM tool_calls WHERE message_id IN (
                SELECT id FROM messages WHERE session_id = ?1 AND id >= ?2
             )",
            rusqlite::params![session_id, message_id],
        )?;
        transaction.execute(
            "DELETE FROM messages WHERE session_id = ?1 AND id >= ?2",
            rusqlite::params![session_id, message_id],
        )?;
        transaction.execute(
            "DELETE FROM context_snapshots WHERE session_id = ?1",
            rusqlite::params![session_id],
        )?;
        transaction.execute(
            "UPDATE sessions SET updated_at = datetime('now') WHERE id = ?1",
            rusqlite::params![session_id],
        )?;
        transaction.commit()?;
        Ok(())
    }

    pub fn add_tool_call(
        &self,
        message_id: i64,
        call_id: &str,
        name: &str,
        arguments: &str,
        result: Option<&str>,
    ) -> Result<i64> {
        self.add_tool_call_for_request(message_id, call_id, name, arguments, result, None)
    }

    pub fn add_tool_call_for_request(
        &self,
        message_id: i64,
        call_id: &str,
        name: &str,
        arguments: &str,
        result: Option<&str>,
        request_id: Option<&str>,
    ) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO tool_calls (message_id, call_id, name, arguments, result, request_id) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![message_id, call_id, name, arguments, result, request_id],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn update_tool_call_result(&self, tool_call_id: i64, result: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE tool_calls SET result = ?2 WHERE id = ?1",
            rusqlite::params![tool_call_id, result],
        )?;
        Ok(())
    }

    pub fn update_tool_call_result_by_call_id(
        &self,
        session_id: &str,
        call_id: &str,
        result: &str,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE tool_calls
             SET result = ?3
             WHERE call_id = ?2
               AND message_id IN (SELECT id FROM messages WHERE session_id = ?1)",
            rusqlite::params![session_id, call_id, result],
        )?;
        Ok(())
    }

    pub fn add_context_snapshot(
        &self,
        session_id: &str,
        snapshot: &str,
        kv_tokens: u32,
    ) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO context_snapshots (session_id, snapshot, kv_tokens) VALUES (?1, ?2, ?3)",
            rusqlite::params![session_id, snapshot, kv_tokens],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn latest_context_snapshot(&self, session_id: &str) -> Result<Option<ContextSnapshotInfo>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, session_id, snapshot, kv_tokens, created_at FROM context_snapshots WHERE session_id = ?1 ORDER BY id DESC LIMIT 1",
        )?;
        let mut rows = stmt.query(rusqlite::params![session_id])?;
        if let Some(row) = rows.next()? {
            return Ok(Some(ContextSnapshotInfo {
                id: row.get(0)?,
                session_id: row.get(1)?,
                snapshot: row.get(2)?,
                kv_tokens: row.get(3)?,
                created_at: row.get(4)?,
            }));
        }
        Ok(None)
    }

    pub fn delete_session(&self, session_id: &str) -> Result<()> {
        self.ensure_no_pending_workflow(session_id)?;
        let transaction = self.conn.unchecked_transaction()?;
        transaction.execute(
            "DELETE FROM tool_calls WHERE message_id IN (SELECT id FROM messages WHERE session_id = ?1)",
            rusqlite::params![session_id],
        )?;
        transaction.execute(
            "DELETE FROM context_snapshots WHERE session_id = ?1",
            rusqlite::params![session_id],
        )?;
        transaction.execute(
            "DELETE FROM messages WHERE session_id = ?1",
            rusqlite::params![session_id],
        )?;
        transaction.execute(
            "DELETE FROM sessions WHERE id = ?1",
            rusqlite::params![session_id],
        )?;
        Self::renumber_automatic_sessions_in(&transaction)?;
        transaction.commit()?;
        Ok(())
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SessionInfo {
    pub id: String,
    pub name: Option<String>,
    pub model_id: Option<String>,
    pub pinned: bool,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct MessageInfo {
    pub id: i64,
    pub role: String,
    pub request_id: Option<String>,
    pub content: Option<String>,
    pub display_content: Option<String>,
    pub reasoning_content: Option<String>,
    pub image_base64: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub additional_images: Vec<String>,
    pub image_path: Option<String>,
    pub image_metadata: Option<String>,
    pub token_count: Option<u32>,
    pub tokens_evaluated: Option<u32>,
    pub tokens_predicted: Option<u32>,
    pub output_incomplete: bool,
    pub created_at: String,
    pub tool_calls: Vec<ToolCallInfo>,
}

impl MessageInfo {
    pub fn inline_images(&self) -> impl Iterator<Item = &str> {
        self.image_base64
            .as_deref()
            .into_iter()
            .chain(self.additional_images.iter().map(String::as_str))
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SavedPromptInfo {
    pub id: String,
    pub name: String,
    pub content: String,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ToolCallInfo {
    pub id: i64,
    pub call_id: Option<String>,
    pub request_id: Option<String>,
    pub name: String,
    pub arguments: Option<String>,
    pub result: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ToolAuditInfo {
    pub id: i64,
    pub session_id: String,
    pub session_name: Option<String>,
    pub message_id: i64,
    pub call_id: Option<String>,
    pub request_id: Option<String>,
    pub name: String,
    pub arguments: Option<String>,
    pub result: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ContextSnapshotInfo {
    pub id: i64,
    pub session_id: String,
    pub snapshot: String,
    pub kv_tokens: u32,
    pub created_at: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn in_memory_db() -> SessionDb {
        let db = SessionDb {
            conn: Connection::open_in_memory().expect("open in-memory session database"),
        };
        db.init_schema().expect("initialize session schema");
        db
    }

    fn session_name(db: &SessionDb, id: &str) -> String {
        db.conn
            .query_row(
                "SELECT name FROM sessions WHERE id = ?1",
                rusqlite::params![id],
                |row| row.get(0),
            )
            .expect("session name")
    }

    #[test]
    fn persists_ordered_attachments_beside_legacy_single_images() {
        let db = in_memory_db();
        let session = db.create_automatic_session(None).unwrap();
        db.add_message(&session, "user", "One", 0, Some("QUFB"))
            .unwrap();
        db.add_message_with_images(&session, "user", "Two", 0, &["QkJC", "Q0ND"], None)
            .unwrap();
        let messages = db.get_messages(&session).unwrap();
        assert_eq!(messages[0].inline_images().collect::<Vec<_>>(), ["QUFB"]);
        assert_eq!(
            messages[1].inline_images().collect::<Vec<_>>(),
            ["QkJC", "Q0ND"]
        );
        assert_eq!(messages[1].image_base64.as_deref(), Some("QkJC"));
    }

    #[test]
    fn deleting_an_automatic_chat_compacts_names_and_reuses_the_count() {
        let db = in_memory_db();
        let first = db.create_automatic_session(None).expect("create Chat 1");
        let middle = db.create_automatic_session(None).expect("create Chat 2");
        let last = db.create_automatic_session(None).expect("create Chat 3");

        db.delete_session(&middle).expect("delete middle chat");

        assert_eq!(session_name(&db, &first), "Chat 1");
        assert_eq!(session_name(&db, &last), "Chat 2");

        let next = db.create_automatic_session(None).expect("create next chat");
        assert_eq!(session_name(&db, &next), "Chat 3");
    }

    #[test]
    fn compaction_preserves_custom_titles() {
        let db = in_memory_db();
        let first = db.create_automatic_session(None).expect("create Chat 1");
        let custom = db
            .create_session("Release notes", None)
            .expect("create custom session");
        let last = db.create_automatic_session(None).expect("create Chat 2");

        db.delete_session(&first).expect("delete automatic chat");

        assert_eq!(session_name(&db, &custom), "Release notes");
        assert_eq!(session_name(&db, &last), "Chat 1");
    }

    #[test]
    fn explicit_custom_chat_number_is_not_treated_as_automatic() {
        let db = in_memory_db();
        let custom = db
            .create_session("Chat 99", None)
            .expect("create explicitly named session");
        let automatic = db.create_automatic_session(None).expect("create Chat 1");

        db.renumber_automatic_sessions().expect("compact names");

        assert_eq!(session_name(&db, &custom), "Chat 99");
        assert_eq!(session_name(&db, &automatic), "Chat 1");
    }

    #[test]
    fn recent_activity_does_not_change_creation_order_numbering() {
        let db = in_memory_db();
        let first = db.create_automatic_session(None).expect("create Chat 1");
        let middle = db.create_automatic_session(None).expect("create Chat 2");
        let last = db.create_automatic_session(None).expect("create Chat 3");
        db.conn
            .execute(
                "UPDATE sessions SET updated_at = '2099-01-01 00:00:00' WHERE id = ?1",
                rusqlite::params![first],
            )
            .expect("mark oldest session as most recent");

        db.delete_session(&middle).expect("delete middle chat");

        assert_eq!(session_name(&db, &first), "Chat 1");
        assert_eq!(session_name(&db, &last), "Chat 2");
        assert_eq!(db.list_sessions().expect("list sessions")[0].id, first);
    }

    #[test]
    fn request_trace_is_shared_by_messages_and_tool_calls() {
        let db = in_memory_db();
        let session = db.create_automatic_session(None).expect("create chat");
        let request_id = "request-certification-123";
        let message = db
            .add_message_for_request(&session, "assistant", "checked", 1, None, Some(request_id))
            .expect("add traced message");
        db.add_tool_call_for_request(
            message,
            "call-1",
            "inspect_json",
            "{}",
            Some("{\"status\":\"completed\"}"),
            Some(request_id),
        )
        .expect("add traced tool call");

        let messages = db.get_messages(&session).expect("read chat");
        assert_eq!(messages[0].request_id.as_deref(), Some(request_id));
        assert_eq!(
            messages[0].tool_calls[0].request_id.as_deref(),
            Some(request_id)
        );
    }

    #[test]
    fn rename_and_pin_are_persisted_and_pinned_sessions_sort_first() {
        let db = in_memory_db();
        let first = db
            .create_automatic_session(None)
            .expect("create first chat");
        let second = db
            .create_automatic_session(None)
            .expect("create second chat");

        db.rename_session(&first, "  Tool research  ")
            .expect("rename session");
        db.set_session_pinned(&first, true).expect("pin session");

        let sessions = db.list_sessions().expect("list sessions");
        assert_eq!(sessions[0].id, first);
        assert_eq!(sessions[0].name.as_deref(), Some("Tool research"));
        assert!(sessions[0].pinned);
        assert_eq!(sessions[1].id, second);
        assert!(!sessions[1].pinned);
    }

    #[test]
    fn schema_upgrade_marks_and_compacts_legacy_automatic_titles() {
        let conn = Connection::open_in_memory().expect("open legacy database");
        conn.execute_batch(
            "
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                name TEXT,
                model_id TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            INSERT INTO sessions (id, name) VALUES ('first', 'Chat 1');
            INSERT INTO sessions (id, name) VALUES ('custom', 'Project notes');
            INSERT INTO sessions (id, name) VALUES ('last', 'Chat 5');
            ",
        )
        .expect("create legacy rows");
        let db = SessionDb { conn };

        db.init_schema().expect("upgrade schema");

        assert_eq!(session_name(&db, "first"), "Chat 1");
        assert_eq!(session_name(&db, "custom"), "Project notes");
        assert_eq!(session_name(&db, "last"), "Chat 2");
        let custom_marker: i64 = db
            .conn
            .query_row(
                "SELECT automatic_name FROM sessions WHERE id = 'custom'",
                [],
                |row| row.get(0),
            )
            .expect("custom marker");
        assert_eq!(custom_marker, 0);
    }

    #[test]
    fn search_matches_titles_system_prompts_and_message_content() {
        let db = in_memory_db();
        let title_match = db.create_session("Release checklist", None).unwrap();
        let content_match = db.create_session("Chat notes", None).unwrap();
        let system_match = db.create_session("Agent chat", None).unwrap();
        db.add_message(
            &content_match,
            "user",
            "Investigate the cobalt parser",
            0,
            None,
        )
        .unwrap();
        db.set_session_system_prompt(&system_match, Some("You are a careful cartographer"))
            .unwrap();

        assert_eq!(db.search_sessions("release").unwrap()[0].id, title_match);
        assert_eq!(db.search_sessions("cobalt").unwrap()[0].id, content_match);
        assert_eq!(
            db.search_sessions("cartographer").unwrap()[0].id,
            system_match
        );
    }

    #[test]
    fn retry_truncation_removes_downstream_turns_and_stale_snapshots() {
        let db = in_memory_db();
        let session = db.create_session("Retry", None).unwrap();
        let first = db.add_message(&session, "user", "first", 0, None).unwrap();
        db.add_message(&session, "assistant", "old reply", 0, None)
            .unwrap();
        db.add_message(&session, "user", "later", 0, None).unwrap();
        db.add_context_snapshot(&session, "stale", 42).unwrap();

        db.truncate_messages_from(&session, first).unwrap();

        assert!(db.get_messages(&session).unwrap().is_empty());
        assert!(db.latest_context_snapshot(&session).unwrap().is_none());
    }

    #[test]
    fn prompt_library_and_active_system_prompt_are_persistent() {
        let db = in_memory_db();
        let session = db.create_session("Prompted", None).unwrap();
        let id = db.save_prompt(None, "Code review", "Be precise").unwrap();
        db.set_session_system_prompt(&session, Some("Be precise"))
            .unwrap();

        let prompts = db.list_saved_prompts().unwrap();
        assert_eq!(prompts[0].id, id);
        assert_eq!(prompts[0].name, "Code review");
        let messages = db.get_messages(&session).unwrap();
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content.as_deref(), Some("Be precise"));
    }

    #[test]
    fn chat_tool_policy_override_can_be_set_and_cleared() {
        let db = in_memory_db();
        let session = db.create_session("Scoped tools", None).unwrap();
        assert!(db.session_tool_policy_override(&session).unwrap().is_none());
        db.set_session_tool_policy_override(&session, Some("{\"mode\":\"read_only\"}"))
            .unwrap();
        assert_eq!(
            db.session_tool_policy_override(&session)
                .unwrap()
                .as_deref(),
            Some("{\"mode\":\"read_only\"}")
        );
        db.set_session_tool_policy_override(&session, None).unwrap();
        assert!(db.session_tool_policy_override(&session).unwrap().is_none());
    }

    #[test]
    fn tool_audit_searches_calls_across_sessions() {
        let db = in_memory_db();
        let session = db.create_session("API review", None).unwrap();
        let message = db
            .add_message(&session, "assistant", "checking", 1, None)
            .unwrap();
        db.add_tool_call_for_request(
            message,
            "call-audit",
            "inspect_json",
            "{\"path\":\"swagger.json\"}",
            Some("{\"status\":\"completed\"}"),
            Some("request-audit"),
        )
        .unwrap();
        assert_eq!(db.list_tool_audit(Some("swagger"), 20).unwrap().len(), 1);
        assert_eq!(db.list_tool_audit(Some("missing"), 20).unwrap().len(), 0);
        let row = db
            .list_tool_audit(Some("API review"), 20)
            .unwrap()
            .remove(0);
        assert_eq!(row.name, "inspect_json");
        assert_eq!(row.request_id.as_deref(), Some("request-audit"));
    }

    #[test]
    fn clearing_tool_audit_hides_old_rows_but_preserves_chat_tool_calls() {
        let db = in_memory_db();
        let session = db.create_session("Tool chat", None).unwrap();
        let message = db
            .add_message(&session, "assistant", "using tools", 1, None)
            .unwrap();
        db.add_tool_call_for_request(
            message,
            "call-before",
            "read_file",
            "{\"path\":\"before.txt\"}",
            Some("{\"status\":\"completed\"}"),
            None,
        )
        .unwrap();

        assert_eq!(db.clear_tool_audit_view().unwrap(), 1);
        assert!(db.list_tool_audit(None, 20).unwrap().is_empty());
        assert!(db
            .list_tool_audit(Some("before.txt"), 20)
            .unwrap()
            .is_empty());
        assert_eq!(db.get_messages(&session).unwrap()[0].tool_calls.len(), 1);
        assert_eq!(db.clear_tool_audit_view().unwrap(), 0);

        db.add_tool_call_for_request(
            message,
            "call-after",
            "read_file",
            "{\"path\":\"after.txt\"}",
            Some("{\"status\":\"completed\"}"),
            None,
        )
        .unwrap();
        let audit = db.list_tool_audit(None, 20).unwrap();
        assert_eq!(audit.len(), 1);
        assert_eq!(audit[0].call_id.as_deref(), Some("call-after"));
        assert_eq!(db.get_messages(&session).unwrap()[0].tool_calls.len(), 2);
    }

    #[test]
    fn schema_initialization_sets_full_commit_durability() {
        let db = SessionDb {
            conn: Connection::open_in_memory().unwrap(),
        };
        db.conn.execute_batch("PRAGMA synchronous=NORMAL;").unwrap();
        db.init_schema().unwrap();
        let mode: u32 = db
            .conn
            .query_row("PRAGMA synchronous", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            mode, 2,
            "workflow journal commits must use FULL synchronization"
        );
    }
}
