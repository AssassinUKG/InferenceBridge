//! Off-lock persistence for request timeline events.
//!
//! Hot paths (request start/finish, first token, request input preview,
//! performance metrics) used to insert into SQLite while holding the global
//! `AppState` write lock. They now push a pending event into this
//! in-memory queue and a dedicated writer thread batches the inserts in one
//! transaction. Readers of `request_timeline` call [`TimelineQueue::flush_into`]
//! with the database they already locked, so a GUI query issued right after an
//! event still observes it (read-your-writes). Events from the queue keep their
//! relative order; direct journal writes (workflow events) that race within the
//! same millisecond may interleave differently in `sequence` order.
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::db::SessionDb;

const HIGH_WATER: usize = 20_000;
const BATCH_SIZE: usize = 256;
const PRUNE_INTERVAL: Duration = Duration::from_secs(60 * 60);
const PRUNE_BATCH_ROWS: u32 = 5_000;

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct PendingTimelineEvent {
    pub event_id: String,
    pub at: String,
    pub request_id: String,
    pub kind: String,
    pub data: Value,
}

// Opened only on write failure or when recovering a previous run. The primary
// transaction commits before acknowledgement here. A crash between the two
// commits can replay the same UUID, which the primary index de-duplicates.
fn recovery_path(db: &SessionDb) -> Option<std::path::PathBuf> {
    db.conn
        .path()
        .filter(|path| !path.is_empty())
        .map(|path| format!("{path}.timeline-pending").into())
}

fn recovery_db(db: &SessionDb) -> anyhow::Result<rusqlite::Connection> {
    let path = recovery_path(db).ok_or_else(|| anyhow::anyhow!("No timeline recovery path"))?;
    let conn = rusqlite::Connection::open(path)?;
    conn.busy_timeout(Duration::from_millis(100))?;
    conn.execute_batch("CREATE TABLE IF NOT EXISTS pending (
        seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)")?;
    Ok(conn)
}

fn spill(db: &SessionDb, events: &[PendingTimelineEvent]) -> anyhow::Result<()> {
    let mut conn = recovery_db(db)?;
    let tx = conn.transaction()?;
    for event in events {
        tx.execute(
            "INSERT INTO pending(event_id,payload) VALUES(?1,?2) ON CONFLICT(event_id) DO NOTHING",
            rusqlite::params![event.event_id, serde_json::to_string(event)?],
        )?;
    }
    tx.commit()?;
    Ok(())
}

fn recover(db: &SessionDb) -> anyhow::Result<()> {
    let conn = recovery_db(db)?;
    loop {
        let mut batch = Vec::new();
        let mut last = 0_i64;
        {
            let mut stmt = conn.prepare("SELECT seq,payload FROM pending ORDER BY seq LIMIT ?1")?;
            let mut rows = stmt.query([BATCH_SIZE as i64])?;
            while let Some(row) = rows.next()? {
                last = row.get(0)?;
                batch.push(serde_json::from_str(&row.get::<_, String>(1)?)?);
            }
        }
        if batch.is_empty() {
            return Ok(());
        }
        db.timeline_events_batch(&batch)?;
        conn.execute("DELETE FROM pending WHERE seq <= ?1", [last])?;
    }
}

#[derive(Default)]
struct QueueState {
    pending: VecDeque<PendingTimelineEvent>,
    shutdown: bool,
    failures: u32,
    recovery_pending: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<QueueState>,
    wake: Condvar,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TimelineRetention {
    pub max_age_days: u32,
    pub max_rows: u32,
}

#[derive(Clone, Default)]
pub struct TimelineQueue {
    shared: Arc<Shared>,
}

impl TimelineQueue {
    pub fn enqueue(&self, request_id: &str, kind: &str, data: Value) {
        let Ok(mut state) = self.shared.state.lock() else {
            return;
        };
        if state.pending.len() == HIGH_WATER {
            tracing::warn!("Request timeline is behind, retaining pending events");
        }
        state.pending.push_back(PendingTimelineEvent {
            event_id: uuid::Uuid::new_v4().to_string(),
            at: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            request_id: request_id.to_string(),
            kind: kind.to_string(),
            data,
        });
        drop(state);
        self.shared.wake.notify_one();
    }

    pub fn warning(&self) -> Option<String> {
        let state = self.shared.state.lock().ok()?;
        if state.failures > 0 || state.recovery_pending {
            Some(format!("Timeline writes delayed. Retrying saved events. {} still in memory. Keep IB open until this clears.", state.pending.len()))
        } else if state.pending.len() >= HIGH_WATER {
            Some(format!(
                "Timeline is catching up. {} events waiting.",
                state.pending.len()
            ))
        } else {
            None
        }
    }

    /// All readers and the writer hold the same SessionDb mutex. Only take the
    /// queue lock to move events, never while sanitizing previews or doing I/O.
    pub fn flush_into(&self, db: &SessionDb) {
        let Ok(state) = self.shared.state.lock() else {
            return;
        };
        let mut remaining = state.pending.len();
        let mut recovery = state.recovery_pending;
        drop(state);
        let mut failure = None;
        if recovery {
            match recover(db) {
                Ok(()) => recovery = false,
                Err(err) => failure = Some(err),
            }
        }
        while remaining > 0 {
            let count = remaining.min(BATCH_SIZE);
            let Ok(mut state) = self.shared.state.lock() else {
                return;
            };
            let mut events: Vec<_> = state.pending.drain(..count).collect();
            drop(state);
            remaining -= count;
            for event in &mut events {
                event.data = super::workflows::event_preview(&event.kind, &event.data);
            }
            if failure.is_none() {
                match db.timeline_events_batch(&events) {
                    Ok(()) => continue,
                    Err(err) => failure = Some(err),
                }
            }
            // Keep all subsequent events behind the failed batch, even on shutdown.
            if let Err(error) = spill(db, &events) {
                tracing::warn!(%error, "Timeline recovery file unavailable, retaining events in memory");
                let mut state = self.shared.state.lock().unwrap();
                for event in events.into_iter().rev() {
                    state.pending.push_front(event);
                }
                break;
            }
            recovery = true;
        }
        let mut state = self.shared.state.lock().unwrap();
        state.recovery_pending = recovery;
        if let Some(error) = failure {
            state.failures = state.failures.saturating_add(1);
            if state.failures.is_power_of_two() {
                tracing::warn!(%error, attempts=state.failures, "Timeline persistence delayed, retrying");
            }
        } else {
            state.failures = 0;
        }
    }

    pub fn pending_len(&self) -> usize {
        self.shared
            .state
            .lock()
            .map(|state| state.pending.len())
            .unwrap_or(0)
    }

    fn stop(&self) {
        if let Ok(mut state) = self.shared.state.lock() {
            state.shutdown = true;
        }
        self.shared.wake.notify_all();
    }

    /// Start the dedicated writer thread. It exits when the returned guard
    /// is dropped; the guard performs a final synchronous flush.
    pub fn spawn_writer(
        &self,
        db: &Arc<Mutex<SessionDb>>,
        retention: TimelineRetention,
    ) -> TimelineWriterGuard {
        if let Ok(db) = db.lock() {
            if recovery_path(&db).is_some_and(|path| path.is_file()) {
                self.shared.state.lock().unwrap().recovery_pending = true;
            }
        }
        let queue = self.clone();
        let weak = Arc::downgrade(db);
        let spawned = std::thread::Builder::new()
            .name("ib-timeline-writer".into())
            .spawn(move || queue.writer_loop(weak, retention));
        if let Err(error) = spawned {
            tracing::warn!(%error, "Could not start the request timeline writer thread");
        }
        TimelineWriterGuard {
            queue: self.clone(),
            db: db.clone(),
        }
    }

    fn writer_loop(self, db: Weak<Mutex<SessionDb>>, retention: TimelineRetention) {
        // Prune once shortly after startup, then hourly.
        let mut next_prune = Instant::now() + Duration::from_secs(5);
        loop {
            {
                let Ok(state) = self.shared.state.lock() else {
                    return;
                };
                if state.shutdown {
                    drop(state);
                    // Final drain so nothing queued before shutdown is lost.
                    if let Some(db) = db.upgrade() {
                        if let Ok(db) = db.lock() {
                            self.flush_into(&db);
                        }
                    }
                    return;
                }
                if state.pending.is_empty() && !state.recovery_pending {
                    let wait = next_prune
                        .saturating_duration_since(Instant::now())
                        .min(Duration::from_secs(30));
                    let _ = self.shared.wake.wait_timeout(state, wait);
                }
            }
            let Some(db) = db.upgrade() else {
                return;
            };
            let delay = {
                let state = self.shared.state.lock().unwrap();
                if state.pending.is_empty() && !state.recovery_pending {
                    None
                } else if state.failures == 0 {
                    Some(5)
                } else {
                    Some((50_u64 << state.failures.min(7)).min(5_000))
                }
            };
            if let Some(ms) = delay {
                // Bound retries without sleeping under either lock.
                std::thread::sleep(Duration::from_millis(ms));
                if let Ok(db) = db.lock() {
                    self.flush_into(&db);
                }
            }
            if Instant::now() >= next_prune {
                next_prune = Instant::now() + PRUNE_INTERVAL;
                prune(&db, retention);
            }
        }
    }
}

/// Stops the writer thread and flushes what is still queued when the owning
/// state drops. Holds a strong database reference so the final flush cannot
/// race with the database being dropped first.
pub struct TimelineWriterGuard {
    queue: TimelineQueue,
    db: Arc<Mutex<SessionDb>>,
}

impl Drop for TimelineWriterGuard {
    fn drop(&mut self) {
        self.queue.stop();
        if let Ok(db) = self.db.lock() {
            self.queue.flush_into(&db);
        }
    }
}

fn prune(db: &Mutex<SessionDb>, retention: TimelineRetention) {
    if retention.max_age_days == 0 && retention.max_rows == 0 {
        return;
    }
    let mut total = 0usize;
    loop {
        // Short transactions; release the mutex between batches so request
        // threads are never blocked behind a large retention sweep.
        let deleted = match db.lock() {
            Ok(db) => db.prune_request_timeline_batch(
                retention.max_age_days,
                retention.max_rows,
                PRUNE_BATCH_ROWS,
            ),
            Err(_) => return,
        };
        match deleted {
            Ok(0) => break,
            Ok(count) => {
                total += count;
                if count < PRUNE_BATCH_ROWS as usize {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(error) => {
                tracing::warn!(%error, "Request timeline retention failed");
                break;
            }
        }
    }
    if total > 0 {
        tracing::info!(deleted = total, "Pruned request timeline rows");
    }
}

#[cfg(test)]
mod tests {
    use super::{TimelineQueue, TimelineRetention};
    use crate::session::db::SessionDb;
    use std::sync::{Arc, Mutex};

    fn temp_db() -> (tempdir_guard::Guard, Arc<Mutex<SessionDb>>) {
        let guard = tempdir_guard::Guard::new();
        let db = SessionDb::open_workflow_test_database(&guard.path.join("timeline.db")).unwrap();
        (guard, Arc::new(Mutex::new(db)))
    }

    mod tempdir_guard {
        pub struct Guard {
            pub path: std::path::PathBuf,
        }
        impl Guard {
            pub fn new() -> Self {
                let path =
                    std::env::temp_dir().join(format!("ib-timeline-{}", uuid::Uuid::new_v4()));
                std::fs::create_dir_all(&path).unwrap();
                Self { path }
            }
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }
    }

    #[test]
    fn queued_events_are_visible_after_flush_on_read_in_order() {
        let (_guard, db) = temp_db();
        let queue = TimelineQueue::default();
        for index in 0..5 {
            queue.enqueue("req", "event", serde_json::json!({"index": index}));
        }
        let db = db.lock().unwrap();
        queue.flush_into(&db);
        let events = db.request_timeline("req").unwrap();
        assert_eq!(events.len(), 5);
        assert!(events
            .iter()
            .enumerate()
            .all(|(index, event)| event.data["index"] == index));
        assert_eq!(queue.pending_len(), 0);
    }

    #[test]
    fn write_failure_rolls_back_and_replays_once_after_restart() {
        let (_guard, db) = temp_db();
        let queue = TimelineQueue::default();
        {
            let db = db.lock().unwrap();
            db.conn_for_tests()
                .execute_batch(
                    "CREATE TRIGGER reject_one BEFORE INSERT ON request_timeline
                WHEN NEW.kind='bad' BEGIN SELECT RAISE(ABORT,'temporarily unavailable'); END;",
                )
                .unwrap();
            queue.enqueue("req", "first", serde_json::json!({}));
            queue.enqueue("req", "bad", serde_json::json!({}));
            queue.flush_into(&db);
            assert!(db.request_timeline("req").unwrap().is_empty());
            assert!(queue.warning().is_some());
            queue.enqueue("req", "last", serde_json::json!({}));
            queue.flush_into(&db);
            db.conn_for_tests()
                .execute_batch("DROP TRIGGER reject_one")
                .unwrap();
            // Simulate a crash between primary commit and recovery acknowledgement.
            let payload: String = super::recovery_db(&db)
                .unwrap()
                .query_row(
                    "SELECT payload FROM pending ORDER BY seq LIMIT 1",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            db.timeline_events_batch(&[serde_json::from_str(&payload).unwrap()])
                .unwrap();
        }
        let restarted = TimelineQueue::default();
        let writer = restarted.spawn_writer(&db, TimelineRetention::default());
        drop(writer);
        let events = db.lock().unwrap().request_timeline("req").unwrap();
        assert_eq!(
            events.iter().map(|e| e.kind.as_str()).collect::<Vec<_>>(),
            ["first", "bad", "last"]
        );
        assert!(restarted.warning().is_none());
    }

    #[test]
    fn high_water_warns_without_evicting_old_events() {
        let queue = TimelineQueue::default();
        for i in 0..=super::HIGH_WATER {
            queue.enqueue("req", "event", serde_json::json!(i));
        }
        assert_eq!(queue.pending_len(), super::HIGH_WATER + 1);
        assert!(queue.warning().is_some());
        assert_eq!(queue.shared.state.lock().unwrap().pending[0].data, 0);
    }

    #[test]
    fn writer_thread_persists_and_final_flush_on_drop() {
        let (_guard, db) = temp_db();
        let queue = TimelineQueue::default();
        let writer = queue.spawn_writer(&db, TimelineRetention::default());
        queue.enqueue("req", "request_started", serde_json::json!({}));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while queue.pending_len() > 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        drop(writer);
        assert_eq!(db.lock().unwrap().request_timeline("req").unwrap().len(), 1);
    }

    #[test]
    fn retention_caps_rows_and_spares_unfinished_workflows() {
        let (_guard, db) = temp_db();
        {
            let db = db.lock().unwrap();
            for index in 0..10 {
                db.timeline_event(&format!("old-{index}"), "event", serde_json::json!({}))
                    .unwrap();
            }
            db.conn_for_tests()
                .execute(
                    "INSERT INTO workflow_runs(id,session_id,message_id,model,status,checkpoint) VALUES('wf','s',1,'m','paused','{}')",
                    [],
                )
                .unwrap();
            db.timeline_event("wf", "event", serde_json::json!({}))
                .unwrap();
            db.conn_for_tests()
                .execute(
                    "UPDATE request_timeline SET at='2000-01-01T00:00:00.000Z' WHERE request_id IN ('old-0','old-1','wf')",
                    [],
                )
                .unwrap();
            for index in 0..3 {
                db.timeline_event(&format!("new-{index}"), "event", serde_json::json!({}))
                    .unwrap();
            }
        }
        super::prune(
            &db,
            TimelineRetention {
                max_age_days: 30,
                max_rows: 6,
            },
        );
        let db = db.lock().unwrap();
        let remaining: Vec<String> = {
            let mut stmt = db
                .conn_for_tests()
                .prepare("SELECT request_id FROM request_timeline ORDER BY sequence")
                .unwrap();
            let rows = stmt.query_map([], |row| row.get(0)).unwrap();
            rows.collect::<rusqlite::Result<Vec<_>>>().unwrap()
        };
        assert!(remaining.contains(&"wf".to_string()));
        assert!(!remaining.contains(&"old-0".to_string()));
        assert!(remaining.contains(&"new-2".to_string()));
        assert!(remaining.len() <= 7, "{remaining:?}");
    }
}
