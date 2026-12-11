//! Off-lock persistence for request timeline events.
//!
//! Hot paths (request start/finish, first token, request input preview,
//! performance metrics) used to insert into SQLite while holding the global
//! `AppState` write lock. They now push a pending event into this bounded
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

/// Hard cap on queued, not yet persisted events. Beyond it the oldest pending
/// events are dropped with a warning instead of blocking an async runtime thread.
const MAX_PENDING_EVENTS: usize = 20_000;
const PRUNE_INTERVAL: Duration = Duration::from_secs(60 * 60);
const PRUNE_BATCH_ROWS: u32 = 5_000;

struct PendingTimelineEvent {
    request_id: String,
    kind: String,
    data: Value,
}

#[derive(Default)]
struct QueueState {
    pending: VecDeque<PendingTimelineEvent>,
    shutdown: bool,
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
        if state.pending.len() >= MAX_PENDING_EVENTS {
            state.pending.pop_front();
            tracing::warn!("Request timeline queue is full; dropping the oldest pending event");
        }
        state.pending.push_back(PendingTimelineEvent {
            request_id: request_id.to_string(),
            kind: kind.to_string(),
            data,
        });
        drop(state);
        self.shared.wake.notify_one();
    }

    fn take_pending(&self) -> Vec<PendingTimelineEvent> {
        self.shared
            .state
            .lock()
            .map(|mut state| state.pending.drain(..).collect())
            .unwrap_or_default()
    }

    /// Persist everything queued so far using an already locked database.
    /// Callers must hold the `SessionDb` mutex so writes from the writer
    /// thread and readers stay strictly ordered.
    pub fn flush_into(&self, db: &SessionDb) {
        let events = self.take_pending();
        if events.is_empty() {
            return;
        }
        if let Err(error) = db.timeline_events_batch(
            events
                .into_iter()
                .map(|event| (event.request_id, event.kind, event.data)),
        ) {
            tracing::warn!(%error, "Could not persist request timeline events");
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
                if state.pending.is_empty() {
                    let wait = next_prune
                        .saturating_duration_since(Instant::now())
                        .min(Duration::from_secs(30));
                    let _ = self.shared.wake.wait_timeout(state, wait);
                }
            }
            let Some(db) = db.upgrade() else {
                return;
            };
            if self.pending_len() > 0 {
                // Let a burst accumulate briefly so it commits as one batch.
                std::thread::sleep(Duration::from_millis(5));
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
