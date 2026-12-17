use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::Notify;

#[derive(Debug, Clone, serde::Serialize)]
pub struct SchedulerSnapshot {
    pub limit: u32,
    pub active: usize,
    pub queued: usize,
}

pub struct RequestScheduler {
    // Serializes admission, release, and resizing. Never held across an await.
    state: Mutex<SchedulerState>,
}

struct SchedulerState {
    limit: u32,
    active: usize,
    reserved: bool,
    queue: VecDeque<Arc<Notify>>,
}

impl SchedulerState {
    fn slot_available(&self) -> bool {
        !self.reserved && self.active < self.limit as usize
    }

    fn wake_next(&self) {
        if self.slot_available() {
            if let Some(next) = self.queue.front() {
                next.notify_one();
            }
        }
    }
}

pub struct RequestPermit {
    scheduler: Arc<RequestScheduler>,
}

pub(crate) struct SlotReservation {
    scheduler: Arc<RequestScheduler>,
}

/// Why a bounded admission was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerAdmissionError {
    /// The wait queue already holds `max_queued` requests.
    QueueFull { max_queued: usize },
    /// No slot became free within the configured wait timeout.
    WaitTimeout { waited: Duration },
}

impl std::fmt::Display for SchedulerAdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QueueFull { max_queued } => write!(
                f,
                "The inference queue is full ({max_queued} request(s) already waiting). Retry later."
            ),
            Self::WaitTimeout { waited } => write!(
                f,
                "No inference slot became free within {}s. Retry later.",
                waited.as_secs()
            ),
        }
    }
}

struct QueuedRequest {
    scheduler: Arc<RequestScheduler>,
    ready: Arc<Notify>,
    admitted: bool,
}

impl Drop for QueuedRequest {
    fn drop(&mut self) {
        if !self.admitted {
            let mut state = self.scheduler.state.lock().unwrap();
            state.queue.retain(|entry| !Arc::ptr_eq(entry, &self.ready));
            state.wake_next();
        }
    }
}

impl Drop for RequestPermit {
    fn drop(&mut self) {
        let mut state = self.scheduler.state.lock().unwrap();
        state.active -= 1;
        state.wake_next();
    }
}

impl Drop for SlotReservation {
    fn drop(&mut self) {
        let mut state = self.scheduler.state.lock().unwrap();
        state.reserved = false;
        state.wake_next();
    }
}

impl RequestScheduler {
    pub fn new(limit: u32) -> Self {
        Self {
            state: Mutex::new(SchedulerState {
                limit: limit.max(1),
                active: 0,
                reserved: false,
                queue: VecDeque::new(),
            }),
        }
    }

    /// Unbounded wait for a slot (desktop/internal callers).
    pub async fn acquire(self: &Arc<Self>) -> RequestPermit {
        self.acquire_bounded(0, None)
            .await
            .expect("unbounded requests are never rejected")
    }

    /// Bounded admission for public API callers. `max_queued == 0` and
    /// `timeout == None` leave the corresponding bound disabled.
    pub async fn acquire_bounded(
        self: &Arc<Self>,
        max_queued: usize,
        timeout: Option<Duration>,
    ) -> Result<RequestPermit, SchedulerAdmissionError> {
        let queued = {
            let mut state = self.state.lock().unwrap();
            if state.slot_available() && state.queue.is_empty() {
                state.active += 1;
                return Ok(RequestPermit {
                    scheduler: self.clone(),
                });
            }
            if max_queued > 0 && state.queue.len() >= max_queued {
                return Err(SchedulerAdmissionError::QueueFull { max_queued });
            }
            let ready = Arc::new(Notify::new());
            state.queue.push_back(ready.clone());
            state.wake_next();
            QueuedRequest {
                scheduler: self.clone(),
                ready,
                admitted: false,
            }
        };
        match timeout {
            Some(waited) => tokio::time::timeout(waited, self.acquire_queued(queued))
                .await
                .map_err(|_| SchedulerAdmissionError::WaitTimeout { waited }),
            None => Ok(self.acquire_queued(queued).await),
        }
    }

    async fn acquire_queued(self: &Arc<Self>, mut queued: QueuedRequest) -> RequestPermit {
        loop {
            queued.ready.notified().await;
            let mut state = self.state.lock().unwrap();
            if state.slot_available()
                && state
                    .queue
                    .front()
                    .is_some_and(|front| Arc::ptr_eq(front, &queued.ready))
            {
                state.queue.pop_front();
                state.active += 1;
                queued.admitted = true;
                state.wake_next();
                return RequestPermit {
                    scheduler: self.clone(),
                };
            }
        }
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        let state = self.state.lock().unwrap();
        SchedulerSnapshot {
            limit: state.limit,
            active: state.active,
            queued: state.queue.len(),
        }
    }

    /// True when any request holds or waits for a slot.
    pub fn has_in_flight(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.active > 0 || !state.queue.is_empty()
    }

    /// Atomically exclude new requests while an idle runtime is being replaced.
    pub(crate) fn try_reserve_idle(self: &Arc<Self>) -> Option<SlotReservation> {
        let mut state = self.state.lock().unwrap();
        if state.active != 0 || state.reserved || !state.queue.is_empty() {
            return None;
        }
        state.reserved = true;
        Some(SlotReservation {
            scheduler: self.clone(),
        })
    }

    pub(crate) fn try_reserve_other_slots(self: &Arc<Self>) -> Option<SlotReservation> {
        let mut state = self.state.lock().unwrap();
        if state.active != 1 || state.reserved || (state.limit > 1 && !state.queue.is_empty()) {
            return None;
        }
        state.reserved = true;
        Some(SlotReservation {
            scheduler: self.clone(),
        })
    }

    /// Resize in place. Running requests can finish after a shrink, and queued
    /// requests can start only once active usage is below the new limit.
    pub fn set_limit(&self, limit: u32) {
        let mut state = self.state.lock().unwrap();
        state.limit = limit.max(1);
        state.wake_next();
    }
}

#[cfg(test)]
mod tests {
    use super::{RequestScheduler, SchedulerAdmissionError};
    use std::sync::Arc;
    use std::time::Duration;

    #[tokio::test]
    async fn idle_reservation_never_steals_a_slot_or_admits_work_during_a_switch() {
        let scheduler = Arc::new(RequestScheduler::new(1));
        let held = scheduler.acquire().await;
        assert!(scheduler.try_reserve_idle().is_none());
        drop(held);
        let reservation = scheduler.try_reserve_idle().unwrap();
        let other = scheduler.clone();
        let waiting = tokio::spawn(async move { other.acquire().await });
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while scheduler.snapshot().queued == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("request did not queue");
        assert_eq!(scheduler.snapshot().active, 0);
        drop(reservation);
        assert!(scheduler.try_reserve_idle().is_none());
        drop(waiting.await.unwrap());
        assert!(!scheduler.has_in_flight());
    }

    #[tokio::test]
    async fn cancelled_wait_does_not_leave_a_ghost_queued_request() {
        let scheduler = Arc::new(RequestScheduler::new(1));
        let active = scheduler.acquire().await;
        let waiting =
            tokio::time::timeout(std::time::Duration::from_millis(10), scheduler.acquire()).await;
        assert!(waiting.is_err());
        assert_eq!(scheduler.snapshot().queued, 0);
        drop(active);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[tokio::test]
    async fn context_reload_reserves_spare_slots_until_the_runtime_is_ready() {
        let scheduler = Arc::new(RequestScheduler::new(2));
        let current = scheduler.acquire().await;
        let concurrent = scheduler.acquire().await;
        assert!(scheduler.try_reserve_other_slots().is_none());
        drop(concurrent);

        let reservation = scheduler.try_reserve_other_slots().unwrap();
        scheduler.set_limit(3);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(10), scheduler.acquire())
                .await
                .is_err()
        );
        drop(reservation);
        let next = scheduler.acquire().await;
        assert_eq!(scheduler.snapshot().active, 2);
        drop((current, next));
    }

    #[tokio::test]
    async fn resize_in_place_never_exceeds_the_new_limit() {
        let scheduler = Arc::new(RequestScheduler::new(2));
        let first = scheduler.acquire().await;
        let second = scheduler.acquire().await;
        let waiting = scheduler.acquire();
        tokio::pin!(waiting);
        assert!(tokio::time::timeout(Duration::ZERO, &mut waiting)
            .await
            .is_err());
        assert_eq!(scheduler.snapshot().queued, 1);
        scheduler.set_limit(1);
        drop(first);
        // This request was already waiting before the shrink.
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut waiting)
                .await
                .is_err()
        );
        drop(second);
        let only = tokio::time::timeout(Duration::from_millis(200), waiting)
            .await
            .expect("slot frees after shrink");
        assert_eq!(scheduler.snapshot().limit, 1);
        scheduler.set_limit(3);
        let a = scheduler.acquire().await;
        let b = scheduler.acquire().await;
        assert_eq!(scheduler.snapshot().active, 3);
        assert_eq!(scheduler.snapshot().limit, 3);
        drop((only, a, b));
    }

    #[tokio::test]
    async fn bounded_admission_rejects_full_queue_and_times_out() {
        let scheduler = Arc::new(RequestScheduler::new(1));
        let held = scheduler.acquire_bounded(1, None).await.expect("free slot");
        let waiting = {
            let scheduler = scheduler.clone();
            tokio::spawn(async move { scheduler.acquire_bounded(1, None).await.map(|_| ()) })
        };
        while scheduler.snapshot().queued == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(
            scheduler.acquire_bounded(1, None).await.err(),
            Some(SchedulerAdmissionError::QueueFull { max_queued: 1 })
        );
        assert!(matches!(
            scheduler
                .acquire_bounded(0, Some(Duration::from_millis(10)))
                .await,
            Err(SchedulerAdmissionError::WaitTimeout { .. })
        ));
        drop(held);
        waiting.await.unwrap().expect("queued request admitted");
        assert_eq!(scheduler.snapshot().queued, 0);
        assert_eq!(scheduler.snapshot().active, 0);
    }
}
