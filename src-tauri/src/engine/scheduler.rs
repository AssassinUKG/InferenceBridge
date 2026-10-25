use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

#[derive(Debug, Clone, serde::Serialize)]
pub struct SchedulerSnapshot {
    pub limit: u32,
    pub active: usize,
    pub queued: usize,
}

pub struct RequestScheduler {
    limit: u32,
    semaphore: Arc<Semaphore>,
    active: AtomicUsize,
    queued: AtomicUsize,
}

pub struct RequestPermit {
    scheduler: Arc<RequestScheduler>,
    _permit: OwnedSemaphorePermit,
}

struct QueuedRequest(Arc<RequestScheduler>);

impl Drop for QueuedRequest {
    fn drop(&mut self) {
        self.0.queued.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Drop for RequestPermit {
    fn drop(&mut self) {
        self.scheduler.active.fetch_sub(1, Ordering::SeqCst);
    }
}

impl RequestScheduler {
    pub fn new(limit: u32) -> Self {
        let limit = limit.max(1);
        Self {
            limit,
            semaphore: Arc::new(Semaphore::new(limit as usize)),
            active: AtomicUsize::new(0),
            queued: AtomicUsize::new(0),
        }
    }

    pub async fn acquire(self: &Arc<Self>) -> RequestPermit {
        self.queued.fetch_add(1, Ordering::SeqCst);
        let queued = QueuedRequest(self.clone());
        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .expect("request scheduler semaphore closed unexpectedly");
        drop(queued);
        self.active.fetch_add(1, Ordering::SeqCst);

        RequestPermit {
            scheduler: self.clone(),
            _permit: permit,
        }
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        SchedulerSnapshot {
            limit: self.limit,
            active: self.active.load(Ordering::SeqCst),
            queued: self.queued.load(Ordering::SeqCst),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RequestScheduler;
    use std::sync::Arc;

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
}
