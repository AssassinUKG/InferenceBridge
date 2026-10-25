//! Single-device ownership for managed GPU runtimes.
//!
//! InferenceBridge intentionally runs one heavyweight GPU workload at a time
//! on 24 GiB cards. The arbiter makes every ownership transition explicit so
//! chat, image, knowledge, and future audio runtimes cannot race independent
//! VRAM allocations.

use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum GpuWorkload {
    Idle = 0,
    Llm = 1,
    Image = 2,
    Knowledge = 3,
    Asr = 4,
    Tts = 5,
}

impl GpuWorkload {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Llm => "chat model",
            Self::Image => "image generation",
            Self::Knowledge => "embedding/reranking",
            Self::Asr => "speech recognition",
            Self::Tts => "speech synthesis",
        }
    }

    fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Llm,
            2 => Self::Image,
            3 => Self::Knowledge,
            4 => Self::Asr,
            5 => Self::Tts,
            _ => Self::Idle,
        }
    }
}

#[derive(Debug)]
pub struct GpuOwnershipConflict {
    pub requested: GpuWorkload,
    pub current: GpuWorkload,
}

impl fmt::Display for GpuOwnershipConflict {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Cannot reserve the GPU for {}; it is owned by {}",
            self.requested.label(),
            self.current.label()
        )
    }
}

#[derive(Debug, Default)]
pub struct GpuOwnershipArbiter {
    owner: AtomicU8,
}

impl GpuOwnershipArbiter {
    pub fn current(&self) -> GpuWorkload {
        GpuWorkload::from_u8(self.owner.load(Ordering::Acquire))
    }

    pub fn is_owned_by(&self, workload: GpuWorkload) -> bool {
        self.current() == workload
    }

    /// Reserve the device from one of the explicitly allowed owners. Dropping
    /// an uncommitted claim rolls back the transition, which keeps failed model
    /// launches from leaving a ghost owner behind.
    pub fn claim(
        self: &Arc<Self>,
        requested: GpuWorkload,
        allowed_current: &[GpuWorkload],
        release_to: Option<GpuWorkload>,
    ) -> Result<GpuClaim, GpuOwnershipConflict> {
        loop {
            let current = self.current();
            if !allowed_current.contains(&current) {
                return Err(GpuOwnershipConflict { requested, current });
            }
            if self
                .owner
                .compare_exchange(
                    current as u8,
                    requested as u8,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                return Ok(GpuClaim {
                    arbiter: Arc::clone(self),
                    requested,
                    release_to: release_to.unwrap_or(current),
                    committed: false,
                });
            }
        }
    }

    pub fn release_if(&self, workload: GpuWorkload) {
        let _ = self.owner.compare_exchange(
            workload as u8,
            GpuWorkload::Idle as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

#[derive(Debug)]
pub struct GpuClaim {
    arbiter: Arc<GpuOwnershipArbiter>,
    requested: GpuWorkload,
    release_to: GpuWorkload,
    committed: bool,
}

impl GpuClaim {
    /// Keep the requested owner after this transition guard is dropped.
    pub fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for GpuClaim {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let _ = self.arbiter.owner.compare_exchange(
            self.requested as u8,
            self.release_to as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_transition_rolls_back_to_the_previous_owner() {
        let arbiter = Arc::new(GpuOwnershipArbiter::default());
        {
            let mut llm = arbiter
                .claim(GpuWorkload::Llm, &[GpuWorkload::Idle], None)
                .expect("claim LLM");
            llm.commit();
        }
        {
            let _image = arbiter
                .claim(
                    GpuWorkload::Image,
                    &[GpuWorkload::Llm],
                    Some(GpuWorkload::Idle),
                )
                .expect("claim image");
            assert_eq!(arbiter.current(), GpuWorkload::Image);
        }
        assert_eq!(arbiter.current(), GpuWorkload::Idle);
    }

    #[test]
    fn conflicting_workload_cannot_steal_the_device() {
        let arbiter = Arc::new(GpuOwnershipArbiter::default());
        let mut knowledge = arbiter
            .claim(GpuWorkload::Knowledge, &[GpuWorkload::Idle], None)
            .expect("claim knowledge");
        knowledge.commit();
        let error = arbiter
            .claim(
                GpuWorkload::Image,
                &[GpuWorkload::Idle, GpuWorkload::Llm],
                None,
            )
            .expect_err("image must not steal knowledge allocation");
        assert_eq!(error.current, GpuWorkload::Knowledge);
    }
}
