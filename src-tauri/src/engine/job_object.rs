//! Tie managed child processes (llama-server, knowledge runtimes) to the
//! lifetime of InferenceBridge.
//!
//! On Windows every managed child is assigned to one process-wide Job Object
//! created with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. The job handle is kept
//! for the whole app lifetime and is never closed explicitly; when the app
//! exits for any reason (including a crash or a kill from Task Manager) the
//! OS closes the handle and terminates every process still in the job, so
//! llama-server can no longer be orphaned holding VRAM and its port.
//! On other platforms this is a no-op.

#[cfg(windows)]
mod imp {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// Raw job handle stored as an integer so the static is `Send + Sync`.
    static JOB: OnceLock<Option<usize>> = OnceLock::new();

    fn job_handle() -> Option<HANDLE> {
        let handle = JOB.get_or_init(|| {
            // SAFETY: plain Win32 calls with valid arguments; the returned
            // handle is checked before use and intentionally leaked.
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    tracing::warn!(
                        error = %std::io::Error::last_os_error(),
                        "Could not create the managed-process job object"
                    );
                    return None;
                }
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const core::ffi::c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok == 0 {
                    tracing::warn!(
                        error = %std::io::Error::last_os_error(),
                        "Could not configure kill-on-close for the managed-process job object"
                    );
                    return None;
                }
                Some(job as usize)
            }
        });
        handle.map(|job| job as HANDLE)
    }

    pub fn assign_child(child: &tokio::process::Child) {
        let (Some(job), Some(process)) = (job_handle(), child.raw_handle()) else {
            return;
        };
        // SAFETY: both handles are valid for the duration of this call; the
        // child handle is owned by `child`, which outlives the call.
        let ok = unsafe { AssignProcessToJobObject(job, process as HANDLE) };
        if ok == 0 {
            tracing::warn!(
                pid = child.id(),
                error = %std::io::Error::last_os_error(),
                "Could not assign managed process to the kill-on-close job object"
            );
        }
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn assign_child(_child: &tokio::process::Child) {}
}

/// Ensure `child` is terminated by the OS if InferenceBridge exits without
/// shutting it down (Windows only; no-op elsewhere).
pub fn assign_child(child: &tokio::process::Child) {
    imp::assign_child(child);
}
