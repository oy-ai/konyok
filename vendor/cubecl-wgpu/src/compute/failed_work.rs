//! Launches the GPU accepted and did not finish (konyok patch, `HH-PATCH.md`).
//!
//! A Metal command buffer may fail on a healthy device: out of memory, a timeout, another process's
//! fault. What its launches write then holds old bytes. Any stream of the device may read them, so
//! each one reports the failure at its next sync point, once: whoever sees the error drops what it
//! computed, and the device can be used again.

use cubecl_core::server::ServerError;
use cubecl_environment::backtrace::BackTrace;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

static LOST: AtomicU64 = AtomicU64::new(0);

/// How often work on a GPU was lost in this process. Whoever keeps results on the device between
/// two reads compares it: a change means that they may hold old bytes.
pub fn lost_work() -> u64 {
    LOST.load(Ordering::Acquire)
}

/// The failures of a device, shared by its streams, and how many of them this stream reported.
#[derive(Clone, Debug, Default)]
pub struct FailedWork {
    device: Arc<Mutex<Failures>>,
    reported: u64,
}

#[derive(Debug, Default)]
struct Failures {
    count: u64,
    last: String,
}

impl FailedWork {
    /// The watch of a new stream: earlier failures are not its concern.
    pub fn stream(&self) -> Self {
        let reported = self.with(|failures| failures.count);
        Self {
            device: self.device.clone(),
            reported,
        }
    }

    /// Work of some stream failed for `reason`.
    pub fn record(&self, reason: String) {
        self.with(|failures| {
            failures.count += 1;
            failures.last = reason;
        });
        LOST.fetch_add(1, Ordering::Release);
    }

    /// The error of the failures since the last check, if there are any.
    pub fn check(&mut self) -> Result<(), ServerError> {
        let (count, reason) = self.with(|failures| (failures.count, failures.last.clone()));
        if count == self.reported {
            return Ok(());
        }
        self.reported = count;
        Err(ServerError::Generic {
            reason: format!("work on the GPU failed, its results are lost: {reason}"),
            backtrace: BackTrace::capture(),
        })
    }

    fn with<T>(&self, run: impl FnOnce(&mut Failures) -> T) -> T {
        run(&mut self.device.lock().unwrap_or_else(PoisonError::into_inner))
    }
}
