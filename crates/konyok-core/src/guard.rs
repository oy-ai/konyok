// SPDX-License-Identifier: Apache-2.0

//! Panic containment at request boundaries (review 11-04, P0-6).
//!
//! burn panics on shape/device/dtype mismatches (`burn-tensor` `check!`) and `#[backend_extension]`
//! panics when called with a tensor of an unlisted backend. Our crates validate shapes at every crate
//! boundary *before* calling burn (so input errors are `Err`, not panics), and every place where one
//! request's compute runs — each scheduler step, each `ServiceModel::call`, each training step — is
//! additionally wrapped in [`catch`], which turns a panic into `Error::Internal` (HTTP 500) for that
//! request instead of taking the process down. Requires `panic = "unwind"` (workspace profiles).
//!
//! A caught panic means a validation gap: it is logged with its message and a conformance test
//! should be added for the input that caused it.

use crate::{Error, Result};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Run `f`, converting a panic into `Error::Internal` naming `what`.
///
/// `AssertUnwindSafe` is deliberate: after a caught panic the caller must drop the state the closure
/// touched (the scheduler drops the slot and its cache; a service call has no state).
pub fn catch<T>(what: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic payload".to_string());
            Err(Error::Internal(format!("panic in {what}: {msg}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panics_become_internal_errors() {
        let r: Result<()> = catch("test op", || panic!("shape mismatch [2, 3] vs [3, 2]"));
        let e = r.unwrap_err();
        assert_eq!(e.kind(), crate::ErrorKind::Internal);
        assert!(e.to_string().contains("shape mismatch"), "{e}");
        assert_eq!(catch("ok", || Ok(7)).unwrap(), 7);
    }
}
