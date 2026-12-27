// SPDX-License-Identifier: Apache-2.0

//! Device-pool readings that never block their caller on the device.
//!
//! burn's `Device::memory_pool_usage` is a message to the device's server thread, which answers
//! it between two pieces of work: while that thread sits in a sync (`waitUntilCompleted` on
//! Metal), the reading waits too. `/health` and `/status` read every pool's usage, so a device
//! that stopped completing work (a GPU stall) used to hang them, and with them the operator's
//! only way to see what happened.
//!
//! [`allocator_reserved`] runs the reading on a helper thread and waits at most a short time for
//! it; past that it answers with the last reading of that device. At most one reading per device
//! is outstanding: while one is still waiting, callers get the last value at once and no new
//! thread is started. How long the outstanding reading has waited is [`device_stall`]: a few
//! milliseconds normally, the length of a step under load, and growing without bound when the
//! device stopped (health reports it, shutdown stops waiting for it).

use konyok_core::Bytes;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use crate::Device;

/// How long a caller waits for a fresh reading when the device has answered before.
pub const PROBE_WAIT: Duration = Duration::from_millis(250);
/// How long the first reading of a device may take (a device that is still loading: the reading
/// waits for the upload in progress).
pub const FIRST_PROBE_WAIT: Duration = Duration::from_secs(2);

#[derive(Debug, Default)]
struct Cell {
    /// The last reading that came back.
    last: Option<Bytes>,
    /// Since when the outstanding reading waits (`None`: none outstanding).
    pending_since: Option<Instant>,
}

type Cells = Mutex<HashMap<String, Arc<Mutex<Cell>>>>;

static CELLS: std::sync::OnceLock<Cells> = std::sync::OnceLock::new();

fn cell(key: String) -> Arc<Mutex<Cell>> {
    let cells = CELLS.get_or_init(Default::default);
    let mut g = cells.lock().unwrap_or_else(|e| e.into_inner());
    g.entry(key).or_default().clone()
}

/// The allocator usage of an open device, if the backend reports it, without blocking on the
/// device for more than [`PROBE_WAIT`] ([`FIRST_PROBE_WAIT`] for its first reading): see the
/// module docs. A device that never answered reads as zero.
pub fn allocator_reserved(device: &Device) -> Bytes {
    let dev = device.clone();
    read_within(format!("{device:?}"), None, move || {
        dev.memory_pool_usage()
            .map(|u| Bytes(u.bytes_reserved))
            .unwrap_or(Bytes::ZERO)
    })
}

/// [`allocator_reserved`]'s mechanism for any reading `f` of the device `key`; `wait` overrides
/// the waits (tests).
fn read_within(
    key: String,
    wait: Option<Duration>,
    f: impl FnOnce() -> Bytes + Send + 'static,
) -> Bytes {
    let c = cell(key);
    let wait = {
        let mut g = c.lock().unwrap_or_else(|e| e.into_inner());
        if g.pending_since.is_some() {
            return g.last.unwrap_or(Bytes::ZERO);
        }
        g.pending_since = Some(Instant::now());
        wait.unwrap_or(if g.last.is_some() {
            PROBE_WAIT
        } else {
            FIRST_PROBE_WAIT
        })
    };
    let (tx, rx) = mpsc::channel();
    let cell_clone = c.clone();
    let spawned = std::thread::Builder::new()
        .name("konyok-pool-probe".into())
        .spawn(move || {
            let v = f();
            let mut g = cell_clone.lock().unwrap_or_else(|e| e.into_inner());
            g.last = Some(v);
            g.pending_since = None;
            drop(g);
            let _ = tx.send(v);
        });
    if spawned.is_err() {
        let mut g = c.lock().unwrap_or_else(|e| e.into_inner());
        g.pending_since = None;
        return g.last.unwrap_or(Bytes::ZERO);
    }
    match rx.recv_timeout(wait) {
        Ok(v) => v,
        Err(_) => c
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last
            .unwrap_or(Bytes::ZERO),
    }
}

/// How long the longest-waiting outstanding device reading has waited, over every device read
/// so far (`None`: none outstanding). A device that completes work answers within a step; one
/// that grows past seconds has stopped completing work.
pub fn device_stall() -> Option<Duration> {
    let cells = CELLS.get()?;
    let g = cells.lock().unwrap_or_else(|e| e.into_inner());
    g.values()
        .filter_map(|c| {
            c.lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending_since
                .map(|t| t.elapsed())
        })
        .max()
}

/// Whether process `pid` exists (a process of another user counts as alive), read through
/// [`konyok_memguard::sys::OsProbe`]. On an OS that probe cannot read, always `true` (callers then
/// keep what they would drop for a dead one).
pub fn pid_alive(pid: u64) -> bool {
    #[cfg(any(target_os = "macos", target_os = "linux", windows))]
    {
        use konyok_memguard::sys::{OsProbe, SystemProbe};
        u32::try_from(pid).is_ok_and(|id| id > 0 && OsProbe.process(id).is_some())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        let _ = pid;
        true
    }
}

/// Ends the process now with `code`, without running exit handlers or destructors (they may wait
/// on a device that stopped answering). For a shutdown that cannot finish.
pub fn exit_now(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
    konyok_memguard::sys::exit_immediately(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pid_alive_sees_this_process_only() {
        assert!(pid_alive(u64::from(std::process::id())));
        assert!(!pid_alive(0));
        assert!(!pid_alive(u64::from(u32::MAX)));
    }

    /// A reading that does not come back is answered with the last value within the wait, is
    /// not queued twice, shows as a stall, and clears when it finally returns.
    #[test]
    fn a_stuck_reading_answers_with_the_last_value() {
        let key = "test-device-stuck".to_string();
        assert_eq!(
            read_within(key.clone(), None, || Bytes::mib(7)),
            Bytes::mib(7)
        );
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let first_start = Instant::now();
        let v = read_within(key.clone(), Some(Duration::from_millis(50)), move || {
            let _ = release_rx.recv();
            Bytes::mib(9)
        });
        assert_eq!(
            v,
            Bytes::mib(7),
            "the last reading while the device is stuck"
        );
        assert!(first_start.elapsed() < Duration::from_secs(1));
        let second_start = Instant::now();
        let v = read_within(key.clone(), Some(Duration::from_secs(5)), || {
            panic!("a second reading must not start while one is outstanding")
        });
        assert_eq!(v, Bytes::mib(7));
        assert!(second_start.elapsed() < Duration::from_millis(100));
        assert!(device_stall().is_some_and(|d| d >= Duration::from_millis(50)));
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while cell(key.clone()).lock().unwrap().pending_since.is_some() {
            assert!(Instant::now() < deadline, "the reading never finished");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            read_within(key.clone(), None, || Bytes::mib(11)),
            Bytes::mib(11)
        );
    }
}
