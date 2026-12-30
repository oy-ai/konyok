// SPDX-License-Identifier: Apache-2.0

//! [`konyok_core::wait`], and waiting for the end of a child process.

pub use konyok_core::wait::*;

/// Kill child `pid` of this process and block until it has ended. Its exit status stays for whoever
/// started it.
#[cfg(unix)]
pub fn kill_child(pid: u32) {
    use rustix::process::{Pid, Signal, WaitId, WaitIdOptions, kill_process, waitid};
    let child = i32::try_from(pid).ok().and_then(Pid::from_raw);
    let ended = child.map(|child| {
        kill_process(child, Signal::KILL)?;
        waitid(
            WaitId::Pid(child),
            WaitIdOptions::EXITED | WaitIdOptions::NOWAIT,
        )
    });
    assert!(matches!(ended, Some(Ok(_))), "child {pid}: {ended:?}");
}
