// SPDX-License-Identifier: Apache-2.0

//! Kernel candidates that a tuner is running right now, and the end of a process between them.
//!
//! A tuner notes on disk which candidate it runs, so that one that hangs the device is not run
//! again. An ordinary exit has to wait for the running candidate, or the note stays behind and
//! bans a sound kernel. [`Trials::close`] is that wait.

use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// The candidates of this process.
pub static TRIALS: Trials = Trials::new();

/// Counts running candidates and refuses new ones once closed.
#[derive(Debug, Default)]
pub struct Trials {
    state: Mutex<State>,
    ended: Condvar,
}

#[derive(Debug, Default)]
struct State {
    running: usize,
    stopping: bool,
    closed: bool,
}

/// One running candidate; dropping it ends it.
#[derive(Debug)]
pub struct Trial<'a>(&'a Trials);

impl Trials {
    /// No candidate runs, new ones may start.
    pub const fn new() -> Trials {
        Trials {
            state: Mutex::new(State {
                running: 0,
                stopping: false,
                closed: false,
            }),
            ended: Condvar::new(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts a candidate; `None` once closed.
    pub fn begin(&self) -> Option<Trial<'_>> {
        let mut state = self.state();
        if state.closed {
            return None;
        }
        state.running += 1;
        Some(Trial(self))
    }

    /// Lets tuning end as soon as it can: the running candidates finish, and none that measures
    /// starts after this.
    pub fn stop(&self) {
        self.state().stopping = true;
    }

    /// Whether tuning is ending: [`Trials::stop`] was called, or [`Trials::close`] closed it.
    pub fn stopping(&self) -> bool {
        let state = self.state();
        state.stopping || state.closed
    }

    /// Whether [`Trials::close`] was called.
    pub fn closed(&self) -> bool {
        self.state().closed
    }

    /// Lets no new candidate start and waits at most `limit` for the running ones; whether all
    /// of them ended.
    pub fn close(&self, limit: Duration) -> bool {
        let mut state = self.state();
        state.closed = true;
        let (state, _) = self
            .ended
            .wait_timeout_while(state, limit, |s| s.running > 0)
            .unwrap_or_else(|e| e.into_inner());
        state.running == 0
    }
}

impl Drop for Trial<'_> {
    fn drop(&mut self) {
        self.0.state().running -= 1;
        self.0.ended.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_waits_for_a_running_candidate_and_refuses_new_ones() {
        let trials = Trials::new();
        let trial = trials.begin().unwrap();
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(50));
                drop(trial);
            });
            assert!(trials.close(Duration::from_secs(20)));
        });
        assert!(trials.closed() && trials.begin().is_none());
    }

    #[test]
    fn close_gives_up_on_a_hanging_candidate() {
        let trials = Trials::new();
        let _hangs = trials.begin().unwrap();
        assert!(!trials.close(Duration::from_millis(20)));
    }
}
