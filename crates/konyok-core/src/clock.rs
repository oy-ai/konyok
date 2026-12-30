// SPDX-License-Identifier: Apache-2.0

//! The one clock of the engine. Whatever decides by time (idle unloading, deadlines, retries) gets
//! it handed in: [`SystemClock`] in the program, [`ManualClock`] in tests, where time passes only
//! when the test says so and no result depends on the load of the machine.
//!
//! Waiting for an event with a deadline takes three steps: note the event's wake-up, ask
//! [`Clock::left`] how long to wait at most, and look at [`Clock::now`] again after waking up. A
//! clock moved by hand gives no such time; it wakes the waiters through [`Clock::on_advance`].

use std::fmt;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Let real time pass: the one door for a thread that has nothing to wait for. Whoever waits for an
/// event or decides by time takes a [`Clock`]. Its users, and why nothing better exists:
///
/// * a server the engine starts, or stops, says nothing when it is ready or gone (`supervise`);
/// * a stalled device says nothing at all, and the watchdog of a shutdown must not wait on it;
/// * the pause before a download is tried again;
/// * the slowed-down reads of an experiment (`KONYOK_Q4X_IO_GBPS`);
/// * pages of a file that are still on their way to the disk, and memory Metal gives back late, in
///   the tests that look for them.
#[allow(clippy::disallowed_methods, reason = "the one door")]
pub fn pause(time: Duration) {
    std::thread::sleep(time);
}

/// Called after a clock was moved by hand.
pub type OnAdvance = Box<dyn Fn() + Send + Sync>;

/// A monotonic clock.
pub trait Clock: Send + Sync + fmt::Debug {
    /// Time since an arbitrary fixed origin.
    fn now(&self) -> Duration;

    /// Let `time` pass: between two looks at something that gives no event.
    fn sleep(&self, time: Duration);

    /// Real time until `end`, for a wait that an event may end earlier. `None`: this clock is moved
    /// by hand and calls the [`Clock::on_advance`] hooks instead.
    fn left(&self, end: Duration) -> Option<Duration>;

    /// Have `hook` called whenever the clock is moved by hand; never for a clock that runs.
    fn on_advance(&self, hook: OnAdvance);
}

/// The machine's monotonic clock.
#[derive(Debug)]
pub struct SystemClock(Instant);

impl Default for SystemClock {
    fn default() -> Self {
        SystemClock(Instant::now())
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.0.elapsed()
    }

    fn sleep(&self, time: Duration) {
        pause(time);
    }

    fn left(&self, end: Duration) -> Option<Duration> {
        Some(end.saturating_sub(self.now()))
    }

    fn on_advance(&self, _hook: OnAdvance) {}
}

/// A clock that moves only when told to, or when someone sleeps on it.
#[derive(Default)]
pub struct ManualClock {
    now: Mutex<Duration>,
    hooks: Mutex<Vec<OnAdvance>>,
}

impl fmt::Debug for ManualClock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ManualClock({:?})", self.now())
    }
}

impl ManualClock {
    /// Move the clock and wake whoever waits for it.
    pub fn advance(&self, by: Duration) {
        *self.now.lock().unwrap_or_else(PoisonError::into_inner) += by;
        let hooks = self.hooks.lock().unwrap_or_else(PoisonError::into_inner);
        hooks.iter().for_each(|hook| hook());
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Duration {
        *self.now.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn sleep(&self, time: Duration) {
        self.advance(time);
    }

    fn left(&self, _end: Duration) -> Option<Duration> {
        None
    }

    fn on_advance(&self, hook: OnAdvance) {
        self.hooks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(hook);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn a_manual_clock_moves_only_when_told_and_calls_its_hooks() {
        let clock = ManualClock::default();
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        clock.on_advance(Box::new(move || {
            seen.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(clock.now(), Duration::ZERO);
        clock.advance(Duration::from_secs(3));
        clock.sleep(Duration::from_secs(4));
        assert_eq!(clock.now(), Duration::from_secs(7));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(clock.left(Duration::from_secs(9)), None);
    }

    #[test]
    fn the_system_clock_never_runs_back_and_knows_what_is_left() {
        let clock = SystemClock::default();
        let first = clock.now();
        assert!(clock.now() >= first);
        assert_eq!(clock.left(Duration::ZERO), Some(Duration::ZERO));
        assert!(
            clock
                .left(Duration::MAX)
                .is_some_and(|left| left > Duration::from_secs(1))
        );
    }
}
