// SPDX-License-Identifier: Apache-2.0

//! How long prompts and running answers share a device: a prompt's chunk on a deep sequence takes
//! seconds, a token of an answer milliseconds. One of each in turn leaves the answers next to nothing.

use std::time::Duration;

/// A shorter chunk is not made up for: nobody notices the wait, and many short requests that start
/// together go on as they did.
const NOTICED: Duration = Duration::from_millis(100);

/// The time that running answers are owed for the prompt chunks they waited for.
#[derive(Debug, Clone, Copy, Default)]
pub struct FairReading {
    owed: Duration,
}

impl FairReading {
    /// Whether a prompt chunk may run in this step, after the answers of the step took `wrote`
    /// (`None`: no answer is running, so nobody waits). Where the chunks end does not change.
    pub fn may_read(&mut self, wrote: Option<Duration>) -> bool {
        self.owed = wrote.map_or(Duration::ZERO, |time| self.owed.saturating_sub(time));
        self.owed.is_zero()
    }

    /// An answer that runs alone took `time` for its own round, outside the calls answers share.
    pub fn wrote(&mut self, time: Duration) {
        self.owed = self.owed.saturating_sub(time);
    }

    /// A prompt chunk ran for `time`: after a long one the answers get as much before the next.
    pub fn read(&mut self, time: Duration) {
        if time >= NOTICED {
            self.owed = self.owed.saturating_add(time);
        }
    }
}
