// SPDX-License-Identifier: Apache-2.0

//! Sleep modes: what the engine may do while no request is in flight (`docs/rfc/sleep-tune.md`
//! §Modes). [`config`] holds the `[sleep]` section types; [`sched`] the scheduler policy.

pub mod config;
pub mod sched;

pub use config::{
    GpuAccess, MaxDuration, Mode, ModeLimits, ModeStack, QuietHours, QuietWindow, SleepBudget,
    SleepSettings, Trigger,
};
