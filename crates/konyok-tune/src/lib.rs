// SPDX-License-Identifier: Apache-2.0

//! `konyok-tune` — layer L6: sleep-time tuning (`docs/rfc/sleep-tune.md`).
//!
//! Accelerator work done while no request is in flight, turned into gated, reversible adapter
//! improvements that never touch base weights. Each module is owned by one task of the RFC's task
//! plan, so tasks do not edit each other's files:
//!
//! * [`sleep`]: the `[sleep]` config ([`sleep::config`]) and the scheduler policy ([`sleep::sched`]);
//! * [`capture`]: the tune-side view of captured traffic;
//! * [`dataset`]: capture shards to training batches;
//! * [`job`]: the tune job as a sleep job;
//! * [`gate`]: evaluation gates, promotion and rollback;
//! * [`teacher`]: the teacher top-k logit cache.

pub mod capture;
pub mod dataset;
pub mod gate;
pub mod job;
pub mod sleep;
pub mod teacher;
