// SPDX-License-Identifier: Apache-2.0

#![doc = include_str!("../README.md")]
#![allow(missing_docs)]

pub mod admit;
pub mod defaults;
pub mod experts;
pub mod ledger;
pub mod pressure;
pub mod sys;

mod guard;

pub use admit::{Budget, default_reserve};
pub use defaults::{FLOOR_CTX, RunDefaults, plan_run_defaults};
pub use experts::{
    DeviceRoom, ExpertPolicy, ExpertTiers, ModelBytes, RunBytes, parse_budget, plan_expert_tiers,
};
pub use guard::{
    GpuWorkingSet, GuardConfig, GuardStatus, LedgerRow, MemGuard, SYSTEM_SHORTAGE, Ticket,
    counts_against_ram, parse_reserve, set_gpu_probe,
};
pub use pressure::PressureLevel;
pub use sys::{OsProbe, ProcInfo, SystemMemory, SystemProbe, host_memory, self_footprint};
