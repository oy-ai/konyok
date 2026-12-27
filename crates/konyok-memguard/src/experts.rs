// SPDX-License-Identifier: Apache-2.0

//! Where the MoE expert bytes live: the tier plan the engine derives for one model on one
//! device, before any slot pool is built.
//!
//! Experts live in a tiered bank: T0 the device slot pools (VRAM on CUDA and Vulkan, wired
//! Metal buffers on Apple unified memory), T1 host RAM (pinned on CUDA, host-visible on Vulkan,
//! the mmap page cache on Metal), T2 the SSD (mmap, `F_NOCACHE` pread). Kernels stay unchanged:
//! after routing, expert ids are remapped to slot ids and the bank argument becomes the class
//! pool, so offload moves bytes, never math. When every expert fits, the plan is resident: zero
//! added work.

use konyok_core::Bytes;
use serde::{Deserialize, Serialize};

use crate::admit::default_reserve;

/// What one model costs in the expert bank's inputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelBytes {
    /// Dense (non-expert) weights that must stay resident on the device.
    pub dense: Bytes,
    /// Per MoE layer, one expert's bytes at its three projections (gate, up, down); a routed
    /// expert serves all three, so its worst case is the sum.
    pub experts_per_layer: Vec<[u64; 3]>,
    /// Experts the model holds per MoE layer.
    pub expert_count: u64,
    /// Experts one token routes to per MoE layer (top-k).
    pub used_experts: u64,
    /// Model bytes that stay host-only (a large embedding or PLE table), never on the device.
    pub host_only: Bytes,
}

/// What one run needs beside the experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunBytes {
    /// KV state at the target context length.
    pub kv_state_at_ctx: Bytes,
    /// Kernel scratch and staging buffers.
    pub scratch: Bytes,
    /// Slot pools the run serves; the device pool holds the experts for all of them.
    pub slots: u64,
}

/// What the device and the host have free for the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceRoom {
    /// Free bytes on the device (VRAM, or the headroom of a unified pool).
    pub device_free: Bytes,
    /// Unified memory (Apple Silicon): device and host are one physical pool.
    pub unified: bool,
    /// Free bytes on the host (RAM; on unified memory the not-wired part of the pool).
    pub host_free: Bytes,
    /// Room under the system wired ceiling (the Metal wiring cap of the GPU pools).
    pub wire_room: Bytes,
}

/// The engine's memory policy for the expert bank: the reserve kept free and the budget
/// override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertPolicy {
    /// Bytes kept free for the OS and everything else, from [`default_reserve`] over the
    /// system's total RAM.
    pub reserve: Bytes,
    /// The `mem.expert_budget` override (`KONYOK_EXPERT_BUDGET`, bytes or `24G`, or the model
    /// option `mem_budget`): `Some(0)` forces every expert resident regardless of room,
    /// `Some(n)` caps the device pool at `n` bytes (the minimum pool still applies), `None`
    /// lets the engine derive the pool from the room.
    pub budget_override: Option<Bytes>,
}

impl ExpertPolicy {
    /// The policy for a system with `system_total` bytes of RAM: the reserve from
    /// [`default_reserve`], no override.
    pub fn for_system(system_total: Bytes) -> ExpertPolicy {
        ExpertPolicy {
            reserve: default_reserve(system_total),
            budget_override: None,
        }
    }

    /// The policy with the `mem.expert_budget` knob applied (bytes or `24G`; `0` forces every
    /// expert resident). A malformed value is an error.
    pub fn from_config(system_total: Bytes) -> Result<ExpertPolicy, String> {
        let mut policy = ExpertPolicy::for_system(system_total);
        let text = konyok_config::section::<konyok_config::fixed::Mem>()
            .expert_budget
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty());
        if let Some(text) = text {
            policy.budget_override = Some(parse_budget(text)?);
        }
        Ok(policy)
    }
}

/// Where the expert bytes live, as the byte split of one plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertTiers {
    /// True when every expert fits on the device: the zero-overhead resident path.
    pub resident_all: bool,
    /// Bytes of the device slot pool (VRAM, or wired Metal buffers).
    pub device_bytes: Bytes,
    /// Bytes on the host tier: pinned RAM off-device, or the mmap page cache on unified memory
    /// (counted as not wired).
    pub host_bytes: Bytes,
    /// Bytes on the SSD tier (mmap, `F_NOCACHE` pread).
    pub disk_bytes: Bytes,
    /// The floor of the device pool: two tokens in flight, worst case, over all MoE layers.
    pub min_pool_bytes: Bytes,
}

/// Parse an expert budget override: plain bytes (`3221225472`) or an amount with a `K`, `M`,
/// `G` or `T` suffix (optionally `B` or `IB`), case-insensitive. `0` forces every expert
/// resident. A malformed value is an error.
pub fn parse_budget(text: &str) -> Result<Bytes, String> {
    let trimmed = text.trim();
    let tail = trimmed.trim_end_matches(|letter: char| letter.is_ascii_alphabetic());
    let (digits, suffix) = trimmed.split_at(tail.len());
    let amount: u64 = digits
        .trim()
        .parse()
        .map_err(|_| format!("expert budget {text:?}: expected bytes or \"24G\""))?;
    let shift: u32 = match suffix.to_ascii_uppercase().as_str() {
        "" | "B" => 0,
        "K" | "KB" | "KIB" => 10,
        "M" | "MB" | "MIB" => 20,
        "G" | "GB" | "GIB" => 30,
        "T" | "TB" | "TIB" => 40,
        other => return Err(format!("expert budget {text:?}: unknown suffix {other:?}")),
    };
    amount
        .checked_mul(1u64 << shift)
        .map(Bytes)
        .ok_or_else(|| format!("expert budget {text:?}: overflow"))
}

/// Plan where the expert bytes live for one model on one device.
///
/// The dense weights, the KV state, the scratch buffers and the policy reserve are set aside
/// from the device first; the rest of the device room, capped by the wiring ceiling on unified
/// memory, is the expert slot pool. When every expert fits, the plan is the resident one.
/// Otherwise the pool takes the remainder, never less than [`ExpertTiers::min_pool_bytes`], and
/// the rest goes to the host tier (pinned RAM, or the not-wired page cache on unified memory,
/// with the host-only table already served from it) and then to the SSD tier.
///
/// `policy.budget_override` replaces the derived room; a pool below the minimum is refused.
pub fn plan_expert_tiers(
    model: ModelBytes,
    run: RunBytes,
    dev: DeviceRoom,
    policy: ExpertPolicy,
) -> Result<ExpertTiers, String> {
    let expert_bytes: Bytes = model
        .experts_per_layer
        .iter()
        .map(|projections| {
            Bytes(
                projections[0]
                    .saturating_add(projections[1])
                    .saturating_add(projections[2]),
            )
        })
        .fold(Bytes::ZERO, |sum, one| sum.saturating_add(one));
    let experts_total = Bytes(expert_bytes.0.saturating_mul(model.expert_count));
    let worst_per_token = Bytes(expert_bytes.0.saturating_mul(model.used_experts));
    let min_pool = Bytes(worst_per_token.0.saturating_mul(2));
    let fixed = model
        .dense
        .saturating_add(run.kv_state_at_ctx)
        .saturating_add(run.scratch)
        .saturating_add(policy.reserve);
    let room_left = dev.device_free.saturating_sub(fixed);
    let pool_cap = if dev.unified {
        room_left.min(dev.wire_room)
    } else {
        room_left
    };
    let device_pool = match policy.budget_override {
        Some(override_bytes) if override_bytes == Bytes::ZERO => experts_total,
        Some(override_bytes) => override_bytes,
        None => pool_cap,
    };
    if experts_total <= device_pool {
        return Ok(ExpertTiers {
            resident_all: true,
            device_bytes: experts_total,
            host_bytes: Bytes::ZERO,
            disk_bytes: Bytes::ZERO,
            min_pool_bytes: min_pool,
        });
    }
    if device_pool < min_pool {
        return Err(format!(
            "expert pool {device_pool} below the minimum {min_pool}: \
             the device cannot hold two tokens in flight over all MoE layers"
        ));
    }
    let host_room = dev.host_free.saturating_sub(model.host_only);
    let rest = experts_total.saturating_sub(device_pool);
    let host_bytes = host_room.min(rest);
    let disk_bytes = rest.saturating_sub(host_bytes);
    Ok(ExpertTiers {
        resident_all: false,
        device_bytes: device_pool,
        host_bytes,
        disk_bytes,
        min_pool_bytes: min_pool,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 48-layer bank: 128 experts per layer at 4 MiB each, top-8, 24 GiB of experts.
    fn moe_model() -> ModelBytes {
        ModelBytes {
            dense: Bytes::gib(3),
            experts_per_layer: vec![[2_097_152, 1_048_576, 1_048_576]; 48],
            expert_count: 128,
            used_experts: 8,
            host_only: Bytes::gib(4),
        }
    }

    fn run_bytes() -> RunBytes {
        RunBytes {
            kv_state_at_ctx: Bytes::gib(1),
            scratch: Bytes::mib(512),
            slots: 4,
        }
    }

    /// A 24 GB discrete card with 23 GiB free and a 24 GiB-free host beside it.
    fn device_room() -> DeviceRoom {
        DeviceRoom {
            device_free: Bytes::gib(23),
            unified: false,
            host_free: Bytes::gib(24),
            wire_room: Bytes::gib(1024),
        }
    }

    fn gib_mib(gib: u64, mib: u64) -> Bytes {
        Bytes::gib(gib).saturating_add(Bytes::mib(mib))
    }

    /// The tiers of [`moe_model`] in `room`, on a machine with `system_gib` GiB of memory.
    fn moe_tiers(room: DeviceRoom, system_gib: u64) -> ExpertTiers {
        let policy = ExpertPolicy::for_system(Bytes::gib(system_gib));
        plan_expert_tiers(moe_model(), run_bytes(), room, policy).unwrap()
    }

    #[test]
    fn experts_partial_pool_on_a_small_device() {
        let tiers = moe_tiers(device_room(), 32);
        assert!(!tiers.resident_all);
        assert_eq!(tiers.device_bytes, gib_mib(14, 512));
        assert!(tiers.device_bytes.0 * 2 > Bytes::gib(24).0);
        assert_eq!(tiers.host_bytes, gib_mib(9, 512));
        assert_eq!(tiers.disk_bytes, Bytes::ZERO);
        assert_eq!(tiers.min_pool_bytes, Bytes::gib(3));
    }

    #[test]
    fn experts_resident_when_every_expert_fits() {
        let room = DeviceRoom {
            device_free: Bytes::gib(480),
            unified: true,
            host_free: Bytes::gib(32),
            wire_room: Bytes::gib(400),
        };
        let tiers = moe_tiers(room, 512);
        assert!(tiers.resident_all);
        assert_eq!(tiers.device_bytes, Bytes::gib(24));
        assert_eq!(tiers.host_bytes, Bytes::ZERO);
        assert_eq!(tiers.disk_bytes, Bytes::ZERO);
    }

    #[test]
    fn experts_spill_across_all_three_tiers() {
        let model = ModelBytes {
            dense: Bytes::gib(8),
            experts_per_layer: vec![[7_340_032, 3_670_016, 3_670_016]; 64],
            expert_count: 256,
            used_experts: 8,
            host_only: Bytes::gib(2),
        };
        let run = RunBytes {
            kv_state_at_ctx: Bytes::gib(4),
            scratch: Bytes::gib(1),
            slots: 2,
        };
        let room = DeviceRoom {
            device_free: Bytes::gib(300),
            unified: true,
            host_free: Bytes::gib(40),
            wire_room: Bytes::gib(150),
        };
        let tiers =
            plan_expert_tiers(model, run, room, ExpertPolicy::for_system(Bytes::gib(512))).unwrap();
        assert!(!tiers.resident_all);
        assert_eq!(tiers.device_bytes, Bytes::gib(150));
        assert_eq!(tiers.host_bytes, Bytes::gib(38));
        assert_eq!(tiers.disk_bytes, Bytes::gib(36));
        assert_eq!(tiers.min_pool_bytes, Bytes::gib(14));
    }

    #[test]
    fn experts_unified_spill_uses_host_and_disk() {
        let room = DeviceRoom {
            device_free: Bytes::gib(16),
            unified: true,
            host_free: Bytes::gib(5),
            wire_room: Bytes::gib(14),
        };
        let tiers = moe_tiers(room, 24);
        assert!(!tiers.resident_all);
        assert_eq!(tiers.device_bytes, gib_mib(8, 512));
        assert_eq!(tiers.host_bytes, Bytes::gib(1));
        assert_eq!(tiers.disk_bytes, gib_mib(14, 512));
        assert_eq!(tiers.min_pool_bytes, Bytes::gib(3));
    }

    #[test]
    fn experts_refuse_a_pool_below_the_minimum() {
        let policy = ExpertPolicy {
            reserve: Bytes::gib(4),
            budget_override: Some(Bytes::gib(1)),
        };
        let refused = plan_expert_tiers(moe_model(), run_bytes(), device_room(), policy);
        assert!(refused.is_err());
        let problem = refused.err().unwrap_or_default();
        assert!(problem.contains("minimum"));
    }

    #[test]
    fn experts_override_zero_forces_resident() {
        let tiny = DeviceRoom {
            device_free: Bytes::gib(5),
            unified: false,
            host_free: Bytes::gib(8),
            wire_room: Bytes::gib(1024),
        };
        let policy = ExpertPolicy {
            reserve: Bytes::gib(4),
            budget_override: Some(Bytes::ZERO),
        };
        let tiers = plan_expert_tiers(moe_model(), run_bytes(), tiny, policy).unwrap();
        assert!(tiers.resident_all);
        assert_eq!(tiers.device_bytes, Bytes::gib(24));
    }

    #[test]
    fn experts_budget_parses_bytes_and_suffixes() {
        assert_eq!(parse_budget("0").unwrap(), Bytes::ZERO);
        assert_eq!(parse_budget("3221225472").unwrap(), Bytes::gib(3));
        assert_eq!(parse_budget("24G").unwrap(), Bytes::gib(24));
        assert_eq!(parse_budget("24g").unwrap(), Bytes::gib(24));
        assert_eq!(parse_budget("24 GiB").unwrap(), Bytes::gib(24));
        assert_eq!(parse_budget("512M").unwrap(), Bytes::mib(512));
        assert_eq!(parse_budget("2K").unwrap(), Bytes(2048));
        assert_eq!(parse_budget("2T").unwrap(), Bytes(2 << 40));
        assert_eq!(parse_budget(" 16G ").unwrap(), Bytes::gib(16));
        for bad in ["", "abc", "24X", "24 32", "-8", "18446744073709551615G"] {
            assert!(parse_budget(bad).is_err(), "accepted {bad:?}");
        }
    }
}
