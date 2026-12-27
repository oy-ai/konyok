// SPDX-License-Identifier: Apache-2.0

//! The run defaults one model gets on one device before a serve or a bench starts: the context
//! length, the slot count and the expert tiers, from the model's byte split and the room the
//! device and the host leave, so a small card runs a large model without tuning flags.

use konyok_core::Bytes;
use serde::{Deserialize, Serialize};

use crate::experts::{
    DeviceRoom, ExpertPolicy, ExpertTiers, ModelBytes, RunBytes, plan_expert_tiers,
};

/// The context length the planner never goes below: a run needing less is refused with its bytes.
pub const FLOOR_CTX: usize = 4096;

/// The slot count a device with room for more than one sequence runs: the scheduler's default.
const DEFAULT_SLOTS: u64 = 2;

/// What the engine derives for one model on one device before any slot pool is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunDefaults {
    /// The context length: the largest power of two at or below the model's maximum whose KV
    /// state fits beside the dense weights, the scratch, the reserve and the expert pool.
    pub ctx: usize,
    /// The slot count: one while the device leaves under 8 GiB, else the scheduler's default.
    pub slots: u64,
    /// Where the expert bytes live at that context length.
    pub tiers: ExpertTiers,
}

/// Plan the run defaults for one model on one device.
///
/// The device room is set aside first for the dense weights, the scratch, the reserve and the
/// minimum expert pool; the context is the largest power of two at or below `max_ctx` whose KV
/// state (`slots` sequences at `kv_per_token` bytes per token) still fits beside them, and
/// [`plan_expert_tiers`] splits the experts for it. A context the device cannot hold may spill its
/// KV remainder into host RAM beside the offloaded bank; a run below [`FLOOR_CTX`] is refused with
/// the byte numbers. A `budget_override` replaces the derived pool and is never spilled.
pub fn plan_run_defaults(
    model: ModelBytes,
    kv_per_token: u64,
    scratch: Bytes,
    max_ctx: usize,
    dev: DeviceRoom,
    policy: ExpertPolicy,
) -> Result<RunDefaults, String> {
    let slots = if dev.device_free < Bytes::gib(8) {
        1
    } else {
        DEFAULT_SLOTS
    };
    let layer_bytes: u64 = model
        .experts_per_layer
        .iter()
        .map(|projections| {
            projections[0]
                .saturating_add(projections[1])
                .saturating_add(projections[2])
        })
        .sum();
    let used = model.used_experts;
    let experts_total = Bytes(layer_bytes.saturating_mul(model.expert_count));
    let min_pool = Bytes(layer_bytes.saturating_mul(used).saturating_mul(2));
    let dense = model.dense;
    let fixed = dense.saturating_add(scratch).saturating_add(policy.reserve);
    let room = dev.device_free.saturating_sub(fixed);
    let mut ctx: usize = 1;
    while ctx.saturating_mul(2) <= max_ctx {
        ctx *= 2;
    }
    while ctx >= FLOOR_CTX {
        let kv = Bytes(
            (ctx as u64)
                .saturating_mul(slots)
                .saturating_mul(kv_per_token),
        );
        let run = RunBytes {
            kv_state_at_ctx: kv,
            scratch,
            slots,
        };
        if let Ok(tiers) = plan_expert_tiers(model.clone(), run, dev, policy) {
            return Ok(RunDefaults { ctx, slots, tiers });
        }
        if policy.budget_override.is_none() {
            let pool = if dev.unified {
                room.min(dev.wire_room)
            } else {
                room
            };
            let kv_on_host = kv.saturating_sub(pool.saturating_sub(min_pool));
            let host_room = dev.host_free.saturating_sub(model.host_only);
            if pool >= min_pool && kv_on_host <= host_room {
                let rest = experts_total.saturating_sub(min_pool);
                let host_bytes = host_room.saturating_sub(kv_on_host).min(rest);
                let tiers = ExpertTiers {
                    resident_all: false,
                    device_bytes: min_pool,
                    host_bytes,
                    disk_bytes: rest.saturating_sub(host_bytes),
                    min_pool_bytes: min_pool,
                };
                return Ok(RunDefaults { ctx, slots, tiers });
            }
        }
        ctx /= 2;
    }
    let floor_kv = Bytes(
        (FLOOR_CTX as u64)
            .saturating_mul(slots)
            .saturating_mul(kv_per_token),
    );
    let need = fixed.saturating_add(min_pool).saturating_add(floor_kv);
    Err(format!(
        "no context from {max_ctx} down to {FLOOR_CTX} fits: the device leaves {} free and the \
         run needs {} at {FLOOR_CTX} tokens ({} dense + {} scratch + {} reserve + {} expert pool \
         + {} KV)",
        dev.device_free, need, dense, scratch, policy.reserve, min_pool, floor_kv
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Qwen4-35B-A3B UD-Q4_K_M-class split sized for a small card: 1 GiB dense, 20 GiB bank.
    fn moe_model() -> ModelBytes {
        ModelBytes {
            dense: Bytes::gib(1),
            experts_per_layer: vec![[262_144, 131_072, 131_072]; 32],
            expert_count: 1280,
            used_experts: 8,
            host_only: Bytes::ZERO,
        }
    }

    /// A Bonsai-27B Q2_0-class split: 1 GiB dense and a 2 GiB bank a 6 GiB card holds whole.
    fn small_bank_model() -> ModelBytes {
        ModelBytes {
            dense: Bytes::gib(1),
            experts_per_layer: vec![[524_288, 262_144, 262_144]; 8],
            expert_count: 256,
            used_experts: 4,
            host_only: Bytes::ZERO,
        }
    }

    /// A discrete card of `card` GiB free with `host` GiB of host RAM beside it.
    fn room(card: u64, host: u64) -> DeviceRoom {
        DeviceRoom {
            device_free: Bytes::gib(card),
            unified: false,
            host_free: Bytes::gib(host),
            wire_room: Bytes::gib(1024),
        }
    }

    /// The plan for the 35B-class bank: `kv` bytes of KV per token, `scratch` bytes, a context up
    /// to `max_ctx`, on the room above.
    fn plan_moe(
        kv: u64,
        scratch: Bytes,
        max_ctx: usize,
        card: u64,
        host: u64,
    ) -> Result<RunDefaults, String> {
        plan_run_defaults(
            moe_model(),
            kv,
            scratch,
            max_ctx,
            room(card, host),
            ExpertPolicy::for_system(Bytes::gib(host)),
        )
    }

    /// The 35B-class bank on a 6 GiB card with 32 GiB of host RAM: partial pool, context 8192.
    #[test]
    fn defaults_partial_pool_and_a_long_context() {
        let plan = plan_moe(32_768, Bytes::mib(256), 10_240, 6, 32).unwrap();
        assert_eq!(plan.ctx, 8192);
        assert_eq!(plan.slots, 1);
        assert!(!plan.tiers.resident_all);
        assert_eq!(plan.tiers.device_bytes, Bytes::mib(512));
    }

    /// The same bank with 16 GiB of host RAM: the experts still run, spilling a disk tier.
    #[test]
    fn defaults_the_disk_tier_when_the_host_is_small() {
        let plan = plan_moe(32_768, Bytes::mib(256), 10_240, 6, 16).unwrap();
        assert!(!plan.tiers.resident_all);
        assert_eq!(plan.tiers.host_bytes, Bytes::gib(16));
        assert_eq!(
            plan.tiers.disk_bytes,
            Bytes::gib(1).saturating_add(Bytes::mib(512))
        );
    }

    /// The 27B-class ternary bank on a 6 GiB card: it fits whole on the device — resident, no
    /// refusal.
    #[test]
    fn defaults_a_small_bank_fits_the_whole_card() {
        let plan = plan_run_defaults(
            small_bank_model(),
            32_768,
            Bytes::mib(256),
            8192,
            room(6, 16),
            ExpertPolicy::for_system(Bytes::gib(16)),
        )
        .unwrap();
        assert_eq!(plan.ctx, 8192);
        assert!(plan.tiers.resident_all);
        assert_eq!(plan.tiers.device_bytes, Bytes::gib(2));
    }

    /// A 35B-class bank on a 24 GiB card: the plan lands on the model's maximum context and the
    /// scheduler's default slots — the explicit config of a roomy card.
    #[test]
    fn defaults_a_big_device_keeps_the_model_context() {
        let plan = plan_moe(32_768, Bytes::mib(512), 32_768, 24, 32).unwrap();
        assert_eq!(plan.ctx, 32_768);
        assert_eq!(plan.slots, 2);
        assert!(!plan.tiers.resident_all);
        assert_eq!(
            plan.tiers.device_bytes,
            Bytes::gib(16).saturating_add(Bytes::mib(512))
        );
    }

    /// A 512 GiB unified machine: every expert stays resident at the model's maximum context.
    #[test]
    fn defaults_unified_memory_resident_at_the_model_maximum() {
        let plan = plan_run_defaults(
            moe_model(),
            32_768,
            Bytes::mib(512),
            32_768,
            DeviceRoom {
                device_free: Bytes::gib(512),
                unified: true,
                host_free: Bytes::gib(32),
                wire_room: Bytes::gib(400),
            },
            ExpertPolicy::for_system(Bytes::gib(512)),
        )
        .unwrap();
        assert_eq!(plan.ctx, 32_768);
        assert_eq!(plan.slots, 2);
        assert!(plan.tiers.resident_all);
        assert_eq!(plan.tiers.device_bytes, Bytes::gib(20));
    }

    /// A 2 GiB card: even the floor context does not fit, and the refusal names the bytes.
    #[test]
    fn defaults_a_tiny_device_refuses_and_names_the_bytes() {
        let refusal = plan_moe(32_768, Bytes::mib(256), 32_768, 2, 16)
            .err()
            .unwrap_or_default();
        assert!(refusal.contains("2.00 GiB"), "{refusal}");
        assert!(refusal.contains("3.62 GiB"), "{refusal}");
    }

    /// A 6 GiB card with a long context: the KV the device cannot hold sits in host RAM beside
    /// the offloaded bank, and the device pool keeps the minimum.
    #[test]
    fn defaults_kv_spills_to_the_host_beside_the_offloaded_bank() {
        let plan = plan_moe(262_144, Bytes::mib(256), 16_384, 6, 16).unwrap();
        assert_eq!(plan.ctx, 16_384);
        assert!(!plan.tiers.resident_all);
        assert_eq!(plan.tiers.device_bytes, Bytes::mib(256));
        assert_eq!(
            plan.tiers.host_bytes,
            Bytes::gib(14).saturating_add(Bytes::mib(512))
        );
        assert_eq!(
            plan.tiers.disk_bytes,
            Bytes::gib(5).saturating_add(Bytes::mib(256))
        );
    }
}
