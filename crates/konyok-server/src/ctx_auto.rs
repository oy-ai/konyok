// SPDX-License-Identifier: Apache-2.0

//! The context a model runs at when its options leave it unset or mark it `auto`: the engine's
//! plan for the model's bytes on the machine's room, an explicit number always winning.

use konyok_core::Bytes;
use konyok_memguard::{DeviceRoom, ExpertPolicy, ModelBytes, plan_run_defaults};

/// The context length a model runs at.
///
/// An explicit `n_ctx` above zero — from the model's load options or a scheduler override — wins;
/// `None`, or zero, reads as unset and plans the run: the largest power of two at or below
/// `max_ctx` whose KV state fits the model's bytes on the device and host room, from
/// [`plan_run_defaults`], which refuses a plan that fits nowhere with its byte numbers.
pub fn resolve_ctx(
    explicit: Option<usize>,
    model: ModelBytes,
    kv_per_token: u64,
    scratch: Bytes,
    max_ctx: usize,
    dev: DeviceRoom,
    policy: ExpertPolicy,
) -> Result<usize, String> {
    match explicit {
        Some(ctx) if ctx > 0 => return Ok(ctx),
        _ => {}
    }
    Ok(plan_run_defaults(model, kv_per_token, scratch, max_ctx, dev, policy)?.ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small-card split of a 35B-class mixture: 1 GiB dense, a 20 GiB bank, top-8.
    fn card() -> (ModelBytes, DeviceRoom, ExpertPolicy) {
        (
            ModelBytes {
                dense: Bytes::gib(1),
                experts_per_layer: vec![[262_144, 131_072, 131_072]; 32],
                expert_count: 1280,
                used_experts: 8,
                host_only: Bytes::ZERO,
            },
            DeviceRoom {
                device_free: Bytes::gib(6),
                unified: false,
                host_free: Bytes::gib(32),
                wire_room: Bytes::gib(1024),
            },
            ExpertPolicy::for_system(Bytes::gib(32)),
        )
    }

    /// The context the small card plans, with `explicit` as the options carry it.
    fn planned(explicit: Option<usize>, max_ctx: usize) -> usize {
        let (model, dev, policy) = card();
        resolve_ctx(
            explicit,
            model,
            32_768,
            Bytes::mib(256),
            max_ctx,
            dev,
            policy,
        )
        .unwrap()
    }

    /// Unset options (or zero) run the planned context: 8192 on a 6 GiB card with 32 GiB of RAM.
    #[test]
    fn turns_on_ctx_auto_when_the_options_leave_it_unset() {
        assert_eq!(planned(None, 10_240), 8192);
        assert_eq!(planned(Some(0), 10_240), 8192);
    }

    /// An explicit context wins over the plan: 16384 where the card would plan 32768.
    #[test]
    fn an_explicit_context_still_wins_over_the_plan() {
        assert_eq!(planned(Some(16_384), 32_768), 16_384);
    }
}
