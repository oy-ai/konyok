// SPDX-License-Identifier: Apache-2.0

//! Decode steps replayed from a recording (CUDA graphs) ← `plugins/konyok-model-qwen35/src/graph.rs`
//! at `4c1df10`, generic over [`GraphModel`]. Task R01 (S): this file ← `graph.rs:1–133` (module
//! docs, knobs, `Recorded`, `Runner`, `release`); R02 (S): `step.rs` ← `180–383`; R03 (S):
//! `commit.rs` ← `134–179` (`forward`) and `384–391` (`commit`). The runner lives in
//! `GraphModel` (E06 adds the field when R01 lands).

mod commit;
mod step;

pub use commit::forward;

use crate::model::GraphModel;
use burn::tensor::Tensor;
use konyok_ops::graph as hg;

/// Eager persistent steps with one key before `graph_prepare` (`KONYOK_GRAPH_WARMUP`, default 2).
pub(crate) fn warmup() -> usize {
    konyok_ops::knobs::run::get().graph_warmup
}

/// Eager steps between `graph_prepare` and the recording (`KONYOK_GRAPH_PREP_STEPS`, default 2): the
/// pools keep the most pages any of them took (nothing is released while prepared), and which
/// pages a run takes varies a little with when the host thread drops its handles.
pub(crate) fn prep_steps() -> usize {
    konyok_ops::knobs::run::get().graph_prep_steps.max(1)
}

static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether the graph-model executor replays decode steps on `device`: [`policy`] of
/// `exec.graph_replay` and `exec.cube_replay` (`KONYOK_CUBE_REPLAY`), unless [`set_on`] overrides
/// it.
pub fn on(device: &burn::tensor::Device) -> bool {
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let exec = konyok_config::section::<konyok_config::fixed::Exec>();
            policy(
                &exec.graph_replay,
                &exec.cube_replay,
                hg::is_cuda(device),
                hg::is_wgpu(device),
            )
        }
    }
}

/// The replay policy on a device (`cuda`, `wgpu`: its runtime): `cube` = `exec.cube_replay` `off`
/// replays nowhere; on a wgpu device (the vendored software graph) only `cube` = `on` replays
/// (`auto` keeps wgpu eager until VKM-REPLAY measures it); elsewhere `graph` =
/// `exec.graph_replay` decides ([`on_for`]).
pub fn policy(graph: &str, cube: &str, cuda: bool, wgpu: bool) -> bool {
    match cube {
        "off" => false,
        _ if wgpu => cube == "on",
        _ => on_for(graph, cuda),
    }
}

/// The policy of `exec.graph_replay` = `knob` on a device (`cuda`: a CUDA device).
pub fn on_for(knob: &str, cuda: bool) -> bool {
    match knob {
        "off" => false,
        "all" => true,
        _ => cuda,
    }
}

/// Override [`on`] for the process (`None`: back to the knob). Tests.
pub fn set_on(v: Option<bool>) {
    ON.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// R03-pos: the archs (MDF ids, `ModelInfo::arch`) whose decode replay is verified on CUDA: the
/// replayed steps equal the eager ones bit for bit over 40 decode steps of the tiny checkpoint
/// (`tests/replay_arch_cuda.rs`; qwen35 also on the real bonsai, R03) and the graph model's
/// steps equal the plugin's within rounding (3090, 2026-12-11: toyllama, gemma4 bit-equal, dory
/// <= 4.1e-6, qwen35moe <= 9.5e-7 — the last two after FIX-q35moe-q8-swiglu and
/// FIX-moe-glu-msl-on-cuda; gemma4 replays its Q8_0 experts' steps, while F32 experts run on the
/// host and keep their steps eager). Every other arch decodes eagerly (one info line per model):
/// a recording bakes in every launch argument, so an arch joins only with that evidence. The list
/// is the fourth column of `arch/served.list` (`build.rs` reads it into `REPLAY_VERIFIED`).
pub const VERIFIED: &[&str] = crate::arch_default::REPLAY_VERIFIED;

static ANY_ARCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Replay every arch, verified or not, for the process (`false`: back to [`VERIFIED`]). Tests:
/// the parity evidence for an arch not yet on the list.
pub fn allow_any_arch(on: bool) {
    ANY_ARCH.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether decode steps of `arch` may be replayed ([`VERIFIED`], or [`allow_any_arch`]).
pub fn allowed(arch: &str) -> bool {
    ANY_ARCH.load(std::sync::atomic::Ordering::Relaxed) || VERIFIED.contains(&arch)
}

pub(crate) fn trace() -> bool {
    konyok_config::section::<konyok_config::fixed::Exec>().graph_trace
}

/// The identities (buffers, geometry) a recording bakes in.
pub(crate) type Key = Vec<(usize, u64)>;

/// A recorded step and what it wrote.
#[derive(Debug)]
pub(crate) struct Recorded {
    pub(crate) graph: hg::Graph,
    pub(crate) logits: Tensor<2>,
    pub(crate) key: Key,
}

/// R01. `graph.rs::Runner`: the runner's state (one per model).
#[derive(Debug, Default)]
pub struct Runner {
    pub(crate) off: bool,
    /// `[1, n_embd]` input row (fixed; written per step)
    pub(crate) input: Option<Tensor<2>>,
    /// recurrent state buffers this runner made (keys): a sequence whose state is all in these
    /// is ours
    pub(crate) owned: Vec<(usize, u64)>,
    /// the KV part of the last step's key (the sequence the owned buffers belong to)
    pub(crate) kv_key: Key,
    /// key of the last persistent step and how many eager ones ran with it
    pub(crate) key: Key,
    pub(crate) warm: usize,
    /// `graph_prepare` ran (it holds until the next capture ends)
    pub(crate) prepared: bool,
    /// eager steps of this key since `graph_prepare`
    pub(crate) since_prep: usize,
    pub(crate) rec: Option<Recorded>,
    pub(crate) replays: u64,
    /// R03-mt3: refused captures in a row (a capture that seals resets it)
    pub(crate) fails: u32,
    /// R03-why: refused captures (and runner errors) of this model by reason
    /// (`konyok_ops::graph::refusal_reason`), for `/metrics` (`GraphModel::mem_status`)
    pub(crate) refused: std::collections::BTreeMap<&'static str, u64>,
    /// R03-pos: the "not on the verified list" line was printed for this model
    pub(crate) unlisted_noted: bool,
}

/// R03-why: this model's refused captures by reason (`/metrics`
/// `konyok_graph_capture_refused_total{model,reason}`).
pub fn refused(m: &GraphModel) -> Vec<(&'static str, u64)> {
    let r = m
        .replay
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    r.refused.iter().map(|(k, v)| (*k, *v)).collect()
}

/// R01. `graph.rs::release`: drop the recording and a pending `graph_prepare` (before a forward
/// the runner does not drive: a recording guards the memory pages its launches touched, so a
/// prefill beside it could not reuse them; a prepared stream keeps every page it reserves).
/// Cheap when there is neither.
pub fn release(m: &GraphModel) {
    let mut r = m
        .replay
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if r.rec.is_none() && !r.prepared {
        return;
    }
    if trace() {
        eprintln!("konyok graph: released after {} replays", r.replays);
    }
    r.rec = None;
    if r.prepared {
        let _ = hg::stop(&m.device);
        r.prepared = false;
    }
    r.key.clear();
    r.warm = 0;
    r.since_prep = 0;
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_verified_archs_replay() {
        for arch in super::VERIFIED {
            assert!(super::allowed(arch), "{arch} is verified");
        }
        assert!(!super::allowed("arch_not_listed"));
        super::allow_any_arch(true);
        assert!(super::allowed("arch_not_listed"));
        super::allow_any_arch(false);
        assert!(!super::allowed("arch_not_listed"));
    }

    #[test]
    fn replay_defaults_on_for_cuda_only() {
        let d = konyok_config::fixed::Exec::default().graph_replay;
        assert_eq!(d, "on");
        assert!(super::on_for(&d, true), "CUDA replays by default");
        assert!(
            !super::on_for(&d, false),
            "other devices do not replay by default"
        );
        assert!(!super::on_for("off", true));
        assert!(super::on_for("all", false));
    }

    #[test]
    fn cube_replay_auto_keeps_wgpu_eager() {
        let d = konyok_config::fixed::Exec::default();
        assert_eq!(d.cube_replay, "auto");
        assert!(super::policy(&d.graph_replay, &d.cube_replay, true, false));
        assert!(!super::policy(&d.graph_replay, &d.cube_replay, false, true));
        assert!(super::policy(&d.graph_replay, "on", false, true));
        assert!(super::policy(&d.graph_replay, "on", true, false));
        assert!(!super::policy(&d.graph_replay, "off", true, false));
        assert!(!super::policy("all", "off", false, true));
        assert!(!super::policy("all", "auto", false, true));
        assert!(!super::policy("off", "on", true, false));
    }
}
