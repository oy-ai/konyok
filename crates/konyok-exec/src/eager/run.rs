// SPDX-License-Identifier: Apache-2.0

//! Task E05 (S): run a tiling.

use crate::eager::cx::{Loader, eager, parts};
use crate::eager::liveness::Liveness;
use crate::eager::vals::Dyn;
use crate::taps::tap_name;
use burn::tensor::Tensor;
use konyok_core::Result;
use konyok_ir::kernel::{Backend, LoadCx, Numerics, Prep, Ran, RunCx, SelectCx};
use konyok_ir::{CallClass, Graph, Kernel, KernelRegistry, NodeId};
use konyok_plan::Step;
use konyok_plan::cache::Plans;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// `m` locked, a poisoned lock included.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The registered kernels of the eager backend.
pub(crate) fn kernels() -> Vec<&'static dyn Kernel> {
    KernelRegistry::all()
        .into_iter()
        .filter(|k| k.decl().backend == Backend::Burn && k.decl().numerics == Numerics::Exact)
        .collect()
}

/// What tiles and runs the graph of a loaded model or encoder.
pub(crate) struct Tiler<'a> {
    pub graph: &'a Graph,
    pub plans: &'a Mutex<Plans>,
    /// Prepared state per (kernel id, match root).
    pub preps: &'a Mutex<BTreeMap<(&'static str, NodeId), Arc<Prep>>>,
    pub loader: &'a Mutex<Loader>,
}

impl Tiler<'_> {
    /// The tiling of a call class.
    pub fn tiling(&self, class: CallClass) -> Result<Vec<Step>> {
        let select = SelectCx {
            g: self.graph,
            class,
            numerics: Numerics::Exact,
            backend: Backend::Burn,
            caps: None,
        };
        Ok(lock(self.plans).get_or_build(self.graph, &select)?.to_vec())
    }

    /// The prepared state of each step, preparing (loading weights) what is missing.
    pub fn prepared(&self, steps: &[Step]) -> Result<Vec<Arc<Prep>>> {
        let mut preps = lock(self.preps);
        steps
            .iter()
            .map(|s| {
                let key = (s.kernel.id(), s.m.root);
                if let Some(p) = preps.get(&key) {
                    return Ok(p.clone());
                }
                let mut loader = lock(self.loader);
                let p = Arc::new(s.kernel.prepare(
                    &s.m,
                    &mut LoadCx {
                        g: self.graph,
                        x: &mut *loader,
                    },
                )?);
                preps.insert(key, p.clone());
                Ok(p)
            })
            .collect()
    }

    /// [`run`] of `steps`, a tiling of `class`, until every node ran. A kernel that declines is
    /// told to `declined` (with the steps it was one of) and excluded for the class; the nodes not
    /// in `ran` are then tiled again. `live` frees each value after its last reader.
    pub fn run(
        &self,
        class: CallClass,
        mut steps: Vec<Step>,
        mut ran: BTreeSet<NodeId>,
        live: &mut Liveness,
        context: &mut RunCx<'_, '_>,
        declined: impl Fn(&[Step], &'static str),
    ) -> Result<()> {
        let before: Vec<NodeId> = ran.iter().copied().collect();
        live.settle(self.graph, &before, eager(context.x)?)?;
        loop {
            let preps = self.prepared(&steps)?;
            let refs: Vec<&Prep> = preps.iter().map(|p| &**p).collect();
            let Some(i) = run(&steps, &refs, live, context)? else {
                return Ok(());
            };
            ran.extend(
                steps[..i]
                    .iter()
                    .flat_map(|s| s.m.nodes.iter().map(|n| n.id)),
            );
            let id = steps[i].kernel.id();
            declined(&steps, id);
            lock(self.plans).exclude(class, id);
            steps = self.tiling(class)?;
            steps.retain(|s| !s.m.nodes.iter().any(|n| ran.contains(&n.id)));
        }
    }
}

/// E05. Run `steps` in order (`preps[i]` belongs to `steps[i]`), then tap (crate::taps) every
/// value a step wrote that has a tap name, when `context.tap` is set. The table taps are emitted in
/// today's tap order ([`crate::f::residual::tap_order`], F15: the plugins' `Layer::forward` order,
/// e.g. `ffn_up` before `ffn_gate`, which the data flow leaves unordered), once the steps have
/// run (or before returning on a decline). Returns `Ok(None)` when every step ran, or
/// `Ok(Some(i))` when `steps[i]` answered `Ran::Declined` (no side effect happened in it): the
/// caller ([`Tiler::run`]) excludes that kernel for the call class (`Plans::exclude`), tiles again
/// and calls `run` with the steps of the new tiling whose nodes have not run yet.
///
/// After a step (and the taps of what it wrote) `live` frees the values nothing reads any more.
///
/// A step taps by itself (then it gets no table taps) or by the table: only the names of
/// `Graph::taps` when it lists them, and only the values the step wrote.
pub fn run(
    steps: &[Step],
    preps: &[&Prep],
    live: &mut Liveness,
    context: &mut RunCx<'_, '_>,
) -> Result<Option<usize>> {
    let order: BTreeMap<NodeId, usize> = if context.tap.is_some() {
        crate::f::residual::tap_order(context.g, steps)?
            .into_iter()
            .enumerate()
            .map(|(k, id)| (id, k))
            .collect()
    } else {
        BTreeMap::new()
    };
    let mut held: Vec<Held> = Vec::new();
    let mut declined = None;
    for (i, (s, p)) in steps.iter().zip(preps).enumerate() {
        let (ran, own) = run_step(s, p, context)?;
        if ran == Ran::Declined {
            declined = Some(i);
            break;
        }
        if context.tap.is_some() && own == 0 {
            hold_taps(s, &order, &mut held, context)?;
        }
        let nodes: Vec<NodeId> = s.m.nodes.iter().map(|matched| matched.id).collect();
        live.settle(context.g, &nodes, eager(context.x)?)?;
    }
    if !held.is_empty() {
        held.sort_by_key(|h| h.0);
        let mut pt = parts(context)?;
        for (_, name, layer, t) in held {
            pt.tap(name, layer, &t)?;
        }
    }
    Ok(declined)
}

/// The tap of a value: its rank in the tap order, name, layer and rows.
type Held = (usize, &'static str, Option<u32>, Tensor<2>);

/// Add the table taps of `step` to `held`: the values it wrote that have a tap name.
fn hold_taps(
    step: &Step,
    order: &BTreeMap<NodeId, usize>,
    held: &mut Vec<Held>,
    context: &mut RunCx<'_, '_>,
) -> Result<()> {
    let state = parts(context)?;
    for matched in &step.m.nodes {
        let writer = &state.g.nodes[matched.id as usize];
        let (Some(name), Some(&out)) = (tap_name(&writer.name), writer.outs.first()) else {
            continue;
        };
        let listed = state.g.taps.as_ref();
        if listed.is_some_and(|names| !names.iter().any(|listed| listed == name)) {
            continue;
        }
        let Some(value) = state.vals.get(out as usize).and_then(Option::as_ref) else {
            continue;
        };
        let rows = match value {
            Dyn::Ids(_) | Dyn::Idx(_) => continue,
            Dyn::Sel(picks) => picks.w.clone(),
            value => value.a2()?,
        };
        let rank = order.get(&matched.id).copied().unwrap_or(usize::MAX);
        held.push((rank, name, writer.layer, rows));
    }
    Ok(())
}

/// LA-TAPS: run step `s` and return what it answered with the number of values it tapped itself
/// (the kernel's own `cx.tap` calls, e.g. a lift's moved `tap` lines). The kernel runs on a
/// sub-context whose tap counts every call and forwards only the names of `Graph::taps` (the MDF's
/// canonical list) when that is `Some`; [`run`] pushes no table taps for a step that tapped itself.
fn run_step(s: &Step, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<(Ran, usize)> {
    let keep = cx.g.taps.as_deref();
    let Some(inner) = cx.tap.as_deref_mut() else {
        return Ok((s.kernel.run(&s.m, p, cx)?, 0));
    };
    let mut ct = Counting { inner, keep, n: 0 };
    let mut sub = RunCx {
        g: cx.g,
        seqs: cx.seqs,
        caches: &mut *cx.caches,
        tap: Some(&mut ct),
        x: &mut *cx.x,
    };
    let ran = s.kernel.run(&s.m, p, &mut sub)?;
    Ok((ran, ct.n))
}

/// The tap a step runs with: counts the step's own taps, forwards those `keep` names.
struct Counting<'t> {
    inner: &'t mut dyn konyok_graph::ActivationTap,
    keep: Option<&'t [String]>,
    n: usize,
}

impl konyok_graph::ActivationTap for Counting<'_> {
    fn tap(&mut self, name: &str, layer: Option<usize>, t: &Tensor<2>) -> Result<()> {
        self.n += 1;
        if self.keep.is_some_and(|k| !k.iter().any(|x| x == name)) {
            return Ok(());
        }
        self.inner.tap(name, layer, t)
    }
    fn intermediates(&self) -> bool {
        self.inner.intermediates()
    }
    fn hidden_only(&self) -> bool {
        self.inner.hidden_only()
    }
}
