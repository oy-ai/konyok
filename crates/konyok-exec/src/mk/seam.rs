// SPDX-License-Identifier: Apache-2.0

//! What every seam (W3 `S-*`, T-S) shares: [`PK`], a plan kernel as plain functions (`guard`,
//! `prepare`, `emit`) registered in [`konyok_ir::KernelRegistry`]; the pattern builders; the
//! [`PlanLoad`] of a load context; match lookups; [`run_frags`], the fragment loop that honours
//! [`Encoder::only`]. Written by the first seams (SHYV: S-hy-0..4, V10b); later seams reuse it.

use crate::plan::{Frag, PlanLoad};
use konyok_core::{Error, Plugin, Result};
use konyok_ir::kernel::{Backend, Encoder, LoadCx, Numerics, Prep, Ran, RunCx};
use konyok_ir::pat::{Match, Pat};
use konyok_ir::ty::{Graph, NodeId, ValId};
use konyok_ir::{Kernel, KernelDecl, SelectCx};
use konyok_mdf::resolved::{AttrVal, Val};

/// A plan kernel (Metal, documented order) as functions.
pub(crate) struct PK {
    pub id: &'static str,
    pub decl: &'static KernelDecl,
    pub guard: fn(&Match, &SelectCx<'_>) -> bool,
    pub prepare: fn(&Match, &Graph, &mut PlanLoad) -> Result<Prep>,
    pub emit: fn(&Match, &Prep, &mut dyn Encoder) -> Result<()>,
}

/// The declaration of a plan kernel: Metal, exact, any format, not lifted.
pub(crate) const fn decl(pat: &'static Pat, rank: i32) -> KernelDecl {
    KernelDecl {
        pat,
        backend: Backend::Metal,
        formats: &[],
        numerics: Numerics::Exact,
        rank,
        lifted: false,
    }
}

impl std::fmt::Debug for PK {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PK({})", self.id)
    }
}

impl Plugin for PK {
    fn id(&self) -> &'static str {
        self.id
    }
}

impl Kernel for PK {
    fn decl(&self) -> &'static KernelDecl {
        self.decl
    }
    fn guard(&self, m: &Match, cx: &SelectCx<'_>) -> bool {
        (self.guard)(m, cx)
    }
    /// The hy family reads one sequence's position and state, and keeps its activations in shared
    /// scratch.
    fn many_seqs(&self) -> bool {
        false
    }
    fn prepare(&self, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
        let g = ld.g;
        let pl = ld
            .x
            .downcast_mut::<PlanLoad>()
            .ok_or_else(|| Error::Internal(format!("{}: outside the plan executor", self.id)))?;
        (self.prepare)(m, g, pl)
    }
    fn run(&self, _m: &Match, _p: &Prep, _cx: &mut RunCx<'_, '_>) -> Result<Ran> {
        Err(Error::Unsupported(format!(
            "{}: plan kernel (Metal only)",
            self.id
        )))
    }
    fn emit(&self, m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
        (self.emit)(m, p, e)
    }
}

/// A node of a pattern (not exported).
pub(crate) const fn op(brick: &'static str, args: &'static [Pat], bind: &'static str) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export: false,
    }
}

/// A node whose outputs other kernels read.
pub(crate) const fn opx(brick: &'static str, args: &'static [Pat], bind: &'static str) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export: true,
    }
}

/// The node bound as `bind`.
pub(crate) fn node(m: &Match, bind: &str) -> Result<NodeId> {
    m.nodes
        .iter()
        .find(|n| n.bind == bind)
        .map(|n| n.id)
        .ok_or_else(|| Error::Internal(format!("match at {}: no node {bind:?}", m.root)))
}

/// The node bound as `bind`, if the match has it (`Opt`).
pub(crate) fn node_opt(m: &Match, bind: &str) -> Option<NodeId> {
    m.nodes.iter().find(|n| n.bind == bind).map(|n| n.id)
}

/// The value bound as `name` (`Any`).
pub(crate) fn val(m: &Match, name: &str) -> Option<ValId> {
    m.vals.iter().find(|v| v.0 == name).map(|v| v.1)
}

/// The writer of `v`.
pub(crate) fn src(g: &Graph, v: ValId) -> Option<NodeId> {
    g.vals.get(v as usize).and_then(|x| x.src)
}

/// The op of the writer of `v`.
pub(crate) fn src_op(g: &Graph, v: ValId) -> Option<&'static str> {
    src(g, v)
        .and_then(|n| g.nodes.get(n as usize))
        .map(|n| n.op)
}

/// The first output of node `n`.
pub(crate) fn out(g: &Graph, n: NodeId) -> Option<ValId> {
    g.nodes.get(n as usize)?.outs.first().copied()
}

/// The nodes reading `v`, ascending.
pub(crate) fn readers(g: &Graph, v: ValId) -> Vec<NodeId> {
    (0..g.nodes.len() as NodeId)
        .filter(|&n| g.nodes[n as usize].ins.contains(&v))
        .collect()
}

/// Attribute `name` of node `n` as text (`Lit`).
pub(crate) fn lit<'g>(g: &'g Graph, n: NodeId, name: &str) -> Option<&'g str> {
    match g.nodes.get(n as usize)?.attrs.get(name)? {
        AttrVal::Lit(s) => Some(s),
        AttrVal::Val(Val::Str(s)) => Some(s),
        _ => None,
    }
}

/// The layer of node `n`.
pub(crate) fn layer(g: &Graph, n: NodeId) -> Option<u32> {
    g.nodes.get(n as usize)?.layer
}

/// Hparam `name` as an unsigned size.
pub(crate) fn hp_us(ld: &PlanLoad, name: &str) -> Result<usize> {
    ld.hp(name)
        .and_then(Val::as_i64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| Error::Format(format!("hparam {name}: no unsigned value")))
}

/// Hparam `name` as an unsigned size, 0 when absent.
pub(crate) fn hp_us0(ld: &PlanLoad, name: &str) -> usize {
    hp_us(ld, name).unwrap_or(0)
}

/// Hparam `name` as f32.
pub(crate) fn hp_f(ld: &PlanLoad, name: &str) -> Result<f32> {
    ld.hp(name)
        .and_then(Val::as_f64)
        .map(|v| v as f32)
        .ok_or_else(|| Error::Format(format!("hparam {name}: no number")))
}

/// Hparam `name` as a bool (false when absent).
pub(crate) fn hp_b(ld: &PlanLoad, name: &str) -> bool {
    ld.hp(name).and_then(Val::as_bool).unwrap_or(false)
}

/// The prepared context of kernel `id`.
pub(crate) fn cx_of<'p, C: 'static>(id: &str, p: &'p Prep) -> Result<&'p C> {
    p.0.downcast_ref::<C>()
        .ok_or_else(|| Error::Internal(format!("{id}: prep of another kernel")))
}

/// The fragments of a kernel in order, or only the one [`Encoder::only`] names (none when it
/// names a fragment of another kernel: the prologue still ran).
pub(crate) fn run_frags<C, E>(
    frags: &[Frag<C, E>],
    c: &mut C,
    e: &mut E,
    only: Option<&str>,
) -> Result<()> {
    for f in frags {
        if only.is_none_or(|o| o == f.id) {
            (f.emit)(c, e)?;
        }
    }
    Ok(())
}
