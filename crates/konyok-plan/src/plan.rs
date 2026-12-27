// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O): a plan, one call class compiled for the plan executor. Task W2-08 (S) owns the
//! body of [`build`].

use crate::Step;
use crate::arena::{self, Arena};
use crate::mem;
use konyok_core::Result;
use konyok_ir::kernel::{LoadCx, Prep};
use konyok_ir::{CallClass, Graph, SeqBucket, TBucket, ValId};
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

/// What the prepared kernels of a plan ask for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Decls {
    /// Per hinted value part: value, part, hint (the `Act` field name), bytes per row.
    pub hints: Vec<(ValId, u8, &'static str, u64)>,
    /// The value parts written for fewer rows than a call may have: value, part, rows at most.
    pub most_rows: Vec<(ValId, u8, u64)>,
    /// Scratch buffers: name, bytes.
    pub scratch: Vec<(&'static str, u64)>,
    /// Per state part: state, part, bytes per context token, fixed bytes.
    pub state: Vec<(u32, u8, u64, u64)>,
}

impl Decls {
    /// The rows part `part` of value `value` needs room for in calls of at most `call_rows` rows.
    pub fn rows_of(&self, value: ValId, part: u8, call_rows: usize) -> u64 {
        let limits = self.most_rows.iter();
        limits
            .filter(|limit| (limit.0, limit.1) == (value, part))
            .map(|limit| limit.2)
            .max()
            .unwrap_or(u64::MAX)
            .min(u64::try_from(call_rows).unwrap_or(u64::MAX))
    }
}

/// Device bytes of a plan (`mem::totals`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bytes {
    /// Weights used in place (no-copy).
    pub mapped: u64,
    /// Weights copied to the device.
    pub copied: u64,
    pub arena: u64,
    pub scratch: u64,
    /// States at `max_ctx`.
    pub state: u64,
}

/// An in-place write: value part `.0` lives in the slot of value part `.1` (the kernel that
/// produces `.0` reads `.1` and writes its result over it).
pub type Tie = ((ValId, u8), (ValId, u8));

/// One call class, tiled, prepared and laid out.
#[derive(Debug)]
pub struct Plan {
    pub class: CallClass,
    pub steps: Vec<Step>,
    /// `preps[i]` belongs to `steps[i]`.
    pub preps: Vec<Prep>,
    pub arena: Arena,
    pub decl: Decls,
    pub bytes: Bytes,
}

/// W2-08. Prepare each step, collect the [`Decls`], lay out the arena (`arena::live`,
/// `arena::colour`) and count the bytes (`mem::totals`). A failing `prepare` fails the build.
/// A kernel declares by returning a [`Decls`] as its `Prep` payload; any other payload declares
/// nothing. The class is the row bucket of `max_t` (the signature carries no other). Weights are not known here, so `mapped` and `copied` stay 0.
pub fn build(
    g: &Graph,
    steps: Vec<Step>,
    ld: &mut LoadCx<'_>,
    max_t: usize,
    max_ctx: usize,
) -> Result<Plan> {
    let mut preps = Vec::with_capacity(steps.len());
    let mut decl = Decls::default();
    for s in &steps {
        let p = s.kernel.prepare(&s.m, ld)?;
        if let Some(d) = p.0.downcast_ref::<Decls>() {
            decl.hints.extend_from_slice(&d.hints);
            decl.most_rows.extend_from_slice(&d.most_rows);
            decl.scratch.extend_from_slice(&d.scratch);
            decl.state.extend_from_slice(&d.state);
        }
        preps.push(p);
    }
    let a = layout(g, &steps, &decl, max_t, &[]);
    let bytes = mem::totals(&decl, &a, &[], max_ctx);
    Ok(Plan {
        class: CallClass {
            t: match max_t {
                0..=1 => TBucket::One,
                2..=8 => TBucket::Few,
                _ => TBucket::Many,
            },
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        },
        steps,
        preps,
        arena: a,
        decl,
        bytes,
    })
}

/// The arena of `steps` over `decl.hints` (`arena::live`, `arena::colour_tied`): one entry per
/// hinted (value, part) in value order, the hint name as the sharing key, `bytes per row ×
/// rows` bytes ([`Decls::rows_of`]); `ties` put an in-place output in its input's slot (a tie whose parts are not
/// both hinted is ignored).
pub fn layout(g: &Graph, steps: &[Step], decl: &Decls, max_t: usize, ties: &[Tie]) -> Arena {
    let mut ent: BTreeMap<(ValId, u8), (u64, u64)> = BTreeMap::new();
    for &(v, part, name, row) in &decl.hints {
        let mut h = DefaultHasher::new();
        name.hash(&mut h);
        let e = ent.entry((v, part)).or_insert((h.finish(), 0));
        e.1 = e.1.max(row.saturating_mul(decl.rows_of(v, part, max_t)));
    }
    let lv = arena::live(g, steps);
    let live: Vec<_> = ent
        .keys()
        .map(|&(v, _)| lv.get(v as usize).copied().unwrap_or_default())
        .collect();
    let key: Vec<_> = ent.values().map(|e| e.0).collect();
    let bytes: Vec<_> = ent.values().map(|e| e.1).collect();
    let pos = |k: (ValId, u8)| ent.keys().position(|&e| e == k);
    let mut tie = vec![None; ent.len()];
    for &(out, inp) in ties {
        if let (Some(i), Some(j)) = (pos(out), pos(inp)) {
            tie[i] = Some(j);
        }
    }
    let c = arena::colour_tied(&key, &bytes, &live, &tie);
    let mut a = Arena {
        slot: vec![[u32::MAX; 2]; g.vals.len()],
        bytes: c.bytes,
    };
    for (&(v, part), c) in ent.keys().zip(&c.slot) {
        if let Some(s) = a
            .slot
            .get_mut(v as usize)
            .and_then(|s| s.get_mut(usize::from(part)))
        {
            *s = c[0];
        }
    }
    a
}
