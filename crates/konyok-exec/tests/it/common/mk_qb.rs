// SPDX-License-Identifier: Apache-2.0

//! The helpers of the q seams S-q-6..10 ( §3.6 T-S): one kernel's matches
//! emitted on a fixture row's header ([`emit`]), oracle (b) on the calls of some kinds only
//! ([`blocks_on`]: the fragments still stubbed elsewhere fail the other kinds), and the in-file
//! MTP head's graph of `q4-t8` ([`mtp`]). Use next to `m3` and `mk_q`.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::{m3, mk_q};
use konyok_core::Result;
use konyok_exec::plan::PlanLoad;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_ir::kernel::{Launch, LoadCx, StepCx};
use konyok_ir::{Graph, Kernel, KernelRegistry, Match};
use konyok_mdf::Resolved;
use konyok_mdf::resolved::{SourceIx, Sources};
use konyok_mdf::schema::{AttachKind, Mdf, OrdMap};
use konyok_plan::tracecmp;
use std::sync::Arc;

/// Emit match `m` of `kernel` (prepared on `ld`) for step `st` with the registers `regs` set:
/// the launches, or the error.
pub fn emit(
    g: &Graph,
    ld: &mut PlanLoad,
    kernel: &str,
    m: &Match,
    st: StepCx,
    regs: &[(&'static str, [u64; 6])],
) -> Result<Vec<Launch>> {
    let k: &'static dyn Kernel = KernelRegistry::require(kernel).unwrap();
    let p = k.prepare(m, &mut LoadCx { g, x: ld })?;
    let mut e = TraceEnc::new(st, None);
    for (key, r) in regs {
        *konyok_ir::kernel::Encoder::regs(&mut e, key) = *r;
    }
    k.emit(m, &p, &mut e)?;
    Ok(e.launches().to_vec())
}

/// A seam's call into fragments that may still be stubs: either a `not_yet` error naming one of
/// `ids` (the fragment, or a stubbed fragment it calls), or, once implemented, its launches (not
/// empty: the fragment is reached). The launches, `None` while stubbed. Panics otherwise.
pub fn stub_or_launches(r: Result<Vec<Launch>>, ids: &[&str], what: &str) -> Option<Vec<Launch>> {
    match r {
        Err(e) => {
            let s = e.to_string();
            assert!(
                s.contains("not implemented yet") && ids.iter().any(|i| s.contains(i)),
                "{what}: want a stub of {ids:?} or launches, got {s}"
            );
            None
        }
        Ok(l) => {
            assert!(
                !l.is_empty(),
                "{what}: no stub error ({ids:?}) and no launches"
            );
            Some(l)
        }
    }
}

/// The launch names.
pub fn names(l: &[Launch]) -> Vec<&str> {
    l.iter().map(|l| l.name.as_str()).collect()
}

/// Oracle (b) for `kernel` on the calls of `kinds` of `row`: every match's block (all its
/// fragments) occurs in the recorded call, blocks in node order. The number of blocks checked.
pub fn blocks_on(kernel: &str, row: &str, kinds: &[&str]) -> usize {
    let rw = m3::row(row);
    let ms = mk_q::matches(&rw, kernel);
    let mut ld = mk_q::load(&rw);
    let mut seen = 0;
    for c in rw
        .own()
        .into_iter()
        .filter(|c| kinds.contains(&c.kind.as_str()))
    {
        let rec = rw.rec(c);
        let mut from = 0;
        for st in rw.steps(c) {
            for (l, m) in &ms {
                let b = emit(&rw.g, &mut ld, kernel, m, st.clone(), &[])
                    .unwrap_or_else(|e| panic!("{row} call {} {kernel} layer {l:?}: {e}", c.i));
                if b.is_empty() {
                    continue;
                }
                let at = tracecmp::within(&b, &rec, from).unwrap_or_else(|| {
                    panic!(
                        "{row} call {} ({}): {kernel} layer {l:?}: {:?} not found from line {from}",
                        c.i,
                        c.kind,
                        names(&b)
                    )
                });
                from = at + b.len();
                seen += 1;
            }
        }
    }
    seen
}

/// The in-file MTP head of `q4-t8` (`models/qwen4exp_mtp.mdf.yaml`, attach `mtp`, src self), as
/// W2-18's `attach_one` resolves and builds it: its part and graph.
pub fn mtp() -> (m3::Row, Resolved, Graph) {
    m3::link();
    let rw = m3::row("q4-t8");
    let lim = konyok_mdf::Limits::DEFAULT;
    let parse = |id: &str| {
        konyok_mdf::yaml::parse(
            konyok_mdf::MdfRegistry::require(id).unwrap().def().yaml,
            &lim,
        )
        .unwrap()
    };
    let main = SourceIx {
        meta: konyok_loader::source::WeightSource::metadata(rw.src.as_ref()).clone(),
        ti: konyok_mdf::tensors::index(rw.src.as_ref()).unwrap(),
    };
    let (doc, _) = konyok_mdf::resolve::document(parse("qwen4exp"), &main, &[]).unwrap();
    let host: Mdf = konyok_mdf::schema::from_node(&doc).unwrap();
    let (id, a) = host
        .attach
        .0
        .iter()
        .find(|(_, a)| a.kind == AttachKind::Mtp)
        .cloned()
        .unwrap();
    let one = Mdf {
        attach: OrdMap(vec![(id, a)]),
        ..host.clone()
    };
    let srcs = Sources::main(main.meta.clone(), main.ti.clone());
    let look = |_: &str, _: &SourceIx, mdf: Option<&str>| Ok(parse(mdf.unwrap()));
    let plan = konyok_mdf::attach::resolve(&rw.r, &one, &srcs, &look, &lim)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let r = plan.part.unwrap();
    let mut g = konyok_ir::build::types(&r).unwrap();
    konyok_ir::build::weights(&mut g, &r).unwrap();
    konyok_ir::build::states(&mut g).unwrap();
    (rw, r, g)
}

/// The header-only load of the MTP head's graph, without `attach_one`'s `host` source (crate
/// private): the host's weights (the token table) do not load on it.
pub fn mtp_load(rw: &m3::Row, r: &Resolved, g: &Graph) -> PlanLoad {
    PlanLoad::header(
        Arc::new(r.clone()),
        Arc::new(g.clone()),
        rw.src.clone(),
        rw.max_t,
        rw.max_ctx,
    )
    .unwrap()
}

/// The matches of `kernel` on graph `g` (node order, guard held, a decode step's class).
pub fn matches_on(rw: &m3::Row, g: &Graph, kernel: &str) -> Vec<Match> {
    let k: &'static dyn Kernel = KernelRegistry::require(kernel).unwrap();
    let st = m3::step(1, 0, rw.max_t, rw.max_ctx);
    let cx = konyok_ir::SelectCx {
        g,
        class: st.class,
        numerics: konyok_ir::kernel::Numerics::Exact,
        backend: konyok_ir::kernel::Backend::Metal,
        caps: None,
    };
    let mut used = vec![false; g.nodes.len()];
    let mut out = Vec::new();
    for root in 0..g.nodes.len() as u32 {
        let Some(m) = konyok_ir::pat::find(g, k.decl().pat, root, &used) else {
            continue;
        };
        if !k.guard(&m, &cx) {
            continue;
        }
        for n in &m.nodes {
            used[n.id as usize] = true;
        }
        out.push(m);
    }
    out
}
