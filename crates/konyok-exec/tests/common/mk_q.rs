// SPDX-License-Identifier: Apache-2.0

//! The q seams' test helpers (S-q-0..5,  §3.6 T-S): the matches of a q kernel
//! on a fixture row (in node order, as the M3 harness finds them), their layers, and `prepare` on
//! the row's header. Use next to `m3`: `#[path = "common/m3.rs"] mod m3; #[path =
//! "common/mk_q.rs"] mod mk_q;`.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::m3;
use konyok_exec::plan::PlanLoad;
use konyok_ir::kernel::{Backend, LoadCx, Numerics};
use konyok_ir::{Kernel, KernelRegistry, Match, SelectCx};
use std::sync::Arc;

/// The q fixture rows: Flash-Next (PLE, separate HC / GDN tensors), Qwen4 MoE (fused tensors,
/// IQ4_NL embedding, in-file MTP). `q4d-t8` (Qwen4 dense: no experts, PLE or MTP head, which the
/// seams ask of every row) is compared as a whole in `trace_q4d_t8`.
pub const ROWS: [&str; 2] = ["q38-t8", "q4-t8"];

/// The matches of `kernel` on `rw` (node order, guard held, a decode step's class), with the
/// layer of their root.
pub fn matches(rw: &m3::Row, kernel: &str) -> Vec<(Option<u32>, Match)> {
    m3::link();
    let k: &'static dyn Kernel = KernelRegistry::require(kernel).unwrap();
    let st = m3::step(1, 0, rw.max_t, rw.max_ctx);
    let cx = SelectCx {
        g: &rw.g,
        class: st.class,
        numerics: Numerics::Exact,
        backend: Backend::Metal,
        caps: None,
    };
    let mut used = vec![false; rw.g.nodes.len()];
    let mut out = Vec::new();
    for root in 0..rw.g.nodes.len() as u32 {
        let Some(m) = konyok_ir::pat::find(&rw.g, k.decl().pat, root, &used) else {
            continue;
        };
        if !k.guard(&m, &cx) {
            continue;
        }
        for n in &m.nodes {
            used[n.id as usize] = true;
        }
        out.push((rw.g.nodes[root as usize].layer, m));
    }
    out
}

/// The header-only load of `rw`.
pub fn load(rw: &m3::Row) -> PlanLoad {
    load_of(rw, rw.max_t)
}

/// [`load`] for calls of up to `rows` rows.
pub fn load_of(row: &m3::Row, rows: usize) -> PlanLoad {
    PlanLoad::header(
        Arc::new(row.r.clone()),
        Arc::new(row.g.clone()),
        row.src.clone(),
        rows,
        row.max_ctx,
    )
    .unwrap()
}

/// `prepare` of every match of `kernel` on `rw`'s header: all succeed; the load after them.
pub fn prepare_all(rw: &m3::Row, kernel: &str) -> PlanLoad {
    let k: &'static dyn Kernel = KernelRegistry::require(kernel).unwrap();
    let mut ld = load(rw);
    for (l, m) in matches(rw, kernel) {
        k.prepare(
            &m,
            &mut LoadCx {
                g: &rw.g,
                x: &mut ld,
            },
        )
        .unwrap_or_else(|e| panic!("{} {kernel} layer {l:?}: prepare: {e}", rw.name));
    }
    ld
}

/// Layers of kind `kind` (`attention` / `gdn`).
pub fn layers_of(rw: &m3::Row, kind: &str) -> Vec<u32> {
    (0..rw.r.kinds.len() as u32)
        .filter(|&i| rw.r.kinds[i as usize] == kind)
        .collect()
}

/// Layers with a QSA indexer (`compress_ratios[i] > 0` and the indexer's tensors).
pub fn idx_layers(rw: &m3::Row) -> Vec<u32> {
    let names = rw.src.tensor_names();
    layers_of(rw, "attention")
        .into_iter()
        .filter(|i| names.contains(&format!("blk.{i}.indexer.q_proj.weight")))
        .collect()
}

/// Whether the row has PLE (its first layer).
pub fn ple_layer(rw: &m3::Row) -> Option<u32> {
    rw.r.hparams
        .get("ple_layers")
        .and_then(|v| v.as_list())
        .and_then(|l| l.first())
        .and_then(|v| v.as_i64())
        .map(|v| v as u32)
}

/// The layers of the matches.
pub fn layers(ms: &[(Option<u32>, Match)]) -> Vec<Option<u32>> {
    ms.iter().map(|(l, _)| *l).collect()
}

/// Whether a match bound `bind`.
pub fn has(m: &Match, bind: &str) -> bool {
    m.nodes.iter().any(|n| n.bind == bind)
}
