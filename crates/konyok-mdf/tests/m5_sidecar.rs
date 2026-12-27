// SPDX-License-Identifier: Apache-2.0

//! (O) C1/D4 amendment: the values the `inject` node of the composed document's FIRST part's
//! `pre` produces (`pos`, `lim`: inject sidecars) cross runs under their own names. Decided by
//! origin (the producer node), not by a list of names. A later part whose own `pre` produces such
//! a sidecar (conflicting producer), and a run that reads one no part produced (missing
//! producer), are refused naming both sides.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_mdf::compose::{Composed, resolve};
use konyok_mdf::resolved::{SourceIx, Sources};
use m5::*;
use serde_json::json;

/// The toy llama with an image `inject` in its `pre` (writes `x` and the sidecar `pos`) and a
/// layer node that reads `pos` (as qwen35's attention `rope` does).
fn inject_json() -> serde_json::Value {
    let mut d = toy_json();
    let g = d["graph"].as_array_mut().unwrap();
    g.insert(
        1,
        json!({"op": "inject", "id": "inject", "in": ["tokens", "x", "media", "media_pos"],
            "out": ["x", "pos"], "attrs": {"token": 3, "layout": "rows", "pos": "mrope"}}),
    );
    let layers = g[2]["layers"].as_array_mut().unwrap();
    layers.insert(
        1,
        json!({"op": "rope", "id": "rope", "in": ["h", "pos"], "out": "h", "attrs": {"kind": "mrope"}}),
    );
    d["id"] = json!("toyv");
    d
}

/// Sources `a` (width 8), `b` (width 12), glue `g`; `inj` names the sources whose MDF has the
/// `inject` (the others are the plain toy).
fn go(inj: &'static [&'static str], parts: serde_json::Value) -> konyok_core::Result<Composed> {
    let look =
        move |id: &str, _: &SourceIx, _: Option<&str>| -> konyok_core::Result<konyok_mdf::Node> {
            Ok(if inj.contains(&id) {
                node(inject_json())
            } else {
                toy_doc()
            })
        };
    let srcs: Sources = srcs3();
    resolve(compose_doc(parts), &srcs, &look, &[], &LIM)
}

/// qwen35 -> qwen35moe -> qwen35 in small: `a` has the inject, `b` has none.
fn franken() -> serde_json::Value {
    json!([
        {"take": "a.pre"},
        {"take": "a.layers", "range": [0, 1]},
        {"adapt": "linear", "w": {"name": "a2c.weight", "src": "g"}, "to": "b.n_embd", "norm": "rms"},
        {"take": "b.layers", "range": [0, 2]},
        {"adapt": "linear", "w": {"name": "c2a.weight", "src": "g"}, "to": "a.n_embd"},
        {"take": "a.layers", "range": [1, 2]},
        {"take": "a.post"}
    ])
}

#[test]
fn the_sidecar_crosses_runs_under_its_own_name() {
    let c = go(&["a"], franken()).unwrap();
    assert_eq!(c.seams.len(), 4);
    let inject: Vec<_> = c.r.nodes.iter().filter(|n| n.op == "inject").collect();
    assert_eq!(inject.len(), 1, "only the first part's pre is taken");
    assert!(
        inject[0].outs.iter().any(|o| o == "pos"),
        "{:?}",
        inject[0].outs
    );
    let readers: Vec<_> = c.r.nodes.iter().filter(|n| n.op == "rope").collect();
    assert_eq!(readers.len(), 2);
    for n in &readers {
        assert!(
            n.ins.iter().any(|i| i == "pos"),
            "{} reads {:?}",
            n.id,
            n.ins
        );
    }
    assert!(
        !c.r.nodes
            .iter()
            .flat_map(|n| n.ins.iter().chain(&n.outs))
            .any(|x| x.ends_with(":pos")),
        "no run-scoped copy of the sidecar"
    );
    let v = inject[0].out_vals[inject[0].outs.iter().position(|o| o == "pos").unwrap()];
    for n in &readers {
        let k = n.ins.iter().position(|i| i == "pos").unwrap();
        assert_eq!(n.in_vals[k], v, "{}", n.id);
    }
}

#[test]
fn a_run_of_the_same_source_after_an_adapter_reads_the_sidecar() {
    let p = json!([{"take": "a.pre"}, {"take": "a.layers", "range": [0, 1]}, {"adapt": "identity"},
        {"take": "a.layers", "range": [1, 2]}, {"take": "a.post"}]);
    go(&["a"], p).unwrap();
}

#[test]
fn other_names_still_may_not_cross() {
    let p = json!([{"take": "a.pre"}, {"take": "a.layers", "range": [0, 1]}, {"adapt": "identity"},
        {"take": "a.layers", "range": [1, 2]}, {"take": "a.post"}]);
    let mut srcs = srcs3();
    srcs.0.insert("a".into(), ds_ix());
    let run = resolve(compose_doc(p), &srcs, &ds_look, &[], &LIM);
    let e = fails(run).to_string();
    assert!(
        e.contains("hc") && e.contains("only `stream` may cross"),
        "{e}"
    );
}

fn ds_look(id: &str, _: &SourceIx, _: Option<&str>) -> konyok_core::Result<konyok_mdf::Node> {
    Ok(if id == "a" {
        node(ds_json())
    } else {
        toy_doc()
    })
}

#[test]
fn a_later_part_whose_own_pre_produces_the_sidecar_is_refused() {
    let e = fails(go(&["a", "b"], franken())).to_string();
    assert!(e.contains("pos"), "{e}");
    assert!(
        e.contains("`a.pre`") && e.contains("`b.layers`"),
        "names both parts: {e}"
    );
    assert!(
        e.contains("run 0") && e.contains("run 1"),
        "names both runs: {e}"
    );
}

#[test]
fn a_run_reading_a_sidecar_no_part_produced_is_refused() {
    let p = json!([
        {"take": "a.pre"},
        {"take": "a.layers", "range": [0, 1]},
        {"adapt": "linear", "w": {"name": "a2c.weight", "src": "g"}, "to": "b.n_embd"},
        {"take": "b.layers", "range": [0, 2]},
        {"adapt": "linear", "w": {"name": "c2a.weight", "src": "g"}, "to": "a.n_embd"},
        {"take": "a.layers", "range": [1, 2]},
        {"take": "a.post"}
    ]);
    let e = fails(go(&["b"], p)).to_string();
    assert!(e.contains("`pos`"), "names the value: {e}");
    assert!(
        e.contains("run 1") && e.contains("`b.layers`"),
        "names the run: {e}"
    );
    assert!(e.contains("no part produced"), "{e}");
}
