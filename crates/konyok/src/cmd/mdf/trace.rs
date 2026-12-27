// SPDX-License-Identifier: Apache-2.0

//! W2-21 (S). `konyok mdf trace-same <a.jsonl> <b.jsonl>` (gate G3-3, `trace.sh diff`), and
//! the planner side of `mdf explain`: `--plan` (the tiling per call class) and `--lock <file>`
//! (the plan against a `plan.lock`,  W2-21).

use konyok_core::{Error, Result};
use konyok_ir::kernel::{Backend, Numerics};
use konyok_ir::{CallClass, Graph, Kernel, KernelRegistry, SelectCx};
use konyok_ir::{SeqBucket, TBucket};
use konyok_mdf::Resolved;
use konyok_mdf::resolved::TensorIndex;
use konyok_plan::lock::Lock;
use konyok_plan::plan::Plan;
use konyok_plan::tracecmp::{Rec, parse};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// The call classes `explain --plan` tiles, by label (the `class <label>` of a `plan.lock`):
/// decode (1 row), verify (2..=8 rows), prefill (more); one sequence, no taps, adapters, chain
/// or replay.
pub const CLASSES: [(&str, TBucket); 3] = [
    ("decode", TBucket::One),
    ("verify", TBucket::Few),
    ("prefill", TBucket::Many),
];

/// The call class of a [`CLASSES`] bucket.
pub fn class(t: TBucket) -> CallClass {
    CallClass {
        t,
        seqs: SeqBucket::One,
        tapped: false,
        adapters: false,
        chain: false,
        replay: false,
    }
}

fn read(p: &Path) -> Result<String> {
    std::fs::read_to_string(p).map_err(|e| Error::io(p.display().to_string(), e))
}

/// Two recorded dispatch traces are the same launch list up to buffer renaming: equal length;
/// line by line equal name, grid, threads, params and arity; and the map of buffer ids a -> b
/// is a bijection (one buffer of `a` is always the same buffer of `b` and vice versa, so a
/// changed alias shows). The error names the first line and field, as `tracecmp::same`:
/// `launch <i>: <field>` (0-based; `len`, `name`, `grid`, `threads`, `params`, `arity`, `buf`).
pub fn same_recs(a: &[Rec], b: &[Rec]) -> Result<()> {
    if a.len() != b.len() {
        return Err(Error::InvalidInput(format!(
            "len: {} in the first trace, {} in the second",
            a.len(),
            b.len()
        )));
    }
    let mut fwd: HashMap<u32, u32> = HashMap::new();
    let mut back: HashMap<u32, u32> = HashMap::new();
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let at = |field: &str| Error::InvalidInput(format!("launch {i}: {field}"));
        if x.name != y.name {
            return Err(at("name"));
        }
        if x.grid != y.grid {
            return Err(at("grid"));
        }
        if x.threads != y.threads {
            return Err(at("threads"));
        }
        if x.params != y.params {
            return Err(at("params"));
        }
        if x.bufs.len() != y.bufs.len() {
            return Err(at("arity"));
        }
        for (&p, &q) in x.bufs.iter().zip(&y.bufs) {
            if *fwd.entry(p).or_insert(q) != q || *back.entry(q).or_insert(p) != p {
                return Err(at("buf"));
            }
        }
    }
    Ok(())
}

/// `mdf trace-same <a> <b>`: parse both (`tracecmp::parse`), compare ([`same_recs`]) and print
/// `{"same": true, "launches": <n>}`; a difference is an error naming the launch and field.
#[allow(clippy::print_stdout, reason = "the CLI's output channel")]
pub fn trace_same(a: &Path, b: &Path) -> Result<()> {
    let ra = parse(&read(a)?)?;
    let rb = parse(&read(b)?)?;
    same_recs(&ra, &rb)?;
    println!("{}", json!({"same": true, "launches": ra.len()}));
    Ok(())
}

/// The kernels `explain --plan` tiles with: the registered kernels of the eager executor (burn
/// backend, the documented order), as `konyok_exec::GraphModel` loads them.
fn kernels() -> Vec<&'static dyn Kernel> {
    let _ = konyok_core::link_plugins!(konyok_bricks, konyok_exec);
    KernelRegistry::all()
        .into_iter()
        .filter(|k| k.decl().backend == Backend::Burn && k.decl().numerics == Numerics::Exact)
        .collect()
}

/// The typed graph of `r` over the header `ti` (as `check --types`).
fn graph(r: &Resolved, ti: &TensorIndex) -> Result<Graph> {
    let mut g = konyok_ir::build::types(r)?;
    konyok_ir::build::weights_in(&mut g, r, ti)?;
    konyok_ir::build::states(&mut g)?;
    Ok(g)
}

/// A plan of `steps` without a load (no `prepare`: the lock check reads the steps only).
fn bare(class: CallClass, steps: Vec<konyok_plan::Step>) -> Plan {
    Plan {
        class,
        steps,
        preps: Vec::new(),
        arena: Default::default(),
        decl: Default::default(),
        bytes: Default::default(),
    }
}

/// `explain --plan [--lock <file>]`: tile the typed graph of `r` per [`CLASSES`] class and
/// return `[{"class", "steps": [konyok_plan::trace::text lines], "lock": konyok_plan::lock::text}]`.
/// With `lock` (a parsed `plan.lock`: `--lock <file>`, or 6P06's `kernels.lock`), its `mdf`
/// header line must name `r`'s id and sha256, every class it holds must be one of [`CLASSES`]
/// and its step lines must equal the plan's (`Lock::check_class`); an error names the class.
pub fn plan(r: &Resolved, ti: &TensorIndex, lock: Option<&Lock>) -> Result<Value> {
    let g = graph(r, ti)?;
    let ks = kernels();
    let off = BTreeSet::new();
    let mut plans = Vec::with_capacity(CLASSES.len());
    for (label, t) in CLASSES {
        let cx = SelectCx {
            g: &g,
            class: class(t),
            numerics: Numerics::Exact,
            backend: Backend::Burn,
            caps: None,
        };
        let steps = konyok_plan::fuse::tile(&g, &ks, &cx, &off)?;
        plans.push((label, bare(class(t), steps)));
    }
    if let Some(l) = lock {
        let (id, sha) = &l.header.mdf;
        if *id != r.id || *sha != r.sha256 {
            return Err(Error::InvalidInput(format!(
                "plan.lock is for mdf {id} {sha}, not {} {}",
                r.id, r.sha256
            )));
        }
        for c in &l.classes {
            let p = plans
                .iter()
                .find(|(label, _)| *label == c.class)
                .ok_or_else(|| {
                    Error::InvalidInput(format!("plan.lock: unknown class `{}`", c.class))
                })?;
            l.check_class(&c.class, &p.1, &g)
                .map_err(|e| Error::InvalidInput(format!("class {}: {e}", c.class)))?;
        }
    }
    Ok(Value::Array(
        plans
            .iter()
            .map(|(label, p)| {
                let steps: Vec<String> = konyok_plan::trace::text(&p.steps, &g)
                    .lines()
                    .map(str::to_owned)
                    .collect();
                json!({"class": label, "steps": steps, "lock": konyok_plan::lock::text(p, &g)})
            })
            .collect(),
    ))
}
