// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Cube rule `c_ngram_gate_cube`: brick `ngram_gate` of kind `conv` (qwen4exp's per-layer
//! embedding gate `ple_gate`; reference `konyok-bricks/src/bricks/ngram_gate_conv.rs`) through the
//! portable launchers `ops.ngram_gate` and `ops.ngram_conv` (`konyok-ops/src/dev/ngram_gate_conv.rs`),
//! on every CubeCL device but Metal, where the plan executor's hand MSL (`q_ple_gate` +
//! `q_ple_conv`) serves the node.
//!
//! Launches per sequence (the executor runs a rule with state once per sequence, focused on its
//! rows): `ops.ngram_gate` (args `[rows, streams, width, eps]`, bufs `[x, e, w.nk, w.nq, w.nc, y,
//! y part 1]`: the gated value goes to `y`, the normalised rows to part 1 of `y`), then
//! `ops.ngram_conv` on the sequence's conv history (args `[rows, streams·width, taps, dil]`, bufs
//! `[x, y part 1, w.conv, state part 0, y]`), which adds `x` and the SiLU of the causal dilated
//! conv into `y` and moves the history on. Part 1 of the output is the rule's scratch: no kernel
//! hints it, so the Cube executor binds one buffer of the output's shape per call, never published
//! as a value.
//!
//! Numerics `Exact`: the order is fixed on every device (the launchers' module doc): each RMS
//! and the gate dot are `threads` partial sums over `width` (256 for qwen4exp's 2048), added in
//! order; the tap sum runs from the oldest tap to the newest; `y = x + (gated + silu(acc))`. The
//! reference adds each sum left to right, so the two agree within the rounding of a sum of
//! `width` terms, not bit for bit (`tests/c_ngram_gate.rs` bounds it). The node's history is
//! the state's conv window: `(taps − 1)·dil` rows of `streams·width` values, oldest first.

use crate::cube::rules::{self, R_SINGLE};
use crate::cube::{CubeLoader, Form};
use crate::eager::cx::{float, int, node, text, weight};
use konyok_backend::DeviceKind;
use konyok_core::{DType, Error, Result};
use konyok_ir::kernel::{BufId, Encoder, LoadCx, Prep};
use konyok_ir::ty::Node;
use konyok_ir::{Dim, Graph, Match, Pat, SelectCx, ValId};

/// `ngram_gate(x, e)`.
const NGRAM_GATE_PATTERN: Pat = Pat::Op {
    brick: "ngram_gate",
    args: &[Pat::Any("x"), Pat::Any("e")],
    bind: "gate",
    export: false,
};

cube_rule! {
    RULE = "ngram_gate_cube", NGRAM_GATE_PATTERN, R_SINGLE, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// `ops.ngram_gate`: args `[rows, streams, width, eps]`; slot 0 is the step's rows.
const GATE: &str = "ops.ngram_gate";

/// `ops.ngram_conv`: args `[rows, channels, taps, dilation]`; slot 0 is the sequence's rows.
const CONV: &str = "ops.ngram_conv";

/// The node's shape: streams, width, taps, dilation.
#[derive(Debug, Clone, Copy)]
struct Shape {
    streams: usize,
    width: usize,
    taps: usize,
    dilation: usize,
}

/// The shape of a conv `ngram_gate` node with `x [T, streams, width]`, `e [T, (streams + 1)·width]`,
/// its four weights and a state; `None` for any other node.
fn shape(g: &Graph, root: &Node) -> Option<Shape> {
    if root.op != "ngram_gate" || text(&root.attrs, "kind").ok()? != "conv" || root.state.is_none()
    {
        return None;
    }
    let taps = usize::try_from(int(&root.attrs, "taps").ok()?).ok()?;
    let dilation = match root.attrs.get("dil") {
        Some(_) => usize::try_from(int(&root.attrs, "dil").ok()?).ok()?,
        None => 1,
    };
    let [x, e] = root.ins.as_slice() else {
        return None;
    };
    let dims = |v: u32| g.vals.get(v as usize).map(|val| val.ty.dims.as_slice());
    let (Some([Dim::T, Dim::C(streams), Dim::C(width)]), Some([Dim::T, Dim::C(row)])) =
        (dims(*x), dims(*e))
    else {
        return None;
    };
    let (streams, width) = (*streams as usize, *width as usize);
    let weights = ["nk", "nq", "nc", "conv"]
        .iter()
        .all(|slot| weight(root, slot).is_ok_and(|w| w.is_some()));
    let fits = streams > 0
        && width > 0
        && taps > 0
        && dilation > 0
        && *row as usize == (streams + 1) * width;
    (fits && weights).then_some(Shape {
        streams,
        width,
        taps,
        dilation,
    })
}

fn guard(_k: &K, m: &Match, select: &SelectCx<'_>) -> bool {
    let Some(caps) = select.caps else {
        return false;
    };
    if caps.msl || matches!(caps.kind, DeviceKind::Metal) {
        return false;
    }
    node(select.g, m.root).is_ok_and(|root| shape(select.g, root).is_some())
}

fn prepare(_k: &K, m: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let g = load.g;
    let root = node(g, m.root)?;
    let bad = |what: &str| Error::Internal(format!("ngram_gate_cube: node {}: {what}", root.name));
    let sh = shape(g, root).ok_or_else(|| bad("not a conv ngram_gate this rule takes"))?;
    let (x, e) = match root.ins.as_slice() {
        [x, e] => (*x, *e),
        _ => return Err(bad("want inputs x, e")),
    };
    let y = *root.outs.first().ok_or_else(|| bad("no output"))?;
    let state = root.state.ok_or_else(|| bad("no state"))?;
    let eps = match root.attrs.get("eps") {
        Some(_) => float(&root.attrs, "eps")? as f32,
        None => 1e-6,
    };
    let slot = |name: &str| -> Result<u32> {
        weight(root, name)?.ok_or_else(|| bad(&format!("no weight {name}")))
    };
    let (norm_key, norm_query) = (slot("nk")?, slot("nq")?);
    let (norm_conv, conv) = (slot("nc")?, slot("conv")?);
    let c = load
        .x
        .downcast_mut::<CubeLoader>()
        .ok_or_else(|| bad("the load context is not a CubeLoader"))?;
    let dims = |v: usize| u32::try_from(v).map_err(|_| bad("a dimension past u32"));
    Ok(rules::RulePrep {
        bufs: vec![
            ("x", BufId::Val(x, 0)),
            ("e", BufId::Val(e, 0)),
            ("y", BufId::Val(y, 0)),
            ("scratch.normed", BufId::Val(y, 1)),
            ("w.nk", c.dense(norm_key, DType::F32)?),
            ("w.nq", c.dense(norm_query, DType::F32)?),
            ("w.nc", c.dense(norm_conv, DType::F32)?),
            ("w.conv", c.dense(conv, DType::F32)?),
            ("st.history", BufId::State(state, 0)),
        ],
        args: vec![
            (
                GATE,
                vec![dims(sh.streams)?, dims(sh.width)?, eps.to_bits()],
            ),
            (
                CONV,
                vec![
                    dims(sh.streams * sh.width)?,
                    dims(sh.taps)?,
                    dims(sh.dilation)?,
                ],
            ),
        ],
        tuned: vec![(GATE, Vec::new()), (CONV, Vec::new())],
    }
    .into_prep())
}

/// The args of launcher `l` for `rows` rows: the step's rows in slot 0, then the load-time args.
fn args_for(r: &rules::RulePrep, l: &'static str, rows: usize) -> Result<Vec<u32>> {
    let rows = u32::try_from(rows)
        .map_err(|_| Error::Internal(format!("ngram_gate_cube: {rows} rows past u32")))?;
    let mut a = vec![rows];
    a.extend_from_slice(r.args_of(l));
    a.extend_from_slice(r.tuned_of(l));
    Ok(a)
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let nt = e.step().nt;
    if nt == 0 {
        return Ok(());
    }
    let r = rules::RulePrep::of(p)?;
    let (y, normed) = (r.buf("y")?, r.buf("scratch.normed")?);
    let gate = [
        r.buf("x")?,
        r.buf("e")?,
        r.buf("w.nk")?,
        r.buf("w.nq")?,
        r.buf("w.nc")?,
        y,
        normed,
    ];
    rules::launch(e, GATE, &args_for(r, GATE, nt)?, &gate, 1 << 5 | 1 << 6)?;
    let conv = [
        r.buf("x")?,
        normed,
        r.buf("w.conv")?,
        r.buf("st.history")?,
        y,
    ];
    rules::launch(e, CONV, &args_for(r, CONV, nt)?, &conv, 1 << 3 | 1 << 4)
}

fn accepts(_k: &K, _m: &Match, _input: ValId) -> &'static [Form] {
    &[Form::F32]
}
