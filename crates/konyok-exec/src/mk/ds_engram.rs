// SPDX-License-Identifier: Apache-2.0

//! Task S-ds-2 (S, T-S): the ds Engram kernel `ds_engram` (root `ngram_gate(x,
//! linear(ngram_rows(ids)), ids)`, `ds:metal/mod.rs` at `4c1df10`). Fragments (H, T-M):
//!
//! - F-ds-04 `ds_engram_host`: the host island that gathers the module's table rows into
//!   `c.a.erows[ei]` (`EngramIo` `361–383`, its open `782–794`, `engram_gather` `1215–1252`,
//!   `engram_rows_start` `1439–1470`);
//! - F-ds-05 `ds_engram_gate`: the projection and the gate (`1624–1650`).
//!
//! Buffers: the stream is `c.a.x[0]` (the gate's output value; the engine gates `x` in place,
//! so `prepare` ties the gate's input and output to one arena slot, `PlanLoad::in_place`), the
//! gathered rows `c.a.erows[ei]` (the `ngram_rows` value, host-written), the projection
//! `c.a.ekv`; `c.a.xa` for the prefill GEMM. Weights `c.l` ([`EngW`]: `engram_kv`, `engram_gate` as the engine's
//! `LayerW` options; the table `c.p.table`). An embedding-row call ([`ds::embd_call`]) runs no
//! Engram (`hp.engram_index(il).filter(|_| emb.is_none())`): both fragments emit nothing then.
//!
//! Prologue ([`prologue`]): `eng_waited` (`1627–1631`: a pipelined step waits for the host's
//! rows once, at its first Engram layer) and the step's row slot.

use super::ds::{self, Act, Cx, DsEnc, Hp, Knobs, ds_kernels};
use super::{ds_engram_gate, ds_engram_host};
use crate::plan::cx::{B, Wt};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{LoadCx, Prep, StepCx, per_seq};
use konyok_ir::{Match, Pat, SelectCx};
use konyok_loader::source::WeightSource;
use std::sync::Arc;

/// `ngram_gate(x, linear(ngram_rows(ids)), ids)`.
pub const P_ENGRAM: Pat = Pat::Op {
    brick: "ngram_gate",
    args: &[
        Pat::Any("x"),
        Pat::Op {
            brick: "linear",
            args: &[Pat::Op {
                brick: "ngram_rows",
                args: &[Pat::Any("ids")],
                bind: "rows",
                export: false,
            }],
            bind: "kv",
            export: false,
        },
        Pat::Any("ids"),
    ],
    bind: "gate",
    export: false,
};

ds_kernels! {
    K_ENGRAM = "ds_engram", P_ENGRAM, 0;
}

/// The module's parameters: its layer and index, the launch words, and what the host island
/// hashes and reads (the `ngram_rows` node's attrs, the table).
#[derive(Clone)]
#[allow(dead_code)]
pub struct EngP {
    pub il: usize,
    /// `hp.engram_index(il)`.
    pub ei: usize,
    pub n: usize,
    pub hc: usize,
    /// `fb(hp.eps)`.
    pub eps: u64,
    /// Floats of one token's rows (`hp.ple_n_cols * hp.ple_head_dim`).
    pub per: usize,
    /// `ngram_rows` attrs (`ds:model.rs:376–416` `engram_ids`): n-gram size, heads per n-gram,
    /// this module's multipliers, primes and head offsets, the pad id, the media placeholder.
    pub ng: usize,
    pub hpn: usize,
    pub mult: Vec<u64>,
    pub primes: Vec<u64>,
    pub offs: Vec<u64>,
    pub pad: i64,
    pub media_token: i64,
    /// `engram.token_map` (one entry per vocabulary id, -1 = no row).
    pub map: Arc<Vec<i64>>,
    /// The table (`per_layer_token_embd.weight`): its plan weight and its file tensor name.
    pub table: Wt,
    pub table_name: String,
    /// The source the table is read from (pread, `EngramIo`: `place(table_name)`; `None`
    /// header-only without a source).
    pub src: Option<Arc<dyn WeightSource>>,
}

impl std::fmt::Debug for EngP {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngP")
            .field("il", &self.il)
            .field("ei", &self.ei)
            .field("table", &self.table_name)
            .finish_non_exhaustive()
    }
}

/// The engine's `LayerW` Engram fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngW {
    pub engram_kv: Option<Wt>,
    pub engram_gate: Option<B>,
}

/// The engine's loop-carried locals at this module.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngSt {
    /// A pipelined step waited for the host's rows already (an earlier Engram layer).
    pub eng_waited: bool,
    /// The step's slot of the pipelined upload ring (`GraphStep::slot`), and the event value
    /// the rows are behind (`eng_wait`); `None`: not pipelined.
    pub slot: Option<usize>,
    pub eng_wait: u64,
}

pub type EngCx = Cx<EngP, EngW, EngSt>;

/// `eng_waited` (`forward_chunk`): the first Engram layer of a pipelined step waits.
pub fn prologue(hp: &Hp, p: &EngP, st: &StepCx) -> EngSt {
    EngSt {
        eng_waited: hp.engram_layers[..p.ei.min(hp.engram_layers.len())]
            .iter()
            .any(|&l| l < hp.n_layer),
        slot: st.pipe.map(|g| g.slot),
        eng_wait: st.pipe.map_or(0, |g| g.wait),
    }
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    ds::bound(m, "rows")
        .ok()
        .and_then(|n| cx.g.nodes.get(n as usize))
        .is_some_and(|n| ds::attr_i(n, "n").is_some_and(|v| v >= 2))
}

fn ints(n: &konyok_ir::Node, k: &str) -> Result<Vec<u64>> {
    match n.attrs.get(k) {
        Some(konyok_mdf::resolved::AttrVal::Val(v)) => v
            .as_list()
            .ok_or_else(|| Error::Format(format!("ngram_rows {k}: not a list")))?
            .iter()
            .map(|x| {
                x.as_i64()
                    .and_then(|i| u64::try_from(i).ok())
                    .ok_or_else(|| Error::Format(format!("ngram_rows {k}: element")))
            })
            .collect(),
        _ => Err(Error::Format(format!("ngram_rows: attr {k}"))),
    }
}

fn prepare(_k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let ld = ds::plan_load(ld)?;
    let hp = Hp::of(ld)?;
    let gate = ds::node(g, m.root)?;
    let il = usize::try_from(ds::layer(gate))
        .map_err(|_| Error::Format("ds_engram outside the layers".into()))?;
    let ei = hp
        .engram_index(il)
        .ok_or_else(|| Error::Format(format!("layer {il} is not an Engram layer")))?;
    let (rows_n, kv_n) = (ds::bound(m, "rows")?, ds::bound(m, "kv")?);
    let rn = ds::node(g, rows_n)?;
    let num = |k: &str| ds::attr_i(rn, k).ok_or_else(|| Error::Format(format!("ngram_rows {k}")));
    let table = ld.host_rows(rows_n, "table")?;
    let table_name = "per_layer_token_embd.weight".to_string();
    let src = ld.source("main").cloned();
    let p = EngP {
        il,
        ei,
        n: hp.n_embd,
        hc: hp.hc,
        eps: ds::fb(hp.eps),
        per: hp.ple_n_cols * hp.ple_head_dim,
        ng: num("n")? as usize,
        hpn: num("heads")? as usize,
        mult: ints(rn, "mult")?,
        primes: ints(rn, "primes")?,
        offs: ints(rn, "offs")?,
        pad: num("pad")?,
        media_token: ds::attr_i(rn, "media_token").unwrap_or(-1),
        map: Arc::new(ds::token_map(ld)?),
        table,
        table_name,
        src,
    };
    let l = EngW {
        engram_kv: ld.wt_opt(kv_n, "w")?,
        engram_gate: ld.wt_opt(m.root, "g")?.map(|w| w.buf),
    };
    if let Some(w) = &l.engram_kv {
        super::ds_attn::need_gemv(ld, w);
    }
    let mut a = Act::default();
    a.io(ld);
    a.x[0] = Act::val(ld, &hp, gate.outs[0], 0, "x")?;
    let x_in = ds::val(m, "x")?;
    Act::val(ld, &hp, x_in, 0, "x")?;
    ld.in_place(gate.outs[0], x_in, 0);
    a.erows = vec![ds::unset(); ei + 1];
    a.erows[ei] = Act::val(ld, &hp, rn.outs[0], 0, "erows")?;
    a.ekv = Act::val(ld, &hp, ds::node(g, kv_n)?.outs[0], 0, "ekv")?;
    a.xa = Act::scratch(ld, &hp, "xa")?;
    let c: EngCx = Cx {
        hp: Arc::new(hp),
        p,
        l,
        a,
        k: Knobs::from_env(),
        st: EngSt::default(),
    };
    Ok(Prep(Box::new(c)))
}

type FragFn = fn(&mut EngCx, &mut DsEnc<'_>) -> Result<()>;

/// The host island, then the projection and the gate (the engine's order: the rows are
/// gathered before the layer's GPU work that reads them).
const FRAGS: &[(&str, FragFn)] = &[
    ("F-ds-04", ds_engram_host::emit),
    ("F-ds-05", ds_engram_gate::emit),
];

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut DsEnc<'_>) -> Result<()> {
    let mut c: EngCx = ds::prep_of(p)?;
    if ds::embd_call(e) {
        return Ok(());
    }
    c.st = prologue(&c.hp, &c.p, e.step());
    per_seq(&mut *e.e, &mut |enc| {
        ds::run_frags(&mut c.clone(), &mut DsEnc::new(enc), &FRAGS[..1])
    })?;
    ds::run_frags(&mut c, e, &FRAGS[1..])
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_ir::kernel::Pipe;
    use konyok_ir::{CallClass, SeqBucket, TBucket};

    fn p(ei: usize) -> EngP {
        EngP {
            il: 0,
            ei,
            n: 0,
            hc: 4,
            eps: 0,
            per: 0,
            ng: 4,
            hpn: 8,
            mult: Vec::new(),
            primes: Vec::new(),
            offs: Vec::new(),
            pad: 2,
            media_token: -1,
            map: Arc::new(Vec::new()),
            table: Wt {
                buf: ds::unset(),
                fmt: None,
                ty: 0,
                k: 0,
                rows: 0,
                n_expert: 1,
                rb: 0,
            },
            table_name: String::new(),
            src: None,
        }
    }

    fn step(pipe: Option<Pipe>) -> StepCx {
        StepCx {
            class: CallClass {
                t: TBucket::One,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            nt: 1,
            p0: 0,
            max_t: 640,
            max_ctx: 2048,
            want: Default::default(),
            sampling: Default::default(),
            drafts: false,
            fast: false,
            pipe,
            prefix: "",
        }
    }

    /// The first Engram layer of a step waits; later ones do not; a module past the layers does
    /// not count; a pipelined step's slot and event come from its `Pipe`.
    #[test]
    fn prologue_table() {
        let hp = Hp {
            n_layer: 4,
            engram_layers: vec![9, 1, 3],
            ..Hp::default()
        };
        let waited: Vec<bool> = (0..3)
            .map(|ei| prologue(&hp, &p(ei), &step(None)).eng_waited)
            .collect();
        assert_eq!(waited, [false, false, true]);
        let pipe = Pipe {
            k: 3,
            slot: 1,
            wait: 7,
            signal: 8,
        };
        let s = prologue(&hp, &p(1), &step(Some(pipe)));
        assert_eq!((s.slot, s.eng_wait), (Some(1), 7));
        assert_eq!(prologue(&hp, &p(1), &step(None)).slot, None);
    }
}
