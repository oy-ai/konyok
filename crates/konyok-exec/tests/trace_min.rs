// SPDX-License-Identifier: Apache-2.0

//! W2-15: `PlanModel` end to end on a 2-node graph (embed → linear) with two Metal test kernels:
//! resolve, graph, tile, build, emit; the launches equal a hand-written record (`tracecmp::same`).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/m3.rs"]
mod m3;

use konyok_core::{Error, Plugin, Result};
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_exec::plan::{CallKind, PlanModel};
use konyok_ir::kernel::{Backend, Encoder, KernelDecl, Launch, LoadCx, Numerics, Prep, Ran, RunCx};
use konyok_ir::{Kernel, Match, Pat, SelectCx};
use konyok_loader::MetaValue as M;
use konyok_loader::source::WeightSource;
use konyok_plan::tracecmp::{Rec, same};
use smallvec::smallvec;
use std::sync::Arc;

const YAML: &str = r#"
mdf: 1
opset: 1
id: m3min
rev: 1
family: causal_lm
match: {gguf_architecture: [m3min]}
hparams:
  n_embd: {key: "{a}.embedding_length", type: uint}
  n_vocab: {shape_of: token_embd.weight, dim: 0}
graph:
  - {op: embed, id: tok_embd, in: tokens, out: x, w: {table: token_embd.weight}, attrs: {vocab: n_vocab, dim: n_embd}}
  - {op: linear, id: output, in: x, out: logits, w: {w: output.weight}, attrs: {out: n_vocab}}
"#;

/// A Metal test kernel of one brick: one launch `t_<brick>`, grid `nt`, params `[nt, p0]`.
#[derive(Debug)]
struct K(&'static str, &'static KernelDecl);

impl Plugin for K {
    fn id(&self) -> &'static str {
        self.0
    }
}

impl Kernel for K {
    fn decl(&self) -> &'static KernelDecl {
        self.1
    }
    fn guard(&self, _m: &Match, _cx: &SelectCx<'_>) -> bool {
        true
    }
    fn prepare(&self, _m: &Match, _ld: &mut LoadCx<'_>) -> Result<Prep> {
        Ok(Prep(Box::new(())))
    }
    fn run(&self, _m: &Match, _p: &Prep, _cx: &mut RunCx<'_, '_>) -> Result<Ran> {
        Err(Error::Unsupported("test kernel".into()))
    }
    fn emit(&self, _m: &Match, _p: &Prep, e: &mut dyn Encoder) -> Result<()> {
        let pso = e.pso(self.0)?;
        let (nt, p0) = (e.step().nt, e.step().p0);
        e.launch(Launch {
            name: self.0.into(),
            pso,
            bufs: smallvec![],
            writes: 0,
            params: smallvec![nt as u64, p0 as u64],
            grid: [nt as u32, 1, 1],
            threads: 32,
        });
        Ok(())
    }
}

const fn decl(pat: &'static Pat) -> KernelDecl {
    KernelDecl {
        pat,
        backend: Backend::Metal,
        formats: &[],
        numerics: Numerics::Exact,
        rank: 1000,
        lifted: false,
    }
}

static K_EMBED: K = K(
    "t_embed",
    &decl(&Pat::Op {
        brick: "embed",
        args: &[Pat::Any("t")],
        bind: "embed",
        export: false,
    }),
);
static K_LINEAR: K = K(
    "t_linear",
    &decl(&Pat::Op {
        brick: "linear",
        args: &[Pat::Any("x")],
        bind: "linear",
        export: false,
    }),
);
konyok_core::register!(konyok_ir::KernelRegistry, K_EMBED);
konyok_core::register!(konyok_ir::KernelRegistry, K_LINEAR);

fn rec(name: &str, nt: usize, p0: usize) -> Rec {
    Rec {
        name: name.into(),
        grid: [nt as u32, 1, 1],
        threads: 32,
        params: vec![nt as u64, p0 as u64],
        bufs: vec![],
    }
}

#[test]
fn two_nodes() {
    m3::link();
    let dims = [
        ("general.architecture", M::Str("m3min".into())),
        ("m3min.embedding_length", M::UInt(16)),
        ("m3min.block_count", M::UInt(0)),
    ];
    let bytes =
        konyok_mdf::tiny::tiny_gguf(YAML, &dims, &|_| konyok_core::GgmlType::F32, 7).unwrap();
    let dir = konyok_testkit::tiny::scratch_dir("konyok-exec-trace-min");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m3min.gguf");
    std::fs::write(&path, bytes).unwrap();
    let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
    let lim = konyok_mdf::Limits::DEFAULT;
    let srcs = konyok_mdf::resolved::Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(src.as_ref()).unwrap(),
    );
    let r = konyok_mdf::resolve::resolve(
        konyok_mdf::yaml::parse(YAML, &lim).unwrap(),
        &srcs,
        &[],
        &lim,
    )
    .unwrap();
    let mut m = PlanModel::header(r, src, 8, 64).unwrap();
    for (nt, p0) in [(8, 0), (1, 8)] {
        let st = m3::step(nt, p0, 8, 64);
        let mut e = TraceEnc::new(st, None);
        m.emit(CallKind::Tokens, &mut e).unwrap();
        same(
            e.launches(),
            &[rec("t_embed", nt, p0), rec("t_linear", nt, p0)],
        )
        .unwrap();
    }
    assert_eq!(m.plans().len(), 2, "one plan per call class");
}
