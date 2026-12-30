// SPDX-License-Identifier: Apache-2.0

//! Test kernels of konyok-plan, plus the graph helpers of konyok-ir's tests.

#![allow(
    dead_code,
    unused_imports,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

#[path = "../../../../konyok-ir/tests/it/common/mod.rs"]
mod ir;
pub use ir::*;

use konyok_core::{Error, Plugin, Result};
use konyok_ir::kernel::{Backend, Encoder, LoadCx, Numerics, Prep, Ran, RunCx};
use konyok_ir::{
    CallClass, Graph, Kernel, KernelDecl, Match, NodeId, Pat, SelectCx, SeqBucket, TBucket,
};
use konyok_plan::Step;

/// A test kernel: a pattern and a rank; `one_only` = its guard holds only for `t == One`.
#[derive(Debug)]
pub struct TK {
    pub id: &'static str,
    pub decl: &'static KernelDecl,
    pub one_only: bool,
}

impl Plugin for TK {
    fn id(&self) -> &'static str {
        self.id
    }
}

impl Kernel for TK {
    fn decl(&self) -> &'static KernelDecl {
        self.decl
    }
    fn guard(&self, _m: &Match, cx: &SelectCx<'_>) -> bool {
        !self.one_only || cx.class.t == TBucket::One
    }
    fn prepare(&self, _m: &Match, _ld: &mut LoadCx<'_>) -> Result<Prep> {
        Err(Error::Unsupported("test kernel".into()))
    }
    fn run(&self, _m: &Match, _p: &Prep, _cx: &mut RunCx<'_, '_>) -> Result<Ran> {
        Err(Error::Unsupported("test kernel".into()))
    }
    fn emit(&self, _m: &Match, _p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
        Err(Error::Unsupported("test kernel".into()))
    }
}

const fn decl(pat: &'static Pat, rank: i32) -> KernelDecl {
    KernelDecl {
        pat,
        backend: Backend::Burn,
        formats: &[],
        numerics: Numerics::Exact,
        rank,
        lifted: false,
    }
}

const fn op(brick: &'static str, args: &'static [Pat], bind: &'static str, export: bool) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export,
    }
}

const X: Pat = Pat::Any("x");
const Y: Pat = Pat::Any("y");
const P_EMBED: Pat = op("t_embed", &[X], "embed", false);
const P_NORM: Pat = op("t_norm", &[X], "norm", false);
const P_LINEAR: Pat = op("t_linear", &[X], "linear", false);
const P_GLU: Pat = op("t_glu", &[X, Y], "glu", false);
const P_ADD: Pat = op("t_add", &[X, Y], "add", false);
const P_FFN: Pat = op(
    "t_linear",
    &[op(
        "t_glu",
        &[
            op("t_linear", &[X], "gate", false),
            op("t_linear", &[X], "up", false),
        ],
        "glu",
        false,
    )],
    "down",
    false,
);
const P_NORM_LEAD: Pat = op(
    "t_norm",
    &[Pat::Opt(&op(
        "t_add",
        &[Pat::Any("a"), Pat::Any("b")],
        "add",
        true,
    ))],
    "norm",
    false,
);
const P_FAN: Pat = Pat::Fan("t_linear");
const P_CHAIN: Pat = op(
    "t_linear",
    &[op("t_linear", &[X], "first", false)],
    "second",
    false,
);

pub static K_EMBED: TK = TK {
    id: "k_embed",
    decl: &decl(&P_EMBED, 0),
    one_only: false,
};
pub static K_NORM: TK = TK {
    id: "k_norm",
    decl: &decl(&P_NORM, 0),
    one_only: false,
};
pub static K_LINEAR: TK = TK {
    id: "k_linear",
    decl: &decl(&P_LINEAR, 0),
    one_only: false,
};
pub static K_LINEAR_B: TK = TK {
    id: "k_linear_b",
    decl: &decl(&P_LINEAR, 0),
    one_only: false,
};
pub static K_GLU: TK = TK {
    id: "k_glu",
    decl: &decl(&P_GLU, 0),
    one_only: false,
};
pub static K_ADD: TK = TK {
    id: "k_add",
    decl: &decl(&P_ADD, 0),
    one_only: false,
};
pub static K_FFN: TK = TK {
    id: "k_ffn",
    decl: &decl(&P_FFN, 10),
    one_only: false,
};
pub static K_FFN_ONE: TK = TK {
    id: "k_ffn_one",
    decl: &decl(&P_FFN, 20),
    one_only: true,
};
pub static K_NORM_LEAD: TK = TK {
    id: "k_norm_lead",
    decl: &decl(&P_NORM_LEAD, 5),
    one_only: false,
};
pub static K_FAN: TK = TK {
    id: "k_fan",
    decl: &decl(&P_FAN, 3),
    one_only: false,
};

pub static K_CHAIN: TK = TK {
    id: "k_chain",
    decl: &decl(&P_CHAIN, 5),
    one_only: false,
};

/// The single-node kernels.
pub fn singles() -> Vec<&'static dyn Kernel> {
    vec![&K_EMBED, &K_NORM, &K_LINEAR, &K_GLU, &K_ADD]
}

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

pub fn cx(g: &Graph, t: TBucket) -> SelectCx<'_> {
    SelectCx {
        g,
        class: class(t),
        numerics: Numerics::Exact,
        backend: Backend::Burn,
        caps: None,
    }
}

/// Steps as (kernel id, match nodes in match order).
pub fn shape(steps: &[Step]) -> Vec<(&'static str, Vec<NodeId>)> {
    steps
        .iter()
        .map(|s| (s.kernel.id(), s.m.nodes.iter().map(|n| n.id).collect()))
        .collect()
}

/// A step of `k` whose match nodes are `ids` (root first).
pub fn step(k: &'static TK, ids: &[NodeId]) -> Step {
    Step {
        kernel: k,
        m: Match {
            root: ids[0],
            nodes: ids
                .iter()
                .map(|&id| konyok_ir::MNode {
                    bind: "n",
                    id,
                    export: false,
                })
                .collect(),
            vals: vec![],
        },
    }
}

/// The singles tiling of `ffn()`: step `i` = node `i`.
pub fn ffn_singles() -> Vec<Step> {
    let ks: [&'static TK; 8] = [
        &K_EMBED, &K_NORM, &K_LINEAR, &K_LINEAR, &K_GLU, &K_LINEAR, &K_ADD, &K_NORM,
    ];
    ks.iter()
        .enumerate()
        .map(|(i, k)| step(k, &[i as NodeId]))
        .collect()
}

/// A plan of `steps` with nothing prepared.
pub fn plan(steps: Vec<Step>, t: TBucket) -> konyok_plan::plan::Plan {
    konyok_plan::plan::Plan {
        class: class(t),
        steps,
        preps: vec![],
        arena: Default::default(),
        decl: Default::default(),
        bytes: Default::default(),
    }
}

/// A launch; `bufs` = (buffer, offset, written).
pub fn launch(
    name: &str,
    bufs: &[(konyok_ir::BufId, u64, bool)],
    params: &[u64],
    grid: [u32; 3],
) -> konyok_ir::Launch {
    konyok_ir::Launch {
        name: name.into(),
        pso: 0,
        bufs: bufs
            .iter()
            .map(|&(id, off, _)| konyok_ir::BufRef { id, off, len: 64 })
            .collect(),
        writes: bufs
            .iter()
            .enumerate()
            .filter(|(_, b)| b.2)
            .map(|(i, _)| 1u32 << i)
            .sum(),
        params: params.iter().copied().collect(),
        grid,
        threads: 32,
    }
}

/// A recorded dispatch.
pub fn recd(
    name: &str,
    bufs: &[u32],
    params: &[u64],
    grid: [u32; 3],
) -> konyok_plan::tracecmp::Rec {
    konyok_plan::tracecmp::Rec {
        name: name.into(),
        grid,
        threads: 32,
        params: params.to_vec(),
        bufs: bufs.to_vec(),
    }
}
