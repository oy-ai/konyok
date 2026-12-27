// SPDX-License-Identifier: Apache-2.0

//! CONTRACT D5 (O; H tasks never edit this file). The seams of the lifted composites (`src/f/`):
//! the parts each lift prepares (the fields of today's `Ffn`, `AttnBlock`, `GdnBlock`, `MoeFfn`
//! in `plugins/konyok-model-qwen35/src/{layers,moe}.rs` at `4c1df10`), the patterns they match, and
//! the lead linear of each (`Kernel::lead`, [`lead_of`]).
//!
//! Patterns follow the graphs of `models/{toyllama,qwen3,qwen35,qwen35moe}.mdf.yaml`; a bind name
//! is the role of the node in today's struct. State effects have no value edge (`kv_append` →
//! `attend`), so attention is two lifts: [`P_ATTN_KV`] (k and v: projections, norm, rope, KvQ8
//! rounding, append) and [`P_ATTN_GATED`] / [`P_ATTN`] (q, attention over the cache, gate, `wo`);
//! the tiler orders their steps by largest node, so the append runs first. The q+k pair launches
//! (`norm_rope_heads_pair{,_kv}`) therefore do not run in M2a (bit-identical to the single
//! launches; M3 threads state as values).

use crate::eager::lightops::NormWeight;
use burn::tensor::Tensor;
use konyok_attn::rope::RopeParams;
use konyok_attn::{AttentionKernel, AttnParams};
use konyok_core::SharedBytes;
use konyok_gdn::{GateGemv, GdnKernel, GdnShape, ShortConvKernel};
use konyok_graph::Linear;
use konyok_graph::RmsNorm;
use konyok_ir::Pat;
use konyok_ir::ty::{Graph, NodeId, ValId};
use konyok_quant::{QMatmulKernel, QuantFormat};
use std::sync::Arc;

/// A selected kernel plugin (`layers.rs::Kernel`; `Debug` prints its id).
pub struct Kernel<T: ?Sized + 'static>(pub &'static T);

impl<T: ?Sized + konyok_core::Plugin> std::fmt::Debug for Kernel<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.id())
    }
}

impl<T: ?Sized> Clone for Kernel<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ?Sized> Copy for Kernel<T> {}

/// `down(silu(gate(x)) · up(x))` (`layers.rs::Ffn`). Lift F02.
#[derive(Debug)]
pub struct FfnParts {
    pub gate: Arc<Linear>,
    pub up: Arc<Linear>,
    pub down: Arc<Linear>,
}

/// `layers.rs::KvQ8` (impl: F04 `f/kv_q8.rs`).
#[derive(Debug, Clone)]
pub struct KvQ8 {
    pub rot_k: Option<Tensor<2>>,
    pub rot_v: Option<Tensor<2>>,
}

/// Gated or plain attention (`layers.rs::AttnBlock`). Lifts F03 (q side) and the k/v side of
/// [`P_ATTN_KV`] use the fields they need (`wq`, `wo`, `q_norm` resp. `wk`, `wv`, `k_norm`,
/// `kv_q8`); the others are `None`.
#[derive(Debug)]
pub struct AttnParts {
    pub wq: Option<Arc<Linear>>,
    pub wk: Option<Arc<Linear>>,
    pub wv: Option<Arc<Linear>>,
    pub wo: Option<Arc<Linear>>,
    pub q_norm: Option<NormWeight>,
    pub k_norm: Option<NormWeight>,
    pub rope: RopeParams,
    pub params: AttnParams,
    pub kernel: Kernel<dyn AttentionKernel>,
    pub eps: f32,
    pub gated: bool,
    pub kv_q8: Option<KvQ8>,
}

/// Where the fused GDN decode gets its raw gates (`layers.rs::GateSrc`).
#[allow(missing_debug_implementations)]
#[derive(Clone, Copy)]
pub enum GateSrc<'a> {
    Raw(&'a Tensor<2>, &'a Tensor<2>),
    Gemv(&'a GateGemv),
}

/// Gated DeltaNet (`layers.rs::GdnBlock`). Lifts F06–F09.
#[derive(Debug)]
pub struct GdnParts {
    pub wqkv: Arc<Linear>,
    pub wgate: Arc<Linear>,
    pub wbeta: Arc<Linear>,
    pub walpha: Arc<Linear>,
    pub ssm_out: Arc<Linear>,
    pub conv_w: Tensor<2>,
    pub dt_bias: Tensor<1>,
    pub a: Tensor<1>,
    pub ssm_norm: NormWeight,
    pub shape: GdnShape,
    pub gdn: Kernel<dyn GdnKernel>,
    pub conv: Kernel<dyn ShortConvKernel>,
    pub eps: f32,
}

/// One projection of every expert (`moe.rs::ExpertBank`; impl: F13 `f/bank.rs`).
pub struct ExpertBank {
    pub name: String,
    pub format: &'static dyn QuantFormat,
    pub n_expert: usize,
    pub rows: usize,
    pub cols: usize,
    pub host: SharedBytes,
    pub kernel: &'static dyn QMatmulKernel,
    #[allow(dead_code)]
    pub dev: DevBank,
}

konyok_backend::with_cube! {
    pub type DevBank = Option<konyok_quant::cube::moe::DeviceBank>;
}
konyok_backend::without_cube! {
    pub type DevBank = ();
}

impl std::fmt::Debug for ExpertBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ExpertBank({} {}x{}x{} {})",
            self.name,
            self.n_expert,
            self.rows,
            self.cols,
            self.format.id()
        )
    }
}

/// The MoE FFN of one layer (`moe.rs::MoeFfn`). Lifts F10–F12.
#[derive(Debug)]
pub struct MoeParts {
    pub router: Arc<Linear>,
    pub up: Arc<ExpertBank>,
    pub gate: Arc<ExpertBank>,
    pub down: Arc<ExpertBank>,
    pub n_used: usize,
    pub norm_w: bool,
    pub w_scale: f32,
    /// The shared expert and its gate linear (`ffn_gate_inp_shexp`).
    pub shared: Option<(FfnParts, Arc<Linear>)>,
}

const fn op(brick: &'static str, args: &'static [Pat], bind: &'static str) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export: false,
    }
}

const H: Pat = Pat::Any("h");

/// The optional exported residual `add(a, b)`: bind `add`, export (it is the next residual).
const OPTIONAL_RESIDUAL: Pat = Pat::Op {
    brick: "add",
    args: &[Pat::Any("a"), Pat::Any("b")],
    bind: "add",
    export: true,
};

/// F01: `rms_norm(add?(a, b))`, the sum exported (it is the next residual).
pub const P_NORM_LEAD: Pat = op("rms_norm", &[Pat::Opt(&OPTIONAL_RESIDUAL)], "norm");

/// F02: `linear(glu(linear(x), linear(x)))`; lead `up`.
pub const P_FFN: Pat = op(
    "linear",
    &[op(
        "glu",
        &[op("linear", &[H], "gate"), op("linear", &[H], "up")],
        "glu",
    )],
    "down",
);

/// `rope(rms_norm(view(linear(h))))` on the q side, lead `q_rope`; the pos input stays
/// [`Pat::Rest`] (see [`Q_CHAIN`]).
const QUERY_ROPE: Pat = op(
    "rope",
    &[
        op(
            "rms_norm",
            &[op("view", &[op("linear", &[H], "wq")], "q_view")],
            "q_norm",
        ),
        Pat::Rest,
    ],
    "q_rope",
);

/// The q chain `attend(rope(rms_norm(view(linear(h)))))`. 3v (V14-09 prep, m3v decision 5):
/// `rope` and `attend` take further inputs through [`Pat::Rest`] (`rope(q, pos)`; `attend(q, lim)`
/// with `span: true`), unbound: a lift reads them from the matched node's `ins` and its `guard`
/// declines what it does not handle (the M2a lifts: any extra input until V12-17 / V12-18). A graph
/// without them matches exactly as before.
const Q_CHAIN: Pat = op("attend", &[QUERY_ROPE, Pat::Rest], "attend");

/// F03: gated attention, q side: `linear(gate(attend(rope(rms_norm(view(linear(h))))),
/// view(qg)))`; lead `wq`.
pub const P_ATTN_GATED: Pat = op(
    "linear",
    &[op(
        "gate",
        &[Q_CHAIN, op("view", &[Pat::Any("qg")], "g_view")],
        "gate",
    )],
    "wo",
);

/// F03: plain attention (qwen3, toyllama), q side: `linear(attend(rope(rms_norm(view(linear(h))))))`.
pub const P_ATTN: Pat = op("linear", &[Q_CHAIN], "wo");

/// F03: the k/v side: `kv_append(rope(rms_norm(view(linear(h)))), view(linear(h)))`; lead `wk`.
/// 3v: the k `rope` takes a pos input through [`Pat::Rest`] (see `Q_CHAIN`).
pub const P_ATTN_KV: Pat = op(
    "kv_append",
    &[
        op(
            "rope",
            &[
                op(
                    "rms_norm",
                    &[op("view", &[op("linear", &[H], "wk")], "k_view")],
                    "k_norm",
                ),
                Pat::Rest,
            ],
            "k_rope",
        ),
        op("view", &[op("linear", &[H], "wv")], "v_view"),
    ],
    "kv_append",
);

/// The fused q + k/v attend: `attend(QUERY_ROPE, P_ATTN_KV, Rest)`; shared by [`P_ATTN_NRK`] and
/// [`P_ATTN_NRK_PLAIN`].
const PAIR_ATTEND: Pat = op("attend", &[QUERY_ROPE, P_ATTN_KV, Pat::Rest], "attend");

/// T02-q35-wire (O (c) 2026-12-09): the gated attention block as ONE match,
/// [`P_ATTN_GATED`] with the attend's second input spelled out as [`P_ATTN_KV`] (the kv_append's
/// `ver` output, M4-C0b), so the q norm + rope and the k norm + rope + KV append of one block are
/// one lift's (`f/attn_nrk.rs`, the plugin's fused `norm_rope_heads_pair_kv`); lead `wq`. Rooted
/// at `wo`: the tiler visits it before any lower node. `h` binds the one input of the three
/// projections; the ropes' extra inputs (`pos`) stay [`Pat::Rest`], so their equality, the rope
/// kinds and the head-dim limits are the lift's `guard` (`f::nrk::pair`), not the pattern's.
pub const P_ATTN_NRK: Pat = op(
    "linear",
    &[op(
        "gate",
        &[PAIR_ATTEND, op("view", &[Pat::Any("qg")], "g_view")],
        "gate",
    )],
    "wo",
);

/// T02-q3-wire (konyok-mdf-gap.md fix 2): [`P_ATTN_NRK`] without the output gate (qwen3, the
/// embed rows): `linear(attend(rope(rms_norm(view(linear(h)))), kv_append(..)))`, rooted at `wo`;
/// the same lift (`f/attn_nrk.rs`, `gated = false`).
pub const P_ATTN_NRK_PLAIN: Pat = op("linear", &[PAIR_ATTEND], "wo");

/// F06: the GDN block: `linear(gate(rms_norm(gdn(short_conv(linear(h)), linear(h),
/// linear(h))), linear(h)))`; lead `wqkv`.
pub const P_GDN: Pat = op(
    "linear",
    &[op(
        "gate",
        &[
            op(
                "rms_norm",
                &[op(
                    "gdn",
                    &[
                        op("short_conv", &[op("linear", &[H], "wqkv")], "conv"),
                        op("linear", &[H], "walpha"),
                        op("linear", &[H], "wbeta"),
                    ],
                    "gdn",
                )],
                "ssm_norm",
            ),
            op("linear", &[H], "wgate"),
        ],
        "gate",
    )],
    "ssm_out",
);

const S: Pat = Pat::Any("s");

/// The routed experts: `combine(linear_id(glu(linear_id(p, route(linear(p))), linear_id(p, s)),
/// s), s)`.
const MOE_CORE: Pat = op(
    "combine",
    &[
        op(
            "linear_id",
            &[
                op(
                    "glu",
                    &[
                        op(
                            "linear_id",
                            &[H, op("route", &[op("linear", &[H], "router")], "route")],
                            "gate",
                        ),
                        op("linear_id", &[H, S], "up"),
                    ],
                    "glu",
                ),
                S,
            ],
            "down",
        ),
        S,
    ],
    "combine",
);

/// F10: MoE without a shared expert: `id(<routed experts>)`; lead `router`.
pub const P_MOE: Pat = op("id", &[MOE_CORE], "out");

/// F10: MoE with the sigmoid-gated shared expert: `add(<routed experts>,
/// gate(linear(glu(linear(p), linear(p))), linear(p)))`; lead `router`.
pub const P_MOE_SHARED: Pat = op(
    "add",
    &[
        MOE_CORE,
        op(
            "gate",
            &[
                op(
                    "linear",
                    &[op(
                        "glu",
                        &[op("linear", &[H], "sh_gate"), op("linear", &[H], "sh_up")],
                        "sh_glu",
                    )],
                    "sh_down",
                ),
                op("linear", &[H], "sh_gate_inp"),
            ],
            "sh_out",
        ),
    ],
    "out",
);

/// F14: the head: `linear(rms_norm(select_rows(add?(a, b))))`.
pub const P_HEAD: Pat = op(
    "linear",
    &[op(
        "rms_norm",
        &[op("select_rows", &[Pat::Opt(&OPTIONAL_RESIDUAL)], "select")],
        "norm",
    )],
    "output",
);

/// The lead linear of a value: the linear reading `v` that a lift transforms its input for first
/// (the norm before it memoises that transform, F01). Among the `linear` readers of `v`, the
/// lowest node id, except that a linear feeding a `glu` as its first input defers to the glu's
/// second input (llama.cpp runs `up` before `gate`): wq, wqkv, up, the router.
pub fn lead_of(g: &Graph, v: ValId) -> Option<NodeId> {
    let readers = |x: ValId| {
        g.nodes
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.ins.contains(&x))
            .map(|(i, n)| (i as NodeId, n))
    };
    let (first, n) = readers(v).find(|(_, n)| n.op == "linear")?;
    let out = *n.outs.first()?;
    for (_, glu) in readers(out).filter(|(_, r)| r.op == "glu") {
        if glu.ins.first() == Some(&out)
            && let Some(&up) = glu.ins.get(1)
            && let Some(src) = g.vals.get(up as usize).and_then(|x| x.src)
            && g.nodes
                .get(src as usize)
                .is_some_and(|s| s.op == "linear" && s.ins.first() == Some(&v))
        {
            return Some(src);
        }
    }
    Some(first)
}

/// `norm` over a fixed width: `rms_norm(x, eps/n) · n^-½` (the fork's `build_gdn_l2_norm`; the
/// constant weight carries the `ggml_scale` so the op order is the fork's). `dy:lib.rs:368–377`.
#[allow(dead_code)]
pub(crate) fn l2_norm_block(
    n: usize,
    device: &burn::tensor::Device,
) -> konyok_core::Result<RmsNorm> {
    const L2_EPS: f32 = 1e-6;
    let nf = n as f32;
    let w = vec![1.0f32 / nf.sqrt(); n];
    RmsNorm::new(
        Tensor::from_data(burn::tensor::TensorData::new(w, [n]), device),
        f64::from(L2_EPS / nf),
    )
}

/// gemma4 attention (`g4 Layer`, attention part). The k/v lift fills `attn_norm`, `wk`, `wv`,
/// `k_norm`, `v_norm`; the q lift `wq`, `wo`, `q_norm`.
#[derive(Debug)]
pub struct QknParts {
    pub attn_norm: Option<RmsNorm>,
    pub wq: Option<Arc<Linear>>,
    pub wk: Option<Arc<Linear>>,
    pub wv: Option<Arc<Linear>>,
    pub wo: Option<Arc<Linear>>,
    pub q_norm: Option<RmsNorm>,
    pub k_norm: Option<RmsNorm>,
    pub v_norm: Option<RmsNorm>,
    pub rope: crate::f::prop_rope::Rope,
    pub attn: AttnParams,
    pub window: Option<usize>,
    pub kernel: Kernel<dyn AttentionKernel>,
}

/// `norm(o) + x` (`attn_out`), or `(norm(f) + a) · out_scale` (`l_out`); `g4 stack`.
#[derive(Debug)]
pub struct PostnormParts {
    pub norm: RmsNorm,
    pub out_scale: Option<f32>,
    pub tap: &'static str,
}

/// gemma4's dense GeGLU MLP (`g4 Layer::{ffn_norm, mlp}`, `MoeBlock::post_norm_1`).
#[derive(Debug)]
pub struct GluFfnParts {
    pub ffn_norm: RmsNorm,
    pub mlp: konyok_graph::GluFfn,
    pub post: Option<RmsNorm>,
}

/// `softcap(output(output_norm(x)))`.
#[derive(Debug)]
pub struct CappedHeadParts {
    pub output_norm: RmsNorm,
    pub output: Arc<Linear>,
    pub cap: f32,
}

/// gemma4's MoE half (`g4 MoeBlock` without `post_norm_1`).
#[derive(Debug)]
pub struct GegluMoeParts {
    pub router: Vec<f32>,
    pub router_scale: Vec<f32>,
    pub pre_norm_2: RmsNorm,
    pub post_norm_2: RmsNorm,
    pub experts: crate::f::expert_rows::Experts,
    pub dev: crate::f::geglu_moe_dev::DevMoe,
    pub eps: f32,
}

/// dory attention (`dy Mixer::Attn` + `Norms`), split like [`QknParts`].
#[derive(Debug)]
pub struct NgptAttnParts {
    pub wq: Option<Arc<Linear>>,
    pub wk: Option<Arc<Linear>>,
    pub wv: Option<Arc<Linear>>,
    pub wo: Option<Arc<Linear>>,
    pub wgate: Option<Arc<Linear>>,
    pub q_scale: Option<Tensor<4>>,
    pub gate_scale: Option<Tensor<1>>,
    pub sliding: Option<usize>,
    pub rope: RopeParams,
    pub attn: AttnParams,
    pub kernel: Kernel<dyn AttentionKernel>,
    pub head: RmsNorm,
    pub q: Option<RmsNorm>,
}

/// dory MLP (`dy Mixer::Mlp`, `Norms::ff`).
#[derive(Debug)]
pub struct NgptMlpParts {
    pub gate: Arc<Linear>,
    pub up: Arc<Linear>,
    pub down: Arc<Linear>,
    pub gate_scale: Tensor<1>,
    pub up_scale: Tensor<1>,
    pub ff: RmsNorm,
}

/// dory residual (`dy Layer::alpha`, `Norms::embd`); `renorm`: the loop end's extra norm.
#[derive(Debug)]
pub struct NgptResParts {
    pub alpha: Tensor<1>,
    pub embd: RmsNorm,
    pub renorm: bool,
}

/// dory glue: the loop re-injection (`embd`) or the head (`output`, `output_scale`).
#[derive(Debug)]
pub struct NgptGlueParts {
    pub embd: Option<RmsNorm>,
    pub output: Option<Arc<Linear>>,
    pub output_scale: Option<Tensor<1>>,
}

/// M4-C0b: the inputs of an `attend` after its query are an optional version value `ids[1]` (the
/// `kv_append ver: true` output on its state) and, with `span`, a last `lim`; no idx / rows.
pub fn attend_rest_ok(g: &Graph, n: &konyok_ir::Node, span: bool) -> bool {
    n.ins.len() == 1 + usize::from(attend_has_version(g, n)) + usize::from(span)
}

/// Whether the input right after an `attend`'s query is a version value (`ids[1]`, the
/// `kv_append ver: true` output).
pub fn attend_has_version(g: &Graph, n: &konyok_ir::Node) -> bool {
    n.ins.get(1).is_some_and(|&v| {
        g.vals.get(v as usize).is_some_and(|x| {
            x.ty.kind == konyok_ir::VKind::Ids && x.ty.dims[..] == [konyok_ir::Dim::C(1)]
        })
    })
}

/// M4-C0b: the version value of a `kv_append` (`ver: true`): the rows held after the call,
/// summed over its sequences (the brick's).
pub fn kv_version(seqs: &[konyok_ir::ty::SeqRows]) -> u32 {
    seqs.iter().fold(0u32, |h, s| {
        h.saturating_add(u32::try_from(s.pos0 + s.rows.len()).unwrap_or(u32::MAX))
    })
}

/// The k and v values an `attend` reads in a cache-free (training) call: the inputs of the
/// `kv_append` on its state.
pub fn kv_inputs(g: &Graph, attend: NodeId) -> Option<(ValId, ValId)> {
    let s = g.nodes.get(attend as usize)?.state?;
    let ap = g
        .nodes
        .iter()
        .find(|n| n.op == "kv_append" && n.state == Some(s))?;
    Some((*ap.ins.first()?, *ap.ins.get(1)?))
}

const fn ex(brick: &'static str, args: &'static [Pat], bind: &'static str) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export: true,
    }
}

const G4_K: Pat = op(
    "view",
    &[op(
        "linear",
        &[ex("rms_norm", &[Pat::Any("x")], "attn_norm")],
        "wk",
    )],
    "k_view",
);

const G4_KR: Pat = op("rope", &[op("rms_norm", &[G4_K], "k_norm")], "k_rope");

/// GM3: gemma4 k/v side, `kv_append(rope(rms_norm(view(linear(rms_norm·(x))))),
/// rms_norm(view(linear(h))))`; guard: `h` is `attn_norm`'s output. Lead `wk`.
pub const P_QKN_KV: Pat = op(
    "kv_append",
    &[
        G4_KR,
        op(
            "rms_norm",
            &[op("view", &[op("linear", &[H], "wv")], "v_view")],
            "v_norm",
        ),
    ],
    "kv_append",
);

/// GM3: a full layer without `attn_v` (V is the raw K): `kv_append(<k side>, rms_norm(k3))`;
/// guard: `k3` is `k_view`'s output.
pub const P_QKN_KV_TIED: Pat = op(
    "kv_append",
    &[G4_KR, op("rms_norm", &[Pat::Any("k3")], "v_norm")],
    "kv_append",
);

/// GM4: gemma4 q side, `linear(attend(rope(rms_norm(view(linear(h))))))`; guard: `attend` has
/// `scale`. Lead `wq`. 3v (V14-09 prep): `attend(q, lim)` with `span: true` (gemma4v's non-causal
/// image span) matches through `Q_CHAIN`'s [`Pat::Rest`]; f_qkn_attn turns lim into
/// `MaskSpec::until`. A `rope(q, pos)` is declined (gemma4 positions are sequential text ones).
pub const P_QKN_ATTN: Pat = op("linear", &[Q_CHAIN], "wo");

/// GM5: `add(x, rms_norm(o))` (`attn_out`; a layer end without `out_scale`).
pub const P_POSTNORM_ADD: Pat = op(
    "add",
    &[Pat::Any("x"), op("rms_norm", &[Pat::Any("o")], "norm")],
    "add",
);

/// GM5: `scale(add(a, rms_norm(f)))` (`l_out`); guard: `scale.over == 1`.
pub const P_POSTNORM_OUT: Pat = op("scale", &[P_POSTNORM_ADD], "l_out");

/// GM6: `linear(glu(linear(rms_norm(a)), linear(n)))`; guard: `glu.fn` is `geglu` or
/// `geglu_tanh`, `n` is `ffn_norm`'s output. Lead `gate`.
pub const P_GLU_FFN: Pat = op(
    "linear",
    &[op(
        "glu",
        &[
            op(
                "linear",
                &[op("rms_norm", &[Pat::Any("a")], "ffn_norm")],
                "gate",
            ),
            op("linear", &[Pat::Any("n")], "up"),
        ],
        "glu",
    )],
    "down",
);

/// GM6: a MoE layer's MLP, `rms_norm(<P_GLU_FFN>)` (`post_norm_1`).
pub const P_GLU_FFN_POST: Pat = op("rms_norm", &[P_GLU_FFN], "post");

const G4_SEL: Pat = op(
    "route",
    &[op(
        "linear",
        &[op(
            "scale",
            &[op("rms_norm", &[Pat::Any("a")], "rn")],
            "router_scale",
        )],
        "router",
    )],
    "route",
);

const G4_XIN: Pat = op("rms_norm", &[Pat::Any("a")], "pre");

/// `add(m1, rms_norm(combine(linear_id(<glu>, s), s)))`.
macro_rules! g4_moe {
    ($glu:expr) => {
        op(
            "add",
            &[
                Pat::Any("m1"),
                op(
                    "rms_norm",
                    &[op(
                        "combine",
                        &[op("linear_id", &[$glu, S], "down"), S],
                        "combine",
                    )],
                    "post",
                ),
            ],
            "sum",
        )
    };
}

/// GM7: `add(m1, rms_norm(combine(linear_id(glu(linear_id(rms_norm(a), route(linear(scale(
/// rms_norm(a)))))), s), s)))` with the merged `gate_up` (`glu.merged`); guard: `s` is the
/// route's output. Rank 13 (wins the `add` over [`P_POSTNORM_ADD`]). Lead `router`.
pub const P_GEGLU_MOE: Pat = g4_moe!(op(
    "glu",
    &[op("linear_id", &[G4_XIN, G4_SEL], "gate_up")],
    "glu",
));

/// GM7: [`P_GEGLU_MOE`] with split gate and up: `glu(linear_id(xin, route(..)), linear_id(xin,
/// s))`; guard also: `xin` is `pre`'s output.
pub const P_GEGLU_MOE_SPLIT: Pat = g4_moe!(op(
    "glu",
    &[
        op("linear_id", &[G4_XIN, G4_SEL], "gate"),
        op("linear_id", &[Pat::Any("xin"), S], "up"),
    ],
    "glu",
));

/// GM9: `softcap(linear(rms_norm(xs)))`. Rank 25. Lead `output`.
pub const P_CAPPED_HEAD: Pat = op(
    "softcap",
    &[op(
        "linear",
        &[op("rms_norm", &[Pat::Any("xs")], "output_norm")],
        "output",
    )],
    "softcap",
);

/// DY1: dory k/v side, `kv_append(l2_norm(rope(view(linear(x)))), view(linear(x)))`; guard:
/// `l2_norm.mode == add`. Lead `wk`.
pub const P_NGPT_KV: Pat = op(
    "kv_append",
    &[
        op(
            "l2_norm",
            &[op(
                "rope",
                &[op(
                    "view",
                    &[op("linear", &[Pat::Any("x")], "wk")],
                    "k_view",
                )],
                "k_rope",
            )],
            "k_norm",
        ),
        op("view", &[op("linear", &[Pat::Any("x")], "wv")], "v_view"),
    ],
    "kv_append",
);

/// The Dory query chain `scale(l2_norm(rope(view(linear(x)))))`, lead `qk_scale`: shared by
/// [`P_NGPT_ATTN`] and [`P_NGPT_NRK`].
const DORY_QUERY_SCALE: Pat = op(
    "scale",
    &[op(
        "l2_norm",
        &[op(
            "rope",
            &[op(
                "view",
                &[op("linear", &[Pat::Any("x")], "wq")],
                "q_view",
            )],
            "q_rope",
        )],
        "q_norm",
    )],
    "qk_scale",
);

/// The Dory gate chain `view(scale(linear(x)))`, lead `g_view`: shared by [`P_NGPT_ATTN`] and
/// [`P_NGPT_NRK`].
const DORY_GATE_VIEW: Pat = op(
    "view",
    &[op(
        "scale",
        &[op("linear", &[Pat::Any("x")], "wgate")],
        "gate_scale",
    )],
    "g_view",
);

/// DY2: dory q side, `linear(l2_norm(gate(attend(scale(l2_norm(rope(view(linear(x)))))),
/// view(scale(linear(x))))))`. Lead `wq`.
pub const P_NGPT_ATTN: Pat = op(
    "linear",
    &[op(
        "l2_norm",
        &[op(
            "gate",
            &[
                op("attend", &[DORY_QUERY_SCALE, Pat::Rest], "attend"),
                DORY_GATE_VIEW,
            ],
            "gate",
        )],
        "o_norm",
    )],
    "wo",
);

/// DY-nrk: the whole dory attention block as one match, [`P_NGPT_ATTN`] with the attend's second
/// input spelled out as [`P_NGPT_KV`] (the kv_append's `ver`), so q and k norm + rope run as the
/// plugin's pair launch and the four projections as one `forward_many`. Lead `wq`.
pub const P_NGPT_NRK: Pat = op(
    "linear",
    &[op(
        "l2_norm",
        &[op(
            "gate",
            &[
                op(
                    "attend",
                    &[DORY_QUERY_SCALE, P_NGPT_KV, Pat::Rest],
                    "attend",
                ),
                DORY_GATE_VIEW,
            ],
            "gate",
        )],
        "o_norm",
    )],
    "wo",
);

/// DY3: dory MLP, `linear(l2_norm(glu(scale(linear(x)), scale(linear(x)))))`. Lead `gate`.
pub const P_NGPT_MLP: Pat = op(
    "linear",
    &[op(
        "l2_norm",
        &[op(
            "glu",
            &[
                op(
                    "scale",
                    &[op("linear", &[Pat::Any("x")], "gate")],
                    "gate_scale",
                ),
                op("scale", &[op("linear", &[Pat::Any("x")], "up")], "up_scale"),
            ],
            "glu",
        )],
        "norm",
    )],
    "down",
);

const NGPT_LERP: Pat = op(
    "lerp",
    &[
        op("l2_norm", &[Pat::Any("x")], "a"),
        op("l2_norm", &[Pat::Any("f")], "b"),
    ],
    "alpha",
);

/// DY4: the residual, `l2_norm(lerp(l2_norm(x), l2_norm(f)))` (tap `l_out`).
pub const P_NGPT_RES: Pat = op("l2_norm", &[NGPT_LERP], "l_out");

/// DY4: the loop end, `l2_norm(l2_norm(lerp(..)))`. Rank 13.
pub const P_NGPT_RES_END: Pat = op("l2_norm", &[op("l2_norm", &[NGPT_LERP], "y")], "l_out");

/// DY5: the loop re-injection, `l2_norm(add(x, h))`.
pub const P_NGPT_REINJECT: Pat = op(
    "l2_norm",
    &[op("add", &[Pat::Any("x"), Pat::Any("h")], "add")],
    "norm",
);

/// DY5: the head, `scale(linear(xs))`. Rank 25. Lead `output`.
pub const P_NGPT_HEAD: Pat = op(
    "scale",
    &[op("linear", &[Pat::Any("xs")], "output")],
    "output_scale",
);
