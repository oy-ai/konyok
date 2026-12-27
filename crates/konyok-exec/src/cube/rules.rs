// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O, konyok M4-C4;  §3.1 C4, §3.2 R01–R62). The Cube rules of 4a:
//! per rule its pattern constant over the HOISTED graph (`konyok_ir::lower::hoist_transforms`: a
//! transformed linear reads an explicit `hadamard` node; attention threads the KV state as the
//! `ver` value of `kv_append`, M4-C0b), its rank and its numerics; [`cube_rule!`], which a T-R file
//! (`src/c/<stem>.rs`, kernel id `c_<stem>`) invokes; [`RulePrep`], the load-time state every rule
//! keeps; and [`launch`], the one way a rule emits (the seam of `cube/seam.rs`).
//!
//! Splits: **C4a** the qwen family (R01–R38), **C4b** gemma4 + dory and the ends (R39–R43);
//! **C4c** (after M4-J0's fixtures) re-checks R44–R62 against the launchers J0 records: their
//! constants below are PROVISIONAL (the Metal twin's shape on Vulkan / CUDA).
//!
//! Ranks (higher wins in `tile`): a rule outranks every rule whose pattern is a sub-pattern of its
//! own, so a fusion wins over its parts: [`R_SINGLE`] one brick, [`R_PAIR`] two, [`R_CHAIN`] three
//! or more, [`R_BLOCK`] a whole attention / GDN / MoE block. Until its keep-or-kill verdict an
//! incumbent's rule outranks the skeleton's Fast rule (`+ R_INCUMBENT`, §4.3), so `default` bits
//! do not move before X13. The islands (`burn.island`) rank below every rule.
//!
//! Numerics (M4-C6 reads them): [`Numerics::Exact`] for portable `#[cube]` kernels with a
//! deterministic order that a cube-cpu test shows bit-equal to their unfused chain; everything
//! that changes the order or the precision (half GEMMs, cmma, mmq, skinny, Q8 producers) is
//! [`Numerics::Fast`].

use crate::cube::CubeLoader;
use crate::eager::cx::{node, weight};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{Backend, BufId, BufRef, Encoder, Launch, LoadCx, Numerics, Prep};
use konyok_ir::{Graph, Match, Node, NodeId, Pat, ValId};
use konyok_mdf::resolved::TensorTy;
use konyok_quant::QuantFormat;

/// One brick.
pub const R_SINGLE: i32 = 10;
/// Two bricks.
pub const R_PAIR: i32 = 20;
/// Three or more bricks.
pub const R_CHAIN: i32 = 30;
/// A whole block (attention, GDN, MoE).
pub const R_BLOCK: i32 = 40;
/// Added to a hand kernel's rule until its keep-or-kill verdict (§4.3).
pub const R_INCUMBENT: i32 = 5;

/// The `KernelDecl` of a Cube rule.
pub const fn decl(
    pat: &'static Pat,
    rank: i32,
    numerics: Numerics,
    backend: Backend,
) -> konyok_ir::KernelDecl {
    konyok_ir::KernelDecl {
        pat,
        backend,
        formats: &[],
        numerics,
        rank,
        lifted: false,
    }
}

/// What a T-R file (`src/c/<stem>.rs`) imports: `use crate::cube::rules::prelude::*;`.
pub(crate) mod prelude {
    pub(crate) use crate::cube::CubeLoader;
    pub(crate) use crate::cube::rules;
    pub(crate) use crate::eager::cx::{bound, float, int, node, text, weight};
    pub(crate) use konyok_backend::DeviceKind;
    pub(crate) use konyok_core::{DType, Error, Result};
    pub(crate) use konyok_ir::kernel::{BufId, Encoder, LoadCx, Prep};
    pub(crate) use konyok_ir::{Dim, Match, SelectCx, TBucket, ValId};
    pub(crate) use konyok_kernel::launch::LaunchRegistry;
    pub(crate) use konyok_mdf::resolved::{AttrVal, Val};
    pub(crate) use konyok_quant::cube::kq::KqFmt;
}

/// The `accepts` of a rule whose every input is `F32` (the T-R default): a T-R file writes
/// `use crate::cube::rules::accepts_f32 as accepts;`.
pub(crate) fn accepts_f32<K>(
    _k: &K,
    _m: &konyok_ir::Match,
    _input: konyok_ir::ValId,
) -> &'static [crate::cube::Form] {
    &[crate::cube::Form::F32]
}

/// The `guard` of a rule whose `emit` does not launch yet: it takes no node, so the plan keeps the
/// next rule or the island. A finished rule replaces it with its own `guard`
/// (`use crate::cube::rules::not_ready as guard;` until then).
pub(crate) fn not_ready<K>(
    _k: &K,
    _m: &konyok_ir::Match,
    _context: &konyok_ir::SelectCx<'_>,
) -> bool {
    false
}

/// First line of a written `guard` whose `emit` does not launch yet (`if rules::EMIT_IS_STUB`,
/// return `false`): the rule takes no node, and its conditions stay for the task that adds the
/// launch and removes the line.
pub(crate) const EMIT_IS_STUB: bool = true;

/// What a Cube rule keeps from `prepare` (in `Prep`): its buffers by role and the launcher args
/// that do not depend on the step, so `emit` only adds the step's rows / positions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RulePrep {
    /// Buffers by role: the pattern's bind names for values (`BufId::Val`), `w.<bind>` for the
    /// weights (`CubeLoader::{words, dense, bank, signs, table}`), `scratch.<name>`.
    pub bufs: Vec<(&'static str, BufId)>,
    /// Per launcher id the args fixed at load (dims, attrs as `u32`, `f32::to_bits`), in the
    /// launcher header's order up to the first step-dependent arg.
    pub args: Vec<(&'static str, Vec<u32>)>,
    /// Per launcher id the knobs `Launcher::tune` picked at load (appended to the args).
    pub tuned: Vec<(&'static str, Vec<u32>)>,
}

impl RulePrep {
    /// The buffer of role `role`.
    pub fn buf(&self, role: &str) -> Result<BufId> {
        self.bufs
            .iter()
            .find(|(r, _)| *r == role)
            .map(|(_, b)| *b)
            .ok_or_else(|| Error::Internal(format!("rule prep: no buffer {role}")))
    }

    /// The load-time args of launcher `l` (empty when none).
    pub fn args_of(&self, l: &str) -> &[u32] {
        self.args
            .iter()
            .find(|(k, _)| *k == l)
            .map_or(&[], |(_, a)| a.as_slice())
    }

    /// The tuned knobs of launcher `l` (empty when none).
    pub fn tuned_of(&self, l: &str) -> &[u32] {
        self.tuned
            .iter()
            .find(|(k, _)| *k == l)
            .map_or(&[], |(_, a)| a.as_slice())
    }

    /// Into a `Prep`.
    pub fn into_prep(self) -> Prep {
        Prep(Box::new(self))
    }

    /// The `RulePrep` of a rule's `Prep`.
    pub fn of(p: &Prep) -> Result<&RulePrep> {
        p.0.downcast_ref::<RulePrep>()
            .ok_or_else(|| Error::Internal("cube rule: prep is not a RulePrep".into()))
    }

    /// A `Prep` over `bufs` with the load-time `args` of each launcher and no tuned knobs.
    pub fn untuned(bufs: Vec<(&'static str, BufId)>, args: Vec<(&'static str, Vec<u32>)>) -> Prep {
        let tuned = args
            .iter()
            .map(|(launcher, _)| (*launcher, Vec::new()))
            .collect();
        RulePrep { bufs, args, tuned }.into_prep()
    }

    /// The args of `launcher` for one step: its load-time args with `step` inserted at index
    /// `at` (nothing before it when there are fewer than `at`), then its tuned knobs.
    pub fn step_args(&self, launcher: &str, at: usize, step: u32) -> Vec<u32> {
        let fixed = self.args_of(launcher);
        let mut args = fixed.get(..at).unwrap_or_default().to_vec();
        args.push(step);
        args.extend_from_slice(fixed.get(at..).unwrap_or_default());
        args.extend_from_slice(self.tuned_of(launcher));
        args
    }
}

/// Emits one launch of launcher `l` with args `a` over `bufs` (the seam: `name` = launcher id,
/// `pso` = `Encoder::pso(l)`, `params` = `a`, `grid = [1, 1, 1]`, `threads = 0`; a `BufRef`
/// names the whole buffer: `off = 0`, `len = 0`, the executor binds by id). `writes`: bit `i`
/// set = `bufs[i]` is written (the launcher header's outputs are the trailing bufs).
pub fn launch(
    e: &mut dyn Encoder,
    l: &'static str,
    a: &[u32],
    bufs: &[BufId],
    writes: u32,
) -> Result<()> {
    let pso = e.pso(l)?;
    e.launch(Launch {
        name: l.to_string(),
        pso,
        bufs: bufs
            .iter()
            .map(|&id| BufRef { id, off: 0, len: 0 })
            .collect(),
        writes,
        params: a.iter().map(|&x| u64::from(x)).collect(),
        grid: [1, 1, 1],
        threads: 0,
    });
    Ok(())
}

/// Whether node `id` of `g` is a `linear` carrying its `w` weight; allocation-free, for a `guard`.
pub fn weighted_linear(g: &Graph, id: NodeId) -> bool {
    node(g, id)
        .is_ok_and(|found| found.op == "linear" && weight(found, "w").is_ok_and(|w| w.is_some()))
}

/// The value bound as `name` in `m`; allocation-free, for a `guard`.
pub fn bound(m: &Match, name: &str) -> Option<ValId> {
    m.vals.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
}

/// [`bound`] for a `prepare`: a missing binding is an error of rule `rule`.
pub fn bound_or(rule: &str, m: &Match, name: &str) -> Result<ValId> {
    bound(m, name).ok_or_else(|| Error::Internal(format!("{rule}: no `{name}` binding")))
}

/// Node `id` of `g` and the id of its `w` weight; a node without one is an error of rule `rule`.
pub fn node_weight<'g>(rule: &str, g: &'g Graph, id: NodeId) -> Result<(&'g Node, u32)> {
    let found = node(g, id)?;
    let w = weight(found, "w")?
        .ok_or_else(|| Error::Internal(format!("{rule}: node {} has no weight", found.name)))?;
    Ok((found, w))
}

/// The first output of node `from`; a node without one is an error of rule `rule`.
pub fn first_out(rule: &str, from: &Node) -> Result<ValId> {
    from.outs
        .first()
        .copied()
        .ok_or_else(|| Error::Internal(format!("{rule}: node {} has no output", from.name)))
}

/// The [`CubeLoader`] of `load`; any other load context is an error of rule `rule`.
pub fn loader<'l>(rule: &str, load: &'l mut LoadCx<'_>) -> Result<&'l mut CubeLoader> {
    load.x
        .downcast_mut::<CubeLoader>()
        .ok_or_else(|| Error::Internal(format!("{rule}: the load context is not a CubeLoader")))
}

/// The file type of weight `w` and its quant format; a missing weight, a weight without a type
/// or a ggml type without a format is an error of rule `rule`.
pub fn weight_format<'c>(
    rule: &str,
    c: &'c CubeLoader,
    w: u32,
) -> Result<(&'c TensorTy, &'static dyn QuantFormat)> {
    let ty =
        c.r.weights
            .get(w as usize)
            .ok_or_else(|| Error::Internal(format!("{rule}: no weight {w}")))?
            .ty
            .as_ref()
            .ok_or_else(|| Error::Internal(format!("{rule}: weight {w} has no type")))?;
    let fmt = konyok_quant::format_for_ggml(ty.ggml)
        .map_err(|e| Error::Internal(format!("{rule}: weight {w}: {e}")))?;
    Ok((ty, fmt))
}

/// The refusal of rule `rule` on the 2-bit affine weights, on which the recorded CUDA fixtures
/// never launch its launchers: `subject` names them with the verb (`the mmq GEMM has`).
pub fn affine_unrecorded(rule: &str, subject: &str) -> Error {
    Error::Unsupported(format!(
        "not implemented yet: {rule}: {subject} no record in J0's CUDA fixtures for the 2-bit \
         affine weights (M4-C4c re-checks after J0)"
    ))
}

/// The buffers of a single-`linear` rule by role: `x` its input, `w.lin` its weight, `lin` its
/// output.
pub fn linear_bufs(x: ValId, w: BufId, out: ValId) -> Vec<(&'static str, BufId)> {
    vec![
        ("x", BufId::Val(x, 0)),
        ("w.lin", w),
        ("lin", BufId::Val(out, 0)),
    ]
}

/// The `Prep` of a single-`linear` rule over the packed words of weight `w`: [`linear_bufs`] of
/// the match's `x`, the words and the first output of `lin`, with the load-time `args` of each
/// launcher and no tuned knobs ([`RulePrep::untuned`]). A missing binding or output is an error of
/// rule `rule`.
pub fn linear_words(
    rule: &str,
    m: &Match,
    lin: &Node,
    c: &mut CubeLoader,
    w: u32,
    args: Vec<(&'static str, Vec<u32>)>,
) -> Result<Prep> {
    let x = bound_or(rule, m, "x")?;
    let out = first_out(rule, lin)?;
    let words = c.words(w)?;
    Ok(RulePrep::untuned(linear_bufs(x, words, out), args))
}

/// The `prepare` of a single-`linear` rule whose `launchers` have no record on 2-bit affine weights:
/// those it refuses ([`affine_unrecorded`]), any other format gets [`linear_words`] without
/// load-time args.
pub fn linear_unrecorded(
    rule: &str,
    subject: &str,
    m: &Match,
    load: &mut LoadCx<'_>,
    launchers: &[&'static str],
) -> Result<Prep> {
    let (lin, w) = node_weight(rule, load.g, m.root)?;
    let cubes = loader(rule, load)?;
    let (_, format) = weight_format(rule, cubes, w)?;
    if matches!(format.codec(), konyok_quant::BlockCodec::Affine2Bit { .. }) {
        return Err(affine_unrecorded(rule, subject));
    }
    let args = launchers.iter().map(|name| (*name, Vec::new())).collect();
    linear_words(rule, m, lin, cubes, w, args)
}

/// The imports of a rule file over one `linear` that uses the helpers above: they take the rule's
/// name for their errors. Its `bound` finds a value; the one of [`prelude`] finds a node.
pub mod linear_prelude {
    pub use super::{
        RulePrep, bound, bound_or, first_out, linear_bufs, linear_unrecorded, linear_words, loader,
        node_weight, weight_format, weighted_linear,
    };
    pub use crate::cube::Form;
    pub use crate::eager::cx::{node, weight};
    pub use konyok_core::{Error, Result};
    pub use konyok_ir::kernel::{BufId, Encoder, LoadCx, Prep};
    pub use konyok_ir::{Match, SelectCx, TBucket, ValId};
}

/// The `emit` and `accepts` of a rule file whose launches are not wired yet: `emit` checks that
/// the `Prep` is a [`RulePrep`] and emits no launch, `accepts` is `[F32]`.
macro_rules! unwired {
    () => {
        fn emit(
            _k: &K,
            _m: &konyok_ir::Match,
            p: &konyok_ir::kernel::Prep,
            _e: &mut dyn konyok_ir::kernel::Encoder,
        ) -> konyok_core::Result<()> {
            $crate::cube::rules::RulePrep::of(p).map(|_| ())
        }

        use $crate::cube::rules::accepts_f32 as accepts;
    };
}
pub(crate) use unwired;

const fn op(brick: &'static str, args: &'static [Pat], bind: &'static str) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export: false,
    }
}

const fn op_x(brick: &'static str, args: &'static [Pat], bind: &'static str) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export: true,
    }
}

const X: Pat = Pat::Any("x");
const S: Pat = Pat::Any("s");
/// `add(a, b)` when present, its sum exported (the next residual).
const ADD_OPT: Pat = Pat::Opt(&op_x("add", &[Pat::Any("a"), Pat::Any("b")], "add"));

/// R01 `rms_norm` → `ops.rms_norm` (L01).
pub const P_RMS_NORM: Pat = op("rms_norm", &[X], "norm");
/// R02 `norm_lead_had`: `hadamard(rms_norm(add?(a, b)))`, the sum and the norm exported (`normed`
/// skipped when unread) → L03.
pub const P_NORM_LEAD_HAD: Pat = op("hadamard", &[op_x("rms_norm", &[ADD_OPT], "norm")], "had");
/// R03 `norm_lead_add`: `rms_norm(add?(a, b))` where no transform follows; `caps.msl` → L37.
pub const P_NORM_LEAD_ADD: Pat = op("rms_norm", &[ADD_OPT], "norm");
/// R04 `hadamard` (also the inverse after `embed`, and the head's) → L02.
pub const P_HADAMARD: Pat = op("hadamard", &[X], "had");
/// R05 `glu` → L04.
pub const P_GLU: Pat = op("glu", &[Pat::Any("g"), Pat::Any("u")], "glu");
/// R06 `glu_had`: `hadamard(glu(g, u))` → L05.
pub const P_GLU_HAD: Pat = op("hadamard", &[P_GLU], "had");
/// R07 `gate` → L06.
pub const P_GATE: Pat = op("gate", &[Pat::Any("a"), Pat::Any("g")], "gate");
/// R08 `gate_had`: `hadamard(gate(a, view(qg)))` → L07.
pub const P_GATE_HAD: Pat = op(
    "hadamard",
    &[op(
        "gate",
        &[Pat::Any("a"), op("view", &[Pat::Any("qg")], "g_view")],
        "gate",
    )],
    "had",
);
/// R09 `gdn_out`: `gate(rms_norm(o), z)` → L08.
pub const P_GDN_OUT: Pat = op(
    "gate",
    &[op("rms_norm", &[Pat::Any("o")], "norm"), Pat::Any("z")],
    "gate",
);
/// R10 `gdn_out_had`: `hadamard(gate(rms_norm(o), z))` → L09.
pub const P_GDN_OUT_HAD: Pat = op("hadamard", &[P_GDN_OUT], "had");
/// R11 `kv_append(k, v)` (the `ver` output) → L10.
pub const P_KV_APPEND: Pat = op(
    "kv_append",
    &[Pat::Any("k"), Pat::Any("v"), Pat::Rest],
    "kv",
);

/// `rope(rms_norm(view(q)))` of the q side (its extra inputs, `pos`, through `Rest`).
const Q_ROPE: Pat = op(
    "rope",
    &[
        op(
            "rms_norm",
            &[op("view", &[Pat::Any("q")], "q_view")],
            "q_norm",
        ),
        Pat::Rest,
    ],
    "q_rope",
);
/// `kv_append(rope(rms_norm(view(k))), view(v))`, the version value.
const KV_PAIR: Pat = op(
    "kv_append",
    &[
        op(
            "rope",
            &[
                op(
                    "rms_norm",
                    &[op("view", &[Pat::Any("k")], "k_view")],
                    "k_norm",
                ),
                Pat::Rest,
            ],
            "k_rope",
        ),
        op("view", &[Pat::Any("v")], "v_view"),
        Pat::Rest,
    ],
    "kv",
);
/// R12 `attn_many` (T Many) and R13 `attn_one` (T One): `attend(<q rope>, kv_append(<k rope>,
/// view(v)))` → L14, L10, then the flash launches the row lists by `describe`.
pub const P_ATTN: Pat = op("attend", &[Q_ROPE, KV_PAIR, Pat::Rest], "attend");
/// R14 `attn_one_gate_had`: `hadamard(gate(<P_ATTN>, view(qg)))`, T One, one sequence → L15,
/// the partials of L19 or L16, L18.
pub const P_ATTN_GATE_HAD: Pat = op(
    "hadamard",
    &[op(
        "gate",
        &[P_ATTN, op("view", &[Pat::Any("qg")], "g_view")],
        "gate",
    )],
    "had",
);
/// R15 `attend` alone (T ≤ 8, several sequences) → L16 + L17.
pub const P_ATTEND: Pat = op(
    "attend",
    &[Pat::Any("q"), Pat::Any("ver"), Pat::Rest],
    "attend",
);
/// R16 `rope_norm`: `rope(rms_norm(x))` (a single chain) → L13.
pub const P_ROPE_NORM: Pat = op("rope", &[op("rms_norm", &[X], "norm"), Pat::Rest], "rope");

/// One `linear` (R17 `linear_pairs`, R18 `linear_pairs_tok`, R22 `linear_tops`, R24
/// `linear_plain_msl`, R26 `linear_kq_gemv`, R28 `linear_kq_cube`, R30 `linear_kq_gemm`).
pub const P_LINEAR: Pat = op("linear", &[X], "lin");
/// Every `linear` reading one input (R19 `fan_pairs` ≤ 3, R21 `fan_pairs_plain2`, R23
/// `fan_tops` ≤ 3, R25 `fan_plain_msl`, R27 `fan_kq_gemv` ≤ 3, R31 `fan_kq_gemm`).
pub const P_FAN: Pat = Pat::Fan("linear");
/// `glu(linear(x), linear(x))`.
pub const P_GEMV_GLU: Pat = op(
    "glu",
    &[op("linear", &[X], "gate"), op("linear", &[X], "up")],
    "glu",
);
/// R29 `gemv_glu_kq`: `glu(linear(x), linear(x))`, T One → L36.
pub const P_GEMV_GLU_KQ: Pat = P_GEMV_GLU;

/// The GDN core `gdn(short_conv(c), al, be)` (its state value through `Rest`).
const GDN_CORE: Pat = op(
    "gdn",
    &[
        op("short_conv", &[Pat::Any("c"), Pat::Rest], "conv"),
        Pat::Any("al"),
        Pat::Any("be"),
        Pat::Rest,
    ],
    "gdn",
);
/// R32 `gdn_decode`: `gate(rms_norm(<GDN_CORE>), z)` (the block of §2.7 (a) from `short_conv` to
/// the gate; the `hadamard` of `ssm_out` is [`P_GDN_DECODE_HAD`]), T One → L24.
pub const P_GDN_DECODE: Pat = op(
    "gate",
    &[op("rms_norm", &[GDN_CORE], "ssm_norm"), Pat::Any("z")],
    "gate",
);
/// R32 with the `hadamard` of `ssm_out`'s input.
pub const P_GDN_DECODE_HAD: Pat = op("hadamard", &[P_GDN_DECODE], "had");
/// R33 `gdn_conv_scan`: `gdn(short_conv(c), al, be)`, T Many → L22 + L23.
pub const P_GDN_CONV_SCAN: Pat = GDN_CORE;

/// R34 `route(linear(x))` → L39.
pub const P_ROUTE: Pat = op("route", &[X], "route");
/// R35 `moe_glu`: `glu(linear_id(p, s), linear_id(p, s))`, T ≤ 8 → L40.
pub const P_MOE_GLU: Pat = op(
    "glu",
    &[
        op("linear_id", &[Pat::Any("p"), S], "gate"),
        op("linear_id", &[Pat::Any("p"), S], "up"),
    ],
    "glu",
);
/// R36 `moe_down`: `combine(linear_id(ea, s), s)` → L41 (the gated shared expert's `add` is
/// [`P_MOE_DOWN_SHARED`]).
pub const P_MOE_DOWN: Pat = op(
    "combine",
    &[op("linear_id", &[Pat::Any("ea"), S], "down"), S],
    "combine",
);
/// R36 with the shared expert's `add(<P_MOE_DOWN>, sh)`.
pub const P_MOE_DOWN_SHARED: Pat = op("add", &[P_MOE_DOWN, Pat::Any("sh")], "add");
/// R37 `moe_many`: `combine(linear_id(glu(linear_id(p, s), linear_id(p, s)), s), s)`, T Many →
/// L42, L43, L44 (pair), L45, L44, L46.
pub const P_MOE_MANY: Pat = op(
    "combine",
    &[op("linear_id", &[P_MOE_GLU, S], "down"), S],
    "combine",
);
/// R38 `combine` alone → L47.
pub const P_COMBINE: Pat = op("combine", &[Pat::Any("y"), S], "combine");

/// R39 `glu_norm` (dory): `l2_norm(glu(scale(g), scale(u)))` → L12.
pub const P_GLU_NORM: Pat = op(
    "l2_norm",
    &[op(
        "glu",
        &[
            op("scale", &[Pat::Any("g")], "g_scale"),
            op("scale", &[Pat::Any("u")], "u_scale"),
        ],
        "glu",
    )],
    "norm",
);
/// R40 `ngpt_residual` (dory): `l2_norm(lerp(l2_norm(x), l2_norm(f)))` → L11 (`renorm` 0).
pub const P_NGPT_RESIDUAL: Pat = op(
    "l2_norm",
    &[op(
        "lerp",
        &[
            op("l2_norm", &[X], "a"),
            op("l2_norm", &[Pat::Any("f")], "b"),
        ],
        "lerp",
    )],
    "res",
);
/// R40 at the loop end: `l2_norm(<P_NGPT_RESIDUAL>)` (`renorm` 1).
pub const P_NGPT_RESIDUAL_END: Pat = op("l2_norm", &[P_NGPT_RESIDUAL], "end");
/// R41 `moe_glu_merged` (gemma4): `glu(linear_id(xin, s))` over the merged `gate_up` bank → L48.
pub const P_MOE_GLU_MERGED: Pat = op(
    "glu",
    &[op("linear_id", &[Pat::Any("xin"), S], "gate_up")],
    "glu",
);
/// R42 `embed` (host rows written in place, or the device gather).
pub const P_EMBED: Pat = op("embed", &[Pat::Any("tok"), Pat::Rest], "embed");
/// R43 `select_rows`.
pub const P_SELECT_ROWS: Pat = op("select_rows", &[X], "sel");
/// The pool variant of `index` (qwen4exp QSA, `c/index_cube.rs`): the hidden state and the call's
/// raw keys.
pub const PAT_INDEX_POOL: Pat = op("index", &[Pat::Any("hidden"), Pat::Any("keys")], "idx");

/// `hc_collapse_cube`: the hyper-connection collapse `hc_collapse(x, mix)` (the rule's guard
/// keeps `kind: lowrank`).
pub const STREAM_COLLAPSE: Pat = op("hc_collapse", &[X, Pat::Any("mix")], "collapse");

/// Vulkan R44 `linear_uni`, R45 `linear_cmma`; CUDA R56 `linear_q8f`, R58 `linear_rows`, R59
/// `linear_gemm_q8`, R60 `linear_mmq`, R61 `linear_skinny`: [`P_LINEAR`].
pub const P_LINEAR_DEV: Pat = P_LINEAR;
/// Vulkan R46 `fan_q8_multi`; CUDA R57 `fan_q8f`: [`P_FAN`].
pub const P_FAN_DEV: Pat = P_FAN;
/// Vulkan R47 `route_cube`: [`P_ROUTE`]; R48 `moe_glu_cube`: [`P_MOE_GLU`]; R49
/// `moe_down_cube`: [`P_MOE_DOWN`]; R50 `moe_many_cube`, R51 `moe_many_q8`: [`P_MOE_MANY`].
pub const P_MOE_MANY_DEV: Pat = P_MOE_MANY;
/// Vulkan R52 `attend_flash_mma`: [`P_ATTEND`].
pub const P_ATTEND_DEV: Pat = P_ATTEND;
/// Vulkan R53 `gdn_chunk` (T Many), R54 `gdn_step` (T One): [`P_GDN_CONV_SCAN`].
pub const P_GDN_DEV: Pat = P_GDN_CONV_SCAN;
/// Vulkan R55 `norm_lead_add_cube`: [`P_NORM_LEAD_ADD`].
pub const P_NORM_LEAD_ADD_DEV: Pat = P_NORM_LEAD_ADD;
/// CUDA R62 `q8_producer`: the Q8 codes of a norm's output as `Form::Q8` (`ops:1846–1851`):
/// [`P_RMS_NORM`] at a rank above R01 when every reader `accepts` Q8.
pub const P_Q8_PRODUCER: Pat = P_RMS_NORM;

/// `ngram_rows`: `ids[T]` -> the n-gram hash rows; the `cube::island` host island handles it.
pub const NGRAM_ROWS_PAT: Pat = op("ngram_rows", &[X], "rows");

/// Every rule of 3.2: (stem, pattern, rank, numerics, back end), the table the T-R files copy
/// (their `cube_rule!` line) and `tests/rules.rs` / M4-C6 `exact_cover` read.
pub const RULES: &[(&str, &Pat, i32, Numerics, Backend)] = &[
    (
        "rms_norm",
        &P_RMS_NORM,
        R_SINGLE,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "norm_lead_had",
        &P_NORM_LEAD_HAD,
        R_CHAIN,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "norm_lead_add",
        &P_NORM_LEAD_ADD,
        R_PAIR + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "hadamard",
        &P_HADAMARD,
        R_SINGLE,
        Numerics::Exact,
        Backend::Cube,
    ),
    ("glu", &P_GLU, R_SINGLE, Numerics::Exact, Backend::Cube),
    (
        "glu_had",
        &P_GLU_HAD,
        R_PAIR,
        Numerics::Exact,
        Backend::Cube,
    ),
    ("gate", &P_GATE, R_SINGLE, Numerics::Exact, Backend::Cube),
    (
        "gate_had",
        &P_GATE_HAD,
        R_CHAIN,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "gdn_out",
        &P_GDN_OUT,
        R_PAIR,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "gdn_out_had",
        &P_GDN_OUT_HAD,
        R_CHAIN,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "kv_append",
        &P_KV_APPEND,
        R_SINGLE,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "attn_many",
        &P_ATTN,
        R_BLOCK,
        Numerics::Exact,
        Backend::Cube,
    ),
    ("attn_one", &P_ATTN, R_BLOCK, Numerics::Exact, Backend::Cube),
    (
        "attn_one_gate_had",
        &P_ATTN_GATE_HAD,
        R_BLOCK + R_PAIR,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "attend",
        &P_ATTEND,
        R_SINGLE,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "rope_norm",
        &P_ROPE_NORM,
        R_PAIR,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "linear_pairs",
        &P_LINEAR,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "linear_pairs_tok",
        &P_LINEAR,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "fan_pairs",
        &P_FAN,
        R_PAIR + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "fan_pairs_plain2",
        &P_FAN,
        R_PAIR + R_INCUMBENT + 1,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "linear_tops",
        &P_LINEAR,
        R_SINGLE + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "fan_tops",
        &P_FAN,
        R_PAIR + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "linear_plain_msl",
        &P_LINEAR,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "fan_plain_msl",
        &P_FAN,
        R_PAIR + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "linear_kq_gemv",
        &P_LINEAR,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "fan_kq_gemv",
        &P_FAN,
        R_PAIR + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "linear_kq_cube",
        &P_LINEAR,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "gemv_glu_kq",
        &P_GEMV_GLU_KQ,
        R_CHAIN + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "linear_kq_gemm",
        &P_LINEAR,
        R_SINGLE + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "fan_kq_gemm",
        &P_FAN,
        R_PAIR + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "gdn_decode",
        &P_GDN_DECODE,
        R_BLOCK,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "gdn_conv_scan",
        &P_GDN_CONV_SCAN,
        R_PAIR,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "route",
        &P_ROUTE,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "moe_glu",
        &P_MOE_GLU,
        R_CHAIN + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "moe_down",
        &P_MOE_DOWN,
        R_PAIR + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "moe_many",
        &P_MOE_MANY,
        R_BLOCK + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "combine",
        &P_COMBINE,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "glu_norm",
        &P_GLU_NORM,
        R_CHAIN,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "ngpt_residual",
        &P_NGPT_RESIDUAL,
        R_CHAIN,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "moe_glu_merged",
        &P_MOE_GLU_MERGED,
        R_PAIR + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    ("embed", &P_EMBED, R_SINGLE, Numerics::Exact, Backend::Cube),
    (
        "select_rows",
        &P_SELECT_ROWS,
        R_SINGLE,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "index_cube",
        &PAT_INDEX_POOL,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "hc_collapse_cube",
        &STREAM_COLLAPSE,
        R_SINGLE,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "linear_uni",
        &P_LINEAR_DEV,
        R_SINGLE + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "linear_cmma",
        &P_LINEAR_DEV,
        R_SINGLE + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "fan_q8_multi",
        &P_FAN_DEV,
        R_PAIR + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "route_cube",
        &P_ROUTE,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "moe_glu_cube",
        &P_MOE_GLU,
        R_CHAIN + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "moe_down_cube",
        &P_MOE_DOWN,
        R_PAIR + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "moe_many_cube",
        &P_MOE_MANY_DEV,
        R_BLOCK + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "moe_many_q8",
        &P_MOE_MANY_DEV,
        R_BLOCK + R_INCUMBENT + 1,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "attend_flash_mma",
        &P_ATTEND_DEV,
        R_SINGLE + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cube,
    ),
    (
        "gdn_chunk",
        &P_GDN_DEV,
        R_PAIR + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "gdn_step",
        &P_GDN_DEV,
        R_PAIR + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "norm_lead_add_cube",
        &P_NORM_LEAD_ADD_DEV,
        R_PAIR + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cube,
    ),
    (
        "linear_q8f",
        &P_LINEAR_DEV,
        R_SINGLE + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cuda,
    ),
    (
        "fan_q8f",
        &P_FAN_DEV,
        R_PAIR + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cuda,
    ),
    (
        "linear_rows",
        &P_LINEAR_DEV,
        R_SINGLE + R_INCUMBENT,
        Numerics::Exact,
        Backend::Cuda,
    ),
    (
        "linear_gemm_q8",
        &P_LINEAR_DEV,
        R_SINGLE + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cuda,
    ),
    (
        "linear_mmq",
        &P_LINEAR_DEV,
        R_SINGLE + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cuda,
    ),
    (
        "linear_skinny",
        &P_LINEAR_DEV,
        R_SINGLE + R_INCUMBENT,
        Numerics::Fast,
        Backend::Cuda,
    ),
    (
        "q8_producer",
        &P_Q8_PRODUCER,
        R_SINGLE + R_INCUMBENT + 1,
        Numerics::Fast,
        Backend::Cuda,
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn prep() -> RulePrep {
        RulePrep {
            bufs: Vec::new(),
            args: vec![("l", vec![10, 11, 12])],
            tuned: vec![("l", vec![7])],
        }
    }

    #[test]
    fn step_args_splices_the_step_then_appends_the_tuned_knobs() {
        assert_eq!(prep().step_args("l", 2, 99), vec![10, 11, 99, 12, 7]);
        assert_eq!(prep().step_args("l", 0, 99), vec![99, 10, 11, 12, 7]);
        assert_eq!(prep().step_args("l", 3, 99), vec![10, 11, 12, 99, 7]);
        assert_eq!(prep().step_args("l", 4, 99), vec![99, 7]);
        assert_eq!(prep().step_args("other", 2, 99), vec![99]);
    }

    #[test]
    fn untuned_keeps_one_empty_knob_list_per_launcher_in_order() {
        let bufs = linear_bufs(1, BufId::W(5), 2);
        let p = RulePrep::untuned(bufs.clone(), vec![("a", vec![3]), ("b", Vec::new())]);
        let want = RulePrep {
            bufs,
            args: vec![("a", vec![3]), ("b", Vec::new())],
            tuned: vec![("a", Vec::new()), ("b", Vec::new())],
        };
        assert_eq!(RulePrep::of(&p).unwrap(), &want);
        assert_eq!(
            want.bufs,
            vec![
                ("x", BufId::Val(1, 0)),
                ("w.lin", BufId::W(5)),
                ("lin", BufId::Val(2, 0)),
            ]
        );
    }

    #[test]
    fn bound_finds_the_binding_or_names_the_rule() {
        let m = Match {
            root: 0,
            nodes: Vec::new(),
            vals: vec![("in", 4), ("x", 6)],
        };
        assert_eq!(bound(&m, "x"), Some(6));
        assert_eq!(bound(&m, "y"), None);
        assert_eq!(bound_or("r", &m, "in").unwrap(), 4);
        let err = bound_or("r", &m, "y").unwrap_err();
        assert!(matches!(err, Error::Internal(ref s) if s == "r: no `y` binding"));
    }

    #[test]
    fn affine_unrecorded_keeps_the_refusal_text() {
        let err = affine_unrecorded("linear_q8f", "the Q8f launchers have");
        let want = "not implemented yet: linear_q8f: the Q8f launchers have no record in J0's CUDA \
                    fixtures for the 2-bit affine weights (M4-C4c re-checks after J0)";
        assert!(matches!(err, Error::Unsupported(ref s) if s == want));
    }
}
