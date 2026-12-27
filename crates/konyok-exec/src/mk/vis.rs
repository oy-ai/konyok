// SPDX-License-Identifier: Apache-2.0

//! Seam V10b (T-S): the DeepSeek-V4.1 vision encoder (`deepseek41v.mdf.yaml`;
//! `ds:vision/metal.rs` `VisionEncoder`), flavor `vis` (the `v_*` kernels of `msl/vis.rs`).
//!
//! - `vis_patch` (root `patch_embed(image)`): `v_im2col` and the patch GEMM (+ bias).
//! - `vis_block` (root the block's last `add`): `v_rms`, the fused QKV GEMM, `v_rope` (which
//!   writes the k and v halves), `v_attn`, `v_to_half`, the out GEMM (+ residual), `v_rms`, the
//!   gate and up GEMMs, `v_swiglu`, the down GEMM (+ residual).
//! - `vis_kv` (root `kv_append(rope(view(wk(ln1(x))), pos), view(wv(h)))`): the k and v side of
//!   the block with its first norm (so the tiler orders it before `vis_block`, which reads `h`).
//!   It emits nothing: the engine's `v_rms`, the one GEMM over the fused `attn_qkv` rows and
//!   `v_rope` (which writes k and v) are all `vis_block`'s.
//! - `vis_proj` (root the projector's last `linear`, `mm_2(gelu(mm_1(pixel_merge(post_ln(x),
//!   pos))))`): `v_rms` (post), `v_merge`, the two GEMMs and `v_gelu_erf`.
//!
//! Structs `ds:vision/metal.rs` `18–49` (`Layer` = [`BlockW`], `Scratch` = [`VisAct`]), load
//! `90–185` (`prepare`: tensor names from the match; the patch weight padded to [`KP`] values
//! per row is a derived weight), scratch `187–221` (sized for the largest image the attachment
//! takes: [`VIS_MAX_TOKENS`] cells). Fragments V10c `vis_patch.rs` (`gemm` ← `223–229`,
//! `247–262`), V10d `vis_block.rs` (`264–279`), V10e `vis_proj.rs` (`280–287`).
//!
//! Prologue ([`vis_st`]): the image geometry. An image call's step has the image width as
//! `nt` (`fixtures/m3/ds-t4-v/calls.jsonl`); its height is the register `vis` word 1 (the
//! runner writes `[w, h]`; zero = a square image, as the recorded calls are).
//!
//! Substitution table (T-M): `self.ctx.pso(` → `e.pso(`, `ctx.pso(` → `e.pso(`, `s.<buf>` /
//! the scratch locals → `c.a.<buf>`, `self.layers[il]` → `c.l`, `self.hp.` / `hp.` → `c.hp.`,
//! `self.gemm(e,` → `vis_patch::gemm(c, e,`, `self.dummy` → `c.a.dummy`, `self.patch_w` /
//! `patch_b` / `post_ln` / `mm1`.. → `c.l.<name>`, `pre.w`, `npx`, `npy`, `p`, `c`, `cw` →
//! `c.st.<name>`; `Buf` → `B`; dispatches through [`VisEnc`].

#![allow(dead_code)]

use super::hy::HyEnc;
use super::seam::{self, PK, decl, hp_f, hp_us, node, op, opx, out, val};
use super::shared_ds::{named_scratch, prelude::*};
use super::{vis_block, vis_patch, vis_proj};

/// Patch rows are padded from 3 · 14 · 14 = 588 to this many values (a multiple of 64).
pub(crate) const KP: usize = 640;
/// The most LM cells of one image (`ds:vision/mod.rs` `max_tokens`; the MDF's `preprocess`).
pub(crate) const VIS_MAX_TOKENS: usize = 1024;
/// The registers an image call's runner writes: `[w, h]` in pixels.
pub(crate) const REG: &str = "vis";

/// The vision hparams (`ds:vision/mod.rs` `VisionHp`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct VisHp {
    pub patch: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub eps: f32,
    pub merge: usize,
    pub n_out: usize,
    pub rope_theta: f32,
}

impl VisHp {
    pub fn of(ld: &PlanLoad) -> Result<VisHp> {
        Ok(VisHp {
            patch: hp_us(ld, "patch")?,
            n_embd: hp_us(ld, "n_embd")?,
            n_ff: hp_us(ld, "n_ff")?,
            n_layer: hp_us(ld, "n_layer")?,
            n_head: hp_us(ld, "n_head")?,
            eps: hp_f(ld, "eps")?,
            merge: hp_us(ld, "merge")?,
            n_out: hp_us(ld, "n_out")?,
            rope_theta: hp_f(ld, "rope_theta")?,
        })
    }
}

/// The encoder's scratch (`ds:vision/metal.rs` `Scratch`), each a scratch buffer of the plan,
/// sized for `p` patches and `c` cells as `VisionEncoder::scratch` allocates it.
#[derive(Debug, Clone)]
pub(crate) struct VisAct {
    pub p: usize,
    pub c: usize,
    pub img: B,
    pub ap: B,
    pub x: B,
    pub hn: B,
    pub qkv: B,
    pub kh: B,
    pub vh: B,
    pub ao: B,
    pub g: B,
    pub u: B,
    pub m: B,
    pub mg: B,
    pub h1: B,
    pub h1h: B,
    pub out: B,
    /// The 64-byte stand-in for an absent bias (`VisionEncoder::dummy`).
    pub dummy: B,
}

/// Bytes of each scratch buffer for `p` patches, `c` cells, `img` input floats.
pub(crate) fn act_sizes(hp: &VisHp, p: usize, c: usize, img: usize) -> Vec<(&'static str, usize)> {
    let pk = p.next_multiple_of(64);
    let (d, f, o, mm) = (hp.n_embd, hp.n_ff, hp.n_out, hp.merge * hp.merge);
    vec![
        ("v.img", img * 4),
        ("v.ap", p * KP * 2),
        ("v.x", p * d * 4),
        ("v.hn", p * d * 2),
        ("v.qkv", p * 3 * d * 4),
        ("v.kh", pk * d * 2),
        ("v.vh", pk * d * 2),
        ("v.ao", p * d * 4),
        ("v.g", p * f * 4),
        ("v.u", p * f * 4),
        ("v.m", p * f * 2),
        ("v.mg", c * mm * d * 2),
        ("v.h1", c * o * 4),
        ("v.h1h", c * o * 2),
        ("v.out", c * o * 4),
        ("v.dummy", 64),
    ]
}

impl VisAct {
    /// The scratch of the largest image: [`VIS_MAX_TOKENS`] cells.
    pub fn declare(ld: &mut PlanLoad, hp: &VisHp) -> Result<VisAct> {
        let c = VIS_MAX_TOKENS;
        let p = c * hp.merge * hp.merge;
        let img = p * hp.patch * hp.patch * 3;
        let sizes = act_sizes(hp, p, c, img);
        let mut s = |name: &str| named_scratch(ld, &sizes, name, "vis scratch: no");
        Ok(VisAct {
            p,
            c,
            img: s("v.img")?,
            ap: s("v.ap")?,
            x: s("v.x")?,
            hn: s("v.hn")?,
            qkv: s("v.qkv")?,
            kh: s("v.kh")?,
            vh: s("v.vh")?,
            ao: s("v.ao")?,
            g: s("v.g")?,
            u: s("v.u")?,
            m: s("v.m")?,
            mg: s("v.mg")?,
            h1: s("v.h1")?,
            h1h: s("v.h1h")?,
            out: s("v.out")?,
            dummy: s("v.dummy")?,
        })
    }
}

/// The patch embedding (`VisionEncoder` `patch_w` padded to [`KP`], `patch_b`).
#[derive(Debug, Clone)]
pub(crate) struct PatchW {
    pub patch_w: Wt,
    pub patch_b: B,
}

/// One block (`ds:vision/metal.rs` `Layer`).
#[derive(Debug, Clone)]
pub(crate) struct BlockW {
    pub ln1: B,
    pub ln2: B,
    /// The fused `attn_qkv` rows `[q | k | v]`: one file tensor, `wq`, `wk`, `wv` its row ranges.
    pub qkv: B,
    pub qkv_b: B,
    pub o: B,
    pub o_b: B,
    pub gate: B,
    pub up: B,
    pub down: B,
}

/// The projector (`VisionEncoder` `post_ln`, `mm1`, `mm1_b`, `mm2`, `mm2_b`).
#[derive(Debug, Clone)]
pub(crate) struct ProjW {
    pub post_ln: B,
    pub mm1: B,
    pub mm1_b: B,
    pub mm2: B,
    pub mm2_b: B,
}

/// The image geometry of a step (`ds:vision/metal.rs` `encode`'s locals).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VisSt {
    /// Image width and height in pixels (`pre.w`, `pre.h`).
    pub w: usize,
    pub h: usize,
    /// Patches per row and column, patches.
    pub npx: usize,
    pub npy: usize,
    pub p: usize,
    /// LM cells per row and column, cells.
    pub cw: usize,
    pub ch: usize,
    pub c: usize,
}

/// The prologue: the geometry of a `w` × `h` image (`Pre::patches`, `Pre::cells`).
pub(crate) fn vis_st(hp: &VisHp, w: usize, h: usize) -> VisSt {
    let (npx, npy) = (w / hp.patch.max(1), h / hp.patch.max(1));
    let m = hp.merge.max(1);
    let (cw, ch) = (npx.div_ceil(m), npy.div_ceil(m));
    VisSt {
        w,
        h,
        npx,
        npy,
        p: npx * npy,
        cw,
        ch,
        c: cw * ch,
    }
}

/// A fragment's context.
#[derive(Debug, Clone)]
pub(crate) struct Cx<W, S> {
    pub hp: VisHp,
    pub a: VisAct,
    pub l: W,
    pub st: S,
    pub il: usize,
}

/// The family's wrapper over `&mut dyn Encoder`: the hy one (the vision kernels are not in the
/// table of `wmask::ds`: they write all buffers).
pub(crate) type VisEnc<'e> = HyEnc<'e>;

const H: Pat = Pat::Any("h");
const POS: Pat = Pat::Any("pos");

/// `patch_embed(image)`.
pub(crate) const P_PATCH: Pat = op("patch_embed", &[Pat::Any("image")], "patch_embd");

/// `add(add(x, wo(attend(rope(view(wq(h)), pos)))), down(glu(gate(ln2(x2)), up(h2))))`; `h` is
/// `ln1(x)`, in [`P_KV`].
pub(crate) const P_BLOCK: Pat = op(
    "add",
    &[
        op(
            "add",
            &[
                Pat::Any("x"),
                op(
                    "linear",
                    &[op(
                        "attend",
                        &[op(
                            "rope",
                            &[op("view", &[op("linear", &[H], "wq")], "q_view"), POS],
                            "rope_q",
                        )],
                        "attn",
                    )],
                    "wo",
                ),
            ],
            "add_attn",
        ),
        op(
            "linear",
            &[op(
                "glu",
                &[
                    op(
                        "linear",
                        &[op("rms_norm", &[Pat::Any("x2")], "ln2")],
                        "ffn_gate",
                    ),
                    op("linear", &[Pat::Any("h2")], "ffn_up"),
                ],
                "glu",
            )],
            "ffn_down",
        ),
    ],
    "add_ffn",
);

/// `kv_append(rope(view(wk(ln1(x))), pos), view(wv(h)))`: the norm is here, so this step
/// (which emits nothing) comes before the block's (which reads `h`).
pub(crate) const P_KV: Pat = op(
    "kv_append",
    &[
        op(
            "rope",
            &[
                op(
                    "view",
                    &[op(
                        "linear",
                        &[opx("rms_norm", &[Pat::Any("x")], "ln1")],
                        "wk",
                    )],
                    "k_view",
                ),
                POS,
            ],
            "rope_k",
        ),
        op("view", &[op("linear", &[H], "wv")], "v_view"),
    ],
    "kv_append",
);

/// `mm_2(gelu(mm_1(pixel_merge(post_ln(x), pos))))`.
pub(crate) const P_PROJ: Pat = op(
    "linear",
    &[op(
        "act",
        &[op(
            "linear",
            &[op(
                "pixel_merge",
                &[op("rms_norm", &[Pat::Any("x")], "post_ln"), POS],
                "merge",
            )],
            "mm_1",
        )],
        "mm_gelu",
    )],
    "mm_2",
);

/// A vision graph: it starts at `patch_embed`.
fn is_vis(g: &Graph) -> bool {
    g.nodes.iter().any(|n| n.op == "patch_embed")
}

fn guard_vis(_m: &Match, cx: &SelectCx<'_>) -> bool {
    is_vis(cx.g)
}

/// `h` is `ln1(x)` (the norm of the block's residual input).
fn ln1_of(g: &Graph, m: &Match) -> Option<u32> {
    let n = seam::src(g, val(m, "h")?)?;
    (g.nodes[n as usize].op == "rms_norm"
        && g.nodes[n as usize].ins.first() == val(m, "x").as_ref())
    .then_some(n)
}

/// `wv` reads `wk`'s input.
fn guard_kv(m: &Match, cx: &SelectCx<'_>) -> bool {
    is_vis(cx.g) && node(m, "ln1").ok().and_then(|n| out(cx.g, n)) == val(m, "h")
}

/// `x2` is the attention residual, `h2` its norm.
fn guard_block(m: &Match, cx: &SelectCx<'_>) -> bool {
    let g = cx.g;
    is_vis(g)
        && ln1_of(g, m).is_some()
        && node(m, "add_attn").ok().and_then(|n| out(g, n)) == val(m, "x2")
        && node(m, "ln2").ok().and_then(|n| out(g, n)) == val(m, "h2")
}

fn base(ld: &mut PlanLoad) -> Result<(VisHp, VisAct)> {
    let hp = VisHp::of(ld)?;
    let a = VisAct::declare(ld, &hp)?;
    Ok((hp, a))
}

fn prepared<W: Send + Sync + 'static>(hp: VisHp, a: VisAct, l: W, il: usize) -> Prep {
    Prep(Box::new(Cx {
        hp,
        a,
        l,
        st: (),
        il,
    }))
}

/// The patch weight `[E][3·p·p]` f16 as `[E][KP]` (zero tail), converted at load. The slot has to
/// be bound, though its bytes are read again by name.
fn patch_w(ld: &mut PlanLoad, n: u32, hp: &VisHp) -> Result<Wt> {
    ld.wt(n, "w")?;
    let (d, row) = (hp.n_embd, 3 * hp.patch * hp.patch);
    let tensor = "v.patch_embd.weight";
    ld.derived("vis.patch_w", &mut |src| {
        let t = src.tensor(tensor)?;
        let b = t.bytes.as_ref();
        let mut v = Vec::new();
        if !b.is_empty() {
            if b.len() < d * row * 2 || row > KP {
                return Err(Error::Format(format!("mmproj {tensor}: {} bytes", b.len())));
            }
            v = vec![0u8; d * KP * 2];
            for r in 0..d {
                v[r * KP * 2..r * KP * 2 + row * 2]
                    .copy_from_slice(&b[r * row * 2..(r + 1) * row * 2]);
            }
        }
        Ok((v, 1, KP, d))
    })
}

fn prep_patch(m: &Match, _g: &Graph, ld: &mut PlanLoad) -> Result<Prep> {
    let (hp, a) = base(ld)?;
    let l = PatchW {
        patch_w: patch_w(ld, m.root, &hp)?,
        patch_b: ld.vec(m.root, "b")?,
    };
    Ok(prepared(hp, a, l, 0))
}

fn prep_block(m: &Match, g: &Graph, ld: &mut PlanLoad) -> Result<Prep> {
    let (hp, a) = base(ld)?;
    let wq = node(m, "wq")?;
    let w = |ld: &mut PlanLoad, b: &str, s: &str| node(m, b).and_then(|n| ld.wt(n, s));
    let l = BlockW {
        ln1: ld.vec(
            ln1_of(g, m).ok_or_else(|| Error::Format("vis_block: no ln1".into()))?,
            "g",
        )?,
        ln2: ld.vec(node(m, "ln2")?, "g")?,
        qkv: ld.wt(wq, "w")?.buf,
        qkv_b: ld.vec(wq, "b")?,
        o: w(ld, "wo", "w")?.buf,
        o_b: ld.vec(node(m, "wo")?, "b")?,
        gate: w(ld, "ffn_gate", "w")?.buf,
        up: w(ld, "ffn_up", "w")?.buf,
        down: w(ld, "ffn_down", "w")?.buf,
    };
    let il = seam::layer(g, m.root).map_or(0, |l| l as usize);
    Ok(prepared(hp, a, l, il))
}

fn prep_proj(m: &Match, _g: &Graph, ld: &mut PlanLoad) -> Result<Prep> {
    let (hp, a) = base(ld)?;
    let (m1, m2) = (node(m, "mm_1")?, m.root);
    let l = ProjW {
        post_ln: ld.vec(node(m, "post_ln")?, "g")?,
        mm1: ld.wt(m1, "w")?.buf,
        mm1_b: ld.vec(m1, "b")?,
        mm2: ld.wt(m2, "w")?.buf,
        mm2_b: ld.vec(m2, "b")?,
    };
    Ok(prepared(hp, a, l, 0))
}

fn prep_kv(_m: &Match, _g: &Graph, _ld: &mut PlanLoad) -> Result<Prep> {
    Ok(Prep(Box::new(())))
}

/// Emit a prepared vision kernel: the geometry of this call, then the fragments.
fn emit_with<'e, W: Clone + 'static>(
    id: &str,
    p: &Prep,
    e: &'e mut dyn Encoder,
    frags: &[Frag<Cx<W, VisSt>, VisEnc<'e>>],
) -> Result<()> {
    let pc: &Cx<W, ()> = seam::cx_of(id, p)?;
    let w = e.step().nt;
    let h = match e.regs(REG)[1] {
        0 => w,
        h => usize::try_from(h).unwrap_or(w),
    };
    let only = e.only().map(str::to_owned);
    let mut c = Cx {
        hp: pc.hp.clone(),
        a: pc.a.clone(),
        l: pc.l.clone(),
        st: vis_st(&pc.hp, w, h),
        il: pc.il,
    };
    let mut ve = VisEnc { e };
    seam::run_frags(frags, &mut c, &mut ve, only.as_deref())
}

fn frags_patch<'e>() -> [Frag<Cx<PatchW, VisSt>, VisEnc<'e>>; 1] {
    [Frag {
        id: "vis_patch",
        emit: vis_patch::emit,
    }]
}

fn frags_block<'e>() -> [Frag<Cx<BlockW, VisSt>, VisEnc<'e>>; 1] {
    [Frag {
        id: "vis_block",
        emit: vis_block::emit,
    }]
}

fn frags_proj<'e>() -> [Frag<Cx<ProjW, VisSt>, VisEnc<'e>>; 1] {
    [Frag {
        id: "vis_proj",
        emit: vis_proj::emit,
    }]
}

fn emit_patch(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    emit_with("vis_patch", p, e, &frags_patch())
}

fn emit_block(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    emit_with("vis_block", p, e, &frags_block())
}

fn emit_proj(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    emit_with("vis_proj", p, e, &frags_proj())
}

/// The k and v side's launches are `vis_block`'s (fused QKV, `v_rope`).
fn emit_kv(_m: &Match, _p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    Ok(())
}

pub(crate) static VIS_PATCH: PK = PK {
    id: "vis_patch",
    decl: &decl(&P_PATCH, 10),
    guard: guard_vis,
    prepare: prep_patch,
    emit: emit_patch,
};
konyok_core::register!(KernelRegistry, VIS_PATCH);

pub(crate) static VIS_BLOCK: PK = PK {
    id: "vis_block",
    decl: &decl(&P_BLOCK, 10),
    guard: guard_block,
    prepare: prep_block,
    emit: emit_block,
};
konyok_core::register!(KernelRegistry, VIS_BLOCK);

pub(crate) static VIS_KV: PK = PK {
    id: "vis_kv",
    decl: &decl(&P_KV, 10),
    guard: guard_kv,
    prepare: prep_kv,
    emit: emit_kv,
};
konyok_core::register!(KernelRegistry, VIS_KV);

pub(crate) static VIS_PROJ: PK = PK {
    id: "vis_proj",
    decl: &decl(&P_PROJ, 10),
    guard: guard_vis,
    prepare: prep_proj,
    emit: emit_proj,
};
konyok_core::register!(KernelRegistry, VIS_PROJ);

#[cfg(test)]
mod tests {
    use super::*;

    fn hp() -> VisHp {
        VisHp {
            patch: 14,
            n_embd: 1024,
            n_ff: 2816,
            n_layer: 32,
            n_head: 16,
            eps: 1e-6,
            merge: 3,
            n_out: 5120,
            rope_theta: 10000.0,
        }
    }

    /// The geometry of the recorded image (`ds-t4-v`: 546 px, `v_im2col` grid 1521 patches,
    /// `v_merge` 169 cells) and of a non-square one.
    #[test]
    fn prologue_table() {
        let s = vis_st(&hp(), 546, 546);
        assert_eq!(
            (s.npx, s.npy, s.p, s.cw, s.ch, s.c),
            (39, 39, 1521, 13, 13, 169)
        );
        let s = vis_st(&hp(), 700, 420);
        assert_eq!(
            (s.npx, s.npy, s.p, s.cw, s.ch, s.c),
            (50, 30, 1500, 17, 10, 170)
        );
        assert_eq!(vis_st(&hp(), 0, 0).p, 0);
    }

    #[test]
    fn scratch_sizes() {
        let s = act_sizes(&hp(), 1521, 169, 546 * 546 * 3);
        let get = |n: &str| s.iter().find(|e| e.0 == n).map_or(0, |e| e.1);
        assert_eq!(get("v.kh"), 1536 * 1024 * 2);
        assert_eq!(get("v.mg"), 169 * 9 * 1024 * 2);
        assert_eq!(get("v.ap"), 1521 * KP * 2);
    }
}
