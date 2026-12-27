// SPDX-License-Identifier: Apache-2.0

//! Task S-q-2 (S, T-S;  §3.6): one hyper-connection site, kernel `q_hc` (root
//! `hc_collapse(x, hc_mix(x))`, with the previous sublayer's `hc_post` that wrote `x` when there is
//! one): `Engine::hc_mix` of `plugins/konyok-model-qwen4exp/src/metal/mod.rs` (`1728–1825` at `4c1df10`,
//! `@m 3464–3722`) as `forward_chunk_once` calls it per layer: site `hc_attn` (`post` = the previous
//! layer's FFN combine `inj_f`, none on layer 0 and after PLE; `inj` out = `inj_a`), site `hc_ffn`
//! (`post` = `inj_a`, `inj` out = `inj_f`), `norm` true. The head's mix (`post: false`) is `q_head`
//! (S-q-7); the combine-only call before a PLE layer is `q_ple` (S-q-5, through F-q-07).
//!
//! `W` ([`HcK`]): the engine's arguments `h` (the site's [`HcW`]), `post`, `norm`, `inj`, `il`.
//! Prologue: `self.xa_key = None`. Epilogue (the `l_last` tap of `forward_chunk_once` after an
//! `hc_attn` mix with a combine): seam code.
//!
//! Fragments (each starts with the moved fn's `let` header it needs: `let h = c.l.h.clone();
//! let (nt, il) = (c.st.nt, c.l.il); let (post, norm, inj) = (c.l.post.clone(), c.l.norm,
//! c.l.inj.clone());` then `post.as_ref()` / `inj.as_ref()` where the engine has `post` / `inj`):
//! F-q-07 `q_hc_pre` (from `let a = &self.act;` through `if post.is_some() { flip xi }`), F-q-08
//! `q_hc_up` (the rest: the down GEMV, the up-mix, the tap; guard `if !c.l.norm { return Ok(()) }`;
//! it recomputes `pre`, `half_only`, `xnh` with [`pre`] and the same env reads).

#![allow(dead_code)]

use super::q::{self, Act, Cx, GEMV_T, HcW, Hp, Knobs, Pre, Q8_0, QEnc, Sq, St};
use super::shared_q::register_kernel;
use super::{q_hc_pre, q_hc_up};
use crate::plan::cx::{B, PlanLoad};
use crate::plan::frag::Frag;
use konyok_core::Result;
use konyok_ir::kernel::{Encoder, LoadCx, Prep};
use konyok_ir::{Match, NodeId, Pat, SelectCx};
use konyok_mdf::resolved::Val;

/// The sublayer's combine: `hc_post(x, y, m)` (exported: the next combine reads its residual).
pub(crate) const POST: Pat = Pat::Op {
    brick: "hc_post",
    args: &[Pat::Any("x0"), Pat::Any("y"), Pat::Any("mp")],
    bind: "post",
    export: true,
};

/// `hc_collapse(post?(..), hc_mix(x))`.
pub(crate) const PAT: Pat = Pat::Op {
    brick: "hc_collapse",
    args: &[
        Pat::Opt(&POST),
        Pat::Op {
            brick: "hc_mix",
            args: &[Pat::Any("x")],
            bind: "mix",
            export: true,
        },
    ],
    bind: "collapse",
    export: false,
};

register_kernel!(Q_HC, "q_hc", PAT, guard, prepare, emit);

/// The kernel's part: `hc_mix`'s arguments.
#[derive(Clone, Debug)]
pub(crate) struct HcK {
    pub h: HcW,
    /// The scatter weights of the combine into `x` (`post`), if the site combines first.
    pub post: Option<B>,
    pub norm: bool,
    /// Where this site's raw inject goes.
    pub inj: Option<B>,
    pub il: i32,
    /// `hc_attn` (else `hc_ffn`).
    pub attn: bool,
}

impl HcK {
    /// The pre-mix's combine operands: the scatter weights it reads, the inject weight and where the
    /// inject goes (a buffer it does not use where the site has none), and whether it injects.
    pub fn combine(&self, a: &Act) -> (B, B, B, bool) {
        let post = self.post.clone().unwrap_or_else(|| a.bo.clone());
        match (&self.h.inject, &self.inj) {
            (Some(w), Some(out)) => (post, w.buf.clone(), out.clone(), true),
            _ => (post, self.h.norm.clone(), a.xn.clone(), false),
        }
    }
}

/// The head's mix (`post: false`) is not a site.
fn guard(m: &Match, cx: &SelectCx<'_>) -> bool {
    q::bound(m, "mix")
        .is_ok_and(|mix| !matches!(q::attr_val(cx.g, mix, "post"), Some(Val::Bool(false))))
}

/// `hc_mix`'s `spl`: threadgroups per stream of the pre-mix.
pub(crate) fn spl(hp: &Hp, nt: usize) -> usize {
    if nt <= GEMV_T {
        q::hc_spl(hp.n_embd)
    } else {
        1
    }
}

/// `hc_mix`'s `pre`: prefill writes the normed rows also as half for the down GEMM (exact), or only
/// as half, which the up-mix then reads, unless `KONYOK_Q4X_HC_EXACT=1`.
pub(crate) fn pre(hp: &Hp, h: &HcW, nt: usize, norm: bool) -> bool {
    let (n, hc) = (hp.n_embd, hp.hc);
    nt > GEMV_T
        && norm
        && spl(hp, nt) == 1
        && hc == 4
        && h.up_il.is_some()
        && h.down.k == hc * n
        && n <= 6144
}

/// Whether the staged up-mix ([`super::shared_q::up_mix`]) takes this site: Q8_0 rows of at most 512
/// values, up to four streams, and a width of whole tiles of eight values. Any other site takes the
/// general product and `q_hc_mixed`.
pub(crate) fn staged(hp: &Hp, h: &HcW) -> bool {
    h.up.ty == Q8_0 && hp.hc_lr <= 512 && hp.n_embd.is_multiple_of(8) && hp.hc <= 4
}

fn prepare(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let mix = q::bound(m, "mix")?;
    let post = m.nodes.iter().any(|n| n.bind == "post");
    let il = q::layer(g, mix) as i32;
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let a = Act::of(ld, &hp);
    let h = q::hc_w(ld, &hp, mix, true)?;
    let attn = attention_site(ld, mix)?;
    let (pin, inj) = if attn {
        (a.inj_f.clone(), a.inj_a.clone())
    } else {
        (a.inj_a.clone(), a.inj_f.clone())
    };
    let s = Sq::none(&a);
    let k = Knobs::of(ld);
    Ok(Pre(Cx {
        hp,
        l: HcK {
            h,
            post: post.then_some(pin),
            norm: true,
            inj: Some(inj),
            il,
            attn,
        },
        a,
        s,
        k,
        st: St {
            il,
            ..St::default()
        },
    })
    .prep())
}

/// Whether the mix is an `hc_attn` site (else `hc_ffn`), by the name its weights have in the file:
/// those the kernel reads ([`HcW`]) may be converted at load and then have none.
fn attention_site(load: &mut PlanLoad, mix: NodeId) -> Result<bool> {
    for weight in ["down", "up"] {
        let stored = load.wt(mix, weight)?;
        if let Some((_, name)) = q::file_of(load, &stored) {
            return Ok(!name.contains("hc_ffn"));
        }
    }
    Ok(true)
}

pub(crate) fn frags<'a>() -> [Frag<Cx<HcK>, QEnc<'a>>; 2] {
    [
        Frag {
            id: "F-q-07",
            emit: q_hc_pre::emit,
        },
        Frag {
            id: "F-q-08",
            emit: q_hc_up::emit,
        },
    ]
}

/// The prologue: `self.xa_key = None`.
pub(crate) fn prologue(e: &mut QEnc<'_>) {
    e.set_xa_key(None);
}

fn emit(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let mut c = Pre::<HcK>::of(p, e)?;
    let mut e = QEnc::new(e);
    prologue(&mut e);
    q::run(&frags(), &mut c, &mut e)?;
    if c.l.attn && c.l.post.is_some() && e.only().is_none() {
        let (n, hc, nt) = (c.hp.n_embd, c.hp.hc, c.st.nt);
        let xi = e.xi();
        let xb = c.a.xs[xi].clone();
        e.tap("l_last", c.l.il - 1, &xb, n, hc * nt.min(c.k.tap_rows))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::cx::Wt;
    use konyok_ir::kernel::{BufId, BufRef};

    fn w(ty: u32, k: usize, rows: usize) -> Wt {
        Wt {
            buf: B(BufRef {
                id: BufId::W(0),
                off: 0,
                len: 0,
            }),
            fmt: crate::metal::fmt::Fmt::of_ggml(ty),
            ty,
            k,
            rows,
            n_expert: 1,
            rb: k / 32 * 34,
        }
    }

    fn site(n: usize, lr: usize, il: bool) -> (Hp, HcW) {
        let hp = Hp {
            n_embd: n,
            hc: 4,
            hc_lr: lr,
            ..Hp::default()
        };
        let up = w(Q8_0, lr, 4 * n);
        let h = HcW {
            norm: up.buf.clone(),
            down: w(Q8_0, 4 * n, lr),
            up: up.clone(),
            inject: None,
            up_il: il.then_some(up),
        };
        (hp, h)
    }

    /// The prologue of `hc_mix` per `nt` (no `KONYOK_Q4X_*` set): Flash-Next (2560: 10 threadgroups per
    /// stream), Qwen4 (2048: 8), dense 27B (5120: 10); the prefill half operand only with `up_il`.
    #[test]
    fn prologue_tables() {
        for (n, s) in [(2560, 10), (2048, 8), (5120, 10)] {
            let (hp, h) = site(n, 320, true);
            let want: Vec<(usize, usize)> =
                (1..=12).map(|t| (t, if t <= 8 { s } else { 1 })).collect();
            assert_eq!(q::table(12, |t| spl(&hp, t)), want, "spl {n}");
            let want: Vec<(usize, bool)> = (1..=12).map(|t| (t, t > 8)).collect();
            assert_eq!(q::table(12, |t| pre(&hp, &h, t, true)), want, "pre {n}");
            assert!(
                q::table(12, |t| pre(&hp, &h, t, false))
                    .iter()
                    .all(|p| !p.1)
            );
            let (hp, h) = site(n, 320, false);
            assert!(q::table(12, |t| pre(&hp, &h, t, true)).iter().all(|p| !p.1));
        }
    }

    /// A width with a rest over tiles of eight, and a rank above 512, take the general path.
    #[test]
    fn staged_sites() {
        for (width, rank, want) in [
            (2048, 256, true),
            (2560, 320, true),
            (2048, 288, true),
            (2048, 544, false),
            (2052, 256, false),
        ] {
            let (hp, h) = site(width, rank, false);
            assert_eq!(staged(&hp, &h), want, "width {width}, rank {rank}");
        }
    }
}
