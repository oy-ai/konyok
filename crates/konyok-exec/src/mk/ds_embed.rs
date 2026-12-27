// SPDX-License-Identifier: Apache-2.0

//! Task S-ds-1 (S, T-S): the ds token embedding, `ds:metal/mod.rs` (at `4c1df10`):
//!
//! - `ds_embed` (root `embed`): the `embed` dispatch (`1610`) into the stream's buffer;
//! - `ds_inject` (root `inject(embed)`): the same for a token call; for embedding rows (an
//!   image's, `Engine::forward_embd` `1478–1495`, the call's register [`ds::REG_CALL`] set) the
//!   rows of the `media` input repeated over the `hc` lanes into the stream on the host
//!   (`1597–1609`): no launch. The chunk loop and the `want` filter of `forward_embd` are the
//!   caller's (a call holds at most `max_t` rows); a pipelined step never runs embedding rows.
//!
//! The stream is `c.a.x[0]` (the inject's output value: the embedding is written in place of
//! it, the engine's `xb[0]`), the token input `c.a.tok_src(step)` (`forward_chunk`'s
//! `tok_src`). Both kernels are written here (S): no fragments.

use super::ds::{self, Act, Cx, DsEnc, Hp, Knobs, ds_kernels};
use super::shared_ds::embed_words;
use crate::plan::cx::{B, Wt};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{BufRef, LoadCx, Prep};
use konyok_ir::{Match, Pat, SelectCx};
use std::sync::Arc;

/// `embed(tokens)`.
pub const P_EMBED: Pat = Pat::Op {
    brick: "embed",
    args: &[Pat::Any("tokens")],
    bind: "embed",
    export: false,
};

/// `inject(tokens, embed(tokens), media, media_pos)`.
pub const P_INJECT: Pat = Pat::Op {
    brick: "inject",
    args: &[
        Pat::Any("tokens"),
        P_EMBED,
        Pat::Any("media"),
        Pat::Any("media_pos"),
    ],
    bind: "inject",
    export: false,
};

ds_kernels! {
    K_EMBED = "ds_embed", P_EMBED, 0;
    K_INJECT = "ds_inject", P_INJECT, 1;
}

/// The kernel's parameters (the `embed` launch's words; the injected rows).
#[derive(Debug, Clone, PartialEq)]
pub struct EmbP {
    pub n: usize,
    pub hc: usize,
    /// `ds_inject`: the `media` input (the call's embedding rows, `[nt][n]` f32).
    pub media: Option<B>,
}

/// `Engine::tok_embd`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbW {
    pub tok_embd: Wt,
}

pub type EmbCx = Cx<EmbP, EmbW, ()>;

/// A ds embedding: four hyper-connection lanes (`lanes: hc`).
fn lanes(m: &Match, cx: &SelectCx<'_>) -> bool {
    ds::bound(m, "embed")
        .ok()
        .and_then(|n| cx.g.nodes.get(n as usize))
        .and_then(|n| ds::attr_i(n, "lanes"))
        .is_some_and(|l| l > 1)
}

/// An `embed` that an `inject` reads is `ds_inject`'s.
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let g = cx.g;
    match k.id {
        "ds_embed" => {
            let out = g.nodes[m.root as usize].outs.first().copied();
            lanes(m, cx)
                && !g
                    .nodes
                    .iter()
                    .any(|n| n.op == "inject" && out.is_some_and(|o| n.ins.contains(&o)))
        }
        _ => lanes(m, cx),
    }
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let x = ds::node(ld.g, m.root)?.outs[0];
    let ld = ds::plan_load(ld)?;
    let hp = Hp::of(ld)?;
    let embed = ds::bound(m, "embed")?;
    let tok_embd = ld.wt(embed, "table")?;
    let mut a = Act::default();
    a.io(ld);
    a.x[0] = Act::val(ld, &hp, x, 0, "x")?;
    let media = if k.id == "ds_inject" {
        let v = ds::val(m, "media")?;
        Some(ld.val(v, 0, "media", (hp.n_embd * 4) as u64))
    } else {
        None
    };
    let c: EmbCx = Cx {
        p: EmbP {
            n: hp.n_embd,
            hc: hp.hc,
            media,
        },
        hp: Arc::new(hp),
        l: EmbW { tok_embd },
        a,
        k: Knobs::from_env(),
        st: (),
    };
    Ok(Prep(Box::new(c)))
}

fn emit(k: &K, _m: &Match, p: &Prep, e: &mut DsEnc<'_>) -> Result<()> {
    let c: EmbCx = ds::prep_of(p)?;
    let (n, hc, nt) = (c.p.n, c.p.hc, e.step().nt);
    if k.id == "ds_inject" && ds::embd_call(e) {
        if e.step().pipe.is_some() {
            return Err(Error::Internal("embedding chunk shape".into()));
        }
        let media =
            c.p.media
                .clone()
                .ok_or_else(|| Error::Internal("ds_inject: no media".into()))?;
        let (src, dst) = (media.0.at(0, (nt * n * 4) as u64), c.a.x[0].0);
        return e.host(Box::new(move |io| rows_to_lanes(io, src, dst, nt, n, hc)));
    }
    let tok_src = c.a.tok_src(e.step());
    let xb = &c.a.x;
    let p_embed = e.pso("ds_embed")?;
    e.dispatch(
        "embed",
        &p_embed,
        &[&c.l.tok_embd.buf, &tok_src, &xb[0]],
        &embed_words(&c.l.tok_embd, n, hc),
        (n.div_ceil(256), nt, 1),
        256,
    );
    Ok(())
}

/// `[nt][n]` f32 rows at `src` into `[nt][hc][n]` at `dst` (`1602–1608`).
fn rows_to_lanes(
    io: &mut dyn konyok_ir::kernel::HostIo,
    src: BufRef,
    dst: BufRef,
    nt: usize,
    n: usize,
    hc: usize,
) -> Result<()> {
    let em = io.bytes(src).to_vec();
    if em.len() != nt * n * 4 {
        return Err(Error::Internal("embedding chunk shape".into()));
    }
    let mut rows = Vec::with_capacity(nt * hc * n * 4);
    for t in 0..nt {
        for _ in 0..hc {
            rows.extend_from_slice(&em[t * n * 4..(t + 1) * n * 4]);
        }
    }
    let out = io.bytes(dst);
    let len = rows.len();
    out.get_mut(..len)
        .ok_or_else(|| Error::Internal("ds_inject: stream buffer too small".into()))?
        .copy_from_slice(&rows);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_ir::kernel::{BufId, HostIo};

    struct Mem(Vec<u8>, Vec<u8>);

    impl HostIo for Mem {
        fn bytes(&mut self, b: BufRef) -> &mut [u8] {
            let v = if b.id == BufId::Scratch(0) {
                &mut self.0
            } else {
                &mut self.1
            };
            &mut v[b.off as usize..(b.off + b.len) as usize]
        }
        fn history(&self) -> &[u32] {
            &[]
        }
    }

    /// Each row lands in every lane, rows in order.
    #[test]
    fn rows_repeat_over_lanes() {
        let (nt, n, hc) = (2, 3, 4);
        let src: Vec<u8> = (0..nt * n).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let mut m = Mem(src, vec![0; nt * hc * n * 4]);
        let r = |id, len| BufRef {
            id,
            off: 0,
            len: len as u64,
        };
        rows_to_lanes(
            &mut m,
            r(BufId::Scratch(0), nt * n * 4),
            r(BufId::Scratch(1), nt * hc * n * 4),
            nt,
            n,
            hc,
        )
        .unwrap();
        let got: Vec<f32> =
            m.1.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
        let want: Vec<f32> = (0..nt)
            .flat_map(|t| (0..hc).flat_map(move |_| (0..n).map(move |j| (t * n + j) as f32)))
            .collect();
        assert_eq!(got, want);
    }
}
