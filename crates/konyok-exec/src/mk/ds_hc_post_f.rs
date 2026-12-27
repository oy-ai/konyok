// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-08 (H, T-M): the hyper-connection post of the ds family, `ds:metal/mod.rs` (at
//! `4c1df10`) lines `1907–1929` (attention post, `c.p.side == Side::Attn`: `fi_next` =
//! `c.st.fi`) and `2037–2060` (FFN post: `next`/`nl` = `c.st.next`, `has_next` = `c.st.has_next`,
//! `fnn` = `c.st.next`'s `hc_attn[0]` else `c.l.hc_ffn[0]`). `pcnt` = `c.a.cnt.at(16, 16)`,
//! `att` = `c.a.att`, `ffo` = `c.a.ffo`. The flag assignments (`ffn_cur_ready = true`,
//! `attn_cur_ready = true`, `pa_ready = has_next`) are dropped: the prologue computes them.
//! Substitution table: `mk/ds.rs`; context and buffers: `mk/ds_hc.rs`.
//!

use super::ds::DsEnc;
use super::ds_hc::{HcCx, Side};
use crate::plan::cx::B;
use konyok_core::Result;

/// One post: `stream + branch` by the mix `weights`, into `output`.
struct Post<'post> {
    stream: &'post B,
    branch: &'post B,
    weights: &'post [B; 3],
    /// The mix of the post: its partial dots (the dots mode) and its value.
    dots: &'post B,
    mixed: &'post B,
    output: &'post B,
    /// The mix that follows in the same launch: its `fn` weight and its partial dots.
    next_weight: &'post B,
    next_dots: &'post B,
    has_next: bool,
    /// The pre-norm the last threadgroup runs after the post (`post_pre`).
    norm: Option<&'post B>,
}

impl Post<'_> {
    fn emit(&self, c: &HcCx, e: &mut DsEnc<'_>) -> Result<()> {
        let nt = e.step().nt;
        let width = c.p.n as u64;
        let (eps, heps, iters) = (c.p.eps, c.p.heps, c.p.iters);
        let (scale, base) = (&self.weights[1], &self.weights[2]);
        if c.st.dots {
            let mut bufs = vec![
                self.stream,
                self.branch,
                self.dots,
                scale,
                base,
                self.output,
                self.next_weight,
                self.next_dots,
            ];
            let norm_count = c.a.cnt.at(16, 16);
            let (name, entry) = match self.norm {
                Some(norm) => {
                    bufs.extend([&norm_count, scale, base, norm, &c.a.cur, self.dots]);
                    ("hc_post_dn", "ds_hc_post_dn")
                }
                None => ("hc_post_d", "ds_hc_post_d"),
            };
            let pipeline = e.pso(entry)?;
            e.dispatch(
                name,
                &pipeline,
                &bufs,
                &[width, eps, heps, iters, 1, u64::from(self.has_next)],
                (20, nt, 4),
                256,
            );
            return Ok(());
        }
        let grid = (c.p.n.div_ceil(256), nt, 1);
        let (stream, branch, mixed) = (self.stream, self.branch, self.mixed);
        if c.st.fuse {
            let pipeline = e.pso("ds_hc_post_m")?;
            let bufs = [stream, branch, mixed, scale, base, self.output];
            e.dispatch(
                "hc_post",
                &pipeline,
                &bufs,
                &[width, heps, iters],
                grid,
                256,
            );
        } else {
            let pipeline = e.pso("ds_hc_post")?;
            let bufs = [stream, branch, mixed, self.output];
            e.dispatch("hc_post", &pipeline, &bufs, &[width], grid, 256);
        }
        Ok(())
    }
}

/// F-ds-08.
pub fn emit(c: &mut HcCx, e: &mut DsEnc<'_>) -> Result<()> {
    let (a, l, fi) = (&c.a, &c.l, c.st.fi);
    let post = if c.p.side == Side::Attn {
        Post {
            stream: &a.x[0],
            branch: &a.att,
            weights: &l.hc_attn,
            dots: &a.pa,
            mixed: &a.amix,
            output: &a.x[1],
            next_weight: &l.hc_ffn[0],
            next_dots: &a.pf[fi],
            has_next: true,
            norm: c.st.post_pre.then_some(&l.ffn_norm),
        }
    } else {
        let next = c.st.next.as_ref();
        Post {
            stream: &a.x[1],
            branch: &a.ffo,
            weights: &l.hc_ffn,
            dots: &a.pf[fi],
            mixed: &a.fmix[fi],
            output: &a.x[0],
            next_weight: next.map_or(&l.hc_ffn[0], |following| &following.hc_attn[0]),
            next_dots: &a.pa,
            has_next: next.is_some(),
            norm: next
                .filter(|_| c.st.post_pre)
                .map(|following| &following.attn_norm),
        }
    };
    post.emit(c, e)
}
