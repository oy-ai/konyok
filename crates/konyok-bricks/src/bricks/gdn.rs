// SPDX-License-Identifier: Apache-2.0

//! Task B14-gdn (T-B, H): brick `gdn`; accept `cargo test -p konyok-bricks --test b_gdn`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (c a[T,C], α a[T,Gv], β a[T,Gv]) → a[T,Gv·d]; state `Recurrent`. Attrs: `k_heads` (Gk),
//! `v_heads` (Gv, a multiple of Gk), `d` 1..=1024 (required; both heads 1..=1024); `eps` in (0, 1]
//! (default 1e-6); C = 2·Gk·d + Gv·d. Weights: `dt[Gv]`, `a[Gv]`. Eval per sequence: c = [q | k | v]
//! (Gk·d, Gk·d, Gv·d); q and k L2-normed per head (`konyok_ops::reference::l2_norm_rows(.., d, eps)`);
//! the state is the last Gv·d·d values of `per_seq[slot]`; `konyok_gdn::reference::step_ggml` with
//! `HostGates::Raw { alpha: α, beta: β, dt_bias: dt, a }`; the new state written back.
//! Reference: konyok-gdn `GdnKernel::forward`.

use crate::attr::{bad, f32s, int, kinds, need, num, only, row, ty, weight};
use crate::attr::prelude::*;
use konyok_gdn::reference::{HostGates, HostGdn, step_ggml};
use konyok_ir::VTy;
use konyok_ops::reference::l2_norm_rows;

#[derive(Debug)]
pub struct Gdn;

impl Plugin for Gdn {
    fn id(&self) -> &'static str {
        "gdn"
    }
}

/// The attrs, checked: (Gk, Gv, d, eps).
fn dims(a: &Attrs) -> Result<(usize, usize, usize, f32)> {
    only(a, &["k_heads", "v_heads", "d", "eps"])?;
    let gk = need(int(a, "k_heads", 1, 1024)?, "k_heads")?;
    let gv = need(int(a, "v_heads", 1, 1024)?, "v_heads")?;
    let d = need(int(a, "d", 1, 1024)?, "d")?;
    let eps = num(a, "eps")?.unwrap_or(1e-6);
    if gv % gk != 0 {
        return Err(bad(format!(
            "v_heads {gv} is not a multiple of k_heads {gk}"
        )));
    }
    if !(eps > 0.0 && eps <= 1.0) {
        return Err(bad(format!("eps {eps}: want a number in (0, 1]")));
    }
    Ok((gk as usize, gv as usize, d as usize, eps as f32))
}

impl Brick for Gdn {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let (gk, gv, d, _) = dims(a)?;
        kinds("gdn", ins, &[VKind::Act; 3])?;
        let c = (2 * gk * d + gv * d) as u32;
        let gv32 = gv as u32;
        if row(&ins[0])? != [c] || row(&ins[1])? != [gv32] || row(&ins[2])? != [gv32] {
            return Err(bad(format!(
                "gdn: inputs c[T,{c}], alpha[T,{gv}], beta[T,{gv}] expected, got {ins:?}"
            )));
        }
        let gate = |slot: &'static str| WTy {
            slot,
            shape: vec![gv as u64],
            optional: false,
        };
        Ok(Sig {
            outs: vec![ty(VKind::Act, &[(gv * d) as u32])],
            weights: vec![gate("dt"), gate("a")],
            state: Some(StateKind::Recurrent),
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let (gk, gv, d, eps) = dims(a)?;
        let [c_in, al_in, be_in] = ins else {
            return Err(bad("gdn: inputs c, alpha, beta expected"));
        };
        let ch = 2 * gk * d + gv * d;
        let (cs, c) = f32s(c_in)?;
        let (als, al) = f32s(al_in)?;
        let (bes, be) = f32s(be_in)?;
        let t = match cs {
            [t, n] if *n == ch && c.len() == t * ch => *t,
            _ => return Err(bad(format!("gdn: c shape {cs:?}, want [T, {ch}]"))),
        };
        if als != [t, gv] || bes != [t, gv] {
            return Err(bad(format!(
                "gdn: alpha {als:?} / beta {bes:?}, want [{t}, {gv}]"
            )));
        }
        let gate = |i: usize| -> Result<Vec<f32>> {
            let wt = w
                .get(i)
                .copied()
                .flatten()
                .ok_or_else(|| bad("gdn: weight missing"))?;
            if wt.shape != [gv as u64] {
                return Err(bad(format!(
                    "gdn: weight {i} shape {:?}, want [{gv}]",
                    wt.shape
                )));
            }
            weight(&wt)
        };
        let (dt, a_w) = (gate(0)?, gate(1)?);
        let st = st.ok_or_else(|| bad("gdn: the recurrent state is required"))?;
        let cells = gv * d * d;
        let mut out = vec![0.0f32; t * gv * d];
        for s in seqs {
            let r = s.rows.clone();
            if r.start > r.end || r.end > t {
                return Err(bad(format!("gdn: rows {r:?} outside T = {t}")));
            }
            let buf = st
                .per_seq
                .get_mut(s.slot)
                .ok_or_else(|| bad(format!("gdn: no state slot {}", s.slot)))?;
            let m = buf
                .len()
                .checked_sub(cells)
                .ok_or_else(|| bad(format!("gdn: state shorter than Gv·d·d = {cells}")))?;
            let cr = &c[r.start * ch..r.end * ch];
            let part = |lo: usize, width: usize| -> Vec<f32> {
                cr.chunks(ch)
                    .flat_map(|x| &x[lo..lo + width])
                    .copied()
                    .collect()
            };
            let (mut q, mut k, v) = (
                part(0, gk * d),
                part(gk * d, gk * d),
                part(2 * gk * d, gv * d),
            );
            l2_norm_rows(&mut q, d, eps)?;
            l2_norm_rows(&mut k, d, eps)?;
            let p = HostGdn {
                batch: 1,
                seq: r.len(),
                n_k_heads: gk,
                n_v_heads: gv,
                d,
                q: &q,
                k: &k,
                v: &v,
                gates: HostGates::Raw {
                    alpha: &al[r.start * gv..r.end * gv],
                    beta: &be[r.start * gv..r.end * gv],
                    dt_bias: &dt,
                    a: &a_w,
                },
                state: &buf[m..],
            };
            let o = step_ggml(&p)?;
            out[r.start * gv * d..r.end * gv * d].copy_from_slice(&o.out);
            buf[m..].copy_from_slice(&o.state);
        }
        Ok(vec![HostVal::F32 {
            shape: vec![t, gv * d],
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, Gdn);
