// SPDX-License-Identifier: Apache-2.0

//! Task B13-short_conv (T-B, H): brick `short_conv`; accept `cargo test -p konyok-bricks --test b_short_conv`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a[T,C] → a[T,C]; state `Recurrent`. Attrs: `taps` 2..=64 (required); `act` none | silu
//! (default none). Weights: `k[C,taps]`. Eval per sequence: the window is the first `(taps−1)·C`
//! values of `per_seq[slot]`; `konyok_gdn::reference::short_conv(1, rows, C, taps, x, window, k)`, then
//! `act` (`konyok_ops::reference::silu`); the new window replaces the old one, the rest of the state is
//! untouched. Reference: konyok-gdn `ShortConvKernel`.

use crate::attr::prelude::*;
use konyok_gdn::reference::short_conv;

use crate::attr::{bad, f32s, int, kinds, need, only, row, ty, weight, word};

#[derive(Debug)]
pub struct ShortConv;

impl Plugin for ShortConv {
    fn id(&self) -> &'static str {
        "short_conv"
    }
}

/// The `taps` attr (2..=64, required).
fn taps_of(a: &Attrs) -> Result<usize> {
    Ok(need(int(a, "taps", 2, 64)?, "taps")? as usize)
}

impl Brick for ShortConv {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["taps", "act"])?;
        let taps = taps_of(a)?;
        word(a, "act", &["none", "silu"])?;
        kinds("short_conv", ins, &[VKind::Act])?;
        let c = match row(&ins[0])?.as_slice() {
            [c] => *c,
            _ => return Err(bad("short_conv: input row must be one dim C")),
        };
        Ok(Sig {
            outs: vec![ty(VKind::Act, &[c])],
            weights: vec![WTy {
                slot: "k",
                shape: vec![u64::from(c), taps as u64],
                optional: false,
            }],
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
        let taps = taps_of(a)?;
        let silu = word(a, "act", &["none", "silu"])? == Some("silu");
        let [x] = ins else {
            return Err(bad("short_conv: one input"));
        };
        let (shape, x) = f32s(x)?;
        let c = *shape
            .get(1)
            .ok_or_else(|| bad("short_conv: input [T, C]"))?;
        let Some(Some(kw)) = w.first() else {
            return Err(bad("short_conv: weight k required"));
        };
        let k = weight(kw)?;
        let st = st.ok_or_else(|| bad("short_conv: recurrent state required"))?;
        let win = (taps - 1) * c;
        let mut y = vec![0.0; x.len()];
        for s in seqs {
            let (r0, r1) = (s.rows.start * c, s.rows.end * c);
            let buf = st
                .per_seq
                .get_mut(s.slot)
                .filter(|b| b.len() >= win)
                .ok_or_else(|| bad("short_conv: state slot too short"))?;
            let (ys, nw) = short_conv(1, s.rows.len(), c, taps, &x[r0..r1], &buf[..win], &k)?;
            buf[..win].copy_from_slice(&nw);
            y[r0..r1].copy_from_slice(&ys);
        }
        if silu {
            konyok_ops::reference::silu(&mut y);
        }
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: y,
        }])
    }
}

konyok_core::register!(BrickRegistry, ShortConv);
