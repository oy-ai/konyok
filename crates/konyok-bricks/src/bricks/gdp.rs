// SPDX-License-Identifier: Apache-2.0

//! Brick `gdp`: the gated delta product — the brick `gdn` with `steps` delta-rule steps per token
//! and value rows of their own size.
//!
//! (c a[T,C], α a[T,Hv], β a[T,R·Hv]) → a[T,Hv·dv]; state `Recurrent`. Attrs: `k_heads` (Hk),
//! `v_heads` (Hv, a multiple of Hk), `k_dim` (dk), `v_dim` (dv), `steps` (R, 1..=16); `eps` in
//! (0, 1] (default 1e-6); C = R·Hv·dv + (R+1)·Hk·dk. Weights: `dt[Hv]`, `a[Hv]`. Columns of `c`
//! per row: `v` of steps 0..R (each Hv·dv), then `k` of steps 0..R (each Hk·dk), then `q`
//! (Hk·dk); columns of `beta`: step 0 for all heads, then step 1, and so on. Eval per sequence:
//! each key head is repeated Hv/Hk times in a row (value head h reads key head h / (Hv/Hk)) and
//! `konyok_gdn::gdp::reference::step` runs with `key_heads = value_heads = Hv`, raw gates and
//! `l2_eps: Some(eps)` (it L2-normalises q and k itself); the state is the last Hv·dv·dk values
//! of `per_seq[slot]`.

use crate::attr::{bad, f32s, int, kinds, need, num, only};
use crate::attr::prelude::*;
use crate::gated;
use konyok_gdn::gdp::reference::step;
use konyok_gdn::gdp::{GdpHostGates, HostGdp};
use konyok_ir::VTy;

#[derive(Debug)]
pub struct Gdp;

impl Plugin for Gdp {
    fn id(&self) -> &'static str {
        "gdp"
    }
}

/// The attrs, checked: (Hk, Hv, dk, dv, R, eps).
fn dims(a: &Attrs) -> Result<(usize, usize, usize, usize, usize, f32)> {
    only(a, &["k_heads", "v_heads", "k_dim", "v_dim", "steps", "eps"])?;
    let key_heads = need(int(a, "k_heads", 1, 1024)?, "k_heads")?;
    let value_heads = need(int(a, "v_heads", 1, 1024)?, "v_heads")?;
    let key_dim = need(int(a, "k_dim", 1, 1024)?, "k_dim")?;
    let value_dim = need(int(a, "v_dim", 1, 1024)?, "v_dim")?;
    let steps = need(int(a, "steps", 1, 16)?, "steps")?;
    let eps = num(a, "eps")?.unwrap_or(1e-6);
    gated::check_gates(key_heads, value_heads, eps)?;
    Ok((
        key_heads as usize,
        value_heads as usize,
        key_dim as usize,
        value_dim as usize,
        steps as usize,
        eps as f32,
    ))
}

impl Brick for Gdp {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let (key_heads, value_heads, key_dim, value_dim, steps, _) = dims(a)?;
        kinds("gdp", ins, &[VKind::Act; 3])?;
        let width = steps * value_heads * value_dim + (steps + 1) * key_heads * key_dim;
        gated::gate_rows(
            "gdp",
            ins,
            width as u32,
            (steps * value_heads) as u32,
            (value_heads * value_dim) as u32,
            value_heads,
        )
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        if ins.len() != 3 {
            return Err(bad("gdp: inputs c, alpha, beta expected"));
        }
        let (key_heads, value_heads, key_dim, value_dim, steps, eps) = dims(a)?;
        let width = steps * value_heads * value_dim + (steps + 1) * key_heads * key_dim;
        let (t, rows) = match f32s(&ins[0])? {
            ([t, cols], data) if *cols == width && data.len() == t * width => (*t, data),
            (shape, _) => {
                return Err(bad(format!("gdp: c shape {shape:?}, want [T, {width}]")));
            }
        };
        let (alpha_shape, al) = f32s(&ins[1])?;
        let (beta_shape, be) = f32s(&ins[2])?;
        if alpha_shape != [t, value_heads] || beta_shape != [t, steps * value_heads] {
            let want = format!("[{t}, {value_heads}] / [{t}, {}]", steps * value_heads);
            return Err(bad(format!(
                "gdp: alpha {alpha_shape:?} / beta {beta_shape:?}, want {want}"
            )));
        }
        let (dt, a_weight) = gated::gates("gdp", w, value_heads)?;
        let st = st.ok_or_else(|| bad("gdp: the recurrent state is required"))?;
        let cells = value_heads * value_dim * key_dim;
        let rep = value_heads / key_heads;
        let value_span = steps * value_heads * value_dim;
        let mut out = vec![0.0f32; t * value_heads * value_dim];
        for s in seqs {
            let r = s.rows.clone();
            if r.start > r.end || r.end > t {
                return Err(bad(format!("gdp: rows {r:?} outside T = {t}")));
            }
            let buf = gated::cells("gdp", st, s.slot, cells)?;
            let n = r.len();
            let mut q = vec![0.0f32; n * value_heads * key_dim];
            let mut k = vec![0.0f32; n * steps * value_heads * key_dim];
            let mut v = vec![0.0f32; n * value_span];
            for (offset, token_row) in rows[r.start * width..r.end * width]
                .chunks(width)
                .enumerate()
            {
                v[offset * value_span..(offset + 1) * value_span]
                    .copy_from_slice(&token_row[..value_span]);
                for step in 0..steps {
                    let key_block = &token_row[value_span + step * key_heads * key_dim
                        ..value_span + (step + 1) * key_heads * key_dim];
                    let target = &mut k[(offset * steps + step) * value_heads * key_dim
                        ..(offset * steps + step + 1) * value_heads * key_dim];
                    for (head, head_row) in target.chunks_mut(key_dim).enumerate() {
                        let source = (head / rep) * key_dim;
                        head_row.copy_from_slice(&key_block[source..source + key_dim]);
                    }
                }
                let query_block = &token_row[width - key_heads * key_dim..width];
                let target =
                    &mut q[offset * value_heads * key_dim..(offset + 1) * value_heads * key_dim];
                for (head, head_row) in target.chunks_mut(key_dim).enumerate() {
                    let source = (head / rep) * key_dim;
                    head_row.copy_from_slice(&query_block[source..source + key_dim]);
                }
            }
            let p = HostGdp {
                batch: 1,
                seq: n,
                key_heads: value_heads,
                value_heads,
                key_dim,
                value_dim,
                householder: steps,
                q: &q,
                k: &k,
                v: &v,
                gates: GdpHostGates::Raw {
                    alpha: &al[r.start * value_heads..r.end * value_heads],
                    beta: &be[r.start * steps * value_heads..r.end * steps * value_heads],
                    dt_bias: &dt,
                    a: &a_weight,
                },
                state: buf,
                l2_eps: Some(eps),
            };
            let o = step(&p, false)?;
            out[r.start * value_heads * value_dim..r.end * value_heads * value_dim]
                .copy_from_slice(&o.out);
            buf.copy_from_slice(&o.state);
        }
        Ok(vec![HostVal::F32 {
            shape: vec![t, value_heads * value_dim],
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, Gdp);