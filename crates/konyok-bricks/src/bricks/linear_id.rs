// SPDX-License-Identifier: Apache-2.0

//! Task B03-linear_id (T-B, H): brick `linear_id`; accept `cargo test -p konyok-bricks --test b_linear_id`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (a[T,I] or a[T,K,I], sel[T,K]) → a[T,K,out]. Attrs: `experts` 1..=4096, `out` 1..=2^24
//! (required). A 3-D input's K must equal sel's K. Weights: `bank[experts, out, I]`.
//! Eval: `y[t,k] = bank[id[t,k]] · x[t]` (or `x[t,k]`); an id ≥ experts is an error.
//! Reference: konyok-quant `cube/moe.rs::{gemv_id, gemm_id}` (oracle `konyok_ops::host::matmul` per pick).

use crate::attr::prelude::*;

use crate::attr::{bad, f32s, int, kinds, need, only, row, ty, weight};

#[derive(Debug)]
pub struct LinearId;

impl Plugin for LinearId {
    fn id(&self) -> &'static str {
        "linear_id"
    }
}

impl Brick for LinearId {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["experts", "out"])?;
        let experts = need(int(a, "experts", 1, 4096)?, "experts")?;
        let out = need(int(a, "out", 1, 1 << 24)?, "out")? as u32;
        kinds("linear_id", ins, &[VKind::Act, VKind::Sel])?;
        let sk = match ins[1].dims.as_slice() {
            [Dim::T, Dim::C(k)] => *k,
            _ => return Err(bad("linear_id: sel must be [T, K]")),
        };
        let (k, i) = match *row(&ins[0])?.as_slice() {
            [i] => (sk, i),
            [k, i] if k == sk => (k, i),
            _ => {
                return Err(bad(
                    "linear_id: a must be [T, I] or [T, K, I] with K = sel's K",
                ));
            }
        };
        Ok(Sig {
            outs: vec![ty(VKind::Act, &[k, out])],
            weights: vec![WTy {
                slot: "bank",
                shape: vec![experts as u64, u64::from(out), u64::from(i)],
                optional: false,
            }],
            state: None,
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
        let _ = (st, seqs);
        only(a, &["experts", "out"])?;
        let experts = need(int(a, "experts", 1, 4096)?, "experts")? as usize;
        let out = need(int(a, "out", 1, 1 << 24)?, "out")? as usize;
        let (xs, x) = f32s(&ins[0])?;
        let (k, ids) = match &ins[1] {
            HostVal::Sel { k, ids, .. } => (*k, ids),
            _ => return Err(bad("linear_id: sel input")),
        };
        let (t, i, shared) = match *xs {
            [t, i] => (t, i, true),
            [t, kk, i] if kk == k => (t, i, false),
            _ => return Err(bad(format!("linear_id: a {xs:?} against sel K {k}"))),
        };
        if x.len() != xs.iter().product::<usize>() || ids.len() != t * k {
            return Err(bad("linear_id: value sizes do not match their shapes"));
        }
        let bw = w
            .first()
            .and_then(|o| o.as_ref())
            .ok_or_else(|| bad("linear_id: bank weight is missing"))?;
        if bw.shape != [experts, out, i].map(|d| d as u64).as_slice() {
            return Err(bad(format!(
                "linear_id: bank {:?} is not [{experts}, {out}, {i}]",
                bw.shape
            )));
        }
        let bank = weight(bw)?;
        let mut y = vec![0f32; t * k * out];
        for (p, &e) in ids.iter().enumerate() {
            let e = e as usize;
            if e >= experts {
                return Err(bad(format!("linear_id: expert {e} is not below {experts}")));
            }
            let r = if shared { p / k } else { p };
            let xr = &x[r * i..(r + 1) * i];
            for (o, wr) in bank[e * out * i..(e + 1) * out * i]
                .chunks_exact(i)
                .enumerate()
            {
                y[p * out + o] = wr.iter().zip(xr).map(|(w, x)| w * x).sum();
            }
        }
        Ok(vec![HostVal::F32 {
            shape: vec![t, k, out],
            data: y,
        }])
    }
}

konyok_core::register!(BrickRegistry, LinearId);
