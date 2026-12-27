// SPDX-License-Identifier: Apache-2.0

//! Task B16-hadamard (T-B, H): brick `hadamard`; accept `cargo test -p konyok-bricks --test b_hadamard`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a → a (same type). Attrs: `block` a power of two ≥ 2 dividing the last dim W (required).
//! Weights: `signs?[W]`. Eval: `x · signs` along the last dim, then
//! `konyok_ops::hadamard::fwht_blocks(x, block)`. Reference: konyok-ops `hadamard.rs`.
//! konyok M4-C2 (the hoisted transforms of `konyok_ir::lower`, additive): `perm: [hd, nk, rep]`
//! (hd·nk·rep = W) regroups each row first, tiled `[hd, nk, rep]` → grouped `[hd, rep, nk]`
//! (`out[i + hd·(j + rep·k)] = in[i + hd·(k + nk·j)]`, a no-op when rep = 1); `inverse: true`
//! (no perm) rotates first and applies the signs after (`InverseHadamardAfterLookup`). Both as
//! `konyok_loader::transform::InputTransform::apply_reference`.

use crate::attr::{bad, f32s, flag, int, ints, kinds, need, only, row, weight};
use crate::attr::prelude::*;
use konyok_ops::hadamard::fwht_blocks;

#[derive(Debug)]
pub struct Hadamard;

impl Plugin for Hadamard {
    fn id(&self) -> &'static str {
        "hadamard"
    }
}

impl Brick for Hadamard {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["block", "perm", "inverse"])?;
        kinds("hadamard", ins, &[VKind::Act])?;
        let width = row(&ins[0])?
            .last()
            .copied()
            .ok_or_else(|| bad("hadamard: no dim"))?;
        let block = need(int(a, "block", 2, i64::from(width))?, "block")? as u32;
        if !block.is_power_of_two() || width % block != 0 {
            return Err(bad(format!(
                "hadamard: block {block} must be a power of two dividing {width}"
            )));
        }
        if let Some(p) = perm(a)?
            && p.iter().product::<usize>() != width as usize
        {
            return Err(bad(format!("hadamard: perm {p:?} does not cover {width}")));
        }
        Ok(Sig {
            outs: vec![ins[0].clone()],
            weights: vec![WTy {
                slot: "signs",
                shape: vec![u64::from(width)],
                optional: true,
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
        let block = need(int(a, "block", 2, i64::from(u32::MAX))?, "block")? as usize;
        let (shape, data) = f32s(&ins[0])?;
        let mut x = data.to_vec();
        let width = shape
            .last()
            .copied()
            .ok_or_else(|| bad("hadamard: scalar input"))?;
        if let Some([hd, nk, rep]) = perm(a)?
            && rep > 1
        {
            if hd * nk * rep != width {
                return Err(bad(format!(
                    "hadamard: perm [{hd}, {nk}, {rep}] does not cover {width}"
                )));
            }
            for r in x.chunks_exact_mut(width) {
                let src = r.to_vec();
                for j in 0..rep {
                    for k in 0..nk {
                        let (s, d) = (hd * (k + nk * j), hd * (j + rep * k));
                        r[d..d + hd].copy_from_slice(&src[s..s + hd]);
                    }
                }
            }
        }
        let inverse = flag(a, "inverse")? == Some(true);
        if inverse {
            fwht_blocks(&mut x, block)?;
        }
        if let Some(Some(s)) = w.first() {
            let signs = weight(s)?;
            if signs.len() != width {
                return Err(bad(format!(
                    "hadamard: signs has {} values, want {width}",
                    signs.len()
                )));
            }
            for (i, v) in x.iter_mut().enumerate() {
                *v *= signs[i % width];
            }
        }
        if !inverse {
            fwht_blocks(&mut x, block)?;
        }
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: x,
        }])
    }
}

/// The `perm` attr: `[hd, nk, rep]`, each ≥ 1; refused together with `inverse: true`.
fn perm(a: &Attrs) -> Result<Option<[usize; 3]>> {
    let Some(p) = ints(a, "perm", 1, 1 << 20)? else {
        return Ok(None);
    };
    let [hd, nk, rep] = p[..] else {
        return Err(bad("hadamard: perm wants [hd, nk, rep]"));
    };
    if flag(a, "inverse")? == Some(true) {
        return Err(bad("hadamard: perm with inverse"));
    }
    Ok(Some([hd as usize, nk as usize, rep as usize]))
}

konyok_core::register!(BrickRegistry, Hadamard);
