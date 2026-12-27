// SPDX-License-Identifier: Apache-2.0

//! Task M4-L52 (H), template T-L: launcher `q.moe_cube_gemv` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gemv` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs` lines 2198–2314).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S7 (`moe.rs`, `moe_cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [has_gate, nz, xdiv, has_down, down.1, has_shared, + per bank `[fmt, rows, cols, rb, stride]` in the order w, gate, shared.0]; a bank (`BankRef`) = its buffer in `bufs` and `[fmt, rows, cols, rb, stride]` in `a`.
//! Bufs: [w, (gate), x, ids, (down.0), (shared.0 bank, shared.1, shared.2), out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::moe_cube::{BankRef, gemv_into};

/// `a` unpacked per the header: the flags / counts, then the bank words `[fmt, rows, cols, rb,
/// stride]` of w, (gate), (shared.0); an absent optional bank adds nothing.
#[derive(Debug)]
struct Args {
    has_gate: bool,
    nz: usize,
    xdiv: usize,
    has_down: bool,
    down_k: usize,
    has_shared: bool,
    banks: Vec<[u32; 5]>,
}

fn unpack(a: &[u32]) -> Result<Args> {
    let [hg, nz, xdiv, hd, dk, hs, ..] = a else {
        return Err(Error::InvalidInput("q.moe_cube_gemv: short args".into()));
    };
    let (has_gate, has_down, has_shared) = (*hg != 0, *hd != 0, *hs != 0);
    if a.len() < 11 + 5 * usize::from(has_gate) + 5 * usize::from(has_shared) {
        return Err(Error::InvalidInput(
            "q.moe_cube_gemv: short bank args".into(),
        ));
    }
    let mut banks = Vec::with_capacity(1 + usize::from(has_gate) + usize::from(has_shared));
    banks.push([a[6], a[7], a[8], a[9], a[10]]);
    if has_gate {
        banks.push([a[11], a[12], a[13], a[14], a[15]]);
    }
    if has_shared {
        let i = if has_gate { 16 } else { 11 };
        banks.push([a[i], a[i + 1], a[i + 2], a[i + 3], a[i + 4]]);
    }
    Ok(Args {
        has_gate,
        nz: *nz as usize,
        xdiv: *xdiv as usize,
        has_down,
        down_k: *dk as usize,
        has_shared,
        banks,
    })
}

/// `gemv_shape()` (`moe_cube.rs`; `KONYOK_MOE_GEMV=groups,rpc`): the same parse and the same default
/// (4, 2); the `with_gemv_shape` override is a test hook, not an env static, so `describe` skips it.
fn shape() -> (usize, usize) {
    let Some(v) = crate::knobs::moe::get().gemv.as_deref() else {
        return (4, 2);
    };
    let nums: Vec<usize> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
    match nums.as_slice() {
        [g, r, ..] if (1..=8).contains(g) && (1..=8).contains(r) => (*g, *r),
        _ => (4, 2),
    }
}

/// One bank: its buffer and its `[fmt, rows, cols, rb, stride]` words.
fn bank(b: [u32; 5], words: CubeTensor) -> BankRef {
    let [fmt, rows, cols, rb, stride] = b;
    BankRef {
        words,
        fmt,
        rb: rb as usize,
        stride: stride as usize,
        rows: rows as usize,
        cols: cols as usize,
    }
}

/// `q.moe_cube_gemv`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_cube_gemv"
    }
}

impl Launcher for L {
    /// The wrapper's `runs_on` (plane ops, planes of at least 32 lanes, cubes of 256 units) and,
    /// on it, the one dispatch `gemv` would issue for `a`: `moe_gemv_down_ps` (the slots in
    /// parallel; the `KONYOK_MOE_GEMV_PS` branch) or `moe_gemv`. Binding bytes, in binding order,
    /// derived from `a`: the words bindings carry the bank's per-expert bytes (`stride`; the
    /// bank's expert count is not in `a`), `x` is `[nz / xdiv, cols]` f32, `ids` `[nz]` i32,
    /// `wts` `[nz]` f32 (down) else `x`, `gl` `[layers]` f32 (shared) else `x`, `sx`
    /// `[layers, shared cols]` f32 (shared) else `x`, `out` `[layers, rows]` f32.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if !caps.plane_ops
            || caps.plane[0] < 32
            || caps.max_units < 256
            || caps.max_cube_dim[0] < 256
        {
            return None;
        }
        let p = unpack(a).ok()?;
        let [_, wrows, wcols, _, wstride] = p.banks[0];
        let (rows, cols, stride) = (wrows as usize, wcols as usize, wstride as usize);
        let (layers, nslot) = if p.has_down {
            (p.nz / p.down_k.max(1), p.down_k)
        } else {
            (p.nz, 1)
        };
        let (groups, rpc) = shape();
        let su = if p.has_down && cols == 512 {
            let su = crate::knobs::moe::get()
                .gemv_su
                .map(|v| v as usize)
                .filter(|v| [1, 2, 4, 8].contains(v))
                .unwrap_or(1);
            if nslot % su == 0 { su } else { 1 }
        } else {
            1
        };
        let ps = crate::knobs::moe::get()
            .gemv_ps
            .map(|v| v as usize)
            .filter(|v| [0, 1, 2, 4].contains(v))
            .unwrap_or(0);
        let xb = 4 * (p.nz / p.xdiv.max(1)) * cols;
        let sb = 1 + usize::from(p.has_gate);
        let (sxb, glb, ws) = if p.has_shared {
            let sc = p.banks[sb][2] as usize;
            (4 * layers * sc, 4 * layers, p.banks[sb][4] as usize)
        } else {
            (xb, xb, stride)
        };
        let wg = if p.has_gate {
            p.banks[1][4] as usize
        } else {
            stride
        };
        let (idb, wtsb) = (4 * p.nz, if p.has_down { 4 * p.nz } else { xb });
        let outb = 4 * layers * rows;
        let (name, cubes, sizes) = if p.has_down && ps > 0 && (1..=8).contains(&nslot) && su == 1 {
            let s = [stride, ws, xb, sxb, idb, wtsb, glb, outb].map(|v| v as u64);
            ("moe_gemv_down_ps", rows.div_ceil(ps), s.into())
        } else {
            let s = [stride, wg, ws, xb, sxb, idb, wtsb, glb, outb].map(|v| v as u64);
            ("moe_gemv", rows.div_ceil(groups * rpc), s.into())
        };
        Some(vec![Disp {
            name: name.to_string(),
            grid: [u32::try_from(cubes).ok()?, 1, u32::try_from(layers).ok()?],
            sizes,
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let p = unpack(a)?;
        let (hg, hd, hs) = (
            usize::from(p.has_gate),
            usize::from(p.has_down),
            usize::from(p.has_shared),
        );
        if bufs.len() != 4 + hg + hd + 3 * hs {
            return Err(Error::InvalidInput("q.moe_cube_gemv: buffer count".into()));
        }
        let w = bank(p.banks[0], bufs[0].clone());
        let g = p.has_gate.then(|| bank(p.banks[1], bufs[1].clone()));
        let si = 3 + hg + hd;
        let sb = p
            .has_shared
            .then(|| bank(p.banks[1 + hg], bufs[si].clone()));
        let shared = sb.as_ref().map(|b| (b, &bufs[si + 1], &bufs[si + 2]));
        let out = bufs
            .last()
            .ok_or_else(|| Error::Internal("q.moe_cube_gemv: no output".into()))?;
        gemv_into(
            &w,
            g.as_ref(),
            &bufs[1 + hg],
            &bufs[2 + hg],
            [p.nz, p.xdiv],
            p.has_down.then(|| (&bufs[3 + hg], p.down_k)),
            shared,
            out,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
