// SPDX-License-Identifier: Apache-2.0

//! Task M4-L40 (H), template T-L: launcher `q.moe_gemv` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `gemv_into` (`crates/konyok-quant/src/cube/moe.rs`, M4-S7b; `DeviceBank` words as bufs).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule).
//! Bufs: `[w, (gate), x, ids, out]` (bank words as `CubeTensor`s).
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::moe_cube::portable_on;

use burn::tensor::{Int, Tensor};
use konyok_backend::burn_cubecl::CubeBackend;

use crate::cube::kq::{ALL_FMTS, KqFmt};
use crate::cube::moe::{DeviceBank, gemv_into};

/// The expert count of the bank the launch fixtures carry (qwen36-metal: `qwen35moe.expert_count`
/// = 256, `fixtures/headers/qwen36-metal.json`): the M4-S7b scope line carries no expert count,
/// and the `w` binding is the whole uploaded bank (`DeviceBank::words`, two padding words —
/// `upload_words`), so the fixtures' bank bytes come from their model.
const N_EXPERT: u64 = 256;

/// The scope line's `w.fmt.id()` as the format.
fn kq_fmt(v: u32) -> Option<KqFmt> {
    ALL_FMTS.get(v as usize).copied()
}

/// The uploaded bank's bytes (`upload_words`: packed words plus the two padding words).
fn bank_words(stride: u64) -> u64 {
    (stride * N_EXPERT).div_ceil(4) * 4 + 8
}

/// `a` unpacked: `[w.fmt.id(), has_gate, gate fmt id (0 without), nr, nsg, z, cols, rows, rb,
/// stride, xdiv, gate rb (0), gate stride (0)]`.
#[derive(Debug)]
struct Args {
    fmt: KqFmt,
    gate: Option<KqFmt>,
    nr: usize,
    nsg: usize,
    z: usize,
    cols: usize,
    rows: usize,
    rb: usize,
    stride: usize,
    xdiv: usize,
    gate_rb: usize,
    gate_stride: usize,
}

fn unpack(a: &[u32]) -> Option<Args> {
    let &[
        fmt,
        has_gate,
        gfmt,
        nr,
        nsg,
        z,
        cols,
        rows,
        rb,
        stride,
        xdiv,
        grb,
        gstride,
    ] = a.first_chunk::<13>()?;
    let fmt = kq_fmt(fmt)?;
    let gate = match has_gate {
        0 => None,
        _ => Some(kq_fmt(gfmt)?),
    };
    Some(Args {
        fmt,
        gate,
        nr: nr as usize,
        nsg: nsg as usize,
        z: z as usize,
        cols: cols as usize,
        rows: rows as usize,
        rb: rb as usize,
        stride: stride as usize,
        xdiv: xdiv as usize,
        gate_rb: grb as usize,
        gate_stride: gstride as usize,
    })
}

/// The wrapper's shape checks on tensor metadata that `a` carries: non-empty dimensions, the
/// `z / xdiv` split, and the bank strides the `DeviceBank` derives from `rows · rb`.
fn shaped(p: &Args) -> bool {
    p.nr > 0
        && p.nsg > 0
        && p.z > 0
        && p.cols > 0
        && p.rows > 0
        && p.xdiv > 0
        && p.z.is_multiple_of(p.xdiv)
        && p.stride == p.rows * p.rb
        && (p.gate.is_none() || p.gate_stride == p.rows * p.gate_rb)
}

/// `q.moe_gemv`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_gemv"
    }
}

impl Launcher for L {
    /// The hand MSL of [`gemv_into`] (`cube/moe.rs:1477–1522`, M4-S7b; moved from `gemv_id`
    /// `4c1df10:q:moe.rs:315–358`). Its applicability checks: the hand MSL on a device that
    /// compiles it (`msl_only`; the portable kernels take the launch on devices where `msl` is
    /// false or `KONYOK_MOE_PORTABLE` forces them, and that path is not this launcher's), the
    /// `z / xdiv` split and the bank strides. The launch: one `32·nsg`-thread `konyok_moe_gemv`
    /// dispatch, grid `[rows.div_ceil(nr·nsg), 1, z]`, bindings `w` (then `gate`), `x`, `ids`,
    /// `out`; the info words `[cols, rows, rb, stride, xdiv]` (then `gate rb`, `gate stride`).
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let p = unpack(a)?;
        if !shaped(&p) {
            return None;
        }
        if !caps.msl || (crate::knobs::moe::get().portable && portable_on(caps)) {
            return None;
        }
        let x = u64::try_from(p.z / p.xdiv)
            .ok()?
            .checked_mul(p.cols as u64)?
            .checked_mul(4)?;
        let ids = (p.z as u64).checked_mul(4)?;
        let out = (p.z as u64).checked_mul(p.rows as u64)?.checked_mul(4)?;
        let mut sizes = vec![bank_words(p.stride as u64)];
        if p.gate.is_some() {
            sizes.push(bank_words(p.gate_stride as u64));
        }
        sizes.extend([x, ids, out]);
        let mut info = vec![
            p.cols as u32,
            p.rows as u32,
            p.rb as u32,
            p.stride as u32,
            p.xdiv as u32,
        ];
        if p.gate.is_some() {
            info.extend([p.gate_rb as u32, p.gate_stride as u32]);
        }
        let tiles = u32::try_from((p.rows as u64).div_ceil((p.nr as u64) * (p.nsg as u64))).ok()?;
        Some(vec![Disp {
            name: "konyok_moe_gemv".into(),
            grid: [tiles, 1, u32::try_from(p.z).ok()?],
            sizes,
            info,
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let p = unpack(a)
            .ok_or_else(|| Error::InvalidInput(format!("q.moe_gemv: {} args, want 13", a.len())))?;
        let hg = usize::from(p.gate.is_some());
        if bufs.len() != 4 + hg {
            return Err(Error::InvalidInput(format!(
                "q.moe_gemv: {} bufs, want {}",
                bufs.len(),
                4 + hg
            )));
        }
        if !cx.caps.msl {
            return Err(Error::Unsupported(
                "q.moe_gemv: hand-written MSL, this device is not Metal".into(),
            ));
        }
        let bank = |t: &CubeTensor, fmt: KqFmt, rb: usize| DeviceBank {
            fmt,
            n_expert: N_EXPERT as usize,
            rows: p.rows,
            cols: p.cols,
            rb,
            words: Tensor::<1, Int>::from_primitive::<CubeBackend>(t.clone()),
        };
        let w = bank(&bufs[0], p.fmt, p.rb);
        let gate = p.gate.map(|fmt| bank(&bufs[1], fmt, p.gate_rb));
        let (x, ids, out) = (&bufs[1 + hg], &bufs[2 + hg], &bufs[3 + hg]);
        gemv_into(&w, gate.as_ref(), x, ids, [p.z, p.xdiv], out)
    }
}

konyok_core::register!(LaunchRegistry, L);
