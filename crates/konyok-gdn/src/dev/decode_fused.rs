// SPDX-License-Identifier: Apache-2.0

//! Task M4-L24 (H), template T-L: launcher `gdn.decode_fused` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gdn_cube_decode_fused` (`git show 4c1df10:crates/konyok-gdn/src/cube_kernels/imp.rs` lines 1594–1627) and `run_decode_fused_direct` (1901–2237: its block counters and launch shape).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S4 (`konyok-gdn/src/cube_kernels/imp.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [n_k_heads, hv, d, channels, taps, kg (gemv k; 0: raw gates), elem (0 F32,
//! 2 BF16 words), block (0: no Hadamard), nk, rep, signs (0 / 1), ctr_off, l2_eps bits, norm_eps
//! bits] (the `gdn.decode_fused` scope of `decode_fused_into`, as the fixtures record it;
//! `ctr_off` = the layer slot's first Hadamard block counter, `slot · hv·d / block`).
//! Bufs (the kernel's binding order): [x [1, channels], window [taps − 1, channels], weight
//! [channels, taps], z [1, hv·d], alpha, beta (raw gates, [1, hv]), wa, wb (gemv: the gate weights
//! as `upload_words` u32 words), xg (gemv: [1, kg]), dt_bias [hv], a [hv], state [hv, d, d],
//! norm_w [d], signs [hv·d], y [hv·d], new_window [taps − 1, channels], new_state [hv, d, d]
//! (may be `state`), xt [hv·d], counters (u32 block counters)]. The slots a launch does not use
//! (raw: wa, wb, xg; gemv: alpha, beta; no signs: signs; no Hadamard: signs, xt, counters) take
//! any tensor and are not read.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube_kernels::{COUNTER_WORDS, DecodeGateArgs, OutHadamardArgs, SHARED_WORDS};

/// `gdn.decode_fused`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "gdn.decode_fused"
    }
}

/// One binding of a `#[cube]` launch: a tensor (its shape) or a plain buffer (its length).
enum Bind {
    T(Vec<u64>),
    B(u64),
}

/// The info words of one `#[cube]` launch as the wgpu tap records them (`ltrace::wgpu_dispatch`:
/// the `u64` words of `resources.info.data`, each saturated to `u32::MAX`), for 32-bit addressing
/// (cubecl-core 0.11 `codegen/{info,scalars,metadata}.rs`; worked example: `dev/short_conv.rs`
/// of L66). A stream of `u32` values packed two per `u64` word (little endian, each section
/// padded to a whole word): the tensors' `TensorMeta { len, rank }`, the `f32` scalars, the `u32`
/// scalars (declaration order within a type), then every binding's length (buffers included),
/// every tensor's shape offset and stride offset, then all shapes and all strides (contiguous,
/// row-major).
fn cube_info(binds: &[Bind], f32s: &[u32], u32s: &[u64]) -> Vec<u32> {
    fn words(vals: &[u64], out: &mut Vec<u32>) {
        for pair in vals.chunks(2) {
            let w = pair[0] | (pair.get(1).copied().unwrap_or(0) << 32);
            out.push(u32::try_from(w).unwrap_or(u32::MAX));
        }
    }
    let numel = |s: &[u64]| s.iter().product::<u64>();
    let tensors: Vec<&[u64]> = binds
        .iter()
        .filter_map(|b| match b {
            Bind::T(s) => Some(s.as_slice()),
            Bind::B(_) => None,
        })
        .collect();
    let mut out = Vec::new();
    let metas: Vec<u64> = tensors
        .iter()
        .flat_map(|s| [numel(s), s.len() as u64])
        .collect();
    words(&metas, &mut out);
    words(
        &f32s.iter().map(|&f| u64::from(f)).collect::<Vec<_>>(),
        &mut out,
    );
    words(u32s, &mut out);
    let mut stat: Vec<u64> = binds
        .iter()
        .map(|b| match b {
            Bind::T(s) => numel(s),
            Bind::B(n) => *n,
        })
        .collect();
    let mut offs = Vec::new();
    let mut off = 0_u64;
    for s in &tensors {
        offs.push(off);
        off += s.len() as u64;
    }
    stat.extend(offs.iter().copied());
    stat.extend(offs.iter().map(|o| off + o));
    words(&stat, &mut out);
    let mut dynm: Vec<u64> = tensors.iter().flat_map(|s| s.iter().copied()).collect();
    for s in &tensors {
        let mut st = vec![1_u64; s.len()];
        for i in (0..s.len().saturating_sub(1)).rev() {
            st[i] = st[i + 1] * s[i + 1];
        }
        dynm.extend(st);
    }
    words(&dynm, &mut out);
    out
}

/// The args, decoded (`u64` dims).
struct A {
    n_k_heads: u64,
    hv: u64,
    d: u64,
    ch: u64,
    taps: u64,
    kg: u64,
    elem: u32,
    block: u64,
    nk: u64,
    rep: u64,
    signs: bool,
    ctr_off: u64,
    l2_eps: u32,
    norm_eps: u32,
}

impl A {
    /// `a` in the 14-word layout.
    fn parse(a: &[u32]) -> Option<Self> {
        if a.len() != 14 {
            return None;
        }
        let (head, tail) = (&a[..11], [a[11], a[12], a[13]]);
        let w = |i: usize| u64::from(head[i]);
        Some(A {
            n_k_heads: w(0),
            hv: w(1),
            d: w(2),
            ch: w(3),
            taps: w(4),
            kg: w(5),
            elem: head[6],
            block: w(7),
            nk: w(8),
            rep: w(9),
            signs: match head[10] {
                0 => false,
                1 => true,
                _ => return None,
            },
            ctr_off: u64::from(tail[0]),
            l2_eps: tail[1],
            norm_eps: tail[2],
        })
    }

    /// The checks of `run_decode_fused_direct` / `decode_fused_into` that need no device.
    fn valid(&self) -> bool {
        let n = self.hv * self.d;
        let shapes = self.d > 0
            && self.d <= 256
            && self.d.is_multiple_of(32)
            && self.hv > 0
            && self.taps >= 1
            && self.n_k_heads > 0
            && n <= u64::from(u32::MAX)
            && self.ch * self.taps <= u64::from(u32::MAX);
        let gates = self.kg == 0 && self.elem == 0
            || self.kg > 0 && self.kg.is_multiple_of(2) && matches!(self.elem, 0 | 2);
        let had =
            self.block == 0 && self.nk == 1 && self.rep == 1 && !self.signs && self.ctr_off == 0
                || self.block > 0
                    && self.block.is_multiple_of(self.d)
                    && n.is_multiple_of(self.block)
                    && self.block <= 4096
                    && self.nk * self.rep > 0
                    && self.ctr_off + n / self.block <= SHARED_WORDS as u64
                    && SHARED_WORDS as u64 + n <= COUNTER_WORDS as u64;
        shapes && gates && had
    }

    /// The bindings of the launch in the kernel's order (`decode_fused_into`: the unused gate
    /// side and the Hadamard placeholders as it allocates or aliases them; `xq`, `xd`, `xs` =
    /// `xt`: no Q8_1 consumer, the only case the fixtures record).
    fn binds(&self) -> Vec<Bind> {
        let (hv, d, ch, taps) = (self.hv, self.d, self.ch, self.taps);
        let rows = taps - 1;
        let n = hv * d;
        let words = |m: u64| if self.elem == 0 { m } else { m.div_ceil(2) };
        let (alpha, beta, wa, wb, xg) = if self.kg == 0 {
            (vec![1, hv], vec![1, hv], vec![1], vec![1], vec![hv])
        } else {
            let w = words(hv * self.kg) + 2;
            (vec![hv], vec![hv], vec![w], vec![w], vec![1, self.kg])
        };
        let had = self.block > 0;
        let signs = if had && self.signs { vec![n] } else { vec![hv] };
        let xt = if had { vec![n] } else { vec![1] };
        let counters = if had { COUNTER_WORDS as u64 } else { 1 };
        vec![
            Bind::T(vec![1, ch]),
            Bind::T(vec![rows, ch]),
            Bind::T(vec![ch, taps]),
            Bind::T(vec![1, n]),
            Bind::T(alpha),
            Bind::T(beta),
            Bind::T(wa),
            Bind::T(wb),
            Bind::T(xg),
            Bind::T(vec![hv]),
            Bind::T(vec![hv]),
            Bind::T(vec![hv, d, d]),
            Bind::T(vec![d]),
            Bind::T(signs),
            Bind::T(vec![n]),
            Bind::T(vec![rows, ch]),
            Bind::T(vec![hv, d, d]),
            Bind::T(xt.clone()),
            Bind::B(counters),
            Bind::T(xt.clone()),
            Bind::T(xt.clone()),
            Bind::T(xt),
        ]
    }
}

impl Launcher for L {
    /// `decode_fused_into`'s one `gdn_decode_fused_kernel` dispatch: grid = `hv` cubes on x (the
    /// cube dim `32 × planes` is not recorded), the 22 bindings of [`A::binds`] (4 bytes per
    /// element), and on wgpu the info words ([`cube_info`]; f32 scalars `1/√hblock, l2_eps,
    /// norm_eps, 1/d, 1/√d` with `hblock` = `block` or `d`, u32 scalars `n_k_heads, channels,
    /// taps, kg, nk, rep, signs, ctr_off`).
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let p = A::parse(a)?;
        if !p.valid() {
            return None;
        }
        let binds = p.binds();
        let sizes = binds
            .iter()
            .map(|b| match b {
                Bind::T(s) => s.iter().product::<u64>() * 4,
                Bind::B(n) => n * 4,
            })
            .collect();
        let info = if caps.runtime.starts_with("wgpu") {
            let had = p.block > 0;
            let hblock = if had { p.block } else { p.d };
            let f32s = [
                (1.0f32 / (hblock as f32).sqrt()).to_bits(),
                p.l2_eps,
                p.norm_eps,
                (1.0 / p.d as f32).to_bits(),
                (1.0f32 / (p.d as f32).sqrt()).to_bits(),
            ];
            let (nk, rep) = if had { (p.nk, p.rep) } else { (1, 1) };
            let u32s = [
                p.n_k_heads,
                p.ch,
                p.taps,
                p.kg,
                nk,
                rep,
                u64::from(had && p.signs),
                p.ctr_off,
            ];
            cube_info(&binds, &f32s, &u32s)
        } else {
            Vec::new()
        };
        Some(vec![Disp {
            name: "konyok_gdn::cube_kernels::imp::gdn_decode_fused_kernel::GdnDecodeFusedKernel"
                .to_string(),
            grid: [p.hv as u32, 1, 1],
            sizes,
            info,
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let bad = |why: String| Error::InvalidInput(format!("gdn.decode_fused: {why}"));
        let (
            Some(p),
            [
                x,
                window,
                weight,
                z,
                alpha,
                beta,
                wa,
                wb,
                xg,
                dt_bias,
                a_log,
                state,
                norm_w,
                signs,
                y,
                new_window,
                new_state,
                xt,
                counters,
            ],
        ) = (A::parse(a), bufs)
        else {
            return Err(bad(format!(
                "expected 14 args and 19 bufs, got {} and {}",
                a.len(),
                bufs.len()
            )));
        };
        if !p.valid() {
            return Err(bad(format!("args {a:?} out of range")));
        }
        let want = |v: &[u64]| v.iter().map(|&n| n as usize).collect::<Vec<_>>();
        let (hv, d, ch, taps) = (p.hv, p.d, p.ch, p.taps);
        let io = [
            (window, want(&[taps - 1, ch])),
            (weight, want(&[ch, taps])),
            (state, want(&[hv, d, d])),
            (new_window, want(&[taps - 1, ch])),
            (new_state, want(&[hv, d, d])),
        ];
        for (i, (buf, shape)) in io.iter().enumerate() {
            let have: Vec<usize> = buf.meta.shape().iter().copied().collect();
            if have != *shape {
                return Err(bad(format!(
                    "buf {i} has shape {have:?}, args {a:?} need {shape:?}"
                )));
            }
        }
        let gates = if p.kg == 0 {
            DecodeGateArgs::Raw {
                alpha: alpha.clone(),
                beta: beta.clone(),
            }
        } else {
            DecodeGateArgs::Gemv {
                wa: wa.clone(),
                wb: wb.clone(),
                x: xg.clone(),
                k: p.kg as usize,
                nthreads: crate::cube_kernels::mmvf_block_size(p.kg as usize),
                elem: p.elem,
            }
        };
        let had = (p.block > 0).then(|| OutHadamardArgs {
            signs: p.signs.then(|| signs.clone()),
            nk: p.nk as usize,
            rep: p.rep as usize,
            block: p.block as usize,
            counters: counters.clone(),
            ctr_off: p.ctr_off as usize,
        });
        crate::cube_kernels::decode_fused_into(
            [x, window, weight, z, dt_bias, a_log, norm_w],
            gates,
            state,
            had,
            [y, new_window, new_state],
            (p.block > 0).then_some(xt),
            p.n_k_heads as usize,
            f32::from_bits(p.l2_eps),
            f32::from_bits(p.norm_eps),
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
