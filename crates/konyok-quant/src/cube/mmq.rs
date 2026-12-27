// SPDX-License-Identifier: Apache-2.0

//! Fast-mode prefill GEMM for 2-bit affine weights in 128-value groups (Q2_0g128 / bonsai's
//! PQ2_0) on CUDA int8 tensor cores: llama.cpp MMQ-style.
//!
//! * The activations are the decode GEMV's Q8_1 blocks ([`super::q8f::quantize`]: one quantiser
//!   pass per input matrix, or the codes a fused producer wrote), shared by every GEMM of that
//!   input.
//! * [`qgemm_q8_mma`]: a cube owns `16·mt·wr` rows × `8·nt·wt` tokens, `wr·wt` warps of `16·mt`
//!   rows × `8·nt` tokens each. Per 256-value K step the cube stages the weight tile (17 words per
//!   row, re-aligned: the codes of a 32-value chunk as two words, the group scale as f32) and the
//!   activation tile (64 code words per token, one scale per chunk) in shared memory — global
//!   reads of step s + 1 are in flight in registers while step s multiplies. Per 32-value chunk a
//!   warp runs `mt·nt` `mma.m16n8k32.s8.s8.s32` (PTX `mma.sync`, CubeCL's manual MMA): the A
//!   fragment is the weight codes, unpacked from the 2-bit fields to `c − 1` in int8 with three
//!   integer ops per register (the 2-bit layout's field order IS the Q8_1 codes' `dp4a` byte order,
//!   so A and B take the same permutation of the chunk's K and no shuffle is needed), the B
//!   fragment is two code words straight from shared memory. The exact integer sums are scaled per
//!   chunk by the activation scale into a per-group partial, and the group's partial by the weight
//!   scale into the f32 accumulator.
//!
//! Numerics: the `GgmlCuda` class (activations rounded to 8 bits per value with an f16-rounded
//! scale per 32; integer products exact): llama.cpp's MMQ class, the same activations as the
//! fast decode GEMV ([`super::q8f`]). Selection: [`on`] (`KONYOK_GEMM_Q8`, default on CUDA), for
//! the F32 / TorchF32 prefill; [`launches`] counts the launches.
//! `KONYOK_MMQ=mt,nt,wr,wt` fixes the launch shape (benches).

#![allow(clippy::manual_is_multiple_of)]

use super::kernels::{Xq4, f16_bits_to_f32};
use super::q8f::QuantX;
use super::u32_of;
use burn::tensor::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use konyok_backend::kernel_output;
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::{Error, Result};

/// Values per K step (two 128-value groups: 68 bytes = 17 words per row).
pub const STEP: usize = 256;
/// Shared-memory words per staged weight row (16 code words + 4 of padding: conflict-free reads).
const WS: usize = 20;
/// Shared-memory words per staged token (64 code words + 4 of padding: conflict-free reads).
const AS: usize = 68;

/// The int8 A fragment register of a code word: the 2-bit fields `tq` (bytes = values
/// `4m + tq`) as `c − 1` in two's complement.
#[cube]
fn s8_fields(word: u32, tq: u32) -> Vector<i8, Const<4>> {
    let f = ((word >> (2 * tq)) & 0x0303_0303u32) | 0x8080_8080u32;
    Vector::<i8, Const<4>>::reinterpret((f - 0x0101_0101u32) ^ 0x8080_8080u32)
}

/// See the module docs. `out[t·rows + r] = Σ_k w[r, k]·x̂[t, k]`, x̂ the Q8_1 activations.
///
/// Launched unchecked: `k % 256 == 0`, group 128, rows of `row_words` words (68·k/256 bytes);
/// `CUBE_DIM = (32, wr·wt)`, PLANE_DIM = 32, `2·16·mt·wr`, `16·8·nt·wt` and `8·8·nt·wt` multiples
/// of the cube's threads; rows past `rows` read row `rows − 1`, tokens past `tokens` read zeros,
/// neither is written.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub fn qgemm_q8_mma(
    w: &Tensor<i32>,
    xq4: &Tensor<Xq4>,
    xd: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    tokens: u32,
    row_words: u32,
    #[comptime] mt: usize,
    #[comptime] nt: usize,
    #[comptime] wr: usize,
    #[comptime] wt: usize,
    #[comptime] hw: bool,
) {
    let br = comptime![16 * mt * wr];
    let bt = comptime![8 * nt * wt];
    let nthr = comptime![32 * wr * wt];
    let wu = comptime![2 * 16 * mt * wr / (32 * wr * wt)];
    let av = comptime![16 * 8 * nt * wt / (32 * wr * wt)];
    let dv = comptime![8 * 8 * nt * wt / (32 * wr * wt)];
    let nacc = comptime![mt * nt * 4];
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32 + lane;
    let g = lane / 4;
    let tq = (lane % 4) as u32;
    let wrow = (warp % wr) * comptime![16 * mt];
    let wtok = (warp / wr) * comptime![8 * nt];
    let t0 = CUBE_POS_X as usize * bt;
    let r0 = CUBE_POS_Y as usize * br;
    let rows = rows as usize;
    let tokens = tokens as usize;
    let rw = row_words as usize;
    let nch = (k / 32) as usize;
    let nsteps = (k / 256) as usize;

    let mut wsm = Shared::<[u32]>::new_slice(comptime![16 * mt * wr * 20]);
    let mut dsm = Shared::<[f32]>::new_slice(comptime![16 * mt * wr * 2]);
    let mut asm = Shared::<[i32]>::new_slice(comptime![8 * nt * wt * 68]);
    let mut dasm = Shared::<[f32]>::new_slice(comptime![8 * nt * wt * 8]);

    let mut wreg = Array::<u32>::new(comptime![wu * 9]);
    let mut areg = Array::<Xq4>::new(av);
    let mut dreg = Array::<f32>::new(dv);
    let mut acc = Array::<f32>::new(nacc);
    let mut gacc = Array::<f32>::new(nacc);
    #[unroll]
    for e in 0..nacc {
        acc[e] = 0.0f32;
        gacc[e] = 0.0f32;
    }
    let def = cmma::MmaDefinition::<i8, i8, i32>::new(16usize, 8usize, 32usize);
    let mut zc = Array::<Vector<i32, Const<2>>>::new(2usize);
    zc[0] = Vector::new(0i32);
    zc[1] = Vector::new(0i32);

    load_stage(
        w, xq4, xd, &mut wreg, &mut areg, &mut dreg, 0, r0, t0, rows, tokens, rw, nch, tid, br, bt,
        nthr, wu, av, dv,
    );
    for s in 0..nsteps {
        #[unroll]
        for i in 0..wu {
            let u = tid + nthr * i;
            let row = u / 2;
            let grp = u % 2;
            let w0 = wreg[i * 9];
            let mut bits = w0 & 0xFFFF;
            if grp == 1 {
                bits = w0 >> 16;
            }
            let mut d = 0.0f32;
            if comptime![hw] {
                d = f32::cast_from(half::f16::reinterpret(u16::cast_from(bits)));
            } else {
                d = f16_bits_to_f32(bits);
            }
            dsm[row * 2 + grp] = d;
            #[unroll]
            for q in 0..8usize {
                let a = wreg[i * 9 + q];
                let b = wreg[i * 9 + q + 1];
                let mut c = b;
                if grp == 0 {
                    c = (a >> 16) | (b << 16);
                }
                wsm[row * comptime![WS] + grp * 8 + q] = c;
            }
        }
        #[unroll]
        for i in 0..av {
            let v = tid + nthr * i;
            let tok = v / 16;
            let j = v % 16;
            let x = areg[i];
            #[unroll]
            for e in 0..4usize {
                asm[tok * comptime![AS] + j * 4 + e] = x.extract(e);
            }
        }
        #[unroll]
        for i in 0..dv {
            let e = tid + nthr * i;
            dasm[(e % 8) * bt + e / 8] = dreg[i];
        }
        sync_cube();
        if s + 1 < nsteps {
            load_stage(
                w,
                xq4,
                xd,
                &mut wreg,
                &mut areg,
                &mut dreg,
                s + 1,
                r0,
                t0,
                rows,
                tokens,
                rw,
                nch,
                tid,
                br,
                bt,
                nthr,
                wu,
                av,
                dv,
            );
        }
        #[unroll]
        for c in 0..8usize {
            #[unroll]
            for i in 0..mt {
                let rb = (wrow + i * 16 + g) * comptime![WS] + 2 * c;
                let mut afr = Array::<Vector<i8, Const<4>>>::new(4usize);
                afr[0] = s8_fields(wsm[rb], tq);
                afr[1] = s8_fields(wsm[rb + comptime![8 * WS]], tq);
                afr[2] = s8_fields(wsm[rb + 1], tq);
                afr[3] = s8_fields(wsm[rb + comptime![8 * WS] + 1], tq);
                #[unroll]
                for j in 0..nt {
                    let tl = wtok + j * 8;
                    let ab = (tl + g) * comptime![AS] + c * 8 + tq as usize;
                    let mut bfr = Array::<Vector<i8, Const<4>>>::new(2usize);
                    bfr[0] = Vector::<i8, Const<4>>::reinterpret(asm[ab]);
                    bfr[1] = Vector::<i8, Const<4>>::reinterpret(asm[ab + 4]);
                    let da0 = dasm[c * bt + tl + 2 * tq as usize];
                    let da1 = dasm[c * bt + tl + 2 * tq as usize + 1];
                    let d = def.execute(&afr, &bfr, &zc);
                    let v0 = d[0];
                    let v1 = d[1];
                    let o = comptime![(i * nt + j) * 4];
                    gacc[o] = fma(da0, f32::cast_from(v0.extract(0usize)), gacc[o]);
                    gacc[o + 1] = fma(da1, f32::cast_from(v0.extract(1usize)), gacc[o + 1]);
                    gacc[o + 2] = fma(da0, f32::cast_from(v1.extract(0usize)), gacc[o + 2]);
                    gacc[o + 3] = fma(da1, f32::cast_from(v1.extract(1usize)), gacc[o + 3]);
                }
            }
            if comptime![c % 4 == 3] {
                let grp = comptime![c / 4];
                #[unroll]
                for i in 0..mt {
                    let dw0 = dsm[(wrow + i * 16 + g) * 2 + grp];
                    let dw1 = dsm[(wrow + i * 16 + g + 8) * 2 + grp];
                    #[unroll]
                    for j in 0..nt {
                        let o = comptime![(i * nt + j) * 4];
                        acc[o] = fma(dw0, gacc[o], acc[o]);
                        acc[o + 1] = fma(dw0, gacc[o + 1], acc[o + 1]);
                        acc[o + 2] = fma(dw1, gacc[o + 2], acc[o + 2]);
                        acc[o + 3] = fma(dw1, gacc[o + 3], acc[o + 3]);
                        gacc[o] = 0.0f32;
                        gacc[o + 1] = 0.0f32;
                        gacc[o + 2] = 0.0f32;
                        gacc[o + 3] = 0.0f32;
                    }
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..mt {
        let r = r0 + wrow + i * 16 + g;
        #[unroll]
        for j in 0..nt {
            let t = t0 + wtok + j * 8 + 2 * tq as usize;
            let o = comptime![(i * nt + j) * 4];
            if r < rows {
                if t < tokens {
                    out[t * rows + r] = acc[o];
                }
                if t + 1 < tokens {
                    out[(t + 1) * rows + r] = acc[o + 1];
                }
            }
            if r + 8 < rows {
                if t < tokens {
                    out[t * rows + r + 8] = acc[o + 2];
                }
                if t + 1 < tokens {
                    out[(t + 1) * rows + r + 8] = acc[o + 3];
                }
            }
        }
    }
}

/// Global → registers of K step `s` (see [`qgemm_q8_mma`]): `wu` weight units (row, group) of 9
/// words, `av` activation code vectors, `dv` activation scales per thread.
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_stage(
    w: &Tensor<i32>,
    xq4: &Tensor<Xq4>,
    xd: &Tensor<f32>,
    wreg: &mut Array<u32>,
    areg: &mut Array<Xq4>,
    dreg: &mut Array<f32>,
    s: usize,
    r0: usize,
    t0: usize,
    rows: usize,
    tokens: usize,
    rw: usize,
    nch: usize,
    tid: usize,
    #[comptime] br: usize,
    #[comptime] bt: usize,
    #[comptime] nthr: usize,
    #[comptime] wu: usize,
    #[comptime] av: usize,
    #[comptime] dv: usize,
) {
    let _ = br;
    let _ = bt;
    #[unroll]
    for i in 0..wu {
        let u = tid + nthr * i;
        let mut r = r0 + u / 2;
        if r >= rows {
            r = rows - 1;
        }
        let base = r * rw + s * 17 + 8 * (u % 2);
        #[unroll]
        for q in 0..9usize {
            wreg[i * 9 + q] = u32::reinterpret(w[base + q]);
        }
    }
    #[unroll]
    for i in 0..av {
        let v = tid + nthr * i;
        let t = t0 + v / 16;
        let mut x = Xq4::new(0i32);
        if t < tokens {
            x = xq4[2 * t * nch + 16 * s + v % 16];
        }
        areg[i] = x;
    }
    #[unroll]
    for i in 0..dv {
        let e = tid + nthr * i;
        let t = t0 + e / 8;
        let mut d = 0.0f32;
        if t < tokens {
            d = xd[t * nch + 8 * s + e % 8];
        }
        dreg[i] = d;
    }
}

/// Launch shape of [`qgemm_q8_mma`]: `mt` 16-row and `nt` 8-token MMA tiles per warp, `wr` × `wt`
/// warps per cube (rows × tokens).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmqShape {
    pub mt: usize,
    pub nt: usize,
    pub wr: usize,
    pub wt: usize,
}

impl MmqShape {
    pub const DEFAULT: MmqShape = MmqShape {
        mt: 2,
        nt: 4,
        wr: 4,
        wt: 2,
    };

    pub fn rows(self) -> usize {
        16 * self.mt * self.wr
    }
    pub fn tokens(self) -> usize {
        8 * self.nt * self.wt
    }
    pub fn threads(self) -> usize {
        32 * self.wr * self.wt
    }
    fn smem_bytes(self) -> usize {
        4 * (self.rows() * (WS + 2) + self.tokens() * (AS + 8))
    }
    /// Does the shape launch (staging divides over the threads, shared memory ≤ 48 KiB)?
    pub fn valid(self) -> bool {
        let n = self.threads();
        (1..=8).contains(&self.mt)
            && (1..=8).contains(&self.nt)
            && n <= 1024
            && (2 * self.rows()) % n == 0
            && (16 * self.tokens()) % n == 0
            && (8 * self.tokens()) % n == 0
            && self.smem_bytes() <= 48 * 1024
    }

    pub fn parse(v: &str) -> Option<MmqShape> {
        let n: Vec<usize> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        let s = MmqShape {
            mt: *n.first()?,
            nt: *n.get(1)?,
            wr: *n.get(2)?,
            wt: *n.get(3)?,
        };
        s.valid().then_some(s)
    }

    /// `KONYOK_MMQ`, the thread's forced shape, else [`Self::DEFAULT`].
    pub fn current() -> MmqShape {
        if let Some(s) = FORCED.with(|f| f.get()) {
            return s;
        }
        static ENV: std::sync::OnceLock<Option<MmqShape>> = std::sync::OnceLock::new();
        ENV.get_or_init(|| {
            crate::knobs::plain::get()
                .mmq
                .as_deref()
                .and_then(MmqShape::parse)
        })
        .unwrap_or(Self::DEFAULT)
    }
}

thread_local! {
    static FORCED: std::cell::Cell<Option<MmqShape>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with this thread's [`qgemm_q8_mma`] launch shape fixed (tests, benches).
pub fn with_shape<R>(shape: Option<MmqShape>, f: impl FnOnce() -> R) -> R {
    let old = FORCED.with(|v| v.replace(shape));
    let r = f();
    FORCED.with(|v| v.set(old));
    r
}

/// Fast prefill GEMM on for `client`? `KONYOK_GEMM_Q8` (read once): `1` / `on` → on where the int8
/// MMA is, `0` / `off` / `exact` → off (the F32-mode GEMM); unset → on CUDA with the int8 MMA
/// (owner policy: tiny-loss wins are the default, the exact path stays selectable).
pub fn on(client: &cubecl::client::Client) -> bool {
    let wanted = match crate::knobs::plain::get().gemm_q8 {
        Some(on) => on,
        None => client.name() == "cuda" && !cfg!(test),
    };
    wanted && int8_mma(client)
}

/// [`qgemm_q8_mma`] launches so far in this process (benches and checks report which GEMM ran).
static LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of [`qgemm_q8_mma`] launches so far in this process.
pub fn launches() -> u64 {
    LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The device runs `mma.m16n8k32` on int8 (CUDA sm_80+).
pub fn int8_mma(client: &cubecl::client::Client) -> bool {
    use cubecl::ir::{ElemType, IntKind};
    client.properties().features.matmul.mma.iter().any(|c| {
        c.a_type == ElemType::Int(IntKind::I8)
            && c.b_type == ElemType::Int(IntKind::I8)
            && c.cd_type == ElemType::Int(IntKind::I32)
            && (c.m, c.n, c.k) == (16, 8, 32)
    })
}

/// Does [`gemm`] take a weight of `group`-value groups, `k` columns, `rb` bytes per row?
pub fn applies(group: u32, k: usize, rb: usize) -> bool {
    group == 128 && k % STEP == 0 && rb * STEP == 68 * k
}

/// [`qgemm_q8_mma`] of the weight words `w` (`rows` rows of `rb` bytes, 128-value groups) against
/// `qx`: the `[tokens, rows]` f32 output.
pub fn gemm(w: &CubeTensor, qx: &QuantX, rows: usize, rb: usize) -> Result<CubeTensor> {
    let client = qx.xq.client.clone();
    let (tokens, k) = (qx.tokens, qx.k);
    if !applies(128, k, rb) || rows == 0 {
        return Err(Error::InvalidInput(format!("mmq: k = {k}, rb = {rb}")));
    }
    let out = kernel_output(
        client.clone(),
        qx.xq.device.clone(),
        [tokens, rows].into(),
        DType::F32,
    );
    gemm_into([w, &qx.xq, &qx.xd], [&out], [rows, k, tokens, rb])?;
    Ok(out)
}

/// M4-S8g, `q.gemm_mma`, a = `[rows, k, tokens, row_words, mt, nt, wr, wt]` (`row_words = rb /
/// 4`; `mt, nt, wr, wt` = `MmqShape::current()`, read inside); moved from [`gemm`] (an earlier branch
/// 58d3815e `crates/konyok-quant/src/cube/mmq.rs:405–444`: `s`, the tile counts, the "grid too
/// large" `Err` `:412–416` and the launch `:424`). `ins = [w, xq, xd]` (the weight words, the
/// [`QuantX`] codes `xq` (= the header's `xq4`) and scales `xd`), `outs = [out]` (`[tokens, rows]`
/// f32). [`gemm`] keeps the `applies` / `rows == 0` check, the `kernel_output`, calls this, and
/// returns `out`. (The tensor-core branch of `cube/mod.rs::launch`, `kernels::qgemm_q8_mma`, is
/// M4-S5's, not this row's.)
pub(crate) fn gemm_into(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 1],
    [rows, k, tokens, rb]: [usize; 4],
) -> Result<()> {
    let [w, xq, xd] = ins;
    let [out] = outs;
    let client = xq.client.clone();
    let s = MmqShape::current();
    let (tiles_t, tiles_r) = (tokens.div_ceil(s.tokens()), rows.div_ceil(s.rows()));
    if tiles_t > 65_535 || tiles_r > 65_535 {
        return Err(Error::InvalidInput(format!(
            "mmq grid too large: {rows} rows x {tokens} tokens"
        )));
    }
    // SAFETY: cube (X, Y) covers tokens T·X .. +T and rows R·Y .. +R; row r = min(.., rows − 1)
    unsafe {
        qgemm_q8_mma::launch_unchecked(
            &client,
            CubeCount::Static(
                u32_of(tiles_t, "token tiles")?,
                u32_of(tiles_r, "row tiles")?,
                1,
            ),
            CubeDim::new_2d(32, u32_of(s.wr * s.wt, "warps")?),
            w.clone().into_tensor_arg(),
            xq.clone().into_tensor_arg(),
            xd.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32_of(rows, "rows")?,
            u32_of(k, "k")?,
            u32_of(tokens, "tokens")?,
            u32_of(rb / 4, "row words")?,
            s.mt,
            s.nt,
            s.wr,
            s.wt,
            super::universal::hw_f16(&client),
        );
    }
    LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
#[path = "mmq_s8_tests.rs"]
mod s8_tests;
