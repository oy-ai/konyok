// SPDX-License-Identifier: Apache-2.0

//! Q4_K prefill GEMM written in `#[cube]` Rust: the port of the hand-written MSL GEMM of
//! [`super::kq`] (`konyok_kq_gemm_*_q4k_half`, metal-popular) to one portable CubeCL source.
//!
//! Structure (that of [`super::universal::qgemm_cmma_h`], with the k-quant staging of the hand
//! kernel): a cube computes `T` tokens × `R` rows; per `ks`-value K stage it dequantises its
//! `R × ks` weights to half into shared memory (16 values per item: the block header and the
//! item's 16 code bytes are two 16-byte loads, issued for stage c + 1 before stage c's
//! multiplies, like the hand kernel's pipelined `ld_q4k` / `dc_q4k`), rounds its `T × ks`
//! activations to half next to them, and runs `cmma` on the fragments. On an M5 `cmma` lowers to
//! Metal 4 `mpp::tensor_ops::matmul2d` (vendor/cubecl-cpp, METAL4.md), elsewhere to
//! `simdgroup_matrix` 8×8×8 / `KHR_cooperative_matrix` / WMMA. Tile and fragment shapes are
//! comptime parameters picked per device by CubeCL autotune ([`gemm`]), from the universal
//! GEMM's candidate set ([`GemmShape::candidates_for`]).
//!
//! Numerics: the hand kernel's. Weight value `half(d·sc · q − dmin·m)` with the products in f32
//! (llama.cpp `dequantize_q4_K` / `kernel_mul_mm`), activations rounded to half, exact half
//! products, f32 accumulation. The staged weights are bit-identical to the hand kernel's (checked
//! through one-hot activations, which make either GEMM return its staged weights); the sums
//! differ from it only in the f32 summation order of the matrix units.
//!
//! Layout: ggml `block_q4_K` = `f16 d; f16 dmin; u8 scales[12]; u8 qs[128]` (144 bytes = nine
//! 16-byte vectors), a row `k / 256` blocks; the weight words come from [`super::upload_words`].

#![allow(clippy::manual_is_multiple_of)]

use super::kernels::F4;
use super::u32_of;
use super::universal::{GemmShape, flexible_mma, mma_shapes, tune_on};
use burn::tensor::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::cmma::MatrixIdent;
use cubecl::prelude::*;
use half::f16;
use konyok_backend::kernel_output;
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::{Error, Result};
use konyok_kernel::{Case, Config, Knob, Problem, Reference, Rng, Work, konyok_kernel};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

/// Four 32-bit words (16 bytes) of the weight buffer.
pub type W4 = Vector<i32, Const<4>>;

/// Values per Q4_K super-block.
pub const QK_K: usize = 256;
/// Bytes per Q4_K super-block.
pub const Q4K_BLOCK_BYTES: usize = 144;

/// The 6-bit scale and min of sub-block `j` (0..8) of a Q4_K header (`hdr` = bytes 0..16: d,
/// dmin, scales[12]) packed as `sc | m << 8`: ggml's `get_scale_min_k4`.
#[cube]
pub fn q4k_scale_min(hdr: W4, j: u32) -> u32 {
    let sh = 8 * (j & 3);
    let lo = (u32::reinterpret(hdr.extract(1usize)) >> sh) & 0xFF;
    let mid = (u32::reinterpret(hdr.extract(2usize)) >> sh) & 0xFF;
    let hi = (u32::reinterpret(hdr.extract(3usize)) >> sh) & 0xFF;
    let mut sc = lo & 63;
    let mut mn = mid & 63;
    if j >= 4 {
        sc = (hi & 0xF) | ((lo >> 6) << 4);
        mn = (hi >> 4) | ((mid >> 6) << 4);
    }
    sc | (mn << 8)
}

/// Writes the 16 half weights of one item — sub-block `j`, the code bytes `q` (16 bytes of the
/// block's `qs`) — to `dst[off..off + 16]`: `half(d1·q − m1)`, `d1 = d·sc`, `m1 = dmin·m` in f32,
/// the expression of the hand kernel's `dc_q4k` (four values per vector op, as its `float4`).
#[cube]
pub fn q4k_stage16(hdr: W4, q: W4, j: u32, dst: &mut Shared<[f16]>, off: usize) {
    let dm = Vector::<f16, Const<2>>::reinterpret(hdr.extract(0usize));
    let sm = q4k_scale_min(hdr, j);
    let d1 = f32::cast_from(dm.extract(0usize)) * f32::cast_from(sm & 0xFF);
    let m1 = f32::cast_from(dm.extract(1usize)) * f32::cast_from(sm >> 8);
    let d1v = Vector::<f32, Const<4>>::new(d1);
    let m1v = Vector::<f32, Const<4>>::new(m1);
    let sh = 4 * (j & 1);
    #[unroll]
    for i in 0..4usize {
        let nib = (u32::reinterpret(q.extract(i)) >> sh) & 0x0F0F_0F0Fu32;
        let u = Vector::<u8, Const<4>>::reinterpret(nib);
        let v = d1v * Vector::<f32, Const<4>>::cast_from(u) - m1v;
        let h = Vector::<f16, Const<4>>::cast_from(v);
        #[unroll]
        for e in 0..4usize {
            dst[off + 4 * i + e] = h.extract(e);
        }
    }
}

/// The two 16-byte loads of item `(row, kpos)` (kpos a multiple of 16): the block header and the
/// item's code bytes. `rv` = 16-byte vectors per row.
#[cube]
fn q4k_load(w4: &Tensor<W4>, row: usize, kpos: usize, rv: usize, hdr: &mut W4, q: &mut W4) {
    let blk = row * rv + (kpos / 256) * 9;
    let kb = kpos % 256;
    *hdr = w4[blk];
    *q = w4[blk + 1 + 2 * (kb / 64) + (kb % 32) / 16];
}

/// A factor of a product on the matrix units, to be filled by `cmma::load`. Until then its values are
/// whatever the registers hold.
#[cube]
pub fn unset_factor(
    #[comptime] ident: MatrixIdent,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] depth: usize,
    #[comptime] layout: cmma::MatrixLayout,
) -> cmma::Matrix<f16> {
    // SAFETY: a matrix is registers of the kernel, and any bits are a valid `f16`.
    unsafe { cmma::Matrix::<f16>::uninitialized(ident, rows, columns, depth, layout) }
}

/// Q4_K prefill GEMM on cooperative matrices with half operands, see the module docs. A cube
/// computes `T = m·bt·pt` tokens × `R = n·br·pr` rows; virtual plane `vp < pt·pr` owns the
/// `bt × br` fragment block at tokens `m·bt·(vp / pr)`, rows `n·br·(vp % pr)`.
/// `out[t·rows + r] = Σ_k half(W[r, k])·half(x[t, k])`.
///
/// Shared memory per stage: weights `R × ks` halves (row `r` at `r·SK`: B = K×N column-major),
/// activations `T × ks` halves (A = M×K row-major), `SK = ks + 8`.
///
/// Launched unchecked: `k % 256 == 0`, `k % ks == 0`, `ks % 16 == 0`, `rows % n == 0`, `out` is
/// `[T·⌈tokens/T⌉, rows]` (token-padded); `units` threads per cube with `R·ks/16` and `T·ks/4`
/// multiples of `units`; `vpp ≥ pt·pr / (units / PLANE_DIM)`.
#[konyok_kernel(
    problem = Q4kGemmProblem,
    reference = q4k_reference,
    tol = order(1.0),
    formats = [q4_K],
    shapes = [(64, 256, 9), (160, 1024, 70), (96, 4096, 129), (256, 2048, 512)],
    bench = "gemm/q4_K",
    bench_shapes = [
        ("qwen3-8b.ffn_up", 12288, 4096, 512),
        ("qwen3-8b.attn_q", 4096, 4096, 512),
        ("qwen3-8b.ffn_down", 4096, 12288, 512),
        ("bonsai-27b.ffn_up", 17408, 5120, 512),
    ],
    ggml = "mul_mm q4_K",
)]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemm_cmma_q4k_h(
    w4: &Tensor<W4>,
    x4: &Tensor<F4>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    tokens: u32,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] kf: usize,
    #[comptime] bt: usize,
    #[comptime] br: usize,
    #[comptime] pt: usize,
    #[comptime] pr: usize,
    #[comptime] ks: usize,
    #[comptime] units: usize,
    #[comptime] vpp: usize,
    #[comptime] db: bool,
) {
    let tile_t = comptime![m * bt * pt];
    let tile_r = comptime![n * br * pr];
    let np = comptime![pt * pr];
    let sk = comptime![ks + 8];
    let wu = comptime![tile_r * ks / 16 / units];
    let av = comptime![tile_t * ks / 4 / units];
    let upr = comptime![ks / 16];
    let vpr = comptime![ks / 4];
    let nacc = comptime![vpp * bt * br];
    let tid = UNIT_POS as usize;
    let pdim = PLANE_DIM as usize;
    let pid = tid / pdim;
    let npl = units / pdim;
    let t0 = CUBE_POS_X as usize * tile_t;
    let r0 = CUBE_POS_Y as usize * tile_r;
    let rows = rows as usize;
    let k = k as usize;
    let tokens = tokens as usize;
    let rv = (k / 256) * 9;
    let k4 = k / 4;
    let nk = k / ks;
    let nbuf = comptime![if db { 2usize } else { 1usize }];
    let wsz = comptime![tile_r * (ks + 8)];
    let asz = comptime![tile_t * (ks + 8)];
    let mut wsm = Shared::<[f16]>::new_slice(comptime![nbuf * tile_r * (ks + 8)]);
    let mut asm = Shared::<[f16]>::new_slice(comptime![nbuf * tile_t * (ks + 8)]);
    let mut acc = Sequence::<cmma::Matrix<f32>>::new();
    #[unroll]
    for _q in 0..nacc {
        acc.push(cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            m,
            n,
            kf,
            cmma::MatrixLayout::Undefined,
            0.0f32,
        ));
    }
    let mut whdr = Array::<W4>::new(wu);
    let mut wq = Array::<W4>::new(wu);
    let mut areg = Array::<F4>::new(av);
    #[unroll]
    for i in 0..wu {
        let uu = tid + units * i;
        let r = r0 + uu / upr;
        let kpos = 16 * (uu % upr);
        let mut h = W4::new(0i32);
        let mut q = W4::new(0i32);
        if r < rows {
            q4k_load(w4, r, kpos, rv, &mut h, &mut q);
        }
        whdr[i] = h;
        wq[i] = q;
    }
    #[unroll]
    for i in 0..av {
        let vv = tid + units * i;
        let t = t0 + vv / vpr;
        let mut v = F4::new(0.0f32);
        if t < tokens {
            v = x4[t * k4 + vv % vpr];
        }
        areg[i] = v;
    }
    for c in 0..nk {
        let wb = (c % nbuf) * wsz;
        let ab = (c % nbuf) * asz;
        #[unroll]
        for i in 0..wu {
            let uu = tid + units * i;
            let off = wb + (uu / upr) * sk + 16 * (uu % upr);
            let kpos = c * ks + 16 * (uu % upr);
            q4k_stage16(whdr[i], wq[i], ((kpos % 256) / 32) as u32, &mut wsm, off);
        }
        #[unroll]
        for i in 0..av {
            let vv = tid + units * i;
            let off = ab + (vv / vpr) * sk + 4 * (vv % vpr);
            let v = areg[i];
            #[unroll]
            for e in 0..4usize {
                asm[off + e] = f16::cast_from(v.extract(e));
            }
        }
        sync_cube();
        let cn = c + 1;
        if cn < nk {
            #[unroll]
            for i in 0..wu {
                let uu = tid + units * i;
                let r = r0 + uu / upr;
                let kpos = cn * ks + 16 * (uu % upr);
                if r < rows {
                    let mut h = W4::new(0i32);
                    let mut q = W4::new(0i32);
                    q4k_load(w4, r, kpos, rv, &mut h, &mut q);
                    whdr[i] = h;
                    wq[i] = q;
                }
            }
            #[unroll]
            for i in 0..av {
                let vv = tid + units * i;
                let t = t0 + vv / vpr;
                if t < tokens {
                    areg[i] = x4[t * k4 + cn * vpr + vv % vpr];
                }
            }
        }
        #[unroll]
        for kk in 0..comptime![ks / kf] {
            #[unroll]
            for v in 0..vpp {
                let vp = pid + npl * v;
                if vp < np {
                    let pbt = vp / pr;
                    let pbr = vp % pr;
                    let mut fb = Sequence::<cmma::Matrix<f16>>::new();
                    #[unroll]
                    for j in 0..br {
                        let mut b = unset_factor(MatrixIdent::B, m, n, kf, cmma::MatrixLayout::ColMajor);
                        let offb = wb + (pbr * br + j) * n * sk + kk * kf;
                        cmma::load(&mut b, wsm.slice(offb, offb + (n - 1) * sk + kf), sk as u32);
                        fb.push(b);
                    }
                    #[unroll]
                    for i in 0..bt {
                        let mut a = unset_factor(MatrixIdent::A, m, n, kf, cmma::MatrixLayout::RowMajor);
                        let offa = ab + (pbt * bt + i) * m * sk + kk * kf;
                        cmma::load(&mut a, asm.slice(offa, offa + (m - 1) * sk + kf), sk as u32);
                        #[unroll]
                        for j in 0..br {
                            let q = comptime![v * bt * br + i * br + j];
                            cmma::execute::<f16, f16, f32, f32, cmma::Plane>(
                                &a,
                                fb.index(j),
                                acc.index(q),
                                acc.index(q),
                            );
                        }
                    }
                }
            }
        }
        if !db {
            sync_cube();
        }
    }
    #[unroll]
    for v in 0..vpp {
        let vp = pid + npl * v;
        if vp < np {
            let pbt = vp / pr;
            let pbr = vp % pr;
            #[unroll]
            for i in 0..bt {
                #[unroll]
                for j in 0..br {
                    let q = comptime![v * bt * br + i * br + j];
                    let t = t0 + (pbt * bt + i) * m;
                    let r = r0 + (pbr * br + j) * n;
                    if r < rows {
                        let off = t * rows + r;
                        cmma::store(
                            out.slice_mut(off, off + (m - 1) * rows + n),
                            acc.index(q),
                            rows as u32,
                            cmma::MatrixLayout::RowMajor,
                        );
                    }
                }
            }
        }
    }
}

static LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// GEMM launches so far in this process (tests, benches).
pub fn launches() -> u64 {
    LAUNCHES.load(Ordering::Relaxed)
}

thread_local! {
    /// Tests and benches: this thread's tile in place of the tuner's.
    static FORCED: std::cell::Cell<Option<GemmShape>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with this thread's GEMM tile forced to `shape` (`None`: autotune).
pub fn with_shape<R>(shape: Option<GemmShape>, f: impl FnOnce() -> R) -> R {
    let b = FORCED.with(|v| v.replace(shape));
    let r = f();
    FORCED.with(|v| v.set(b));
    r
}

/// The client's half cooperative-matrix default and whether the GEMM can run a `rows × k`
/// weight: `k % 256 == 0`, a fragment whose `n` divides `rows`.
pub fn mma_for(
    client: &cubecl::client::Client,
    rows: usize,
    k: usize,
) -> Option<(usize, usize, usize)> {
    if k == 0 || !k.is_multiple_of(QK_K) {
        return None;
    }
    let s = super::universal::mma_shape(client)?;
    if rows.is_multiple_of(s.1) {
        return Some(s);
    }
    let shapes = mma_shapes(client);
    [16usize, 8]
        .into_iter()
        .map(|q| (q, q, q))
        .find(|f| shapes.contains(f) && rows.is_multiple_of(f.1))
}

/// One [`qgemm_cmma_q4k_h`] launch: `w` the Q4_K weight words (`rows × k`, row r at byte
/// `r·k/256·144`), `x` contiguous `[tokens, k]` f32; returns the `[tokens, rows]` prefix view of
/// a token-padded output.
#[allow(clippy::too_many_arguments)]
pub fn gemm_with(
    shape: GemmShape,
    mma: (usize, usize, usize),
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
) -> Result<CubeTensor> {
    let client = x.client.clone();
    let padded = kernel_output(
        client.clone(),
        x.device.clone(),
        [tokens.div_ceil(shape.t) * shape.t, rows].into(),
        DType::F32,
    );
    kq_cube_gemm_into([w, x], [&padded], mma, [rows, k, tokens], shape)?;
    Ok(CubeTensor::new_contiguous(
        client,
        x.device.clone(),
        [tokens, rows].into(),
        padded.handle.clone(),
        DType::F32,
    ))
}

/// M4-S8n, `q.kq_cube_gemm` (new id), a = `[mma.0, mma.1, mma.2, rows, k, tokens, shape.t,
/// shape.r, shape.pt, shape.pr, shape.ks, frag.0, frag.1, frag.2, db]` (`frag` = `shape.frag`,
/// `[0, 0, 0]` when `None`; `db` the double-buffer choice computed inside); moved from
/// [`gemm_with`] (`crates/konyok-quant/src/cube/kq_cube.rs:403–515`, the
/// `qgemm_cmma_q4k_h::launch_unchecked` at :481). `ins = [w, x]` (Q4_K weight words from
/// [`super::upload_words`], contiguous `[tokens, k]` f32), `outs = [padded]`
/// (`[tokens.div_ceil(shape.t)·shape.t, rows]` f32; only rows `< tokens` are written).
pub(crate) fn kq_cube_gemm_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    mma: (usize, usize, usize),
    [rows, k, tokens]: [usize; 3],
    shape: GemmShape,
) -> Result<()> {
    let [w, x] = ins;
    let [padded] = outs;
    let client = x.client.clone();
    let hw = &client.properties().hardware;
    let max_units = hw.max_units_per_cube.min(hw.max_cube_dim.0);
    let l = shape
        .launch(
            mma,
            hw.plane_size_min.max(1),
            hw.plane_size_max.max(1),
            max_units,
            hw.max_shared_memory_size,
        )
        .ok_or_else(|| Error::InvalidInput(format!("{shape} does not fit this device")))?;
    if k == 0 || !k.is_multiple_of(QK_K) || !k.is_multiple_of(shape.ks) {
        return Err(Error::InvalidInput(format!(
            "{shape}: k = {k} (needs a multiple of 256 and of {})",
            shape.ks
        )));
    }
    if !rows.is_multiple_of(l.n) {
        return Err(Error::InvalidInput(format!(
            "{shape}: rows = {rows} not a multiple of the fragment's {}",
            l.n
        )));
    }
    let words = rows * (k / QK_K) * (Q4K_BLOCK_BYTES / 4);
    if w.meta.shape().num_elements() < words {
        return Err(Error::InvalidInput(format!(
            "Q4_K weight {rows}x{k}: {} words, needs {words}",
            w.meta.shape().num_elements()
        )));
    }
    let db = crate::knobs::kq::get().cube_db
        && 4 * (shape.t + shape.r) * (shape.ks + 8) <= hw.max_shared_memory_size;
    let frag = shape.frag.unwrap_or((0, 0, 0));
    let a: Vec<u32> = vec![
        mma.0 as u32,
        mma.1 as u32,
        mma.2 as u32,
        rows as u32,
        k as u32,
        tokens as u32,
        shape.t as u32,
        shape.r as u32,
        shape.pt as u32,
        shape.pr as u32,
        shape.ks as u32,
        frag.0 as u32,
        frag.1 as u32,
        frag.2 as u32,
        u32::from(db),
    ];
    let _t = konyok_backend::ltrace::scope("q.kq_cube_gemm", &a);
    let (tiles_t, tiles_r) = (tokens.div_ceil(shape.t), rows.div_ceil(shape.r));
    if tiles_t > 65_535 || tiles_r > 65_535 {
        return Err(Error::InvalidInput(format!(
            "GEMM grid too large: {rows} rows x {tokens} tokens"
        )));
    }
    let w4 = CubeTensor::new_contiguous(
        client.clone(),
        w.device.clone(),
        [words].into(),
        w.handle.clone(),
        DType::I32,
    );
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
    // SAFETY: cube (X, Y) covers tokens T·X .. +T and rows R·Y .. +R; weight reads are guarded by
    unsafe {
        qgemm_cmma_q4k_h::launch_unchecked(
            &client,
            CubeCount::Static(
                u32_of(tiles_t, "token tiles")?,
                u32_of(tiles_r, "row tiles")?,
                1,
            ),
            CubeDim::new_1d(u32_of(l.units, "units")?),
            w4.into_tensor_arg(),
            x.clone().into_tensor_arg(),
            padded.clone().into_tensor_arg(),
            u32_of(rows, "rows")?,
            u32_of(k, "k")?,
            u32_of(tokens, "tokens")?,
            l.m,
            l.n,
            l.kf,
            l.bt,
            l.br,
            shape.pt,
            shape.pr,
            shape.ks,
            l.units,
            l.vpp,
            db,
        );
    }
    Ok(())
}

/// Tiles (T, R, pt, pr) added for this GEMM where `cmma` lowers to Metal 4 tensor ops: 8 or 16
/// planes holding one or two 32×32 accumulators each, the region where the M6 sweep of the
/// universal set peaked (`t128_r128_p2x4`: two per plane; four per plane or ks = 64 lose 10–300 %).
const KQ_TENSOR_OP_TILES: &[(usize, usize, usize, usize)] = &[
    (64, 128, 2, 4),
    (32, 128, 1, 4),
    (64, 256, 2, 4),
    (64, 256, 2, 8),
    (128, 256, 4, 4),
];

/// The tuning candidates of the Q4_K GEMM: the universal GEMM's ([`GemmShape::candidates_for`])
/// plus [`KQ_TENSOR_OP_TILES`] on the tensor-op fragments; for `rows` that are a multiple of a
/// tensor-op fragment the simdgroup 8×8 candidates (there for other rows only; 2.5–3× slower on
/// an M6) are left out.
pub fn candidates(
    frags: &[(usize, usize, usize)],
    flexible: bool,
    rows: Option<usize>,
) -> Vec<GemmShape> {
    let mut v = GemmShape::candidates_for(frags, flexible);
    if !flexible {
        return v;
    }
    let tensor_frags: Vec<_> = super::universal::TENSOR_OP_FRAGMENTS
        .iter()
        .copied()
        .filter(|f| frags.contains(f))
        .collect();
    for &(t, r, pt, pr) in KQ_TENSOR_OP_TILES {
        for &frag in &tensor_frags {
            let s = GemmShape {
                t,
                r,
                pt,
                pr,
                ks: 32,
                frag: Some(frag),
            };
            if !v.contains(&s) {
                v.push(s);
            }
        }
    }
    if let Some(rows) = rows
        && tensor_frags.iter().any(|f| rows.is_multiple_of(f.1))
    {
        v.retain(|s| s.tensor_op());
    }
    v
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GemmKey {
    rows: usize,
    k: usize,
    /// tokens rounded up to a power of two (≥ 16)
    tokens: usize,
}

impl std::fmt::Display for GemmKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "kq-cube-q4k-{}x{}-t{}", self.rows, self.k, self.tokens)
    }
}

impl cubecl::tune::AutotuneKey for GemmKey {}

type GemmIn = (
    CubeTensor,
    CubeTensor,
    usize,
    usize,
    usize,
    std::sync::Arc<std::sync::Mutex<Option<CubeTensor>>>,
);

/// The Q4_K GEMM `[tokens, rows] = x · Wᵀ` ([`qgemm_cmma_q4k_h`]) on the half cooperative-matrix
/// shape `mma` ([`mma_for`]). Tile: this thread's forced one ([`with_shape`]), else autotune
/// over [`GemmShape::candidates_for`] (`KONYOK_UNI_TUNE=0` or exact numerics:
/// [`GemmShape::default_for`]).
pub fn gemm(
    mma: (usize, usize, usize),
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
) -> Result<CubeTensor> {
    use cubecl::tune::{LocalTuner, Tunable, TunableSet, TuneGroup, local_tuner};
    let client = x.client.clone();
    let pinned = !tune_on() || konyok_kernel::tune::exact();
    if let Some(s) = FORCED
        .with(|v| v.get())
        .or(pinned.then(|| GemmShape::default_for(&client)))
    {
        return gemm_with(s, mma, w, x, rows, k, tokens);
    }
    if super::kq_gemv_cube::cold_tune_on() {
        static COLD: konyok_kernel::tune::ColdTuner =
            konyok_kernel::tune::ColdTuner::new("konyok-kq-cube-gemm");
        let hw = client.properties().hardware.clone();
        let max_units = hw.max_units_per_cube.min(hw.max_cube_dim.0);
        let cands: Vec<GemmShape> =
            candidates(&mma_shapes(&client), flexible_mma(&client), Some(rows))
                .into_iter()
                .filter(|s| {
                    let n = s.frag.unwrap_or(mma).1;
                    k.is_multiple_of(s.ks)
                        && rows.is_multiple_of(n)
                        && s.launch(
                            mma,
                            hw.plane_size_min.max(1),
                            hw.plane_size_max.max(1),
                            max_units,
                            hw.max_shared_memory_size,
                        )
                        .is_some()
                })
                .collect();
        let key = GemmKey {
            rows,
            k,
            tokens: tokens.next_power_of_two().max(16),
        }
        .to_string();
        let wbytes = rows * (k / QK_K) * Q4K_BLOCK_BYTES;
        let i = COLD.pick(
            w,
            wbytes,
            tune_version(),
            &key,
            &cands,
            &|s: &GemmShape, wc| gemm_with(*s, mma, wc, x, rows, k, tokens).map(drop),
        )?;
        return gemm_with(cands[i], mma, w, x, rows, k, tokens);
    }
    static TUNER: LocalTuner<GemmKey, cubecl::CubeTuneId> = local_tuner!("konyok-kq-cube-gemm");
    let id = cubecl::CubeTuneId::new(&client, &x.device);
    let hw = client.properties().hardware.clone();
    let frags = mma_shapes(&client);
    let flexible = flexible_mma(&client);
    let set = TUNER.init(&id, move || {
        let group_all = TuneGroup::<GemmKey>::new("all", |_| 1);
        let key_of = |i: &GemmIn| GemmKey {
            rows: i.2,
            k: i.3,
            tokens: i.4.next_power_of_two().max(16),
        };
        let mut set: TunableSet<GemmKey, GemmIn, ()> = TunableSet::new_cloning_inputs(key_of);
        let max_units = hw.max_units_per_cube.min(hw.max_cube_dim.0);
        for shape in candidates(&frags, flexible, None) {
            if shape
                .launch(
                    mma,
                    hw.plane_size_min.max(1),
                    hw.plane_size_max.max(1),
                    max_units,
                    hw.max_shared_memory_size,
                )
                .is_none()
            {
                continue;
            }
            let n = shape.frag.unwrap_or(mma).1;
            let level = if shape.tensor_op() { 2 } else { 1 };
            let t = Tunable::new(
                &shape.to_string(),
                move |(w, x, rows, k, tokens, slot): GemmIn| {
                    if !k.is_multiple_of(shape.ks) || !rows.is_multiple_of(n) {
                        return Err(format!("{shape}: {rows} x {k}"));
                    }
                    let o = gemm_with(shape, mma, &w, &x, rows, k, tokens)
                        .map_err(|e| e.to_string())?;
                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(o);
                    Ok::<(), String>(())
                },
            )
            .group(&group_all, move |key: &GemmKey| {
                if key.k % shape.ks == 0 && key.rows % n == 0 {
                    level
                } else {
                    -1
                }
            });
            set = set.with(t);
        }
        set
    });
    let slot = std::sync::Arc::new(std::sync::Mutex::new(None));
    TUNER.execute(
        &id,
        &client,
        set,
        (w.clone(), x.clone(), rows, k, tokens, slot.clone()),
    );
    let out = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    out.ok_or_else(|| Error::Internal("Q4_K cube GEMM: the tuner ran no launch".into()))
}

/// `KONYOK_KQ_CUBE`: `1` routes every `#[cube]` port [`super::kq`] has (this Q4_K prefill GEMM and the
/// decode GEMV of every format), `0` none of them (the hand-written MSL kernels everywhere); unset
/// = `None`, each path's measured default ([`on`]: off; [`gemv_on`]: per format).
pub fn selected() -> Option<bool> {
    crate::knobs::kq::get().cube
}

thread_local! {
    static SELECT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with [`selected`] overridden on this thread (tests, benches).
pub fn with_selected<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let b = SELECT.with(|v| v.replace(Some(on)));
    let r = f();
    SELECT.with(|v| v.set(b));
    r
}

/// Whether the `#[cube]` GEMM takes Q4_K prefill launches on this thread (default off: the hand
/// MSL GEMM is 4-14 % faster on the M6).
pub fn on() -> bool {
    SELECT.with(|v| v.get()).or_else(selected).unwrap_or(false)
}

/// Whether the `#[cube]` decode GEMV takes a format's launches on this thread: the override /
/// `KONYOK_KQ_CUBE` if set, else `default` (the format's measured default,
/// [`super::kq_gemv_cube::GemvFmt::cube_default`]).
pub fn gemv_on(default: bool) -> bool {
    SELECT
        .with(|v| v.get())
        .or_else(selected)
        .unwrap_or(default)
}

/// Random well-formed Q4_K blocks: random codes and 6-bit scales/mins, `d`, `dmin` small.
pub fn random_q4k(rng: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut b = rng.bytes(rows * k / QK_K * Q4K_BLOCK_BYTES);
    for blk in b.as_chunks_mut::<Q4K_BLOCK_BYTES>().0 {
        blk[0..2].copy_from_slice(&f16::from_f32(0.001 + 0.02 * rng.unit().abs()).to_le_bytes());
        blk[2..4].copy_from_slice(&f16::from_f32(0.001 + 0.01 * rng.unit().abs()).to_le_bytes());
    }
    b
}

/// ggml `get_scale_min_k4`.
fn scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// The staged half weights of a Q4_K row: `half(d·sc·q − dmin·m)` with the products in f32,
/// `fused` the hand kernel's expression as `fma(d1, q, −m1)` (what Metal's compiler contracts
/// `d1 * q - m1` to) or not.
pub fn staged_row(row: &[u8], fused: bool) -> Vec<f16> {
    let mut out = Vec::with_capacity(row.len() / Q4K_BLOCK_BYTES * QK_K);
    for b in row.as_chunks::<Q4K_BLOCK_BYTES>().0 {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        for kb in 0..QK_K {
            let j = kb / 32;
            let (sc, mn) = scale_min(j, &b[4..16]);
            let (d1, m1) = (d * f32::from(sc), dmin * f32::from(mn));
            let q = (b[16 + 32 * (kb / 64) + kb % 32] >> (4 * (j & 1))) & 0xF;
            let v = if fused {
                d1.mul_add(f32::from(q), -m1)
            } else {
                d1 * f32::from(q) - m1
            };
            out.push(f16::from_f32(v));
        }
    }
    out
}

/// A Q4_K prefill GEMM case on a device: the production path is [`gemm`] (autotune), a
/// configuration forces one of the device's tiles ([`GemmShape::candidates_for`]: the
/// candidates depend on the fragment shapes the device lists, so they come from here rather
/// than from declared knobs), the baseline `konyok-msl` is the hand-written MSL GEMM (half mode).
#[derive(Debug)]
pub struct Q4kGemmProblem {
    rows: usize,
    k: usize,
    tokens: usize,
    bytes: Vec<u8>,
    x: Vec<f32>,
    w: CubeTensor,
    xt: CubeTensor,
    mma: (usize, usize, usize),
    msl: bool,
}

impl Q4kGemmProblem {
    /// A tile as a configuration: `[t, r, pt, pr, ks, m, n, k]` (`m = 0`: the default fragment).
    fn config(s: GemmShape) -> Config {
        let (m, n, k) = s.frag.unwrap_or((0, 0, 0));
        Config {
            label: s.to_string(),
            values: vec![s.t, s.r, s.pt, s.pr, s.ks, m, n, k],
        }
    }

    fn shape(c: &Config) -> Option<GemmShape> {
        let v = &c.values;
        (v.len() == 8).then(|| GemmShape {
            t: v[0],
            r: v[1],
            pt: v[2],
            pr: v[3],
            ks: v[4],
            frag: (v[5] > 0).then_some((v[5], v[6], v[7])),
        })
    }
}

impl Problem for Q4kGemmProblem {
    fn new(dev: &konyok_kernel::Device, case: &Case, rng: &mut Rng) -> Result<Self> {
        if case.fmt != "q4_K" {
            return Err(Error::Unsupported(format!(
                "Q4_K cube GEMM: format {}",
                case.fmt
            )));
        }
        let (rows, k, tokens) = (case.rows, case.cols, case.tokens);
        let bytes = random_q4k(rng, rows, k);
        let x = rng.activations(tokens * k);
        let xt = konyok_kernel::upload_f32(dev, x.clone(), tokens, k)?;
        let mma = mma_for(&xt.client, rows, k).ok_or_else(|| {
            Error::Unsupported("Q4_K cube GEMM: no half cooperative-matrix shape here".into())
        })?;
        let w = super::upload_words(&bytes, dev)
            .try_into_primitive::<burn_cubecl::CubeBackend>()
            .map_err(|_| Error::Unsupported("Q4_K cube GEMM: not a cube device".into()))?;
        let msl = super::tensor_ops::runs_msl(&xt.client);
        Ok(Q4kGemmProblem {
            rows,
            k,
            tokens,
            bytes,
            x,
            w,
            xt,
            mma,
            msl,
        })
    }

    fn configs(&self, _knobs: &[Knob]) -> Vec<Config> {
        let c = &self.xt.client;
        candidates(&mma_shapes(c), flexible_mma(c), Some(self.rows))
            .into_iter()
            .map(Q4kGemmProblem::config)
            .collect()
    }

    fn launch(&self, config: Option<&Config>, _i: u64) -> Result<CubeTensor> {
        let shape = match config {
            Some(c) => Some(
                Q4kGemmProblem::shape(c)
                    .ok_or_else(|| Error::InvalidInput(format!("Q4_K GEMM: {}", c.label)))?,
            ),
            None => None,
        };
        let run = || gemm(self.mma, &self.w, &self.xt, self.rows, self.k, self.tokens);
        match shape {
            Some(s) => with_shape(Some(s), run),
            None => run(),
        }
    }

    fn baselines(&self) -> Vec<&'static str> {
        if self.msl { vec!["konyok-msl"] } else { Vec::new() }
    }

    fn launch_baseline(&self, name: &str, _i: u64) -> Result<CubeTensor> {
        if name != "konyok-msl" || !self.msl {
            return Err(Error::Unsupported(format!("Q4_K GEMM baseline {name}")));
        }
        with_selected(false, || {
            super::kq::gemm_q4k_raw(
                &self.xt.client,
                &self.w,
                &self.xt,
                self.rows,
                self.k,
                self.tokens,
                super::tensor_ops::TopsMode::Half,
            )
        })
    }

    fn work(&self) -> Work {
        Work {
            bytes: self.bytes.len() as f64,
            flops: 2.0 * (self.rows * self.k * self.tokens) as f64,
        }
    }

    fn ggml_inputs(&self, _i: u64) -> Option<(cubecl::server::Handle, cubecl::server::Handle)> {
        Some((self.w.handle.clone(), self.xt.handle.clone()))
    }
}

/// The f64 sums of the GEMM's half operands (the staged weights [`staged_row`], the activations
/// rounded to half) and `Σ|w·x|`: the GEMM differs from them only in its f32 summation order.
pub fn q4k_reference(p: &Q4kGemmProblem) -> Reference {
    let (rows, k, tokens) = (p.rows, p.k, p.tokens);
    let rb = k / QK_K * Q4K_BLOCK_BYTES;
    let xh: Vec<f64> =
        p.x.iter()
            .map(|&v| f64::from(f16::from_f32(v).to_f32()))
            .collect();
    let mut r = Reference {
        exact: vec![0f64; tokens * rows],
        mag: vec![0f64; tokens * rows],
    };
    for row in 0..rows {
        let wh: Vec<f64> = staged_row(&p.bytes[row * rb..(row + 1) * rb], true)
            .iter()
            .map(|v| f64::from(v.to_f32()))
            .collect();
        for t in 0..tokens {
            let (mut e, mut m) = (0f64, 0f64);
            for (c, &wv) in wh.iter().enumerate() {
                let v = wv * xh[t * k + c];
                e += v;
                m += v.abs();
            }
            r.exact[t * rows + row] = e;
            r.mag[t * rows + row] = m;
        }
    }
    r
}

/// FNV-1a of this source file, computed at compile time: the bytes are hashed, not linked into
/// the binary (`konyok_kernel::tune::src_version_hashed`; release leak gate).
const SRC_FNV1A: u64 = konyok_kernel::tune::fnv1a(include_bytes!("kq_cube.rs"));

/// The on-disk tuning version of these kernels (`konyok_kernel::tune`, `KONYOK_TUNE_CACHE`): crate
/// version + a hash of this source file.
fn tune_version() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| konyok_kernel::tune::src_version_hashed(env!("CARGO_PKG_VERSION"), SRC_FNV1A))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::kq;
    use crate::cube::tensor_ops::{self, TopsMode};
    use burn::tensor::{Int, Tensor as BTensor, TensorData};
    use burn_cubecl::CubeBackend;
    use konyok_kernel::tune::{Ranking, with_ranking};

    struct Dev {
        dev: burn::tensor::Device,
        client: cubecl::client::Client,
        mma: (usize, usize, usize),
    }

    fn metal() -> Option<Dev> {
        let dev = konyok_backend::open(&"metal:0".parse().ok()?).ok()?;
        let probe = BTensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
        let pc: CubeTensor = probe.try_into_primitive::<CubeBackend>().ok()?;
        if !tensor_ops::runs_msl(&pc.client) {
            return None;
        }
        let mma = super::super::universal::mma_shape(&pc.client)?;
        Some(Dev {
            dev,
            client: pc.client,
            mma,
        })
    }

    fn words(d: &Dev, bytes: &[u8]) -> CubeTensor {
        super::super::upload_words(bytes, &d.dev)
            .try_into_primitive::<CubeBackend>()
            .unwrap()
    }

    fn xs(d: &Dev, x: &[f32], tokens: usize, k: usize) -> CubeTensor {
        BTensor::<2>::from_data(TensorData::new(x.to_vec(), [tokens, k]), &d.dev)
            .try_into_primitive::<CubeBackend>()
            .unwrap()
    }

    fn read(t: CubeTensor) -> Vec<f32> {
        BTensor::<2>::from_primitive::<CubeBackend>(t)
            .into_data()
            .try_into_vec_as::<f32>()
            .unwrap()
    }

    /// The hand-written MSL GEMM of [`kq`] (half mode, its default tile), `[tokens, rows]`.
    fn hand(
        d: &Dev,
        w: &CubeTensor,
        x: &CubeTensor,
        rows: usize,
        k: usize,
        tokens: usize,
    ) -> Vec<f32> {
        let out = kq::gemm_q4k_raw(&d.client, w, x, rows, k, tokens, TopsMode::Half).unwrap();
        read(out)
    }

    /// The candidates this device runs (plus `None`, the production path).
    fn shapes(d: &Dev) -> Vec<Option<GemmShape>> {
        let mut v = vec![None];
        v.extend(
            candidates(&mma_shapes(&d.client), flexible_mma(&d.client), None)
                .into_iter()
                .map(Some),
        );
        v
    }

    /// One-hot activations (`x[t, k] = [k == t]`) make a GEMM return its staged weights: every
    /// product but one is an exact zero. The `#[cube]` GEMM's staged weights are then
    /// bit-identical to the hand kernel's (and to the CPU's `half(d1·q − m1)`), for every tile.
    #[test]
    fn staged_weights_are_bit_identical_to_the_hand_kernel() {
        let Some(d) = metal() else {
            eprintln!("no Metal (MSL) device: skipped");
            return;
        };
        let mut rng = Rng(5);
        let (rows, k) = (96usize, 512usize);
        let bytes = random_q4k(&mut rng, rows, k);
        let w = words(&d, &bytes);
        let tokens = k;
        let x: Vec<f32> = (0..tokens * k)
            .map(|i| if i / k == i % k { 1.0 } else { 0.0 })
            .collect();
        let xt = xs(&d, &x, tokens, k);
        let want = hand(&d, &w, &xt, rows, k, tokens);
        let rb = k / QK_K * Q4K_BLOCK_BYTES;
        let (mut fused, mut plain) = (0usize, 0usize);
        for r in 0..rows {
            let (f, p) = (
                staged_row(&bytes[r * rb..(r + 1) * rb], true),
                staged_row(&bytes[r * rb..(r + 1) * rb], false),
            );
            for c in 0..k {
                let h = want[c * rows + r];
                assert!(
                    h == f[c].to_f32() || h == p[c].to_f32(),
                    "hand [{r},{c}] {h} vs cpu {} / {}",
                    f[c],
                    p[c]
                );
                fused += usize::from(h == f[c].to_f32());
                plain += usize::from(h == p[c].to_f32());
            }
        }
        eprintln!(
            "hand staging vs cpu: {fused} match fma, {plain} match mul-sub of {}",
            rows * k
        );
        let mut ran = 0;
        for shape in shapes(&d) {
            let tile = || with_shape(shape, || gemm(d.mma, &w, &xt, rows, k, tokens));
            let Ok(got) = with_ranking(Ranking::First, tile) else {
                continue;
            };
            let got = read(got);
            let diff = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                diff, 0,
                "{shape:?}: {diff} staged weights differ from the hand kernel's"
            );
            ran += 1;
        }
        eprintln!("bit-identical staging over {ran} tiles");
        assert!(ran > 1);
    }

    /// Through the kernel plugin: `KONYOK_KQ_CUBE` routes `kq::run`'s Q4_K prefill to this GEMM.
    #[test]
    fn kq_run_takes_the_cube_gemm_when_selected() {
        let Some(d) = metal() else { return };
        let mut rng = Rng(3);
        let (rows, k, tokens) = (128usize, 512usize, 33usize);
        let bytes = random_q4k(&mut rng, rows, k);
        let w = words(&d, &bytes);
        let x: Vec<f32> = (0..tokens * k).map(|_| rng.unit()).collect();
        let xt = xs(&d, &x, tokens, k);
        let before = launches();
        let got = with_selected(true, || {
            with_ranking(Ranking::First, || {
                read(kq::gemm_q4k_raw(&d.client, &w, &xt, rows, k, tokens, TopsMode::Half).unwrap())
            })
        });
        assert!(launches() > before);
        let want = with_selected(false, || hand(&d, &w, &xt, rows, k, tokens));
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-3, "{worst}");
    }
}

#[cfg(test)]
#[path = "kq_cube_s8_tests.rs"]
mod s8_tests;

#[cfg(test)]
mod tune_version_tests {
    /// The compile-time hash gives the version string `src_version` gave over the source text,
    /// so tuner caches keyed by it stay valid.
    #[test]
    fn noleak_tune_version_equals_src_version() {
        let text =
            konyok_kernel::tune::src_version(env!("CARGO_PKG_VERSION"), include_str!("kq_cube.rs"));
        assert_eq!(super::tune_version(), text);
    }
}
