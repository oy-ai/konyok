// SPDX-License-Identifier: Apache-2.0

//! Q8_1 activations produced by the kernel that makes the activation (the decode GEMV's input).
//!
//! The fast decode GEMV (`konyok_quant::cube::q8f`, CUDA default) reads its input as Q8_1: 32-value
//! blocks of signed 8-bit codes in `dp4a` byte order, an f16-rounded scale and the code sum. Its
//! input is almost always the Hadamard-transformed output of a fused producer here or in another
//! L1 crate (norm + Hadamard, SwiGLU + Hadamard, gate + Hadamard, the attention's merge + gate +
//! Hadamard, the GDN decode's out-Hadamard); a separate quantiser launch per GEMV input was ~260
//! of the ~1040 launches of a bonsai decode step (now ~775). The producers now also write the codes
//! ([`q8_block`], the quantiser's exact arithmetic: the same bits) and [`publish`] them under the
//! output's buffer, and the GEMV takes them from [`lookup`] instead of launching the quantiser.
//! The `konyok_ops` producers (norm / SwiGLU / gate + Hadamard) also write them for a prefill block
//! of rows (flat `[rows · n / 32]` blocks, the prefill int8 GEMM's input layout).
//!
//! * [`scratch`]: the per-thread buffer of `n_blocks` blocks (`[codes 8·n | scales n | sums n]`
//!   words), one per device and size for the life of the thread (graph replay keeps addresses);
//!   every writer of a size takes it through here, which drops what was published for that size;
//! * [`publish`] / [`lookup`]: the codes of one tensor (by buffer identity; the entry holds the
//!   tensor, so its buffer cannot be reused while published);
//! * [`producer_on`]: whether producers write the codes (`KONYOK_Q8_FUSE=0` turns it off; otherwise
//!   where the Q8 GEMV is on: `KONYOK_GEMV_Q8`, by default CUDA).

konyok_backend::with_cube! {
    use konyok_backend::burn_cubecl::{self, tensor::CubeTensor};
    use konyok_backend::cubecl;
    use cubecl::prelude::*;
    use std::cell::RefCell;

    /// Whether the fused producers write Q8_1 codes for `client` (see the module docs).
    pub fn producer_on(client: &cubecl::client::Client) -> bool {
        if !crate::knobs::kernels::get().q8_fuse {
            return false;
        }
        match crate::knobs::kernels::get().gemv_q8 {
            Some(on) => on,
            None => client.name() == "cuda",
        }
    }

    type Bufs = Vec<(burn_cubecl::CubeDevice, usize, CubeTensor)>;
    /// (buffer key of the published tensor, its element count) → (the tensor, its codes)
    type Published = Vec<((usize, u64), usize, CubeTensor, CubeTensor)>;

    thread_local! {
        static BUFS: RefCell<Bufs> = const { RefCell::new(Vec::new()) };
        static PUBLISHED: RefCell<Published> = const { RefCell::new(Vec::new()) };
    }

    fn key(t: &CubeTensor) -> (usize, u64) {
        (t.handle.memory.descriptor().id.value, t.handle.offset_start.unwrap_or(0))
    }

    /// This thread's buffer for `n_blocks` blocks (I32 words `[codes 8·n | scales n | sums n]`),
    /// for a launch about to write it: whatever was [`publish`]ed in it is dropped. Valid until
    /// the next `scratch` of the same size on this thread, so its readers are enqueued before.
    pub fn scratch(client: &cubecl::client::Client, dev: &burn_cubecl::CubeDevice, n_blocks: usize) -> CubeTensor {
        PUBLISHED.with(|p| p.borrow_mut().retain(|(_, n, _, codes)| !(*n == 32 * n_blocks && codes.device == *dev)));
        BUFS.with(|b| {
            let mut b = b.borrow_mut();
            if let Some((_, _, t)) = b.iter().find(|(d, n, _)| d == dev && *n == n_blocks) {
                return t.clone();
            }
            let t = konyok_backend::kernel_output(client.clone(), dev.clone(), [n_blocks * 10].into(), burn::tensor::DType::I32);
            b.push((dev.clone(), n_blocks, t.clone()));
            t
        })
    }

    /// Drop this thread's [`scratch`] buffers and [`publish`]ed codes (every device): the next
    /// writer of a size allocates a fresh buffer. After a refused graph capture (R03-mt3) the
    /// scratch the window wrote carries the failure (CubeCL claims it, "The bytes were never
    /// written"); a fresh allocation carries none.
    pub fn release_thread() {
        PUBLISHED.with(|p| p.borrow_mut().clear());
        BUFS.with(|b| b.borrow_mut().clear());
    }

    /// The three views of a [`scratch`] buffer of `n_blocks` blocks: codes, scales, sums.
    pub fn views(buf: &CubeTensor, n_blocks: usize) -> (CubeTensor, CubeTensor, CubeTensor) {
        let view = |words: usize| CubeTensor { handle: buf.handle.clone().offset_start(4 * words as u64), ..buf.clone() };
        (buf.clone(), view(8 * n_blocks), view(9 * n_blocks))
    }

    /// Record that `codes` (a [`scratch`] buffer) hold the Q8_1 blocks of `t` (contiguous f32).
    pub fn publish(t: &CubeTensor, codes: &CubeTensor) {
        let n = t.meta.shape().iter().product::<usize>();
        let k = key(t);
        PUBLISHED.with(|p| {
            let mut p = p.borrow_mut();
            p.retain(|(pk, _, _, _)| *pk != k);
            p.push((k, n, t.clone(), codes.clone()));
        });
    }

    /// The published codes of `t` (same buffer, offset and element count), if any.
    pub fn lookup(t: &CubeTensor) -> Option<CubeTensor> {
        let n = t.meta.shape().iter().product::<usize>();
        let k = key(t);
        PUBLISHED.with(|p| {
            p.borrow()
                .iter()
                .find(|(pk, pn, _, _)| *pk == k && *pn == n)
                .map(|(_, _, _, codes)| codes.clone())
        })
    }

    /// Q8_1 blocks wanted from a producer writing `n` contiguous values of `like`'s device: the
    /// scratch buffer, or `None` (off, or `n` not whole blocks).
    pub fn wanted(like: &CubeTensor, n: usize) -> Option<CubeTensor> {
        (n.is_multiple_of(32) && n > 0 && producer_on(&like.client)).then(|| scratch(&like.client, &like.device, n / 32))
    }

    /// Whether [`q8_regs`] applies to a producer's FWHT of `block` values by `units` units
    /// (`block = 4 · units`, a power of 4, whole 32-value blocks per warp).
    pub fn regs_layout(block: usize, units: usize) -> bool {
        block == 4 * units
            && block.is_power_of_two()
            && block.trailing_zeros().is_multiple_of(2)
            && units.is_multiple_of(32)
            && block.is_multiple_of(units)
    }

    /// Round a non-negative finite f32 to the nearest f16 value (ties to even), as f32 (copy of
    /// `konyok_quant`'s `round_to_f16`: the quantiser's arithmetic, bit for bit).
    #[allow(clippy::manual_range_contains)]
    #[cube]
    pub fn round_to_f16(v: f32) -> f32 {
        let bits = u32::reinterpret(v);
        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mut out = f32::reinterpret(0x7F80_0000u32);
        if exp >= -14 && exp <= 15 {
            let rem = bits & 0x1FFF;
            let mut r = bits & 0xFFFF_E000u32;
            if rem > 0x1000 || (rem == 0x1000 && (bits & 0x2000) != 0) {
                r += 0x2000;
            }
            out = f32::reinterpret(r);
            if out > 65504.0 {
                out = f32::reinterpret(0x7F80_0000u32);
            }
        } else if exp < -14 {
            let s = v * 16777216.0f32;
            let n = f32::floor(s);
            let f = s - n;
            let mut q = n;
            if f > 0.5 || (f == 0.5 && (u32::cast_from(n) & 1) == 1) {
                q = n + 1.0;
            }
            out = q * 5.9604645e-8f32;
        }
        out
    }

    /// C `roundf` (half away from zero) to i32 (copy of `konyok_quant`'s).
    #[cube]
    pub fn roundf_i32(v: f32) -> i32 {
        let a = f32::abs(v);
        let n = f32::floor(a);
        let mut r = n;
        if a - n >= 0.5 {
            r = n + 1.0;
        }
        let ri = i32::cast_from(r);
        let mut out = ri;
        if v < 0.0 {
            out = -ri;
        }
        out
    }

    /// One Q8_1 block by one warp (`konyok_quant`'s `q8_1_quantize_w`, the same codes, scale and sum):
    /// lane `lane` holds value `v` of block `blk`.
    #[cube]
    pub fn q8_block(v: f32, lane: u32, blk: usize, xq: &mut Tensor<i32>, xd: &mut Tensor<f32>, xs: &mut Tensor<i32>) {
        let amax = plane_max(f32::abs(v));
        let d = amax / 127.0f32;
        let mut q = 0i32;
        if amax != 0.0 {
            q = roundf_i32(v / d);
        }
        let sum = plane_sum(q);
        let wi = lane % 8;
        let h = wi / 4;
        let i = wi % 4;
        let mut word = 0u32;
        #[unroll]
        for m in 0..4u32 {
            let b = plane_shuffle(q, 16 * h + 4 * m + i);
            word |= (u32::reinterpret(b) & 0xFF) << (8 * m);
        }
        if lane < 8 {
            xq[blk * 8 + lane as usize] = i32::reinterpret(word);
        }
        if lane == 0 {
            xd[blk] = round_to_f16(d);
            xs[blk] = sum;
        }
    }

    /// The Q8_1 blocks of `src[o .. o + block]` (written by this cube before a `sync_cube`; read
    /// only, `&mut` because the producers hold their output that way), by the cube's
    /// `units / 32` warps (32-lane planes): warp `w` takes blocks `o / 32 + w + r · units / 32`,
    /// `r < block / units` (`units` must divide `block`), all loads first and the reductions of
    /// its blocks interleaved (independent shuffle chains: one block's latency, not four).
    #[cube]
    pub fn q8_epilogue(
        src: &mut Tensor<f32>,
        o: usize,
        xq: &mut Tensor<i32>,
        xd: &mut Tensor<f32>,
        xs: &mut Tensor<i32>,
        #[comptime] block: usize,
        #[comptime] units: usize,
    ) {
        let lane = UNIT_POS % 32;
        let warp = (UNIT_POS / 32) as usize;
        let nw = comptime![units / 32];
        let per = comptime![block / units];
        let mut v = Array::<f32>::new(per);
        #[unroll]
        for r in 0..per {
            v[r] = src[o + 32 * (warp + r * nw) + lane as usize];
        }
        q8_regs(&v, o, xq, xd, xs, block, units);
    }

    /// [`q8_epilogue`] from registers: unit `32·w + lane` holds element
    /// `o + 32·(w + r·units/32) + lane` of the block in `v[r]` — the layout
    /// `crate::cube::fwht4` leaves its values in for `block = 4 · units` a power of 4
    /// (unit `t` holds `t + r · block/4`), so a producer quantises its transformed block
    /// straight from the FWHT's registers (no barrier, no reload).
    #[cube]
    pub fn q8_regs(
        v: &Array<f32>,
        o: usize,
        xq: &mut Tensor<i32>,
        xd: &mut Tensor<f32>,
        xs: &mut Tensor<i32>,
        #[comptime] block: usize,
        #[comptime] units: usize,
    ) {
        let lane = UNIT_POS % 32;
        let warp = (UNIT_POS / 32) as usize;
        let nw = comptime![units / 32];
        let per = comptime![block / units];
        let mut amax = Array::<f32>::new(per);
        #[unroll]
        for r in 0..per {
            amax[r] = f32::abs(v[r]);
        }
        #[unroll]
        for step in 0..5u32 {
            let off = 16u32 >> step;
            #[unroll]
            for r in 0..per {
                amax[r] = f32::max(amax[r], plane_shuffle_xor(amax[r], off));
            }
        }
        let mut q = Array::<i32>::new(per);
        let mut dd = Array::<f32>::new(per);
        #[unroll]
        for r in 0..per {
            let d = amax[r] / 127.0f32;
            let mut c = 0i32;
            if amax[r] != 0.0 {
                c = roundf_i32(v[r] / d);
            }
            q[r] = c;
            dd[r] = d;
        }
        let mut sum = Array::<i32>::new(per);
        #[unroll]
        for r in 0..per {
            sum[r] = q[r];
        }
        #[unroll]
        for step in 0..5u32 {
            let off = 16u32 >> step;
            #[unroll]
            for r in 0..per {
                sum[r] += plane_shuffle_xor(sum[r], off);
            }
        }
        let wi = lane % 8;
        let h = wi / 4;
        let i = wi % 4;
        let seg = (UNIT_POS_PLANE / 32u32) * 32u32;
        #[unroll]
        for r in 0..per {
            let mut word = 0u32;
            #[unroll]
            for m in 0..4u32 {
                let b = plane_shuffle(q[r], seg + 16 * h + 4 * m + i);
                word |= (u32::reinterpret(b) & 0xFF) << (8 * m);
            }
            let blk = o / 32 + warp + r * nw;
            if lane < 8 {
                xq[blk * 8 + lane as usize] = i32::reinterpret(word);
            }
            if lane == 0 {
                xd[blk] = round_to_f16(dd[r]);
                xs[blk] = sum[r];
            }
        }
    }
}
