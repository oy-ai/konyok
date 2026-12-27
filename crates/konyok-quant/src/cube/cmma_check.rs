// SPDX-License-Identifier: Apache-2.0

//! CubeCL `cmma` against a reference GEMM (half inputs, f32 accumulation) for every half → f32
//! cooperative-matrix shape a client advertises: on Metal the simdgroup 8×8×8 path and, on a GPU
//! with Metal 4 tensor ops (M5), the `mpp::tensor_ops::matmul2d` shapes of the vendored
//! `cubecl-cpp` (`vendor/cubecl-cpp/METAL4.md`); on Vulkan the `KHR_cooperative_matrix` shapes.
//! One kernel source for all of them.

#![allow(clippy::manual_is_multiple_of)]

use cubecl::prelude::cmma::{MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;
use konyok_backend::cubecl;

/// `out = a · b + init` for one `m × n` output fragment per cube (one plane): cube (x, y) owns
/// rows `m·x ..`, columns `n·y ..`. `a` is `rows × kdim` (row major: stride `kdim`; column
/// major: stride `rows`), `b` is `kdim × cols` (row major: stride `cols`; column major: stride
/// `kdim`), `out` is `rows × cols` (row major: stride `cols`; column major: stride `rows`).
/// The first step accumulates into a separate fragment (`execute(a, b, c, d)` with `c ≠ d`),
/// the rest in place; `from_value` fills `c` with `init`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn cmma_gemm(
    a: &Tensor<f16>,
    b: &Tensor<f16>,
    out: &mut Tensor<f32>,
    rows: u32,
    cols: u32,
    kdim: u32,
    init: f32,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
    #[comptime] a_col: bool,
    #[comptime] b_col: bool,
    #[comptime] out_col: bool,
) {
    let rows = rows as usize;
    let cols = cols as usize;
    let kdim = kdim as usize;
    let r0 = CUBE_POS_X as usize * m;
    let c0 = CUBE_POS_Y as usize * n;
    let la = comptime![if a_col {
        MatrixLayout::ColMajor
    } else {
        MatrixLayout::RowMajor
    }];
    let lb = comptime![if b_col {
        MatrixLayout::ColMajor
    } else {
        MatrixLayout::RowMajor
    }];
    let lo = comptime![if out_col {
        MatrixLayout::ColMajor
    } else {
        MatrixLayout::RowMajor
    }];
    let sa = if comptime![a_col] { rows } else { kdim };
    let sb = if comptime![b_col] { kdim } else { cols };
    let so = if comptime![out_col] { rows } else { cols };
    let c = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        m,
        n,
        k,
        MatrixLayout::Undefined,
        init,
    );
    // SAFETY: written by the first `execute` below before any read.
    let acc = unsafe {
        cmma::Matrix::<f32>::uninitialized(
            MatrixIdent::Accumulator,
            m,
            n,
            k,
            MatrixLayout::Undefined,
        )
    };
    let steps = kdim / k;
    for s in 0..steps {
        let kk = s * k;
        let oa = if comptime![a_col] {
            kk * rows + r0
        } else {
            r0 * kdim + kk
        };
        let ob = if comptime![b_col] {
            c0 * kdim + kk
        } else {
            kk * cols + c0
        };
        let fa = cmma::Matrix::<f16>::from_slice(
            MatrixIdent::A,
            m,
            n,
            k,
            la,
            a.slice(oa, a.len()),
            sa as u32,
        );
        let fb = cmma::Matrix::<f16>::from_slice(
            MatrixIdent::B,
            m,
            n,
            k,
            lb,
            b.slice(ob, b.len()),
            sb as u32,
        );
        if s == 0 {
            cmma::execute::<f16, f16, f32, f32, cmma::Plane>(&fa, &fb, &c, &acc);
        } else {
            cmma::execute::<f16, f16, f32, f32, cmma::Plane>(&fa, &fb, &acc, &acc);
        }
    }
    let oo = if comptime![out_col] {
        c0 * rows + r0
    } else {
        r0 * cols + c0
    };
    let len = out.len();
    cmma::store(out.slice_mut(oo, len), &acc, so as u32, lo);
}

/// The same product as [`cmma_gemm`], shaped like a tiled GEMM: the operands are staged in
/// shared memory (rows padded by 8 elements, A row or column major, B row or column major), and
/// a cube of `planes` (virtual) planes owns an `m × planes·nb·n` output block, each plane `nb`
/// fragments side by side that share one A fragment per K step (a `Sequence` of B fragments).
/// `a` is `rows × KDIM`, `b` is `KDIM × cols`, `out` is `rows × cols`, all row major.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn cmma_gemm_shared(
    a: &Tensor<f16>,
    b: &Tensor<f16>,
    out: &mut Tensor<f32>,
    cols: u32,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
    #[comptime] kdim: usize,
    #[comptime] planes: usize,
    #[comptime] nb: usize,
    #[comptime] units: usize,
    #[comptime] a_col: bool,
    #[comptime] b_col: bool,
) {
    let cols = cols as usize;
    let wide = comptime![planes * nb * n];
    let sa = comptime![if a_col { m + 8 } else { kdim + 8 }];
    let sb = comptime![if b_col { kdim + 8 } else { wide + 8 }];
    let mut asm = Shared::<[f16]>::new_slice(comptime![if a_col {
        kdim * (m + 8)
    } else {
        m * (kdim + 8)
    }]);
    let mut bsm = Shared::<[f16]>::new_slice(comptime![if b_col {
        wide * (kdim + 8)
    } else {
        kdim * (wide + 8)
    }]);
    let r0 = CUBE_POS_X as usize * m;
    let c0 = CUBE_POS_Y as usize * wide;
    let tid = UNIT_POS as usize;
    #[unroll]
    for q in 0..comptime![(m * kdim).div_ceil(units)] {
        let e = tid + q * units;
        if e < comptime![m * kdim] {
            let i = e / kdim;
            let l = e % kdim;
            let at = if comptime![a_col] {
                l * sa + i
            } else {
                i * sa + l
            };
            asm[at] = a[(r0 + i) * kdim + l];
        }
    }
    #[unroll]
    for q in 0..comptime![(kdim * wide).div_ceil(units)] {
        let e = tid + q * units;
        if e < comptime![kdim * wide] {
            let l = e / wide;
            let j = e % wide;
            let at = if comptime![b_col] {
                j * sb + l
            } else {
                l * sb + j
            };
            bsm[at] = b[l * cols + c0 + j];
        }
    }
    sync_cube();
    let la = comptime![if a_col {
        MatrixLayout::ColMajor
    } else {
        MatrixLayout::RowMajor
    }];
    let lb = comptime![if b_col {
        MatrixLayout::ColMajor
    } else {
        MatrixLayout::RowMajor
    }];
    let pid = tid / PLANE_DIM as usize;
    let npl = units / PLANE_DIM as usize;
    #[unroll]
    for v in 0..planes {
        let vp = pid + npl * v;
        if vp < planes {
            let mut acc = Sequence::<cmma::Matrix<f32>>::new();
            #[unroll]
            for _j in 0..nb {
                acc.push(cmma::Matrix::<f32>::from_value(
                    MatrixIdent::Accumulator,
                    m,
                    n,
                    k,
                    MatrixLayout::Undefined,
                    0.0f32,
                ));
            }
            #[unroll]
            for s in 0..comptime![kdim / k] {
                let kk = s * k;
                let mut fb = Sequence::<cmma::Matrix<f16>>::new();
                #[unroll]
                for j in 0..nb {
                    let c = (vp * nb + j) * n;
                    let ob = if comptime![b_col] {
                        c * sb + kk
                    } else {
                        kk * sb + c
                    };
                    let len = bsm.len();
                    fb.push(cmma::Matrix::<f16>::from_slice(
                        MatrixIdent::B,
                        m,
                        n,
                        k,
                        lb,
                        bsm.slice(ob, len),
                        sb as u32,
                    ));
                }
                let oa = if comptime![a_col] { kk * sa } else { kk };
                let len = asm.len();
                let fa = cmma::Matrix::<f16>::from_slice(
                    MatrixIdent::A,
                    m,
                    n,
                    k,
                    la,
                    asm.slice(oa, len),
                    sa as u32,
                );
                #[unroll]
                for j in 0..nb {
                    cmma::execute::<f16, f16, f32, f32, cmma::Plane>(
                        &fa,
                        fb.index(j),
                        acc.index(j),
                        acc.index(j),
                    );
                }
            }
            #[unroll]
            for j in 0..nb {
                let off = r0 * cols + c0 + (vp * nb + j) * n;
                let len = out.len();
                cmma::store(
                    out.slice_mut(off, len),
                    acc.index(j),
                    cols as u32,
                    MatrixLayout::RowMajor,
                );
            }
        }
    }
}

/// Fills `registers` with this lane's elements of its `ident` fragment of `source`, a row-major
/// matrix of `stride` columns whose fragment starts at element `first`
/// ([`cmma::MmaDefinition::position_of_nth`]).
#[cube]
fn lane_load<E: Scalar, N: Size, A: Scalar, B: Scalar, CD: Scalar>(
    registers: &mut Array<Vector<E, N>>,
    source: &Tensor<E>,
    def: &cmma::MmaDefinition<A, B, CD>,
    first: usize,
    stride: usize,
    #[comptime] ident: MatrixIdent,
) {
    let width = def.vector_size(ident);
    let vectors = def.vectors_per_lane(ident);
    #[unroll]
    for i in 0..vectors {
        let mut vector = Vector::empty();
        #[unroll]
        for e in 0..width {
            let (row, col) = def.position_of_nth(UNIT_POS_PLANE, (i * width + e) as u32, ident);
            vector.insert(e, source[first + row as usize * stride + col as usize]);
        }
        registers[i] = vector;
    }
}

/// `out = left · right + init` on the register-level MMA of one `m × n × k` configuration
/// ([`cmma::MmaDefinition`]), one `m × n` fragment per cube (one plane): cube (x, y) owns rows
/// `m·x ..`, columns `n·y ..`. `left` is `rows × depth`, `right` is `depth × cols`, `init` and
/// `out` are `rows × cols`, all row major. Each lane loads its own accumulator elements of `init`,
/// the K steps accumulate in those registers (`execute_inplace`), and each lane writes its own
/// elements of the result.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn mma_manual_gemm<Left: Scalar, Right: Scalar, Sum: Scalar>(
    left: &Tensor<Left>,
    right: &Tensor<Right>,
    init: &Tensor<Sum>,
    out: &mut Tensor<Sum>,
    cols: u32,
    depth: u32,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
) {
    let def = cmma::MmaDefinition::<Left, Right, Sum>::new(m, n, k);
    let (cols, depth) = (cols as usize, depth as usize);
    let first_row = CUBE_POS_X as usize * m;
    let first_col = CUBE_POS_Y as usize * n;
    let corner = first_row * cols + first_col;
    let size!(NA) = def.vector_size(MatrixIdent::A);
    let size!(NB) = def.vector_size(MatrixIdent::B);
    let sum_width = def.vector_size(MatrixIdent::Accumulator);
    let size!(NC) = sum_width;
    let mut left_registers = Array::<Vector<Left, NA>>::new(def.vectors_per_lane(MatrixIdent::A));
    let mut right_registers = Array::<Vector<Right, NB>>::new(def.vectors_per_lane(MatrixIdent::B));
    let sum_vectors = def.vectors_per_lane(MatrixIdent::Accumulator);
    let mut accumulator = Array::<Vector<Sum, NC>>::new(sum_vectors);
    lane_load(
        &mut accumulator,
        init,
        &def,
        corner,
        cols,
        MatrixIdent::Accumulator,
    );
    for step in 0..depth / k {
        let offset = step * k;
        lane_load(
            &mut left_registers,
            left,
            &def,
            first_row * depth + offset,
            depth,
            MatrixIdent::A,
        );
        lane_load(
            &mut right_registers,
            right,
            &def,
            offset * cols + first_col,
            cols,
            MatrixIdent::B,
        );
        def.execute_inplace(&left_registers, &right_registers, &mut accumulator);
    }
    #[unroll]
    for i in 0..sum_vectors {
        #[unroll]
        for e in 0..sum_width {
            let nth = (i * sum_width + e) as u32;
            let (row, col) = def.position_of_nth(UNIT_POS_PLANE, nth, MatrixIdent::Accumulator);
            out[corner + row as usize * cols + col as usize] = accumulator[i].extract(e);
        }
    }
}

/// The product of [`cmma_gemm`] in the shape of the engine's prefill GEMM (`qgemm_cmma_h`): a
/// run-time K loop of `stage`-value stages, each staged in shared memory (`left` `tokens × inner`
/// row major, `weight` `rows × inner` row major, i.e. B column major; rows padded by 8 halves), a
/// cube of 2 × 2 planes of 32 units, plane `p` owning `token_blocks × row_blocks` fragments at
/// tokens `m·token_blocks·(p / 2)`, rows `n·row_blocks·(p % 2)`, the accumulators live across the
/// loop. `out` is `T·⌈tokens/T⌉ × rows` for the cube's `T` tokens; `rows` and `inner` are
/// multiples of the cube's rows and `stage`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn cmma_gemm_staged(
    out: &mut Tensor<f32>,
    left: &Tensor<f16>,
    weight: &Tensor<f16>,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
    tokens: u32,
    rows: u32,
    inner: u32,
    #[comptime] token_blocks: usize,
    #[comptime] row_blocks: usize,
    #[comptime] stage: usize,
) {
    let tile_tokens = comptime![2 * m * token_blocks];
    let tile_rows = comptime![2 * n * row_blocks];
    let stride = comptime![stage + 8];
    let (tokens, rows, inner) = (tokens as usize, rows as usize, inner as usize);
    let token_base = CUBE_POS_X as usize * tile_tokens;
    let row_base = CUBE_POS_Y as usize * tile_rows;
    let unit = UNIT_POS as usize;
    let token_plane = unit / 64;
    let row_plane = unit / 32 % 2;
    let mut activations = Shared::<[f16]>::new_slice(comptime![tile_tokens * (stage + 8)]);
    let mut weights = Shared::<[f16]>::new_slice(comptime![tile_rows * (stage + 8)]);
    let mut accumulators = Sequence::<cmma::Matrix<f32>>::new();
    #[unroll]
    for _block in 0..comptime![token_blocks * row_blocks] {
        accumulators.push(cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            m,
            n,
            k,
            MatrixLayout::Undefined,
            0.0f32,
        ));
    }
    for stage_index in 0..inner / stage {
        let first = stage_index * stage;
        #[unroll]
        for chunk in 0..comptime![tile_tokens * stage / 128] {
            let at = unit + chunk * 128;
            let (token, depth) = (at / stage, at % stage);
            let mut value = f16::cast_from(0.0f32);
            if token_base + token < tokens {
                value = left[(token_base + token) * inner + first + depth];
            }
            activations[token * stride + depth] = value;
        }
        #[unroll]
        for chunk in 0..comptime![tile_rows * stage / 128] {
            let at = unit + chunk * 128;
            let (row, depth) = (at / stage, at % stage);
            weights[row * stride + depth] = weight[(row_base + row) * inner + first + depth];
        }
        sync_cube();
        #[unroll]
        for step in 0..comptime![stage / k] {
            let mut right = Sequence::<cmma::Matrix<f16>>::new();
            #[unroll]
            for block in 0..row_blocks {
                let offset = (row_plane * row_blocks + block) * n * stride + step * k;
                let len = weights.len();
                right.push(cmma::Matrix::<f16>::from_slice(
                    MatrixIdent::B,
                    m,
                    n,
                    k,
                    MatrixLayout::ColMajor,
                    weights.slice(offset, len),
                    stride as u32,
                ));
            }
            #[unroll]
            for token_block in 0..token_blocks {
                let offset = (token_plane * token_blocks + token_block) * m * stride + step * k;
                let len = activations.len();
                let fragment = cmma::Matrix::<f16>::from_slice(
                    MatrixIdent::A,
                    m,
                    n,
                    k,
                    MatrixLayout::RowMajor,
                    activations.slice(offset, len),
                    stride as u32,
                );
                #[unroll]
                for block in 0..row_blocks {
                    let index = comptime![token_block * row_blocks + block];
                    cmma::execute::<f16, f16, f32, f32, cmma::Plane>(
                        &fragment,
                        right.index(block),
                        accumulators.index(index),
                        accumulators.index(index),
                    );
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for index in 0..comptime![token_blocks * row_blocks] {
        let token = token_base + (token_plane * token_blocks + comptime![index / row_blocks]) * m;
        let row = row_base + (row_plane * row_blocks + comptime![index % row_blocks]) * n;
        let len = out.len();
        cmma::store(
            out.slice_mut(token * rows + row, len),
            accumulators.index(index),
            rows as u32,
            MatrixLayout::RowMajor,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Int, Tensor as BTensor, TensorData};
    use burn_cubecl::tensor::CubeTensor;
    use cubecl::ScalarArgType;
    use cubecl::num_traits::ToPrimitive;

    /// An element the register-MMA checks upload: a CubeCL scalar that also has a burn dtype.
    trait Operand: ScalarArgType + burn::tensor::Element {}
    impl<T: ScalarArgType + burn::tensor::Element> Operand for T {}
    use half::bf16;
    use konyok_backend::burn_cubecl;

    /// A 4-element tensor on `dev`, whose client and device the checks launch on.
    fn probe(dev: &burn::tensor::Device) -> CubeTensor {
        BTensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), dev)
            .try_into_primitive::<burn_cubecl::CubeBackend>()
            .unwrap()
    }

    /// Every half × half → f32 cmma shape of the client.
    fn half_shapes(client: &cubecl::client::Client) -> Vec<(usize, usize, usize)> {
        use cubecl::ir::{ElemType, FloatKind};
        let h = ElemType::Float(FloatKind::F16);
        let f = ElemType::Float(FloatKind::F32);
        client
            .features()
            .matmul
            .cmma
            .iter()
            .filter(|c| c.a_type == h && c.b_type == h && c.cd_type == f)
            .map(|c| (c.m as usize, c.n as usize, c.k as usize))
            .collect()
    }

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % 20001) as f32 / 10000.0 - 1.0
        }
    }

    /// Runs [`cmma_gemm`] for every shape and layout combination; returns the shapes it ran.
    fn check_device(dev: &burn::tensor::Device) -> Vec<(usize, usize, usize)> {
        let pc = probe(dev);
        let (client, device) = (pc.client.clone(), pc.device.clone());
        let shapes = half_shapes(&client);
        let mut rng = Rng(7);
        for &(m, n, k) in &shapes {
            let (rows, cols, kdim) = (2 * m, 3 * n, 4 * k.max(16));
            if kdim % k != 0 {
                continue;
            }
            let ah: Vec<f16> = (0..rows * kdim)
                .map(|_| f16::from_f32(rng.unit()))
                .collect();
            let bh: Vec<f16> = (0..kdim * cols)
                .map(|_| f16::from_f32(rng.unit()))
                .collect();
            let init = 0.5f32;
            for &(a_col, b_col, out_col) in &[
                (false, true, false),
                (true, false, true),
                (false, false, false),
                (true, true, false),
            ] {
                let at = |i: usize, j: usize| ah[i * kdim + j];
                let bt = |i: usize, j: usize| bh[i * cols + j];
                let a_mem: Vec<f16> = if a_col {
                    (0..kdim)
                        .flat_map(|j| (0..rows).map(move |i| (i, j)))
                        .map(|(i, j)| at(i, j))
                        .collect()
                } else {
                    ah.clone()
                };
                let b_mem: Vec<f16> = if b_col {
                    (0..cols)
                        .flat_map(|j| (0..kdim).map(move |i| (i, j)))
                        .map(|(i, j)| bt(i, j))
                        .collect()
                } else {
                    bh.clone()
                };
                let mk = |v: &[f16], shape: [usize; 1], dt: DType| {
                    let hdl = client.create_from_slice(bytemuck::cast_slice(v));
                    CubeTensor::new_contiguous(
                        client.clone(),
                        device.clone(),
                        shape.into(),
                        hdl,
                        dt,
                    )
                };
                let ta = mk(&a_mem, [rows * kdim], DType::F16);
                let tb = mk(&b_mem, [kdim * cols], DType::F16);
                let to = CubeTensor::new_contiguous(
                    client.clone(),
                    device.clone(),
                    [rows * cols].into(),
                    client.empty(4 * rows * cols),
                    DType::F32,
                );
                // SAFETY: cube (x, y) < (rows / m, cols / n) reads the fragments of A rows
                unsafe {
                    cmma_gemm::launch_unchecked(
                        &client,
                        CubeCount::Static((rows / m) as u32, (cols / n) as u32, 1),
                        CubeDim::new_1d(32),
                        ta.into_tensor_arg(),
                        tb.into_tensor_arg(),
                        to.clone().into_tensor_arg(),
                        rows as u32,
                        cols as u32,
                        kdim as u32,
                        init,
                        m,
                        n,
                        k,
                        a_col,
                        b_col,
                        out_col,
                    );
                }
                let bytes = client.read_one(to.handle.clone()).unwrap();
                let got: &[f32] = bytemuck::cast_slice(&bytes);
                let mut worst = 0f64;
                for i in 0..rows {
                    for j in 0..cols {
                        let exact: f64 = f64::from(init)
                            + (0..kdim)
                                .map(|l| {
                                    f64::from(at(i, l).to_f32()) * f64::from(bt(l, j).to_f32())
                                })
                                .sum::<f64>();
                        let mag: f64 = f64::from(init)
                            + (0..kdim)
                                .map(|l| {
                                    (f64::from(at(i, l).to_f32()) * f64::from(bt(l, j).to_f32()))
                                        .abs()
                                })
                                .sum::<f64>();
                        let g = if out_col {
                            got[j * rows + i]
                        } else {
                            got[i * cols + j]
                        };
                        let e = (f64::from(g) - exact).abs() / mag;
                        assert!(
                            e.is_finite(),
                            "{m}x{n}x{k} ({a_col},{b_col},{out_col}) [{i},{j}]: {g}"
                        );
                        worst = worst.max(e);
                    }
                }
                assert!(
                    worst <= 1e-6,
                    "{m}x{n}x{k} a_col {a_col} b_col {b_col} out_col {out_col}: {worst:e}"
                );
            }
        }
        shapes
    }

    /// Runs [`cmma_gemm_shared`] (shared-memory operands, 2 planes × 2 fragments per cube) for
    /// every shape and shared-memory layout.
    fn check_device_shared(dev: &burn::tensor::Device) {
        let pc = probe(dev);
        let (client, device) = (pc.client.clone(), pc.device.clone());
        let mut rng = Rng(11);
        let (planes, nb) = (2usize, 2usize);
        let plane = client.properties().hardware.plane_size_min.max(32) as usize;
        for (m, n, k) in half_shapes(&client) {
            let kdim = 2 * k.max(16);
            let wide = planes * nb * n;
            let (rows, cols) = (2 * m, 2 * wide);
            let ah: Vec<f16> = (0..rows * kdim)
                .map(|_| f16::from_f32(rng.unit()))
                .collect();
            let bh: Vec<f16> = (0..kdim * cols)
                .map(|_| f16::from_f32(rng.unit()))
                .collect();
            for &(a_col, b_col) in &[(false, true), (true, false), (false, false), (true, true)] {
                let mk = |v: &[f16], len: usize| {
                    let hdl = client.create_from_slice(bytemuck::cast_slice(v));
                    CubeTensor::new_contiguous(
                        client.clone(),
                        device.clone(),
                        [len].into(),
                        hdl,
                        DType::F16,
                    )
                };
                let ta = mk(&ah, rows * kdim);
                let tb = mk(&bh, kdim * cols);
                let to = CubeTensor::new_contiguous(
                    client.clone(),
                    device.clone(),
                    [rows * cols].into(),
                    client.empty(4 * rows * cols),
                    DType::F32,
                );
                let units = planes * plane;
                // SAFETY: cube (x, y) < (rows / m, cols / wide) reads A rows m·x.., B columns
                unsafe {
                    cmma_gemm_shared::launch_unchecked(
                        &client,
                        CubeCount::Static((rows / m) as u32, (cols / wide) as u32, 1),
                        CubeDim::new_1d(units as u32),
                        ta.into_tensor_arg(),
                        tb.into_tensor_arg(),
                        to.clone().into_tensor_arg(),
                        cols as u32,
                        m,
                        n,
                        k,
                        kdim,
                        planes,
                        nb,
                        units,
                        a_col,
                        b_col,
                    );
                }
                let worst = worst_of(
                    &client,
                    &to,
                    (rows, cols, kdim),
                    |i, l| ah[i * kdim + l],
                    |l, j| bh[l * cols + j],
                );
                assert!(
                    worst <= 1e-6,
                    "shared {m}x{n}x{k} a_col {a_col} b_col {b_col}: {worst:e}"
                );
            }
        }
    }

    /// [`worst_error`] (no `init`) of the `rows × cols` row-major result in `out`, `inner` the
    /// depth of the product.
    fn worst_of(
        client: &cubecl::client::Client,
        out: &CubeTensor,
        (rows, cols, inner): (usize, usize, usize),
        left: impl Fn(usize, usize) -> f16,
        right: impl Fn(usize, usize) -> f16,
    ) -> f64 {
        let bytes = client.read_one(out.handle.clone()).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        worst_error(
            rows,
            cols,
            inner,
            |_, _| 0.0,
            |row, step| f64::from(left(row, step).to_f32()),
            |step, col| f64::from(right(step, col).to_f32()),
            |row, col| f64::from(got[row * cols + col]),
        )
    }

    /// The largest error relative to Σ|a·b| + |init| over a `rows × cols` result `got = a · b +
    /// init`, the reference summed in f64.
    #[allow(clippy::too_many_arguments)]
    fn worst_error(
        rows: usize,
        cols: usize,
        kdim: usize,
        init: impl Fn(usize, usize) -> f64,
        left: impl Fn(usize, usize) -> f64,
        right: impl Fn(usize, usize) -> f64,
        got: impl Fn(usize, usize) -> f64,
    ) -> f64 {
        let mut worst = 0f64;
        for row in 0..rows {
            for col in 0..cols {
                let products = (0..kdim).map(|l| left(row, l) * right(l, col));
                let exact = init(row, col) + products.clone().sum::<f64>();
                let mag = init(row, col).abs() + products.map(f64::abs).sum::<f64>();
                let value = got(row, col);
                assert!(value.is_finite(), "[{row},{col}]: {value}");
                worst = worst.max((value - exact).abs() / mag.max(f64::MIN_POSITIVE));
            }
        }
        worst
    }

    /// A random value of `Element`: integers over the type's range (i8 −127..=127, u8 0..=255),
    /// floats in [−1, 1].
    fn draw<Element: Operand>(rng: &mut Rng) -> Element {
        use cubecl::ir::ElemType;
        let unit = rng.unit();
        let value = match Element::cube_type() {
            ElemType::Int(_) => (unit * 127.0).round(),
            ElemType::UInt(_) => ((unit + 1.0) * 127.5).round(),
            _ => unit,
        };
        <Element as cubecl::num_traits::NumCast>::from(value).unwrap()
    }

    /// [`mma_manual_gemm`] for one register-level MMA configuration on `cuda:0` (2 × 3 fragments,
    /// 4 K steps, a random accumulator) against the host GEMM: integer products bit-exact, float
    /// products within f32 accumulation (K · ε relative to Σ|a·b| + |c|). The configuration must
    /// be advertised in `features().matmul.mma`. Skipped without `cuda:0`.
    fn cuda_mma<Left: Operand, Right: Operand, Sum: Operand>((m, n, k): (usize, usize, usize)) {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let cuda = konyok_backend::open(&"cuda:0".parse().unwrap());
        let Some(CubeTensor { client, device, .. }) = cuda.ok().map(|dev| probe(&dev)) else {
            eprintln!("skipped: no cuda:0");
            return;
        };
        let advertised = client.features().matmul.mma.iter().any(|offered| {
            (offered.a_type, offered.b_type, offered.cd_type)
                == (Left::cube_type(), Right::cube_type(), Sum::cube_type())
                && (offered.m, offered.n, offered.k) == (m as u32, n as u32, k as u32)
        });
        let name = format!(
            "{:?} x {:?} -> {:?} {m}x{n}x{k}",
            Left::cube_type(),
            Right::cube_type(),
            Sum::cube_type()
        );
        assert!(advertised, "cuda:0 does not advertise {name}");
        let (rows, cols, depth) = (2 * m, 3 * n, 4 * k);
        let mut rng = Rng(13);
        let left: Vec<Left> = (0..rows * depth).map(|_| draw(&mut rng)).collect();
        let right: Vec<Right> = (0..depth * cols).map(|_| draw(&mut rng)).collect();
        let init: Vec<Sum> = (0..rows * cols).map(|_| draw(&mut rng)).collect();
        let tensor = |bytes: &[u8], dtype: DType, shape: [usize; 2]| {
            let handle = client.create_from_slice(bytes);
            CubeTensor::new_contiguous(client.clone(), device.clone(), shape.into(), handle, dtype)
        };
        let out = tensor(Sum::as_bytes(&init), Sum::dtype(), [rows, cols]);
        mma_manual_gemm::launch::<Left, Right, Sum>(
            &client,
            CubeCount::Static((rows / m) as u32, (cols / n) as u32, 1),
            CubeDim::new_1d(32),
            tensor(Left::as_bytes(&left), Left::dtype(), [rows, depth]).into_tensor_arg(),
            tensor(Right::as_bytes(&right), Right::dtype(), [depth, cols]).into_tensor_arg(),
            tensor(Sum::as_bytes(&init), Sum::dtype(), [rows, cols]).into_tensor_arg(),
            out.clone().into_tensor_arg(),
            cols as u32,
            depth as u32,
            m,
            n,
            k,
        );
        let bytes = client.read_one(out.handle).unwrap();
        let got = Sum::from_bytes(&bytes);
        let value = |v: &dyn ToPrimitive| v.to_f64().unwrap();
        let worst = worst_error(
            rows,
            cols,
            depth,
            |row, col| value(&init[row * cols + col]),
            |row, l| value(&left[row * depth + l]),
            |l, col| value(&right[l * cols + col]),
            |row, col| value(&got[row * cols + col]),
        );
        let bound = match Sum::cube_type() {
            cubecl::ir::ElemType::Float(_) => depth as f64 * f64::from(f32::EPSILON),
            _ => 0.0,
        };
        assert!(worst <= bound, "{name}: {worst:e} > {bound:e}");
        eprintln!("cuda:0 mma {name}: worst {worst:e}");
    }

    /// f16 × f16 → f32 `m16n8k16` (MMVQ-class decode and wide GEMM in half precision).
    #[test]
    fn cuda_mma_f16_matches_the_host_gemm() {
        cuda_mma::<f16, f16, f32>((16, 8, 16));
    }

    /// bf16 × bf16 → f32 `m16n8k16`.
    #[test]
    fn cuda_mma_bf16_matches_the_host_gemm() {
        cuda_mma::<bf16, bf16, f32>((16, 8, 16));
    }

    /// 8-bit integer × 8-bit integer → i32 `m16n8k32`, every signedness pair (bit-exact).
    #[test]
    fn cuda_mma_int8_is_exact() {
        cuda_mma::<i8, i8, i32>((16, 8, 32));
        cuda_mma::<u8, u8, i32>((16, 8, 32));
        cuda_mma::<i8, u8, i32>((16, 8, 32));
        cuda_mma::<u8, i8, i32>((16, 8, 32));
    }

    /// The n = 16 shapes of the vendored `cubecl-cpp`'s `TENSOR_OP_SHAPES`.
    const TENSOR_OP_N16: [(usize, usize, usize); 3] = [(32, 16, 16), (32, 16, 32), (16, 16, 32)];

    /// The half → f32 shapes with n = 16 the client advertises; where `cmma` lowers to Metal 4
    /// tensor ops (32×32×32 listed) every [`TENSOR_OP_N16`] shape must be among them.
    fn n16_shapes(client: &cubecl::client::Client) -> Vec<(usize, usize, usize)> {
        let shapes = half_shapes(client);
        if shapes.contains(&(32, 32, 32)) {
            for shape in TENSOR_OP_N16 {
                assert!(
                    shapes.contains(&shape),
                    "{shape:?} not advertised: {shapes:?}"
                );
            }
        }
        shapes.into_iter().filter(|shape| shape.1 == 16).collect()
    }

    /// Every n = 16 tensor-op shape is advertised where the GPU runs Metal 4 tensor ops.
    #[test]
    fn cmma_n16_shapes_are_advertised_with_tensor_ops() {
        if let Ok(device) = konyok_backend::open(&"metal:0".parse().unwrap()) {
            let shapes = n16_shapes(&probe(&device).client);
            eprintln!("metal:0: n = 16 shapes: {shapes:?}");
        }
    }

    /// [`cmma_gemm_staged`] (run-time K loop, shared-memory stages, several n = 16 accumulators
    /// per plane: the tiles that returned zeros, `vendor/cubecl-cpp/METAL4.md`) equals the
    /// reference GEMM on Metal for every n = 16 shape, with a partial token tile.
    #[test]
    fn cmma_n16_staged_gemm_matches_the_reference_gemm() {
        let Ok(backend) = konyok_backend::open(&"metal:0".parse().unwrap()) else {
            return;
        };
        let found = probe(&backend);
        let (client, device) = (found.client.clone(), found.device.clone());
        let mut rng = Rng(13);
        for (m, n, k) in n16_shapes(&client) {
            for (token_blocks, row_blocks, stage) in
                [(1, 2, 64), (2, 2, 64), (2, 4, 32), (4, 4, 32)]
            {
                let (tile_tokens, tile_rows) = (2 * m * token_blocks, 2 * n * row_blocks);
                let (tokens, rows, inner) = (tile_tokens + 9, 2 * tile_rows, 4 * stage);
                let mut halves = |len: usize| -> Vec<f16> {
                    (0..len).map(|_| f16::from_f32(rng.unit())).collect()
                };
                let (left, weight) = (halves(tokens * inner), halves(rows * inner));
                let upload = |values: &[f16]| {
                    let handle = client.create_from_slice(bytemuck::cast_slice(values));
                    let shape = [values.len()].into();
                    CubeTensor::new_contiguous(
                        client.clone(),
                        device.clone(),
                        shape,
                        handle,
                        DType::F16,
                    )
                };
                let out = CubeTensor::new_contiguous(
                    client.clone(),
                    device.clone(),
                    [2 * tile_tokens * rows].into(),
                    client.empty(8 * tile_tokens * rows),
                    DType::F32,
                );
                cmma_gemm_staged::launch(
                    &client,
                    CubeCount::Static(2, 2, 1),
                    CubeDim::new_1d(128),
                    out.clone().into_tensor_arg(),
                    upload(&left).into_tensor_arg(),
                    upload(&weight).into_tensor_arg(),
                    m,
                    n,
                    k,
                    tokens as u32,
                    rows as u32,
                    inner as u32,
                    token_blocks,
                    row_blocks,
                    stage,
                );
                let worst = worst_of(
                    &client,
                    &out,
                    (tokens, rows, inner),
                    |token, depth| left[token * inner + depth],
                    |depth, row| weight[row * inner + depth],
                );
                let tile = (tile_tokens, tile_rows, stage);
                assert!(worst <= 1e-6, "{m}x{n}x{k} tile {tile:?}: {worst:e}");
            }
        }
    }

    /// `cmma` with half inputs and f32 accumulation equals the reference GEMM (f64 sums of the
    /// exact half products) within f32 rounding, for every shape the GPU advertises and every
    /// operand layout. On an M5 this covers the tensor-op shapes (`CUBECL_METAL_TENSOR_OPS=0`
    /// runs the 8×8×8 path alone).
    #[test]
    fn cmma_half_matches_the_reference_gemm() {
        for spec in ["metal:0", "vulkan:0"] {
            let Ok(dev) = konyok_backend::open(&spec.parse().unwrap()) else {
                continue;
            };
            let shapes = check_device(&dev);
            check_device_shared(&dev);
            eprintln!("{spec}: cmma half -> f32 shapes checked: {shapes:?}");
        }
    }
}
