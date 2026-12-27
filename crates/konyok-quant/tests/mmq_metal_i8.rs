// SPDX-License-Identifier: Apache-2.0

//! Int8 cooperative matrices (`i8 × i8 → i32` `cmma`) and the int8 prefill GEMM on them
//! (`cube::int8_gemm`) against host integer arithmetic, bit for bit, on every GPU of the build that
//! lists such a shape; on Metal 4 also against the hand-written int8 GEMM. A device without the
//! shapes must be refused, not computed wrongly.
//!
//! Run: `cargo test -p konyok-quant --features konyok-backend/metal --test mmq_metal_i8`

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    #[path = "sk_common/mod.rs"]
    mod sk_common;

    use burn_cubecl::tensor::CubeTensor;
    use cubecl::prelude::cmma::{MatrixIdent, MatrixLayout};
    use cubecl::prelude::*;
    use konyok_backend::{burn_cubecl, cubecl};
    use konyok_quant::cube::int8_gemm::{self, Codes};
    use konyok_quant::cube::tensor_ops::{self, TopsMode};
    use konyok_quant::cube::universal::GemmShape;
    use sk_common::{acts, floats, host, words};

    /// `out = a · b` plus an accumulator filled with `start`, one fragment per cube; every operand
    /// row or column major. The first step accumulates out of place, the others in place.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn fragments(
        left: &Tensor<Codes>,
        right: &Tensor<Codes>,
        out: &mut Tensor<i32>,
        rows: u32,
        cols: u32,
        inner: u32,
        start: i32,
        #[comptime] shape: (usize, usize, usize),
        #[comptime] by_column: (bool, bool, bool),
    ) {
        let (high, wide, depth) = shape;
        let (rows, cols, inner) = (rows as usize, cols as usize, inner as usize);
        let first_row = CUBE_POS_X as usize * high;
        let first_col = CUBE_POS_Y as usize * wide;
        let layout_left = comptime![if by_column.0 { MatrixLayout::ColMajor } else { MatrixLayout::RowMajor }];
        let layout_right = comptime![if by_column.1 { MatrixLayout::ColMajor } else { MatrixLayout::RowMajor }];
        let layout_out = comptime![if by_column.2 { MatrixLayout::ColMajor } else { MatrixLayout::RowMajor }];
        let before = cmma::Matrix::<i32>::from_value(
            MatrixIdent::Accumulator, high, wide, depth, MatrixLayout::Undefined, start,
        );
        let sums = cmma::Matrix::<i32>::from_value(
            MatrixIdent::Accumulator, high, wide, depth, MatrixLayout::Undefined, 0i32,
        );
        for step in 0..inner / depth {
            let at = step * depth;
            let (from_left, stride_left) = if comptime![by_column.0] {
                (at * rows + first_row, rows)
            } else {
                (first_row * inner + at, inner)
            };
            let (from_right, stride_right) = if comptime![by_column.1] {
                (first_col * inner + at, inner)
            } else {
                (at * cols + first_col, cols)
            };
            let a = cmma::Matrix::<Codes>::from_slice(
                MatrixIdent::A, high, wide, depth, layout_left,
                left.slice(from_left / 4, left.len()), stride_left as u32,
            );
            let b = cmma::Matrix::<Codes>::from_slice(
                MatrixIdent::B, high, wide, depth, layout_right,
                right.slice(from_right / 4, right.len()), stride_right as u32,
            );
            if step == 0 {
                cmma::execute::<Codes, Codes, i32, i32, cmma::Plane>(&a, &b, &before, &sums);
            } else {
                cmma::execute::<Codes, Codes, i32, i32, cmma::Plane>(&a, &b, &sums, &sums);
            }
        }
        let (from_out, stride_out) = if comptime![by_column.2] {
            (first_col * rows + first_row, rows)
        } else {
            (first_row * cols + first_col, cols)
        };
        let len = out.len();
        cmma::store(out.slice_mut(from_out, len), &sums, stride_out as u32, layout_out);
    }

    /// The GPUs of this build, with the name they were opened by.
    fn gpus() -> Vec<(&'static str, burn::tensor::Device)> {
        ["metal:0", "vulkan:0"]
            .into_iter()
            .filter_map(|name| Some((name, konyok_backend::open(&name.parse().ok()?).ok()?)))
            .collect()
    }

    fn client(gpu: &burn::tensor::Device) -> cubecl::client::Client {
        floats(vec![0.0], 1, 1, gpu).client
    }

    /// Pseudo-random bytes over the whole range, −128 included.
    fn noise(len: usize, seed: u32) -> Vec<i8> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 11) as i8
            })
            .collect()
    }

    fn transposed<T: Copy>(values: &[T], cols: usize) -> Vec<T> {
        let rows = values.len() / cols;
        (0..cols).flat_map(|col| (0..rows).map(move |row| values[row * cols + col])).collect()
    }

    fn i32s(tensor: &CubeTensor) -> Vec<i32> {
        let bytes = tensor.client.read_one(tensor.handle.clone()).unwrap();
        bytemuck::cast_slice::<u8, i32>(&bytes).to_vec()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// A row of two scales of the 27B `ffn_down` whose ratio · 127 is exactly 110.5: `d · (127 / max)`
    /// rounds it to 111, `(d · 127) / max` to 110.
    const TIE_ROW: usize = 5;

    /// Rows of 2-bit blocks: an f16 scale (of either sign, one all-zero row) and `group` codes,
    /// 3 only in the rows `wide` picks.
    fn weights(rows: usize, cols: usize, group: usize, wide: fn(usize) -> bool) -> Vec<u8> {
        let mut raw = noise(rows * cols, 77).into_iter();
        let mut out = Vec::new();
        for row in 0..rows {
            for block in 0..cols / group {
                let sign = if (row + block) % 5 == 0 { -1.0 } else { 1.0 };
                let scale = if row == 3 { 0.0 } else { sign * 0.004 * (1.0 + ((row * 31 + block * 17) % 97) as f32 / 40.0) };
                let scale = match (row, block) {
                    (TIE_ROW, 0) => half::f16::from_bits(0x22F2),
                    (TIE_ROW, _) => half::f16::from_bits(0x220B),
                    _ => half::f16::from_f32(scale),
                };
                out.extend(scale.to_le_bytes());
                for _ in 0..group / 4 {
                    let mut byte = 0u8;
                    for lane in 0..4 {
                        let code = raw.next().unwrap() as u8 % if wide(row) { 4 } else { 3 };
                        byte |= code << (2 * lane);
                    }
                    out.push(byte);
                }
            }
        }
        out
    }

    /// The GEMM's arithmetic on the host: `[tokens, rows]`.
    fn reference(weight: &[u8], x: &[f32], rows: usize, cols: usize, group: usize) -> Vec<f32> {
        let block_bytes = 2 + group / 4;
        let row_bytes = cols / group * block_bytes;
        let scale_at = |row: usize, block: usize| {
            let at = row * row_bytes + block * block_bytes;
            half::f16::from_le_bytes([weight[at], weight[at + 1]]).to_f32()
        };
        let code_at = |row: usize, col: usize| {
            let at = row * row_bytes + col / group * block_bytes + 2 + col % group / 4;
            i32::from(weight[at] >> (2 * (col % 4)) & 3)
        };
        let peak_of = |values: &mut dyn Iterator<Item = f32>| values.fold(0f32, |peak, value| peak.max(value.abs()));
        let inverse = |limit: f32, peak: f32| if peak > 0.0 { limit / peak } else { 0.0 };
        let folded: Vec<(f32, Vec<i32>)> = (0..rows)
            .map(|row| {
                let limit = if (0..cols).any(|col| code_at(row, col) == 3) { 63.0 } else { 127.0 };
                let peak = peak_of(&mut (0..cols / group).map(|block| scale_at(row, block)));
                let values = (0..cols)
                    .map(|col| {
                        let factor = (scale_at(row, col / group) * inverse(limit, peak)).round_ties_even();
                        (code_at(row, col) - 1) * factor as i32
                    })
                    .collect();
                (peak * (1.0 / limit), values)
            })
            .collect();
        x.chunks(cols)
            .flat_map(|token| {
                let peak = peak_of(&mut token.iter().copied());
                let codes: Vec<i32> = token
                    .iter()
                    .map(|value| (value * inverse(127.0, peak)).round_ties_even().clamp(-127.0, 127.0) as i32)
                    .collect();
                folded
                    .iter()
                    .map(|(scale, row)| {
                        let sum: i32 = row.iter().zip(&codes).map(|(weight, code)| weight * code).sum();
                        sum as f32 * scale * (peak * (1.0 / 127.0))
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Every tile the tests launch on `client`: the default, and each fragment on small tiles.
    fn tiles(client: &cubecl::client::Client) -> Vec<Option<GemmShape>> {
        let mut all = vec![None];
        for frag in int8_gemm::shapes(client) {
            for (pt, pr, ks) in [(2, 2, 128), (4, 1, 64), (1, 4, 32)] {
                let tile = GemmShape { t: 2 * frag.0 * pt, r: frag.1 * pr, pt, pr, ks, frag: Some(frag) };
                all.push(Some(tile));
            }
        }
        all
    }

    #[test]
    fn int8_fragments_are_exact_in_every_layout() {
        for (name, gpu) in gpus() {
            let client = client(&gpu);
            let shapes = int8_gemm::shapes(&client);
            eprintln!("{name}: i8 x i8 -> i32 shapes {shapes:?}");
            assert_eq!(tensor_ops::has_tensor_ops(&client), name == "metal:0" && !shapes.is_empty());
            for (high, wide, depth) in shapes {
                let (rows, cols, inner) = (2 * high, 3 * wide, 4 * depth);
                let left = noise(rows * inner, 5);
                let right = noise(inner * cols, 9);
                let start = -70_001;
                let want: Vec<i32> = (0..rows * cols)
                    .map(|at| {
                        let products = (0..inner).map(|mid| {
                            i32::from(left[at / cols * inner + mid]) * i32::from(right[mid * cols + at % cols])
                        });
                        start + products.sum::<i32>()
                    })
                    .collect();
                for flags in 0..8u8 {
                    let by_column = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
                    let stored = |values: &[i8], width, flip: bool| {
                        let values = if flip { transposed(values, width) } else { values.to_vec() };
                        words(bytemuck::cast_slice(&values), &gpu)
                    };
                    let a = stored(&left, inner, by_column.0);
                    let b = stored(&right, cols, by_column.1);
                    let out = words(&vec![0u8; 4 * rows * cols], &gpu);
                    // SAFETY: cube (x, y) < (rows / m, cols / n) touches its own fragments only.
                    unsafe {
                        fragments::launch_unchecked(
                            &client,
                            CubeCount::Static((rows / high) as u32, (cols / wide) as u32, 1),
                            CubeDim::new_1d(32),
                            a.into_tensor_arg(),
                            b.into_tensor_arg(),
                            out.clone().into_tensor_arg(),
                            rows as u32,
                            cols as u32,
                            inner as u32,
                            start,
                            (high, wide, depth),
                            by_column,
                        );
                    }
                    let got = i32s(&out)[..rows * cols].to_vec();
                    let got = if by_column.2 { transposed(&got, rows) } else { got };
                    assert_eq!(got, want, "{name} {high}x{wide}x{depth} {by_column:?}");
                }
            }
        }
    }

    #[test]
    fn int8_gemm_matches_the_host_bit_for_bit() {
        for (name, gpu) in gpus() {
            let client = client(&gpu);
            if int8_gemm::shapes(&client).is_empty() {
                assert!(!int8_gemm::on(&client) && !int8_gemm::applies(&client, 128, 1024));
                eprintln!("{name}: no i8 x i8 -> i32 shape, the int8 GEMM is refused");
                continue;
            }
            for (rows, cols, tokens, group) in [(64, 1024, 128, 128), (77, 512, 130, 64), (200, 2560, 9, 128)] {
                for wide in [(|_| false) as fn(usize) -> bool, |row| row % 7 == 1] {
                    let weight = weights(rows, cols, group, wide);
                    let x = acts(tokens * cols, 3);
                    let want = bits(&reference(&weight, &x, rows, cols, group));
                    let packed = words(&weight, &gpu);
                    let input = floats(x, tokens, cols, &gpu);
                    let row_bytes = weight.len() / rows;
                    for tile in tiles(&client) {
                        let got = int8_gemm::with_tile(tile, || {
                            let codes = int8_gemm::quantize(&input, tokens, cols).unwrap();
                            int8_gemm::gemm(&packed, &codes, rows, row_bytes, group as u32).unwrap()
                        });
                        let got = bits(&host(&got)[..tokens * rows]);
                        let wrong = got.iter().zip(&want).filter(|(got, want)| got != want).count();
                        assert_eq!(wrong, 0, "{name} {rows}x{cols} t{tokens} g{group} {tile:?} code 3 {}", wide(1));
                    }
                }
            }
        }
    }

    #[test]
    fn int8_gemm_matches_the_native_int8_gemm_on_ternary_weights() {
        for (name, gpu) in gpus() {
            let client = client(&gpu);
            if !tensor_ops::has_tensor_ops(&client) {
                continue;
            }
            let (rows, cols, tokens, group) = (300, 5120, 200, 128);
            let weight = weights(rows, cols, group, |_| false);
            let row_bytes = weight.len() / rows;
            let packed = words(&weight, &gpu);
            let input = floats(acts(tokens * cols, 8), tokens, cols, &gpu);
            let native = floats(vec![0.0; tokens * rows], tokens, rows, &gpu);
            tensor_ops::gemm(
                &client, TopsMode::Int8, &packed.handle, &input.handle, &native.handle,
                rows, cols, tokens, row_bytes, group as u32,
            )
            .unwrap();
            let codes = int8_gemm::quantize(&input, tokens, cols).unwrap();
            let got = int8_gemm::gemm(&packed, &codes, rows, row_bytes, group as u32).unwrap();
            assert_eq!(bits(&host(&got)[..tokens * rows]), bits(&host(&native)[..tokens * rows]), "{name}");
        }
    }
}
