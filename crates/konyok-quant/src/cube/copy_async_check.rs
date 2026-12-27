// SPDX-License-Identifier: Apache-2.0

//! CubeCL's staged copies (`Barrier::memcpy_async*`) against plain loads: one kernel source for
//! CUDA, where the copy overlaps the kernel, and Metal, where the vendored `cubecl-cpp` runs it in
//! order (`vendor/cubecl-cpp/METAL4.md`, "Staged copies").

use cubecl::prelude::barrier::Barrier;
use cubecl::prelude::*;
use half::f16;
use konyok_backend::cubecl;

/// Rows and columns of the staged tile; a cube has one unit per row.
const TILE: usize = 64;
/// Elements per vector of the tile.
const LANES: usize = 4;
/// Vectors per tile row.
const ROW: usize = TILE / LANES;

/// How a cube fills its shared-memory tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Staging {
    /// Each unit loads its row, then `sync_cube`.
    Plain,
    /// Each unit hands its row to `memcpy_async`.
    PerUnit,
    /// The cube copies the whole tile with `memcpy_async_cooperative`.
    Cooperative,
    /// The same in two copies whose lengths do not divide by the number of units.
    CooperativeParts,
}

/// Vectors of the first copy of [`Staging::CooperativeParts`]; the second has fewer than units.
const PART: usize = 1000;

/// Cube `x` stages tile `x` of `input` and writes `Σ (col + 1) · tile[row][col]` of every row.
/// `arrivals` is the arrival count of the shared barrier.
#[cube(launch)]
fn staged_rows(
    input: &Tensor<Vector<f16, Const<LANES>>>,
    output: &mut Tensor<f32>,
    #[comptime] staging: Staging,
    #[comptime] arrivals: u32,
) {
    let mut tile = Shared::<[Vector<f16, Const<LANES>>]>::new_slice(TILE * ROW);
    let first = CUBE_POS_X as usize * TILE * ROW;
    let row = UNIT_POS as usize;
    let start = row * ROW;
    if comptime![staging == Staging::Plain] {
        for col in 0..ROW {
            tile[start + col] = input[first + start + col];
        }
        sync_cube();
    } else {
        let barrier = Barrier::shared(arrivals, UNIT_POS == 0);
        if comptime![staging == Staging::Cooperative] {
            barrier.memcpy_async_cooperative(
                &input[first..first + TILE * ROW],
                &mut tile[0..TILE * ROW],
            );
        } else if comptime![staging == Staging::CooperativeParts] {
            barrier.memcpy_async_cooperative(&input[first..first + PART], &mut tile[0..PART]);
            barrier.memcpy_async_cooperative(
                &input[first + PART..first + TILE * ROW],
                &mut tile[PART..TILE * ROW],
            );
        } else {
            let source = first + start;
            barrier.memcpy_async(&input[source..source + ROW], &mut tile[start..start + ROW]);
        }
        barrier.arrive_and_wait();
    }
    let read = (row + 1) % TILE;
    let mut sum = 0.0f32;
    for col in 0..ROW {
        let values = tile[read * ROW + col];
        #[unroll]
        for lane in 0..LANES {
            sum += f32::cast_from(values.extract(lane)) * f32::cast_from(col * LANES + lane + 1);
        }
    }
    output[CUBE_POS_X as usize * TILE + read] = sum;
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Int, Tensor as BTensor, TensorData};
    use konyok_backend::burn_cubecl::{CubeBackend, tensor::CubeTensor};
    use konyok_backend::devcaps::{StagedCopy, staged_copy};

    /// A tensor on each of this build's devices that runs staged copies.
    fn devices() -> Vec<(&'static str, CubeTensor)> {
        #[cfg(feature = "cuda")]
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        ["metal:0", "cuda:0"]
            .into_iter()
            .filter_map(|spec| {
                let device = konyok_backend::open(&spec.parse().unwrap()).ok()?;
                let probe = BTensor::<1, Int>::from_data(TensorData::new(vec![0i32], [1]), &device);
                let probe = probe.try_into_primitive::<CubeBackend>().unwrap();
                (staged_copy(&probe.client) != StagedCopy::Unsupported).then_some((spec, probe))
            })
            .inspect(|(spec, _)| eprintln!("staged copies on {spec}"))
            .collect()
    }

    /// Whole numbers in −127..=127, so every weighted row sum is exact in f32 in any order.
    fn tiles(count: usize) -> Vec<f16> {
        let mut state = 7u64;
        (0..count * TILE * TILE)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                f16::from_f32(((state >> 33) % 255) as f32 - 127.0)
            })
            .collect()
    }

    /// `count` tiles of `values` on the device of `probe`, and a result of one f32 per tile row.
    /// The result starts as NaN: a fresh buffer may be the last run's, with the right sums in it,
    /// and would hide a kernel that never ran.
    fn operands(probe: &CubeTensor, values: &[f16], count: usize) -> [CubeTensor; 2] {
        let client = &probe.client;
        let input = client.create_from_slice(bytemuck::cast_slice(values));
        let output = client.create_from_slice(bytemuck::cast_slice(&vec![f32::NAN; count * TILE]));
        [
            (input, count * TILE * TILE, DType::F16),
            (output, count * TILE, DType::F32),
        ]
        .map(|(handle, len, dtype)| {
            let device = probe.device.clone();
            CubeTensor::new_contiguous(client.clone(), device, [len].into(), handle, dtype)
        })
    }

    /// The bits of `Σ (col + 1) · value` of every tile row, summed on the host.
    fn row_sums(values: &[f16]) -> Vec<u32> {
        let sum = |row: &[f16]| -> f32 {
            let weighted = row.iter().zip(1u16..);
            weighted.map(|(v, w)| v.to_f32() * f32::from(w)).sum()
        };
        values.chunks(TILE).map(|row| sum(row).to_bits()).collect()
    }

    /// The bits of a result tensor.
    fn read_bits(output: &CubeTensor) -> Vec<u32> {
        let bytes = output.client.read_one(output.handle.clone()).unwrap();
        let sums: &[f32] = bytemuck::cast_slice(&bytes);
        sums.iter().map(|sum| sum.to_bits()).collect()
    }

    fn launch([input, output]: &[CubeTensor; 2], staging: Staging, arrivals: u32) {
        staged_rows::launch(
            &input.client,
            CubeCount::Static((output.meta.num_elements() / TILE) as u32, 1, 1),
            CubeDim::new_1d(TILE as u32),
            input.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            staging,
            arrivals,
        );
    }

    #[test]
    fn a_staged_tile_equals_plain_loads_bit_for_bit() {
        let count = 3;
        let values = tiles(count);
        let expected = row_sums(&values);
        for (spec, probe) in devices() {
            for staging in [
                Staging::Plain,
                Staging::PerUnit,
                Staging::Cooperative,
                Staging::CooperativeParts,
            ] {
                let tensors = operands(&probe, &values, count);
                launch(&tensors, staging, TILE as u32);
                let got = read_bits(&tensors[1]);
                assert_eq!(got, expected, "{spec} {staging:?}");
            }
        }
    }

    /// A Metal barrier needs every unit, so a smaller arrival count has to fail, not hang.
    #[test]
    fn metal_refuses_a_barrier_that_not_every_unit_reaches() {
        for (spec, probe) in devices() {
            if staged_copy(&probe.client) != StagedCopy::InOrder {
                continue;
            }
            let tensors = operands(&probe, &tiles(1), 1);
            launch(&tensors, Staging::PerUnit, 1);
            let read = probe.client.read_one(tensors[1].handle.clone());
            let error = read.map(|_| ()).unwrap_err();
            let error = format!("{error:?}");
            assert!(error.contains("arrival count"), "{spec}: {error}");
        }
    }

    /// Device time of the three stagings, interleaved, with the plain one twice (A/A control).
    #[test]
    #[ignore = "a measurement: run alone, under the GPU lock"]
    fn staged_copy_timing() {
        let (count, rounds) = (8192, 41);
        let values = tiles(count);
        let cases = [
            ("plain", Staging::Plain),
            ("plain again", Staging::Plain),
            ("per unit", Staging::PerUnit),
            ("cooperative", Staging::Cooperative),
        ];
        for (spec, probe) in devices() {
            let tensors = cases.map(|_| operands(&probe, &values, count));
            let mut times = vec![Vec::new(); cases.len()];
            for round in 0..rounds + 4 {
                for shift in 0..cases.len() {
                    let case = (round + shift) % cases.len();
                    let run = || launch(&tensors[case], cases[case].1, TILE as u32);
                    let (_, duration) = probe.client.profile(run, "staged_rows").unwrap();
                    let ticks = cubecl::future::block_on(duration.resolve()).unwrap();
                    if round >= 4 {
                        times[case].push(ticks.duration().as_secs_f64() * 1e6);
                    }
                }
            }
            let expected = row_sums(&values);
            for (((name, _), times), tensors) in cases.iter().zip(&mut times).zip(&tensors) {
                assert_eq!(read_bits(&tensors[1]), expected, "{spec} {name}");
                times.sort_by(f64::total_cmp);
                let at = |part: usize| times[times.len() * part / 4];
                eprintln!(
                    "{spec} {name}: median {:.1} us, quartiles {:.1} .. {:.1}",
                    at(2),
                    at(1),
                    at(3)
                );
            }
        }
    }
}
