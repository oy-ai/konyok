// SPDX-License-Identifier: Apache-2.0

//! The one allocation every `#[cube]` kernel output of this workspace goes through.
//!
//! CubeCL's "optimized" allocations (`empty_device*`, `Client::empty_tensor`, `create_tensor`,
//! `into_contiguous_aligned`) are row-PITCHED on CUDA and ROCm (`PitchedMemoryLayoutPolicy`): the
//! last dimension is padded to a multiple of `next_power_of_two(row bytes)` clamped to
//! `[16, 512]` bytes, and the strides say so. Our kernels index their outputs linearly
//! (`out[t·rows + r]`), so on a pitched buffer every row after the first lands in the padding and
//! the stride-honouring read-back returns garbage — the 11-05 CUDA failures (qmatmul_cube wrong
//! for every token after the first, `short_conv_cube` rel 5, the tiny-qwen35 smoke |dlogit| > 1).
//! The CPU, Metal and wgpu runtimes allocate contiguously whatever the strategy, so a kernel test on
//! cube-cpu cannot see it; the tests below apply CUDA's own policy to [`kernel_output_layout`] on
//! the host instead (and `konyok-testkit/tests/cube_layout.rs` keeps pitched calls out of the source).

use burn::tensor::{DType, Shape};
use burn_cubecl::CubeDevice;
use burn_cubecl::tensor::CubeTensor;
use cubecl::client::Client;
use cubecl::server::MemoryLayoutDescriptor;

/// The layout of every kernel output: CONTIGUOUS (no row padding on any runtime).
pub fn kernel_output_layout(shape: Shape, elem_size: usize) -> MemoryLayoutDescriptor {
    MemoryLayoutDescriptor::contiguous(shape, elem_size)
}

/// An uninitialised kernel output of `shape` and `dtype` on `device`, allocated with
/// [`kernel_output_layout`]; its strides are the contiguous ones the kernels index by.
pub fn kernel_output(client: Client, device: CubeDevice, shape: Shape, dtype: DType) -> CubeTensor {
    let layout = kernel_output_layout(shape.clone(), dtype.size());
    let mut layouts = client.empty_tensors(vec![layout]);
    let memory = layouts.swap_remove(0).memory;
    CubeTensor::new_contiguous(client, device, shape, memory, dtype)
}

/// [`kernel_output`] for several outputs in ONE reservation (`Client::empty_tensors`: one storage
/// buffer, each output a contiguous aligned region of it, its own handle). Every allocation is a
/// walk of CubeCL's memory pools on the launching thread; a GEMV launch with 2-4 outputs (decode:
/// gate + up, q + k + v, qkv + z + beta + alpha) makes one instead of one per output.
pub fn kernel_outputs(
    client: Client,
    device: CubeDevice,
    shapes: &[Shape],
    dtype: DType,
) -> Vec<CubeTensor> {
    let layouts = shapes
        .iter()
        .map(|s| kernel_output_layout(s.clone(), dtype.size()))
        .collect();
    client
        .empty_tensors(layouts)
        .into_iter()
        .zip(shapes)
        .map(|(l, s)| {
            CubeTensor::new_contiguous(client.clone(), device.clone(), s.clone(), l.memory, dtype)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::server::{MemoryLayoutDescriptor, MemoryLayoutPolicy};
    use cubecl_server::allocator::PitchedMemoryLayoutPolicy;

    /// cubecl-cuda's `mem_alignment` (the `cuMemAllocPitch` alignment, runtime.rs), which it hands
    /// to `PitchedMemoryLayoutPolicy::new`.
    const CUDA_MEM_ALIGNMENT: usize = 512;

    /// Shapes of the 11-05 failures ([tokens, rows] outputs of qmatmul_cube, short_conv's rows) and
    /// bonsai's real ones.
    const SHAPES: [[usize; 2]; 10] = [
        [2, 5],
        [2, 3],
        [3, 33],
        [8, 48],
        [40, 40],
        [5, 20],
        [17, 20],
        [3, 6144],
        [2, 248_320],
        [7, 1],
    ];

    fn strides_under_cuda(desc: MemoryLayoutDescriptor) -> Vec<usize> {
        let policy = PitchedMemoryLayoutPolicy::new(CUDA_MEM_ALIGNMENT);
        let service = cubecl_common::device::ServiceId::of::<()>(cubecl_common::device::DeviceId {
            type_id: 0,
            index_id: 0,
        });
        let stream = cubecl_environment::stream::StreamId::current();
        let (_, layouts) = policy.apply(service, stream, &[desc]);
        layouts[0].strides.iter().copied().collect()
    }

    #[test]
    fn kernel_output_layout_is_not_pitched_on_cuda() {
        for [t, r] in SHAPES {
            assert_eq!(
                strides_under_cuda(kernel_output_layout(Shape::new([t, r]), 4)),
                vec![r, 1],
                "[{t}, {r}] f32 kernel output is row-pitched under CUDA's allocator policy"
            );
        }
        assert_eq!(
            strides_under_cuda(kernel_output_layout(Shape::new([2, 3, 5]), 4)),
            vec![15, 5, 1]
        );
        assert_eq!(
            strides_under_cuda(kernel_output_layout(Shape::new([1, 2, 3, 5]), 4)),
            vec![30, 15, 5, 1]
        );
    }

    /// The witness: the same policy DOES pitch the "optimized" allocation the 11-05 code used
    /// (`empty_device_dtype` → `Client::empty_tensor` → `MemoryLayoutDescriptor::optimized`), so
    /// the test above fails if `kernel_output_layout` ever goes back to it, and fails loudly if a
    /// CubeCL upgrade changes the policy under us. Rows are padded: 20 bytes to 32,
    /// 132 to 256 and 800 to 1024 (clamped to the 512-byte alignment); a row of a multiple of 512
    /// bytes is not padded.
    #[test]
    fn cuda_policy_pitches_optimized_allocations() {
        let optimized = |[rows, cols]: [usize; 2]| {
            strides_under_cuda(MemoryLayoutDescriptor::optimized(
                Shape::new([rows, cols]),
                4,
            ))
        };
        assert_eq!(optimized([2, 5]), vec![8, 1]);
        assert_eq!(optimized([3, 33]), vec![64, 1]);
        assert_eq!(optimized([2, 200]), vec![256, 1]);
        assert_eq!(optimized([2, 5120]), vec![5120, 1]);
        let pitched = SHAPES
            .iter()
            .filter(|&&[rows, cols]| optimized([rows, cols]) != vec![cols, 1])
            .count();
        assert!(pitched >= 6, "only {pitched} of the failure shapes pitch");
    }
}

/// Largest group count a backend accepts in one grid dimension (wgpu/Metal/Vulkan: 65535).
pub const MAX_GROUPS_PER_DIM: usize = 65_535;

/// A grid of exactly `n` cubes split over x and y so neither exceeds [`MAX_GROUPS_PER_DIM`]:
/// `x·y == n`, so the linear `CUBE_POS` (= `y·CUBE_COUNT_X + x`) walks `0..n` with no spare cubes
/// and a kernel indexed by `CUBE_POS` needs no bounds guard. `None` when no such split exists (`n`
/// above 65535² or with a prime factor above 65535). `n == 0` gives one cube.
pub fn exact_grid_split(n: usize) -> Option<(u32, u32)> {
    if n <= MAX_GROUPS_PER_DIM {
        return Some((n.max(1) as u32, 1));
    }
    let lo = n.div_ceil(MAX_GROUPS_PER_DIM);
    (lo..=MAX_GROUPS_PER_DIM)
        .rev()
        .find(|&x| n.is_multiple_of(x))
        .map(|x| (x as u32, (n / x) as u32))
}

/// A grid of at least `n` cubes, each dimension ≤ [`MAX_GROUPS_PER_DIM`]: the exact split where
/// one exists ([`exact_grid_split`], no spare cubes), else `x·y(·z) ≥ n` with fewer than `y·z`
/// spare cubes (e.g. a prime `n` above 65535). `n == 0` gives one cube. A kernel launched on it
/// stops every cube with `CUBE_POS ≥ n` (its `cubes` argument), so it never reads or writes past
/// the `n` it was sized for.
pub fn padded_grid(n: usize) -> (u32, u32, u32) {
    if let Some((x, y)) = exact_grid_split(n) {
        return (x, y, 1);
    }
    let m = MAX_GROUPS_PER_DIM;
    let yz = n.div_ceil(m);
    let z = yz.div_ceil(m);
    let y = yz.div_ceil(z);
    let x = n.div_ceil(y * z);
    (x as u32, y as u32, z.min(m) as u32)
}

/// [`padded_grid`] as a [`cubecl::CubeCount`]: launch with `cubes = n` and guard
/// `CUBE_POS < cubes` in the kernel.
pub fn cube_count(n: usize) -> cubecl::CubeCount {
    let (x, y, z) = padded_grid(n);
    cubecl::CubeCount::Static(x, y, z)
}

#[cfg(test)]
mod grid_tests {
    use super::*;

    #[test]
    fn exact_split_covers_n_within_limits() {
        for n in [
            0,
            1,
            65_535,
            65_536,
            75_776,
            131_072 * 37 / 64,
            4096 * 128,
            65_535 * 65_535,
            2 * 65_537,
        ] {
            match exact_grid_split(n) {
                Some((x, y)) => {
                    assert_eq!(x as usize * y as usize, n.max(1), "n={n}");
                    assert!(
                        x as usize <= MAX_GROUPS_PER_DIM && y as usize <= MAX_GROUPS_PER_DIM,
                        "n={n}"
                    );
                }
                None => assert_eq!(n, 2 * 65_537, "n={n} should split"),
            }
        }
    }

    /// 65537 and 1000003 are prime: no exact split.
    #[test]
    fn padded_grid_covers_n_with_few_spares() {
        for n in [
            0usize,
            1,
            65_535,
            65_536,
            65_537,
            75_776,
            1_000_003,
            2 * 65_537,
            65_535 * 65_535 + 7,
        ] {
            let (x, y, z) = padded_grid(n);
            let (x, y, z) = (x as usize, y as usize, z as usize);
            let m = MAX_GROUPS_PER_DIM;
            assert!(x <= m && y <= m && z <= m, "n={n}: {x}x{y}x{z}");
            let total = x * y * z;
            assert!(total >= n.max(1), "n={n}: {total}");
            assert!(
                total - n.max(1) < y * z,
                "n={n}: {total} cubes, {} spare",
                total - n
            );
            if let Some((ex, ey)) = exact_grid_split(n) {
                assert_eq!((x, y, z), (ex as usize, ey as usize, 1), "n={n}");
            }
        }
    }
}
