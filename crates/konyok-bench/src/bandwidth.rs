// SPDX-License-Identifier: Apache-2.0

//! The device's read roofline as a `#[konyok_kernel]` probe: [`stream_read`] streams a buffer
//! of gibibytes once per call, so the bench group `roofline/read` reports DRAM read bandwidth in
//! its GB/s column.

use burn::tensor::Shape;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::cubecl::{self, prelude::*};
use konyok_kernel::{
    Case, Config, Device, Error, Problem, Reference, Result, Rng, Work, konyok_kernel,
};

type F4 = Vector<f32, Const<4>>;

/// The most units of one launch; each sums every `units`-th 128-bit vector of the buffer.
const MAX_UNITS: usize = 1 << 20;

/// Units per cube of the production launch.
const THREADS: usize = 256;

/// Streaming read: unit `u` of `units` adds the four lanes of vectors `u`, `u + units`, .. of
/// `src` (`vectors` long) into `partial[u]`, the only write (one float per unit).
#[konyok_kernel(
    problem = StreamReadProblem,
    reference = stream_read_reference,
    tol = order(1.0),
    formats = [f32],
    shapes = [(1, 4, 1), (3, 1000, 1), (64, 4096, 1)],
    knobs(threads = [64, 256, 1024]),
    bench = "roofline/read",
    bench_shapes = [("dram.1g", 262144, 1024, 1), ("dram.4g", 1048576, 1024, 1)],
)]
#[cube(launch)]
pub fn stream_read(src: &Tensor<F4>, partial: &mut Tensor<f32>, vectors: u32, units: u32) {
    let u = ABSOLUTE_POS;
    if u < units as usize {
        let mut s = 0.0f32;
        let mut j = u;
        while j < vectors as usize {
            let v = src[j];
            s += v.extract(0usize) + v.extract(1usize) + v.extract(2usize) + v.extract(3usize);
            j += units as usize;
        }
        partial[u] = s;
    }
}

/// Element `i` of the probe buffer: a multiple of 2⁻⁸ in [-0.5, 0.5), so every partial sum is
/// exact in f32 and the reference needs no host copy of the buffer.
fn value(i: usize) -> f32 {
    ((i as u32).wrapping_mul(0x9E37_79B1) >> 24) as f32 / 256.0 - 0.5
}

/// `#[konyok_kernel]` harness of [`stream_read`]: `case.rows × case.cols` floats (a multiple of
/// 4) of [`value`]; production = [`THREADS`] units per cube, a configuration sets `threads`.
/// [`Work`] is the buffer's bytes, so the bench's GB/s column is the read roofline.
#[derive(Debug)]
pub struct StreamReadProblem {
    vectors: usize,
    units: usize,
    src: CubeTensor,
}

impl Problem for StreamReadProblem {
    fn new(dev: &Device, case: &Case, _rng: &mut Rng) -> Result<Self> {
        let n = case.rows * case.cols;
        if !n.is_multiple_of(4) || n / 4 > u32::MAX as usize {
            return Err(Error::InvalidInput(format!(
                "roofline: {n} floats, need a multiple of 4 below 2^34"
            )));
        }
        let src =
            konyok_kernel::upload_f32(dev, (0..n).map(value).collect(), case.rows, case.cols)?;
        let vectors = n / 4;
        Ok(StreamReadProblem {
            vectors,
            units: vectors.min(MAX_UNITS),
            src,
        })
    }

    fn launch(&self, setting: Option<&Config>, _i: u64) -> Result<CubeTensor> {
        let threads = match setting {
            Some(c) => c
                .get(STREAM_READ_KNOBS, "threads")
                .ok_or_else(|| Error::InvalidInput(c.label.clone()))?,
            None => THREADS,
        };
        let client = &self.src.client;
        let hardware = &client.properties().hardware;
        let threads = threads
            .min(hardware.max_units_per_cube.min(hardware.max_cube_dim.0) as usize)
            .max(1);
        let partial = konyok_backend::kernel_output(
            client.clone(),
            self.src.device.clone(),
            Shape::new([self.units]),
            self.src.dtype,
        );
        stream_read::launch(
            client,
            CubeCount::Static(self.units.div_ceil(threads) as u32, 1, 1),
            CubeDim::new_1d(threads as u32),
            self.src.clone().into_tensor_arg(),
            partial.clone().into_tensor_arg(),
            self.vectors as u32,
            self.units as u32,
        );
        Ok(partial)
    }

    fn work(&self) -> Work {
        Work {
            bytes: (16 * self.vectors) as f64,
            flops: 0.0,
        }
    }
}

/// Each unit's sum of its vectors' lanes in f64.
pub fn stream_read_reference(p: &StreamReadProblem) -> Reference {
    let mut r = Reference::default();
    for u in 0..p.units {
        let (mut s, mut m) = (0f64, 0f64);
        for j in (u..p.vectors).step_by(p.units) {
            for i in 4 * j..4 * j + 4 {
                let v = f64::from(value(i));
                s += v;
                m += v.abs();
            }
        }
        r.exact.push(s);
        r.mag.push(m.max(1e-30));
    }
    r
}
