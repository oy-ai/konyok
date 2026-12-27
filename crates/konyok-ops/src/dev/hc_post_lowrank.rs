// SPDX-License-Identifier: Apache-2.0

//! Launcher `ops.hc_post_lowrank`, the portable `#[cube]` stream update of Qwen4's
//! hyper-connections (`hc_post` with `kind: lowrank`; reference
//! `crates/konyok-bricks/src/bricks/hc_post.rs`). For x `[T, L, E]`, y `[T, E]` and the mix
//! `[T, L*E + L]` (`[gate | post]`): `out[t, s, c] = x[t, s, c] + post[t, s] * y[t, c]` with
//! `post[t, s] = mix[t, L*E + s]`. The Metal MSL path fuses this update into `q_hc_pre`; this
//! kernel is the one source the Cube executor takes on CUDA, Vulkan and the CubeCL CPU runtime.
//!
//! Launch: one cube per `(token, stream)` row (`konyok_backend::cube_count`), `DevCaps::units`
//! capped at 256 units striding over the row's `E` columns by `CUBE_DIM`. No plane operation and
//! no fixed lane count: a wave32, wave64 or one-unit CPU cube runs the same code. Each unit reads
//! `x[d]`, `y[c]` and the row's `post` and writes `out[d]` only, so `out` may alias `x`.
//!
//! Numerics: per element `x + y * post` in f32 (the reference's `o += c * p` order, no
//! accumulation across elements); the backend compiler may fuse it into one multiply-add.
//!
//! Args `a` (u32 each): [tokens, streams, width] (`T`, `L`, `E`).
//! Bufs: [x, y, mix, out]; `out` is written.

use konyok_backend::cubecl;
use konyok_kernel::launch::prelude::*;

/// The launcher id.
const ID: &str = "ops.hc_post_lowrank";
/// The kernel name `describe` reports (the `#[cube]` function).
const KERNEL: &str = "stream_update_kernel";
/// Most units per cube.
const MAX_UNITS: u32 = 256;

mod kernel {
    use super::cubecl;
    use cubecl::prelude::*;

    /// One cube per row `token * streams + stream` of `rows`: `out[row, col] = x[row, col] +
    /// y[token, col] * mix[token, streams * width + stream]` for every `col < width`.
    #[cube(launch)]
    pub fn stream_update_kernel(
        x: &Tensor<f32>,
        y: &Tensor<f32>,
        mix: &Tensor<f32>,
        out: &mut Tensor<f32>,
        streams: u32,
        width: u32,
        rows: u32,
    ) {
        if CUBE_POS >= rows as usize {
            terminate!();
        }
        let row = CUBE_POS;
        let count = streams as usize;
        let cols = width as usize;
        let token = row / count;
        let post = mix[token * (count * cols + count) + count * cols + row % count];
        let base = row * cols;
        let source = token * cols;
        let mut col = UNIT_POS as usize;
        while col < cols {
            out[base + col] = x[base + col] + y[source + col] * post;
            col += CUBE_DIM as usize;
        }
    }
}

/// The units of one cube on `caps`.
fn units(caps: &DevCaps) -> u32 {
    caps.units().min(MAX_UNITS)
}

/// `[tokens, streams, width]` as sizes, `None` for a zero dimension.
fn dims(a: &[u32]) -> Option<[u64; 3]> {
    let [tokens, streams, width] = a else {
        return None;
    };
    let dims = [u64::from(*tokens), u64::from(*streams), u64::from(*width)];
    dims.iter().all(|&d| d > 0).then_some(dims)
}

/// `ops.hc_post_lowrank`.
#[derive(Debug)]
pub(crate) struct StreamUpdate;

impl Plugin for StreamUpdate {
    fn id(&self) -> &'static str {
        ID
    }
}

impl Launcher for StreamUpdate {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [tokens, streams, width] = dims(a)?;
        let rows = usize::try_from(tokens * streams).ok()?;
        let grid = konyok_backend::padded_grid(rows);
        let streams_bytes = 4 * tokens * streams * width;
        Some(vec![Disp {
            name: KERNEL.into(),
            grid: [grid.0, grid.1, grid.2],
            sizes: vec![
                streams_bytes,
                4 * tokens * width,
                4 * tokens * (streams * width + streams),
                streams_bytes,
            ],
            info: vec![],
        }])
    }

    fn launch(&self, launch: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [tokens, streams, width] = dims(a).ok_or_else(|| {
            Error::InvalidInput(format!("{ID}: a = [tokens, streams, width], got {a:?}"))
        })?;
        let [x, y, mix, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "{ID}: bufs = [x, y, mix, out]"
            )));
        };
        let want = [
            tokens * streams * width,
            tokens * width,
            tokens * (streams * width + streams),
            tokens * streams * width,
        ];
        for (buf, need) in [x, y, mix, out].into_iter().zip(want) {
            if (buf.meta.shape().num_elements() as u64) < need {
                return Err(Error::InvalidInput(format!(
                    "{ID}: a buffer of {} elements, need {need} for {a:?}",
                    buf.meta.shape().num_elements()
                )));
            }
        }
        let rows = (tokens * streams) as usize;
        let _scope = konyok_backend::ltrace::scope(ID, a);
        kernel::stream_update_kernel::launch(
            &x.client.clone(),
            konyok_backend::cube_count(rows),
            cubecl::CubeDim::new_1d(units(launch.caps)),
            x.clone().into_tensor_arg(),
            y.clone().into_tensor_arg(),
            mix.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            streams as u32,
            width as u32,
            rows as u32,
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, StreamUpdate);
