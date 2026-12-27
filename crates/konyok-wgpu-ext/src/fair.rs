// SPDX-License-Identifier: Apache-2.0

//! GPU fairness of the native Metal encoder (`vendor/cubecl-wgpu/src/fair.rs`, docs/memory-guard.md
//! "GPU fairness"), configured from the `gpu` knobs: `KONYOK_GPU_POLITE=1` selects polite mode;
//! `KONYOK_GPU_INFLIGHT`, `KONYOK_GPU_CB_MS` (`0`: no time bound) and `KONYOK_GPU_GAP` override
//! single knobs. [`configure`] (the CLI's `--gpu-polite`, the test gate in konyok-backend) wins
//! over the environment when called before the first command buffer.

pub use cubecl_wgpu::fair::{GpuFairness, configure};

/// Register the `gpu` knobs as the fairness source of the runtime (first call wins).
pub fn install() {
    cubecl_wgpu::fair::set_source(from_env);
}

fn from_env() -> GpuFairness {
    let k = crate::knobs::gpu::get();
    let mut f = match k.polite {
        Some(true) => GpuFairness::POLITE,
        _ => GpuFairness::DEFAULT,
    };
    if let Some(n) = k.inflight {
        f.max_inflight = n.max(1);
    }
    if let Some(ms) = k.cb_ms {
        f.cb_ms = ms.max(0.0);
    }
    if let Some(g) = k.gap {
        f.gap = g.clamp(0.0, 4.0);
    }
    f
}
