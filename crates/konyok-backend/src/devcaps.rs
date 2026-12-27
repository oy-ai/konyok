// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O, konyok M4-C1): what a launch decision reads from a device. One file per device
//! under `fixtures/caps/<device>.json` (M4-J0). The bodies are M4-E01 (← `konyok-quant/src/cube/mod.rs`
//! `plane`/`seg` checks, `tensor_ops.rs` and `universal.rs` device probes; the plan names them by
//! symbol, their lines drifted).
//!

use crate::DeviceKind;
use serde::{Deserialize, Serialize};

/// The device facts the launchers' `describe` and the Cube rules' guards read.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevCaps {
    pub kind: DeviceKind,
    /// `client.name()` of the runtime.
    pub runtime: String,
    /// Plane (subgroup) size: min, max.
    pub plane: [u32; 2],
    /// Plane operations (shuffle, sum) are available.
    pub plane_ops: bool,
    /// Units per cube (`hardware.max_units_per_cube`).
    pub max_units: u32,
    pub max_cube_dim: [u32; 3],
    pub f16: bool,
    pub f64: bool,
    pub dp4a: bool,
    /// Half x half -> f32 matrix shapes (m, n, k).
    pub cmma: Vec<[u32; 3]>,
    pub mma_i8: bool,
    /// Metal tensor ops (Metal 4).
    pub tensor_ops: bool,
    /// Hand MSL can be launched (wgpu on Metal with the native encoder of `konyok-wgpu-ext`).
    pub msl: bool,
    pub unified_memory: bool,
}

impl DevCaps {
    /// M4-E01 (← `konyok-quant` `cube/mod.rs::plane32`): plane ops, planes exactly 32 lanes, a cube
    /// holds 4 rows of 32 units (`max_units >= 128`, `max_cube_dim[1] >= 4`).
    pub fn plane32(&self) -> bool {
        self.plane_ops
            && self.plane == [32, 32]
            && self.max_units >= 128
            && self.max_cube_dim[1] >= 4
    }

    /// M4-E01 (← `cube/mod.rs::seg32`): [`plane32`](DevCaps::plane32), or on `wgpu<spirv>` planes
    /// whose min and max widths are multiples of 32 (and >= 32) with the same cube limits.
    /// `KONYOK_QGEMV_SEG32=0`: `plane32` only.
    pub fn seg32(&self) -> bool {
        if std::env::var("KONYOK_QGEMV_SEG32").is_ok_and(|v| v == "0") {
            return self.plane32();
        }
        self.plane32()
            || (self.runtime == "wgpu<spirv>"
                && self.plane_ops
                && self.plane[0] >= 32
                && self.plane[0].is_multiple_of(32)
                && self.plane[1].is_multiple_of(32)
                && self.max_units >= 128
                && self.max_cube_dim[1] >= 4)
    }

    /// [`cube_units`] of this device.
    pub fn units(&self) -> u32 {
        cube_units(&self.runtime, self.max_units, self.max_cube_dim[0])
    }
}

/// The units a kernel that loops over its own virtual threads launches per cube on `runtime`
/// (`client.name()`) with these limits. A GPU takes `min(max_units, max_width)`, at least 1. The
/// CubeCL CPU runtime takes ONE: its limit is the core count, and it runs the units of a cube as
/// threads that meet at spin barriers, so the cubes are the parallelism there. The runtime decides,
/// never the size of the limit, which on a CPU may be as large as on a GPU.
pub fn cube_units(runtime: &str, max_units: u32, max_width: u32) -> u32 {
    if runtime == "cpu" {
        1
    } else {
        max_units.min(max_width).max(1)
    }
}

/// The wave the knob text pins: `auto` and anything else keep the driver's own width (`None`);
/// `32` and `64` pin the plane to that width.
pub fn wave_pin(text: &str) -> Option<u32> {
    match text {
        "32" => Some(32),
        "64" => Some(64),
        _ => None,
    }
}

/// The plane size the Vulkan runtime is asked for: the knob's pin, none under the exact preset (so
/// exact mode stays bit-identical to an unpinned run) or with `auto`.
pub fn plane_request(wave: &str, exact: bool) -> Option<u32> {
    wave_pin(wave).filter(|_| !exact)
}

crate::with_cube! {
    /// [`cube_units`] of `client`'s device.
    pub fn client_units(client: &crate::cubecl::client::Client) -> u32 {
        let limits = &client.properties().hardware;
        cube_units(client.name(), limits.max_units_per_cube, limits.max_cube_dim.0)
    }

    /// M4-E01: the caps of `client`'s device (`caps`: the plugin's static caps). The one place that
    /// reads `client.properties()` / `client.name()`; the probes mirror `konyok-quant`'s cube layer
    /// (`cube/mod.rs`, `tensor_ops.rs`, `universal.rs`), reimplemented here over the raw client.
    pub fn dev_caps(client: &crate::cubecl::client::Client, caps: &crate::BackendCaps) -> DevCaps {
        use crate::cubecl::features::Plane;
        use crate::cubecl::ir::features::MmaConfig;
        use crate::cubecl::ir::{ElemType, FloatKind, IntKind};

        let p = client.properties();
        let hw = &p.hardware;
        let (h16, f32t) = (ElemType::Float(FloatKind::F16), ElemType::Float(FloatKind::F32));
        let msl = client.name() == "wgpu<msl>";
        let tops = MmaConfig { a_type: h16, b_type: h16, cd_type: f32t, m: 32, n: 32, k: 16 };
        let tensor_ops = msl && client.features().matmul.cmma.contains(&tops);
        let cmma: Vec<[u32; 3]> = client
            .features()
            .matmul
            .cmma
            .iter()
            .filter(|c| c.a_type == h16 && c.b_type == h16 && c.cd_type == f32t)
            .map(|c| [c.m, c.n, c.k])
            .filter(|s| {
                s[0] % 8 == 0 && s[1] % 8 == 0 && s[0] <= 64 && s[1] <= 64 && [8, 16, 32].contains(&s[2])
            })
            .collect();
        let i8 = MmaConfig {
            a_type: ElemType::Int(IntKind::I8),
            b_type: ElemType::Int(IntKind::I8),
            cd_type: ElemType::Int(IntKind::I32),
            m: 16,
            n: 8,
            k: 32,
        };
        let mma_i8 = client.features().matmul.mma.contains(&i8);

        DevCaps {
            kind: caps.kind,
            runtime: client.name().to_string(),
            plane: [hw.plane_size_min, hw.plane_size_max],
            plane_ops: p.features.plane.contains(Plane::Ops),
            max_units: hw.max_units_per_cube,
            max_cube_dim: [hw.max_cube_dim.0, hw.max_cube_dim.1, hw.max_cube_dim.2],
            f16: caps.f16,
            f64: p.supports_type(ElemType::Float(FloatKind::F64)),
            dp4a: client.name() == "cuda",
            cmma,
            mma_i8,
            tensor_ops,
            msl,
            unified_memory: caps.unified_memory,
        }
    }
}

/// How a device runs the staging copies of CubeCL's `Barrier` (`memcpy_async`,
/// `memcpy_async_cooperative`, then `arrive_and_wait`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagedCopy {
    /// The copy runs beside the kernel: filling one buffer while reading another can pay.
    Overlapped,
    /// The copy is done when the call returns (Metal, `vendor/cubecl-cpp/METAL4.md`, "Staged
    /// copies"): the same kernel source runs, a second buffer only costs shared memory.
    InOrder,
    /// The kernel does not compile: stage with plain loads and `sync_cube`.
    Unsupported,
}

crate::with_cube! {
    /// How `client`'s device runs [`StagedCopy`] kernels.
    pub fn staged_copy(client: &crate::cubecl::client::Client) -> StagedCopy {
        use crate::cubecl::ir::OpaqueType;

        if client.properties().supports_type(OpaqueType::Barrier) {
            StagedCopy::Overlapped
        } else if client.name() == "wgpu<msl>" {
            StagedCopy::InOrder
        } else {
            StagedCopy::Unsupported
        }
    }
}

/// M4-J0 (12-12): the caps of a burn `device` (`None` off CubeCL, or without a CubeCL runtime in
/// this build). `konyok dump` writes them as `caps.json` under `KONYOK_LAUNCH_TRACE`.
pub fn of_device(device: &crate::Device, caps: &crate::BackendCaps) -> Option<DevCaps> {
    let _ = (device, caps);
    #[cfg(any(
        feature = "cube-cpu",
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "rocm"
    ))]
    if let burn::backend::DispatchDevice::Cube(d) = device.as_dispatch() {
        return Some(dev_caps(&d.client(), caps));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{DevCaps, DeviceKind, cube_units, plane_request, wave_pin};

    fn probed(kind: DeviceKind, runtime: &str, plane: [u32; 2]) -> DevCaps {
        DevCaps {
            kind,
            runtime: runtime.to_string(),
            plane,
            plane_ops: true,
            max_units: 128,
            max_cube_dim: [1024, 8, 64],
            ..DevCaps::default()
        }
    }

    #[test]
    fn a_cpu_cube_runs_one_unit_whatever_the_core_count() {
        for cores in [1, 8, 20, 31, 32, 36, 128, 1024] {
            let mut caps = probed(DeviceKind::Cpu, "cpu", [1, 1]);
            caps.max_units = cores;
            caps.max_cube_dim = [cores; 3];
            assert_eq!(caps.units(), 1, "{cores} cores");
            assert_eq!(cube_units("cpu", cores, cores), 1, "{cores} cores");
        }
    }

    #[test]
    fn a_gpu_cube_runs_the_units_the_device_allows() {
        for (kind, runtime) in [
            (DeviceKind::Cuda, "cuda"),
            (DeviceKind::Metal, "wgpu<msl>"),
            (DeviceKind::Vulkan, "wgpu<spirv>"),
        ] {
            for (max_units, width, want) in [(1024, 1024, 1024), (1024, 512, 512), (128, 1024, 128)]
            {
                let mut caps = probed(kind, runtime, [32, 32]);
                caps.max_units = max_units;
                caps.max_cube_dim[0] = width;
                assert_eq!(caps.units(), want, "{runtime} {max_units} {width}");
            }
        }
    }

    #[test]
    fn wave_pin_reads_the_knob_text() {
        assert_eq!(wave_pin("auto"), None);
        assert_eq!(wave_pin("32"), Some(32));
        assert_eq!(wave_pin("64"), Some(64));
        assert_eq!(wave_pin("garbage"), None);
        assert_eq!(wave_pin(""), None);
    }

    #[test]
    fn a_pin_requests_its_plane_size() {
        assert_eq!(plane_request("32", false), Some(32));
        assert_eq!(plane_request("64", false), Some(64));
        assert_eq!(plane_request("auto", false), None);
    }

    #[test]
    fn exact_preset_keeps_the_pin_off() {
        assert_eq!(plane_request("32", true), None);
        assert_eq!(plane_request("64", true), None);
    }
}
