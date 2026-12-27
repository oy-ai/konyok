// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C2: accept test of M4-E01 (`konyok_backend::devcaps`). The caps fixtures of M4-J0
//! (`fixtures/caps/<device>.json`) round-trip; the predicates equal a table; `dev_caps` on the
//! CubeCL CPU runtime describes a host.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_backend::DeviceKind;
use konyok_backend::devcaps::DevCaps;
use std::path::PathBuf;

fn caps(runtime: &str, plane: [u32; 2], ops: bool, units: u32, dim: [u32; 3]) -> DevCaps {
    DevCaps {
        kind: DeviceKind::Cpu,
        runtime: runtime.into(),
        plane,
        plane_ops: ops,
        max_units: units,
        max_cube_dim: dim,
        ..DevCaps::default()
    }
}

#[test]
fn predicates_equal_the_table() {
    let table = [
        (
            caps("cuda", [32, 32], true, 1024, [1024, 1024, 64]),
            true,
            true,
            1024,
        ),
        (
            caps("wgpu<spirv>", [64, 64], true, 1024, [1024, 1024, 1024]),
            false,
            true,
            1024,
        ),
        (
            caps("wgpu<spirv>", [32, 64], true, 1024, [1024, 1024, 1024]),
            false,
            true,
            1024,
        ),
        (
            caps("wgpu<spirv>", [16, 64], true, 1024, [1024, 1024, 1024]),
            false,
            false,
            1024,
        ),
        (
            caps("wgpu<msl>", [64, 64], true, 1024, [1024, 1024, 1024]),
            false,
            false,
            1024,
        ),
        (
            caps("cuda", [32, 32], false, 1024, [1024, 1024, 64]),
            false,
            false,
            1024,
        ),
        (
            caps("cuda", [32, 32], true, 64, [64, 64, 64]),
            false,
            false,
            64,
        ),
        (
            caps("cuda", [32, 32], true, 1024, [1024, 2, 64]),
            false,
            false,
            1024,
        ),
        (
            caps("cpu", [1, 1], false, 20, [20, 20, 20]),
            false,
            false,
            1,
        ),
        (caps("cpu", [1, 1], false, 0, [0, 0, 0]), false, false, 1),
        (
            caps("cuda", [32, 32], true, 1024, [512, 1024, 64]),
            true,
            true,
            512,
        ),
    ];
    for (i, (c, p32, s32, u)) in table.iter().enumerate() {
        assert_eq!(c.plane32(), *p32, "row {i}: plane32 of {c:?}");
        assert_eq!(c.seg32(), *s32, "row {i}: seg32 of {c:?}");
        assert_eq!(c.units(), *u, "row {i}: units of {c:?}");
    }
}

#[test]
fn caps_fixtures_round_trip() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/caps");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    files.retain(|p| p.extension().is_some_and(|x| x == "json"));
    files.sort();
    assert!(
        files.len() >= 3,
        "fixtures/caps: want the three devices of M4-J0 (metal:0, vulkan:0, cuda:0), found {files:?}"
    );
    for f in files {
        let text = std::fs::read_to_string(&f).unwrap();
        let c: DevCaps = serde_json::from_str(&text).unwrap();
        let back: DevCaps = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!(c, back, "{}", f.display());
        assert!(!c.runtime.is_empty(), "{}: runtime", f.display());
        assert!(
            c.plane[0] >= 1 && c.plane[0] <= c.plane[1],
            "{}: plane",
            f.display()
        );
    }
}

konyok_backend::with_cube! {
    #[test]
    fn dev_caps_on_the_cpu_runtime() {
        let spec = "cpu".parse().unwrap();
        let Ok((device, bc)) = konyok_backend::open_with_caps(&spec) else {
            return;
        };
        let Some(client) = client_of(&device) else {
            return;
        };
        let c = konyok_backend::devcaps::dev_caps(&client, &bc);
        assert_eq!(c.kind, DeviceKind::Cpu);
        assert!(!c.runtime.is_empty());
        assert!(c.plane[0] >= 1 && c.plane[0] <= c.plane[1]);
        assert!(c.max_units >= 1);
        assert!(c.max_cube_dim.iter().all(|&d| d >= 1));
        assert!(!c.plane32() && !c.seg32());
        assert_eq!(c.units(), 1);
        assert!(!c.msl);
    }

    fn client_of(device: &konyok_backend::Device) -> Option<konyok_backend::cubecl::client::Client> {
        match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(dev) => Some(dev.client()),
            _ => None,
        }
    }
}
