// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The plane size a device reports against the one its kernels run at. A Vulkan device opened
//! with the `KONYOK_VK_WAVE` pin asks the vendored `cubecl-wgpu` for that size on every compute
//! pipeline (`VK_EXT_subgroup_size_control`, `vendor/cubecl-wgpu/HH-PATCH.md`) and then reports it
//! as its one plane size; a device that cannot require it keeps reporting its range, so the
//! fixed-width kernels stay off there. Where one size is reported it must be the size the kernels
//! run at, one full plane per cube row: the fixed-32-lane kernels gated by [`super::plane32`]
//! (`qgemv_plane`, `qgemv_rows`, `qgemv_pairs`, `qgemm_f32_sg`) rely on it.

use cubecl::prelude::*;
use konyok_backend::cubecl;

/// Writes, for each unit, its plane's size, the units active in it and whether they share a row.
#[cube(launch)]
fn plane_shapes(output: &mut [u32]) {
    let at = ABSOLUTE_POS * 3;
    output[at] = PLANE_DIM;
    output[at + 1] = plane_sum(1u32);
    output[at + 2] = u32::cast_from(plane_min(UNIT_POS_Y) == plane_max(UNIT_POS_Y));
}

#[cfg(test)]
mod tests {
    use super::super::{PLANE_ROWS_PER_CUBE, plane32};
    use super::*;
    use burn::tensor::{Device, Int, Tensor};
    use burn_cubecl::tensor::CubeTensor;
    use konyok_backend::{BackendRegistry, DeviceSpec, burn_cubecl};

    /// `len` zeros on `dev`, 32 bits each.
    fn int_tensor(len: usize, dev: &Device) -> CubeTensor {
        Tensor::<1, Int>::zeros([len], dev)
            .try_into_primitive::<burn_cubecl::CubeBackend>()
            .unwrap()
    }

    /// The one plane size `client` reports, after a launch of [`plane_shapes`] showed that its
    /// kernels run at it; `None` where it reports a range, has no plane ops or cannot hold
    /// [`PLANE_ROWS_PER_CUBE`] planes in a cube.
    fn checked_plane_size(client: &cubecl::client::Client, dev: &Device) -> Option<u32> {
        let hardware = &client.properties().hardware;
        let plane_size = hardware.plane_size_max;
        let has_ops = client
            .features()
            .plane
            .contains(cubecl::features::Plane::Ops);
        let fits = hardware.max_units_per_cube >= PLANE_ROWS_PER_CUBE * plane_size
            && hardware.max_cube_dim.1 >= PLANE_ROWS_PER_CUBE;
        if !has_ops || hardware.plane_size_min != plane_size || !fits {
            return None;
        }
        let units = (PLANE_ROWS_PER_CUBE * plane_size) as usize;
        let output = int_tensor(units * 3, dev);
        plane_shapes::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_2d(plane_size, PLANE_ROWS_PER_CUBE),
            output.clone().into_buffer_arg(),
        );
        let bytes = client.read_one(output.handle).unwrap();
        let actual: &[u32] = bytemuck::cast_slice(&bytes);
        assert_eq!(actual, [plane_size, plane_size, 1].repeat(units));
        Some(plane_size)
    }

    /// The first device of every GPU runtime in this build runs its kernels at the one plane size
    /// it reports, and the fixed-32-lane gate opens exactly where that size is 32. A runtime that
    /// this build lacks is skipped; one that is there but opens no device fails, so a pass always
    /// means that the kernel ran.
    #[test]
    fn a_device_runs_the_plane_size_it_reports() {
        for spec in ["vulkan:0", "metal:0"] {
            let selector: DeviceSpec = spec.parse().unwrap();
            if BackendRegistry::require(&selector.backend).is_err() {
                eprintln!("{spec}: skipped, this build has no such runtime");
                continue;
            }
            let dev = konyok_backend::open(&selector)
                .unwrap_or_else(|error| panic!("{spec}: no device opened: {error}"));
            let client = int_tensor(1, &dev).client;
            let checked = checked_plane_size(&client, &dev);
            assert_eq!(plane32(&client), checked == Some(32), "{spec}");
            let hardware = &client.properties().hardware;
            let range = [hardware.plane_size_min, hardware.plane_size_max];
            eprintln!("{spec}: reported planes {range:?}, checked {checked:?}");
        }
    }
}
