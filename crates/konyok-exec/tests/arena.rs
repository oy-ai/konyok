// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C2: accept test of M4-E02 (`konyok_exec::cube::Arena`, cube-cpu).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    use konyok_backend::devcaps::DevCaps;
    use konyok_core::DType;
    use konyok_exec::cube::Arena;
    use konyok_kernel::launch::LaunchCx;

    #[test]
    fn slots_and_views() {
        common::region::on_cube(check_slots_and_views);
    }

    fn check_slots_and_views() {
        let (device, _) = common::dev();
        let client = match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(d) => d.client(),
            _ => panic!("KONYOK_EXEC_DEVICE must be a CubeCL device (cpu)"),
        };
        let caps = DevCaps::default();
        let cx = LaunchCx { client: &client, device: &device, caps: &caps };
        let slots = [64u64, 256, 16];
        assert_eq!(Arena::bytes_of(&slots), 336);
        assert_eq!(Arena::bytes_of(&[]), 0);
        let a = Arena::new(&cx, &slots).unwrap();
        let v = a.view(1, &[4, 16], DType::F32).unwrap();
        assert_eq!(v.meta.shape.to_vec(), vec![4, 16]);
        a.view(0, &[8], DType::F32).unwrap();
        a.view(0, &[32], DType::F16).unwrap();
        a.view(2, &[4], DType::F32).unwrap();
        assert!(a.view(0, &[17], DType::F32).is_err());
        assert!(a.view(2, &[2, 3], DType::F32).is_err());
        assert!(a.view(3, &[1], DType::F32).is_err());
        let (x, y) = (a.view(1, &[64], DType::F32).unwrap(), a.view(1, &[8], DType::F32).unwrap());
        assert_eq!(x.handle.memory.descriptor().id.value, y.handle.memory.descriptor().id.value);
        let z = a.view(0, &[16], DType::F32).unwrap();
        assert_ne!(x.handle.memory.descriptor().id.value, z.handle.memory.descriptor().id.value);
    }
}
