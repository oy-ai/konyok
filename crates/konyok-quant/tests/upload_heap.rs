// SPDX-License-Identifier: Apache-2.0

//! What a model load leaves behind on the host: after many weight uploads the process holds
//! at most one tensor's bytes beyond the device memory. One test per binary: the footprint is the
//! whole process's.
//!
//! Run: `cargo test -p konyok-quant --features konyok-backend/metal --test upload_heap`

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    use burn::tensor::Device;
    use konyok_quant::cube::upload_weight_words;

    const MIB: usize = 1 << 20;

    fn devices() -> Vec<Device> {
        ["metal", "cpu"]
            .iter()
            .filter_map(|name| konyok_backend::open(&name.parse().ok()?).ok())
            .collect()
    }

    /// The bytes the process holds that the device's allocator does not account for: the least of two
    /// seconds, because Metal returns the pages of a freed buffer about a second late.
    fn beyond_device(device: &Device) -> Option<u64> {
        device.sync().unwrap();
        let reserved = device.memory_pool_usage()?.bytes_reserved;
        let mut least = u64::MAX;
        for _ in 0..20 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            least = least.min(konyok_backend::phys_footprint()?.0);
        }
        Some(least.saturating_sub(reserved))
    }

    #[test]
    fn a_load_keeps_at_most_one_tensor_on_the_host() {
        for device in devices() {
            for len in [0usize, 1, 4, 7, 4096] {
                let host: Vec<u8> = (0..len).map(|at| (at % 251) as u8 + 1).collect();
                let mut want = host.clone();
                want.resize(len.next_multiple_of(4) + 8, 0);
                let got = upload_weight_words(&host, &device).into_data();
                assert_eq!(&got.bytes()[..], &want[..], "{len} bytes");
            }

            let sizes: Vec<usize> = [9, 9, 11].repeat(12).into_iter().chain([9, 9, 13].repeat(2)).collect();
            let bound = 13 * MIB;
            let host = vec![7u8; bound];
            let first = upload_weight_words(&host, &device);
            let Some(before) = beyond_device(&device) else {
                return;
            };
            let weights: Vec<_> = sizes
                .iter()
                .map(|size| upload_weight_words(&host[..size * MIB], &device))
                .collect();
            let after = beyond_device(&device).unwrap();
            assert!(
                after.saturating_sub(before) <= bound as u64,
                "{} MiB kept after {} uploads, the largest {} MiB",
                after.saturating_sub(before) / MIB as u64,
                weights.len(),
                bound / MIB
            );
            drop((first, weights));
        }
    }
}
