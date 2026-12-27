// SPDX-License-Identifier: Apache-2.0

//! Arbitrary bytes as a safetensors file: parse the header through `SafetensorsSource::from_images`,
//! then read every tensor and check the invariants the engine relies on: every dimension >= 1, the
//! element count fits a usize and the slice is at least that many bytes.
#![no_main]

use konyok_core::SharedBytes;
use konyok_loader::safetensors::SafetensorsSource;
use konyok_loader::source::WeightSource;
use libfuzzer_sys::fuzz_target;
use std::collections::BTreeMap;
use std::path::Path;

fuzz_target!(|data: &[u8]| {
    let images = vec![("fuzz.safetensors".to_string(), SharedBytes::from_vec(data.to_vec()))];
    let Ok(source) =
        SafetensorsSource::from_images(Path::new("fuzz.safetensors"), images, BTreeMap::new())
    else {
        return;
    };
    for name in source.tensor_names() {
        let Ok(tensor) = source.tensor(&name) else {
            continue;
        };
        assert!(tensor.shape.iter().all(|dimension| *dimension >= 1), "{name}");
        let elements = tensor
            .shape
            .iter()
            .try_fold(1usize, |total, dimension| total.checked_mul(*dimension))
            .expect("element count overflows");
        assert!(elements <= tensor.bytes.as_slice().len(), "{name}");
    }
});