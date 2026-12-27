// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C2: accept test of M4-E03 (`konyok_exec::cube::CubeLoader`, cube-cpu): each weight is
//! uploaded once in the form asked for, tables are shared, `W` ids resolve.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    use konyok_core::{DType, GgmlType};
    use konyok_exec::cube::CubeLoader;
    use konyok_ir::kernel::BufId;
    use std::sync::Arc;

    fn loader(arch: &'static str, q8: bool) -> (CubeLoader, Arc<dyn konyok_loader::source::WeightSource>) {
        let path = common::tiny(arch, q8);
        let (src, r) = common::resolved(arch, &path);
        let (device, bc) = common::dev();
        let client = match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(d) => d.client(),
            _ => panic!("KONYOK_EXEC_DEVICE must be a CubeCL device (cpu)"),
        };
        let caps = konyok_backend::devcaps::dev_caps(&client, &bc);
        let t = konyok_loader::transform::plan_all(src.as_ref()).unwrap();
        let ld = CubeLoader::new(&device, caps, src.clone(), Arc::new(r), t, common::region::tuner("none"), None).unwrap();
        (ld, src)
    }

    /// The bytes of the values of `t`. Its buffer may be longer: CUDA pads a row to its pitch.
    fn host(t: &konyok_backend::burn_cubecl::tensor::CubeTensor) -> Vec<u8> {
        let values = t.handle.clone().copy_descriptor(
            t.meta.shape().clone(),
            t.meta.strides().clone(),
            t.dtype.size(),
        );
        t.client.read_one_unchecked_tensor(values).to_vec()
    }

    /// The first weight of `ggml` type bound to slot `slot`.
    fn find(ld: &CubeLoader, slot: &str, ggml: GgmlType) -> (u32, String) {
        let (i, b) = ld
            .r
            .weights
            .iter()
            .enumerate()
            .find(|(_, b)| b.slot == slot && b.ty.as_ref().is_some_and(|t| t.ggml == ggml) && b.file.is_some())
            .unwrap_or_else(|| panic!("no {slot} weight of {ggml:?}"));
        (i as u32, b.file.clone().unwrap())
    }

    #[test]
    fn words_once() {
        common::region::on_cube(check_words_once);
    }

    fn check_words_once() {
        let (mut ld, src) = loader("qwen3", true);
        let (w, file) = find(&ld, "w", GgmlType::Q8_0);
        let a = ld.words(w).unwrap();
        let bytes = ld.bytes;
        assert!(bytes > 0);
        assert_eq!(ld.words(w).unwrap(), a, "one upload per weight");
        assert_eq!(ld.bytes, bytes);
        assert!(matches!(a, BufId::W(_)));
        let raw = src.tensor(&file).unwrap();
        let got = host(ld.get(a).unwrap());
        let mut want = raw.bytes.as_slice().to_vec();
        want.resize(raw.bytes.len().div_ceil(4) * 4 + 8, 0);
        assert_eq!(got, want, "packed words + 2 zero words");
    }

    #[test]
    fn dense_f32() {
        common::region::on_cube(check_dense_f32);
    }

    fn check_dense_f32() {
        let (mut ld, src) = loader("qwen3", false);
        let (w, file) = find(&ld, "w", GgmlType::F32);
        let a = ld.dense(w, DType::F32).unwrap();
        let raw = src.tensor(&file).unwrap();
        assert_eq!(host(ld.get(a).unwrap()), raw.bytes.as_slice().to_vec());
        let h = ld.dense(w, DType::F16).unwrap();
        assert_ne!(h, a, "another form is another buffer");
        assert_eq!(host(ld.get(h).unwrap()).len(), raw.bytes.len() / 2);
    }

    #[test]
    fn tables_shared() {
        common::region::on_cube(check_tables_shared);
    }

    fn check_tables_shared() {
        let (mut ld, _) = loader("qwen3", false);
        let s = ld.table("step").unwrap();
        assert_eq!(ld.table("step").unwrap(), s);
        assert_eq!(host(ld.get(s).unwrap()).len(), 4 * konyok_ops::step::WORDS);
        let n = ld.r.weights.len() as u32;
        assert!(matches!(s, BufId::W(i) if i >= n), "tables take ids after the weights");
        assert!(ld.table("no-such-table").is_err());
    }

    #[test]
    fn signs_none_without_transform() {
        common::region::on_cube(check_signs_none_without_transform);
    }

    fn check_signs_none_without_transform() {
        let (mut ld, _) = loader("qwen3", false);
        let (w, _) = find(&ld, "w", GgmlType::F32);
        assert_eq!(ld.signs(w).unwrap(), None);
    }

    #[test]
    fn bank_of_experts() {
        common::region::on_cube(check_bank_of_experts);
    }

    fn check_bank_of_experts() {
        let (mut ld, _) = loader("qwen35moe", true);
        let (w, _) = find(&ld, "bank", GgmlType::Q8_0);
        let b = ld.bank(w).unwrap();
        assert_eq!(ld.bank(w).unwrap(), b);
        assert!(!host(ld.get(b).unwrap()).is_empty());
    }
}
