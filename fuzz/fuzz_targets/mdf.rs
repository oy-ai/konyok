// SPDX-License-Identifier: Apache-2.0

//! M1-43 (H). Arbitrary bytes as MDF text: `konyok_mdf::yaml::parse`, then (when it parses)
//! `konyok_mdf::resolve::resolve` against a fixed header (a 2-layer toy: metadata + `TensorIndex`
//! built in code, no file), with `Limits::DEFAULT`. Invariants: no panic, and every `Err` is a
//! value (the target returns). Accept: `cargo +nightly fuzz build mdf`; the exit gate runs it for
//! 30 minutes with 0 crashes.
#![no_main]

use konyok_core::GgmlType;
use konyok_loader::{MetaValue, Metadata};
use konyok_mdf::Limits;
use konyok_mdf::resolved::{Sources, TensorIndex, TensorInfo, TensorTy};
use libfuzzer_sys::fuzz_target;
use std::collections::BTreeMap;

/// The fixed header: a 2-layer toy llama (E = 8, V = 16), tied output (no `output.weight`).
fn header() -> Sources {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".to_string(),
        MetaValue::Str("toy".into()),
    );
    meta.insert("toy.block_count".to_string(), MetaValue::UInt(2));
    meta.insert("toy.embedding_length".to_string(), MetaValue::UInt(8));
    meta.insert(
        "toy.attention.layer_norm_rms_epsilon".to_string(),
        MetaValue::Float(1e-6),
    );

    let mut tensors: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".to_string(), vec![16, 8]),
        ("output_norm.weight".to_string(), vec![8]),
    ];
    for i in 0..2 {
        tensors.push((format!("blk.{i}.ffn_norm.weight"), vec![8]));
        tensors.push((format!("blk.{i}.ffn_up.weight"), vec![16, 8]));
        tensors.push((format!("blk.{i}.ffn_down.weight"), vec![8, 16]));
    }
    let index = tensors
        .into_iter()
        .map(|(name, shape)| {
            let n: u64 = shape.iter().product();
            let info = TensorInfo {
                ty: TensorTy {
                    shape,
                    ggml: GgmlType::F32,
                },
                bytes: 4 * n,
            };
            (name, info)
        })
        .collect();

    Sources::main(Metadata(meta), TensorIndex(index))
}

fuzz_target!(|data: &[u8]| {
    let lim = Limits::DEFAULT;
    let text = String::from_utf8_lossy(data);
    let Ok(doc) = konyok_mdf::yaml::parse(&text, &lim) else {
        return;
    };
    let srcs = header();
    let r = konyok_mdf::resolve::resolve(doc, &srcs, &[], &lim);
    std::hint::black_box(r.is_ok());
});
