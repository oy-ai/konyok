// SPDX-License-Identifier: Apache-2.0

//! Lying vision inputs (docs/security.md; GV-1 of konyok-m3v.md §7): an mmproj header, a
//! preprocess value or a prompt that disagrees with the model is refused (`Err`) by `resolve`, the
//! encoder's geometry or the language-model side, before a buffer is sized. The headers are
//! `fixtures/headers/mmproj-{bonsai,gemma4}.json` with one value changed; nothing is loaded.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::ErrorKind;
use konyok_loader::source::WeightSource;
use serde_json::{Value, json};
use std::sync::Arc;

fn header(name: &str) -> Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../fixtures/headers/{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// `id` resolved against header `h`, and the header as a weight source.
fn resolve(
    id: &str,
    h: &Value,
) -> konyok_core::Result<(
    konyok_mdf::Resolved,
    Arc<dyn konyok_loader::source::WeightSource>,
)> {
    let src = konyok_loader::header::from_json(&h.to_string()).unwrap();
    let lim = konyok_mdf::Limits::DEFAULT;
    let doc = konyok_mdf::yaml::parse(
        konyok_mdf::MdfRegistry::require(id).unwrap().def().yaml,
        &lim,
    )?;
    let srcs = konyok_mdf::resolved::Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(&src)?,
    );
    let r = konyok_mdf::resolve::resolve(doc, &srcs, &[], &lim)?;
    let src: Arc<dyn konyok_loader::source::WeightSource> = Arc::new(src);
    Ok((r, src))
}

/// `qwen35v` on the bonsai header with metadata `key` = `v` (`None`: the header as is).
fn lie(key: Option<(&str, Value)>) -> konyok_core::Result<konyok_mdf::Resolved> {
    let _ = konyok_models::count();
    let mut h = header("mmproj-bonsai");
    if let Some((k, v)) = key {
        h["metadata"][k] = v;
    }
    resolve("qwen35v", &h).map(|(r, _)| r)
}

/// `qwen35v` on the bonsai header with `key` = `v` is a `Format` error; the honest header resolves.
fn refused(key: &str, v: Value) {
    lie(None).expect("the honest header resolves");
    let e = lie(Some((key, v.clone()))).expect_err(&format!("{key} = {v}"));
    assert_eq!(e.kind(), ErrorKind::Format, "{key} = {v}: {e}");
}

#[test]
fn patch_zero() {
    refused("clip.vision.patch_size", json!(0));
}

#[test]
fn merge_nine() {
    refused("clip.vision.spatial_merge_size", json!(9));
}

#[test]
fn width_not_a_multiple_of_heads() {
    refused("clip.vision.attention.head_count", json!(7));
}

#[test]
fn max_pixels_above_the_limit() {
    refused("clip.vision.image_max_pixels", json!(1u64 << 40));
}

/// The learned position table has 2300 rows, not side² = (768 / 16)² = 2304.
#[test]
fn table_rows_not_side_squared() {
    let mut h = header("mmproj-bonsai");
    h["tensors"]["v.position_embd.weight"]["shape"] = json!([2300, 1152]);
    let e = resolve("qwen35v", &h)
        .map(|_| ())
        .expect_err("table rows != side²");
    assert_eq!(e.kind(), ErrorKind::Format, "{e}");
}

/// `attach` opts `max_tokens` below the header's own minimum (`8 · (patch · merge)²` pixels = 8
/// rows): `smart_resize` would upscale a small image past `max_tokens`. Refused at load, before
/// any weight is read (the source is a header).
#[test]
fn more_image_tokens_than_max_tokens() {
    konyok_core::link_plugins!(konyok_exec);
    konyok_exec::link_bricks();
    let _ = konyok_models::count();
    let (r, src) = resolve("qwen35v", &header("mmproj-bonsai")).unwrap();
    let lm = konyok_exec::encoder::LmSide {
        lead: vec![],
        tail: vec![],
        pad: 0,
        mrope: true,
    };
    let (device, caps) = konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap();
    let e = konyok_exec::encoder::GraphEncoder::load(
        src,
        r,
        Some(4),
        lm,
        &device,
        &caps,
        konyok_ops::NumericsProfile::F32,
    )
    .expect_err("max_tokens 4 < 8 minimum rows");
    assert!(e.to_string().contains("max_tokens"), "{e}");
}

/// The vision `pad`: a text that is no single token, or an `inject` token outside the vocabulary.
#[test]
fn pad_unknown_to_the_tokenizer() {
    use konyok_mdf::resolved::Val;
    use konyok_tokenizer::Tokenizer;
    let tok = konyok_decode::testing::ByteTokenizer::default();
    let opts = |p: &str| {
        [("pad".to_string(), Val::Str(p.into()))]
            .into_iter()
            .collect()
    };
    let side = |p: &str, t: u32| {
        konyok_exec::arch::vision_lm_side(&tok, "vision", &opts(p), Some(t), true)
    };
    let e = side("<|image_pad|>", 7).expect_err("pad is no token");
    assert_eq!(e.kind(), ErrorKind::Format, "{e}");
    let e = side("", tok.vocab_size() as u32 + 5).expect_err("inject token past the vocabulary");
    assert_eq!(e.kind(), ErrorKind::Format, "{e}");
}

/// A run of the placeholder token with no image (e.g. typed into the prompt): `inject` refuses it.
#[test]
fn placeholder_run_without_an_image() {
    use konyok_ir::ty::{Attrs, HostVal, SeqRows};
    konyok_exec::link_bricks();
    let inject = konyok_ir::BrickRegistry::require("inject").unwrap();
    let a = Attrs(vec![(
        "token".into(),
        konyok_mdf::resolved::AttrVal::Val(konyok_mdf::resolved::Val::Int(9)),
    )]);
    let ins = [
        HostVal::U32 {
            shape: vec![4],
            data: vec![1, 9, 9, 2],
        },
        HostVal::F32 {
            shape: vec![4, 2],
            data: vec![0.0; 8],
        },
        HostVal::F32 {
            shape: vec![0, 2],
            data: vec![],
        },
        HostVal::U32 {
            shape: vec![0, 4],
            data: vec![],
        },
    ];
    let s = [SeqRows {
        rows: 0..4,
        pos0: 0,
        slot: 0,
        shift: 0,
    }];
    let e = inject
        .eval(&a, &ins, &[], None, &s)
        .expect_err("a run with no image");
    assert_eq!(e.kind(), ErrorKind::Format, "{e}");
}

/// The recorded header of M3 row `row` (`fixtures/m3/<row>/header.json`).
fn row_header(row: &str) -> Value {
    header(&format!("../m3/{row}/header"))
}

/// The MDF of an M3 row (as `konyok-exec/tests/common/m3.rs` `mdf_id`).
fn row_mdf(row: &str) -> &'static str {
    match row {
        r if r.starts_with("ds-") => "deepseek41",
        r if r.starts_with("hy-") => "hy_v4",
        _ => "qwen4exp",
    }
}

/// `id` on header `h` through `resolve` and the typed graph (`konyok_ir::build`: types, weights,
/// states), as the planner sees it before it sizes a buffer.
fn resolve_and_type(id: &str, h: &Value) -> konyok_core::Result<()> {
    konyok_exec::link_bricks();
    std::hint::black_box(konyok_exec::__konyok_plugin_anchor());
    let (r, _) = resolve(id, h)?;
    let mut g = konyok_ir::build::types(&r)?;
    konyok_ir::build::weights(&mut g, &r)?;
    konyok_ir::build::states(&mut g)?;
    Ok(())
}

/// `row`'s header changed by `f` is refused by `resolve` or the typed graph; the honest one passes.
fn lm_refused(row: &str, what: &str, f: impl FnOnce(&mut Value)) {
    let _ = konyok_models::count();
    let mut h = row_header(row);
    resolve_and_type(row_mdf(row), &h).expect("the honest header resolves and types");
    f(&mut h);
    if resolve_and_type(row_mdf(row), &h).is_ok() {
        panic!("{row}: {what} resolved and typed");
    }
}

const DS: &str = "deepseek41";

#[test]
fn honest_rows_resolve() {
    let _ = konyok_models::count();
    for row in ["ds-t4", "hy-t4", "q4-t8", "q38-t8", "q4d-t8"] {
        resolve_and_type(row_mdf(row), &row_header(row)).unwrap_or_else(|e| panic!("{row}: {e}"));
    }
}

#[test]
fn expert_count_past_the_router_arrays() {
    lm_refused("ds-t4", "expert_count 385 (router rows 384)", |h| {
        h["metadata"][format!("{DS}.expert_count")] = json!(385);
    });
}

#[test]
fn expert_count_disagreeing_with_the_bank() {
    lm_refused("ds-t4", "expert_count 256 (banks of 384)", |h| {
        h["metadata"][format!("{DS}.expert_count")] = json!(256);
    });
}

#[test]
fn output_rows_past_the_vocabulary() {
    lm_refused("ds-t4", "output.weight one row past token_embd", |h| {
        let s = &mut h["tensors"]["output.weight"]["shape"];
        let rows = s[0].as_u64().unwrap();
        s[0] = json!(rows + 1);
    });
}

#[test]
fn absurd_layer_count() {
    lm_refused("ds-t4", "block_count 2^30", |h| {
        h["metadata"][format!("{DS}.block_count")] = json!(1u64 << 30);
    });
}

#[test]
fn ratios_shorter_than_the_layers() {
    lm_refused("ds-t4", "compress_ratios of 2 for 4 layers", |h| {
        h["metadata"][format!("{DS}.attention.compress_ratios")] = json!([0, 0]);
    });
}

#[test]
fn head_dim_disagreeing_with_the_tensors() {
    lm_refused("ds-t4", "key_length 520 (attn_kv rows 512)", |h| {
        h["metadata"][format!("{DS}.attention.key_length")] = json!(520);
    });
}
