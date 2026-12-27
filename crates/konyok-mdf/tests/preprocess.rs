// SPDX-License-Identifier: Apache-2.0

//! M1-46: `preprocess::check` (§2.9).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::preprocess::check;
use konyok_mdf::resolved::{HParams, PreGeom, Val};
use konyok_mdf::schema::{Filter, PlanKind, Preprocess};
use serde_json::json;

fn pre(v: serde_json::Value) -> Preprocess {
    serde_json::from_value(v).unwrap()
}
fn hp() -> HParams {
    HParams(
        [
            (
                "img_mean",
                Val::List(vec![Val::Float(0.48), Val::Float(0.46), Val::Float(0.41)]),
            ),
            (
                "img_std",
                Val::List(vec![Val::Float(0.27), Val::Float(0.26), Val::Float(0.28)]),
            ),
            ("patch", int(14)),
            ("two", Val::List(vec![Val::Float(0.5), Val::Float(0.5)])),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect(),
    )
}
fn qwen() -> serde_json::Value {
    json!({
        "patch": "patch", "merge": 2, "plan": "smart_resize", "min_pixels": "56*56", "max_pixels": "1280*28*28",
        "resize": {"filter": "bicubic"},
        "normalize": {"mean": "img_mean", "std": "img_std"}
    })
}

#[test]
fn qwen_smart_resize() {
    let g = check(&pre(qwen()), &hp(), &LIM).unwrap();
    assert_eq!(
        g,
        PreGeom {
            plan: PlanKind::SmartResize,
            patch: 14,
            merge: 2,
            min_pixels: 3136,
            max_pixels: 1_003_520,
            max_tokens: LIM.max_image_tokens,
            filter: Filter::Bicubic,
            pad: None,
            tile_size: 0,
            tile_max: 0,
            overview: false,
            mean: [0.48, 0.46, 0.41],
            std: [0.27, 0.26, 0.28],
            round_bf16: false,
            half_even: false,
        }
    );
}

/// NV2: `half_even` (smart_resize rounds ties to even, Qwen) is carried; default false (away
/// from zero, gemma4).
#[test]
fn half_even_is_carried() {
    let mut v = qwen();
    v["half_even"] = json!(true);
    assert!(check(&pre(v), &hp(), &LIM).unwrap().half_even);
    assert!(!check(&pre(qwen()), &hp(), &LIM).unwrap().half_even);
    let mut v = qwen();
    v["half_even"] = json!("yes");
    assert!(serde_json::from_value::<Preprocess>(v).is_err());
}

#[test]
fn deepseek_pad_grid() {
    let v = json!({
        "patch": 14, "merge": 3, "plan": "pad_grid", "min_pixels": 401408, "max_tokens": 1024,
        "resize": {"filter": "pillow_bicubic", "pad": [127, 127, 127]},
        "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5], "round": "bf16"}
    });
    let g = check(&pre(v), &hp(), &LIM).unwrap();
    assert_eq!(
        (g.plan, g.merge, g.max_tokens, g.pad, g.round_bf16),
        (PlanKind::PadGrid, 3, 1024, Some([127; 3]), true)
    );
    assert_eq!(g.max_pixels, LIM.max_pixels);
}

#[test]
fn tiles_and_fixed_need_tiles() {
    let mut v = qwen();
    v["plan"] = json!("tiles");
    fails_with(
        check(&pre(v.clone()), &hp(), &LIM),
        ErrorKind::Format,
        "tiles",
    );
    v["tiles"] = json!({"size": 336, "max": 4, "overview": true});
    let g = check(&pre(v.clone()), &hp(), &LIM).unwrap();
    assert_eq!((g.tile_size, g.tile_max, g.overview), (336, 4, true));
    v["plan"] = json!("fixed");
    assert_eq!(check(&pre(v), &hp(), &LIM).unwrap().tile_size, 336);
    let mut q = qwen();
    q["tiles"] = json!({"size": 336, "max": 4});
    fails_with(check(&pre(q), &hp(), &LIM), ErrorKind::Format, "tiles");
}

#[test]
fn tile_bounds() {
    for (t, field) in [
        (json!({"size": 300, "max": 4}), "tiles"),
        (json!({"size": 0, "max": 4}), "tiles"),
        (json!({"size": 336, "max": 65}), "tiles"),
        (json!({"size": 336, "max": 0}), "tiles"),
    ] {
        let mut v = qwen();
        v["plan"] = json!("tiles");
        v["tiles"] = t;
        fails_with(check(&pre(v), &hp(), &LIM), ErrorKind::Format, field);
    }
}

#[test]
fn geometry_bounds() {
    for (k, val, field) in [
        ("patch", json!(0), "patch"),
        ("patch", json!(4096), "patch"),
        ("patch", json!("nope"), "patch"),
        ("merge", json!(9), "merge"),
        ("max_pixels", json!(1u64 << 40), "max_pixels"),
        ("min_pixels", json!(2_000_000), "min_pixels"),
        ("max_pixels", json!(100), "max_pixels"),
        ("max_tokens", json!(0), "max_tokens"),
        ("max_tokens", json!(1u64 << 20), "max_tokens"),
    ] {
        let mut v = qwen();
        v[k] = val;
        fails_with(check(&pre(v), &hp(), &LIM), ErrorKind::Format, field);
    }
}

#[test]
fn normalize_values() {
    for (k, val) in [
        ("mean", json!("two")),
        ("mean", json!([0.5, 0.5])),
        ("mean", json!("nope")),
        ("std", json!([0.5, 0.0, 0.5])),
        ("std", json!(["1/0.0", 1, 1])),
    ] {
        let mut v = qwen();
        v["normalize"][k] = val;
        fails_with(check(&pre(v), &hp(), &LIM), ErrorKind::Format, k);
    }
    let mut v = qwen();
    v["normalize"]["std"] = json!([-0.5, 1, 2]);
    assert_eq!(check(&pre(v), &hp(), &LIM).unwrap().std, [-0.5, 1.0, 2.0]);
}

#[test]
fn defaults() {
    let v = json!({"patch": 16, "plan": "pad_grid", "resize": {"filter": "bilinear"}, "normalize": {"mean": [0, 0, 0], "std": [1, 1, 1]}});
    let g = check(&pre(v), &hp(), &LIM).unwrap();
    assert_eq!(
        (g.merge, g.min_pixels, g.max_pixels, g.max_tokens),
        (1, 0, LIM.max_pixels, LIM.max_image_tokens)
    );
}

#[test]
fn the_schema_refuses_unknown_fields() {
    let mut v = qwen();
    v["resize"]["sharpen"] = json!(true);
    assert!(serde_json::from_value::<Preprocess>(v).is_err());
    let _ = check(&pre(qwen()), &hp(), &LIM).unwrap();
}
