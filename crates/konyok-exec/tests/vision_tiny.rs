// SPDX-License-Identifier: Apache-2.0

//! NV4 (konyok-m3v.md §4): the vision encoders on the tiny mmprojs of NV3 (`fixtures/vision/tiny/<id>.gguf`)
//! against llama.cpp 0.9.0 mtmd's rows (`fixtures/vision/tiny/<id>.<image>.json`, CPU, flash attention off).
//! * `<id>_reference`: `reference::eval_vals` on the VC-preprocessed image (`konyok_media::{decode, preprocess}`
//!   with the MDF's `preprocess`) = the mtmd rows: every row cosine ≥ 0.9998, max |Δ| ≤ 2e-2 · max |ref|
//!   (the bound of `agree`, see there). One sequence: the image's patches are its rows. → V12-10.
//! * `<id>_eager`: `GraphEncoder::rows` on flex = the reference within 1e-4 (gemma4v: 1e-4 · max(1, max |ref|),
//!   see `eager_case`). → V12-19.
//! * `geometry_<id>`: the MDF's `preprocess` on the real mmproj header = `fixtures/vision/goldens.json`
//!   `configs.<id>`.
//!
//! gemma4v's cases wait for `models/gemma4v.mdf.yaml` (V14-03).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_exec::encoder::{GraphEncoder, LmSide};
use konyok_ir::ty::{Graph, HostVal, SeqRows};
use konyok_loader::source::WeightSource;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::PreGeom;
use konyok_mdf::schema::{Filter, PlanKind};
use konyok_ops::NumericsProfile;
use std::path::PathBuf;
use std::sync::Arc;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn json(rel: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(rel)).unwrap()).unwrap()
}

/// The `konyok_media` parameters of a resolved `preprocess` (`smart_resize` only: the tiny encoders).
fn preprocess_of(p: &PreGeom) -> konyok_media::Preprocess {
    assert_eq!(
        p.plan,
        PlanKind::SmartResize,
        "the tiny encoders use smart_resize"
    );
    konyok_media::Preprocess {
        patch: p.patch,
        merge: p.merge,
        plan: konyok_media::Plan::SmartResize {
            min_pixels: p.min_pixels,
            max_pixels: p.max_pixels,
            round_half_even: p.half_even,
        },
        filter: match p.filter {
            Filter::PillowBicubic | Filter::Bicubic => konyok_media::Filter::Bicubic,
            Filter::Bilinear => konyok_media::Filter::Bilinear,
        },
        pad: konyok_media::Pad::None,
        pad_color: p.pad.unwrap_or([0, 0, 0]),
        mean: p.mean,
        std: p.std,
        bf16: p.round_bf16,
    }
}

/// The tiny mmproj of `id`, resolved, and its graph.
fn tiny_encoder(id: &str) -> (Arc<dyn WeightSource>, Resolved, Graph) {
    let (src, r) = resolved(id, &root().join(format!("fixtures/vision/tiny/{id}.gguf")));
    let mut g = konyok_ir::build::types(&r).unwrap();
    konyok_ir::build::weights(&mut g, &r).unwrap();
    konyok_ir::build::states(&mut g).unwrap();
    (src, r, g)
}

/// The one preprocessed encoder image of `fixtures/vision/<file>` under `r`'s `preprocess`.
/// `limits`: mtmd's image token limits the golden was recorded with (`[min, max]`, `-1` = the
/// model's own); set ones replace the pixel bounds by `tokens · (patch · merge)²`, as mtmd does.
fn image(r: &Resolved, file: &str, limits: [i64; 2]) -> konyok_media::Img {
    let bytes = std::fs::read(root().join("fixtures/vision").join(file)).unwrap();
    let rgb = konyok_media::decode(&bytes).unwrap();
    let mut p = preprocess_of(r.preprocess.as_ref().unwrap());
    let unit = u64::from(p.patch * p.merge).pow(2);
    if let konyok_media::Plan::SmartResize {
        min_pixels,
        max_pixels,
        ..
    } = &mut p.plan
    {
        if limits[0] > 0 {
            *min_pixels = limits[0] as u64 * unit;
        }
        if limits[1] > 0 {
            *max_pixels = limits[1] as u64 * unit;
        }
    }
    let pre = konyok_media::preprocess(&rgb, &p).unwrap();
    assert_eq!(pre.entries.len(), 1, "one encoder image");
    pre.entries.into_iter().next().unwrap()
}

/// The token limits of `id`'s golden on `image` (`limits` of its json; `[-1, -1]` when absent).
fn limits(id: &str, image: &str) -> [i64; 2] {
    let v = json(&format!("fixtures/vision/tiny/{id}.{image}.json"));
    let at = |i: usize| v["limits"][i].as_i64().unwrap_or(-1);
    [at(0), at(1)]
}

/// mtmd's rows of `id` on `image`: (pre [w, h], n, dim, rows).
fn mtmd(id: &str, image: &str) -> ([u32; 2], usize, usize, Vec<f32>) {
    let v = json(&format!("fixtures/vision/tiny/{id}.{image}.json"));
    let pre = [
        v["pre"][0].as_u64().unwrap() as u32,
        v["pre"][1].as_u64().unwrap() as u32,
    ];
    let (n, dim) = (
        v["n"].as_u64().unwrap() as usize,
        v["dim"].as_u64().unwrap() as usize,
    );
    let rows: Vec<f32> = v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
        })
        .collect();
    assert_eq!(rows.len(), n * dim);
    (pre, n, dim, rows)
}

/// `eval_vals` of the encoder on `img`: the image as `pix [H, W, 3]`, one sequence of its patches.
fn reference_rows(
    src: &dyn WeightSource,
    r: &Resolved,
    g: &Graph,
    img: &konyok_media::Img,
) -> Vec<f32> {
    let p = r.preprocess.as_ref().unwrap().patch as usize;
    let (w, h) = (img.w as usize, img.h as usize);
    let n = (w / p) * (h / p);
    let image = HostVal::F32 {
        shape: vec![h, w, 3],
        data: img.data.clone(),
    };
    let seqs = [SeqRows {
        rows: 0..n,
        pos0: 0,
        slot: 0,
        shift: 0,
    }];
    let vals = konyok_exec::reference::eval_vals(g, r, src, &[("image", image)], &seqs).unwrap();
    let out = g.logits.expect("a vision graph writes `rows`");
    match vals[out as usize].clone().expect("rows written") {
        HostVal::F32 { data, .. } => data,
        v => panic!("rows: {v:?}"),
    }
}

fn agree(id: &str, got: &[f32], want: &[f32], dim: usize) {
    assert_eq!(got.len(), want.len(), "{id}: rows");
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got.chunks(dim).zip(want.chunks(dim)).enumerate() {
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb).max(1e-30);
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let (c_min, d_max) = if id == "qwen35v" {
            (0.9998, 2e-2)
        } else {
            (0.9999, 1e-2)
        };
        assert!(cos >= c_min, "{id}: row {i} cosine {cos}");
        assert!(
            worst <= d_max * top,
            "{id}: row {i} max |Δ| {worst} > {d_max} · {top}"
        );
    }
}

fn reference_case(id: &str, file: &str, image_name: &str) {
    let (src, r, g) = tiny_encoder(id);
    let img = image(&r, file, limits(id, image_name));
    let (pre, n, dim, want) = mtmd(id, image_name);
    assert_eq!([img.w, img.h], pre, "{id}: the VC preprocess size = mtmd's");
    let got = reference_rows(src.as_ref(), &r, &g, &img);
    assert_eq!(got.len(), n * dim);
    agree(id, &got, &want, dim);
}

fn eager_case(id: &str, file: &str, image_name: &str) {
    let (src, r, g) = tiny_encoder(id);
    let img = image(&r, file, limits(id, image_name));
    let want = reference_rows(src.as_ref(), &r, &g, &img);
    let (device, caps) = dev();
    let lm = LmSide {
        lead: vec![],
        tail: vec![],
        pad: 0,
        mrope: id == "qwen35v",
    };
    let enc = GraphEncoder::load(src, r, None, lm, &device, &caps, NumericsProfile::F32).unwrap();
    let got = enc.rows(&img).unwrap();
    assert_eq!(got.data.len(), want.len(), "{id}: rows");
    let worst = got
        .data
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let bound = if id == "gemma4v" {
        let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        1e-4 * top.max(1.0)
    } else {
        1e-4
    };
    assert!(
        worst <= bound,
        "{id}: eager vs reference |Δ| {worst} > {bound}"
    );
}

/// NV4 (caps change): `GraphEncoder::load` runs on the host model's caps (`m.kctx.caps`). The
/// device's caps under the two host profiles: `F32` = the reference within the eager bound,
/// `GgmlCpu` (Q8_0 activations, as the oracle) = the mtmd rows within `agree`'s bound.
fn caps_case(id: &str, file: &str, image_name: &str) {
    let (device, caps) = dev();
    for profile in [NumericsProfile::GgmlCpu, NumericsProfile::F32] {
        let (src, r, g) = tiny_encoder(id);
        let img = image(&r, file, limits(id, image_name));
        let lm = LmSide {
            lead: vec![],
            tail: vec![],
            pad: 0,
            mrope: id == "qwen35v",
        };
        let enc =
            GraphEncoder::load(src.clone(), r.clone(), None, lm, &device, &caps, profile).unwrap();
        let got = enc.rows(&img).unwrap();
        if profile == NumericsProfile::F32 {
            let want = reference_rows(src.as_ref(), &r, &g, &img);
            assert_eq!(got.data.len(), want.len(), "{id}: rows");
            let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let worst = got
                .data
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst <= 1e-4 * top.max(1.0), "{id}: F32 caps |Δ| {worst}");
        } else {
            let (_, _, dim, want) = mtmd(id, image_name);
            agree(id, &got.data, &want, dim);
        }
    }
}

/// The MDF's `preprocess` on a real header = `goldens.json` `configs.<cfg>`.
fn geometry_case(id: &str, header: &str, cfg: &str) {
    link();
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let text =
        std::fs::read_to_string(root().join(format!("fixtures/headers/{header}.json"))).unwrap();
    let src = konyok_loader::header::from_json(&text).unwrap();
    let lim = konyok_mdf::Limits::DEFAULT;
    let doc = konyok_mdf::yaml::parse(
        konyok_mdf::MdfRegistry::require(id).unwrap().def().yaml,
        &lim,
    )
    .unwrap();
    let srcs = konyok_mdf::resolved::Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(&src).unwrap(),
    );
    let r = konyok_mdf::resolve::resolve(doc, &srcs, &[], &lim).unwrap();
    let p = r.preprocess.unwrap();
    let c = &json("fixtures/vision/goldens.json")["configs"][cfg];
    assert_eq!(
        u64::from(p.patch),
        c["patch"].as_u64().unwrap(),
        "{id}: patch"
    );
    assert_eq!(
        u64::from(p.merge),
        c["merge"].as_u64().unwrap(),
        "{id}: merge"
    );
    let sr = &c["plan"]["smart_resize"];
    assert_eq!(p.plan, PlanKind::SmartResize, "{id}: plan");
    assert_eq!(
        p.min_pixels,
        sr["min_pixels"].as_u64().unwrap(),
        "{id}: min_pixels"
    );
    assert_eq!(
        p.max_pixels,
        sr["max_pixels"].as_u64().unwrap(),
        "{id}: max_pixels"
    );
    assert_eq!(
        p.half_even,
        sr["round_half_even"].as_bool().unwrap(),
        "{id}: half_even"
    );
    assert_eq!(
        c["filter"].as_str().unwrap(),
        "bicubic",
        "{id}: goldens filter"
    );
    assert!(
        matches!(p.filter, Filter::PillowBicubic),
        "{id}: filter {:?}",
        p.filter
    );
    for k in 0..3 {
        assert!(
            (f64::from(p.mean[k]) - c["mean"][k].as_f64().unwrap()).abs() < 1e-6,
            "{id}: mean"
        );
        assert!(
            (f64::from(p.std[k]) - c["std"][k].as_f64().unwrap()).abs() < 1e-6,
            "{id}: std"
        );
    }
    assert_eq!(p.round_bf16, c["bf16"].as_bool().unwrap(), "{id}: bf16");
}

#[test]
fn qwen35v_reference() {
    reference_case("qwen35v", "icon.png", "icon");
    reference_case("qwen35v", "chart.png", "chart");
}

#[test]
fn qwen35v_eager() {
    eager_case("qwen35v", "icon.png", "icon");
}

#[test]
fn qwen35v_caps() {
    caps_case("qwen35v", "icon.png", "icon");
}

#[test]
fn gemma4v_caps() {
    caps_case("gemma4v", "icon.png", "icon");
}

#[test]
fn geometry_qwen35v() {
    geometry_case("qwen35v", "mmproj-bonsai", "qwen35v");
}

#[test]
fn gemma4v_reference() {
    reference_case("gemma4v", "icon.png", "icon");
}

#[test]
fn gemma4v_eager() {
    eager_case("gemma4v", "icon.png", "icon");
}

#[test]
fn geometry_gemma4v() {
    geometry_case("gemma4v", "mmproj-gemma4", "gemma4v");
}
