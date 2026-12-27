// SPDX-License-Identifier: Apache-2.0

//! fixtures/vision/goldens.json (llama.cpp 0.9.0 mtmd, tools/vision/goldens.sh) for the media tests.
#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation
)]

use konyok_media::{Filter, Grid, Pad, Plan, Preprocess};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

pub fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/vision")
}

pub fn goldens() -> Value {
    let s = std::fs::read_to_string(dir().join("goldens.json")).expect("goldens.json");
    serde_json::from_str(&s).expect("goldens.json parses")
}

pub fn image_bytes(g: &Value, image: &str) -> Vec<u8> {
    std::fs::read(dir().join(g["images"][image]["file"].as_str().unwrap())).unwrap()
}

pub fn sha_u8(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}

pub fn sha_f32(v: &[f32]) -> String {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    sha_u8(&b)
}

fn u(v: &Value) -> u32 {
    v.as_u64().unwrap() as u32
}

fn pair(v: &Value) -> [u32; 2] {
    [u(&v[0]), u(&v[1])]
}

fn f3(v: &Value) -> [f32; 3] {
    [0, 1, 2].map(|i| v[i].as_f64().unwrap() as f32)
}

pub fn preprocess(g: &Value, config: &str) -> Preprocess {
    let c = &g["configs"][config];
    let (kind, a) = c["plan"].as_object().unwrap().iter().next().unwrap();
    let plan = match kind.as_str() {
        "pad_grid" => Plan::PadGrid {
            min_pixels: a["min_pixels"].as_u64().unwrap(),
            max_tokens: u(&a["max_tokens"]),
        },
        "smart_resize" => Plan::SmartResize {
            min_pixels: a["min_pixels"].as_u64().unwrap(),
            max_pixels: a["max_pixels"].as_u64().unwrap(),
            round_half_even: a["round_half_even"].as_bool().unwrap(),
        },
        "fixed" => Plan::Fixed {
            size: u(&a["size"]),
        },
        "tiles" => Plan::Tiles {
            size: u(&a["size"]),
            max: u(&a["max"]),
        },
        k => panic!("plan {k}"),
    };
    let filter = match c["filter"].as_str().unwrap() {
        "bilinear" => Filter::Bilinear,
        "bicubic" => Filter::Bicubic,
        "lanczos" => Filter::Lanczos,
        "torch_bilinear" => Filter::TorchBilinear,
        "torch_bicubic" => Filter::TorchBicubic,
        f => panic!("filter {f}"),
    };
    let pad = match c["pad"].as_str().unwrap() {
        "none" => Pad::None,
        "ceil" => Pad::Ceil,
        "nearest" => Pad::Nearest,
        p => panic!("pad {p}"),
    };
    let pc = &c["pad_color"];
    Preprocess {
        patch: u(&c["patch"]),
        merge: u(&c["merge"]),
        plan,
        filter,
        pad,
        pad_color: [0, 1, 2].map(|i| u(&pc[i]) as u8),
        mean: f3(&c["mean"]),
        std: f3(&c["std"]),
        bf16: c["bf16"].as_bool().unwrap(),
    }
}

/// The cases of one config: (image name, case).
pub fn cases<'a>(g: &'a Value, config: &str) -> Vec<(&'a str, &'a Value)> {
    let v: Vec<_> = g["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["config"] == config)
        .map(|c| (c["image"].as_str().unwrap(), c))
        .collect();
    assert_eq!(v.len(), 4, "{config}: four images");
    v
}

pub fn grid(c: &Value) -> Grid {
    Grid {
        entries: c["entries"].as_array().unwrap().iter().map(pair).collect(),
        tiles: pair(&c["grid"]),
        overview: (!c["overview"].is_null()).then(|| pair(&c["overview"])),
    }
}
