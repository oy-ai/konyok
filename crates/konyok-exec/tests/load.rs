// SPDX-License-Identifier: Apache-2.0

//! E02: weights from bound weights equal the file's own reads (the reader the qwen35 plugin had,
//! `File` below; the plugin is frozen at tag `plugin-ref-v0`); each linear and bank loads once,
//! under today's site name; bytes are counted.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_loader::arch::ResolvedTensor;
use konyok_loader::source::{RawTensor, WeightSource};
use konyok_ops::NumericsProfile;
use konyok_quant::QuantFormat;
use std::sync::Arc;

fn rt(b: &konyok_mdf::resolved::BoundWeight) -> ResolvedTensor {
    ResolvedTensor {
        name: b.declared.clone(),
        optional: b.optional,
        fallback: b.fallback.clone(),
    }
}

/// The stored tensor's quant format (GGUF type first, then the plain dtype).
fn format_of(raw: &RawTensor) -> &'static dyn QuantFormat {
    if let Some(t) = raw.ggml_type {
        return konyok_quant::format_for_ggml(t).unwrap();
    }
    let id = match &raw.dtype {
        konyok_core::DType::F32 => "f32",
        konyok_core::DType::F16 => "f16",
        konyok_core::DType::BF16 => "bf16",
        other => panic!("{}: stored as {other:?}", raw.name),
    };
    konyok_quant::QuantRegistry::require(id).unwrap()
}

/// Direct reads from the weight source (what the qwen35 plugin's `weights::Tensors` did).
struct File<'a>(&'a dyn WeightSource);

impl File<'_> {
    fn raw(&self, t: &ResolvedTensor) -> konyok_core::Result<RawTensor> {
        match self.0.tensor(&t.name) {
            Ok(r) => Ok(r),
            Err(e) => match &t.fallback {
                Some(fb) if t.optional => self.0.tensor(fb),
                _ => Err(e),
            },
        }
    }
    fn dense(&self, t: &ResolvedTensor, numel: usize) -> Vec<f32> {
        let raw = self.raw(t).unwrap();
        assert_eq!(raw.shape.iter().product::<usize>(), numel, "{}", raw.name);
        konyok_quant::decode_row(format_of(&raw), raw.bytes.as_slice(), numel).unwrap()
    }
    /// (rows, cols, format id) of a 2-D matmul weight stored `[rows, cols]`.
    fn qweight(
        &self,
        t: &ResolvedTensor,
        rows: usize,
        cols: usize,
    ) -> (usize, usize, &'static str) {
        let raw = self.raw(t).unwrap();
        assert_eq!(raw.shape, [rows, cols], "{}", raw.name);
        (rows, cols, format_of(&raw).id())
    }
}

#[test]
fn raw_dense_and_qweight_match_the_file() {
    for q8 in [false, true] {
        let (src, r) = resolved("qwen35", &tiny("qwen35", q8));
        let ld = loader(src.clone(), r.clone(), NumericsProfile::F32);
        let theirs = File(src.as_ref());
        for b in r.weights.iter().filter(|b| b.file.is_some()) {
            assert_eq!(
                ld.raw(b).unwrap().bytes.as_ref(),
                theirs.raw(&rt(b)).unwrap().bytes.as_ref(),
                "{}",
                b.site
            );
            let shape = &b.ty.as_ref().unwrap().shape;
            if let [rows, cols] = shape.as_slice() {
                let (rows, cols) = (*rows as usize, *cols as usize);
                let a = ld.qweight(b, rows, cols).unwrap();
                let t = theirs.qweight(&rt(b), rows, cols);
                assert_eq!((a.rows, a.cols, a.format.id()), t);
                assert!(ld.qweight(b, rows + 1, cols).is_err());
            }
        }
    }
}

#[test]
fn norms_and_vectors_are_the_files_values() {
    let (src, r) = resolved("qwen35", &tiny("qwen35", false));
    let mut ld = loader(src.clone(), r.clone(), NumericsProfile::F32);
    let theirs = File(src.as_ref());
    for (wi, b) in r.weights.iter().enumerate() {
        let shape = &b.ty.as_ref().unwrap().shape;
        if shape.len() != 1 {
            continue;
        }
        let n = shape[0] as usize;
        let want = theirs.dense(&rt(b), n);
        assert_eq!(ld.dense(wi as u32, n).unwrap(), want, "{}", b.site);
        assert_eq!(ld.norm(wi as u32, n).unwrap().host, want);
        assert!(ld.dense(wi as u32, n + 1).is_err());
    }
    assert!(ld.bytes > 0);
}

#[test]
fn linears_load_once_with_todays_sites() {
    let (src, r) = resolved("qwen35", &tiny("qwen35", true));
    let mut ld = loader(src, r.clone(), NumericsProfile::F32);
    let lin: Vec<usize> = r
        .weights
        .iter()
        .enumerate()
        .filter(|(_, b)| b.slot == "w" && b.file.is_some())
        .map(|(i, _)| i)
        .collect();
    assert!(!lin.is_empty());
    for &i in &lin {
        let a = ld.linear(i as u32).unwrap();
        let before = ld.bytes;
        let b = ld.linear(i as u32).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(ld.bytes, before, "loaded twice");
        assert_eq!(a.site(), r.weights[i].site);
        let s = &r.weights[i].ty.as_ref().unwrap().shape;
        assert_eq!(
            (a.out_features() as u64, a.in_features() as u64),
            (s[0], s[1])
        );
    }
    assert!(r.weights.iter().any(|b| b.site == "layers.3.wq"));
    assert!(r.weights.iter().any(|b| b.site == "output"));
}

#[test]
fn expert_banks_load_once() {
    let (src, r) = resolved("qwen35moe", &tiny("qwen35moe", true));
    let mut ld = loader(src, r.clone(), NumericsProfile::F32);
    let bi = r.weights.iter().position(|b| b.slot == "bank").unwrap() as u32;
    let a = ld.bank(bi).unwrap();
    let s = &r.weights[bi as usize].ty.as_ref().unwrap().shape;
    assert_eq!(
        (a.n_expert as u64, a.rows as u64, a.cols as u64),
        (s[0], s[1], s[2])
    );
    assert!(Arc::ptr_eq(&a, &ld.bank(bi).unwrap()));
}

/// N07 re-spec: `Loader::linear` drops leading 1 dims (the binder's rule): the qwen35moe
/// shared-expert gate stored 1-D (`ffn_gate_inp_shexp [n_embd]`, as in the real GGUFs) loads as
/// the `[1, n_embd]` linear, as does `[1, 1, n]`; `[n, 1]` is not `[1, n]` (n rows of one value:
/// refused against the `[1, n]` file), and three non-1 dims are not a matrix.
#[test]
fn linear_accepts_leading_one_shapes() {
    let (src, r) = resolved("qwen35moe", &tiny("qwen35moe", false));
    let wi = r
        .weights
        .iter()
        .position(|b| b.site.ends_with("ffn_gate_inp_shexp") && b.file.is_some())
        .unwrap();
    let n = r.weights[wi].ty.as_ref().unwrap().shape[1];
    assert_eq!(r.weights[wi].ty.as_ref().unwrap().shape, [1, n]);
    let want = loader(src.clone(), r.clone(), NumericsProfile::F32)
        .linear(wi as u32)
        .unwrap();
    let with = |shape: &[u64]| {
        let mut r = r.clone();
        r.weights[wi].ty.as_mut().unwrap().shape = shape.to_vec();
        loader(src.clone(), r, NumericsProfile::F32).linear(wi as u32)
    };
    for shape in [vec![n], vec![1, 1, n]] {
        let l = with(&shape).unwrap();
        assert_eq!(
            (l.out_features(), l.in_features()),
            (1, n as usize),
            "{shape:?}"
        );
        assert_eq!(
            (l.out_features(), l.in_features(), l.site()),
            (want.out_features(), want.in_features(), want.site())
        );
    }
    assert!(with(&[n, 1]).is_err());
    assert!(with(&[2, n / 2, 1]).is_err());
}

use konyok_mdf::schema::{Adapter, ExprText};

/// `split` axis 0 into `sizes`, row block `take`.
fn split(sizes: &[u64], take: u32) -> Vec<Adapter> {
    vec![Adapter::Split {
        axis: 0,
        sizes: sizes.iter().map(|s| ExprText(s.to_string())).collect(),
        take,
    }]
}

/// The first bound 2-D linear weight (`w` slot) of the tiny file stored as `ggml`.
fn matrix(r: &konyok_mdf::resolved::Resolved, ggml: konyok_core::GgmlType) -> (usize, u64, u64) {
    r.weights
        .iter()
        .enumerate()
        .find_map(|(i, b)| {
            let t = b.ty.as_ref()?;
            (b.slot == "w" && t.ggml == ggml && t.shape.len() == 2 && t.shape[0] >= 4)
                .then(|| (i, t.shape[0], t.shape[1]))
        })
        .unwrap()
}

#[test]
fn split_rows_of_a_q8_and_an_f32_tensor() {
    for (q8, ggml) in [
        (true, konyok_core::GgmlType::Q8_0),
        (false, konyok_core::GgmlType::F32),
    ] {
        let (src, mut r) = resolved("qwen35", &tiny("qwen35", q8));
        let (i, rows, cols) = matrix(&r, ggml);
        let full = loader(src.clone(), r.clone(), NumericsProfile::F32)
            .raw(&r.weights[i])
            .unwrap();
        let rb = full.bytes.len() / rows as usize;
        let (a, n) = (rows / 4, rows / 2);
        r.weights[i].via = split(&[a, n, rows - a - n], 1);
        let mut ld = loader(src, r.clone(), NumericsProfile::F32);
        let part = ld.raw(&r.weights[i]).unwrap();
        assert_eq!(part.shape, [n as usize, cols as usize], "{ggml:?}");
        assert_eq!(
            part.bytes.as_ref(),
            &full.bytes.as_ref()[a as usize * rb..(a + n) as usize * rb],
            "{ggml:?}"
        );
        let l = ld.linear(i as u32).unwrap();
        assert_eq!(
            (l.out_features() as u64, l.in_features() as u64),
            (n, cols),
            "{ggml:?}"
        );
        if ggml == konyok_core::GgmlType::F32 {
            let all: Vec<f32> = full
                .bytes
                .as_ref()
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let want = &all[(a * cols) as usize..((a + n) * cols) as usize];
            assert_eq!(ld.dense(i as u32, (n * cols) as usize).unwrap(), want);
        }
    }
}

#[test]
fn other_adapters_are_unsupported() {
    let (src, mut r) = resolved("qwen35", &tiny("qwen35", false));
    let (i, _, _) = matrix(&r, konyok_core::GgmlType::F32);
    r.weights[i].via = vec![Adapter::Transpose(true)];
    let mut ld = loader(src, r, NumericsProfile::F32);
    let e = ld.linear(i as u32).unwrap_err();
    assert_eq!(e.kind(), konyok_core::ErrorKind::Unsupported, "{e}");
}

#[test]
fn split_bias() {
    let (src, mut r) = resolved("qwen35", &tiny("qwen35", false));
    let (i, rows, _) = matrix(&r, konyok_core::GgmlType::F32);
    let (bi, len) = r
        .weights
        .iter()
        .enumerate()
        .find_map(|(j, b)| {
            let t = b.ty.as_ref()?;
            (t.shape.len() == 1 && t.shape[0] >= rows / 2 && t.ggml == konyok_core::GgmlType::F32)
                .then(|| (j, t.shape[0]))
        })
        .unwrap();
    let n = rows / 2;
    let whole = loader(src.clone(), r.clone(), NumericsProfile::F32)
        .dense(bi as u32, len as usize)
        .unwrap();
    r.weights[i].via = split(&[rows - n, n], 1);
    r.weights[bi].via = split(&[len - n, n], 1);
    let mut ld = loader(src, r, NumericsProfile::F32);
    let l = ld.linear_b(i as u32, Some(bi as u32)).unwrap();
    assert_eq!(l.out_features() as u64, n);
    let b: Vec<f32> = l.bias().unwrap().clone().into_data().try_to_vec().unwrap();
    assert_eq!(b, whole[(len - n) as usize..]);
    let p = ld.linear_b(i as u32, None).unwrap();
    assert!(p.bias().is_none());
    assert_eq!(p.out_features() as u64, n);
}
