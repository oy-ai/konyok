// SPDX-License-Identifier: Apache-2.0

//! Task B15-sample (T-B, H): brick `sample`; accept `cargo test -p konyok-bricks --test b_sample`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a[T,V] → ids[T]. Attrs: `temperature` ≥ 0 (default 1); `top_k` ≥ 0 (default 0 = off);
//! `top_p` in (0, 1] (default 1); `seed` 0..=u32::MAX (default 0). Eval: one
//! `konyok_decode::sampler::Sampler::new(SamplingParams { temperature, top_k, top_p, seed: Some(seed),
//! ..default }, &[])` per call; row r → `sample(row, None)?.id`, rows in order.
//! Reference: konyok-graph `DeviceSampling`.

use crate::attr::{bad, f32s, int, kinds, num, only, row};
use crate::attr::prelude::*;
use konyok_decode::sampler::{Sampler, SamplingParams};

#[derive(Debug)]
pub struct Sample;

impl Plugin for Sample {
    fn id(&self) -> &'static str {
        "sample"
    }
}

/// The attrs as llama.cpp-style sampling params (the refusals of `infer` live here).
fn params(a: &Attrs) -> Result<SamplingParams> {
    only(a, &["temperature", "top_k", "top_p", "seed"])?;
    let temperature = num(a, "temperature")?.unwrap_or(1.0);
    if temperature < 0.0 {
        return Err(bad("sample: temperature must be >= 0"));
    }
    let top_p = num(a, "top_p")?.unwrap_or(1.0);
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(bad("sample: top_p must be in (0, 1]"));
    }
    let top_k = int(a, "top_k", 0, i64::from(i32::MAX))?.unwrap_or(0);
    let seed = int(a, "seed", 0, i64::from(u32::MAX))?.unwrap_or(0);
    Ok(SamplingParams {
        temperature: temperature as f32,
        top_k: top_k as i32,
        top_p: top_p as f32,
        seed: Some(seed as u32),
        ..SamplingParams::default()
    })
}

impl Brick for Sample {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        params(a)?;
        kinds("sample", ins, &[VKind::Act])?;
        if row(&ins[0])?.len() != 1 {
            return Err(bad("sample: a must be [T, V]"));
        }
        Ok(Sig {
            outs: vec![VTy::new(VKind::Ids, &[Dim::T])],
            weights: vec![],
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let _ = (w, st, seqs);
        let [x] = ins else {
            return Err(bad("sample: want one input"));
        };
        let (shape, data) = f32s(x)?;
        let &[t, v] = shape else {
            return Err(bad("sample: a must be [T, V]"));
        };
        if v == 0 || data.len() != t * v {
            return Err(bad("sample: a must be [T, V] with V > 0"));
        }
        let mut sm = Sampler::new(params(a)?, &[])?;
        let ids = data
            .chunks(v)
            .map(|r| sm.sample(r, None).map(|s| s.id))
            .collect::<Result<Vec<_>>>()?;
        Ok(vec![HostVal::U32 {
            shape: vec![t],
            data: ids,
        }])
    }
}

konyok_core::register!(BrickRegistry, Sample);
