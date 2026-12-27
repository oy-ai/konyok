// SPDX-License-Identifier: Apache-2.0

//! Acceptance (task server): seeded sampling matches llama.cpp-hh's own sampler chain on fixed
//! logits. The oracle is `golden/decode/sampler-chain.json`, written by `tools/sampler-golden`
//! (llama.cpp-hh `hh-r1-sg1` sampler objects: penalties → top_k → top_p → min_p → temp_ext →
//! dist(seed)). The logits are regenerated here bit for bit from the same xorshift64* stream.
//!
//! Pre-registered bar: for every step of every case the candidate array left before the draw has
//! the same size and the same ids in the same order (first 64 stored), every logit and probability
//! within 1e-6, and the drawn token is identical. Greedy (temperature 0) is checked as an exact
//! argmax with the lowest id on ties; llama.cpp's own pick on exact ties is the first maximum in its
//! unspecified `std::partial_sort` order, so there only "same logit" is required of it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_decode::{Sampler, SamplingParams, argmax};
use serde_json::Value;

struct Gen(u64);

impl Gen {
    fn next(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        self.0 = s;
        s.wrapping_mul(2685821657736338717)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 * (1.0f32 / 16777216.0f32) * 2.0f32 - 1.0f32
    }
}

fn f(v: &Value) -> f32 {
    match v {
        Value::String(s) if s == "-inf" => f32::NEG_INFINITY,
        Value::String(s) if s == "inf" => f32::INFINITY,
        v => v.as_f64().unwrap() as f32,
    }
}

fn golden() -> Value {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../golden/decode/sampler-chain.json"
    );
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn close(a: f32, b: f32) -> bool {
    (a == b) || (a - b).abs() <= 1e-6
}

#[test]
fn seeded_chain_matches_llama_cpp() {
    let g = golden();
    let mut checked = 0;
    let mut tie_differs = 0;
    for c in g["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let vocab = c["vocab"].as_u64().unwrap() as usize;
        let scale = f(&c["scale"]);
        let boost = f(&c["boost"]);
        let quant = c["quantize"].as_i64().unwrap();
        let params = SamplingParams {
            temperature: f(&c["temp"]),
            top_k: c["top_k"].as_i64().unwrap() as i32,
            top_p: f(&c["top_p"]),
            min_p: f(&c["min_p"]),
            repeat_penalty: f(&c["penalty_repeat"]),
            repeat_last_n: c["penalty_last_n"].as_i64().unwrap() as i32,
            frequency_penalty: f(&c["penalty_freq"]),
            presence_penalty: f(&c["penalty_present"]),
            seed: Some(c["seed"].as_u64().unwrap() as u32),
            ..Default::default()
        };
        let mut rng = Gen(c["gen_seed"]
            .as_u64()
            .unwrap()
            .wrapping_mul(0x9E3779B97F4A7C15)
            .wrapping_add(1));
        let history: Vec<u32> = (0..c["history"].as_array().unwrap().len())
            .map(|_| (rng.next() % (vocab as u64 / 10)) as u32)
            .collect();
        let want_hist: Vec<u32> = c["history"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(history, want_hist, "{name}: generator out of step");
        let mut s = Sampler::new(params.clone(), &history).unwrap();
        for (step, o) in c["out"].as_array().unwrap().iter().enumerate() {
            let logits: Vec<f32> = (0..vocab)
                .map(|i| {
                    let mut v = rng.unit() * scale;
                    if i % 7 == 3 {
                        v += boost;
                    }
                    if quant > 0 {
                        v = (v * quant as f32).round() / quant as f32;
                    }
                    v
                })
                .collect();
            let want_sel = o["selected"].as_u64().unwrap() as u32;
            let cands = s.run_chain(&logits, None).unwrap();
            let got_sel = cands.data[cands.selected.unwrap()].id;
            let at = format!("{name} step {step}");
            if params.temperature <= 0.0 {
                assert_eq!(Some(got_sel), argmax(&logits), "{at}");
                assert_eq!(
                    logits[got_sel as usize], logits[want_sel as usize],
                    "{at}: llama.cpp's greedy pick is not a maximum"
                );
                if got_sel != want_sel {
                    tie_differs += 1;
                }
            } else {
                assert_eq!(
                    cands.len() as u64,
                    o["size"].as_u64().unwrap(),
                    "{at}: size"
                );
                assert_eq!(cands.sorted, o["sorted"].as_bool().unwrap(), "{at}: sorted");
                for (i, w) in o["cands"].as_array().unwrap().iter().enumerate() {
                    let d = cands.data[i];
                    assert_eq!(d.id as u64, w[0].as_u64().unwrap(), "{at}: id at {i}");
                    assert!(
                        close(d.logit, f(&w[1])),
                        "{at}: logit at {i}: {} vs {}",
                        d.logit,
                        f(&w[1])
                    );
                    assert!(
                        close(d.p, f(&w[2])),
                        "{at}: p at {i}: {} vs {}",
                        d.p,
                        f(&w[2])
                    );
                }
                assert_eq!(got_sel, want_sel, "{at}: drawn token");
            }
            s.accept(got_sel);
            checked += 1;
        }
    }
    assert_eq!(checked, 172);
    assert!(tie_differs > 0, "greedy_ties produced no tie");
}
