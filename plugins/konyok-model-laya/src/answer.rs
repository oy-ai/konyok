// SPDX-License-Identifier: Apache-2.0
// Portions Copyright Convai Innovations (ported from laya 0.3.10, Apache-2.0; see this plugin's NOTICE)

//! Post-processing: a port of `laya.agent.Agent._decode_answers` with NumPy 2's dtype rules
//! (NEP 50): the option logits are float32, so `z = logits / t` divides in float32 (the Python float
//! `t` is cast down), softmax and the entropy confidence are float32 with NumPy's pairwise sums, the
//! expected score is float64 (an integer index array times `p` promotes), and every output is `round(float(x), 4)`.

use crate::py;
use crate::question::{Crit, Internal, QType};
use serde_json::{Map, Value, json};
use std::ops::{Add, AddAssign};

/// The unrounded values of one answer (also what golden comparisons read).
#[derive(Debug, Clone, PartialEq)]
pub struct Unrounded {
    pub probs: Vec<f32>,
    pub confidence: f64,
    pub act_probability: f64,
    pub score: Option<f64>,
    pub noul: Option<f64>,
}

/// NumPy's `pairwise_sum` (`n < 8`: in order; `n <= 128`: eight accumulators; else split in halves
/// at a multiple of 8). `Float::default()` is zero.
fn pairwise_sum<Float>(a: &[Float]) -> Float
where
    Float: Copy + Default + Add<Output = Float> + AddAssign,
{
    let n = a.len();
    if n < 8 {
        let mut res = Float::default();
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [Float::default(); 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i + 8 <= n {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// `np.sum` of a float32 array.
pub fn np_sum_f32(a: &[f32]) -> f32 {
    pairwise_sum(a)
}

/// `np.sum` of a float64 array.
pub fn np_sum_f64(a: &[f64]) -> f64 {
    pairwise_sum(a)
}

/// `confidence_from_probs(p, k)` (float32 throughout; `ent / math.log(k)` stays float32).
pub fn confidence_from_probs(p: &[f32], k: usize) -> f32 {
    if k < 2 {
        return 1.0;
    }
    let p = &p[..k.min(p.len())];
    let terms: Vec<f32> = p.iter().map(|&x| x * x.clamp(1e-12, 1.0).ln()).collect();
    let ent = -np_sum_f32(&terms);
    let c = 1.0f32 - ent / ((k as f64).ln() as f32);
    c.clamp(0.0, 1.0)
}

/// Unrounded answer values from one row's raw option logits and act probability.
pub fn unrounded(t: QType, logits: &[f32], act_p0: f32, temperature: f64) -> Unrounded {
    let k = logits.len();
    let ts = temperature as f32;
    let z: Vec<f32> = logits.iter().map(|&x| x / ts).collect();
    let m = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = z.iter().map(|&x| (x - m).exp()).collect();
    let s = np_sum_f32(&e);
    let probs: Vec<f32> = e.iter().map(|&x| x / s).collect();
    let confidence = f64::from(confidence_from_probs(&probs, k));
    let (score, noul) = match t {
        QType::Score => {
            let terms: Vec<f64> = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| i as f64 * f64::from(p))
                .collect();
            (Some(np_sum_f64(&terms)), None)
        }
        QType::Noul => (None, probs.get(1).map(|&p| f64::from(p))),
        QType::Choice => (None, None),
    };
    Unrounded {
        probs,
        confidence,
        act_probability: f64::from(act_p0),
        score,
        noul,
    }
}

fn r4(x: f64) -> f64 {
    py::round_ndigits(x, 4)
}

/// The answer object of one question (key order as the reference's dict literals). A choice is
/// `np.argmax`: the first maximum.
pub fn answer_json(q: &Internal, u: &Unrounded) -> Value {
    let action = json!({ "act_probability": r4(u.act_probability) });
    let conf = r4(u.confidence);
    match (&q.crit, q.t) {
        (Crit::Choice(items), _) => {
            let mut best = 0;
            for (i, &p) in u.probs.iter().enumerate() {
                if p > u.probs[best] {
                    best = i;
                }
            }
            let mut probs = Map::new();
            for ((key, _), &p) in items.iter().zip(&u.probs) {
                probs.insert(key.json_key.clone(), json!(r4(f64::from(p))));
            }
            let choice = items
                .get(best)
                .map(|(k, _)| k.value.clone())
                .unwrap_or(Value::Null);
            json!({
                "type": "choice",
                "choice": choice,
                "probabilities": probs,
                "confidence": conf,
                "action": action,
            })
        }
        (Crit::Score(levels), _) => {
            let mut legend = Map::new();
            for (i, c) in levels.iter().enumerate() {
                legend.insert(i.to_string(), c.clone());
            }
            let mut probs = Map::new();
            for (i, &p) in u.probs.iter().enumerate() {
                probs.insert(i.to_string(), json!(r4(f64::from(p))));
            }
            json!({
                "type": "score",
                "score": r4(u.score.unwrap_or(0.0)),
                "legend": legend,
                "probabilities": probs,
                "confidence": conf,
                "action": action,
            })
        }
        (Crit::Noul(_), _) => {
            let p1 = u.noul.unwrap_or(0.0);
            json!({
                "type": "noul",
                "noul": r4(p1),
                "confidence": r4(p1.max(1.0 - p1)),
                "action": action,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::question::to_internal;

    /// Fewer than 8 values are summed in order; blocked sums differ from a sequential fold in the
    /// last bits but agree closely.
    #[test]
    fn pairwise_sums_follow_numpy() {
        let v: Vec<f32> = (0..300).map(|i| 1.0 / (i as f32 + 1.0)).collect();
        assert_eq!(np_sum_f32(&v[..5]), v[..5].iter().fold(0.0, |a, b| a + b));
        assert!((np_sum_f32(&v) - v.iter().sum::<f32>()).abs() < 1e-5);
    }

    #[test]
    fn choice_score_noul_shapes() {
        let q = to_internal(&serde_json::json!({"type": "choice", "instructions": "i",
            "criteria": ["a", "b"]}))
        .unwrap();
        let u = unrounded(QType::Choice, &[1.0, 2.0], 0.75, 1.9063563346862793);
        let a = answer_json(&q, &u);
        assert_eq!(a["choice"], "b");
        let p = a["probabilities"].as_object().unwrap();
        assert!((p["a"].as_f64().unwrap() + p["b"].as_f64().unwrap() - 1.0).abs() <= 1e-4);
        assert_eq!(a["action"]["act_probability"], 0.75);
        let q = to_internal(&serde_json::json!({"type": "score", "instructions": "i",
            "criteria": ["lo", "mid", "hi"]}))
        .unwrap();
        let a = answer_json(&q, &unrounded(QType::Score, &[0.0, 0.0, 0.0], 0.5, 1.0));
        assert_eq!(a["score"], 1.0);
        assert_eq!(a["legend"]["2"], "hi");
        assert_eq!(a["confidence"], 0.0);
        let q = to_internal(&serde_json::json!({"type": "noul", "instructions": "i"})).unwrap();
        let a = answer_json(&q, &unrounded(QType::Noul, &[0.0, 0.0], 0.5, 1.0));
        assert_eq!(a["noul"], 0.5);
        assert_eq!(a["confidence"], 0.5);
        let one = unrounded(QType::Choice, &[4.0], 0.1, 1.0);
        assert_eq!(one.confidence, 1.0);
    }
}
