// SPDX-License-Identifier: Apache-2.0
// Portions Copyright Convai Innovations (ported from laya 0.3.10, Apache-2.0; see this plugin's NOTICE)

//! Temperature calibration (`rl_agent_config.json`), ported from `laya.agent.Agent.__init__` and
//! `_decode_answers`: per question `temperature_by_options["<type>:<k bucket>"]` (buckets `2`, `3-5`,
//! `6-10`, `11+`) else `temperature[type]`, every value passed through `clamp_temperature` (non-numbers
//! and non-finite values -> 1.0, else clamped to [0.5, 5.0]). The multilingual checkpoint ships
//! all-1.0 and no buckets; the english one's `choice:11+ = 0.1006` is clamped to 0.5.

use crate::question::QType;
use serde_json::Value;
use std::collections::BTreeMap;

/// `TEMP_MIN`, `TEMP_MAX`.
pub const T_MIN: f64 = 0.5;
pub const T_MAX: f64 = 5.0;

/// The bucket label for `k` options (`temp_bucket`'s size part).
pub fn bucket(k: usize) -> &'static str {
    match k {
        0..=2 => "2",
        3..=5 => "3-5",
        6..=10 => "6-10",
        _ => "11+",
    }
}

/// `clamp_temperature(t)`: `float(t)` (JSON numbers, numeric strings, booleans), 1.0 when that
/// fails or is not finite, else confined to [0.5, 5.0].
pub fn clamp_temperature(t: &Value) -> f64 {
    let x = match t {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => crate::py::strip(s).parse::<f64>().ok(),
        _ => None,
    };
    match x {
        Some(x) if x.is_finite() => x.clamp(T_MIN, T_MAX),
        _ => 1.0,
    }
}

/// The applied (clamped) temperatures of one checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    /// Per type (`choice`, `score`, `noul`).
    pub temperature: [f64; 3],
    /// `"<type>:<bucket>" -> t`.
    pub by_options: BTreeMap<String, f64>,
}

impl Default for Calibration {
    fn default() -> Self {
        Calibration {
            temperature: [1.0; 3],
            by_options: BTreeMap::new(),
        }
    }
}

impl Calibration {
    /// From the parsed `rl_agent_config.json` (`temperature` defaults to `[1, 1, 1]`).
    pub fn from_config(cfg: &Value) -> Calibration {
        let mut c = Calibration::default();
        if let Some(Value::Array(ts)) = cfg.get("temperature") {
            for (i, t) in ts.iter().take(3).enumerate() {
                c.temperature[i] = clamp_temperature(t);
            }
        }
        if let Some(Value::Object(m)) = cfg.get("temperature_by_options") {
            for (k, v) in m {
                c.by_options.insert(k.clone(), clamp_temperature(v));
            }
        }
        c
    }

    /// The temperature applied to a question of type `t` with `k` options.
    pub fn for_question(&self, t: QType, k: usize) -> f64 {
        let key = format!("{}:{}", t.name(), bucket(k));
        self.by_options
            .get(&key)
            .copied()
            .unwrap_or(self.temperature[t.index()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn buckets() {
        assert_eq!(bucket(1), "2");
        assert_eq!(bucket(2), "2");
        assert_eq!(bucket(4), "3-5");
        assert_eq!(bucket(10), "6-10");
        assert_eq!(bucket(11), "11+");
    }

    #[test]
    fn english_config_lookup_and_clamp() {
        let c = Calibration::from_config(&json!({
            "temperature": [1.6369030475616455, 1.2514300346374512, 1.983399510383606],
            "temperature_by_options": {"choice:3-5": 1.7601518630981445, "choice:11+": 0.10058280825614929,
                                       "noul:2": 1.983399510383606}
        }));
        assert_eq!(c.for_question(QType::Choice, 12), 0.5);
        assert_eq!(c.for_question(QType::Choice, 4), 1.7601518630981445);
        assert_eq!(c.for_question(QType::Choice, 2), 1.6369030475616455);
        assert_eq!(c.for_question(QType::Score, 7), 1.2514300346374512);
        assert_eq!(clamp_temperature(&json!("x")), 1.0);
        assert_eq!(clamp_temperature(&json!(9)), 5.0);
        assert_eq!(
            Calibration::from_config(&json!({})).for_question(QType::Noul, 2),
            1.0
        );
    }
}
