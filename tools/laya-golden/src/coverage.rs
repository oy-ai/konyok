// SPDX-License-Identifier: Apache-2.0

//! Category coverage of the corpus: the counts the acceptance test checks (task golden-laya).
//!
//! Tags come from the generator (`py/gen_cases.py`); the checkpoint and HTTP status counts come from the
//! *recorded* replies, and truncation is checked on the recorded token ids, so a category only counts when the
//! reference really exercised it.

use crate::{Case, QType};
use std::collections::BTreeMap;

/// Minimum number of corpus cases.
pub const MIN_CASES: usize = 300;

/// Minimum cases per generator tag.
pub const REQUIRED_TAGS: &[(&str, usize)] = &[
    ("lang_en", 20),
    ("lang_ru", 20),
    ("lang_cs", 20),
    ("lang_mixed", 5),
    ("choice", 20),
    ("score", 20),
    ("noul", 20),
    ("opts_1", 5),
    ("opts_11plus", 10),
    ("multi_question", 5),
    ("state_str", 20),
    ("state_dict", 10),
    ("state_list", 10),
    ("trunc_512", 5),
    ("trunc_1024", 5),
    ("mask_in_text", 5),
    ("empty", 5),
    ("emoji", 5),
    ("mixed_script", 5),
    ("explicit_model", 5),
    ("harness", 30),
    ("err_400", 3),
    ("err_401", 3),
    ("err_422", 5),
];

/// Minimum cases per tag pair (question type x option count).
pub const REQUIRED_PAIRS: &[(&str, &str, usize)] = &[
    ("choice", "opts_1", 3),
    ("score", "opts_1", 3),
    ("choice", "opts_11plus", 3),
    ("score", "opts_11plus", 3),
];

/// Minimum cases per routed checkpoint (from the live replies).
pub const REQUIRED_CHECKPOINTS: &[(&str, usize)] = &[("english", 50), ("multilingual", 50)];

/// Minimum cases per recorded live HTTP status.
pub const REQUIRED_STATUSES: &[(u16, usize)] = &[(200, 250), (400, 3), (401, 3), (422, 5)];

/// Minimum cases with a row actually cut at the checkpoint's `max_len` (512 english, 1024 multilingual).
pub const REQUIRED_TRUNCATED: &[(&str, usize, usize)] =
    &[("english", 512, 5), ("multilingual", 1024, 5)];

/// Every count the acceptance checks, in one place.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Coverage {
    pub cases: usize,
    pub tags: BTreeMap<String, usize>,
    pub pairs: BTreeMap<(String, String), usize>,
    pub checkpoints: BTreeMap<String, usize>,
    pub statuses: BTreeMap<u16, usize>,
    /// (checkpoint, max_len) -> cases with at least one row of exactly max_len tokens.
    pub truncated: BTreeMap<(String, usize), usize>,
    /// Question rows per (checkpoint, type) in successful cases.
    pub rows: BTreeMap<(String, String), usize>,
}

/// Count everything.
pub fn coverage(cases: &[Case]) -> Coverage {
    let mut c = Coverage {
        cases: cases.len(),
        ..Coverage::default()
    };
    for case in cases {
        for t in &case.tags {
            *c.tags.entry(t.clone()).or_default() += 1;
        }
        for (a, b, _) in REQUIRED_PAIRS {
            if case.has_tag(a) && case.has_tag(b) {
                *c.pairs.entry((a.to_string(), b.to_string())).or_default() += 1;
            }
        }
        *c.statuses.entry(case.live.status).or_default() += 1;
        if let Some(ck) = &case.checkpoint {
            *c.checkpoints.entry(ck.clone()).or_default() += 1;
            for (name, max_len, _) in REQUIRED_TRUNCATED {
                if ck == name && case.image.rows.iter().any(|r| r.ids.len() == *max_len) {
                    *c.truncated.entry((ck.clone(), *max_len)).or_default() += 1;
                }
            }
            for r in &case.image.rows {
                let qt = match r.qtype {
                    QType::Choice => "choice",
                    QType::Score => "score",
                    QType::Noul => "noul",
                };
                *c.rows.entry((ck.clone(), qt.to_string())).or_default() += 1;
            }
        }
    }
    c
}

/// Every requirement the coverage misses (empty = acceptance met).
pub fn violations(c: &Coverage) -> Vec<String> {
    let mut v = Vec::new();
    if c.cases < MIN_CASES {
        v.push(format!("{} cases < {MIN_CASES}", c.cases));
    }
    for (tag, min) in REQUIRED_TAGS {
        let n = c.tags.get(*tag).copied().unwrap_or(0);
        if n < *min {
            v.push(format!("tag {tag}: {n} < {min}"));
        }
    }
    for (a, b, min) in REQUIRED_PAIRS {
        let n = c
            .pairs
            .get(&(a.to_string(), b.to_string()))
            .copied()
            .unwrap_or(0);
        if n < *min {
            v.push(format!("{a} x {b}: {n} < {min}"));
        }
    }
    for (ck, min) in REQUIRED_CHECKPOINTS {
        let n = c.checkpoints.get(*ck).copied().unwrap_or(0);
        if n < *min {
            v.push(format!("checkpoint {ck}: {n} < {min}"));
        }
        for qt in ["choice", "score", "noul"] {
            if c.rows
                .get(&(ck.to_string(), qt.to_string()))
                .copied()
                .unwrap_or(0)
                == 0
            {
                v.push(format!("checkpoint {ck}: no {qt} rows"));
            }
        }
    }
    for (status, min) in REQUIRED_STATUSES {
        let n = c.statuses.get(status).copied().unwrap_or(0);
        if n < *min {
            v.push(format!("live status {status}: {n} < {min}"));
        }
    }
    for (ck, len, min) in REQUIRED_TRUNCATED {
        let n = c
            .truncated
            .get(&(ck.to_string(), *len))
            .copied()
            .unwrap_or(0);
        if n < *min {
            v.push(format!("{ck} rows cut at {len}: {n} < {min}"));
        }
    }
    v
}
