// SPDX-License-Identifier: Apache-2.0

//! Building a plan is deterministic: the `plan.lock` step text (`konyok_plan::lock::text`) of every
//! M3 row and call class is the same from two fresh builds. The classes are those the row's recorded
//! calls (`calls.jsonl`) reach. Building a plan does not need the fragments: a call's emit error is
//! ignored here, the trace tests report it.

#![cfg(target_vendor = "apple")]

use crate::m3;

use konyok_exec::plan::CallKind;
use konyok_exec::plan::enc_trace::TraceEnc;

/// The lock text of `row` from one fresh build.
fn lock_text(row: &str) -> String {
    m3::link();
    let rw = m3::row(row);
    let mut m = rw.model();
    for c in rw.own() {
        let k = if c.kind == "embd" {
            CallKind::Embd
        } else {
            CallKind::Tokens
        };
        for st in rw.steps(c) {
            let mut e = TraceEnc::new(st, None);
            let _ = m.emit(k, &mut e);
        }
    }
    assert!(!m.plans().is_empty(), "{row}: no plan built");
    m.plans()
        .iter()
        .map(|p| format!("class {:?}\n{}", p.class, konyok_plan::lock::text(p, &rw.g)))
        .collect()
}

fn check(row: &str) {
    let a = lock_text(row);
    assert_eq!(
        a,
        lock_text(row),
        "{row}: the lock text differs between two builds"
    );
}

#[test]
fn ds_t4() {
    check("ds-t4");
}

#[test]
fn ds_t4_dsp() {
    check("ds-t4-dsp");
}

#[test]
fn ds_t4_v() {
    check("ds-t4-v");
}

#[test]
fn q38_t8() {
    check("q38-t8");
}

#[test]
fn q4_t8() {
    check("q4-t8");
}

#[test]
fn q4d_t8() {
    check("q4d-t8");
}

#[test]
fn hy_t4() {
    check("hy-t4");
}
