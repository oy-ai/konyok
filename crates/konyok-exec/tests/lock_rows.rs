// SPDX-License-Identifier: Apache-2.0

//! W7-10 ( §3.9): the `plan.lock` step text (`konyok_plan::lock::text`, W2-03) of
//! every M3 row and call class is stable across two builds and equals
//! `fixtures/m3/<row>/plan.lock`. The classes are those the row's recorded calls
//! (`calls.jsonl`) reach; per class: a `class <CallClass:?>` line, then its step lines; classes in
//! the order the calls first build them (`PlanModel::plans`). Building a plan does not need the
//! fragments: a call's emit error (an open stub) is ignored here, oracle (b) reports it.
//!
//! The fixture is blessed once by the manager (O): `KONYOK_M3_BLESS=1 cargo test -p konyok-exec --test
//! lock_rows` writes the missing `plan.lock` files and still fails (review the text, commit it
//! under `fixtures/m3/`, run again). Without a fixture the test fails naming the file.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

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
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/m3")
        .join(row)
        .join("plan.lock");
    match std::fs::read_to_string(&p) {
        Ok(want) => assert_eq!(a, want, "{row}: plan.lock differs from {}", p.display()),
        Err(_) => {
            if std::env::var_os("KONYOK_M3_BLESS").is_some() {
                std::fs::write(&p, &a).unwrap();
            }
            panic!(
                "{row}: no fixture {} (KONYOK_M3_BLESS=1 writes it)",
                p.display()
            );
        }
    }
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
