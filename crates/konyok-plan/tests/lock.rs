// SPDX-License-Identifier: Apache-2.0

//! 6P00 / 6P01 ( §3.2): `plan.lock` v1 parse, render and the per-class step
//! check (W2-04's `lock::check`). Accept 6P01: `cargo test -p konyok-plan --test lock`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::TBucket;
use konyok_plan::lock::{ClassLock, Header, Lock, parse, render, text};

fn sample(steps_one: &str) -> String {
    format!(
        "engine 0.1.0\nmdf qwen35 {sha}\ndevice cpu\nconfig {cfg}\n\
         # a comment and a blank line are ignored\n\n\
         class one\n{steps_one}knob quant.gemv.depth 2\nknob exec.graph true\n\
         class many\nk_linear n0 Many\n",
        sha = "a".repeat(64),
        cfg = "b".repeat(64),
    )
}

#[test]
fn parses_header_classes_and_knobs() {
    let l = parse(&sample("k_linear n0 One\nk_add n1 One\n")).unwrap();
    assert_eq!(
        l.header,
        Header {
            engine: "0.1.0".into(),
            mdf: ("qwen35".into(), "a".repeat(64)),
            device: "cpu".into(),
            config: "b".repeat(64),
        }
    );
    assert_eq!(l.classes.len(), 2);
    assert_eq!(
        l.classes[0],
        ClassLock {
            class: "one".into(),
            steps: "k_linear n0 One\nk_add n1 One\n".into(),
            knobs: vec![
                ("quant.gemv.depth".into(), "2".into()),
                ("exec.graph".into(), "true".into()),
            ],
        }
    );
    assert_eq!(l.class("many").unwrap().steps, "k_linear n0 Many\n");
    assert!(l.class("verify").is_none());
}

#[test]
fn render_round_trips() {
    let l = parse(&sample("k_linear n0 One\n")).unwrap();
    let t = render(&l);
    assert!(t.starts_with("engine 0.1.0\nmdf qwen35 "), "{t}");
    assert_eq!(parse(&t).unwrap(), l);
    let empty = Lock::default();
    assert_eq!(parse(&render(&empty)).unwrap(), empty);
}

#[test]
fn bad_files_name_the_line() {
    let ok = sample("k_linear n0 One\n");
    for (bad, line) in [
        (ok.replacen("device cpu\n", "", 1), 3),
        (ok.replacen("mdf qwen35", "mdfx qwen35", 1), 2),
        (format!("{ok}class one\n"), 13),
        (ok.replacen("class one\n", "", 1), 7),
    ] {
        match parse(&bad) {
            Err(konyok_core::Error::InvalidInput(m)) => {
                assert!(m.contains(&format!("line {line}")), "{m}\n---\n{bad}");
            }
            r => panic!("want InvalidInput at line {line}, got {r:?}\n---\n{bad}"),
        }
    }
}

#[test]
fn check_class_runs_the_step_check() {
    let (g, p) = (ffn(), plan(ffn_singles(), TBucket::One));
    let t = format!(
        "engine 0.1.0\nmdf ffn {s}\ndevice cpu\nconfig {s}\nclass one\n{}",
        text(&p, &g),
        s = "c".repeat(64)
    );
    let l = parse(&t).unwrap();
    l.check_class("one", &p, &g).unwrap();
    let other = plan(ffn_singles(), TBucket::Many);
    let e = err_text(l.check_class("one", &other, &g));
    assert!(e.contains("step 0"), "{e}");
    let e = err_text(l.check_class("many", &p, &g));
    assert!(e.contains("many"), "{e}");
}
