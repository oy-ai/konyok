// SPDX-License-Identifier: Apache-2.0

//! 6P00 / 6P07 ( §3.2): `lock::pick_from` chooses the built-in lock of a
//! model by MDF sha256, device class and config sha256. Accept 6P07: `cargo test -p konyok-exec --test
//! lock`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_exec::lock::pick_from;

fn lock(id: &str, sha: &str, device: &str, config: &str, step: &str) -> String {
    format!("engine 0.1.0\nmdf {id} {sha}\ndevice {device}\nconfig {config}\nclass one\n{step}\n")
}

#[test]
fn picks_the_matching_lock() {
    let (_, r) = resolved("toyllama", &tiny("toyllama", false));
    let cfg = "c".repeat(64);
    let good = lock(&r.id, &r.sha256, "cpu", &cfg, "k_embed tok_embd One");
    let other_dev = lock(&r.id, &r.sha256, "metal", &cfg, "k_embed tok_embd One");
    let other_sha = lock(&r.id, &"0".repeat(64), "cpu", &cfg, "k_embed tok_embd One");
    let other_cfg = lock(
        &r.id,
        &r.sha256,
        "cpu",
        &"d".repeat(64),
        "k_embed tok_embd One",
    );
    let texts = [
        other_dev.as_str(),
        good.as_str(),
        other_sha.as_str(),
        other_cfg.as_str(),
    ];
    let l = pick_from(&texts, &r, "cpu", &cfg)
        .unwrap()
        .expect("the matching lock");
    assert_eq!(l.header.device, "cpu");
    assert_eq!(l.header.mdf, (r.id.clone(), r.sha256.clone()));
    assert_eq!(l.class("one").unwrap().steps, "k_embed tok_embd One\n");
}

#[test]
fn none_matches() {
    let (_, r) = resolved("toyllama", &tiny("toyllama", false));
    let other = lock(
        &r.id,
        &"0".repeat(64),
        "cpu",
        &"c".repeat(64),
        "k_embed tok_embd One",
    );
    assert!(
        pick_from(&[other.as_str()], &r, "cpu", &"c".repeat(64))
            .unwrap()
            .is_none()
    );
    assert!(
        pick_from(&[], &r, "cpu", &"c".repeat(64))
            .unwrap()
            .is_none()
    );
}

#[test]
fn two_matches_and_a_bad_text_are_errors() {
    let (_, r) = resolved("toyllama", &tiny("toyllama", false));
    let cfg = "c".repeat(64);
    let a = lock(&r.id, &r.sha256, "cpu", &cfg, "k_embed tok_embd One");
    match pick_from(&[a.as_str(), a.as_str()], &r, "cpu", &cfg) {
        Err(konyok_core::Error::InvalidInput(m)) => {
            assert!(m.contains('0') && m.contains('1'), "{m}")
        }
        o => panic!("two matches: {o:?}"),
    }
    assert!(pick_from(&["garbage"], &r, "cpu", &cfg).is_err());
}
