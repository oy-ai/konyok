// SPDX-License-Identifier: Apache-2.0

//! 6P02 / 6P07: `lock::pick` over the compiled-in locks (`konyok_mdf::LockRegistry`). This test binary
//! registers its own: a well-formed `qwen3.cpu` lock of another MDF sha256 and an unparsable
//! `toyllama.cpu`. A lookup with no candidate or no match is `None`; a bad candidate is an error,
//! never read as "no lock matched".

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_exec::lock::pick;
use konyok_mdf::BuiltinLock;

konyok_core::register!(
    konyok_mdf::LockRegistry,
    BuiltinLock {
        id: "qwen3.cpu",
        text: "engine 0.1.0\nmdf qwen3 0000000000000000000000000000000000000000000000000000000000000000\ndevice cpu\nconfig 0000000000000000000000000000000000000000000000000000000000000000\nclass one\nk_embed tok_embd One\n",
    }
);
konyok_core::register!(
    konyok_mdf::LockRegistry,
    BuiltinLock {
        id: "toyllama.cpu",
        text: "garbage",
    }
);

#[test]
fn a_lookup_without_a_match_is_none() {
    let (_, r) = resolved("qwen3", &tiny("qwen3", false));
    assert!(pick(&r, "cpu").unwrap().is_none());
    assert!(pick(&r, "metal").unwrap().is_none());
}

#[test]
fn a_bad_candidate_is_an_error_naming_it() {
    let (_, r) = resolved("toyllama", &tiny("toyllama", false));
    match pick(&r, "cpu") {
        Err(konyok_core::Error::InvalidInput(m)) => assert!(m.contains("toyllama.cpu"), "{m}"),
        o => panic!("an unparsable lock must be an error: {o:?}"),
    }
}
