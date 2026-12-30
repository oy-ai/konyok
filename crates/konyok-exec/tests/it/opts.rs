// SPDX-License-Identifier: Apache-2.0

//! W2-19: `[model.options.extra]` → `Opts`.

#![cfg(target_vendor = "apple")]

use konyok_exec::plan::opts::{AUTO_SLOTS, Drafter, HEAD_DRAFTS, Opts};
use konyok_graph::LoadOptions;
use konyok_mdf::resolved::Spec;
use konyok_mdf::schema::SpecMode;
use serde_json::json;

fn of(extra: serde_json::Value) -> konyok_core::Result<Opts> {
    Opts::of(&LoadOptions {
        n_ctx: 4096,
        extra,
        ..LoadOptions::default()
    })
}

#[test]
fn defaults() {
    let o = of(json!({})).unwrap();
    assert_eq!(o.n_ctx, 4096);
    assert!(o.ubatch > 0);
    assert_eq!(o.drafter, Drafter::Model);
    assert_eq!(o.mtp_file, None);
    assert!(o.mtp, "a model drafts from its head");
    assert!(!of(json!({"mtp": false})).unwrap().mtp);
    let exact = of(json!({"fast": false})).unwrap();
    assert!(!exact.mtp, "exact products: no head is loaded unasked");
    assert!(of(json!({"fast": false, "mtp": true})).unwrap().mtp);
    assert!(!o.encode_ahead, "encode-ahead is opt-in");
    assert!(of(json!({"encode_ahead": true})).unwrap().encode_ahead);
    assert_eq!(
        (o.mmproj.clone(), o.draft_model.clone(), o.mem_budget),
        (None, None, None)
    );
}

#[test]
fn values() {
    let o = of(json!({
        "ubatch": 256, "drafter": "both", "dspark": "/m/dspark.gguf", "mtp": false,
        "mmproj": "/m/mmproj.gguf", "image_max_tokens": 1024, "mem_budget": 1_000_000_000u64,
        "elastic": true, "keepalive_ms": 500, "ple_prewarm": true, "residency": false
    }))
    .unwrap();
    assert_eq!(o.ubatch, 256);
    assert_eq!(o.drafter, Drafter::Both);
    assert_eq!(
        o.draft_model.as_deref(),
        Some(std::path::Path::new("/m/dspark.gguf"))
    );
    assert!(!o.mtp);
    assert_eq!(
        o.mmproj.as_deref(),
        Some(std::path::Path::new("/m/mmproj.gguf"))
    );
    assert_eq!(o.image_max_tokens, 1024);
    assert_eq!(o.mem_budget, Some(1_000_000_000));
    assert!(o.elastic && o.ple_prewarm && !o.residency);
    assert_eq!(o.keepalive_ms, 500);
    assert_eq!(
        of(json!({"drafter": "ngram"})).unwrap().drafter,
        Drafter::Ngram
    );
}

/// Rounded products are allowed unless the model's `fast = false`.
#[test]
fn fast() {
    assert!(!of(json!({})).unwrap().exact);
    assert!(!of(json!({"fast": true})).unwrap().exact);
    assert!(of(json!({"fast": false})).unwrap().exact);
    assert!(of(json!({"fast": "no"})).is_err());
    assert_eq!(of(json!({})).unwrap().exact_layers, 0);
    assert_eq!(of(json!({"exact_layers": 4})).unwrap().exact_layers, 4);
}

/// `(slots, auto_slots, pool_ctx)`.
#[test]
fn slots() {
    let slots = |extra| {
        let o = of(extra).unwrap();
        (o.slots, o.auto_slots, o.pool_ctx)
    };
    let most = (AUTO_SLOTS, true, AUTO_SLOTS * 4096);
    assert_eq!(AUTO_SLOTS, 8, "the rows of one decode call");
    assert_eq!(slots(json!({})), most);
    assert_eq!(slots(json!({"slots": null})), most);
    assert_eq!(slots(json!({"slots": "auto"})), most);
    assert_eq!(slots(json!({"max_slots": 3})), (3, true, 3 * 4096));
    assert_eq!(slots(json!({"max_slots": 0})), (1, true, 4096));
    assert_eq!(slots(json!({"slots": 6})), (6, false, 6 * 4096));
    assert_eq!(slots(json!({"slots": 0})), (1, false, 4096));
    assert_eq!(
        slots(json!({"slots": 2, "max_slots": 5, "pool_ctx": 5000})),
        (2, false, 5000)
    );
    assert_eq!(slots(json!({"mem_budget": "24G"})), (1, false, 4096));
    for bad in [json!({"slots": "many"}), json!({"slots": -1})] {
        assert!(of(bad).unwrap_err().to_string().contains("slots"));
    }
}

#[test]
fn an_mtp_head_from_its_own_file() {
    let o = of(json!({"mtp": "/m/head.gguf", "draft_max": 9})).unwrap();
    assert!(o.mtp);
    assert_eq!(
        o.mtp_file.as_deref(),
        Some(std::path::Path::new("/m/head.gguf"))
    );
    assert_eq!(o.draft_max, Some(7));
    let unused = of(json!({"mtp": "/m/head.gguf", "drafter": "none"})).unwrap();
    assert_eq!((unused.mtp, unused.mtp_file), (false, None));
    for bad in [json!({"mtp": 1}), json!({"mtp": ""})] {
        assert!(of(bad.clone()).is_err(), "{bad}");
    }
}

#[test]
fn an_open_head_drafts_unless_the_row_says_otherwise() {
    let served = |extra, policy, head| of(extra).unwrap().speculation(policy, head);
    let off = Spec {
        mode: SpecMode::Off,
        ..Spec::DEFAULT
    };
    for mode in [
        SpecMode::Off,
        SpecMode::Mtp,
        SpecMode::Drafter,
        SpecMode::Auto,
    ] {
        let policy = Spec {
            mode,
            ..Spec::DEFAULT
        };
        let head = served(json!({}), policy, true).unwrap();
        assert_eq!(head.mode, SpecMode::Mtp, "{mode:?}");
        assert_eq!(served(json!({}), policy, false), None, "{mode:?}");
        assert_eq!(served(json!({"mtp": false}), policy, true), None);
    }
    let auto = served(json!({"drafter": "auto"}), off, true).unwrap();
    assert_eq!(auto.mode, SpecMode::Mtp);
    assert!(auto.adaptive);
    assert_eq!(auto.n_max, HEAD_DRAFTS, "a request alone");
    assert_eq!(served(json!({"drafter": "auto"}), off, false), None);
    assert_eq!(served(json!({"drafter": "none"}), off, true), None);
    let more = served(json!({"mtp": true, "draft_max": 3}), off, true).unwrap();
    assert_eq!(more.n_max, 3);
    let few = served(json!({"mtp": true, "draft_max": 1}), off, true).unwrap();
    assert_eq!(few.n_max, 1);
    assert!(few.n_min <= 1);
    let lookup = Spec {
        mode: SpecMode::Ngram,
        ..Spec::DEFAULT
    };
    assert_eq!(served(json!({}), lookup, false), None);
    let looked_up = served(json!({"drafter": "auto"}), lookup, false).unwrap();
    assert_eq!(looked_up.mode, SpecMode::Ngram);
}

/// Without room for the states of a second draft it is one, unless `draft_max` asks for more.
#[test]
fn no_room_means_one_draft() {
    let off = Spec {
        mode: SpecMode::Off,
        ..Spec::DEFAULT
    };
    let most = |extra, one_draft| {
        let options = Opts {
            one_draft,
            ..of(extra).unwrap()
        };
        options.speculation(off, true).unwrap().n_max
    };
    assert_eq!(most(json!({"slots": 64}), false), HEAD_DRAFTS);
    assert_eq!(most(json!({"slots": 64}), true), 1);
    assert_eq!(most(json!({"draft_max": 3}), true), 3);
}

/// In a call with others a request gets one draft unless a setting or the model definition says more.
#[test]
fn a_shared_call_has_one_draft_for_each_request() {
    let shared = |extra, policy| of(extra).unwrap().shared_drafts(policy);
    let off = Spec {
        mode: SpecMode::Off,
        ..Spec::DEFAULT
    };
    let policy = Spec {
        mode: SpecMode::Mtp,
        n_max: 2,
        ..Spec::DEFAULT
    };
    assert_eq!(shared(json!({}), off), 1);
    assert_eq!(shared(json!({}), policy), 2);
    assert_eq!(shared(json!({"draft_max": 3}), off), 3);
    assert_eq!(shared(json!({"draft_max": 1}), policy), 1);
}

#[test]
fn refusals() {
    for bad in [
        json!({"drafter": "maybe"}),
        json!({"ubatch": 0}),
        json!({"ubatch": "x"}),
    ] {
        let e = of(bad.clone()).unwrap_err().to_string();
        assert!(e.contains("drafter") || e.contains("ubatch"), "{bad}: {e}");
    }
}
