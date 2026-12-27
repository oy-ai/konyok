// SPDX-License-Identifier: Apache-2.0

//! M1-45: `spec::effective` (§2.8).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::resolved::{Attached, Spec};
use konyok_mdf::schema::{SpecMode, SpecPatch};
use konyok_mdf::spec::effective;
use serde_json::json;

fn p(v: serde_json::Value) -> SpecPatch {
    serde_json::from_value(v).unwrap()
}
const NONE: Attached = Attached {
    mtp: false,
    drafter: false,
};
const BOTH: Attached = Attached {
    mtp: true,
    drafter: true,
};

#[test]
fn no_layers_is_the_default() {
    assert_eq!(effective(&[], &NONE).unwrap(), Spec::DEFAULT);
    assert_eq!(
        effective(&[SpecPatch::default()], &BOTH).unwrap(),
        Spec::DEFAULT
    );
}

#[test]
fn later_layers_override_the_fields_they_set() {
    let s = effective(
        &[
            p(json!({"mode": "ngram", "n_max": 5, "adaptive": true})),
            p(json!({"n_max": 2})),
            p(json!({"p_min": 0.25})),
        ],
        &NONE,
    )
    .unwrap();
    assert_eq!(
        s,
        Spec {
            mode: SpecMode::Ngram,
            n_max: 2,
            n_min: 1,
            adaptive: true,
            p_min: 0.25
        }
    );
}

#[test]
fn clamps() {
    let s = effective(
        &[p(
            json!({"mode": "ngram", "n_max": 99, "n_min": 50, "p_min": 3.0}),
        )],
        &NONE,
    )
    .unwrap();
    assert_eq!((s.n_max, s.n_min, s.p_min), (7, 7, 1.0));
    let s = effective(&[p(json!({"n_max": 2, "n_min": 0, "p_min": -1.0}))], &NONE).unwrap();
    assert_eq!((s.n_max, s.n_min, s.p_min), (2, 0, 0.0));
    let s = effective(&[p(json!({"n_min": 5}))], &NONE).unwrap();
    assert_eq!(
        (s.n_max, s.n_min),
        (3, 3),
        "n_min follows the default n_max"
    );
}

#[test]
fn non_finite_p_min() {
    let nan = SpecPatch {
        p_min: Some(f64::NAN),
        ..SpecPatch::default()
    };
    fails_with(effective(&[nan], &NONE), ErrorKind::InvalidInput, "p_min");
    let inf = SpecPatch {
        p_min: Some(f64::INFINITY),
        ..SpecPatch::default()
    };
    fails_with(effective(&[inf], &NONE), ErrorKind::InvalidInput, "p_min");
}

#[test]
fn a_mode_needs_a_loaded_source() {
    fails_with(
        effective(&[p(json!({"mode": "mtp"}))], &NONE),
        ErrorKind::InvalidInput,
        "mtp",
    );
    fails_with(
        effective(
            &[p(json!({"mode": "drafter"}))],
            &Attached {
                mtp: true,
                drafter: false,
            },
        ),
        ErrorKind::InvalidInput,
        "drafter",
    );
    assert_eq!(
        effective(
            &[p(json!({"mode": "mtp"}))],
            &Attached {
                mtp: true,
                drafter: false
            }
        )
        .unwrap()
        .mode,
        SpecMode::Mtp
    );
    assert_eq!(
        effective(&[p(json!({"mode": "ngram"}))], &NONE)
            .unwrap()
            .mode,
        SpecMode::Ngram
    );
}

#[test]
fn auto_prefers_drafter_then_mtp_then_ngram() {
    let auto = [p(json!({"mode": "auto"}))];
    assert_eq!(effective(&auto, &BOTH).unwrap().mode, SpecMode::Drafter);
    assert_eq!(
        effective(
            &auto,
            &Attached {
                mtp: true,
                drafter: false
            }
        )
        .unwrap()
        .mode,
        SpecMode::Mtp
    );
    assert_eq!(effective(&auto, &NONE).unwrap().mode, SpecMode::Ngram);
}

#[test]
fn a_request_can_turn_it_off() {
    let s = effective(
        &[
            p(json!({"mode": "auto", "n_max": 6})),
            p(json!({"mode": "off"})),
        ],
        &BOTH,
    )
    .unwrap();
    assert_eq!((s.mode, s.n_max), (SpecMode::Off, 6));
}

#[test]
fn declared_attachments() {
    let mut v = toy_json();
    v["attach"] = json!({"m": {"kind": "mtp", "src": {"self": true}}, "v": {"kind": "vision", "src": {"sibling": "mmproj-*.gguf"}}});
    assert_eq!(
        Attached::declared(&mdf(v)),
        Attached {
            mtp: true,
            drafter: false
        }
    );
}

#[test]
fn unknown_fields_are_refused_by_the_schema() {
    assert!(serde_json::from_value::<SpecPatch>(json!({"rerun": 1})).is_err());
    assert!(serde_json::from_value::<SpecPatch>(json!({"mode": "warp"})).is_err());
    let _ = effective(&[], &NONE).unwrap();
}
