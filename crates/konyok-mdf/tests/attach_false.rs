// SPDX-License-Identifier: Apache-2.0

//! E8 / E7 ( §3.1): an override `attach.<name> = false` removes the attachment
//! (`mmproj = false`, `mtp = false` through 6S01's carrier), and a quirk that patches
//! `attach.<name>.…` skips when that attachment is absent or removed. Resolution is otherwise
//! unchanged.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_mdf::node::Node;
use konyok_mdf::schema::Patch;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn off(name: &str) -> Patch {
    Patch::Set {
        path: format!("attach.{name}"),
        to: Node::Bool(false),
    }
}

/// `models/<id>.mdf.yaml` resolved against `fixtures/headers/<header>.json` with `over`: the
/// document after overrides and quirks, the applied quirks, and whether `resolve` succeeds.
fn run(id: &str, header: &str, over: &[Patch]) -> (Node, Vec<String>, konyok_mdf::Resolved) {
    let lim = konyok_mdf::Limits::DEFAULT;
    let yaml = std::fs::read_to_string(root().join(format!("models/{id}.mdf.yaml"))).unwrap();
    let text =
        std::fs::read_to_string(root().join(format!("fixtures/headers/{header}.json"))).unwrap();
    let src = konyok_loader::header::from_json(&text).unwrap();
    let srcs = konyok_mdf::resolved::Sources::main(
        konyok_loader::WeightSource::metadata(&src).clone(),
        konyok_mdf::tensors::index(&src).unwrap(),
    );
    let main = srcs.0.get("main").unwrap();
    let (doc, applied) =
        konyok_mdf::resolve::document(konyok_mdf::yaml::parse(&yaml, &lim).unwrap(), main, over)
            .unwrap();
    let r = konyok_mdf::resolve::resolve(
        konyok_mdf::yaml::parse(&yaml, &lim).unwrap(),
        &srcs,
        over,
        &lim,
    )
    .unwrap_or_else(|e| panic!("{id} on {header}: {e}"));
    (doc, applied, r)
}

fn attach_names(doc: &Node) -> Vec<String> {
    let mdf = konyok_mdf::schema::from_node(doc).unwrap();
    mdf.attach.iter().map(|(k, _)| k.to_string()).collect()
}

#[test]
fn deepseek41_draft_false_removes_the_draft() {
    let (doc, _, _) = run("deepseek41", "deepseek-metal", &[]);
    assert!(attach_names(&doc).contains(&"draft".to_string()));
    let (doc, _, _) = run("deepseek41", "deepseek-metal", &[off("draft")]);
    let names = attach_names(&doc);
    assert!(!names.contains(&"draft".to_string()), "{names:?}");
    assert!(
        names.contains(&"vision".to_string()),
        "only the named attachment goes: {names:?}"
    );
}

#[test]
fn qwen4exp_mtp_false_skips_the_mtp_quirk() {
    let (_, applied, _) = run("qwen4exp", "qwen38fn-metal", &[]);
    assert!(applied.contains(&"mtp_sibling".to_string()), "{applied:?}");
    let (doc, applied, _) = run("qwen4exp", "qwen38fn-metal", &[off("mtp")]);
    assert!(!attach_names(&doc).contains(&"mtp".to_string()));
    assert!(
        !applied.contains(&"mtp_sibling".to_string()),
        "skipped, not applied: {applied:?}"
    );
}

#[test]
fn vision_false_removes_vision_or_is_a_no_op() {
    let (doc, _, _) = run("deepseek41", "deepseek-metal", &[off("vision")]);
    let names = attach_names(&doc);
    assert!(
        !names.contains(&"vision".to_string()) && names.contains(&"draft".to_string()),
        "{names:?}"
    );
    let (_, _, plain) = run("dory", "dory-metal", &[]);
    let (_, _, off_v) = run("dory", "dory-metal", &[off("vision")]);
    assert_eq!(
        plain.sha256, off_v.sha256,
        "removing an absent attachment changes nothing"
    );
}

#[test]
fn without_overrides_nothing_changes() {
    let (doc, _, _) = run("deepseek41", "deepseek-metal", &[]);
    assert_eq!(
        attach_names(&doc),
        vec!["draft".to_string(), "vision".to_string()]
    );
    let (doc, _, _) = run("qwen4exp", "qwen38fn-metal", &[]);
    assert_eq!(attach_names(&doc), vec!["mtp".to_string()]);
}
