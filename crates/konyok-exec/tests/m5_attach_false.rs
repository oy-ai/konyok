// SPDX-License-Identifier: Apache-2.0

//! 5E06 follow-up (, 2026-12-09): an override `attach.<name> = false` on a COMPOSE
//! document removes the attachment, as `konyok_mdf::resolve::document` does for a plain document
//! (223a75a1), instead of writing `false` where the schema wants an `Attach`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_exec::open::{Dirs, resolve};
use m5::*;

/// A compose file over tiny qwen3 (identity at 1 of 2 layers) with `attach` appended.
fn compose_with(tag: &str, attach: &str) -> std::path::PathBuf {
    let d = konyok_testkit::tiny::scratch_dir(&format!("m5-attach-false-{tag}"));
    std::fs::copy(tiny("qwen3", false), d.join("a.gguf")).unwrap();
    let f = compose_file(
        &d,
        "c.mdf.yaml",
        &[("a", "{path: a.gguf}")],
        "a",
        &identity_parts(1, 2),
    );
    let mut text = std::fs::read_to_string(&f).unwrap();
    text.push_str(attach);
    std::fs::write(&f, text).unwrap();
    f
}

fn off(name: &str) -> konyok_mdf::schema::Patch {
    konyok_mdf::patch::parse_set(&format!("attach.{name}=false"), &LIM).unwrap()
}

#[test]
fn attach_false_removes_the_attachment_of_a_compose_document() {
    let f = compose_with(
        "on",
        "attach:\n  lora: {kind: lora, src: {sibling: \"lora-*.gguf\"}, opts: {scale: 1.0}}\n",
    );
    let (o, _) = resolve(
        open_mdf(&f),
        &Dirs::default(),
        &[off("lora")],
        &no_refs,
        &LIM,
    )
    .unwrap();
    assert!(o.composed.is_some());
    assert!(o.attach.is_empty());
}

#[test]
fn attach_false_without_attachments_is_a_no_op() {
    let f = compose_with("none", "");
    let (a, _) = resolve(open_mdf(&f), &Dirs::default(), &[], &no_refs, &LIM).unwrap();
    let (b, _) = resolve(
        open_mdf(&f),
        &Dirs::default(),
        &[off("mtp")],
        &no_refs,
        &LIM,
    )
    .unwrap();
    assert_eq!(a.r, b.r);
}
