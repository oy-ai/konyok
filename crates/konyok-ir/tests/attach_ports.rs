// SPDX-License-Identifier: Apache-2.0

//! The types on both sides of an attachment's ports ([`konyok_ir::seam::ports`]).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod m5;
use konyok_core::Result;
use konyok_ir::seam::{SeamTy, ports};
use konyok_ir::{Dim, VKind, VTy};
use konyok_mdf::attach::{AttachPlan, resolve};
use konyok_mdf::resolved::{Resolved, SourceIx, Sources};
use m5::*;

/// The toy as a host whose `head` reads its value `value` through a port of `width` values.
fn linked(value: &str, width: u32) -> (Resolved, AttachPlan) {
    link();
    let header = toy_ix(8);
    let host_text = format!(
        "{TOY}attach:\n  head: {{kind: mtp, src: {{self: true}}, mdf: head, ports: {{hidden: {value}}}}}\n"
    );
    let first = "graph:\n";
    let port =
        format!("{first}  - {{op: port, id: hidden, out: hs, attrs: {{dims: [{width}]}}}}\n");
    let head_text = TOY
        .replace("family: causal_lm", "family: drafter")
        .replace(first, &port);
    let parse = |text: &str| konyok_mdf::yaml::parse(text, &LIM).unwrap();
    let sources = Sources::main(header.meta.clone(), header.ti.clone());
    let document = konyok_mdf::schema::from_node(&parse(&host_text)).unwrap();
    let host = konyok_mdf::resolve::resolve(parse(&host_text), &sources, &[], &LIM).unwrap();
    let look = |_: &str, _: &SourceIx, _: Option<&str>| Ok(parse(&head_text));
    let mut plans = resolve(&host, &document, &sources, &look, &LIM).unwrap();
    (host, plans.remove(0))
}

fn checked(value: &str, width: u32) -> Result<Vec<SeamTy>> {
    let (host, plan) = linked(value, width);
    let host_graph = konyok_ir::build::types(&host).unwrap();
    let part_graph = konyok_ir::build::types(plan.part.as_ref().unwrap()).unwrap();
    ports(&host, &host_graph, &plan, &part_graph)
}

#[test]
fn both_sides_of_a_port_have_one_type() {
    let stream = VTy::new(VKind::Act, &[Dim::T, Dim::C(8)]);
    let want = SeamTy {
        have: stream.clone(),
        want: stream,
    };
    assert_eq!(checked("x", 8).unwrap(), [want]);
}

/// `u` is written in every layer and is twice as wide as the stream.
#[test]
fn a_port_reads_any_value_the_host_names() {
    assert_eq!(checked("u", 16).unwrap().len(), 1);
}

#[test]
fn another_width_is_refused_with_both_types() {
    let error = fails(checked("x", 12)).to_string();
    for part in ["head", "hidden", "act[T,8]", "act[T,12]"] {
        assert!(error.contains(part), "{part:?} missing in {error}");
    }
}

#[test]
fn an_attachment_without_ports_has_no_types_to_check() {
    let (host, mut plan) = linked("x", 8);
    plan.ports.clear();
    let graph = konyok_ir::build::types(&host).unwrap();
    assert_eq!(ports(&host, &graph, &plan, &graph).unwrap(), []);
}
