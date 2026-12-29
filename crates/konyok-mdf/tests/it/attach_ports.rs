// SPDX-License-Identifier: Apache-2.0

//! `attach.<id>.ports`: which value of the host each `port` node of an attachment's graph reads.

use crate::common;
use crate::m5;
use common::*;
use konyok_core::Result;
use konyok_mdf::attach::{AttachPlan, HostPort, resolve};
use konyok_mdf::node::Node;
use konyok_mdf::resolved::{SourceIx, Sources};
use m5::*;
use serde_json::{Value, json};

/// The toy model as an attached part whose graph starts with a port `hidden`.
fn part() -> Node {
    let mut doc = toy_json();
    doc["id"] = json!("head");
    doc["family"] = json!("drafter");
    doc["hparams"]["block"] = json!({"value": 5});
    let port = json!({"op": "port", "id": "hidden", "out": "hs", "attrs": {"dims": [8]}});
    doc["graph"].as_array_mut().unwrap().insert(0, port);
    node(doc)
}

fn plan(kind: &str, ports: Value) -> Result<AttachPlan> {
    let header = toy_ix(8, &WORDS);
    let host = resolve_in(toy_doc(), &header);
    let mut attach = json!({"kind": kind, "src": {"self": true}});
    if !ports.is_null() {
        attach["ports"] = ports;
    }
    let document = mdf(
        json!({"mdf": 1, "opset": 1, "id": "host", "family": "causal_lm",
        "graph": [], "attach": {"head": attach}}),
    );
    let sources = Sources::main(header.meta.clone(), header.ti.clone());
    let look = |_: &str, _: &SourceIx, _: Option<&str>| Ok(part());
    resolve(&host, &document, &sources, &look, &LIM).map(|mut plans| plans.remove(0))
}

fn refused(kind: &str, ports: Value) -> String {
    plan(kind, ports).unwrap_err().to_string()
}

#[test]
fn a_port_names_the_value_of_the_host_it_reads() {
    for kind in ["mtp", "drafter"] {
        let want = HostPort {
            port: "hidden".into(),
            value: "x".into(),
        };
        assert_eq!(plan(kind, json!({"hidden": "x"})).unwrap().ports, [want]);
    }
}

#[test]
fn an_attachment_without_the_field_has_no_linked_ports() {
    assert_eq!(plan("mtp", Value::Null).unwrap().ports, []);
}

#[test]
fn a_name_that_is_no_port_of_the_part_is_refused() {
    for name in ["nope", "embed"] {
        let error = refused("mtp", json!({ name: "x" }));
        assert!(error.contains(name) && error.contains("head"), "{error}");
    }
}

#[test]
fn a_value_no_node_of_the_host_writes_is_refused() {
    let error = refused("mtp", json!({"hidden": "nothing"}));
    assert!(
        error.contains("nothing") && error.contains("head"),
        "{error}"
    );
}

#[test]
fn only_a_drafter_and_an_mtp_head_have_ports() {
    let error = refused("lora", json!({"hidden": "x"}));
    assert!(error.contains("ports"), "{error}");
}
