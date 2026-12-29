// SPDX-License-Identifier: Apache-2.0

//! The draft head of a model file reads the trunk through the port its definition names.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

#[path = "common/m3.rs"]
mod m3;

use konyok_mdf::attach::{AttachPlan, resolve};
use konyok_mdf::resolved::{SourceIx, Sources};
use konyok_mdf::schema::AttachKind;
use konyok_mdf::{Limits, MdfRegistry, Node};

const LIMITS: Limits = Limits::DEFAULT;

fn definition(id: &str) -> Node {
    konyok_mdf::yaml::parse(MdfRegistry::require(id).unwrap().def().yaml, &LIMITS).unwrap()
}

/// The recorded header of a Qwen4 file and the head its own definition attaches.
fn head() -> (m3::Row, AttachPlan) {
    m3::link();
    let row = m3::row("q4-t8");
    let main = SourceIx {
        meta: row.src.metadata().clone(),
        ti: konyok_mdf::tensors::index(row.src.as_ref()).unwrap(),
    };
    let (document, _) = konyok_mdf::resolve::document(definition("qwen4exp"), &main, &[]).unwrap();
    let host = konyok_mdf::schema::from_node(&document).unwrap();
    let sources = Sources::main(main.meta.clone(), main.ti.clone());
    let look = |_: &str, _: &SourceIx, mdf: Option<&str>| Ok(definition(mdf.unwrap()));
    let plans = resolve(&row.r, &host, &sources, &look, &LIMITS).unwrap();
    let plan = plans.into_iter().find(|plan| plan.kind == AttachKind::Mtp);
    (row, plan.unwrap())
}

#[test]
fn the_head_reads_the_stream_through_its_port() {
    let (row, mut plan) = head();
    let links: Vec<(&str, &str)> = plan
        .ports
        .iter()
        .map(|link| (link.port.as_str(), link.value.as_str()))
        .collect();
    assert_eq!(links, [("hidden", "x")]);
    let graph = konyok_ir::build::types(plan.part.as_ref().unwrap()).unwrap();
    let types = konyok_ir::seam::ports(&row.r, &row.g, &plan, &graph).unwrap();
    assert_eq!(types.len(), 1);
    plan.ports[0].value = "xn".into();
    assert!(konyok_ir::seam::ports(&row.r, &row.g, &plan, &graph).is_err());
}
