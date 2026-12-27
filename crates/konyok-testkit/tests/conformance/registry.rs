// SPDX-License-Identifier: Apache-2.0

//! Registry-level conformance (owner: task integration): unique ids, plugins registered through
//! linking alone.

use super::linked;

#[test]
fn every_registry_has_unique_ids() {
    let _ = linked();
    konyok_backend::BackendRegistry::validate().unwrap();
    konyok_quant::QuantRegistry::validate().unwrap();
    konyok_quant::QMatmulRegistry::validate().unwrap();
    konyok_attn::AttentionRegistry::validate().unwrap();
    konyok_gdn::GdnRegistry::validate().unwrap();
    konyok_gdn::ShortConvRegistry::validate().unwrap();
    konyok_loader::FormatRegistry::validate().unwrap();
    konyok_loader::transform::TransformRegistry::validate().unwrap();
    konyok_tokenizer::TokenizerRegistry::validate().unwrap();
    konyok_graph::ArchRegistry::validate().unwrap();
    konyok_graph::ScheduleRegistry::validate().unwrap();
    konyok_cache::CachePolicyRegistry::validate().unwrap();
    konyok_runtime::MemoryPolicyRegistry::validate().unwrap();
    konyok_runtime::offload::OffloadRegistry::validate().unwrap();
    konyok_decode::SamplerStageRegistry::validate().unwrap();
    konyok_decode::ConstraintRegistry::validate().unwrap();
    konyok_train::FineTuneRegistry::validate().unwrap();
    konyok_server::api::ApiRegistry::validate().unwrap();
    konyok_server::toolcall::ToolCallRegistry::validate().unwrap();
}

#[test]
fn model_plugins_are_registered_through_linking_only() {
    let _ = linked();
    let ids = konyok_graph::ArchRegistry::ids();
    assert!(ids.contains(&"qwen35"), "{ids:?}");
    assert!(ids.contains(&"laya"), "{ids:?}");
    for a in konyok_graph::ArchRegistry::all() {
        let spec = a.spec().unwrap();
        assert_eq!(spec.id, a.id(), "spec id must equal plugin id");
    }
    assert!(konyok_server::api::ApiRegistry::get("systemone").is_some());
}

/// Every architecture plugin's spec parses, and every plugin that ships a tiny checkpoint
/// (`ModelArch::tiny_checkpoint`) resolves its spec against it and loads on flex. The printed line
/// is the evidence the final acceptance (`konyok-accept l5`) looks for.
#[test]
fn every_architecture_resolves_and_loads_its_tiny_checkpoint() {
    let _ = linked();
    let (dev, caps) = konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap();
    for a in konyok_graph::ArchRegistry::all() {
        let id = konyok_core::Plugin::id(a);
        let spec = a.spec().unwrap();
        let dir = konyok_testkit::tiny::scratch_dir(&format!("conf-registry-{id}"));
        let Some(path) = a.tiny_checkpoint(&dir) else {
            eprintln!("conformance: architecture {id} (spec only, no plugin tiny checkpoint)");
            continue;
        };
        let path = path.unwrap();
        let prepared = konyok_graph::PreparedModel::open(&path).unwrap();
        assert_eq!(
            konyok_core::Plugin::id(prepared.arch()),
            id,
            "detected arch"
        );
        let m = prepared
            .load(dev.clone(), caps, &konyok_graph::LoadOptions::default())
            .unwrap();
        assert_eq!(m.info().arch, id);
        assert_eq!(m.info().family, spec.family);
        eprintln!(
            "conformance: architecture {id} resolves and loads its tiny checkpoint ({:?})",
            spec.family
        );
        konyok_testkit::tiny::cleanup(&dir);
    }
}
