// SPDX-License-Identifier: Apache-2.0

//! `konyok plugins`: every registry and its plugins.

/// Force-link every plugin crate. The list lives in `plugins/konyok-plugins` (adding a model = one
/// plugin crate + one entry there; nothing under `crates/` changes, DoD L5).
pub fn linked_plugins() -> Vec<&'static str> {
    konyok_plugins::linked()
}

pub fn plugins() -> serde_json::Value {
    fn infos(v: Vec<konyok_core::PluginInfo>) -> serde_json::Value {
        v.into_iter()
            .map(|i| serde_json::json!({"id": i.id, "provider": i.provider, "description": i.description}))
            .collect()
    }
    serde_json::json!({
        "linked_plugin_crates": linked_plugins(),
        "backends": infos(konyok_backend::BackendRegistry::infos()),
        "quant_formats": infos(konyok_quant::QuantRegistry::infos()),
        "qmatmul_kernels": infos(konyok_quant::QMatmulRegistry::infos()),
        "attention_kernels": infos(konyok_attn::AttentionRegistry::infos()),
        "gdn_kernels": infos(konyok_gdn::GdnRegistry::infos()),
        "weight_readers": infos(konyok_loader::FormatRegistry::infos()),
        "weight_transforms": infos(konyok_loader::transform::TransformRegistry::infos()),
        "tokenizers": infos(konyok_tokenizer::TokenizerRegistry::infos()),
        "architectures": infos(konyok_graph::ArchRegistry::infos()),
        "layer_schedules": infos(konyok_graph::ScheduleRegistry::infos()),
        "prompt_cache_policies": infos(konyok_cache::CachePolicyRegistry::infos()),
        "memory_policies": infos(konyok_runtime::MemoryPolicyRegistry::infos()),
        "offload_policies": infos(konyok_runtime::offload::OffloadRegistry::infos()),
        "sampler_stages": infos(konyok_decode::SamplerStageRegistry::infos()),
        "constraints": infos(konyok_decode::ConstraintRegistry::infos()),
        "fine_tune_methods": infos(konyok_train::FineTuneRegistry::infos()),
        "api_plugins": infos(konyok_server::api::ApiRegistry::infos()),
        "tool_call_parsers": infos(konyok_server::toolcall::ToolCallRegistry::infos()),
    })
}
