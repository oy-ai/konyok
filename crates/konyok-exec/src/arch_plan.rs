// SPDX-License-Identifier: Apache-2.0

//! [`PlanArch`]: the registered `ModelArch` of a compiled-in MDF whose models run on the Metal
//! plan executor ([`crate::plan::run::try_load`]: the Metal kernels cover the graph) and on the
//! graph executor elsewhere (or where the plan executor does not cover the graph). Detection and
//! the spec are [`DefaultArch`]'s; resolution leaves the adapter chains to the executors.
//!
//! Ids: the MDFs of the native Metal engines (`qwen4exp`, `deepseek41`, `hy_v4`), whose plugins
//! the MDF-only step removed.

use crate::arch::GraphArch;
use crate::arch_default::DefaultArch;
#[cfg(target_vendor = "apple")]
use crate::plan::run::Tried;
use konyok_core::{Bytes, Plugin, Result, register};
use konyok_graph::{ArchRegistry, EstimateRequest, LoadRequest, Model, ModelArch};
use konyok_loader::ArchSpec;
use konyok_loader::arch::ResolvedArch;
use konyok_loader::source::WeightSource;

/// The architecture of compiled-in MDF `id`, plan executor first.
#[derive(Debug, Clone, Copy)]
pub struct PlanArch {
    /// Detection, resolution and spec.
    pub inner: DefaultArch,
}

impl Plugin for PlanArch {
    fn id(&self) -> &'static str {
        self.inner.id
    }
    fn description(&self) -> &'static str {
        "a compiled-in MDF run by the Metal plan executor (graph executor elsewhere)"
    }
}

impl ModelArch for PlanArch {
    fn spec(&self) -> Result<&ArchSpec> {
        self.inner.spec()
    }

    fn resolve(&self, src: &dyn WeightSource) -> Result<ResolvedArch> {
        let r = konyok_graph::model::resolve_builtin_mdf_doc(self.inner.id, src)?;
        crate::arch::resolved_arch(&r)
    }

    fn takes_mdf(&self) -> bool {
        true
    }

    fn estimate_bytes(&self, request: &EstimateRequest<'_>) -> Result<Bytes> {
        GraphArch { id: self.inner.id }.estimate_bytes(request)
    }

    fn load(&self, request: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        let general = GraphArch { id: self.inner.id };
        #[cfg(target_vendor = "apple")]
        match crate::plan::run::try_load(&request)? {
            Tried::Loaded(model) => return Ok(model),
            Tried::NotCovered(why) => {
                eprintln!(
                    "konyok-exec: {}: the model's own Metal kernels do not cover this file ({why}); it runs on the \
                     general executor, which is slower",
                    request.path.display()
                );
                let mut model = general.load_graph(request)?;
                model.route_reason = Some(why);
                return Ok(Box::new(model));
            }
            Tried::OtherDevice => {}
        }
        general.load(request)
    }
}

register!(
    ArchRegistry,
    PlanArch {
        inner: DefaultArch { id: "qwen4exp" }
    }
);
register!(
    ArchRegistry,
    PlanArch {
        inner: DefaultArch { id: "deepseek41" }
    }
);
register!(
    ArchRegistry,
    PlanArch {
        inner: DefaultArch { id: "hy_v4" }
    }
);
