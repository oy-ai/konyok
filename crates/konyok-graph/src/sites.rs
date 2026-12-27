// SPDX-License-Identifier: Apache-2.0

//! Linear-site enumeration: the plumbing `konyok-train` (and taps, A/B pins, `/status`) use to find a
//! model's adaptable sites without knowing its architecture.
//!
//! A model plugin implements [`LinearSites`] on its loaded model (usually by visiting each block,
//! which implement it too) and exposes it through [`Model::as_linear_sites`](crate::Model). The
//! adapter itself is attached per forward as [`AdapterSegment`](crate::AdapterSegment)s, so
//! enumerating sites is all the training side needs from the graph: `konyok-train` builds its LoRA
//! parameters from [`LinearSite`]s and serves them through an [`AdapterHook`](crate::AdapterHook).

use crate::linear::Linear;
use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// One linear site: name and shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearSite {
    pub site: String,
    pub in_features: usize,
    pub out_features: usize,
}

impl LinearSite {
    pub fn of(l: &Linear) -> LinearSite {
        LinearSite {
            site: l.site().to_string(),
            in_features: l.in_features(),
            out_features: l.out_features(),
        }
    }
}

/// Anything that contains `Linear`s.
pub trait LinearSites {
    /// Call `f` on every `Linear`, in a stable order.
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear));

    /// Every site, in visit order.
    fn linear_sites(&self) -> Vec<LinearSite> {
        let mut out = Vec::new();
        self.visit_linears(&mut |l| out.push(LinearSite::of(l)));
        out
    }

    /// The site named `name`.
    fn linear_site(&self, name: &str) -> Result<LinearSite> {
        let mut found = None;
        self.visit_linears(&mut |l| {
            if found.is_none() && l.site() == name {
                found = Some(LinearSite::of(l));
            }
        });
        found.ok_or_else(|| Error::NotFound(format!("linear site {name:?}")))
    }
}

impl LinearSites for Linear {
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear)) {
        f(self);
    }
}

impl<T: LinearSites> LinearSites for [T] {
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear)) {
        for t in self {
            t.visit_linears(f);
        }
    }
}

impl<T: LinearSites> LinearSites for Vec<T> {
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear)) {
        self.as_slice().visit_linears(f);
    }
}

/// Check that site names are unique (adapters key on them); model plugins call it at load.
pub fn check_unique_sites(sites: &dyn LinearSites) -> Result<()> {
    let mut names: Vec<String> = sites.linear_sites().into_iter().map(|s| s.site).collect();
    names.sort();
    for w in names.windows(2) {
        if let [a, b] = w
            && a == b
        {
            return Err(Error::Internal(format!("duplicate linear site {a:?}")));
        }
    }
    Ok(())
}
