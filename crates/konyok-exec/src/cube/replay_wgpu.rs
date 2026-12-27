// SPDX-License-Identifier: Apache-2.0

//! [`Capture`] over the software graph of the vendored `cubecl-wgpu`
//! (`vendor/cubecl-wgpu/src/compute/graph.rs`), so a decode step is recorded once per shape class
//! and replayed on every wgpu device (Vulkan, wgpu-Metal), as llama.cpp's command-buffer replay
//! does on Vulkan. `WebGPU` has no
//! re-submittable command buffer: a recording keeps every launch resolved (pipeline, bind group,
//! info uniforms, dispatch) and a replay re-encodes it without the per-launch host work.
//!
//! The protocol is the CUDA one ([`super::CubeCapture`], `konyok_ops::graph::{prepare, start,
//! stop}`), with two wgpu rules on top:
//! * a host island ends the window: a launch inside it that took a per-step host value
//!   (`konyok_ops::graph::note_baked`: a key range, an angle row the device step buffer does not
//!   index) would replay the recorded step's value, so [`Capture::stop`] drops that recording and
//!   fails (the [`super::replay::Replayer`] then decodes eagerly). A host write or read inside the
//!   window is refused by the wgpu server itself and dooms the recording the same way;
//! * a recording binds the plan's arena and launches: [`plan_key`] is the part of the replay
//!   [`Key`] that names them, so a different plan or arena records again.
//!
//! Knob: `exec.cube_replay` (`KONYOK_CUBE_REPLAY=auto|on|off`, `crate::replay::policy`): `auto`
//! replays on CUDA only until VKM-REPLAY measures the wgpu replay; `on` replays on wgpu too.

use super::replay::{Capture, Key, Recorded};
use super::{Arena, CubeCapture};
use konyok_core::{Error, Result};
use konyok_ops::graph as hg;
use konyok_plan::plan::Plan;
use std::hash::{Hash, Hasher};

/// The software-graph recorder of one wgpu device.
#[derive(Debug, Clone)]
pub struct WgpuCapture {
    inner: CubeCapture,
}

impl WgpuCapture {
    /// The recorder of `device`; `Unsupported` unless it is a wgpu device.
    pub fn new(device: konyok_backend::Device) -> Result<WgpuCapture> {
        if !hg::is_wgpu(&device) {
            return Err(Error::Unsupported(format!(
                "wgpu capture on {device:?}: not a wgpu device"
            )));
        }
        Ok(WgpuCapture {
            inner: CubeCapture { device },
        })
    }
}

impl Capture for WgpuCapture {
    fn prepare(&mut self) -> Result<()> {
        self.inner.prepare()
    }

    fn start(&mut self) -> Result<()> {
        hg::take_baked();
        self.inner.start()
    }

    fn stop(&mut self) -> Result<Box<dyn Recorded>> {
        let rec = self.inner.stop()?;
        if hg::take_baked() {
            drop(rec);
            return Err(Error::Backend(
                "wgpu capture: a launch inside the window took a per-step host value (a host \
                 island): the window ends unrecorded"
                    .into(),
            ));
        }
        Ok(rec)
    }
}

/// The key entries of `plan` run over `arena`: one fingerprint of the plan (class, kernel ids and
/// match roots, arena layout) and the identity of every arena slot.
pub fn plan_key(plan: &Plan, arena: &Arena) -> Key {
    let mut hasher = std::hash::DefaultHasher::new();
    plan.class.hash(&mut hasher);
    for step in &plan.steps {
        step.kernel.id().hash(&mut hasher);
        step.m
            .nodes
            .iter()
            .map(|node| node.id)
            .for_each(|id| id.hash(&mut hasher));
    }
    plan.arena.bytes.hash(&mut hasher);
    let mut key = vec![(usize::MAX, hasher.finish())];
    key.extend(arena.keys());
    key
}
