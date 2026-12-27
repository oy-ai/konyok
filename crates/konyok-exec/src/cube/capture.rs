// SPDX-License-Identifier: Apache-2.0

//! Task M4-P02 (H): [`super::replay::Capture`] over `konyok_ops::graph::{prepare, start, stop}` on the
//! device (CUDA graphs; elsewhere `prepare` answers `Unsupported`). Accept `cargo test
//! --features konyok-backend/cube-cpu -p konyok-exec --test cube_replay -- capture_unsupported_on_cpu`.
//!

use super::replay::{Capture, Recorded};
use konyok_core::Result;

/// The CUDA-graph recorder of one device.
#[derive(Debug, Clone)]
pub struct CubeCapture {
    pub device: konyok_backend::Device,
}

impl Capture for CubeCapture {
    fn prepare(&mut self) -> Result<()> {
        konyok_ops::graph::prepare(&self.device)
    }

    fn start(&mut self) -> Result<()> {
        konyok_ops::graph::start(&self.device)
    }

    fn stop(&mut self) -> Result<Box<dyn Recorded>> {
        Ok(Box::new(RecordedGraph(konyok_ops::graph::stop(&self.device)?)))
    }
}

/// A sealed recording: an [`konyok_ops::graph::Graph`] behind [`Recorded`].
#[derive(Debug)]
struct RecordedGraph(konyok_ops::graph::Graph);

impl Recorded for RecordedGraph {
    fn replay(&self) -> Result<()> {
        self.0.replay()
    }
}
