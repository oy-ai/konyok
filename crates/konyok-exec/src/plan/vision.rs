// SPDX-License-Identifier: Apache-2.0

//! Task V11b (S): [`konyok_media::VisionEncoder`] for an attached vision plan (`prepare` ←
//! `ds:serve.rs:341–353`; `encode`: plan + layout `ds:vision/metal.rs:293–306`); rows cached by
//! `Media.key`.
//!
//! `prepare` is the host half of the old `prepare_image`: decode, the vision MDF's geometry
//! ([`geometry`],  seam S6) through [`konyok_media::preprocess`], the content key
//! (a hash of the decoded pixels and the planned grids) and the rows the image becomes in the
//! language model: with the host's `inject` layout `grid_newline` (deepseek41)
//! `[START] ([IMAGE]·w [NEWLINE])·h [END]` = `h·(w + 1) + 2`, else `w·h`. `encode` runs the
//! attached vision plan per entry (the runner the device side installs, [`PlanVision::with_run`])
//! and returns the grid rows; the marker rows and the newline layout are the host graph's
//! `inject` (deepseek41.mdf.yaml), so they are not repeated here. Rows are memoised by key.

use konyok_core::{Error, Result};
use konyok_mdf::Resolved;
use konyok_mdf::attach::AttachPlan;
use konyok_mdf::resolved::{AttrVal, Val};
use konyok_media::{Img, Media, Pre, Preprocess, Rows, VisionEncoder, decode, preprocess};
use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hasher};
use std::sync::{Arc, Mutex};

/// Encoded images kept by key.
const KEEP: usize = 8;

/// The encoder rows of one preprocessed image (`cw·ch` rows of the output width).
pub type Run = dyn Fn(&Img) -> Result<Vec<f32>> + Send + Sync;

pub use crate::geom::geometry;

/// An attached vision plan behind [`konyok_media::VisionEncoder`].
pub struct PlanVision {
    pub pre: Preprocess,
    /// The host's placeholder id (hparam `media_token`).
    pub pad: u32,
    /// The host's `inject` lays rows out `grid_newline` (markers and a newline per grid row).
    pub newline: bool,
    run: Option<Arc<Run>>,
    cache: Mutex<VecDeque<(u64, Arc<Rows>)>>,
}

impl std::fmt::Debug for PlanVision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanVision")
            .field("pre", &self.pre)
            .field("pad", &self.pad)
            .field("newline", &self.newline)
            .field("run", &self.run.is_some())
            .finish()
    }
}

impl PlanVision {
    /// The encoder of the vision attachment `a` of the host `host`.
    pub fn of(a: &AttachPlan, host: &Resolved) -> Result<PlanVision> {
        let part = a
            .part
            .as_ref()
            .ok_or_else(|| Error::Format(format!("attach {:?}: no vision part", a.id)))?;
        let g = part.preprocess.as_ref().ok_or_else(|| {
            Error::Format(format!("{}: a vision MDF without `preprocess`", part.id))
        })?;
        let max = a
            .opts
            .get("max_tokens")
            .and_then(Val::as_i64)
            .and_then(|v| u64::try_from(v).ok());
        let pad = host
            .hparams
            .get("media_token")
            .and_then(Val::as_i64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                Error::Format(format!("{}: no hparam `media_token` for images", host.id))
            })?;
        let newline = host.nodes.iter().any(|n| {
            n.op == "inject"
                && n.attrs
                    .iter()
                    .any(|(k, v)| k == "layout" && *v == AttrVal::Lit("grid_newline".into()))
        });
        Ok(PlanVision {
            pre: geometry(g, max)?,
            pad,
            newline,
            run: None,
            cache: Mutex::new(VecDeque::new()),
        })
    }

    /// Encode with `run` (the attached plan on the device).
    pub fn with_run(mut self, run: Arc<Run>) -> PlanVision {
        self.run = Some(run);
        self
    }

    /// The LM grid of one entry (columns, rows) after the merge (`ds:vision/mod.rs` `cells`).
    fn cells(&self, img: &Img) -> (usize, usize) {
        let p = self.pre.patch.max(1);
        let side = |px: u32| (px / p).div_ceil(self.pre.merge.max(1)) as usize;
        (side(img.w), side(img.h))
    }

    /// The LM rows of one entry (`ds:vision/mod.rs` `n_tokens`).
    fn entry_tokens(&self, img: &Img) -> usize {
        let (w, h) = self.cells(img);
        if self.newline { h * (w + 1) + 2 } else { w * h }
    }

    fn entries(pre: &Pre) -> impl Iterator<Item = &Img> {
        pre.entries.iter().chain(pre.overview.iter())
    }

    fn cached(&self, key: u64) -> Option<Rows> {
        let c = self.cache.lock().ok()?;
        c.iter().find(|e| e.0 == key).map(|e| e.1.as_ref().clone())
    }
}

impl VisionEncoder for PlanVision {
    /// Decode and preprocess an image file (`ds:serve.rs:341–353`).
    fn prepare(&self, bytes: &[u8]) -> Result<Media> {
        let rgb = decode(bytes)?;
        let pre = preprocess(&rgb, &self.pre)?;
        let mut h = DefaultHasher::new();
        for img in Self::entries(&pre) {
            h.write_u32(img.w);
            h.write_u32(img.h);
        }
        h.write(&rgb.px);
        h.write_u32(rgb.w);
        h.write_u32(rgb.h);
        let n_tokens = Self::entries(&pre).map(|i| self.entry_tokens(i)).sum();
        let (cw, ch) = pre.entries.first().map_or((0, 0), |i| self.cells(i));
        Ok(Media {
            key: h.finish(),
            n_tokens,
            pre,
            lead: Vec::new(),
            tail: Vec::new(),
            pad: self.pad,
            grid: [ch as u32, cw as u32],
        })
    }

    /// The grid rows of a prepared image, every entry in order, memoised by [`Media::key`].
    fn encode(&self, m: &Media) -> Result<Rows> {
        if let Some(r) = self.cached(m.key) {
            return Ok(r);
        }
        let run = self.run.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "vision: the attached plan runs on the device (W2-13, W2-17); none is open".into(),
            )
        })?;
        let (mut data, mut n) = (Vec::new(), 0usize);
        for img in Self::entries(&m.pre) {
            let (w, h) = self.cells(img);
            let rows = run(img)?;
            if w * h == 0 || rows.len() % (w * h) != 0 {
                return Err(Error::Format(format!(
                    "vision: {} values for a {w}x{h} grid",
                    rows.len()
                )));
            }
            n += w * h;
            data.extend_from_slice(&rows);
        }
        let dim = data.len().checked_div(n).unwrap_or(0);
        let rows = Rows {
            n,
            dim,
            data,
            grid: m.grid,
        };
        if let Ok(mut c) = self.cache.lock() {
            if c.len() >= KEEP {
                c.pop_front();
            }
            c.push_back((m.key, Arc::new(rows.clone())));
        }
        Ok(rows)
    }
}
