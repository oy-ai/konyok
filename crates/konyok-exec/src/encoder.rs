// SPDX-License-Identifier: Apache-2.0

//! [`GraphEncoder`]: a vision MDF (family `vision`) run by the eager executor as an
//! [`konyok_media::VisionEncoder`]. The structs are the contract (NV4, O, konyok-m3v.md §4); the bodies are
//! task V12-19 (S): `load` (graph, kernels, `Loader`, tiling `{t: Many}`, geometry S6); `rows` (an
//! `Eager` with the image as `Dyn::A3`, a private cache for the kv states cleared per image, run, the
//! output value); `prepare` (`konyok_media::{decode, preprocess}`, key = hash of the decoded pixels, grid,
//! `n_tokens`, lead, tail, pad); `encode` (the last rows memoised by key).

use crate::eager::cx::{Eager, Loader};
use crate::eager::lightops::LightOps;
use crate::eager::liveness::Liveness;
use crate::eager::run::{Tiler, kernels, lock};
use crate::eager::vals::Dyn;
use burn::tensor::{Device, FloatDType, Tensor, TensorData};
use konyok_core::{Error, Result};
use konyok_graph::{KvLayer, LinearFactory, SequenceCache, StateLayer};
use konyok_ir::kernel::{Prep, RunCx};
use konyok_ir::ty::{Graph, NodeId, SeqRows};
use konyok_ir::{CallClass, Kernel, SeqBucket, TBucket};
use konyok_loader::source::WeightSource;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::PreGeom;
use konyok_media::{Plan, Preprocess};
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_plan::cache::Plans;
use konyok_tokenizer::TokenId;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hasher};
use std::sync::{Arc, Mutex};

/// What the language model wraps an image in: `lead` tokens, `n_tokens` × `pad`, `tail` tokens;
/// `mrope`: the model's `inject` uses M-RoPE positions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LmSide {
    pub lead: Vec<TokenId>,
    pub tail: Vec<TokenId>,
    pub pad: TokenId,
    pub mrope: bool,
}

/// A loaded vision encoder: the graph, kernels, plans, preps, loader, ops, kernel context and
/// device fields of [`crate::model::GraphModel`], plus the preprocessing and the LM side.
pub struct GraphEncoder {
    pub r: Arc<Resolved>,
    pub g: Graph,
    /// The registered kernels of the eager backend that this profile allows.
    pub ks: Vec<&'static dyn Kernel>,
    /// Tilings per call class (`{t: Many}` only).
    pub plans: Mutex<Plans>,
    /// Prepared state per (kernel id, match root).
    pub preps: Mutex<BTreeMap<(&'static str, NodeId), Arc<Prep>>>,
    pub ld: Mutex<Loader>,
    pub ops: LightOps,
    pub kctx: KernelCtx,
    pub device: Device,
    pub pre: konyok_media::Preprocess,
    /// `patch · merge`: the side of one output row in pixels.
    pub unit: u32,
    pub lm: LmSide,
    /// The rows of the last encoded image, by its key (`encode`).
    last: Mutex<Option<(u64, Arc<konyok_media::Rows>)>>,
}

impl std::fmt::Debug for GraphEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphEncoder")
            .field("id", &self.r.id)
            .field("nodes", &self.g.nodes.len())
            .field("unit", &self.unit)
            .finish()
    }
}

/// The one call class of an encoder: a whole image as one sequence.
const CLASS: CallClass = CallClass {
    t: TBucket::Many,
    seqs: SeqBucket::One,
    tapped: false,
    adapters: false,
    chain: false,
    replay: false,
};

/// Seam S6: a vision MDF's checked geometry as konyok-media's host [`Preprocess`]
/// ([`crate::geom::geometry`], every plan); for `smart_resize`, `max_tokens` also lowers
/// `max_pixels` to `max_tokens · (patch · merge)²`, as mtmd's image token limit does (`pad_grid`
/// caps its tokens in `geometry` itself). A cap below the encoder's own minimum is refused:
/// `smart_resize` would upscale past it.
fn geometry(g: &PreGeom, max_tokens: Option<u64>) -> Result<Preprocess> {
    let mut p = crate::geom::geometry(g, max_tokens)?;
    let unit = u64::from(p.patch * p.merge.max(1)).pow(2);
    if let (
        Plan::SmartResize {
            min_pixels,
            max_pixels,
            ..
        },
        Some(t),
    ) = (&mut p.plan, max_tokens)
    {
        *max_pixels = (*max_pixels).min(t.saturating_mul(unit));
        if *min_pixels > *max_pixels {
            return Err(Error::Format(format!(
                "preprocess: max_tokens {t} is below the encoder's minimum of {} rows",
                min_pixels.div_ceil(unit)
            )));
        }
    }
    Ok(p)
}

/// The kv states of one image: per layer, every row appended so far, rounded to f16 as the
/// reference (and the F16 cache pools) store them.
#[derive(Default)]
struct ImageKv {
    layers: Vec<Kv>,
}

#[derive(Default)]
struct Kv(Option<(Tensor<3>, Tensor<3>)>);

impl KvLayer for Kv {
    fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |(k, _)| k.dims()[1])
    }

    fn append(&mut self, k: Tensor<3>, v: Tensor<3>) -> Result<()> {
        let f16 = |t: Tensor<3>| t.cast(FloatDType::F16).cast(FloatDType::F32);
        let (k, v) = (f16(k), f16(v));
        self.0 = Some(match self.0.take() {
            None => (k, v),
            Some((k0, v0)) => (Tensor::cat(vec![k0, k], 1), Tensor::cat(vec![v0, v], 1)),
        });
        Ok(())
    }

    fn view(&self) -> Result<(Tensor<3>, Tensor<3>)> {
        self.0
            .clone()
            .ok_or_else(|| Error::Internal("encoder: an empty kv state".into()))
    }
}

impl SequenceCache for ImageKv {
    fn n_past(&self) -> usize {
        0
    }

    fn kv(&mut self, layer: usize) -> Result<&mut dyn KvLayer> {
        if self.layers.len() <= layer {
            self.layers.resize_with(layer + 1, Kv::default);
        }
        Ok(&mut self.layers[layer])
    }

    fn state(&mut self, layer: usize) -> Result<&mut dyn StateLayer> {
        Err(Error::Unsupported(format!(
            "encoder: recurrent state of layer {layer}"
        )))
    }

    fn advance(&mut self, _n: usize) -> Result<()> {
        Ok(())
    }
}

impl GraphEncoder {
    /// V12-19. Build the encoder of `r` (family `vision`, resolved from `src`); `max_tokens` caps
    /// the rows of one image (`attach` opts); `caps` are the host model's (`GraphModel::kctx.caps`,
    /// or `konyok_backend::open_with_caps`'s for a standalone encoder). As
    /// [`crate::model::GraphModel::load`]: the graph, the eager kernels of this profile, a
    /// [`Loader`], then the tiling of `{t: Many}` prepared, so every weight is loaded here.
    pub fn load(
        src: Arc<dyn WeightSource>,
        r: Resolved,
        max_tokens: Option<u64>,
        lm: LmSide,
        device: &Device,
        caps: &konyok_backend::BackendCaps,
        profile: NumericsProfile,
    ) -> Result<GraphEncoder> {
        let geom = r
            .preprocess
            .as_ref()
            .ok_or_else(|| Error::Format(format!("{}: a vision MDF without `preprocess`", r.id)))?;
        let pre = geometry(geom, max_tokens)?;
        let mut g = konyok_ir::build::types(&r)?;
        konyok_ir::build::weights(&mut g, &r)?;
        konyok_ir::build::states(&mut g)?;
        let kctx = KernelCtx {
            caps: *caps,
            numerics: profile,
        };
        let ks = kernels();
        let ops = LightOps::new(profile);
        let transforms = konyok_loader::transform::plan_all(src.as_ref())?;
        let r = Arc::new(r);
        let ld = Loader {
            source: src,
            r: r.clone(),
            factory: LinearFactory::new(kctx, device),
            transforms,
            kernel_force: BTreeMap::new(),
            device: device.clone(),
            kctx,
            ops,
            bytes: 0,
            linears: BTreeMap::new(),
            banks: BTreeMap::new(),
            dense: BTreeMap::new(),
        };
        let e = GraphEncoder {
            r,
            g,
            plans: Mutex::new(Plans::new(ks.clone(), BTreeSet::new())),
            ks,
            preps: Mutex::default(),
            ld: Mutex::new(ld),
            ops,
            kctx,
            device: device.clone(),
            unit: pre.patch * pre.merge,
            pre,
            lm,
            last: Mutex::default(),
        };
        let tiler = e.tiler();
        tiler.prepared(&tiler.tiling(CLASS)?)?;
        Ok(e)
    }

    /// The graph's plans, prepared state and weights.
    fn tiler(&self) -> Tiler<'_> {
        Tiler {
            graph: &self.g,
            plans: &self.plans,
            preps: &self.preps,
            loader: &self.ld,
        }
    }

    /// The (rows, columns) of an encoder image's output grid.
    fn cells(&self, img: &konyok_media::Img) -> [u32; 2] {
        let side = |px: u32| (px / self.pre.patch.max(1)).div_ceil(self.pre.merge.max(1));
        [side(img.h), side(img.w)]
    }

    /// V12-19. The output rows of one preprocessed encoder image: an [`Eager`] with the image as
    /// `Dyn::A3 [H, W, 3]`, one sequence of its patches, a fresh kv cache, the tiling run (a
    /// declined step is excluded and the rest re-tiled, as `GraphModel::run`), the output value.
    pub fn rows(&self, img: &konyok_media::Img) -> Result<konyok_media::Rows> {
        let (w, h, p) = (img.w as usize, img.h as usize, self.pre.patch as usize);
        if p == 0 || w % p != 0 || h % p != 0 || img.data.len() != w * h * 3 {
            return Err(Error::InvalidInput(format!(
                "encoder: a {w}x{h} image ({} values) is not whole patches of {p}",
                img.data.len()
            )));
        }
        let inputs = self.r.inputs();
        let image = inputs
            .iter()
            .find(|(n, _)| *n == "image")
            .map(|&(_, v)| v)
            .ok_or_else(|| Error::Format(format!("{}: the graph reads no `image`", self.r.id)))?;
        let out = self
            .g
            .logits
            .ok_or_else(|| Error::Format(format!("{}: the graph writes no `rows`", self.r.id)))?;
        let n = (w / p) * (h / p);
        let seqs = [SeqRows {
            rows: 0..n,
            pos0: 0,
            slot: 0,
            shift: 0,
        }];
        let mut e = Eager::new(self.ops, self.kctx, self.device.clone(), self.g.vals.len());
        e.kv_cells = n;
        e.vals[image as usize] = Some(Dyn::A3(Tensor::from_data(
            TensorData::new(img.data.clone(), [h, w, 3]),
            &self.device,
        )));
        let mut kv = ImageKv::default();
        let mut caches: [&mut dyn SequenceCache; 1] = [&mut kv];
        let tiler = self.tiler();
        tiler.run(
            CLASS,
            tiler.tiling(CLASS)?,
            BTreeSet::new(),
            &mut Liveness::new(&self.g, &[out]),
            &mut RunCx {
                g: &self.g,
                seqs: &seqs,
                caches: &mut caches,
                tap: None,
                x: &mut e,
            },
            |_, _| (),
        )?;
        let t = e.vals[out as usize]
            .as_ref()
            .ok_or_else(|| Error::Internal("encoder: `rows` not computed".into()))?
            .a2()?;
        let [m, dim] = t.dims();
        let grid = self.cells(img);
        if m != grid[0] as usize * grid[1] as usize {
            return Err(Error::Format(format!(
                "encoder: {m} rows for a {}x{} grid",
                grid[0], grid[1]
            )));
        }
        let data = t
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .map_err(|er| Error::Backend(format!("encoder rows: {er:?}")))?;
        Ok(konyok_media::Rows {
            n: m,
            dim,
            data,
            grid,
        })
    }

    /// V12-19. Bytes held (weights and caches).
    pub fn bytes(&self) -> u64 {
        let rows = lock(&self.last)
            .as_ref()
            .map_or(0, |(_, r)| (r.data.len() * 4) as u64);
        lock(&self.ld).bytes + rows
    }
}

impl konyok_media::VisionEncoder for GraphEncoder {
    /// Decode, preprocess with the MDF's geometry; key = a hash of the decoded pixels; the grid
    /// and rows of the entries; the LM side's tokens.
    fn prepare(&self, bytes: &[u8]) -> Result<konyok_media::Media> {
        let rgb = konyok_media::decode(bytes)?;
        let pre = konyok_media::preprocess(&rgb, &self.pre)?;
        let mut hs = DefaultHasher::new();
        hs.write_u32(rgb.w);
        hs.write_u32(rgb.h);
        hs.write(&rgb.px);
        let n_tokens = pre
            .entries
            .iter()
            .chain(&pre.overview)
            .map(|i| {
                let [gh, gw] = self.cells(i);
                gh as usize * gw as usize
            })
            .sum();
        let grid = pre.entries.first().map_or([0, 0], |i| self.cells(i));
        Ok(konyok_media::Media {
            key: hs.finish(),
            n_tokens,
            pre,
            lead: self.lm.lead.clone(),
            tail: self.lm.tail.clone(),
            pad: self.lm.pad,
            grid,
        })
    }

    /// The rows of every entry in order; the last image's rows are kept by key.
    fn encode(&self, m: &konyok_media::Media) -> Result<konyok_media::Rows> {
        if let Some((_, r)) = lock(&self.last).as_ref().filter(|(k, _)| *k == m.key) {
            return Ok(r.as_ref().clone());
        }
        let (mut data, mut n, mut dim) = (Vec::new(), 0, None);
        for img in m.pre.entries.iter().chain(&m.pre.overview) {
            let r = self.rows(img)?;
            if *dim.get_or_insert(r.dim) != r.dim {
                return Err(Error::Format("encoder: entries of two widths".into()));
            }
            n += r.n;
            data.extend_from_slice(&r.data);
        }
        let rows = konyok_media::Rows {
            n,
            dim: dim.unwrap_or(0),
            data,
            grid: m.grid,
        };
        *lock(&self.last) = Some((m.key, Arc::new(rows.clone())));
        Ok(rows)
    }
}
