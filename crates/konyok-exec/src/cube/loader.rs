// SPDX-License-Identifier: Apache-2.0

//! Task M4-E03 (H): the load context of a Cube plan (`LoadCx::x`): the device form of each weight,
//! uploaded once and named by a `BufId::W` id. ← `konyok-quant/src/cube/mod.rs` (`upload_words`: packed
//! ggml words + 2), `konyok-quant/src/cube/moe.rs` (`DeviceBank`), `konyok-attn/src/rope.rs` (the rope
//! tables), `konyok-ops/src/step.rs` (the step buffer); plan cites at `4c1df10`, find them by symbol.
//! Tables (`table`) take `W` ids after the graph's weights. Accept `cargo test --features
//! konyok-backend/cube-cpu -p konyok-exec --test cube_loader`.
//!

use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::devcaps::DevCaps;
use konyok_core::{DType, Error, Result};
use konyok_ir::kernel::BufId;
use konyok_kernel::launch::Tuner;
use konyok_loader::source::{RawTensor, WeightSource};
use konyok_loader::transform::InputTransform;
use konyok_mdf::Resolved;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Weights and tables of a Cube plan on one device.
pub struct CubeLoader {
    pub client: konyok_backend::cubecl::client::Client,
    pub device: konyok_backend::Device,
    pub caps: DevCaps,
    pub source: Arc<dyn WeightSource>,
    pub r: Arc<Resolved>,
    pub transforms: BTreeMap<String, InputTransform>,
    pub tuner: Box<dyn Tuner + Send>,
    /// The eager loader the islands prepare their Burn kernels with (M4-E06).
    pub eager: Option<Box<crate::Loader>>,
    /// Device bytes uploaded so far.
    pub bytes: u64,
    /// The uploaded buffers, indexed by the `W` id they are handed out as (M4-E03).
    bufs: Vec<CubeTensor>,
    /// Once-per-key: `(weight, form)` → index into `bufs`.
    by_key: BTreeMap<(u32, u8), u32>,
    /// Once-per-id: a shared table's id → index into `bufs` (M4-E03c).
    tables: BTreeMap<&'static str, u32>,
}

/// The `by_key` form tags: 0 packed words, 1 dense F32, 2 dense F16 (M4-E03a); 3 the expert bank
/// (M4-E03b); 4 the Hadamard signs (M4-E03c).
const FORM_WORDS: u8 = 0;
const FORM_F32: u8 = 1;
const FORM_F16: u8 = 2;
const FORM_BANK: u8 = 3;
const FORM_SIGNS: u8 = 4;

impl std::fmt::Debug for CubeLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CubeLoader")
            .field("device", &self.device)
            .field("caps", &self.caps)
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl CubeLoader {
    /// A loader over `r` on `device` (`Unsupported` off CubeCL).
    pub fn new(
        device: &konyok_backend::Device,
        caps: DevCaps,
        source: Arc<dyn WeightSource>,
        r: Arc<Resolved>,
        transforms: BTreeMap<String, InputTransform>,
        tuner: Box<dyn Tuner + Send>,
        eager: Option<crate::Loader>,
    ) -> Result<CubeLoader> {
        let client = match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(dev) => dev.client(),
            _ => {
                return Err(Error::Unsupported(
                    "cube loader: not a CubeCL device".into(),
                ));
            }
        };
        Ok(CubeLoader {
            client,
            device: device.clone(),
            caps,
            source,
            r,
            transforms,
            tuner,
            eager: eager.map(Box::new),
            bytes: 0,
            bufs: Vec::new(),
            by_key: BTreeMap::new(),
            tables: BTreeMap::new(),
        })
    }

    /// Weight index as host bytes: its file tensor read zero-copy from the source, never
    /// uploaded — the device estimate ([`bytes`](Self::bytes)) counts nothing for it.
    pub fn host_weight(&self, weight: u32) -> Result<RawTensor> {
        let file = self
            .r
            .weights
            .get(weight as usize)
            .and_then(|entry| entry.file.as_deref())
            .ok_or_else(|| Error::Internal(format!("host_weight: weight {weight} has no file")))?;
        self.source.tensor(file)
    }

    /// Packed ggml words of weight `w` (+ 2 guard words), uploaded once.
    pub fn words(&mut self, w: u32) -> Result<BufId> {
        if let Some(&i) = self.by_key.get(&(w, FORM_WORDS)) {
            return Ok(BufId::W(i));
        }
        let file = self
            .r
            .weights
            .get(w as usize)
            .and_then(|bw| bw.file.as_deref())
            .ok_or_else(|| Error::Internal(format!("words: weight {w} has no file")))?;
        let raw = self.source.tensor(file)?;
        let words = konyok_quant::cube::upload_words(raw.bytes.as_slice(), &self.device);
        let t = words
            .try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
            .map_err(|e| Error::Internal(format!("words: not a CubeCL tensor ({e:?})")))?;
        let n = self.bufs.len() as u32;
        self.bufs.push(t);
        self.by_key.insert((w, FORM_WORDS), n);
        self.bytes += (raw.bytes.len() as u64).div_ceil(4) * 4 + 8;
        Ok(BufId::W(n))
    }

    /// Weight `w` decoded to `dt` (`F32`, `F16`).
    pub fn dense(&mut self, w: u32, dt: DType) -> Result<BufId> {
        let form = match dt {
            DType::F32 => FORM_F32,
            DType::F16 => FORM_F16,
            other => {
                return Err(Error::Internal(format!(
                    "dense: weight {w}: {other:?} is not a dense form"
                )));
            }
        };
        if let Some(&i) = self.by_key.get(&(w, form)) {
            return Ok(BufId::W(i));
        }
        let bw = self
            .r
            .weights
            .get(w as usize)
            .ok_or_else(|| Error::Internal(format!("dense: no weight {w}")))?;
        let ty = bw
            .ty
            .as_ref()
            .ok_or_else(|| Error::Internal(format!("dense: weight {w} has no type")))?;
        let file = bw
            .file
            .as_deref()
            .ok_or_else(|| Error::Internal(format!("dense: weight {w} has no file")))?;
        let raw = self.source.tensor(file)?;
        let fmt = konyok_quant::format_for_ggml(ty.ggml)?;
        let (bb, be) = (fmt.block_bytes(), fmt.block_elems());
        if bb == 0 || be == 0 {
            return Err(Error::Internal(format!(
                "dense: {} has an empty block",
                fmt.id()
            )));
        }
        let n = raw.bytes.len() / bb * be;
        let mut vals = vec![0f32; n];
        for (i, chunk) in raw.bytes.as_slice().chunks(bb).enumerate() {
            fmt.decode_block(chunk, &mut vals[i * be..(i + 1) * be])?;
        }
        let t = burn::tensor::Tensor::<1>::from_data(
            burn::tensor::TensorData::new(vals, [n]),
            &self.device,
        );
        let t = if dt == DType::F16 {
            t.cast(burn::tensor::FloatDType::F16)
        } else {
            t
        };
        let t = t
            .try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
            .map_err(|e| Error::Internal(format!("dense: not a CubeCL tensor ({e:?})")))?;
        let id = self.bufs.len() as u32;
        self.bufs.push(t);
        self.by_key.insert((w, form), id);
        let elem = if dt == DType::F16 { 2u64 } else { 4u64 };
        self.bytes += n as u64 * elem;
        Ok(BufId::W(id))
    }

    /// The expert bank of weight `w` (`DeviceBank`).
    pub fn bank(&mut self, w: u32) -> Result<BufId> {
        if let Some(&i) = self.by_key.get(&(w, FORM_BANK)) {
            return Ok(BufId::W(i));
        }
        let file = self
            .r
            .weights
            .get(w as usize)
            .and_then(|bw| bw.file.as_deref())
            .ok_or_else(|| Error::Internal(format!("bank: weight {w} has no file")))?;
        let raw = self.source.tensor(file)?;
        let words = konyok_quant::cube::upload_words(raw.bytes.as_slice(), &self.device);
        let t = words
            .try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
            .map_err(|e| Error::Internal(format!("bank: not a CubeCL tensor ({e:?})")))?;
        let n = self.bufs.len() as u32;
        self.bufs.push(t);
        self.by_key.insert((w, FORM_BANK), n);
        self.bytes += (raw.bytes.len() as u64).div_ceil(4) * 4 + 8;
        Ok(BufId::W(n))
    }

    /// The Hadamard signs of the transform of weight `w`, if any.
    pub fn signs(&mut self, w: u32) -> Result<Option<BufId>> {
        if let Some(&i) = self.by_key.get(&(w, FORM_SIGNS)) {
            return Ok(Some(BufId::W(i)));
        }
        let file = self
            .r
            .weights
            .get(w as usize)
            .and_then(|bw| bw.file.as_deref())
            .ok_or_else(|| Error::Internal(format!("signs: weight {w} has no file")))?;
        let signs = match self.transforms.get(file) {
            Some(InputTransform::Hadamard { signs: Some(s), .. }) => s.clone(),
            _ => return Ok(None),
        };
        let n = signs.len();
        let t = burn::tensor::Tensor::<1>::from_data(
            burn::tensor::TensorData::new(signs, [n]),
            &self.device,
        );
        let t = t
            .try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
            .map_err(|e| Error::Internal(format!("signs: not a CubeCL tensor ({e:?})")))?;
        let id = self.bufs.len() as u32;
        self.bufs.push(t);
        self.by_key.insert((w, FORM_SIGNS), id);
        self.bytes += n as u64 * 4;
        Ok(Some(BufId::W(id)))
    }

    /// A shared table: `rope:<theta>:<n_rot>:<..>` tables, i-quant grids by format id, `step`.
    pub fn table(&mut self, id: &'static str) -> Result<BufId> {
        if let Some(&i) = self.tables.get(id) {
            return Ok(BufId::W(i));
        }
        let t = self.build_table(id)?;
        let base = self.r.weights.len();
        if self.bufs.len() < base {
            let ph = self.placeholder()?;
            while self.bufs.len() < base {
                self.bufs.push(ph.clone());
            }
        }
        let n = self.bufs.len() as u32;
        self.bufs.push(t);
        self.tables.insert(id, n);
        Ok(BufId::W(n))
    }

    /// A minimal device buffer used only to fill the weight region of `bufs` (see [`table`]).
    fn placeholder(&self) -> Result<CubeTensor> {
        let t = burn::tensor::Tensor::<1>::from_data(
            burn::tensor::TensorData::new(vec![0f32; 1], [1]),
            &self.device,
        );
        t.try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
            .map_err(|e| Error::Internal(format!("table: placeholder ({e:?})")))
    }

    /// The device tensor of table `id`: `step`, a `rope:<theta>:<n_rot>:<rows>` table, or the grid
    /// of an i-quant format by name; `InvalidInput` for anything else.
    fn build_table(&self, id: &str) -> Result<CubeTensor> {
        if id == "step" {
            return konyok_ops::step::buffer(&self.device)
                .try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
                .map_err(|e| Error::Internal(format!("table step: ({e:?})")));
        }
        if let Some(spec) = id.strip_prefix("rope:") {
            return self.rope_table(spec);
        }
        if let Some(fmt) = konyok_quant::sk::FORMATS
            .iter()
            .copied()
            .find(|&f| konyok_quant::sk::name_of(f) == id)
        {
            let tab = konyok_quant::sk::tab_of(fmt);
            let n = tab.len();
            let t = burn::tensor::Tensor::<1>::from_data(
                burn::tensor::TensorData::new(tab, [n]),
                &self.device,
            );
            return t
                .try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
                .map_err(|e| Error::Internal(format!("table {id}: ({e:?})")));
        }
        Err(Error::InvalidInput(format!("table: unknown {id}")))
    }

    /// `rope:<theta>:<n_rot>:<rows>`: the `(cos, sin)` device table of [`konyok_attn::rope::device_table`]
    /// concatenated into one f32 buffer.
    fn rope_table(&self, spec: &str) -> Result<CubeTensor> {
        let mut it = spec.split(':');
        let theta: f32 = it
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| Error::InvalidInput(format!("table rope {spec}: bad theta")))?;
        let n_rot: usize = it
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| Error::InvalidInput(format!("table rope {spec}: bad n_rot")))?;
        let rows: usize = it
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| Error::InvalidInput(format!("table rope {spec}: bad rows")))?;
        let p = konyok_attn::rope::RopeParams::modernbert(n_rot, theta);
        let (cos, sin) = konyok_attn::rope::device_table(
            &p,
            konyok_attn::rope::FreqConvention::Ggml,
            rows,
            &self.device,
        )?;
        let mut vals = cos
            .into_data()
            .try_into_vec::<f32>()
            .map_err(|e| Error::Internal(format!("table rope: cos ({e:?})")))?;
        vals.extend(
            sin.into_data()
                .try_into_vec::<f32>()
                .map_err(|e| Error::Internal(format!("table rope: sin ({e:?})")))?,
        );
        let n = vals.len();
        let t = burn::tensor::Tensor::<1>::from_data(
            burn::tensor::TensorData::new(vals, [n]),
            &self.device,
        );
        t.try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
            .map_err(|e| Error::Internal(format!("table rope: ({e:?})")))
    }

    /// The device tensor of a `W` id handed out above.
    pub fn get(&self, id: BufId) -> Result<&CubeTensor> {
        match id {
            BufId::W(i) => self
                .bufs
                .get(i as usize)
                .ok_or_else(|| Error::Internal(format!("get: no buffer {i}"))),
            other => Err(Error::Internal(format!(
                "get: {other:?} is not a weight buffer"
            ))),
        }
    }
}
