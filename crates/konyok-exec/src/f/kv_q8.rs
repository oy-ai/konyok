// SPDX-License-Identifier: Apache-2.0

//! Task F05 (H, line numbers at `4c1df10`): `layers.rs:256–332` (`impl KvQ8`, `hadamard`) and
//! `649–700` (`q8_0_round`, `zeros_shared`, `cat_rows`) as `pub(crate)` items.
//!
//! The moved lines, unchanged but for the seam types (the struct is `crate::seams::KvQ8`), the
//! `Result` of `cat_rows` (the API snapshot) and `is_multiple_of` (the clippy form the plugin
//! carries today). Accept: `cargo test -p konyok-exec --test tiny_diff -- qwen3`.

use crate::seams::KvQ8;
use burn::tensor::{Device, Tensor};
use konyok_core::{Error, Result};
use konyok_ir::ty::{Graph, Node};
use konyok_mdf::resolved::StateTy;

impl KvQ8 {
    /// `layers.rs::KvQ8::new`.
    pub fn new(head_dim: usize, device: &Device) -> KvQ8 {
        if !head_dim.is_multiple_of(64) {
            return KvQ8 {
                rot_k: None,
                rot_v: None,
            };
        }
        let mut nk = 64;
        while head_dim.is_multiple_of(nk * 2) {
            nk *= 2;
        }
        KvQ8 {
            rot_k: Some(hadamard(nk, device)),
            rot_v: Some(hadamard(64, device)),
        }
    }

    /// The store of the state `append` writes, where that state rounds (`round: q8_0`).
    pub(crate) fn of_append(graph: &Graph, append: &Node, device: &Device) -> Option<KvQ8> {
        let state = graph.states.get(append.state? as usize)?;
        match &state.ty {
            StateTy::Kv {
                dim,
                round: Some(_),
                ..
            } => Some(KvQ8::new(*dim as usize, device)),
            _ => None,
        }
    }

    /// The keys and values as the cache keeps them: rounded where the state rounds.
    pub(crate) fn round_pair(
        rounding: Option<&KvQ8>,
        keys: Tensor<3>,
        values: Tensor<3>,
    ) -> Result<(Tensor<3>, Tensor<3>)> {
        Ok(match rounding {
            Some(store) => (
                KvQ8::store(keys, &store.rot_k)?,
                KvQ8::store(values, &store.rot_v)?,
            ),
            None => (keys, values),
        })
    }

    /// `x` with every run of `n` values along the last dim multiplied by the `n x n` matrix `h`
    /// (one Metal launch where available, else a matmul).
    #[allow(dead_code)]
    pub(crate) fn rotate<const D: usize>(x: Tensor<D>, h: &Option<Tensor<2>>) -> Tensor<D> {
        if let Some(m) = h
            && !konyok_ops::knobs::run::get().kvq8_compose
            && let Some(y) = konyok_attn::kv_rotate_q8(x.clone(), m.dims()[0], false, false)
        {
            return y;
        }
        Self::rotate_composed(x, h)
    }

    fn rotate_composed<const D: usize>(x: Tensor<D>, h: &Option<Tensor<2>>) -> Tensor<D> {
        let Some(h) = h else { return x };
        let dims = x.dims();
        let n = h.dims()[0];
        let rows = dims.iter().product::<usize>() / n;
        x.reshape([rows, n]).matmul(h.clone()).reshape(dims)
    }

    /// `layers.rs::KvQ8::store`. What the cache holds for `x`: `H · q8(H · x)` (see the type
    /// docs), or `q8(x)` without a rotation.
    pub fn store(x: Tensor<3>, h: &Option<Tensor<2>>) -> Result<Tensor<3>> {
        if let Some(h) = h
            && !konyok_ops::knobs::run::get().kvq8_compose
            && let Some(y) = konyok_attn::kv_rotate_q8(x.clone(), h.dims()[0], true, true)
        {
            return Ok(y);
        }
        Self::store_composed(x, h)
    }

    fn store_composed(x: Tensor<3>, h: &Option<Tensor<2>>) -> Result<Tensor<3>> {
        let y = q8_0_round(Self::rotate_composed(x, h))?;
        let y = y
            .cast(burn::tensor::FloatDType::F16)
            .cast(burn::tensor::FloatDType::F32);
        Ok(Self::rotate_composed(y, h))
    }
}

/// ggml_gen_hadamard: the orthonormal Sylvester Walsh-Hadamard matrix of size `n` (a power of two).
fn hadamard(n: usize, device: &Device) -> Tensor<2> {
    let mut h = vec![0f32; n * n];
    h[0] = 1.0 / (n as f32).sqrt();
    let mut s = 1;
    while s < n {
        for i in 0..s {
            for j in 0..s {
                let v = h[i * n + j];
                h[(i + s) * n + j] = v;
                h[i * n + j + s] = v;
                h[(i + s) * n + j + s] = -v;
            }
        }
        s *= 2;
    }
    Tensor::from_data(burn::tensor::TensorData::new(h, [n, n]), device)
}

/// `x` (`[heads, tokens, head_dim]`, f32) quantised to ggml's q8_0 and back, as llama.cpp's
/// `set_rows` into a q8_0 cache and its dequantisation do: per 32 values along `head_dim`,
/// `d = amax / 127`, `q = roundf(x / d)` (ties away from zero), stored `d` is f16, value = `q * d`.
pub(crate) fn q8_0_round(x: Tensor<3>) -> Result<Tensor<3>> {
    let [a, b, c] = x.dims();
    if c % 32 != 0 {
        return Err(Error::Unsupported(format!(
            "kv_emulate q8_0: head_dim {c} is not a multiple of 32"
        )));
    }
    let blocks = x.reshape([a * b * c / 32, 32]);
    let d = blocks.clone().abs().max_dim(1).div_scalar(127.0);
    let zero = d.clone().equal_elem(0.0);
    let id = d.clone().recip().mask_fill(zero, 0.0);
    let y = blocks.mul(id);
    let q = y.clone().abs().add_scalar(0.5).floor().mul(y.sign());
    let d16 = d
        .cast(burn::tensor::FloatDType::F16)
        .cast(burn::tensor::FloatDType::F32);
    Ok(q.mul(d16).reshape([a, b, c]))
}

/// A zero tensor shared by every caller with the same shape and device (a fresh sequence's GDN
/// conv window and state): filled once per process instead of once per layer and prompt (48 fills
/// of 3 MiB per bonsai prefill, each a first touch of fresh pages). Safe to share: the GDN and
/// short-conv kernels only read their input state and window and write new tensors, and the
/// cache keeps a handle, so burn never reuses the buffer in place.
pub(crate) fn zeros_shared<const D: usize>(dims: [usize; D], device: &Device) -> Tensor<D> {
    type Cache = Vec<(Device, Vec<usize>, Tensor<1>)>;
    static CACHE: std::sync::Mutex<Cache> = std::sync::Mutex::new(Vec::new());
    if konyok_ops::knobs::run::get().zeros_fresh {
        return Tensor::<D>::zeros(dims, device);
    }
    let key = dims.to_vec();
    let n: usize = dims.iter().product();
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, _, t)) = cache.iter().find(|(d, k, _)| d == device && *k == key) {
        return t.clone().reshape(dims);
    }
    let t = Tensor::<1>::zeros([n], device);
    if cache.len() >= 16 {
        cache.remove(0);
    }
    cache.push((device.clone(), key, t.clone()));
    t.reshape(dims)
}

/// `layers.rs::cat_rows`. The sequences' outputs back to back (no copy for a single sequence).
pub fn cat_rows(mut outs: Vec<Tensor<2>>) -> Result<Tensor<2>> {
    if outs.len() == 1
        && let Some(o) = outs.pop()
    {
        return Ok(o);
    }
    Ok(Tensor::cat(outs, 0))
}
