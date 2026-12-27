// SPDX-License-Identifier: Apache-2.0

//! Task K08 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `kv_append(k, v)` → per sequence `KvLayer::append(k [Hk, n, D], v [Hk, n, D])` on
//! `caches[seq.slot].kv(cx::cache_slot)` (`layers.rs:517–532`), then the length check; state
//! `round: q8_0` stores through `KvQ8::store` (F05, `f/kv_q8.rs`). No outputs; with `ver: true`
//! (M4-C0b) the version value `ids[1]` = the rows held after the append, summed over the call's
//! sequences (the brick's).
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_kv_append` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.

use crate::Dyn;
use crate::eager::prelude::*;
use crate::eager::cx::cache_slot;
use crate::seams::KvQ8;
use konyok_mdf::resolved::StateTy;
use konyok_ops::profile::{Op, time};

eager_kernels! {
    K_KV_APPEND = "k_kv_append", single("kv_append", 2), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

/// The `round: q8_0` store of the node's state, if it has one.
fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let st = n.state.and_then(|s| ld.g.states.get(s as usize));
    let q8 = match st.map(|s| &s.ty) {
        Some(StateTy::Kv {
            dim,
            round: Some(_),
            ..
        }) => {
            let l = loader(ld)?;
            Some(KvQ8::new(*dim as usize, &l.device))
        }
        _ => None,
    };
    Ok(Prep(Box::new(q8)))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let q8 =
        p.0.downcast_ref::<Option<KvQ8>>()
            .ok_or_else(|| Error::Internal("k_kv_append: foreign prep".into()))?;
    let mut pa = parts(cx)?;
    let g = pa.g;
    let n = node(g, m.root)?;
    let slot = cache_slot(g, n)?;
    let Some(StateTy::Kv { heads, .. }) = n
        .state
        .and_then(|s| g.states.get(s as usize))
        .map(|s| &s.ty)
    else {
        return Err(Error::Internal("k_kv_append: the state is not a kv".into()));
    };
    let heads = *heads as usize;
    let (k3, v3) = (pa.input(n, 0)?.a3(heads)?, pa.input(n, 1)?.a3(heads)?);
    let chain = pa.pass.chain.is_some();
    let dev = k3.device();
    let mut held: u32 = 0;
    for (i, s) in pa.pass.seqs.iter().enumerate() {
        let n_new = s.rows.len();
        let hm = |x: &Tensor<3>| {
            let [_, h, d] = x.dims();
            x.clone()
                .slice([s.rows.clone(), 0..h, 0..d])
                .swap_dims(0, 1)
        };
        let (mut ks, mut vs) = (hm(&k3), hm(&v3));
        if let Some(e) = q8 {
            (ks, vs) = (KvQ8::store(ks, &e.rot_k)?, KvQ8::store(vs, &e.rot_v)?);
        }
        let j = if chain { 0 } else { i };
        let cache = pa
            .pass
            .caches
            .get_mut(j)
            .ok_or_else(|| Error::Internal(format!("no cache for sequence {i}")))?;
        let layer = cache.kv(slot)?;
        time(Op::KvAppend, &dev, || layer.append(ks, vs))?;
        if layer.len() != s.pos0 + n_new {
            return Err(Error::Internal(format!(
                "attention slot {slot}: KV holds {} tokens after appending {n_new} at {}",
                layer.len(),
                s.pos0
            )));
        }
        held = held.saturating_add(u32::try_from(s.pos0 + n_new).unwrap_or(u32::MAX));
    }
    if !n.outs.is_empty() {
        pa.output(n, 0, Dyn::Ids(vec![held]))?;
    }
    Ok(Ran::Done)
}
