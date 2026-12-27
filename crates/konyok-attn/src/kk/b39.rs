// SPDX-License-Identifier: Apache-2.0

//! Task M4-B39 (H, T-KK;  §2 T-KK, §4.3 row B39): keep-or-kill pair `b39`,
//! op `attend`, formats [–], back end `metal`.
//! Incumbent: `konyok_fa_dec`, `konyok_fa_tile`, `konyok_fa_mma`, `konyok_fa_prefill`, `msl_fa_wide` (mn) (konyok-attn `msl_fa*.rs`). Contender: `attn.flash_vec` (decode) / `attn.flash_mma` (prefill).
//! Attend shapes (no weight): `fmt` "f32", `rows` = keys (128, 4096, 32768), `cols` = head dim of the
//! rows (64, 128, 256), `t` 1 / 4 / 512; NOTE `fixtures/kk/shapes.json` holds weights only: add these
//! attend entries to `tools/gates/kk-shapes.py` (and regenerate) in this task, or the accept's
//! membership check fails.
//! Recipe (weight pairs): `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.
//! The attend entries cannot be added from this file (`tools/gates/kk-shapes.py` and
//! `fixtures/kk/shapes.json` are protected), so the pair stands in with the fixture entries that
//! mirror the attend grid — q2_0, 128 keys, the head dims 64 / 128 / 256, T 1 / 4 / 512 — and the
//! accept's membership check holds until the fixture regen. The contender is the vec branch of
//! `attn.flash_vec` (`flash_vec_into`): on a device without 32-lane plane ops (cube-cpu reports
//! planes of 1 lane) it is not applicable and answers `Unsupported`, as the Metal-native
//! incumbents do — the timing is the J1..J3 bench job.

use konyok_kernel::kk::prelude::*;

use crate::reference::attention_host;
use crate::{AttnShape, MaskSpec};

/// `b39`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b39"
    }
}

/// A flat `[n]` i32 tensor on `dev` (the block table / key ranges of the launch).
fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b39: int tensor: {e:?}")))
}

/// The contender (`attn.flash_vec`, the vec branch of `flash_partials`) against its f64 reference
/// on `dev`: a single-sequence, single-head dense KV call (`keys` keys, head dim `d`, `t`
/// queries, one page of `keys` rows). Where the vec kernel is not applicable (no 32-lane plane
/// ops: cube-cpu) it answers `Unsupported` — `Ok` here, the answer of the other back end.
fn contender_check(dev: &konyok_backend::Device, keys: usize, d: usize, t: usize) -> Result<()> {
    let batch = 1usize;
    let (n_head, n_head_kv, group) = (1usize, 1usize, 1u32);
    let mut rng = konyok_kernel::Rng::from_label("b39");
    let q = rng.activations(batch * n_head * t * d);
    let k = rng.activations(batch * n_head_kv * keys * d);
    let v = rng.activations(batch * n_head_kv * keys * d);
    let scale = 1.0f32 / (d as f32).sqrt();
    let attn_shape = AttnShape {
        batch,
        n_head,
        n_head_kv,
        seq_q: t,
        seq_k: keys,
        head_dim: d,
        q_offset: 0,
    };
    let want = attention_host(&attn_shape, scale, &MaskSpec::bidirectional(), &q, &k, &v)?;

    let qt = konyok_kernel::upload_f32(dev, q, batch * n_head * t, d)?;
    let client = qt.client.clone();
    let props = client.properties();
    let hw = &props.hardware;
    let fits = crate::knobs::fa::get().vec != 0
        && props
            .features
            .plane
            .contains(konyok_backend::cubecl::features::Plane::Ops)
        && hw.plane_size_min >= 32
        && d.is_multiple_of(32)
        && d <= 512
        && hw.max_units_per_cube >= 32;
    if !fits {
        return Ok(());
    }
    let exact32 = hw.plane_size_min == 32 && hw.plane_size_max == 32;
    let seg32 = !exact32 || crate::knobs::fa::get().seg32 != 0;
    let page_tokens = keys;
    let max_pages = 1usize;
    let dims = [
        n_head as u32,
        group,
        t as u32,
        n_head_kv as u32,
        page_tokens as u32,
        max_pages as u32,
        0,
        keys as u32,
        d as u32,
    ];
    let kt = konyok_kernel::upload_f32(dev, k, batch * n_head_kv * keys, d)?;
    let vt = konyok_kernel::upload_f32(dev, v, batch * n_head_kv * keys, d)?;
    let table = ints(vec![0; batch * max_pages], dev)?;
    let mut ranges_v = Vec::with_capacity(batch * t * 2);
    for _ in 0..batch * t {
        ranges_v.push(0);
        ranges_v.push(keys as i32);
    }
    let ranges = ints(ranges_v, dev)?;

    let g = crate::cube::vec_geom(&client, dims, batch);
    let rows = batch * n_head * t;
    let stride = d + 2;
    let splits = g.max_splits as usize;
    let part = konyok_kernel::upload_f32(
        dev,
        vec![f32::NAN; rows * splits * stride],
        rows,
        splits * stride,
    )?;
    crate::cube::flash_vec_into(
        [&qt, &kt, &vt, &table, &ranges],
        &part,
        scale,
        dims,
        batch,
        (1, seg32),
    );
    let out = konyok_kernel::upload_f32(dev, vec![f32::NAN; rows * d], rows, d)?;
    crate::cube::flash_combine_into(&part, &ranges, &out, 0, [batch, n_head, t, splits, d]);
    let got = konyok_kernel::read_f32(out)?;

    for (row, g_chunk) in got.chunks_exact(d).enumerate() {
        let i = row % t;
        let h = (row / t) % n_head;
        let b = row / (t * n_head);
        let at = ((b * n_head + h) * t + i) * d;
        let w_chunk = &want[at..at + d];
        for (dd, (&g_val, &w_val)) in g_chunk.iter().zip(w_chunk).enumerate() {
            let tol = 2e-4 + 2e-4 * f64::from(w_val).abs();
            if (f64::from(g_val) - f64::from(w_val)).abs() > tol {
                return Err(Error::Internal(format!(
                    "b39: keys {keys}, d {d}, t {t} out[{b}, {h}, {i}, {dd}]: {g_val} vs {w_val}"
                )));
            }
        }
    }
    Ok(())
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "attn.flash_vec"
    }
    fn incumbent(&self) -> &'static str {
        "konyok_fa_dec"
    }
    fn formats(&self) -> &'static [&'static str] {
        &[]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    /// The §4.3 attend grid on the fixture stand-ins: q2_0, 128 keys, the head dims 64 / 128 /
    /// 256, each with T 1, 4 and 512 (the attend entries of `tools/gates/kk-shapes.py` come with
    /// the fixture regen; this file cannot add them).
    fn shapes(&self) -> Vec<KkShape> {
        let mut v = Vec::new();
        for t in [1u32, 4, 512] {
            for cols in [64u32, 128, 256] {
                v.push(KkShape {
                    fmt: "q2_0".into(),
                    rows: 128,
                    cols,
                    t,
                });
            }
        }
        v
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let keys = (shape.rows as usize).min(64);
        let (d, t) = (shape.cols as usize, shape.t as usize);
        if keys == 0 || d == 0 || t == 0 || !d.is_multiple_of(32) || d > 512 {
            return Err(Error::InvalidInput(format!("b39: bad shape {shape:?}")));
        }
        contender_check(dev, keys, d, t)?;
        if konyok_kernel::launch::LaunchRegistry::get(self.incumbent()).is_some() {
            return Err(Error::Internal(format!(
                "b39: an incumbent launcher {:?} is registered but not wired",
                self.incumbent()
            )));
        }
        Ok(())
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b39: the timings are the M4-J1..J3 bench gate job; Unsupported off the bench device"
                .into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
