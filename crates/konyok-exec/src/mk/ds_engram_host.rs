// SPDX-License-Identifier: Apache-2.0

//! Task F-ds-04 (H, T-M): the Engram host island of the ds family, `ds:metal/mod.rs` (at
//! `4c1df10`) lines `361–383` (`EngramIo`: rows by `pread`), `782–794` (its open, here on the
//! first call: `place(&c.p.table_name)` and `files()` on `c.p.src`), `1215–1252`
//! (`engram_gather`: one decode token into the step's slot `c.st.slot`) and `1439–1470`
//! (`engram_rows_start`: a chunk's rows). `emit` pushes one `e.host(..)` job that computes the
//! module's row ids and writes the dequantised rows into `c.a.erows[c.p.ei]` (through
//! `HostIo::bytes`); `self.m.engram_ids(ei, &self.host, toks)` → the `ngram_rows` brick's row ids
//! (konyok-bricks `ngram_rows.rs`, B20a, over `io.history()` and the call's tokens, with
//! `c.p.{ng, hpn, mult, primes, offs, pad, map, media_token}`); `engram_pool()` →
//! `crate::metal::par::host_pool()`; the table's type and row bytes are `c.p.table`
//! (`ty`, `k`, `rb`); `KONYOK_DS41_ENGRAM_PREAD` / `KONYOK_DS41_ENGRAM_SERIAL` → `c.k.engram_pread`,
//! `c.k.engram_serial`. Substitution table: `mk/ds.rs`; context: `mk/ds_engram.rs`.
//!

use super::ds::DsEnc;
use super::ds_engram::{EngCx, EngP};
use crate::metal::par::host_pool;
use konyok_core::{Error, GgmlType, Result};
use rayon::prelude::*;
use std::os::unix::fs::FileExt;

/// F-ds-04.
pub fn emit(c: &mut EngCx, e: &mut DsEnc<'_>) -> Result<()> {
    let p = c.p.clone();
    let dst = c.a.erows[c.p.ei].clone();
    let (slot, nt, per) = (c.st.slot, e.step().nt, c.p.per);
    let (ty, k, rb) = (c.p.table.ty, c.p.table.k, c.p.table.rb);
    let (pread, serial) = (c.k.engram_pread, c.k.engram_serial);
    e.host(Box::new(move |io| {
        let hist = io.history();
        let p0 = hist
            .len()
            .checked_sub(nt)
            .ok_or_else(|| Error::Internal("engram: history shorter than the call".into()))?;
        let ids = row_ids(&p, hist, p0, nt)?;
        if ids.iter().any(|r| r.len() * k > per) {
            return Err(Error::Internal("engram rows past one slot".into()));
        }
        let off = slot.map_or(0, |s| s * per * 4);
        let need = nt * per * 4;
        if off + need > dst.len() {
            return Err(Error::Internal("engram upload buffer too small".into()));
        }
        let src = p
            .src
            .as_ref()
            .ok_or_else(|| Error::Internal("engram: no weight source".into()))?;
        let place = src.place(&p.table_name)?;
        let files = src.files();
        let file = files
            .get(place.file)
            .ok_or_else(|| Error::Internal("engram: table file missing".into()))?;
        let f = if pread {
            match std::fs::File::open(file) {
                Ok(f) => Some(f),
                Err(err) => {
                    eprintln!("ds41-metal: Engram rows by page faults ({file:?}: {err})");
                    None
                }
            }
        } else {
            None
        };
        let map = src.file_bytes(place.file).ok();
        let fmt = konyok_quant::format_for_ggml(GgmlType(ty))?;
        let out = io.bytes(dst.at(off, need).0);
        gather(
            &ids,
            out,
            f.as_ref(),
            map.as_ref(),
            fmt,
            place.offset as usize,
            k,
            rb,
            per,
            serial,
        )
    }))
}

/// B20a `ngram_rows` (`ds:model.rs:376–416` `engram_ids`): the module's row ids of the
/// positions `p0..p0 + nt` of `hist` (the call's rows at its end), `(ng - 1) * hpn` per
/// position; a media position gets none (its rows are zero, B20a).
fn row_ids(p: &EngP, hist: &[u32], p0: usize, nt: usize) -> Result<Vec<Vec<u64>>> {
    let (ng, hpn) = (p.ng, p.hpn);
    let r = (ng - 1) * hpn;
    let pad = *p
        .map
        .get(p.pad as usize)
        .ok_or_else(|| Error::Internal("engram: pad outside the map".into()))? as u64;
    let media = (p.media_token >= 0).then_some(p.media_token as u32);
    let cid = |t: u32| -> i64 {
        if media == Some(t) {
            return -1;
        }
        p.map.get(t as usize).map_or(-1, |&c| c)
    };
    let mut out = Vec::with_capacity(nt);
    for (i, &tok) in hist[p0..p0 + nt].iter().enumerate() {
        let pos = p0 + i;
        let mut ids = Vec::new();
        if media != Some(tok) {
            let mut t = vec![0u64; ng];
            let mut c = cid(tok);
            let mut blocked = c < 0;
            t[0] = if blocked { pad } else { c as u64 };
            for s in 1..ng {
                c = if pos < s { -1 } else { cid(hist[pos - s]) };
                blocked = blocked || c < 0;
                t[s] = if blocked { pad } else { c as u64 };
            }
            let mut rolling = t[0].wrapping_mul(p.mult[0]);
            ids.resize(r, 0);
            for (o, &x) in t.iter().enumerate().skip(1) {
                rolling ^= x.wrapping_mul(p.mult[o]);
                for hh in 0..hpn {
                    let col = (o - 1) * hpn + hh;
                    ids[col] = rolling % p.primes[col] + p.offs[col];
                }
            }
        }
        out.push(ids);
    }
    Ok(out)
}

/// `engram_rows_start`'s gather (1456–1468) and `engram_gather`'s (1236–1250): every row of
/// `ids` dequantised into the slot `out` (`per * 4` bytes per position, `k` floats per row); a
/// position with no ids (a media row) is zeroed. `f` preads the table's file (`EngramIo::row`),
/// `map` the page-fault fallback; `serial` gathers on one thread (`KONYOK_DS41_ENGRAM_SERIAL`).
#[allow(clippy::too_many_arguments)]
fn gather(
    ids: &[Vec<u64>],
    out: &mut [u8],
    f: Option<&std::fs::File>,
    map: Option<&konyok_core::SharedBytes>,
    fmt: &dyn konyok_quant::QuantFormat,
    start: usize,
    k: usize,
    rb: usize,
    per: usize,
    serial: bool,
) -> Result<()> {
    let one = |rows: &[u64], o: &mut [u8]| -> Result<()> {
        if rows.is_empty() {
            o.fill(0);
            return Ok(());
        }
        let o = o
            .get_mut(..rows.len() * k * 4)
            .ok_or_else(|| Error::Internal("engram rows past one slot".into()))?;
        let mut buf = vec![0u8; rb];
        for (j, &r) in rows.iter().enumerate() {
            let at = start + r as usize * rb;
            let bytes = if f.is_some_and(|f| f.read_at(&mut buf, at as u64).is_ok_and(|n| n == rb))
            {
                &buf[..]
            } else {
                map.and_then(|m| m.as_slice().get(at..at + rb))
                    .ok_or_else(|| Error::Internal(format!("engram: table row {r} unreadable")))?
            };
            let v = konyok_quant::decode_row(fmt, bytes, k)?;
            let ro = &mut o[j * k * 4..(j + 1) * k * 4];
            ro.as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(v.iter())
                .for_each(|(b, &x)| b.copy_from_slice(&x.to_le_bytes()));
        }
        Ok(())
    };
    if serial {
        for (rows, o) in ids.iter().zip(out.chunks_exact_mut(per * 4)) {
            one(rows, o)?;
        }
    } else {
        host_pool().install(|| {
            out.par_chunks_mut(per * 4)
                .zip(ids.par_iter())
                .with_min_len(16)
                .try_for_each(|(o, rows)| one(rows, o))
        })?;
    }
    Ok(())
}
