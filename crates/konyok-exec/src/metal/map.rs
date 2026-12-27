// SPDX-License-Identifier: Apache-2.0

//! Task W1-05 (H): weights in large no-copy buffers over the weight files
//! (`ds:metal/mod.rs:443–472` `prewarm`, `q @m 713–816` `map_weights_opt`), over
//! `WeightSource::{place, file_bytes}`.

use super::buf::Buf;
use super::ctx::Ctx;
use super::io::{IO_PAGE, open_file, read_full};
use super::par::host_pool;
use konyok_core::{Error, Result, SharedBytes};
use konyok_loader::source::{Place, WeightSource};
use std::collections::{BTreeMap, HashMap};

/// A tensor gap longer than this ends a chunk (a tensor left on the host, the PLE table).
const GAP: u64 = 64 << 20;

/// One no-copy buffer: bytes `off..off + len` of file `file`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    pub file: usize,
    pub off: u64,
    pub len: u64,
}

/// W1-05. The buffers for `places`: page-aligned (`page`), each at most `cap` bytes, every place
/// inside one chunk; `.1[i]` = the chunk of `places[i]`. A place larger than `cap` is an error.
pub fn chunks(places: &[Place], cap: u64, page: u64) -> Result<(Vec<Chunk>, Vec<usize>)> {
    let round = |x: u64| x.div_ceil(page) * page;
    let mut by_file: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, p) in places.iter().enumerate() {
        by_file.entry(p.file).or_default().push(i);
    }
    let (mut out, mut cs) = (vec![0; places.len()], Vec::new());
    for (file, mut ids) in by_file {
        ids.sort_by_key(|&i| places[i].offset);
        let mut i = 0;
        while i < ids.len() {
            let first = &places[ids[i]];
            let start = first.offset / page * page;
            let mut end = round(first.offset + first.len);
            if end - start > cap {
                return Err(Error::Internal(format!(
                    "place {first:?} is larger than the {cap}-byte buffer cap"
                )));
            }
            let mut j = i;
            while j + 1 < ids.len() {
                let n = &places[ids[j + 1]];
                let e = round(n.offset + n.len).max(end);
                if e - start > cap || n.offset > end + GAP {
                    break;
                }
                end = e;
                j += 1;
            }
            for &k in &ids[i..=j] {
                out[k] = cs.len();
            }
            cs.push(Chunk {
                file,
                off: start,
                len: end - start,
            });
            i = j + 1;
        }
    }
    Ok((cs, out))
}

/// Pages the byte ranges `(map, start, len)` in (one read per page, 64 MiB jobs on [`host_pool`]);
/// returns the bytes touched. The GPU then never takes a fault on a cold page of a no-copy weight
/// buffer. `KONYOK_DS41_PREWARM=0` skips it.
pub fn prewarm(ranges: &[(&[u8], usize, usize)]) -> usize {
    use rayon::prelude::*;
    if std::env::var("KONYOK_DS41_PREWARM").is_ok_and(|v| v == "0") {
        return 0;
    }
    const CH: usize = 64 << 20;
    let page = IO_PAGE as usize;
    let mut jobs: Vec<(usize, usize)> = Vec::new();
    for &(m, s, l) in ranges {
        let base = m.as_ptr() as usize;
        let mut o = s;
        while o < s + l {
            let e = (o + CH).min(s + l);
            jobs.push((base + o, e - o));
            o = e;
        }
    }
    host_pool().install(|| {
        jobs.par_iter()
            .map(|&(p, n)| {
                let mut acc = 0u8;
                let mut i = 0;
                while i < n {
                    // SAFETY: inside a live read-only mapping (the caller's ranges)
                    acc ^= unsafe { std::ptr::read_volatile((p + i) as *const u8) };
                    i += page;
                }
                std::hint::black_box(acc);
                n
            })
            .sum()
    })
}

/// The tensors `names` of `src` as device buffers: no-copy over [`chunks`], or copied (`copy`):
/// owned buffers filled by uncached reads (budget mode: the page cache stays empty).
pub fn map_weights(
    ctx: &Ctx,
    src: &dyn WeightSource,
    names: &[String],
    copy: bool,
) -> Result<HashMap<String, Buf>> {
    use rayon::prelude::*;
    let places = names
        .iter()
        .map(|n| src.place(n))
        .collect::<Result<Vec<_>>>()?;
    let cap = ctx.max_buffer().min(64 << 30) as u64;
    let (cs, of) = chunks(&places, cap, IO_PAGE)?;
    let mut lists: Vec<Vec<usize>> = vec![Vec::new(); cs.len()];
    for (i, &c) in of.iter().enumerate() {
        lists[c].push(i);
    }
    let t0 = std::time::Instant::now();
    let mut out = HashMap::new();
    if copy {
        let paths = src.files();
        let nocache = std::env::var("KONYOK_Q4X_NOCACHE").map_or(true, |v| v != "0");
        let files = paths
            .iter()
            .map(|p| open_file(p, nocache))
            .collect::<Result<Vec<_>>>()?;
        let mut total = 0u64;
        for (c, members) in cs.iter().zip(&lists) {
            let lo = members
                .iter()
                .map(|&i| places[i].offset)
                .min()
                .unwrap_or(c.off);
            let hi = members
                .iter()
                .map(|&i| places[i].offset + places[i].len)
                .max()
                .unwrap_or(c.off + c.len);
            total += hi - lo;
            let buf = ctx.shared((hi - lo) as usize)?;
            let base = buf.ptr() as usize;
            const CH: usize = 8 << 20;
            (0..(hi - lo) as usize)
                .step_by(CH)
                .par_bridge()
                .try_for_each(|a| {
                    let n = CH.min((hi - lo) as usize - a);
                    // SAFETY: a fresh shared buffer of hi - lo bytes; the pieces are disjoint
                    let d = unsafe { std::slice::from_raw_parts_mut((base + a) as *mut u8, n) };
                    read_full(&files[c.file], d, lo + a as u64)
                        .map_err(|e| Error::io(paths[c.file].display().to_string(), e))
                })?;
            for &i in members {
                out.insert(
                    names[i].clone(),
                    buf.at((places[i].offset - lo) as usize, places[i].len as usize),
                );
            }
        }
        eprintln!(
            "q4x-metal: read {:.2} GB of resident weights in {:.1}s (uncached)",
            total as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        return Ok(out);
    }
    let mut maps: BTreeMap<usize, SharedBytes> = BTreeMap::new();
    for c in &cs {
        if let std::collections::btree_map::Entry::Vacant(e) = maps.entry(c.file) {
            e.insert(src.file_bytes(c.file)?);
        }
    }
    let warm: Vec<(&[u8], usize, usize)> = cs
        .iter()
        .map(|c| (maps[&c.file].as_ref(), c.off as usize, c.len as usize))
        .collect();
    let touched = prewarm(&warm);
    eprintln!(
        "q4x-metal: paged in {:.1} GB of weights in {:.1}s",
        touched as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    for (c, members) in cs.iter().zip(&lists) {
        // SAFETY: c.off + c.len lies inside the file mapping (the chunk is page-rounded within it)
        let base = unsafe { maps[&c.file].as_ref().as_ptr().add(c.off as usize) };
        let buf = ctx.no_copy(base, c.len as usize)?;
        for &i in members {
            out.insert(
                names[i].clone(),
                buf.at((places[i].offset - c.off) as usize, places[i].len as usize),
            );
        }
    }
    Ok(out)
}

/// The tensor `name` of `src` for host work that reads single rows: no-copy over its own pages of
/// the file, none of them paged in here ([`prewarm`]) and none for a residency set.
pub fn map_rows(ctx: &Ctx, src: &dyn WeightSource, name: &str) -> Result<Buf> {
    let place = src.place(name)?;
    let (chunks, _) = chunks(
        std::slice::from_ref(&place),
        ctx.max_buffer() as u64,
        IO_PAGE,
    )?;
    let chunk = chunks
        .first()
        .ok_or_else(|| Error::Internal(format!("weight {name}: no chunk")))?;
    let file = src.file_bytes(chunk.file)?;
    let base = file.as_ref().as_ptr().wrapping_add(chunk.off as usize);
    let pages = ctx.no_copy(base, chunk.len as usize)?;
    Ok(pages.at((place.offset - chunk.off) as usize, place.len as usize))
}
