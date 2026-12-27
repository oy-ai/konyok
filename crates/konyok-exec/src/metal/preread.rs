// SPDX-License-Identifier: Apache-2.0

//! Task W1-06 (H): read the weight files' pages in before the GPU faults on them
//! (`hy:metal.rs:274–335` `preread`, `339–361` `residency_runs`).

use konyok_loader::source::WeightSource;

/// Reads every page of the tensors `names` of `src` once (`KONYOK_HY4_PREREAD=0`: off).
pub fn preread(src: &dyn WeightSource, names: &[String]) {
    use rayon::prelude::*;
    use std::os::unix::fs::FileExt;
    if std::env::var("KONYOK_HY4_PREREAD").is_ok_and(|v| v == "0") {
        return;
    }
    let mut spans: std::collections::BTreeMap<usize, (usize, usize)> =
        std::collections::BTreeMap::new();
    for n in names {
        if let Ok(p) = src.place(n) {
            let e = spans.entry(p.file).or_insert((usize::MAX, 0));
            e.0 = e.0.min(p.offset as usize);
            e.1 = e.1.max((p.offset + p.len) as usize);
        }
    }
    const RANGE: usize = 1 << 30;
    let mut jobs = Vec::new();
    for (&s, &(a, b)) in &spans {
        let mut o = a;
        while o < b {
            jobs.push((s, o, (o + RANGE).min(b)));
            o += RANGE;
        }
    }
    let files = src.files();
    let t0 = std::time::Instant::now();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(16).build();
    let Ok(pool) = pool else { return };
    let (total, skipped): (usize, usize) = pool.install(|| {
        jobs.par_iter()
            .map(|&(s, a, b)| {
                let Ok(f) = std::fs::File::open(&files[s]) else {
                    return (0, 0);
                };
                let Ok(map) = src.file_bytes(s) else {
                    return (0, 0);
                };
                let mut buf = vec![0u8; 16 << 20];
                let mut done = 0;
                let mut skipped = 0;
                for (ra, rb, cached) in residency_runs(map.as_slice(), a, b) {
                    if cached {
                        skipped += rb - ra;
                        continue;
                    }
                    let mut o = ra;
                    while o < rb {
                        let n = (rb - o).min(buf.len());
                        match f.read_at(&mut buf[..n], o as u64) {
                            Ok(0) | Err(_) => break,
                            Ok(k) => {
                                o += k;
                                done += k;
                            }
                        }
                    }
                }
                (done, skipped)
            })
            .reduce(|| (0, 0), |x, y| (x.0 + y.0, x.1 + y.1))
    });
    eprintln!(
        "hy4-metal: read {:.1} GB of weights in {:.1}s ({:.1} GB in the page cache already)",
        total as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
        skipped as f64 / 1e9
    );
}

/// The page runs of `map[a..b]` as (start, end, resident).
pub fn residency_runs(map: &[u8], a: usize, b: usize) -> Vec<(usize, usize, bool)> {
    const PG: usize = 16384;
    let (a0, b) = (a / PG * PG, b.min(map.len()));
    if a0 >= b {
        return Vec::new();
    }
    let mut v = vec![0u8; (b - a0).div_ceil(PG)];
    // SAFETY: a0 < b <= map.len(), so `a0` stays inside the live read-only mapping `map`.
    let p = unsafe { map.as_ptr().add(a0) };
    // SAFETY: [a0, b) lies inside the live read-only mapping `map`; a0 is page aligned (the
    let r = unsafe { libc::mincore(p.cast_mut().cast(), b - a0, v.as_mut_ptr().cast()) };
    if r != 0 {
        return vec![(a, b, false)];
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::new();
    for (k, byte) in v.iter().enumerate() {
        let (s, e, c) = (a0 + k * PG, (a0 + (k + 1) * PG).min(b), byte & 1 != 0);
        match out.last_mut() {
            Some(last) if last.2 == c && last.1 == s => last.1 = e,
            _ => out.push((s, e, c)),
        }
    }
    out
}
