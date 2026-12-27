// SPDX-License-Identifier: Apache-2.0

//! Task W2-07 (H): find a kernel's block in a recorded call.

use super::Rec;
use konyok_ir::{BufId, Launch};

/// W2-07. The first `i >= from` where `block` occurs in `rec` as a contiguous run, compared
/// as in [`super::same`] (fields per line, buffer map a function inside the run).
pub fn within(block: &[Launch], rec: &[Rec], from: usize) -> Option<usize> {
    (from..)
        .take_while(|&i| i + block.len() <= rec.len())
        .find(|&i| fits(block, &rec[i..i + block.len()]))
}

/// Whether `run` (as long as `block`) is the same launch list, with one buffer map per run.
fn fits(block: &[Launch], run: &[Rec]) -> bool {
    let mut map: Vec<(BufId, u64, u32)> = Vec::new();
    block.iter().zip(run).all(|(l, r)| {
        l.name == r.name
            && l.grid == r.grid
            && l.threads == r.threads
            && l.params.as_slice() == r.params.as_slice()
            && l.bufs.len() == r.bufs.len()
            && l.bufs.iter().zip(&r.bufs).all(|(b, &id)| {
                match map.iter().find(|(k, off, _)| *k == b.id && *off == b.off) {
                    Some(&(_, _, seen)) => seen == id,
                    None => {
                        map.push((b.id, b.off, id));
                        true
                    }
                }
            })
    })
}
