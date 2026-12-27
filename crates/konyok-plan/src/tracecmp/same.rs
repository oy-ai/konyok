// SPDX-License-Identifier: Apache-2.0

//! Task W2-06 (H): a planned launch list equals a recorded one, up to buffer renaming.

use super::Rec;
use konyok_core::{Error, Result};
use konyok_ir::{BufId, Launch};
use std::collections::HashMap;

/// W2-06. Ok when the lists have equal length and, line by line, name, grid, threads, params and
/// arity are equal; the map (`BufId`, `off`) -> recorded id is a function; and each buffer a
/// launch reads was last written (by `writes`) through the same reference. The error names the
/// first line and field: `launch <i>: <field>` (0-based; field `len`, `name`, `grid`,
/// `threads`, `params`, `arity`, `buf`, `read`).
pub fn same(plan: &[Launch], rec: &[Rec]) -> Result<()> {
    if plan.len() != rec.len() {
        return Err(Error::InvalidInput(format!(
            "len: {} planned, {} recorded",
            plan.len(),
            rec.len()
        )));
    }
    let mut ids: HashMap<(BufId, u64), u32> = HashMap::new();
    let mut plan_last: HashMap<(BufId, u64), usize> = HashMap::new();
    let mut rec_last: HashMap<u32, usize> = HashMap::new();
    for (i, (l, r)) in plan.iter().zip(rec).enumerate() {
        let at = |field: &str| Error::InvalidInput(format!("launch {i}: {field}"));
        if l.name != r.name {
            return Err(at("name"));
        }
        if l.grid != r.grid {
            return Err(at("grid"));
        }
        if l.threads != r.threads {
            return Err(at("threads"));
        }
        if l.params.as_slice() != r.params.as_slice() {
            return Err(at("params"));
        }
        if l.bufs.len() != r.bufs.len() {
            return Err(at("arity"));
        }
        let refs: Vec<((BufId, u64), u32, bool)> = l
            .bufs
            .iter()
            .zip(&r.bufs)
            .enumerate()
            .map(|(j, (b, &id))| ((b.id, b.off), id, j < 32 && (l.writes >> j) & 1 == 1))
            .collect();
        for &(key, id, _) in &refs {
            if *ids.entry(key).or_insert(id) != id {
                return Err(at("buf"));
            }
        }
        for &(key, id, _) in refs.iter().filter(|x| !x.2) {
            if plan_last.get(&key) != rec_last.get(&id) {
                return Err(at("read"));
            }
        }
        for &(key, id, _) in refs.iter().filter(|x| x.2) {
            plan_last.insert(key, i);
            rec_last.insert(id, i);
        }
    }
    Ok(())
}
