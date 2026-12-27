// SPDX-License-Identifier: Apache-2.0

//! Task W2-05 (H): read a dispatch trace.

use super::Rec;
use konyok_core::{Error, Result};
use serde_json::Value;

/// W2-05. One [`Rec`] per dispatch line (`{"name","grid","threads","params","buffers"}`); call
/// boundary lines (`{"call",..}`) and blank lines are skipped. A bad line is an error naming it
/// (`line <n>`, 1-based).
pub fn parse(jsonl: &str) -> Result<Vec<Rec>> {
    let mut out = Vec::new();
    for (i, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let bad = |why: String| Error::Format(format!("trace line {}: {why}", i + 1));
        let v: Value = serde_json::from_str(line).map_err(|e| bad(e.to_string()))?;
        if v.get("call").is_some() {
            continue;
        }
        out.push(rec(&v).map_err(bad)?);
    }
    Ok(out)
}

fn rec(v: &Value) -> std::result::Result<Rec, String> {
    let field = |k: &str| v.get(k).ok_or_else(|| format!("missing `{k}`"));
    let ints = |k: &str| -> std::result::Result<Vec<u64>, String> {
        field(k)?
            .as_array()
            .ok_or_else(|| format!("`{k}` is not an array"))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .ok_or_else(|| format!("`{k}` holds a non-integer"))
            })
            .collect()
    };
    let u32_of = |x: u64, k: &str| u32::try_from(x).map_err(|_| format!("`{k}` exceeds u32"));

    let name = field("name")?
        .as_str()
        .ok_or("`name` is not a string")?
        .to_owned();
    let &[gx, gy, gz] = ints("grid")?.as_slice() else {
        return Err("`grid` needs 3 entries".into());
    };
    let grid = [
        u32_of(gx, "grid")?,
        u32_of(gy, "grid")?,
        u32_of(gz, "grid")?,
    ];
    let threads = u32_of(
        field("threads")?
            .as_u64()
            .ok_or("`threads` is not an integer")?,
        "threads",
    )?;
    let params = ints("params")?;
    let bufs = field("buffers")?
        .as_array()
        .ok_or("`buffers` is not an array")?
        .iter()
        .map(|b| {
            b.as_str()
                .and_then(|s| s.strip_prefix('b'))
                .and_then(|n| n.parse::<u32>().ok())
                .ok_or_else(|| format!("buffer {b} is not `b<n>`"))
        })
        .collect::<std::result::Result<Vec<u32>, String>>()?;
    Ok(Rec {
        name,
        grid,
        threads,
        params,
        bufs,
    })
}
