// SPDX-License-Identifier: Apache-2.0

//! Reader for the ggml `vec_dot` oracle files written by `tools/ggml-vecdot-dump` from the fork's own
//! CPU build (`.bin` + `.json` provenance). Used by this crate's tests and the conformance suite;
//! every input is length-checked (the file is data, not trusted code).
//!
//! Two files, two builds of the same source:
//! * `golden/quant/ggml-vecdot-pinned.bin` — **the `GgmlCpu` oracle**: the L2 golden build's
//!   configuration (`tools/llamacpp-ref`: `GGML_NATIVE=OFF`, `-march=x86-64 -mtune=generic` + AVX2/FMA/
//!   F16C, llama.cpp-hh `hh-r1-sg1`). [`load_vecdot_oracle`] reads it.
//! * `golden/quant/ggml-vecdot.bin` — `GGML_NATIVE=ON` (`-march=native` on the i9-10900KF). gcc's
//!   generic tuning avoids FMA chains, native tuning does not: the 2-bit dots' `sumi += d1·isum` /
//!   `sumf += d0·sumi` accumulation chains are fused here and not in the pinned build
//!   ([`crate::ggml::GGML_X86_GCC`] vs [`crate::ggml::GGML_X86_PINNED`]). Kept as evidence that the
//!   contraction choice is observable ([`load_vecdot_oracle_native`]).
//!
//! Layout (little-endian): `"HHVD0001"`, `u32 n_cases`, then per case `u32 name_len, name, u32 wtype,
//! u32 rows, u32 cols, u32 tokens, u64 wbytes, w, f32 x[tokens·cols], u32 act_type, u64 abytes,
//! act, f32 y[tokens·rows]` with `y[t·rows + r] = vec_dot(W[r], act[t])`.

use konyok_core::{Error, GgmlType, Result};
use std::path::{Path, PathBuf};

/// One oracle case.
#[derive(Debug, Clone)]
pub struct OracleCase {
    pub name: String,
    pub wtype: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub tokens: usize,
    /// Weight rows, ggml layout.
    pub w: Vec<u8>,
    /// f32 activations, `[tokens, cols]`.
    pub x: Vec<f32>,
    /// ggml type of the rounded activation (`vec_dot_type`).
    pub act_type: GgmlType,
    /// The rounded activations as ggml wrote them, token after token.
    pub act: Vec<u8>,
    /// `[tokens, rows]` outputs.
    pub y: Vec<f32>,
}

/// Where the committed `GgmlCpu` oracle lives (repo `golden/quant/ggml-vecdot-pinned.bin`, the L2
/// golden build's configuration).
pub fn default_oracle_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/quant/ggml-vecdot-pinned.bin")
}

/// The `GGML_NATIVE=ON` build's oracle (`golden/quant/ggml-vecdot.bin`, see the module docs).
pub fn native_oracle_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/quant/ggml-vecdot.bin")
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| {
                Error::Format(format!("vecdot oracle: truncated at byte {}", self.at))
            })?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn usize32(&mut self) -> Result<usize> {
        usize::try_from(self.u32()?).map_err(|_| Error::Format("vecdot oracle: size".into()))
    }
    fn u64(&mut self) -> Result<usize> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        usize::try_from(u64::from_le_bytes(a))
            .map_err(|_| Error::Format("vecdot oracle: size".into()))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        let bytes = n
            .checked_mul(4)
            .ok_or_else(|| Error::Format("vecdot oracle: size".into()))?;
        let s = self.take(bytes)?;
        Ok(s.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

/// Parse an oracle file's bytes.
pub fn parse_vecdot_oracle(bytes: &[u8]) -> Result<Vec<OracleCase>> {
    let mut c = Cursor { b: bytes, at: 0 };
    if c.take(8)? != b"HHVD0001" {
        return Err(Error::Format("vecdot oracle: bad magic".into()));
    }
    let n = c.usize32()?;
    let mut out = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let name_len = c.usize32()?;
        let name = String::from_utf8_lossy(c.take(name_len)?).into_owned();
        let wtype = GgmlType(c.u32()?);
        let (rows, cols, tokens) = (c.usize32()?, c.usize32()?, c.usize32()?);
        let wbytes = c.u64()?;
        let w = c.take(wbytes)?.to_vec();
        let nx = tokens
            .checked_mul(cols)
            .ok_or_else(|| Error::Format("vecdot oracle: size".into()))?;
        let x = c.f32s(nx)?;
        let act_type = GgmlType(c.u32()?);
        let abytes = c.u64()?;
        let act = c.take(abytes)?.to_vec();
        let ny = tokens
            .checked_mul(rows)
            .ok_or_else(|| Error::Format("vecdot oracle: size".into()))?;
        let y = c.f32s(ny)?;
        out.push(OracleCase {
            name,
            wtype,
            rows,
            cols,
            tokens,
            w,
            x,
            act_type,
            act,
            y,
        });
    }
    if c.at != bytes.len() {
        return Err(Error::Format("vecdot oracle: trailing bytes".into()));
    }
    Ok(out)
}

fn load_from(p: &Path) -> Result<Vec<OracleCase>> {
    let bytes = std::fs::read(p).map_err(|e| Error::io(p.display().to_string(), e))?;
    parse_vecdot_oracle(&bytes)
}

/// Load the committed `GgmlCpu` oracle (the pinned build).
pub fn load_vecdot_oracle() -> Result<Vec<OracleCase>> {
    load_from(&default_oracle_path())
}

/// Load the `GGML_NATIVE=ON` build's oracle.
pub fn load_vecdot_oracle_native() -> Result<Vec<OracleCase>> {
    load_from(&native_oracle_path())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_files_are_errors() {
        assert!(parse_vecdot_oracle(b"HHVD0001").is_err());
        assert!(parse_vecdot_oracle(b"nope").is_err());
        let mut b = b"HHVD0001".to_vec();
        b.extend(1u32.to_le_bytes());
        b.extend(u32::MAX.to_le_bytes());
        assert!(parse_vecdot_oracle(&b).is_err());
    }
}
