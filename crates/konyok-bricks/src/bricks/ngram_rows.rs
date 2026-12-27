// SPDX-License-Identifier: Apache-2.0

//! Task B20a-ngram_rows (T-B, H): brick `ngram_rows`; accept `cargo test -p konyok-bricks --test b_ngram_rows`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! ids[T] -> a[T,R*d] with R = (n-1)*heads; state `Rows` (the token ids so far, as f32). Attrs: `n` 2..=8, `heads` >= 1,
//! `primes` and `offs` (R ints each), `mult` (n ints), `rows`, `dim` (the table), `hash` engram | ple (default engram), `pad` (engram, default 0;
//! refused for ple), `eos` (ple, required there), `vocab` (engram: adds the optional weight `map[vocab]`), `map` (engram, not with
//! `vocab`: the token map as a list of ints ≥ −1, e.g. a metadata array hparam), `media_token` (engram: the image placeholder
//! id; such a row is a media row: it reads as dead (−1) in every window and its own rows are zero, see below). Weights `table[rows,dim]`, `map?[vocab]`.
//! `eval` dispatches to this file (engram, B20a) or `ngram_rows_ple` (B20b).
//! Media rows (`media_token`, CFIX2 follow-up): the old engine ran an image block as embedding rows with token −1: Engram
//! added nothing there and the positions entered the history as dead ids (ds:metal/mod.rs `Engine::forward_embd`; llama.cpp
//! deepseek4 builds no Engram rows for an embedding ubatch). A row whose id is `media_token` is `cid` −1 in every n-gram window
//! (before the token map) and gets zero rows; `ngram_gate` with the same `media_token` leaves such a row's `x` unchanged.
//! Eval (B20a, hash=engram) ← ds:model.rs `engram_ids` (376–416 at 4c1df10) and the row gather of `engram` (427–428).

use crate::attr::prelude::*;

use crate::attr::{bad, int, ints, kinds, need, only, ty, u32s, weight, word};

#[derive(Debug)]
pub struct NgramRows;

impl Plugin for NgramRows {
    fn id(&self) -> &'static str {
        "ngram_rows"
    }
}

/// The attrs of `ngram_rows`, checked.
#[derive(Debug)]
pub(crate) struct Params {
    pub n: usize,
    pub heads: usize,
    pub primes: Vec<u64>,
    pub mult: Vec<u64>,
    pub offs: Vec<u64>,
    pub rows: u64,
    pub dim: usize,
    pub ple: bool,
    pub pad: u64,
    #[allow(dead_code)]
    pub eos: i64,
    pub vocab: Option<u64>,
    /// The token map given as attr `map` (engram; −1 = blocked).
    pub map: Option<Vec<i64>>,
    /// The image placeholder id (engram): media rows are dead history and get no rows.
    pub media: Option<u32>,
}

/// A list attr of exactly `len` integers in `lo..=i64::MAX`, as u64.
fn list(a: &Attrs, k: &str, lo: i64, len: usize) -> Result<Vec<u64>> {
    let v = need(ints(a, k, lo, i64::MAX)?, k)?;
    if v.len() != len {
        return Err(bad(format!(
            "attr `{k}`: want {len} values, got {}",
            v.len()
        )));
    }
    Ok(v.into_iter().map(|x| x as u64).collect())
}

pub(crate) fn params(a: &Attrs) -> Result<Params> {
    let names = [
        "n",
        "heads",
        "primes",
        "mult",
        "offs",
        "rows",
        "dim",
        "hash",
        "pad",
        "eos",
        "vocab",
        "map",
        "media_token",
    ];
    only(a, &names)?;
    let n = need(int(a, "n", 2, 8)?, "n")? as usize;
    let heads = need(int(a, "heads", 1, 1 << 16)?, "heads")? as usize;
    let r = (n - 1) * heads;
    let ple = word(a, "hash", &["engram", "ple"])? == Some("ple");
    let (pad, eos, vocab) = (
        int(a, "pad", 0, i64::MAX)?,
        int(a, "eos", 0, i64::MAX)?,
        int(a, "vocab", 1, 1 << 24)?,
    );
    let map = ints(a, "map", -1, i64::MAX)?;
    let media = int(a, "media_token", 0, i64::from(u32::MAX))?.map(|v| v as u32);
    if ple && (pad.is_some() || vocab.is_some() || map.is_some() || media.is_some()) {
        return Err(bad(
            "ngram_rows: `pad`, `vocab`, `map` and `media_token` are engram attrs",
        ));
    }
    if vocab.is_some() && map.is_some() {
        return Err(bad(
            "ngram_rows: `map` is the token map given as a list; `vocab` adds it as a weight",
        ));
    }
    if !ple && eos.is_some() {
        return Err(bad("ngram_rows: `eos` is a ple attr"));
    }
    Ok(Params {
        n,
        heads,
        primes: list(a, "primes", 1, r)?,
        mult: list(a, "mult", 0, n)?,
        offs: list(a, "offs", 0, r)?,
        rows: need(int(a, "rows", 1, i64::MAX)?, "rows")? as u64,
        dim: need(int(a, "dim", 1, 1 << 20)?, "dim")? as usize,
        ple,
        pad: pad.unwrap_or(0) as u64,
        eos: if ple { need(eos, "eos")? } else { 0 },
        vocab: vocab.map(|v| v as u64),
        map,
        media,
    })
}

/// The shared eval: per sequence, the `Rows` state (token ids so far, as f32) must hold exactly
/// `pos0` ids; `rows_at(all, p, out)` pushes the `R` table rows of position `p` of `all` (history
/// then this call's ids); each row is decoded from the table; the new ids join the state.
pub(crate) fn run(
    p: &Params,
    ins: &[HostVal],
    w: &[Option<HostW<'_>>],
    st: Option<&mut HostState>,
    seqs: &[SeqRows],
    rows_at: impl Fn(&[i64], usize, &mut Vec<u64>),
) -> Result<Vec<HostVal>> {
    let [ids] = ins else {
        return Err(bad("ngram_rows: want one ids input"));
    };
    let (_, ids) = u32s(ids)?;
    let Some(Some(tw)) = w.first() else {
        return Err(bad("ngram_rows: weight `table` missing"));
    };
    let fmt = konyok_quant::format_for_ggml(tw.ggml)?;
    let rb = konyok_quant::row_bytes(fmt, p.dim)?;
    let st = st.ok_or_else(|| bad("ngram_rows: `Rows` state required"))?;
    let rw = (p.n - 1) * p.heads * p.dim;
    let mut out = vec![0f32; ids.len() * rw];
    let mut rs = Vec::new();
    for s in seqs {
        let hist = st
            .per_seq
            .get_mut(s.slot)
            .ok_or_else(|| bad("ngram_rows: no state slot"))?;
        if hist.len() != s.pos0 {
            return Err(bad(format!(
                "ngram_rows: history holds {} ids, pos0 is {}",
                hist.len(),
                s.pos0
            )));
        }
        let new = ids
            .get(s.rows.clone())
            .ok_or_else(|| bad("ngram_rows: rows out of range"))?;
        let all: Vec<i64> = hist
            .iter()
            .map(|&t| t as i64)
            .chain(new.iter().map(|&t| i64::from(t)))
            .collect();
        for (i, o) in out[s.rows.start * rw..s.rows.end * rw]
            .chunks_exact_mut(rw)
            .enumerate()
        {
            rs.clear();
            rows_at(&all, s.pos0 + i, &mut rs);
            for (&r, o) in rs.iter().zip(o.chunks_exact_mut(p.dim)) {
                let b = (r < p.rows)
                    .then(|| tw.bytes.get(r as usize * rb..(r as usize + 1) * rb))
                    .flatten()
                    .ok_or_else(|| bad(format!("ngram_rows: table row {r} out of range")))?;
                o.copy_from_slice(&konyok_quant::decode_row(fmt, b, p.dim)?);
            }
        }
        hist.extend(new.iter().map(|&t| t as f32));
    }
    Ok(vec![HostVal::F32 {
        shape: vec![ids.len(), rw],
        data: out,
    }])
}

impl Brick for NgramRows {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let p = params(a)?;
        kinds("ngram_rows", ins, &[VKind::Ids])?;
        if ins[0].dims[..] != [Dim::T] {
            return Err(bad("ngram_rows: want ids[T]"));
        }
        let mut weights = vec![WTy {
            slot: "table",
            shape: vec![p.rows, p.dim as u64],
            optional: false,
        }];
        if let Some(v) = p.vocab {
            weights.push(WTy {
                slot: "map",
                shape: vec![v],
                optional: true,
            });
        }
        Ok(Sig {
            outs: vec![ty(VKind::Act, &[((p.n - 1) * p.heads * p.dim) as u32])],
            weights,
            state: Some(StateKind::rows(RowsPlace::Host, Some(1))),
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let p = params(a)?;
        if p.ple {
            return super::ngram_rows_ple::eval(a, ins, w, st, seqs);
        }
        let map = match w.get(1) {
            Some(Some(m)) => Some(weight(m)?),
            _ => None,
        };
        let media = p.media.map(i64::from);
        let cid = |t: i64| -> i64 {
            if media == Some(t) {
                return -1;
            }
            let t = usize::try_from(t).ok();
            match (&p.map, &map) {
                (Some(m), _) => t.and_then(|t| m.get(t)).map_or(-1, |&c| c),
                (None, Some(m)) => t.and_then(|t| m.get(t)).map_or(-1, |&c| c as i64),
                (None, None) => t.map_or(-1, |t| t as i64),
            }
        };
        let outside = || bad("ngram_rows: `pad` outside the map");
        let pad = match (&p.map, &map) {
            (Some(m), _) => *m.get(p.pad as usize).ok_or_else(outside)? as u64,
            (None, Some(m)) => *m.get(p.pad as usize).ok_or_else(outside)? as u64,
            (None, None) => p.pad,
        };
        let (n_gram, n_head, mult, primes, offs) = (p.n, p.heads, &p.mult, &p.primes, &p.offs);
        run(&p, ins, w, st, seqs, |toks, pos, ids| {
            if media == Some(toks[pos]) {
                return;
            }
            let mut t = vec![0u64; n_gram];
            let mut c = cid(toks[pos]);
            let mut blocked = c < 0;
            t[0] = if blocked { pad } else { c as u64 };
            for s in 1..n_gram {
                c = if pos < s { -1 } else { cid(toks[pos - s]) };
                blocked = blocked || c < 0;
                t[s] = if blocked { pad } else { c as u64 };
            }
            let mut rolling = t[0].wrapping_mul(mult[0]);
            ids.resize((n_gram - 1) * n_head, 0);
            for o in 1..n_gram {
                rolling ^= t[o].wrapping_mul(mult[o]);
                for hh in 0..n_head {
                    let col = (o - 1) * n_head + hh;
                    ids[col] = rolling % primes[col] + offs[col];
                }
            }
        })
    }
}

konyok_core::register!(BrickRegistry, NgramRows);
