// SPDX-License-Identifier: Apache-2.0

//! A mock [`DeviceDecode`] for the M3 service tests (konyok-cache `snap`, `persist`, `device`;
//! konyok-decode `stream` includes it by path): position `i` holds a rolling hash of the inputs
//! `0..=i`, so a wrong restore or rewind shows; the model's token after a position is a function
//! of its hash (greedy; sampling is ignored). Restores check the alignment and window rules.
#![allow(clippy::unwrap_used, clippy::panic, dead_code)]

use konyok_core::{Error, Result};
use konyok_graph::{DeviceDecode, DeviceSampling, DraftSrc, SectionLayout, Snap, Verified};
use konyok_tokenizer::TokenId;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

pub const ALIGN: usize = 2;
pub const WINDOW: usize = 128;
pub const VOCAB: u32 = 50_000;
pub const STEP: Duration = Duration::from_micros(200);
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

pub fn roll(prev: u64, t: u64) -> u64 {
    prev.wrapping_mul(0x100_0000_01b3) ^ t
}

/// The model's token after a position holding `h`.
pub fn tok(h: u64) -> TokenId {
    ((h >> 13) % u64::from(VOCAB)) as TokenId
}

#[derive(Debug, Default)]
pub struct Dev {
    pub st: Vec<u64>,
    pub n_ctx: usize,
    pub saves: usize,
    pub loads: usize,
    /// Every draft is wrong from this index on (`usize::MAX`: never).
    pub draft_miss: usize,
    /// Every draft fails (a source the device cannot run).
    pub draft_fails: bool,
    /// Drafts come without confidences (the plan executor's MTP head).
    pub no_confidences: bool,
    /// The number of drafts each draft call made.
    pub made: Vec<usize>,
    /// Time its calls took by its own clock, which nothing else moves: [`STEP`] a plain step, a
    /// quarter of it each further row of a verify, a sixteenth each draft.
    pub spent: Duration,
    /// The first call that checks a draft takes this much longer.
    pub hiccup: Duration,
    /// A recurrent state: a prompt goes on only from the last multiple of 64 before the last
    /// prompt's end, and a snapshot is taken there and resumed there.
    pub end_only: bool,
    /// Where an `end_only` device can go on ([`Dev::end_only`]).
    pub whole: usize,
    /// The bytes of a snapshot are known before it is taken.
    pub reports_bytes: bool,
    /// The layout of a snapshot is known, and one of `[lo, hi)` holds the rows of those positions.
    pub by_rows: bool,
    /// A state of another engine: what a position holds is this much more.
    pub off_by: u64,
    /// Real time a whole prefill chunk and a verify take.
    pub real: (Duration, Duration),
    /// Exports fail / imports fail.
    pub export_fails: bool,
    pub import_fails: bool,
    /// ... for lack of memory.
    pub no_memory: bool,
    /// Calls by name, in order.
    pub calls: Vec<&'static str>,
}

impl Dev {
    pub fn new() -> Dev {
        Dev {
            n_ctx: 1 << 20,
            draft_miss: 2,
            ..Dev::default()
        }
    }

    fn push(&mut self, t: u64) {
        let prev = self.st.last().copied().unwrap_or(0);
        self.st.push(roll(prev, t) + self.off_by);
    }

    fn next_tok(&self) -> TokenId {
        tok(self.st.last().copied().unwrap_or(0))
    }

    /// The states of a cold run over `toks`.
    pub fn expect(toks: &[TokenId]) -> Vec<u64> {
        let mut d = Dev::new();
        toks.iter().for_each(|&t| d.push(u64::from(t)));
        d.st
    }

    /// The greedy continuation of `toks`: `n` tokens.
    pub fn greedy(toks: &[TokenId], n: usize) -> Vec<TokenId> {
        let mut d = Dev::new();
        toks.iter().for_each(|&t| d.push(u64::from(t)));
        (0..n)
            .map(|_| {
                let t = d.next_tok();
                d.push(u64::from(t));
                t
            })
            .collect()
    }
}

impl DeviceDecode for Dev {
    fn pos(&self) -> usize {
        self.st.len()
    }
    fn clock(&self) -> Instant {
        *START + self.spent
    }
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn n_vocab(&self) -> usize {
        VOCAB as usize
    }
    fn chunk(&self) -> usize {
        64
    }
    fn truncate(&mut self, pos: usize) {
        self.st.truncate(pos);
        self.whole = self.whole.min(pos);
    }
    fn resume_point(&self, shared: usize) -> usize {
        match self.end_only {
            true if self.whole <= shared => self.whole,
            true => 0,
            false => shared,
        }
    }
    fn snapshot_point(&self) -> Option<usize> {
        self.end_only.then_some(self.whole)
    }
    fn snapshot_bytes(&self, lo: usize, hi: usize) -> Option<usize> {
        let first = if self.by_rows { lo } else { 0 };
        (self.end_only || self.reports_bytes).then_some(8 * (hi - first))
    }
    fn fixed_kernels(&self) -> Option<String> {
        Some("mock".into())
    }
    fn snapshot_layout(&self) -> Vec<SectionLayout> {
        let rows = SectionLayout {
            row: 8,
            ..SectionLayout::default()
        };
        self.by_rows.then_some(rows).into_iter().collect()
    }
    fn prefill(
        &mut self,
        toks: &[TokenId],
        rows: Option<&konyok_media::Rows>,
        last: bool,
        _samp: Option<DeviceSampling>,
        _uni: &[f32],
    ) -> Result<Vec<f32>> {
        self.calls.push("prefill");
        assert!(toks.len() <= self.chunk() && self.pos() + toks.len() <= self.n_ctx);
        if toks.len() == self.chunk() {
            std::thread::sleep(self.real.0);
        }
        if self.whole == self.pos() && toks.len() == self.chunk() {
            self.whole += toks.len();
        }
        match rows {
            Some(r) => {
                assert_eq!(r.n, toks.len());
                for i in 0..r.n {
                    self.push(1 << 40 | u64::from(r.data[i * r.dim].to_bits()));
                }
            }
            None => toks.iter().for_each(|&t| self.push(u64::from(t))),
        }
        if !last {
            return Ok(Vec::new());
        }
        let mut l = vec![0.0; VOCAB as usize];
        l[self.next_tok() as usize] = 1.0;
        Ok(l)
    }
    fn chosen(&self) -> TokenId {
        self.next_tok()
    }
    fn stretch(&mut self, last: TokenId, n: usize, _uni: &[f32]) -> Result<Vec<TokenId>> {
        self.calls.push("stretch");
        self.spent += STEP * n as u32;
        self.push(u64::from(last));
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let t = self.next_tok();
            v.push(t);
            if i + 1 < n {
                self.push(u64::from(t));
            }
        }
        Ok(v)
    }
    fn verify(&mut self, toks: &[TokenId], drafts: bool, _uni: &[f32]) -> Result<Verified> {
        self.calls.push("verify");
        std::thread::sleep(self.real.1);
        assert!(toks.len() <= self.verify_cap(toks.len()));
        self.spent += STEP * (3 + toks.len() as u32) / 4;
        if toks.len() > 1 {
            self.spent += std::mem::take(&mut self.hiccup);
        }
        let mut v = Verified::default();
        for (j, &t) in toks.iter().enumerate() {
            self.push(u64::from(t));
            v.chosen.push(self.next_tok());
            if drafts && j + 1 < toks.len() {
                v.kept.push(toks[j + 1] == self.next_tok());
            }
        }
        Ok(v)
    }
    fn verify_cap(&self, m: usize) -> usize {
        m.clamp(1, 8)
    }
    fn draft(
        &mut self,
        _src: DraftSrc,
        last: TokenId,
        n: usize,
    ) -> Result<(Vec<TokenId>, Vec<f32>)> {
        self.calls.push("draft");
        if self.draft_fails {
            return Err(Error::Unsupported("no draft source".into()));
        }
        let p = self.pos();
        self.push(u64::from(last));
        let mut d = Vec::with_capacity(n);
        for i in 0..n {
            let t = self.next_tok();
            self.push(u64::from(t));
            d.push(if i >= self.draft_miss {
                (t + 1) % VOCAB
            } else {
                t
            });
        }
        self.st.truncate(p);
        self.made.push(n);
        self.spent += STEP * n as u32 / 16;
        let confidences = if self.no_confidences {
            Vec::new()
        } else {
            vec![1.0; n]
        };
        Ok((d, confidences))
    }
    fn align(&self) -> usize {
        ALIGN
    }
    fn window(&self) -> usize {
        WINDOW
    }
    fn export(&mut self, lo: usize, hi: usize) -> Result<Snap> {
        if self.export_fails {
            return Err(Error::InvalidInput("no state there".into()));
        }
        self.saves += 1;
        Ok(Snap {
            lo,
            hi,
            meta: vec![0],
            sections: vec![
                self.st[if self.by_rows { lo } else { 0 }..hi]
                    .iter()
                    .flat_map(|h| h.to_le_bytes())
                    .collect(),
            ],
        })
    }
    /// `meta[0] == 1`: a snapshot that no longer reads (a corrupt or deleted file).
    fn import(&mut self, s: &Snap, p: usize) -> Result<()> {
        if self.no_memory {
            return Err(Error::OutOfMemory("no room".into()));
        }
        if s.meta.first() == Some(&1) {
            return Err(Error::Format("payload crc".into()));
        }
        if self.import_fails || (self.end_only && p != s.hi) {
            return Err(Error::InvalidInput("not a restore point".into()));
        }
        assert!(
            p <= s.hi && p.is_multiple_of(ALIGN) && (s.lo == 0 || p >= s.lo + WINDOW),
            "load at {p} of {}..{}",
            s.lo,
            s.hi
        );
        self.loads += 1;
        self.st = s.sections[0]
            .as_chunks::<8>()
            .0
            .iter()
            .take(p)
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        self.whole = p;
        Ok(())
    }
}
