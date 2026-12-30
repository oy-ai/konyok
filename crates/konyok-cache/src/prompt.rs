// SPDX-License-Identifier: Apache-2.0

//! Prompt cache: reuse the processed prefix of earlier requests (ARCHITECTURE.md §8.2).
//!
//! * **Key** = a hash chain over token blocks (block = KV page, so a matched block is a whole shared
//!   page): `h_0 = H(seed, block_0)`, `h_i = H(h_{i-1}, block_i)`. A lookup walks the request's
//!   blocks through the index while they match, then verifies the candidates token by token (a hash
//!   collision can never restore wrong state) and extends the common prefix into the partial block.
//! * **An entry** holds the shared K/V and rows pages of its tokens (reference-counted pool pages,
//!   no copy) and, for hybrid models, the recurrent-state checkpoints taken while its request was processed
//!   (every `checkpoint_every` prefill tokens, at the end of the prompt, and at the end of the
//!   request). GDN state is not positional, so a hit restores the **latest checkpoint within the
//!   common prefix** (K/V and rows are truncated to the same position) and the rest is re-prefilled. At least
//!   one token is always re-processed, because the scheduler needs fresh logits.
//! * **Memory**: KV pages live inside the paged pool's reservation; every checkpoint holds its own
//!   reservation (taken through the [`MemoryReservation`] hook). A refused checkpoint first evicts
//!   entries by the policy, then is skipped. `max_entries` and `max_checkpoint_bytes` cap the cache;
//!   the scheduler evicts (by policy) when KV pages run out.
//! * **Eviction** order is a [`CachePolicy`] plugin: the entry with the lowest score goes first.
//!
//! Persistence to disk (backlog: persistent shared prefix cache) is a later policy plugin.

use crate::memory::MemoryReservation;
use crate::paged::{PageRun, PagedKvStore};
use crate::persist::DiskOpts;
use crate::seq::{PagedSequenceCache, StateCheckpoint};
use crate::snap::CacheOpts;
use konyok_core::{Bytes, Error, ErrorKind, Plugin, Result, declare_registry, register};
use konyok_graph::cache::SequenceCache;
use konyok_graph::cache::{CacheLayout, LayerCacheKind};
use konyok_tokenizer::TokenId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;

/// What an eviction policy sees about one entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryStats {
    /// KV pages it references plus its checkpoints.
    pub bytes: Bytes,
    pub tokens: usize,
    pub hits: u64,
    /// Monotonic "last used" tick.
    pub last_used: u64,
}

/// Prompt-cache eviction policy.
pub trait CachePolicy: Plugin {
    /// Lower score = evicted first.
    fn score(&self, e: &EntryStats) -> f64;
}

declare_registry!(
    /// Every compiled-in prompt-cache policy.
    pub CachePolicyRegistry => dyn CachePolicy
);

/// Least recently used.
#[derive(Debug)]
pub struct Lru;

impl Plugin for Lru {
    fn id(&self) -> &'static str {
        "lru"
    }
    fn description(&self) -> &'static str {
        "evict the least recently used prefix first"
    }
}

impl CachePolicy for Lru {
    fn score(&self, e: &EntryStats) -> f64 {
        e.last_used as f64
    }
}

register!(CachePolicyRegistry, Lru);

/// Prompt-cache settings of a model entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PromptCacheConfig {
    pub enabled: bool,
    /// Eviction policy (a [`CachePolicyRegistry`] id).
    pub policy: String,
    pub max_entries: usize,
    /// Cap on the bytes of checkpoints entries keep (reservations apply on top).
    pub max_checkpoint_bytes: Bytes,
    /// During prefill, checkpoint the recurrent state at the end of the first chunk that reaches
    /// this many tokens past the previous checkpoint (0 = only at the end of the prompt).
    pub checkpoint_every: usize,
    /// The snapshots of a model that decodes on its own device sequences
    /// ([`crate::snap::PromptCache`]); from the model's load options, not from here.
    #[serde(skip)]
    pub device: CacheOpts,
    /// The files behind those snapshots (`None`: none); from the model's load options too.
    #[serde(skip)]
    pub disk: Option<DiskOpts>,
}

impl Default for PromptCacheConfig {
    fn default() -> Self {
        PromptCacheConfig {
            enabled: true,
            policy: "lru".into(),
            max_entries: 16,
            max_checkpoint_bytes: Bytes::gib(2),
            checkpoint_every: 4096,
            device: CacheOpts::default(),
            disk: None,
        }
    }
}

/// Counters for `/status` and the L3 measurement.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCacheStats {
    pub lookups: u64,
    pub hits: u64,
    /// Prompt tokens not re-processed thanks to hits.
    pub tokens_saved: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub checkpoints_taken: u64,
    /// Checkpoints skipped because the reservation was refused even after eviction.
    pub checkpoints_refused: u64,
    pub entries: usize,
    pub checkpoint_bytes: Bytes,
    /// Snapshots of device sequences that were not taken or not restored, by reason.
    #[serde(default)]
    pub refused: BTreeMap<String, u64>,
    /// Hits that were read from a file.
    #[serde(default)]
    pub disk_hits: u64,
    /// Snapshot files and their bytes now.
    #[serde(default)]
    pub disk_entries: usize,
    #[serde(default)]
    pub disk_bytes: Bytes,
    /// Bytes written to snapshot files since the model was loaded.
    #[serde(default)]
    pub disk_written: Bytes,
    /// ... and today (UTC), whether or not the server was restarted.
    #[serde(default)]
    pub disk_written_today: Bytes,
    /// Snapshot files that could not be written.
    #[serde(default)]
    pub disk_write_errors: u64,
}

/// A successful lookup.
#[derive(Debug)]
pub struct PromptHit {
    /// The restored sequence, at position [`reused`](Self::reused).
    pub cache: PagedSequenceCache,
    /// Tokens restored (not re-processed).
    pub reused: usize,
    /// Tokens the request shares with the entry (≥ `reused`).
    pub common_prefix: usize,
    /// The checkpoint position restored (hybrid models), `None` for KV-only models.
    pub checkpoint: Option<usize>,
}

struct Entry {
    tokens: Vec<TokenId>,
    hashes: Vec<u64>,
    kv: Vec<Option<PageRun>>,
    /// Sorted by position, distinct positions.
    checkpoints: Vec<StateCheckpoint>,
    kv_pages: usize,
    hits: u64,
    last_used: u64,
}

impl Entry {
    fn checkpoint_bytes(&self) -> Bytes {
        self.checkpoints
            .iter()
            .fold(Bytes::ZERO, |a, c| a.saturating_add(c.bytes()))
    }
}

/// The prompt cache of one loaded model.
pub struct PromptCache {
    cfg: PromptCacheConfig,
    policy: &'static dyn CachePolicy,
    block: usize,
    page_bytes: Bytes,
    mem: Arc<dyn MemoryReservation>,
    owner: String,
    entries: BTreeMap<u64, Entry>,
    /// chain hash of block i -> entries whose block i has it
    index: HashMap<u64, Vec<u64>>,
    next_id: u64,
    tick: u64,
    stats: PromptCacheStats,
}

impl fmt::Debug for PromptCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PromptCache")
            .field("policy", &self.policy.id())
            .field("entries", &self.entries.len())
            .field("stats", &self.stats)
            .finish()
    }
}

const SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a over the previous chain hash and the block's tokens (stable across runs and builds, so
/// a later on-disk cache can use the same keys).
fn chain(prev: u64, block: &[TokenId]) -> u64 {
    let mut h = SEED;
    for b in prev.to_le_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for t in block {
        for b in t.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The hash chain over the full blocks of `tokens`.
pub fn block_hashes(tokens: &[TokenId], block: usize) -> Vec<u64> {
    if block == 0 {
        return Vec::new();
    }
    let mut prev = SEED;
    tokens
        .chunks_exact(block)
        .map(|b| {
            prev = chain(prev, b);
            prev
        })
        .collect()
}

/// The reusable prefix of two prompts with images: `lcp` (their common token prefix)
/// cut at the first span whose `(at, n, key)` differs between `a` and `b` (spans in order), and
/// never inside a span of `a` (it then ends at that span's `at`).
pub fn media_prefix(lcp: usize, a: &[(usize, usize, u64)], b: &[(usize, usize, u64)]) -> usize {
    let mut r = lcp;
    for i in 0..a.len().max(b.len()) {
        let (x, y) = (a.get(i), b.get(i));
        if x != y {
            let cut = x.into_iter().chain(y).map(|s| s.0).min().unwrap_or(r);
            r = r.min(cut);
            break;
        }
    }
    for &(at, n, _) in a {
        if at < r && r < at + n {
            r = at;
        }
    }
    r
}

fn common_prefix(a: &[TokenId], b: &[TokenId]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl PromptCache {
    /// A cache whose blocks are the pages of `store`; checkpoints reserve through `mem` as `owner`.
    pub fn new(
        cfg: PromptCacheConfig,
        store: &PagedKvStore,
        mem: Arc<dyn MemoryReservation>,
        owner: &str,
    ) -> Result<PromptCache> {
        let policy = CachePolicyRegistry::require(&cfg.policy)?;
        Ok(PromptCache {
            policy,
            block: store.page_tokens(),
            page_bytes: store.page_bytes(),
            mem,
            owner: owner.to_string(),
            entries: BTreeMap::new(),
            index: HashMap::new(),
            next_id: 0,
            tick: 0,
            stats: PromptCacheStats::default(),
            cfg,
        })
    }

    pub fn config(&self) -> &PromptCacheConfig {
        &self.cfg
    }

    pub fn stats(&self) -> PromptCacheStats {
        let mut s = self.stats.clone();
        s.entries = self.entries.len();
        s.checkpoint_bytes = self
            .entries
            .values()
            .fold(Bytes::ZERO, |a, e| a.saturating_add(e.checkpoint_bytes()));
        s
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The token sequences of the entries, oldest id first (tests, `/status`).
    pub fn entry_tokens(&self) -> Vec<&[TokenId]> {
        self.entries.values().map(|e| e.tokens.as_slice()).collect()
    }

    fn tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn entry_stats(&self, e: &Entry) -> EntryStats {
        EntryStats {
            bytes: Bytes(self.page_bytes.0.saturating_mul(e.kv_pages as u64))
                .saturating_add(e.checkpoint_bytes()),
            tokens: e.tokens.len(),
            hits: e.hits,
            last_used: e.last_used,
        }
    }

    /// Find the longest cached prefix of `tokens` and restore it into a new sequence. `None` on a
    /// miss (including when nothing restorable lies within the common prefix).
    pub fn lookup(
        &mut self,
        tokens: &[TokenId],
        store: &PagedKvStore,
        layout: &CacheLayout,
        n_ctx: usize,
    ) -> Result<Option<PromptHit>> {
        self.stats.lookups += 1;
        if !self.cfg.enabled || tokens.len() < 2 {
            return Ok(None);
        }
        let hashes = block_hashes(tokens, self.block);
        let mut candidates: &[u64] = &[];
        for h in &hashes {
            match self.index.get(h) {
                Some(ids) if !ids.is_empty() => candidates = ids,
                _ => break,
            }
        }
        let mut best: Option<(usize, u64)> = None;
        for &id in candidates {
            if let Some(e) = self.entries.get(&id) {
                let lcp = common_prefix(tokens, &e.tokens);
                if best.is_none_or(|(b, bid)| lcp > b || (lcp == b && id > bid)) {
                    best = Some((lcp, id));
                }
            }
        }
        let Some((lcp, id)) = best else {
            return Ok(None);
        };
        let cap = lcp.min(tokens.len() - 1).min(n_ctx);
        let hybrid = layout
            .layers
            .iter()
            .any(|k| matches!(k, LayerCacheKind::Recurrent { .. }));
        let Some(e) = self.entries.get(&id) else {
            return Ok(None);
        };
        let (pos, ck) = if hybrid {
            match e.checkpoints.iter().rev().find(|c| c.pos() <= cap) {
                Some(c) => (c.pos(), Some(c)),
                None => (0, None),
            }
        } else {
            (cap, None)
        };
        if pos == 0 {
            return Ok(None);
        }
        let cache = PagedSequenceCache::restore(store, layout, n_ctx, &e.kv, ck, pos)?;
        let checkpoint = ck.map(StateCheckpoint::pos);
        let t = self.tick();
        if let Some(e) = self.entries.get_mut(&id) {
            e.hits += 1;
            e.last_used = t;
        }
        self.stats.hits += 1;
        self.stats.tokens_saved += pos as u64;
        Ok(Some(PromptHit {
            cache,
            reused: pos,
            common_prefix: lcp,
            checkpoint,
        }))
    }

    /// Take a checkpoint of `cache` now. A refused reservation evicts entries by the policy and
    /// retries; when nothing is left to evict it is skipped (`None`, counted as refused).
    pub fn take_checkpoint(
        &mut self,
        cache: &PagedSequenceCache,
    ) -> Result<Option<StateCheckpoint>> {
        if !self.cfg.enabled || !cache.has_recurrent() {
            return Ok(None);
        }
        loop {
            match cache.checkpoint(self.mem.as_ref(), &self.owner) {
                Ok(c) => {
                    self.stats.checkpoints_taken += 1;
                    return Ok(Some(c));
                }
                Err(e) if e.kind() == ErrorKind::OutOfMemory => {
                    if !self.evict_one() {
                        self.stats.checkpoints_refused += 1;
                        return Ok(None);
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Remember the sequence `cache` whose processed tokens are `tokens` (`tokens.len()` must be
    /// `cache.n_past()`), with the checkpoints taken while processing it. Entries shorter than one
    /// block, and hybrid entries without a checkpoint, cannot be restored and are not kept.
    pub fn insert(
        &mut self,
        tokens: &[TokenId],
        cache: &PagedSequenceCache,
        mut checkpoints: Vec<StateCheckpoint>,
    ) -> Result<()> {
        if !self.cfg.enabled {
            return Ok(());
        }
        let n = cache.n_past();
        if tokens.len() != n {
            return Err(Error::Internal(format!(
                "prompt cache insert: {} tokens for a sequence at {n}",
                tokens.len()
            )));
        }
        checkpoints.retain(|c| c.pos() > 0 && c.pos() <= n);
        checkpoints.sort_by_key(StateCheckpoint::pos);
        checkpoints.dedup_by_key(|c| c.pos());
        if n < self.block || (cache.has_recurrent() && checkpoints.is_empty()) {
            return Ok(());
        }
        let t = self.tick();
        if let Some((_, e)) = self.entries.iter_mut().find(|(_, e)| e.tokens == tokens) {
            e.last_used = t;
            for c in checkpoints {
                if let Err(i) = e
                    .checkpoints
                    .binary_search_by_key(&c.pos(), StateCheckpoint::pos)
                {
                    e.checkpoints.insert(i, c);
                }
            }
            return self.enforce_limits();
        }
        let kv = cache.share_kv(n)?;
        let hashes = block_hashes(tokens, self.block);
        let id = self.next_id;
        self.next_id += 1;
        for h in &hashes {
            self.index.entry(*h).or_default().push(id);
        }
        self.entries.insert(
            id,
            Entry {
                tokens: tokens.to_vec(),
                hashes,
                kv,
                checkpoints,
                kv_pages: n.div_ceil(self.block),
                hits: 0,
                last_used: t,
            },
        );
        self.stats.inserts += 1;
        self.enforce_limits()
    }

    fn enforce_limits(&mut self) -> Result<()> {
        loop {
            let s = self.stats();
            if s.entries <= self.cfg.max_entries
                && s.checkpoint_bytes <= self.cfg.max_checkpoint_bytes
            {
                return Ok(());
            }
            if !self.evict_one() {
                return Ok(());
            }
        }
    }

    /// The id the policy evicts next (lowest score, ties -> oldest id).
    fn victim(&self) -> Option<u64> {
        let mut best: Option<(f64, u64)> = None;
        for (&id, e) in &self.entries {
            let s = self.policy.score(&self.entry_stats(e));
            let s = if s.is_nan() { f64::NEG_INFINITY } else { s };
            if best.is_none_or(|(b, _)| s < b) {
                best = Some((s, id));
            }
        }
        best.map(|(_, id)| id)
    }

    /// Evict one entry by the policy (its pages and checkpoint reservations are released once no
    /// sequence shares them). `false` when the cache is empty.
    pub fn evict_one(&mut self) -> bool {
        let Some(id) = self.victim() else {
            return false;
        };
        if let Some(e) = self.entries.remove(&id) {
            for h in &e.hashes {
                if let Some(ids) = self.index.get_mut(h) {
                    ids.retain(|&x| x != id);
                    if ids.is_empty() {
                        self.index.remove(h);
                    }
                }
            }
            self.stats.evictions += 1;
        }
        true
    }

    /// Drop every entry.
    pub fn clear(&mut self) {
        while self.evict_one() {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_hashes_depend_on_the_whole_prefix() {
        let a = block_hashes(&[1, 2, 3, 4, 5, 6, 7], 3);
        let b = block_hashes(&[1, 2, 3, 4, 5, 6], 3);
        let c = block_hashes(&[9, 2, 3, 4, 5, 6], 3);
        assert_eq!(a.len(), 2);
        assert_eq!(a, b);
        assert_ne!(a[1], c[1]);
        assert!(block_hashes(&[1, 2], 3).is_empty());
        assert!(block_hashes(&[1, 2], 0).is_empty());
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 4, 5]), 2);
    }

    #[test]
    fn lru_scores_by_last_use() {
        let e = |last_used| EntryStats {
            bytes: Bytes::ZERO,
            tokens: 1,
            hits: 0,
            last_used,
        };
        assert!(Lru.score(&e(1)) < Lru.score(&e(2)));
        assert!(CachePolicyRegistry::require("lru").is_ok());
    }
}
