// SPDX-License-Identifier: Apache-2.0

//! Task W2-19 (S): `[model.options.extra]` → typed options (`ds:serve.rs:172–204`,
//! `q:serve.rs @m 166–300`, `hy:serve.rs 80–107`).

use konyok_core::{Error, Result};
use konyok_graph::LoadOptions;
pub use konyok_graph::drafts::Drafter;
use konyok_mdf::resolved::Spec;
use konyok_mdf::schema::SpecMode;
use std::path::PathBuf;

/// The plan executor's load options.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Opts {
    pub n_ctx: usize,
    /// `ubatch`: prefill chunk (`max_t`).
    pub ubatch: usize,
    pub drafter: Drafter,
    /// `dspark`: a drafter file other than the one found next to the model.
    pub draft_model: Option<PathBuf>,
    /// `draft_max`: the most drafts one verify checks (1 to 7; default: `spec.n_max` of the row, of
    /// the engine config, of the model definition, else 3; from an MTP head [`HEAD_DRAFTS`],
    /// or 1 with [`Opts::one_draft`]; in shared calls [`Opts::shared_drafts`]).
    pub draft_max: Option<u32>,
    /// The memory has no room for a second draft unasked: every slot holds a recurrent state for each
    /// draft it may have to take back. Set by the load ([`super::run::PlanModel::load`]).
    pub one_draft: bool,
    /// The MTP head is loaded: the model drafts from it and `mtp` is not `false`.
    pub mtp: bool,
    /// `mtp = "<path>"`: the file of an MTP head, attached at load (`attach::open`).
    pub mtp_file: Option<PathBuf>,
    pub mmproj: Option<PathBuf>,
    pub image_max_tokens: usize,
    /// `mem_budget` (bytes, expert streaming), `elastic`, `keepalive_ms`.
    pub mem_budget: Option<u64>,
    pub elastic: bool,
    pub keepalive_ms: u64,
    pub ple_prewarm: bool,
    pub residency: bool,
    /// BAT-04/07 `slots`: sequences held at once (0 and 1: one sequence, no pool; a memory
    /// budget forces one,  §3).
    pub slots: usize,
    /// `slots` absent or `"auto"`: the load picks at most `slots` sequences by the memory they
    /// take (`max_slots`, default [`AUTO_SLOTS`]).
    pub auto_slots: bool,
    /// `encode_ahead` (default off): one-row steps of the same slots are encoded while the device
    /// runs the step before; the tokens are the same either way.
    pub encode_ahead: bool,
    /// `pool_ctx`: positions of the slots' shared state pool (default `slots × n_ctx`).
    pub pool_ctx: usize,
    /// `fast = false`, or `numerics = "exact"` for the whole server: no call rounds its products,
    /// whatever its requests ask for (`konyok_graph::VerifyCall::fast`).
    pub exact: bool,
    /// `exact_layers` (default 0): the first layers of the model that never round, also in a call
    /// that may. Rounding there moves the choice of experts in all layers after them.
    pub exact_layers: u32,
    /// `prompt_cache_exact = false`: a request resumes at every position its sequence can hold,
    /// also after rows the decode kernels ran, whose bits differ from a prefill's. Default
    /// (`true`): only where a prefill from 0 stands between two whole chunks, so the output is
    /// the bits of a fresh prefill.
    pub resume_after_decode: bool,
}

/// The most slots `slots = "auto"` picks unless `max_slots` says otherwise: the rows one decode
/// call holds, so every slot decodes in every call.
pub const AUTO_SLOTS: usize = super::device::GEMV_T;
/// The most drafts of a request alone from an MTP head, unless something asks for another number. On
/// Qwen4-35B-A3B a third one gained 1 to 5 % on code and edits and lost 3 % on prose.
pub const HEAD_DRAFTS: u32 = 2;
/// The most rows a decode call of several slots is planned for ([`Opts::call_rows`]): a launch
/// carries 512 words, and the attention's has four for each row.
pub const CALL_ROWS: usize = 120;

impl Opts {
    /// Rows of a decode call at most: one per slot and its drafts from a model draft source, from
    /// [`super::device::GEMV_T`] to [`CALL_ROWS`].
    pub fn call_rows(&self) -> usize {
        let drafts = match self.drafter {
            Drafter::None | Drafter::Ngram => 0,
            Drafter::Auto | Drafter::Model | Drafter::Both => {
                let source = self.mtp || self.draft_model.is_some();
                if source {
                    self.draft_max.unwrap_or(1) as usize
                } else {
                    0
                }
            }
        };
        let rows = self.slots.saturating_mul(1 + drafts);
        rows.clamp(super::device::GEMV_T, CALL_ROWS)
    }
}

fn bad(k: &str, why: &str) -> Error {
    Error::InvalidInput(format!("options.extra.{k}: {why}"))
}

/// The boolean option `key`, `default` where it has no `value`.
fn switch(value: Option<&serde_json::Value>, key: &str, default: bool) -> Result<bool> {
    value.map_or(Ok(default), |value| {
        value
            .as_bool()
            .ok_or_else(|| bad(key, "expected a boolean"))
    })
}

/// Whether no call may round its products: the model says so (`fast = false`) or `numerics` does.
fn always_exact(fast: bool, numerics: &str) -> bool {
    !fast || numerics == "exact"
}

/// `"24G"` / `"16384M"` / `"1024K"` / plain bytes.
fn bytes(v: &serde_json::Value) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    let s = v.as_str()?.trim();
    let (n, sh) = match s.char_indices().last()? {
        (i, 'G' | 'g') => (&s[..i], 30),
        (i, 'M' | 'm') => (&s[..i], 20),
        (i, 'K' | 'k') => (&s[..i], 10),
        _ => (s, 0),
    };
    n.trim().parse::<u64>().ok()?.checked_mul(1 << sh)
}

impl Opts {
    /// What a request drafts from. `policy` is the model definition's `spec`, `head` whether an
    /// MTP head is open. A model without a policy drafts adaptively, up to [`HEAD_DRAFTS`] tokens
    /// for a request alone, one with [`Opts::one_draft`]. A separate drafter does not draft on the device yet (W2-18).
    pub fn speculation(&self, policy: Spec, head: bool) -> Option<Spec> {
        let mut spec = if policy.mode == SpecMode::Off {
            Spec {
                adaptive: true,
                ..Spec::DEFAULT
            }
        } else {
            policy
        };
        spec.mode = match self.drafter {
            Drafter::None => return None,
            Drafter::Ngram => SpecMode::Ngram,
            Drafter::Auto | Drafter::Model | Drafter::Both if head => SpecMode::Mtp,
            Drafter::Auto if spec.mode == SpecMode::Ngram => SpecMode::Ngram,
            _ => return None,
        };
        let unasked = policy.mode == SpecMode::Off && spec.mode == SpecMode::Mtp;
        let most = match unasked {
            true if self.one_draft => 1,
            true => HEAD_DRAFTS,
            false => spec.n_max,
        };
        spec.n_max = self.draft_max.unwrap_or(most);
        spec.n_min = spec.n_min.min(spec.n_max);
        Some(spec)
    }

    /// The most drafts of a request in a call it shares with others: `draft_max`, else what the model
    /// definition's `policy` says, else 1. There every draft takes a row that costs all requests time,
    /// and the calls are planned for one draft a slot ([`Opts::call_rows`]).
    pub fn shared_drafts(&self, policy: Spec) -> usize {
        let most = match policy.mode {
            SpecMode::Off => 1,
            _ => policy.n_max,
        };
        self.draft_max.unwrap_or(most) as usize
    }
    /// W2-19. Unknown values are `Error::InvalidInput` naming the key.
    pub fn of(o: &LoadOptions) -> Result<Opts> {
        let x = &o.extra;
        let get = |k: &str| x.get(k).filter(|v| !v.is_null());
        let uint = |k: &str, d: u64| -> Result<u64> {
            get(k).map_or(Ok(d), |v| {
                v.as_u64()
                    .ok_or_else(|| bad(k, "expected a non-negative integer"))
            })
        };
        let flag = |k: &str, d: bool| switch(get(k), k, d);
        let path = |k: &str| -> Result<Option<PathBuf>> {
            get(k).map_or(Ok(None), |v| match v.as_str() {
                Some(s) if !s.is_empty() => Ok(Some(PathBuf::from(s))),
                _ => Err(bad(k, "expected a path")),
            })
        };
        let ubatch = uint("ubatch", 4096)?;
        if ubatch == 0 {
            return Err(bad("ubatch", "must be > 0"));
        }
        let drafter = Drafter::of(o)?;
        let (head, mtp_file) = match get("mtp") {
            Some(v) if v.is_string() => (true, path("mtp")?),
            _ => (flag("mtp", true)?, None),
        };
        let mtp = head && drafter.uses_head();
        let mem_budget = get("mem_budget")
            .map(|v| bytes(v).ok_or_else(|| bad("mem_budget", "expected bytes or \"24G\"")))
            .transpose()?;
        let auto_slots =
            mem_budget.is_none() && get("slots").is_none_or(|v| v.as_str() == Some("auto"));
        let slots = if mem_budget.is_some() {
            1
        } else if auto_slots {
            uint("max_slots", AUTO_SLOTS as u64)?.max(1) as usize
        } else {
            uint("slots", 1)?.max(1) as usize
        };
        let numerics = konyok_config::section::<konyok_config::fixed::Numerics>();
        let pool_ctx = uint("pool_ctx", (slots * o.n_ctx) as u64)? as usize;
        Ok(Opts {
            one_draft: false,
            n_ctx: o.n_ctx,
            ubatch: ubatch as usize,
            drafter,
            draft_model: path("dspark")?,
            draft_max: konyok_graph::drafts::most_drafts(x)
                .map(|n| match n.as_u64() {
                    Some(n) => Ok(n.clamp(1, 7) as u32),
                    None => Err(bad("draft_max", "expected a non-negative integer")),
                })
                .transpose()?,
            mtp,
            mtp_file: mtp_file.filter(|_| mtp),
            mmproj: path("mmproj")?,
            image_max_tokens: uint("image_max_tokens", 1024)? as usize,
            mem_budget,
            elastic: flag("elastic", false)?,
            keepalive_ms: uint("keepalive_ms", 500)?,
            ple_prewarm: flag("ple_prewarm", true)?,
            residency: flag("residency", true)?,
            slots,
            auto_slots,
            encode_ahead: flag("encode_ahead", false)?,
            pool_ctx,
            exact: always_exact(flag("fast", true)?, &numerics.numerics),
            exact_layers: u32::try_from(uint("exact_layers", 0)?).unwrap_or(u32::MAX),
            resume_after_decode: !flag("prompt_cache_exact", true)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_numerics_win_over_a_fast_model() {
        for numerics in ["default", "fast"] {
            assert!(!always_exact(true, numerics), "{numerics}");
            assert!(always_exact(false, numerics), "{numerics}");
        }
        assert!(always_exact(true, "exact"));
        assert!(always_exact(false, "exact"));
    }
}
