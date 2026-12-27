// SPDX-License-Identifier: Apache-2.0

//! The model scheduler: fair GPU time between models that cannot be resident together
//! (`docs/scheduler.md`).
//!
//! Models of an `exclusive` group (DeepSeek and Qwen3.8 on Apple M-series: ~405 + ~90 GB wired of 512) take
//! turns on the GPU. Without a scheduler the registry serves whoever asks first and waits for the
//! other model to go idle; a model with steady traffic (an agent loop) then holds the GPU forever
//! and the other model's requests wait until `swap_timeout_s`. Here every request for a scheduled
//! model takes a ticket in that model's queue first ([`Policy`]):
//!
//! * the **active** model serves its queue in a burst (`max_inflight` requests at a time, by
//!   priority with aging);
//! * it gives the GPU up — at a request boundary, never inside a stream — when another model's
//!   oldest request has waited longer than a threshold derived from the measured switch cost
//!   (`switch_factor` x (load time of both), clamped to `[min_wait_s, max_wait_s]`, scaled by the
//!   class of the work the active model is doing), or when its quantum (`quantum_s`) has run out
//!   while others wait, or when it has had nothing to do for `idle_grace_s`;
//! * a model that just got the GPU keeps it for at least `min_hold_s` (or its own load time,
//!   whichever is longer) unless it runs out of work: hysteresis, no thrash;
//! * priority classes from the request (`x-hh-priority: interactive | agent | background`, default
//!   interactive): the waiting time counts with weight 1 / 0.5 / 0.25 (`weight_*`), so background
//!   work ages more slowly but never starves.
//!
//! [`Policy`] is pure (a simulated clock drives it in the tests); the registry's async acquire
//! wraps it ([`crate::registry::ModelRegistry::acquire`]).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

/// A request's priority class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    /// Chat from a person: the default.
    Interactive,
    /// Agent steps (tool loops).
    Agent,
    /// Digest, batch, embeddings of a backlog.
    Background,
}

impl Class {
    pub const ALL: [Class; 3] = [Class::Interactive, Class::Agent, Class::Background];

    /// From a header value (`interactive`/`chat`/`high`, `agent`/`normal`, `background`/`batch`/
    /// `low`/`bulk`); `None` for anything else.
    pub fn parse(s: &str) -> Option<Class> {
        match s.trim().to_ascii_lowercase().as_str() {
            "interactive" | "chat" | "high" | "user" => Some(Class::Interactive),
            "agent" | "normal" | "tool" => Some(Class::Agent),
            "background" | "batch" | "low" | "bulk" | "digest" => Some(Class::Background),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Class::Interactive => "interactive",
            Class::Agent => "agent",
            Class::Background => "background",
        }
    }

    fn base(self) -> f64 {
        match self {
            Class::Interactive => 2.0,
            Class::Agent => 1.0,
            Class::Background => 0.0,
        }
    }
}

tokio::task_local! {
    /// The class of the request being handled (the server sets it from `x-hh-priority`).
    pub static REQUEST_CLASS: Class;
}

/// The class of the current request ([`REQUEST_CLASS`]; interactive outside a scope).
pub fn current_class() -> Class {
    REQUEST_CLASS.try_with(|c| *c).unwrap_or(Class::Interactive)
}

fn default_mode() -> String {
    "fair".into()
}
fn d_quantum() -> f64 {
    90.0
}
fn d_min_hold() -> f64 {
    15.0
}
fn d_idle_grace() -> f64 {
    2.0
}
fn d_factor() -> f64 {
    1.0
}
fn d_min_wait() -> f64 {
    10.0
}
fn d_max_wait() -> f64 {
    120.0
}
fn d_cost() -> f64 {
    30.0
}
fn d_w_i() -> f64 {
    1.0
}
fn d_w_a() -> f64 {
    0.5
}
fn d_w_b() -> f64 {
    0.25
}
fn d_aging() -> f64 {
    60.0
}
fn d_inflight() -> usize {
    1
}

/// Per-model scheduler settings (`[scheduler.model.<id>]`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelSched {
    /// Requests running at once (0 = unlimited); default `[scheduler] max_inflight`.
    pub max_inflight: Option<usize>,
    /// Switch-in cost before the first measured load, seconds; default `default_switch_cost_s`.
    pub switch_cost_s: Option<f64>,
    /// Files kept warm in the page cache besides the weights' shards and the file paths in
    /// `[model.options.extra]` (a drafter found next to the model, ...).
    pub warm_files: Vec<PathBuf>,
}

/// Page-cache warming and habits (`[scheduler.warm]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WarmConfig {
    /// Warm models in the background at all (hints, habits, after a switch away).
    pub enabled: bool,
    /// Warming reads only while the free memory stays above this (GiB): it fills free pages and
    /// never pushes other cached files or anyone's memory out.
    pub reserve_free_gib: u64,
    /// A model used within this many seconds is kept warm after it was switched away from.
    pub keep_warm_s: u64,
    /// Count requests per model and hour of day and keep the usual models of the coming hour warm.
    pub habits: bool,
    /// Share of a model's requests in an hour-of-day bucket (over all scheduled models) above which
    /// that hour counts as its habit.
    pub habit_min_share: f64,
    /// Where habits survive restarts (JSON); unset = memory only.
    pub state_file: Option<PathBuf>,
    /// May `POST /api/hint` load a model (not only warm its pages) when every model it may not
    /// co-reside with has been idle (no request running or waiting) for `hint_idle_s`?
    pub hint_load: bool,
    pub hint_idle_s: f64,
    /// Seconds between background warm passes.
    pub tick_s: u64,
    /// Read a scheduled model's files ahead of its loader (sequentially, `preread_threads`
    /// readers): a cold load then runs at the SSD's speed instead of page fault by page fault.
    pub preread: bool,
    pub preread_threads: usize,
    /// Before that read, drop from the page cache the files of unloaded models that may not
    /// co-reside with the incoming one (least recently used first), as much as the incoming
    /// model's missing pages and its other memory need beyond the free memory
    /// ([`crate::warm::drop_cached`]): the kernel would push them out during the read anyway,
    /// slower, and took back pages the read had just brought in.
    pub drop_exclusive: bool,
}

impl Default for WarmConfig {
    fn default() -> Self {
        WarmConfig {
            enabled: true,
            reserve_free_gib: 48,
            keep_warm_s: 3600,
            habits: true,
            habit_min_share: 0.2,
            state_file: None,
            hint_load: true,
            hint_idle_s: 30.0,
            tick_s: 60,
            preread: true,
            preread_threads: 4,
            drop_exclusive: true,
        }
    }
}

/// `[scheduler]` in the serve config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SchedulerConfig {
    /// `fair` (this scheduler) | `off` (the old behaviour: first come; a model waits until the
    /// models it may not co-reside with are idle, up to `swap_timeout_s`).
    #[serde(default = "default_mode")]
    pub mode: String,
    /// Scheduled model ids; absent = every natively loaded model named in an `exclusive` group.
    pub models: Option<Vec<String>>,
    /// Longest burst while another model waits (seconds).
    #[serde(default = "d_quantum")]
    pub quantum_s: f64,
    /// Shortest burst after a switch (unless the model runs out of work); its own load time if longer.
    #[serde(default = "d_min_hold")]
    pub min_hold_s: f64,
    /// An active model idle (nothing running or queued) this long gives the GPU up at once.
    #[serde(default = "d_idle_grace")]
    pub idle_grace_s: f64,
    /// Waiting threshold = `switch_factor` x (switch-in cost of both models), clamped:
    #[serde(default = "d_factor")]
    pub switch_factor: f64,
    #[serde(default = "d_min_wait")]
    pub min_wait_s: f64,
    #[serde(default = "d_max_wait")]
    pub max_wait_s: f64,
    /// Switch-in cost of a model before its first measured load.
    #[serde(default = "d_cost")]
    pub default_switch_cost_s: f64,
    /// Waiting-time weights per class (aging speed).
    #[serde(default = "d_w_i")]
    pub weight_interactive: f64,
    #[serde(default = "d_w_a")]
    pub weight_agent: f64,
    #[serde(default = "d_w_b")]
    pub weight_background: f64,
    /// Within one model's queue: priority = class base (2 / 1 / 0) + waited seconds / `aging_s`.
    #[serde(default = "d_aging")]
    pub aging_s: f64,
    /// Requests of one scheduled model running at once (0 = unlimited). The native DeepSeek and
    /// Qwen engines run one sequence at a time anyway; 1 keeps the order (and the priority) here.
    #[serde(default = "d_inflight")]
    pub max_inflight: usize,
    #[serde(default)]
    pub warm: WarmConfig,
    #[serde(default, rename = "model")]
    pub per_model: BTreeMap<String, ModelSched>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        SchedulerConfig {
            mode: default_mode(),
            models: None,
            quantum_s: d_quantum(),
            min_hold_s: d_min_hold(),
            idle_grace_s: d_idle_grace(),
            switch_factor: d_factor(),
            min_wait_s: d_min_wait(),
            max_wait_s: d_max_wait(),
            default_switch_cost_s: d_cost(),
            weight_interactive: d_w_i(),
            weight_agent: d_w_a(),
            weight_background: d_w_b(),
            aging_s: d_aging(),
            max_inflight: d_inflight(),
            warm: WarmConfig::default(),
            per_model: BTreeMap::new(),
        }
    }
}

impl SchedulerConfig {
    pub fn enabled(&self) -> bool {
        self.mode == "fair"
    }

    pub fn validate(&self) -> konyok_core::Result<()> {
        if !matches!(self.mode.as_str(), "fair" | "off") {
            return Err(konyok_core::Error::InvalidInput(format!(
                "[scheduler] mode {:?}: fair | off",
                self.mode
            )));
        }
        let pos = [
            self.quantum_s,
            self.min_wait_s,
            self.max_wait_s,
            self.weight_interactive,
            self.weight_agent,
            self.weight_background,
            self.aging_s,
        ];
        if pos.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(konyok_core::Error::InvalidInput(
                "[scheduler] quantum_s, min/max_wait_s, weights and aging_s must be > 0".into(),
            ));
        }
        if self.min_wait_s > self.max_wait_s {
            return Err(konyok_core::Error::InvalidInput(
                "[scheduler] min_wait_s > max_wait_s".into(),
            ));
        }
        Ok(())
    }

    pub fn weight(&self, c: Class) -> f64 {
        match c {
            Class::Interactive => self.weight_interactive,
            Class::Agent => self.weight_agent,
            Class::Background => self.weight_background,
        }
    }
}

/// One waiting request.
#[derive(Debug, Clone)]
struct Waiting {
    id: u64,
    class: Class,
    arrived: Duration,
}

/// Wait statistics of one model and class.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaitStats {
    pub granted: u64,
    pub cancelled: u64,
    pub wait_sum_s: f64,
    pub wait_max_s: f64,
}

#[derive(Debug, Clone)]
struct Mq {
    name: String,
    waiting: Vec<Waiting>,
    /// Granted tickets still running: id -> class.
    running: BTreeMap<u64, Class>,
    max_inflight: usize,
    active: bool,
    draining: bool,
    /// When it became active.
    since: Duration,
    /// Since when it has had nothing running or queued (while active).
    idle_since: Option<Duration>,
    /// Believed resident (the registry's view when synced; the policy's own after a switch).
    hot: bool,
    /// Switch-in cost (seconds): measured load time (EWMA), else the configured default.
    cost: f64,
    measured: bool,
    activations: u64,
    stats: BTreeMap<Class, WaitStats>,
}

/// A model's state on the scheduler's status.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSchedStatus {
    pub id: String,
    pub active: bool,
    pub draining: bool,
    pub hot: bool,
    pub running: usize,
    pub waiting: usize,
    pub oldest_wait_s: Option<f64>,
    pub held_s: Option<f64>,
    pub switch_cost_s: f64,
    pub cost_measured: bool,
    pub activations: u64,
    pub waits: BTreeMap<String, WaitStats>,
}

/// What a switch decision was based on (log and status).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwitchReason {
    Idle,
    Quantum,
    Waited,
}

/// One switch on the record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwitchRecord {
    pub at_s: f64,
    pub from: String,
    pub to: String,
    pub reason: SwitchReason,
}

/// The scheduling policy over `n` models with a conflict relation. Pure: the caller passes the
/// time.
#[derive(Debug, Clone)]
pub struct Policy {
    cfg: SchedulerConfig,
    m: Vec<Mq>,
    conflict: Vec<Vec<bool>>,
    next_id: u64,
    /// Ticket id -> model of every ticket the policy knows (waiting or running).
    owner: BTreeMap<u64, usize>,
    /// Activations of a model while a model it conflicts with was resident (a load + an unload).
    pub switches: u64,
    /// Switch decisions (most recent last; at most 64 kept).
    pub log: Vec<SwitchRecord>,
    /// Pending reason of the drain started on each model (index of the model it drains for).
    drain_for: BTreeMap<usize, (usize, SwitchReason)>,
}

const LOG_MAX: usize = 64;

impl Policy {
    /// `models`: ids in policy order; `conflict(a, b)`: may not be resident together.
    pub fn new(
        cfg: SchedulerConfig,
        models: &[String],
        conflict: impl Fn(&str, &str) -> bool,
    ) -> Policy {
        let m = models
            .iter()
            .map(|id| {
                let pm = cfg.per_model.get(id);
                Mq {
                    name: id.clone(),
                    waiting: Vec::new(),
                    running: BTreeMap::new(),
                    max_inflight: pm.and_then(|p| p.max_inflight).unwrap_or(cfg.max_inflight),
                    active: false,
                    draining: false,
                    since: Duration::ZERO,
                    idle_since: None,
                    hot: false,
                    cost: pm
                        .and_then(|p| p.switch_cost_s)
                        .unwrap_or(cfg.default_switch_cost_s),
                    measured: false,
                    activations: 0,
                    stats: BTreeMap::new(),
                }
            })
            .collect::<Vec<_>>();
        let conflict = models
            .iter()
            .map(|a| models.iter().map(|b| a != b && conflict(a, b)).collect())
            .collect();
        Policy {
            cfg,
            m,
            conflict,
            next_id: 1,
            owner: BTreeMap::new(),
            switches: 0,
            log: Vec::new(),
            drain_for: BTreeMap::new(),
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn len(&self) -> usize {
        self.m.len()
    }

    pub fn is_empty(&self) -> bool {
        self.m.is_empty()
    }

    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.m.iter().position(|q| q.name == id)
    }

    pub fn name(&self, i: usize) -> &str {
        &self.m[i].name
    }

    pub fn conflicts(&self, a: usize, b: usize) -> bool {
        self.conflict[a][b]
    }

    /// A request for model `i` arrives; returns its ticket.
    pub fn arrive(&mut self, i: usize, class: Class, now: Duration) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let q = &mut self.m[i];
        q.waiting.push(Waiting {
            id,
            class,
            arrived: now,
        });
        q.idle_since = None;
        self.owner.insert(id, i);
        id
    }

    /// The ticket's request ended (granted: finished; waiting: cancelled).
    pub fn release(&mut self, id: u64, now: Duration) {
        let Some(i) = self.owner.remove(&id) else {
            return;
        };
        let q = &mut self.m[i];
        if q.running.remove(&id).is_none()
            && let Some(k) = q.waiting.iter().position(|w| w.id == id)
        {
            let w = q.waiting.remove(k);
            q.stats.entry(w.class).or_default().cancelled += 1;
        }
        if q.running.is_empty() && q.waiting.is_empty() {
            q.idle_since = Some(now);
        }
    }

    /// Is the ticket granted (running)?
    pub fn is_running(&self, id: u64) -> bool {
        self.owner
            .get(&id)
            .is_some_and(|&i| self.m[i].running.contains_key(&id))
    }

    /// A loaded model holds `slots` device sequences: without a configured
    /// `[scheduler.model.<id>] max_inflight` it runs that many requests at once (the device
    /// batches them; more wait in its queue).
    pub fn model_slots(&mut self, i: usize, slots: usize) {
        let configured = self
            .cfg
            .per_model
            .get(&self.m[i].name)
            .and_then(|p| p.max_inflight)
            .is_some();
        if !configured && self.m[i].max_inflight != 0 {
            self.m[i].max_inflight = self.m[i].max_inflight.max(slots);
        }
    }

    /// The registry's view of residency (a TTL unload, an admin load, a model loaded by a request
    /// the scheduler does not see).
    pub fn set_hot(&mut self, i: usize, hot: bool) {
        self.m[i].hot = hot;
    }

    pub fn is_hot(&self, i: usize) -> bool {
        self.m[i].hot
    }

    /// A measured load of model `i` (seconds): the switch-in cost becomes an EWMA of the loads.
    pub fn observe_load(&mut self, i: usize, secs: f64) {
        if !secs.is_finite() || secs < 0.0 {
            return;
        }
        let q = &mut self.m[i];
        q.cost = if q.measured {
            0.5 * q.cost + 0.5 * secs
        } else {
            secs
        };
        q.measured = true;
    }

    pub fn cost(&self, i: usize) -> f64 {
        self.m[i].cost
    }

    pub fn active(&self) -> Vec<usize> {
        (0..self.m.len()).filter(|&i| self.m[i].active).collect()
    }

    /// Weighted wait of model `i`'s longest-waiting request (0 when none waits).
    fn eff_wait(&self, i: usize, now: Duration) -> f64 {
        self.m[i]
            .waiting
            .iter()
            .map(|w| now.saturating_sub(w.arrived).as_secs_f64() * self.cfg.weight(w.class))
            .fold(0.0, f64::max)
    }

    /// The highest class model `i` is serving or has queued.
    fn best_class(&self, i: usize) -> Option<Class> {
        let q = &self.m[i];
        q.running
            .values()
            .copied()
            .chain(q.waiting.iter().map(|w| w.class))
            .min()
    }

    /// The waiting threshold before `b` may take the GPU from `a`.
    pub fn threshold(&self, a: usize, b: usize) -> f64 {
        let c = &self.cfg;
        let base =
            (c.switch_factor * (self.m[a].cost + self.m[b].cost)).clamp(c.min_wait_s, c.max_wait_s);
        let scale = self
            .best_class(a)
            .map(|k| c.weight(k) / c.weight_interactive)
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        base * scale
    }

    /// Should active model `a` give the GPU up for waiting model `b`?
    fn should_switch(&self, a: usize, b: usize, now: Duration) -> Option<SwitchReason> {
        let qa = &self.m[a];
        if qa.running.is_empty() && qa.waiting.is_empty() {
            let idle = qa
                .idle_since
                .map(|t| now.saturating_sub(t).as_secs_f64())
                .unwrap_or(f64::INFINITY);
            return (idle >= self.cfg.idle_grace_s).then_some(SwitchReason::Idle);
        }
        let held = now.saturating_sub(qa.since).as_secs_f64();
        if held < self.cfg.min_hold_s.max(qa.cost).min(self.cfg.quantum_s) {
            return None;
        }
        if held >= self.cfg.quantum_s {
            return Some(SwitchReason::Quantum);
        }
        (self.eff_wait(b, now) >= self.threshold(a, b)).then_some(SwitchReason::Waited)
    }

    /// Grant model `i`'s best waiting request (priority = class base + waited / aging_s).
    fn grant_one(&mut self, i: usize, now: Duration) -> Option<u64> {
        let aging = self.cfg.aging_s;
        let q = &mut self.m[i];
        let k = q
            .waiting
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| {
                let p = |w: &Waiting| {
                    w.class.base() + now.saturating_sub(w.arrived).as_secs_f64() / aging
                };
                p(x).total_cmp(&p(y))
                    .then(y.arrived.cmp(&x.arrived))
                    .then(y.id.cmp(&x.id))
            })
            .map(|(k, _)| k)?;
        let w = q.waiting.remove(k);
        q.running.insert(w.id, w.class);
        q.idle_since = None;
        let waited = now.saturating_sub(w.arrived).as_secs_f64();
        let s = q.stats.entry(w.class).or_default();
        s.granted += 1;
        s.wait_sum_s += waited;
        s.wait_max_s = s.wait_max_s.max(waited);
        Some(w.id)
    }

    fn activate(&mut self, b: usize, now: Duration) {
        let displaced: Vec<usize> = (0..self.m.len())
            .filter(|&j| self.conflict[b][j] && self.m[j].hot)
            .collect();
        if !displaced.is_empty() && !self.m[b].hot {
            self.switches += 1;
        }
        for j in displaced {
            self.m[j].hot = false;
        }
        let q = &mut self.m[b];
        q.active = true;
        q.draining = false;
        q.since = now;
        q.idle_since = None;
        q.hot = true;
        q.activations += 1;
    }

    fn push_log(&mut self, r: SwitchRecord) {
        self.log.push(r);
        if self.log.len() > LOG_MAX {
            self.log.remove(0);
        }
    }

    /// Model `b` takes the GPU (no active model conflicts with it).
    fn take_gpu(&mut self, b: usize, now: Duration) {
        let from = (0..self.m.len())
            .find(|&j| self.conflict[b][j] && self.m[j].hot)
            .map(|j| self.m[j].name.clone());
        let reason = self
            .drain_for
            .values()
            .find(|(to, _)| *to == b)
            .map(|(_, r)| *r)
            .unwrap_or(SwitchReason::Idle);
        self.drain_for.retain(|_, (to, _)| *to != b);
        let was_hot = self.m[b].hot;
        self.activate(b, now);
        if let (Some(from), false) = (from, was_hot) {
            let to = self.m[b].name.clone();
            self.push_log(SwitchRecord {
                at_s: now.as_secs_f64(),
                from,
                to,
                reason,
            });
        }
    }

    /// Advance the schedule: returns the tickets granted now.
    pub fn poll(&mut self, now: Duration) -> Vec<u64> {
        let mut granted = Vec::new();
        for _round in 0..(4 * self.m.len() + 4) {
            let mut changed = false;
            for a in 0..self.m.len() {
                let q = &mut self.m[a];
                if q.active && q.draining && q.running.is_empty() {
                    q.active = false;
                    q.draining = false;
                    changed = true;
                    if let Some(&(b, _)) = self.drain_for.get(&a)
                        && !self.m[b].active
                        && !self.m[b].waiting.is_empty()
                        && !(0..self.m.len()).any(|j| self.conflict[b][j] && self.m[j].active)
                    {
                        self.take_gpu(b, now);
                    }
                    self.drain_for.remove(&a);
                }
            }
            let mut cand: Vec<usize> = (0..self.m.len())
                .filter(|&b| !self.m[b].active && !self.m[b].waiting.is_empty())
                .collect();
            let key = |p: &Policy, b: usize| {
                let load = if !p.m[b].hot && (0..p.m.len()).any(|j| p.conflict[b][j] && p.m[j].hot)
                {
                    p.m[b].cost
                } else {
                    0.0
                };
                p.eff_wait(b, now) - load
            };
            cand.sort_by(|&x, &y| key(self, y).total_cmp(&key(self, x)).then(x.cmp(&y)));
            for b in cand {
                if self.m[b].active {
                    continue;
                }
                let blockers: Vec<usize> = (0..self.m.len())
                    .filter(|&a| self.conflict[b][a] && self.m[a].active)
                    .collect();
                if blockers.is_empty() {
                    self.take_gpu(b, now);
                    changed = true;
                    continue;
                }
                for a in blockers {
                    if self.m[a].draining {
                        continue;
                    }
                    if let Some(r) = self.should_switch(a, b, now) {
                        self.m[a].draining = true;
                        self.drain_for.insert(a, (b, r));
                        changed = true;
                    }
                }
            }
            for a in 0..self.m.len() {
                while self.m[a].active
                    && !self.m[a].draining
                    && !self.m[a].waiting.is_empty()
                    && (self.m[a].max_inflight == 0
                        || self.m[a].running.len() < self.m[a].max_inflight)
                {
                    if let Some(id) = self.grant_one(a, now) {
                        granted.push(id);
                        changed = true;
                    }
                }
            }
            for a in 0..self.m.len() {
                if self.m[a].draining {
                    let wanted = (0..self.m.len()).any(|b| {
                        self.conflict[a][b] && !self.m[b].active && !self.m[b].waiting.is_empty()
                    });
                    if !wanted {
                        self.m[a].draining = false;
                        self.drain_for.remove(&a);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        granted
    }

    /// Status snapshot.
    pub fn status(&self, now: Duration) -> Vec<ModelSchedStatus> {
        self.m
            .iter()
            .map(|q| ModelSchedStatus {
                id: q.name.clone(),
                active: q.active,
                draining: q.draining,
                hot: q.hot,
                running: q.running.len(),
                waiting: q.waiting.len(),
                oldest_wait_s: q
                    .waiting
                    .iter()
                    .map(|w| now.saturating_sub(w.arrived).as_secs_f64())
                    .reduce(f64::max),
                held_s: q.active.then(|| now.saturating_sub(q.since).as_secs_f64()),
                switch_cost_s: q.cost,
                cost_measured: q.measured,
                activations: q.activations,
                waits: q
                    .stats
                    .iter()
                    .map(|(c, s)| (c.as_str().to_string(), s.clone()))
                    .collect(),
            })
            .collect()
    }

    /// Has every model conflicting with `i` had nothing running or waiting for `secs`?
    pub fn others_idle_for(&self, i: usize, secs: f64, now: Duration) -> bool {
        (0..self.m.len()).filter(|&j| self.conflict[i][j]).all(|j| {
            let q = &self.m[j];
            q.running.is_empty()
                && q.waiting.is_empty()
                && q.idle_since
                    .is_none_or(|t| now.saturating_sub(t).as_secs_f64() >= secs)
        })
    }

    /// Is anything waiting at all?
    pub fn any_waiting(&self) -> bool {
        self.m.iter().any(|q| !q.waiting.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(x: f64) -> Duration {
        Duration::from_secs_f64(x)
    }

    /// Two exclusive models `ds` (0) and `qw` (1), plus `free` (2) that conflicts with nobody.
    fn pol(cfg: SchedulerConfig) -> Policy {
        let ids = ["ds".to_string(), "qw".to_string(), "free".to_string()];
        Policy::new(cfg, &ids, |a, b| {
            (a == "ds" && b == "qw") || (a == "qw" && b == "ds")
        })
    }

    fn cfg() -> SchedulerConfig {
        SchedulerConfig {
            quantum_s: 90.0,
            min_hold_s: 15.0,
            idle_grace_s: 2.0,
            switch_factor: 1.0,
            min_wait_s: 10.0,
            max_wait_s: 120.0,
            default_switch_cost_s: 10.0,
            ..SchedulerConfig::default()
        }
    }

    /// A tiny driver: requests with fixed service times on a simulated clock (step 0.1 s).
    struct Sim {
        p: Policy,
        now: f64,
        /// ticket -> (model, class, arrival, service seconds, start)
        reqs: BTreeMap<u64, (usize, Class, f64, f64, Option<f64>)>,
        done: Vec<(u64, usize, Class, f64)>,
        /// a running model swaps after this many seconds (simulates the load) — kept simple: 0
        order: Vec<usize>,
    }

    impl Sim {
        fn new(p: Policy) -> Sim {
            Sim {
                p,
                now: 0.0,
                reqs: BTreeMap::new(),
                done: Vec::new(),
                order: Vec::new(),
            }
        }
        fn submit(&mut self, model: usize, class: Class, service: f64) -> u64 {
            let id = self.p.arrive(model, class, s(self.now));
            self.reqs
                .insert(id, (model, class, self.now, service, None));
            id
        }
        fn step(&mut self, dt: f64) {
            for id in self.p.poll(s(self.now)) {
                if let Some(r) = self.reqs.get_mut(&id) {
                    r.4 = Some(self.now);
                    if self.order.last() != Some(&r.0) {
                        self.order.push(r.0);
                    }
                }
            }
            self.now += dt;
            let fin: Vec<u64> = self
                .reqs
                .iter()
                .filter(|(_, r)| r.4.is_some_and(|st| self.now >= st + r.3))
                .map(|(id, _)| *id)
                .collect();
            for id in fin {
                if let Some(r) = self.reqs.remove(&id) {
                    self.p.release(id, s(self.now));
                    self.done.push((id, r.0, r.1, r.4.unwrap_or(0.0) - r.2));
                }
            }
        }
        fn run(&mut self, secs: f64) {
            let end = self.now + secs;
            while self.now < end {
                self.step(0.1);
            }
        }
        fn waited(&self, id: u64) -> Option<f64> {
            self.done.iter().find(|d| d.0 == id).map(|d| d.3)
        }
        fn active(&self) -> Vec<usize> {
            self.p.active()
        }
    }

    #[test]
    fn a_free_gpu_is_taken_at_once_and_non_conflicting_models_never_wait() {
        let mut sim = Sim::new(pol(cfg()));
        let a = sim.submit(0, Class::Interactive, 5.0);
        let f = sim.submit(2, Class::Background, 5.0);
        sim.step(0.1);
        assert!(sim.p.is_running(a) && sim.p.is_running(f));
        assert_eq!(sim.active(), vec![0, 2]);
        assert_eq!(
            sim.p.switches, 0,
            "nothing was resident: a load, not a switch"
        );
    }

    #[test]
    fn a_burst_serves_its_queue_one_at_a_time_while_the_other_model_waits_its_threshold() {
        let mut c = cfg();
        c.default_switch_cost_s = 10.0;
        let mut sim = Sim::new(pol(c));
        for _ in 0..30 {
            sim.submit(0, Class::Interactive, 3.0);
        }
        sim.run(1.0);
        let q = sim.submit(1, Class::Interactive, 2.0);
        sim.run(60.0);
        let w = sim.waited(q).expect("qw served");
        assert!((20.0..=23.5).contains(&w), "waited {w}");
        assert_eq!(sim.p.switches, 2, "there and back (ds still has work)");
        assert!(sim.p.status(s(sim.now))[0].running <= 1);
    }

    #[test]
    fn hysteresis_no_thrash_between_two_busy_models() {
        let mut c = cfg();
        c.default_switch_cost_s = 10.0;
        let mut sim = Sim::new(pol(c));
        for _ in 0..400 {
            sim.submit(0, Class::Interactive, 1.0);
            sim.submit(1, Class::Interactive, 1.0);
        }
        sim.run(300.0);
        assert!(
            sim.p.switches >= 5 && sim.p.switches <= 20,
            "{} switches",
            sim.p.switches
        );
        let log = &sim.p.log;
        for w in log.windows(2) {
            assert!(w[1].at_s - w[0].at_s >= 15.0, "bursts {:?}", log);
        }
    }

    #[test]
    fn an_idle_holder_hands_over_after_the_grace_but_not_between_agent_steps() {
        let mut sim = Sim::new(pol(cfg()));
        let a = sim.submit(0, Class::Agent, 2.0);
        sim.run(1.0);
        let q = sim.submit(1, Class::Interactive, 1.0);
        sim.run(1.4);
        assert!(sim.waited(a).is_some());
        let a2 = sim.submit(0, Class::Agent, 2.0);
        sim.run(0.5);
        assert!(sim.p.is_running(a2), "the agent's next step keeps the GPU");
        assert!(!sim.p.is_running(q));
        sim.run(10.0);
        let w = sim.waited(q).expect("qw served");
        assert!(w < 8.0, "waited {w}");
    }

    #[test]
    fn the_quantum_bounds_a_holders_burst_even_with_a_huge_switch_cost() {
        let mut c = cfg();
        c.default_switch_cost_s = 500.0;
        let mut sim = Sim::new(pol(c));
        for _ in 0..200 {
            sim.submit(0, Class::Interactive, 1.0);
        }
        sim.run(0.5);
        let q = sim.submit(1, Class::Background, 1.0);
        sim.run(200.0);
        let w = sim.waited(q).expect("background served: no starvation");
        assert!(w <= 92.0, "waited {w}");
    }

    #[test]
    fn background_waits_longer_than_interactive_but_never_starves() {
        let mut c = cfg();
        c.default_switch_cost_s = 10.0;
        c.quantum_s = 1000.0;
        let mut sim = Sim::new(pol(c.clone()));
        for _ in 0..400 {
            sim.submit(0, Class::Interactive, 1.0);
        }
        sim.run(0.5);
        let bg = sim.submit(1, Class::Background, 1.0);
        sim.run(200.0);
        let wb = sim.waited(bg).expect("background served");
        assert!((79.0..=82.0).contains(&wb), "background waited {wb}");

        let mut sim = Sim::new(pol(c));
        for _ in 0..400 {
            sim.submit(0, Class::Interactive, 1.0);
        }
        sim.run(0.5);
        let it = sim.submit(1, Class::Interactive, 1.0);
        sim.run(200.0);
        let wi = sim.waited(it).expect("interactive served");
        assert!((19.0..=22.0).contains(&wi), "interactive waited {wi}");
    }

    #[test]
    fn interactive_takes_the_gpu_sooner_from_background_work() {
        let mut c = cfg();
        c.default_switch_cost_s = 10.0;
        c.min_hold_s = 1.0;
        let mut sim = Sim::new(pol(c));
        for _ in 0..100 {
            sim.submit(0, Class::Background, 2.0);
        }
        sim.run(20.0);
        let it = sim.submit(1, Class::Interactive, 1.0);
        sim.run(30.0);
        let w = sim.waited(it).expect("served");
        assert!(w <= 7.5, "waited {w}");
    }

    #[test]
    fn priorities_order_a_models_own_queue_with_aging() {
        let mut c = cfg();
        c.aging_s = 10.0;
        let mut sim = Sim::new(pol(c));
        let first = sim.submit(0, Class::Background, 5.0);
        sim.step(0.1);
        assert!(sim.p.is_running(first));
        let bg = sim.submit(0, Class::Background, 1.0);
        sim.run(1.0);
        let ag = sim.submit(0, Class::Agent, 1.0);
        let it = sim.submit(0, Class::Interactive, 1.0);
        sim.run(30.0);
        let (wb, wa, wi) = (
            sim.waited(bg).unwrap(),
            sim.waited(ag).unwrap(),
            sim.waited(it).unwrap(),
        );
        assert!(wi < wa && wa < wb + 1.0, "it {wi} ag {wa} bg {wb}");
        let order: Vec<u64> = sim.done.iter().map(|d| d.0).collect();
        let pos = |x| order.iter().position(|&o| o == x).unwrap();
        assert!(pos(it) < pos(ag) && pos(ag) < pos(bg), "{order:?}");

        let mut sim = Sim::new(pol(cfg()));
        let hold = sim.submit(0, Class::Interactive, 130.0);
        sim.step(0.1);
        assert!(sim.p.is_running(hold));
        let old_bg = sim.submit(0, Class::Background, 1.0);
        sim.run(125.0);
        let new_it = sim.submit(0, Class::Interactive, 1.0);
        sim.run(20.0);
        let order: Vec<u64> = sim.done.iter().map(|d| d.0).collect();
        let pos = |x| order.iter().position(|&o| o == x).unwrap();
        assert!(pos(old_bg) < pos(new_it), "{order:?}");
    }

    #[test]
    fn a_running_stream_is_never_cut_the_switch_waits_for_it() {
        let mut sim = Sim::new(pol(cfg()));
        let long = sim.submit(0, Class::Interactive, 300.0);
        sim.step(0.1);
        let q = sim.submit(1, Class::Interactive, 1.0);
        sim.run(200.0);
        assert!(
            sim.p.is_running(long) && !sim.p.is_running(q),
            "no preemption inside a request"
        );
        let ds2 = sim.submit(0, Class::Interactive, 1.0);
        sim.run(5.0);
        assert!(!sim.p.is_running(ds2));
        sim.run(120.0);
        let pos = |x: u64| sim.done.iter().position(|d| d.0 == x).expect("served");
        assert!(
            pos(long) < pos(q) && pos(q) < pos(ds2),
            "the stream ends, qw runs, then ds again"
        );
    }

    #[test]
    fn a_cancelled_waiter_releases_the_drain() {
        let mut c = cfg();
        c.default_switch_cost_s = 5.0;
        let mut sim = Sim::new(pol(c));
        for _ in 0..100 {
            sim.submit(0, Class::Interactive, 7.0);
        }
        sim.run(0.5);
        let q = sim.submit(1, Class::Interactive, 1.0);
        sim.run(16.0);
        assert!(sim.p.status(s(sim.now))[0].draining);
        sim.reqs.remove(&q);
        sim.p.release(q, s(sim.now));
        sim.run(2.5);
        let st = sim.p.status(s(sim.now));
        assert!(
            st[0].active && !st[0].draining && st[0].running == 1,
            "{st:?}"
        );
        assert_eq!(sim.p.switches, 0);
    }

    #[test]
    fn measured_load_times_move_the_threshold() {
        let mut p = pol(cfg());
        assert_eq!(p.threshold(0, 1), 20.0);
        p.observe_load(1, 60.0);
        p.observe_load(0, 8.0);
        assert_eq!(p.threshold(0, 1), 68.0);
        p.observe_load(1, 20.0);
        assert_eq!(p.threshold(0, 1), 48.0);
        p.observe_load(1, 500.0);
        assert_eq!(p.threshold(0, 1), 120.0, "clamped to max_wait_s");
    }

    #[test]
    fn the_hot_model_is_preferred_when_both_wait_fresh() {
        let mut p = pol(cfg());
        p.set_hot(1, true);
        let a = p.arrive(0, Class::Interactive, s(0.0));
        let b = p.arrive(1, Class::Interactive, s(0.0));
        let g = p.poll(s(0.5));
        assert_eq!(g, vec![b], "qw is resident: no switch cost");
        assert!(!p.is_running(a));
        assert_eq!(p.switches, 0);
    }

    #[test]
    fn config_parses_and_validates() {
        let c: SchedulerConfig = toml::from_str(
            r#"
mode = "fair"
models = ["deepseek", "qwen38"]
quantum_s = 120
[warm]
reserve_free_gib = 32
[model.deepseek]
max_inflight = 1
warm_files = ["/m/dspark.gguf"]
"#,
        )
        .unwrap();
        c.validate().unwrap();
        assert_eq!(c.quantum_s, 120.0);
        assert_eq!(c.min_hold_s, 15.0);
        assert_eq!(c.warm.reserve_free_gib, 32);
        assert_eq!(c.per_model["deepseek"].warm_files.len(), 1);
        let bad: SchedulerConfig = toml::from_str("mode = \"lottery\"").unwrap();
        assert!(bad.validate().is_err());
        assert!(toml::from_str::<SchedulerConfig>("nope = 1").is_err());
        assert_eq!(Class::parse(" Background "), Some(Class::Background));
        assert_eq!(Class::parse("agent"), Some(Class::Agent));
        assert_eq!(Class::parse("??"), None);
    }
}
