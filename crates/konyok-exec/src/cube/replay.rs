// SPDX-License-Identifier: Apache-2.0

//! CONTRACT part (O, konyok M4-C2): [`Capture`], [`Recorded`], the API of [`Replayer`]. Task
//! M4-P01 (S) owns the bodies of `Replayer` ← the state machine of
//! `plugins/konyok-model-qwen35/src/graph.rs:134–382` at `4c1df10` (warm-up, `graph_prepare`, eager
//! steps while prepared, capture, replays; a new key re-records; a failed capture turns the
//! replayer off) over [`Capture`] instead of `konyok_ops::graph`. The key names the plan and its state
//! buffers; KV room is reserved (`KvLayer::reserve`) by the caller before the step. Accept
//! `cargo test -p konyok-exec --test cube_replay` (a mock `Capture` that re-runs the plan).
//!
//! Recipe (design closed 12-11 by m4a; bodies only, this file, ~120 lines; the test is the spec):
//! private fields `key: Option<Key>`, `warm: usize` (eager steps with this key so far),
//! `prepared: usize` (eager steps since `prepare`, `None`-like 0 + a `bool` flag `prep`), `rec:
//! Option<Box<dyn Recorded>>`, `replays: u64`, `off: bool`. `step`: `off` → `run()`, `Eager`. A
//! key different from `self.key` → drop `rec`, `prep = false`, `warm = 0`, `replays = 0`, store
//! the key. `rec` is `Some` → `replay()` (error → `off`, return it), `replays += 1`, `Replayed`.
//! `warm < warmup` → `run()`, `warm += 1`, `Eager`. `!prep` → `prepare()` (error → `off`), `prep
//! = true`, `prepared = 0`, then fall through to the prepared branch. `prepared < prep_steps` →
//! `run()`, `prepared += 1`, `Eager`. Else `start()`, `run()`, `stop()` (any error → `off`, return
//! it), `replay()` once (error → `off`), `rec = Some`, `replays = 1`, `Recorded`. `release`:
//! `prep && rec.is_none()` → `let _ = cap.stop()`; then reset as for a new key (keep `key =
//! None`). Event orders of `tests/cube_replay.rs` (`record_then_replay`: warm-up 2, prep 1 →
//! `run run prepare run start run stop replay replay replay`, replays 3) are binding.
//!

use konyok_core::Result;

/// A device's step recorder (`konyok_ops::graph::{prepare, start, stop}` on CUDA: [`super::CubeCapture`]).
pub trait Capture {
    /// Before the warm-up run of a capture (CUDA `graph_prepare`).
    fn prepare(&mut self) -> Result<()>;
    fn start(&mut self) -> Result<()>;
    /// The recording, or why the window could not be sealed.
    fn stop(&mut self) -> Result<Box<dyn Recorded>>;
}

/// A recorded step.
pub trait Recorded {
    fn replay(&self) -> Result<()>;
}

/// The identities (buffers, geometry) a recording bakes in.
pub type Key = Vec<(usize, u64)>;

/// How a step ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stepped {
    /// The step ran unrecorded (warm-up, prepared, or the replayer is off).
    Eager,
    /// The step was captured and its recording replayed once.
    Recorded,
    Replayed,
}

/// The replay state of one model.
#[derive(Default)]
pub struct Replayer {
    /// Eager steps with one key before `prepare` (`KONYOK_GRAPH_WARMUP`, default 2).
    pub warmup: usize,
    /// Eager steps between `prepare` and the capture (`KONYOK_GRAPH_PREP_STEPS`, default 2, at least 1).
    pub prep_steps: usize,
    /// The plan and state buffers the current recording baked in; a different key re-records.
    key: Option<Key>,
    /// Eager steps with the current key so far.
    warm: usize,
    /// Whether `cap.prepare()` ran for the current key.
    prep: bool,
    /// Eager steps since `prepare` (meaningful only while `prep`).
    prepared: usize,
    /// The recording of the current key, once captured.
    rec: Option<Box<dyn Recorded>>,
    /// Replays since the last recording.
    replays: u64,
    /// Whether a failure turned the replayer off.
    off: bool,
}

impl std::fmt::Debug for Replayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Replayer")
            .field("warmup", &self.warmup)
            .field("prep_steps", &self.prep_steps)
            .finish()
    }
}

impl Replayer {
    /// A replayer with `warmup` and `prep_steps` (clamped to at least 1).
    pub fn new(warmup: usize, prep_steps: usize) -> Replayer {
        Replayer {
            warmup,
            prep_steps: prep_steps.max(1),
            ..Default::default()
        }
    }

    /// One step with `key`: `run` runs the step's launches. Eager for `warmup` steps of one key,
    /// then `cap.prepare()` and `prep_steps` eager steps, then `cap.start()`, `run`,
    /// `cap.stop()` and one replay of the recording ([`Stepped::Recorded`]); after that every step
    /// with the same key replays it without calling `run`. A different key drops the recording
    /// and starts over. An error of `prepare`, `start`, `stop` or `replay` turns the replayer
    /// off (every later step runs `run`, [`Stepped::Eager`]) and is returned.
    pub fn step(
        &mut self,
        key: &Key,
        cap: &mut dyn Capture,
        run: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Stepped> {
        if self.off {
            run()?;
            return Ok(Stepped::Eager);
        }
        if self.key.as_ref() != Some(key) {
            self.rec = None;
            self.prep = false;
            self.warm = 0;
            self.replays = 0;
            self.key = Some(key.clone());
        }
        if let Some(rec) = self.rec.as_ref() {
            match rec.replay() {
                Ok(()) => {
                    self.replays += 1;
                    return Ok(Stepped::Replayed);
                }
                Err(e) => {
                    self.off = true;
                    return Err(e);
                }
            }
        }
        if self.warm < self.warmup {
            run()?;
            self.warm += 1;
            return Ok(Stepped::Eager);
        }
        if !self.prep {
            match cap.prepare() {
                Ok(()) => {
                    self.prep = true;
                    self.prepared = 0;
                }
                Err(e) => {
                    self.off = true;
                    return Err(e);
                }
            }
        }
        if self.prepared < self.prep_steps {
            run()?;
            self.prepared += 1;
            return Ok(Stepped::Eager);
        }
        if let Err(e) = cap.start() {
            self.off = true;
            return Err(e);
        }
        if let Err(e) = run() {
            self.off = true;
            return Err(e);
        }
        let rec = match cap.stop() {
            Ok(rec) => rec,
            Err(e) => {
                self.off = true;
                return Err(e);
            }
        };
        if let Err(e) = rec.replay() {
            self.off = true;
            return Err(e);
        }
        self.replays = 1;
        self.rec = Some(rec);
        Ok(Stepped::Recorded)
    }

    /// Drops the recording and a pending prepare (`cap.stop()` closes it); the next step starts
    /// over with its warm-up.
    pub fn release(&mut self, cap: &mut dyn Capture) {
        if self.prep && self.rec.is_none() {
            let _ = cap.stop();
        }
        self.rec = None;
        self.prep = false;
        self.warm = 0;
        self.replays = 0;
        self.key = None;
    }

    /// Whether a failure turned the replayer off.
    pub fn is_off(&self) -> bool {
        self.off
    }

    /// Replays since the last recording.
    pub fn replays(&self) -> u64 {
        self.replays
    }
}
