// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O, konyok M4-C1): the launch recorder. A device wrapper opens a [`scope`] with its
//! launcher id and args; every dispatch inside is recorded as a [`Disp`] while recording is on
//! ([`begin`] .. [`end`]). Bodies: M4-C3a (this file; the `vendor/cubecl-wgpu` hook that calls
//! [`dispatch`] is C3b, `KONYOK_LAUNCH_TRACE` in `konyok dump` C3c, `tools/gates/ltrace.sh` C3d).
//!
//! C3a spec (Decided 12-11, m4a: the INNERMOST scope owns a dispatch
//! in konyok-m4.md "Launcher args"): one process-global recorder (`static REC: Mutex<Option<Vec<Rec>>>`,
//! poison-tolerant via `unwrap_or_else(PoisonError::into_inner)`; `static ON: AtomicBool` mirrors
//! `is_some()`) plus ONE process-global stack of open scopes in the same mutex (`struct State {
//! recs: Vec<Rec>, open: Vec<Open> }`, `Open { idx: usize /* into recs */, own: bool /*
//! dispatched itself */, kids: bool /* held a nested scope */ }`). Process-global, not
//! thread-local, on purpose: the C3b hook runs inside the CubeCL server, which may sit on another
//! thread than the wrapper that opened the scope; recording is for single-request runs (dump, J0).
//! [`begin`] sets REC to `Some(vec![])`; [`end`] takes it
//! (`None` → empty vec) and clears ON. [`scope`] while recording pushes `Rec { w, a, d: vec![] }`
//! (records stay in OPEN order), marks the enclosing open scope `kids = true` and pushes an `Open`;
//! not recording it pushes nothing (the guard remembers whether it pushed). [`dispatch`] while
//! recording appends to the record of the innermost open scope (`own =
//! true`); with no open scope it is dropped (burn's own kernels, `burn_cubecl::*`). Dropping the
//! guard pops its `Open`; a scope with `kids && !own` removes its record (an outer wrapper that
//! only called inner `_into`s writes no `Rec` of its own; removing by index is safe because only
//! records after it can exist and they keep their order: remove the element at `idx`, then
//! decrement `idx` of every still-open scope whose `idx` is greater). A scope that dispatched
//! itself AND held a nested scope keeps its record with its own dispatches only. A guard dropped
//! after [`end`] (or after a new [`begin`]) does nothing to the new session (store the session
//! number, a `static GEN: AtomicU64` bumped by `begin`, in the guard). Not recording: every call
//! is a no-op costing one relaxed atomic load. `fixtures/launch/<row>/<preset>/<class>.jsonl` hold
//! one [`Rec`] per line.
//!
//! Device side (Decided 12-11, m4a; rows M4-C3b, M4-C3e): CubeCL issues a launch on the caller's
//! thread and runs it later on the device's server thread, so a hook inside a server cannot see
//! the open scope. Two halves, merged in order at [`end`]:
//! - names, on the issuing thread, every runtime (C3e): an upstream
//!   `cubecl::runtime::logging::LaunchObserver` (`launched(kernel)`; `timing` stays `None`),
//!   installed by [`begin`] through `LaunchObservation::new` and dropped by [`end`]; each name is
//!   a `Disp { name, grid: [0; 3], sizes: [], info: [] }` filed under the innermost open scope
//!   (as [`dispatch`]). This is all cuda:0 and cube-cpu fixtures carry (names and counts); their
//!   shapes are checked through `describe` on cube-cpu (`tests/launchers.rs`).
//! - shapes, on wgpu (C3b): [`wgpu_dispatch`] is installed by `configure_wgpu` into a new
//!   `cubecl_wgpu::hooks::set_launch_tap(fn(&'static str, [u32; 3], &[u64], &[u64]))`
//!   (vendor/cubecl-wgpu `hooks.rs`, a `OnceLock<fn ..>` like `NATIVE`; DONE as groundwork 12-12:
//!   one call in `compute/server.rs` where a launch builds its `ScheduleTask::Execute`, on the
//!   server thread, so native and wgpu dispatches both pass; installed in `configure_wgpu`, which
//!   calls [`wgpu_dispatch`] only while [`recording`]): name, the static count (dynamic → `[0; 3]`), the byte length
//!   of every resource in binding order, `resources.info.data`), plus a row in `HH-PATCH.md`. It
//!   pushes onto a FIFO `shapes: Vec<Disp>` in the same mutex while recording. [`end`] (called
//!   after the case synced the device) walks the records' name-only `Disp`s in order and takes
//!   the next FIFO entry with the same name (FIFO entries skipped on the way are dropped: burn
//!   launches outside any scope; an observer name with no FIFO match keeps `[0; 3]`: an autotune
//!   dry run). Info words are `u32` (`u32::try_from(v).unwrap_or(u32::MAX)`).
//!

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};

#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
use std::sync::Arc;

#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
use crate::cubecl::logging::{LaunchObservation, LaunchObserver};

/// One device dispatch.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Disp {
    pub name: String,
    pub grid: [u32; 3],
    /// Bytes per binding, in binding order.
    pub sizes: Vec<u64>,
    /// Hand MSL: its info words; empty for `#[cube]` kernels.
    pub info: Vec<u32>,
}

/// One launch of a launcher: its id, args and dispatches.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rec {
    pub w: String,
    pub a: Vec<u32>,
    pub d: Vec<Disp>,
}

/// The open scope of one launch (RAII; closes on drop).
#[derive(Debug)]
pub struct Scope {
    /// Session number at `scope` time; a guard of an old session does nothing.
    session: u64,
    /// Index into the recorder's `recs` (only meaningful when `pushed`).
    idx: usize,
    /// Whether this guard pushed an `Open` (false while not recording).
    pushed: bool,
}

/// One open scope on the stack: its record index, whether it dispatched itself and whether it
/// held a nested scope (module doc, "C3a spec").
#[derive(Debug)]
struct Open {
    idx: usize,
    own: bool,
    kids: bool,
}

/// The recorder state: records in OPEN order plus the stack of open scopes.
#[derive(Debug, Default)]
struct State {
    recs: Vec<Rec>,
    open: Vec<Open>,
    /// The wgpu shape FIFO (`wgpu_dispatch`): one entry per launch, on the server thread; `end`
    /// matches them to the observer's name-only dispatches by name.
    shapes: Vec<Disp>,
    /// The installed name observer, kept alive while recording so its launches are filed
    /// (cube runtimes only).
    #[cfg(any(
        feature = "cube-cpu",
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "rocm"
    ))]
    obs: Option<LaunchObservation>,
}

static REC: Mutex<Option<State>> = Mutex::new(None);
static ON: AtomicBool = AtomicBool::new(false);
static GEN: AtomicU64 = AtomicU64::new(0);

fn lock() -> MutexGuard<'static, Option<State>> {
    REC.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The name half of the recorder (`observe`): files every issued kernel's name as a name-only
/// [`Disp`] under the innermost open scope (cube runtimes only).
#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
struct Names;

#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
impl LaunchObserver for Names {
    fn launched(&self, kernel: &'static str) {
        dispatch(Disp {
            name: kernel.to_string(),
            grid: [0; 3],
            sizes: Vec::new(),
            info: Vec::new(),
        });
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if !self.pushed || self.session != GEN.load(Ordering::Relaxed) {
            return;
        }
        let mut st = lock();
        let Some(state) = st.as_mut() else {
            return;
        };
        let Some(pos) = state.open.iter().position(|o| o.idx == self.idx) else {
            return;
        };
        let open = state.open.remove(pos);
        if open.kids && !open.own {
            state.recs.remove(self.idx);
            for o in &mut state.open {
                if o.idx > self.idx {
                    o.idx -= 1;
                }
            }
        }
    }
}

/// Opens the record of launcher `w` with args `a`; a no-op unless recording.
pub fn scope(w: &'static str, a: &[u32]) -> Scope {
    let mut st = lock();
    let Some(state) = st.as_mut() else {
        return Scope {
            session: 0,
            idx: 0,
            pushed: false,
        };
    };
    let idx = state.recs.len();
    state.recs.push(Rec {
        w: w.to_string(),
        a: a.to_vec(),
        d: Vec::new(),
    });
    if let Some(top) = state.open.last_mut() {
        top.kids = true;
    }
    state.open.push(Open {
        idx,
        own: false,
        kids: false,
    });
    Scope {
        session: GEN.load(Ordering::Relaxed),
        idx,
        pushed: true,
    }
}

/// Starts recording (process-wide).
pub fn begin() {
    GEN.fetch_add(1, Ordering::Relaxed);
    *lock() = Some(State::default());
    ON.store(true, Ordering::Relaxed);
    observe(true);
}

/// Whether [`begin`] is in effect (hooks skip building a [`Disp`] otherwise).
pub fn recording() -> bool {
    ON.load(Ordering::Relaxed)
}

/// One device dispatch, called by the runtime hooks (C3b); appended to the open record.
pub fn dispatch(d: Disp) {
    if !recording() {
        return;
    }
    let mut st = lock();
    let Some(state) = st.as_mut() else {
        return;
    };
    if let Some(top) = state.open.last_mut() {
        top.own = true;
        state.recs[top.idx].d.push(d);
    }
}

/// Stops recording; the records since [`begin`], in order.
pub fn end() -> Vec<Rec> {
    ON.store(false, Ordering::Relaxed);
    observe(false);
    let Some(state) = lock().take() else {
        return Vec::new();
    };
    let State {
        mut recs, shapes, ..
    } = state;
    let mut fifo: std::collections::VecDeque<Disp> = shapes.into_iter().collect();
    for rec in &mut recs {
        for d in &mut rec.d {
            if !d.sizes.is_empty() {
                continue;
            }
            if let Some(pos) = fifo.iter().position(|s| s.name == d.name)
                && let Some(s) = fifo.remove(pos)
            {
                *d = s;
            }
        }
    }
    recs
}

/// M4-C3b: the launch tap `configure_wgpu` installs into vendor/cubecl-wgpu (`hooks::set_launch_tap`,
/// called in `compute/server.rs` where a launch builds its `ScheduleTask::Execute`): one dispatch's name,
/// static grid, binding byte lengths and info words; queued for [`end`] while recording, else
/// nothing (one relaxed load).
///
pub fn wgpu_dispatch(name: &'static str, grid: [u32; 3], sizes: &[u64], info: &[u64]) {
    if !recording() {
        return;
    }
    let mut st = lock();
    let Some(state) = st.as_mut() else {
        return;
    };
    state.shapes.push(Disp {
        name: name.to_string(),
        grid,
        sizes: sizes.to_vec(),
        info: info
            .iter()
            .map(|&v| u32::try_from(v).unwrap_or(u32::MAX))
            .collect(),
    });
}

/// M4-C3e (after C3a): installs (`on`) or drops the name observer of the module doc: an upstream
/// `LaunchObserver` (`cubecl::logging`) whose `launched(kernel)` files a name-only [`Disp`] under
/// the innermost open scope, kept in a `LaunchObservation` inside the recorder state; [`begin`]
/// calls `observe(true)`, [`end`] `observe(false)` (cube runtimes only: `#[cfg]` on the
/// `with_cube!` features).
///
fn observe(on: bool) {
    #[cfg(any(
        feature = "cube-cpu",
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "rocm"
    ))]
    {
        if on {
            let obs = LaunchObservation::new(Arc::new(Names));
            if let Some(state) = lock().as_mut() {
                state.obs = Some(obs);
            }
        } else {
            let taken = lock().as_mut().and_then(|s| s.obs.take());
            drop(taken);
        }
    }
    #[cfg(not(any(
        feature = "cube-cpu",
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "rocm"
    )))]
    let _ = on;
}
