// SPDX-License-Identifier: Apache-2.0

//! The test-harness GPU gate (docs/memory-guard.md, "GPU fairness"): in a test binary, a test
//! thread that opens a GPU device (`metal:N`, `vulkan:N`, `rocm:N`) first takes a process-wide
//! gate and keeps it until the thread ends, so the parallel test threads of one binary run their
//! GPU work one test at a time instead of flooding the GPU (2026-12-04: WindowServer's watchdog
//! fired while many Metal test threads and benches shared the GPU). The gated process also
//! switches the native Metal encoder to polite mode (`konyok_wgpu_ext::fair::GpuFairness::POLITE`).
//!
//! * "Test binary": the executable lives in a `deps` directory under a `<name>-<16 hex>` file name
//!   (cargo test / nextest); `KONYOK_GPU_TEST_GATE=1` forces the gate on, `=0` off.
//! * Only test threads are gated: libtest names each test's thread after the test; unnamed threads
//!   (helpers a test spawns), `main` (`--test-threads=1` runs tests there, one at a time anyway)
//!   and the engine's own `konyok-*` / tokio threads are not, so a test whose helpers open the device never
//!   waits on itself.
//! * A thread that waited 10 minutes proceeds without the gate (and says so).
//!
//! Cross-process serialisation stays the job of `lockf -k /tmp/konyok-metal-bench.lock`.

use std::cell::Cell;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

static HOLDER: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);
static FREED: Condvar = Condvar::new();

/// Releases the gate when the holding thread ends.
struct Held;

impl Drop for Held {
    fn drop(&mut self) {
        let mut h = HOLDER.lock().unwrap_or_else(|p| p.into_inner());
        if *h == Some(std::thread::current().id()) {
            *h = None;
        }
        FREED.notify_all();
    }
}

thread_local! {
    static HELD: Cell<bool> = const { Cell::new(false) };
    static GUARD: std::cell::RefCell<Option<Held>> = const { std::cell::RefCell::new(None) };
}

fn looks_like_test_binary(exe: &std::path::Path) -> bool {
    let in_deps = exe
        .parent()
        .and_then(|p| p.file_name())
        .is_some_and(|n| n == "deps");
    let hashed = exe
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.rsplit_once('-'))
        .is_some_and(|(_, h)| h.len() == 16 && h.chars().all(|c| c.is_ascii_hexdigit()));
    in_deps && hashed
}

/// Whether this process gates its test threads (see the module docs).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match crate::knobs::backend::get().test_gate {
        Some(on) => on,
        None => std::env::current_exe().is_ok_and(|e| looks_like_test_binary(&e)),
    })
}

fn gated_thread() -> bool {
    match std::thread::current().name() {
        None | Some("main") => false,
        Some(n) => !n.starts_with("konyok-") && !n.starts_with("tokio"),
    }
}

/// Called before a GPU device is opened: in a gated test process, take the gate for this thread
/// (no-op when it holds it already, when the process is not gated or the thread is not a test's).
pub fn on_open() {
    if !enabled() {
        return;
    }
    polite_once();
    if !gated_thread() || HELD.with(Cell::get) {
        return;
    }
    let me = std::thread::current().id();
    let t0 = Instant::now();
    let mut h = HOLDER.lock().unwrap_or_else(|p| p.into_inner());
    while h.is_some_and(|o| o != me) {
        let left = Duration::from_secs(600).saturating_sub(t0.elapsed());
        if left.is_zero() {
            eprintln!(
                "konyok-backend: GPU test gate: waited 10 min for {:?}; proceeding without it",
                std::thread::current().name()
            );
            return;
        }
        h = FREED
            .wait_timeout(h, left)
            .map(|(g, _)| g)
            .unwrap_or_else(|p| p.into_inner().0);
    }
    *h = Some(me);
    drop(h);
    HELD.with(|c| c.set(true));
    GUARD.with(|g| *g.borrow_mut() = Some(Held));
}

fn polite_once() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        #[cfg(any(feature = "metal", feature = "vulkan"))]
        if konyok_wgpu_ext::knobs::gpu::get().polite != Some(false) {
            konyok_wgpu_ext::fair::configure(konyok_wgpu_ext::fair::GpuFairness::POLITE);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn test_binaries_are_recognised() {
        assert!(looks_like_test_binary(Path::new(
            "/w/target/debug/deps/konyok_quant-0123456789abcdef"
        )));
        assert!(!looks_like_test_binary(Path::new(
            "/w/target/release/konyok"
        )));
        assert!(!looks_like_test_binary(Path::new(
            "/w/target/release/deps/konyok"
        )));
        assert!(enabled() || crate::knobs::backend::get().test_gate == Some(false));
    }

    #[test]
    fn test_threads_take_the_gate_one_at_a_time() {
        if !enabled() {
            return;
        }
        let inside = Arc::new(AtomicUsize::new(0));
        let max = Arc::new(AtomicUsize::new(0));
        let threads: Vec<_> = (0..4)
            .map(|i| {
                let (inside, max) = (inside.clone(), max.clone());
                std::thread::Builder::new()
                    .name(format!("gate_test_{i}"))
                    .spawn(move || {
                        on_open();
                        on_open();
                        let n = inside.fetch_add(1, Ordering::SeqCst) + 1;
                        max.fetch_max(n, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(20));
                        inside.fetch_sub(1, Ordering::SeqCst);
                    })
                    .unwrap()
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(max.load(Ordering::SeqCst), 1);
        std::thread::spawn(on_open).join().unwrap();
    }
}
