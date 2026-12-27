// SPDX-License-Identifier: Apache-2.0

//! R03-mt2: `konyok_ops::graph::capture_guard` is one process-wide lock, re-entrant on one thread,
//! poison-tolerant, held by `konyok_ops::tensor::to_host` around a download, and a guard that holds
//! nothing off CUDA or with the replay mode off; and once a CUDA device is open the process runs
//! on ONE CubeCL stream (`StreamPolicy::Single`, set by the CUDA plugin's `open`), so a capture
//! never waits on another thread's stream.
//!
//!
//! Its own binary: the replay mode ([`hg::set_mode`]) is process-wide.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(feature = "cuda"), allow(dead_code, unused_imports))]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_ops::graph as hg;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, mpsc};
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(20);
const SETTLE: Duration = Duration::from_millis(300);

fn open(spec: &str) -> Option<Device> {
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    konyok_backend::open(&spec.parse().ok()?).ok()
}

/// Two threads hold a guard for `dev` at the same time (a guard that holds nothing never blocks).
fn both_at_once(dev: &Device, what: &str) {
    let (tx, rx) = mpsc::channel();
    let bar = Arc::new(Barrier::new(2));
    for _ in 0..2 {
        let (dev, tx, bar) = (dev.clone(), tx.clone(), bar.clone());
        std::thread::spawn(move || {
            let g = hg::capture_guard(&dev);
            let ok = g.is_ok();
            bar.wait();
            drop(g);
            tx.send(ok).ok();
        });
    }
    for _ in 0..2 {
        let ok = rx
            .recv_timeout(WAIT)
            .unwrap_or_else(|_| panic!("{what}: a guard blocked another thread"));
        assert!(ok, "{what}: capture_guard returned Err");
    }
}

/// Off CUDA the guard holds nothing: two threads at once, nested guards, never an error.
#[test]
fn off_cuda_never_blocks() {
    let dev = ["cpu", "flex"]
        .into_iter()
        .filter_map(open)
        .find(|d| !hg::is_cuda(d))
        .expect("a non-CUDA device (cpu or flex)");
    let g1 = hg::capture_guard(&dev).expect("capture_guard off CUDA");
    let g2 = hg::capture_guard(&dev).expect("nested capture_guard off CUDA");
    both_at_once(&dev, "off CUDA");
    drop((g2, g1));
}

/// Runs `f` on a new thread; the flag it sets when `f` returned.
fn try_on_thread(f: impl FnOnce() + Send + 'static) -> Arc<AtomicBool> {
    let done = Arc::new(AtomicBool::new(false));
    let d = done.clone();
    std::thread::spawn(move || {
        f();
        d.store(true, Ordering::SeqCst);
    });
    done
}

fn wait_for(flag: &AtomicBool, what: &str) {
    let t0 = std::time::Instant::now();
    while !flag.load(Ordering::SeqCst) {
        assert!(t0.elapsed() < WAIT, "{what}: still blocked after {WAIT:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The CubeCL stream a new thread submits to.
#[cfg(feature = "cuda")]
fn stream_of_a_new_thread() -> u64 {
    use konyok_backend::cubecl_environment::stream::StreamId;
    std::thread::spawn(|| StreamId::current().value)
        .join()
        .unwrap()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "R03-mt2: a CUDA device (--features cuda, scripts/cargo.sh --gpu)"]
fn cuda_one_lock_reentrant_poison_tolerant_and_off_with_the_mode() {
    let dev = open("cuda:0").expect("needs a CUDA device (cuda:0)");
    assert!(hg::is_cuda(&dev), "needs a CUDA device");

    hg::set_mode(Some(true));

    let done = try_on_thread({
        let dev = dev.clone();
        move || {
            let a = hg::capture_guard(&dev).unwrap();
            let b = hg::capture_guard(&dev).unwrap();
            let c = hg::capture_guard(&dev).unwrap();
            drop((c, b, a));
        }
    });
    wait_for(&done, "nested guards on one thread");

    let outer = hg::capture_guard(&dev).unwrap();
    let inner = hg::capture_guard(&dev).unwrap();
    let other = try_on_thread({
        let dev = dev.clone();
        move || drop(hg::capture_guard(&dev).unwrap())
    });
    std::thread::sleep(SETTLE);
    assert!(
        !other.load(Ordering::SeqCst),
        "another thread took the lock while it was held"
    );
    drop(inner);
    std::thread::sleep(SETTLE);
    assert!(
        !other.load(Ordering::SeqCst),
        "dropping the inner guard released the lock"
    );
    drop(outer);
    wait_for(&other, "the other thread after the outermost guard dropped");

    let x = Tensor::<1>::from_data(TensorData::new(vec![2.0f32; 256], [256]), &dev);
    let held = hg::capture_guard(&dev).unwrap();
    let dl = try_on_thread({
        let x = x.clone();
        move || assert_eq!(konyok_ops::tensor::to_host(x).unwrap(), vec![2.0f32; 256])
    });
    std::thread::sleep(SETTLE);
    assert!(
        !dl.load(Ordering::SeqCst),
        "to_host downloaded while another thread held the lock"
    );
    drop(held);
    wait_for(&dl, "to_host after the lock was released");
    let g = hg::capture_guard(&dev).unwrap();
    assert_eq!(
        konyok_ops::tensor::to_host(x.clone()).unwrap(),
        vec![2.0f32; 256]
    );
    drop(g);

    let p = std::thread::spawn({
        let dev = dev.clone();
        move || {
            let _g = hg::capture_guard(&dev).unwrap();
            panic!("panic while holding the capture lock (expected)");
        }
    });
    assert!(p.join().is_err());
    let after = try_on_thread({
        let dev = dev.clone();
        move || drop(hg::capture_guard(&dev).unwrap())
    });
    wait_for(&after, "a guard after a poisoning panic");
    drop(hg::capture_guard(&dev).expect("a guard on this thread after the poisoning panic"));

    assert_eq!(
        stream_of_a_new_thread(),
        stream_of_a_new_thread(),
        "two threads submit to two CubeCL streams on CUDA (StreamPolicy::Single not set at open)"
    );

    hg::set_mode(Some(false));
    both_at_once(&dev, "CUDA with the replay mode off");
    hg::set_mode(None);
}
