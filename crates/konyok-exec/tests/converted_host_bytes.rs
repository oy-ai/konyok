// SPDX-License-Identifier: Apache-2.0

//! A weight converted while loading (`via: [{dequant: q8_0}]` on a matrix) gives up its host
//! bytes once uploaded: after the load the converted model holds no more than the model whose
//! file already stores those matrices, and the two give the same scores. The mapped file does
//! not count (the system may drop those pages at any time); every allocation passes to
//! `std::alloc::System` and is counted here.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(
    dead_code,
    unused_imports,
    reason = "without a CubeCL runtime there is no device to load on, and both tests are gone"
)]

#[path = "it/common/mod.rs"]
mod common;
#[path = "it/m5/mod.rs"]
mod m5;

use common::*;
use konyok_core::GgmlType;
use konyok_graph::Model;
use konyok_ops::NumericsProfile;
use m5::*;
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

const EMBEDDING: u64 = 512;
const FEED_FORWARD: u64 = 2048;
const FFN_UP: &str =
    "blocks.block.body[ffn_up].w.w={name: \"blk.{i}.ffn_up.weight\", via: [{dequant: q8_0}]}";
const FFN_DOWN: &str =
    "blocks.block.body[ffn_down].w.w={name: \"blk.{i}.ffn_down.weight\", via: [{dequant: q8_0}]}";

/// One test at a time: both read and reset the same counters.
static LOCK: Mutex<()> = Mutex::new(());

static CURRENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The bytes held now.
fn current() -> usize {
    CURRENT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The most bytes held since the last [`reset`].
fn peak() -> usize {
    PEAK.load(std::sync::atomic::Ordering::Relaxed)
}

/// Sets the highest use to the bytes held now, so the next [`peak`] measures from here.
fn reset() {
    PEAK.store(current(), std::sync::atomic::Ordering::Relaxed);
}

/// Counts every byte the process holds, passing every call to the system allocator.
struct Counting;

#[allow(unsafe_code)]
// SAFETY: every call passes to the system allocator, which is sound for every layout.
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: the system allocator serves every layout Rust asks for.
        let block = unsafe { std::alloc::System.alloc(layout) };
        if !block.is_null() {
            let held = CURRENT.fetch_add(layout.size(), std::sync::atomic::Ordering::Relaxed)
                + layout.size();
            PEAK.fetch_max(held, std::sync::atomic::Ordering::Relaxed);
        }
        block
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: the caller pairs this with the `Counting` allocation that made `block`.
        unsafe { std::alloc::System.dealloc(block, layout) };
        CURRENT.fetch_sub(layout.size(), std::sync::atomic::Ordering::Relaxed);
    }
}

#[global_allocator]
static COUNTER: Counting = Counting;

/// The pair of checkpoints: the F32 file the test converts at load, and the file that stores the
/// same matrices as Q8_0 (read straight from the file, no conversion).
fn file_pair() -> (PathBuf, PathBuf) {
    let converted = tiny_with(
        "toyllama",
        false,
        "-host-bytes",
        &[
            ("toyllama.embedding_length", EMBEDDING),
            ("toyllama.feed_forward_length", FEED_FORWARD),
        ],
    );
    let mut stored = converted.clone();
    for layer in 0..n_layers("toyllama", &converted) {
        for name in ["ffn_up", "ffn_down"] {
            stored = requant(
                &stored,
                &format!("blk.{layer}.{name}.weight"),
                GgmlType::Q8_0,
            );
        }
    }
    (converted, stored)
}

/// The model of `file`; `converted` adds the `via` dequant to Q8_0 on `ffn_up` and `ffn_down`.
fn load(file: PathBuf, converted: bool) -> Box<dyn Model> {
    let sets: Vec<&str> = if converted {
        vec![FFN_UP, FFN_DOWN]
    } else {
        Vec::new()
    };
    let (src, resolved) = resolve_with("toyllama", &file, &sets);
    load_r(src, resolved, NumericsProfile::F32)
}

/// The Q8_0 bytes of the larger converted matrix (`ffn_up` or `ffn_down`).
fn converted_matrix_bytes() -> usize {
    let format = konyok_quant::format_for_ggml(GgmlType::Q8_0).unwrap();
    let up = konyok_quant::row_bytes(format, EMBEDDING as usize).unwrap() * FEED_FORWARD as usize;
    let down = konyok_quant::row_bytes(format, FEED_FORWARD as usize).unwrap() * EMBEDDING as usize;
    up.max(down)
}

konyok_backend::with_cube! {
    /// After the load the converted model holds at most a little more than the stored one, and its
    /// peak during the load is the stored one plus the largest converted matrix.
    #[test]
    fn memory_equals_the_stored_file() {
        common::region::on_cube(memory_equals_the_stored_file_body);
    }
}

fn memory_equals_the_stored_file_body() {
    let _lock = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let (converted_file, stored_file) = file_pair();
    reset();
    let converted = load(converted_file, true);
    let peak_converted = peak();
    let held_converted = current();
    drop(converted);
    reset();
    let stored = load(stored_file, false);
    let peak_stored = peak();
    let held_stored = current();
    drop(stored);
    assert!(
        held_converted <= held_stored + 256 * 1024,
        "the converted model holds {held_converted}, the stored one {held_stored} (+ 256 KiB)"
    );
    let most = peak_stored + converted_matrix_bytes() + 1024 * 1024;
    assert!(
        peak_converted <= most,
        "the converted load peaked at {peak_converted}, the stored one at {peak_stored} \
         (+ the matrix + 1 MiB = {most})"
    );
}

konyok_backend::with_cube! {
    /// The two models give the same logits, bit for bit: 9 prompt tokens, then 4 single ones.
    #[test]
    fn scores_stay_equal() {
        common::region::on_cube(scores_stay_equal_body);
    }
}

fn scores_stay_equal_body() {
    let _lock = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let (converted_file, stored_file) = file_pair();
    let converted = load(converted_file, true);
    let stored = load(stored_file, false);
    let converted_steps = steps(converted.as_causal_lm().unwrap(), 9, 4);
    let stored_steps = steps(stored.as_causal_lm().unwrap(), 9, 4);
    same_steps("converted vs stored", &converted_steps, &stored_steps);
}
