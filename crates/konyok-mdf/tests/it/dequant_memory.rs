// SPDX-License-Identifier: Apache-2.0

//! The `dequant: q8_0` layout adapter under a counting allocator: converting a dense matrix holds
//! at most the result while it runs (one row at a time, never the whole matrix as floats), and the
//! result bytes are the `Q8_0` block encoding of the decoded rows.

use konyok_core::{GgmlType, Result, SharedBytes};
use konyok_mdf::layout::{Data, Tensors, realize};
use konyok_mdf::resolved::{BoundWeight, TensorTy};
use konyok_mdf::schema::{Adapter, DequantTo};
use konyok_quant::QuantFormat;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

/// Bytes the process holds now.
static CURRENT: AtomicIsize = AtomicIsize::new(0);
/// The most bytes the process has held since the last [`mark`].
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// Both tests share the process-wide counters, so they never run at the same time.
static LOCK: Mutex<()> = Mutex::new(());

/// The counting allocator: every call goes to the system allocator, the current and the highest
/// number of bytes live in the two atomics above.
struct Counting;

#[allow(unsafe_code)]
// SAFETY: both methods only delegate to the system allocator, which is sound for any layout.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the call is delegated to the system allocator, which is sound for any layout.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            track(layout.size() as isize);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the call is delegated to the system allocator, which is sound for any layout.
        unsafe { System.dealloc(ptr, layout) };
        track(-(layout.size() as isize));
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Moves the current counter by `delta` bytes and lifts the peak to the new current.
fn track(delta: isize) {
    let now = CURRENT.fetch_add(delta, Ordering::SeqCst) + delta;
    if now > 0 {
        PEAK.fetch_max(now as usize, Ordering::SeqCst);
    }
}

/// Sets the high-water mark to the bytes held now: what follows is measured against now.
fn mark() {
    PEAK.store(current(), Ordering::SeqCst);
}

/// The bytes held now.
fn current() -> usize {
    CURRENT.load(Ordering::SeqCst).max(0) as usize
}

/// The most bytes held since the last [`mark`].
fn peak() -> usize {
    PEAK.load(Ordering::SeqCst)
}

/// The tests' serialisation: the guard of [`LOCK`], recovered after a panic in a sibling test.
fn guard() -> MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `count` values in -125..=125, each exactly representable as BF16.
fn values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 37 % 251) as f32) - 125.0)
        .collect()
}

/// The values as BF16 bytes: the high half of each f32's bits (the values are exactly BF16).
fn bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// One made-up file tensor: its type and its bytes.
struct File {
    ty: TensorTy,
    bytes: SharedBytes,
}

impl Tensors for File {
    fn ty(&self, _src: &str, _name: &str) -> Option<TensorTy> {
        Some(self.ty.clone())
    }
    fn bytes(&self, _src: &str, _name: &str) -> Result<SharedBytes> {
        Ok(self.bytes.clone())
    }
}

/// A bound weight of one matrix: slot `w`, file `name`, the `dequant` chain `via`.
fn weight_of(name: &str, ty: TensorTy, via: Vec<Adapter>) -> BoundWeight {
    BoundWeight {
        node: 0,
        slot: "w".to_string(),
        site: "layers.0.wq.w".to_string(),
        layer: Some(0),
        src: "main".to_string(),
        declared: name.to_string(),
        file: Some(name.to_string()),
        ty: Some(ty),
        optional: false,
        fallback: None,
        via,
    }
}

/// Converting a 4096 x 3072 BF16 matrix (25 MB) holds at most the result (13.4 MB) plus 1 MiB:
/// one row at a time, never the whole matrix as floats.
#[test]
fn little_memory() {
    let _guard = guard();
    let rows = 4096usize;
    let cols = 3072usize;
    let bytes = SharedBytes::from_vec(bf16(&values(rows * cols)));
    let file = File {
        ty: TensorTy {
            shape: vec![rows as u64, cols as u64],
            ggml: GgmlType::BF16,
        },
        bytes,
    };
    let weight = weight_of(
        "blk.0.attn_q.weight",
        file.ty.clone(),
        vec![Adapter::Dequant(DequantTo::Q8_0)],
    );
    mark();
    let baseline = current();
    let laid = realize(&weight, &file).unwrap();
    let result = match &laid.data {
        Data::Owned(out) => out.len(),
        other => panic!("expected owned bytes, got {other:?}"),
    };
    let held = peak() - baseline;
    assert_eq!(laid.ty.ggml, GgmlType::Q8_0);
    assert!(
        held >= result,
        "the conversion held {held} bytes, less than the {result}-byte result: the counter misses it"
    );
    assert!(
        held <= result + 1024 * 1024,
        "the conversion held {held} bytes above its start, the result is {result} (limit: +1 MiB)"
    );
}

/// The result bytes are the `Q8_0` block encoding of every block of the decoded matrix, computed
/// here with the format's own encoder.
#[test]
fn same_bytes_as_before() {
    let _guard = guard();
    let rows = 128usize;
    let cols = 96usize;
    let values = values(rows * cols);
    let file = File {
        ty: TensorTy {
            shape: vec![rows as u64, cols as u64],
            ggml: GgmlType::BF16,
        },
        bytes: SharedBytes::from_vec(bf16(&values)),
    };
    let weight = weight_of(
        "blk.0.attn_q.weight",
        file.ty.clone(),
        vec![Adapter::Dequant(DequantTo::Q8_0)],
    );
    let laid = realize(&weight, &file).unwrap();
    let got = match &laid.data {
        Data::Owned(out) => out.clone(),
        other => panic!("expected owned bytes, got {other:?}"),
    };
    let mut want = Vec::new();
    for row in values.chunks(cols) {
        for chunk in row.chunks(32) {
            let mut block = [0u8; 34];
            konyok_quant::formats::Q8_0
                .encode_block(chunk, &mut block)
                .unwrap();
            want.extend_from_slice(&block);
        }
    }
    assert_eq!(got, want);
}
