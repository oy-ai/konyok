// SPDX-License-Identifier: Apache-2.0

//! Device-side inputs of a decode step: the per-step scalars (key range, position) live in one
//! small device buffer written in place once per step, and the kernels of the step read them
//! there instead of taking them as launch arguments.
//!
//! Why: a launch argument is baked into a recorded launch, so a decode step whose kernels take
//! the position as an argument cannot be replayed (CUDA graphs, the wgpu software graph) and
//! every launch carries per-step data. With the scalars on the device, the launches of a step
//! are the same every step (grids sized for the longest context where the grid depended on the
//! length, extra cubes exit early) and only the buffer changes.
//!
//! Layout (`i32`, [`WORDS`] words): `[LO, HI, POS, reserved]` — the visible key interval
//! `[lo, hi)` of the step's one query (the flash kernels read it as their `ranges` row) and the
//! position of the step's token (RoPE angle row, KV row).
//!
//! The model calls [`begin`] before the layers of a one-sequence, one-token step and [`end`]
//! after; a kernel asks [`active`] whether the buffer holds ITS step (same device and position)
//! and otherwise takes the scalar path, so a caller that never calls `begin` sees no change.
//! The device path is on by default on CUDA only (what the graph replay needs; elsewhere the
//! scalar launch arguments keep an earlier branch's Metal / Vulkan kernels and their bits as they were):
//! `KONYOK_DEV_STEP=0` turns it off, `KONYOK_DEV_STEP=1` turns it on on every CubeCL device.
//!
//! [`window`] keeps one step buffer per (device, causal sliding window), written by [`begin`]
//! with the global buffer, so a windowed attention's device split keeps replaying after the
//! window fills.

use burn::tensor::{Device, Int, Tensor, TensorData};
use std::sync::Mutex;

/// Words of the step buffer.
pub const WORDS: usize = 4;
/// Index of the key interval's start.
pub const LO: usize = 0;
/// Index of the key interval's end (exclusive): the KV length after the step's append.
pub const HI: usize = 1;
/// Index of the step token's position.
pub const POS: usize = 2;

/// Whether the device path may run (`KONYOK_DEV_STEP=0` turns it off; see [`enabled_on`]).
pub fn enabled() -> bool {
    konyok_config::section::<konyok_config::fixed::Exec>().dev_step != "off"
}

/// Whether the device path runs on `device`: on CUDA by default, everywhere with
/// `KONYOK_DEV_STEP=1`, nowhere with `KONYOK_DEV_STEP=0`.
pub fn enabled_on(device: &Device) -> bool {
    enabled()
        && (konyok_config::section::<konyok_config::fixed::Exec>().dev_step == "all"
            || ALL_DEVICES.load(std::sync::atomic::Ordering::Relaxed)
            || crate::graph::is_cuda(device))
}

static ALL_DEVICES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Run the device path on every CubeCL device for the process, as `KONYOK_DEV_STEP=1` (tests of the
/// kernels' device path off CUDA).
pub fn force_all_devices(on: bool) {
    ALL_DEVICES.store(on, std::sync::atomic::Ordering::Relaxed);
}

struct State {
    /// one buffer per device, allocated on first use and kept for the process
    buffers: Vec<(Device, Tensor<1, Int>)>,
    /// one buffer per (device, window width), allocated on first use and kept for the process
    windows: Vec<(Device, usize, Tensor<1, Int>)>,
    /// the step the buffers hold: (device, pos)
    active: Option<(Device, usize)>,
}

static STATE: Mutex<State> = Mutex::new(State {
    buffers: Vec::new(),
    windows: Vec::new(),
    active: None,
});

fn lock() -> std::sync::MutexGuard<'static, State> {
    STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn buffer_locked(st: &mut State, device: &Device) -> Tensor<1, Int> {
    if let Some((_, t)) = st.buffers.iter().find(|(d, _)| d == device) {
        return t.clone();
    }
    let t = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; WORDS], [WORDS]), device);
    st.buffers.push((device.clone(), t.clone()));
    t
}

/// The device's step buffer (allocated on first use; its content is meaningful only while
/// [`active`]). Kernels with a device-position variant take it as their (unread) argument on the
/// scalar path too, so both paths launch with the same bindings.
pub fn buffer(device: &Device) -> Tensor<1, Int> {
    buffer_locked(&mut lock(), device)
}

/// Write the step of one token at `pos` (keys `[0, pos + 1)`) into `device`'s buffer, in place
/// and ordered after the previous step's launches, and mark it active. `false` (nothing written)
/// where the device path is off or `device` is no CubeCL device.
pub fn begin(device: &Device, pos: usize) -> bool {
    let mut st = lock();
    st.active = None;
    if !enabled_on(device) {
        return false;
    }
    let Ok(p) = i32::try_from(pos) else {
        return false;
    };
    let Some(hi) = p.checked_add(1) else {
        return false;
    };
    let t = buffer_locked(&mut st, device);
    if !write(&t, [0, hi, p, 0]) {
        return false;
    }
    for (_, w, wt) in st.windows.iter().filter(|(d, _, _)| d == device) {
        if !write(wt, window_words(pos, *w)) {
            return false;
        }
    }
    st.active = Some((device.clone(), pos));
    true
}

/// The words of a window buffer's step at `pos` for a window of `w` keys: `[lo, pos + 1, pos, 0]`
/// with the window's start `lo = pos + 1 − w` (saturating), as [`buffer`]'s layout.
fn window_words(pos: usize, w: usize) -> [i32; WORDS] {
    let hi = pos.saturating_add(1);
    let lo = hi.saturating_sub(w);
    [
        i32::try_from(lo).unwrap_or(i32::MAX),
        i32::try_from(hi).unwrap_or(i32::MAX),
        i32::try_from(pos).unwrap_or(i32::MAX),
        0,
    ]
}

/// The step buffer of a causal sliding window of `w` keys on `device`, if the active
/// step is the token at `pos` there: row 0 = `[max(0, pos + 1 − w), pos + 1]` (the window's key
/// interval, = `konyok_attn::MaskSpec::key_range` for a causal window), then `pos`, as [`buffer`]'s
/// layout. One buffer per (device, `w`), allocated (and written with the active step) on first
/// use and kept for the process; [`begin`] writes every window buffer of its device with the
/// global one, so a recorded launch that reads it replays with the right interval every step.
/// `Ok(None)`: no active step at `pos` on `device`, or the buffer could not be written.
pub fn window(
    device: &Device,
    pos: usize,
    w: usize,
) -> konyok_core::Result<Option<Tensor<1, Int>>> {
    let mut st = lock();
    match &st.active {
        Some((d, p)) if d == device && *p == pos => {}
        _ => return Ok(None),
    }
    if let Some((_, _, t)) = st.windows.iter().find(|(d, n, _)| d == device && *n == w) {
        return Ok(Some(t.clone()));
    }
    let t = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; WORDS], [WORDS]), device);
    if !write(&t, window_words(pos, w)) {
        return Ok(None);
    }
    st.windows.push((device.clone(), w, t.clone()));
    Ok(Some(t))
}

/// The step is over: kernels take their scalar path again.
pub fn end() {
    lock().active = None;
}

/// The buffer, if it holds the step of the token at `pos` on `device`.
pub fn active(device: &Device, pos: usize) -> Option<Tensor<1, Int>> {
    let mut st = lock();
    match &st.active {
        Some((d, p)) if d == device && *p == pos => Some(buffer_locked(&mut st, device)),
        _ => None,
    }
}

/// The position of the active step on `device`, if any.
pub fn active_pos(device: &Device) -> Option<usize> {
    match &lock().active {
        Some((d, p)) if d == device => Some(*p),
        _ => None,
    }
}

konyok_backend::with_cube! {
    fn write(t: &Tensor<1, Int>, words: [i32; WORDS]) -> bool {
        use konyok_backend::burn_cubecl::CubeBackend;
        let Ok(prim) = t.clone().try_into_primitive::<CubeBackend>() else { return false };
        if prim.dtype != burn::tensor::DType::I32 {
            return false;
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        prim.client.write(
            &prim.handle,
            konyok_backend::cubecl::bytes::Bytes::from_bytes_vec(bytes),
        );
        true
    }
}

konyok_backend::without_cube! {
    fn write(_t: &Tensor<1, Int>, _words: [i32; WORDS]) -> bool {
        false
    }
}
