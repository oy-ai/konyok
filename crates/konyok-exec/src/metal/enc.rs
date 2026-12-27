// SPDX-License-Identifier: Apache-2.0

//! Task W1-04 (H): the dispatch recorder (`ds:metal/mtl.rs:275–301`, `353–518`: `Enc`;
//! `trace_dispatch`, `trace_mark`; `hold` from q).

use super::buf::{Buf, Cb, Pso, SharedEvent};
use super::ctx::Ctx;
use super::wmask;
use konyok_core::{Error, Result};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLDispatchType, MTLEvent, MTLSize,
};
use std::ffi::c_void;
use std::ptr::NonNull;

type Ce = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

/// Under `KONYOK_DISPATCH_TRACE`: a call boundary line `{"call","nt","pos"}` before the dispatches
/// of one engine call.
pub fn trace_mark(call: &str, nt: usize, pos: usize) {
    let _ = (call, nt, pos);
}

/// One `KONYOK_DISPATCH_TRACE` line (what `trace_dispatch` writes); `ids` = the buffers' first-use
/// numbers (`b<n>`).
pub fn trace_line(
    name: &str,
    ids: &[usize],
    info: &[u64],
    grid: (usize, usize, usize),
    threads: usize,
) -> String {
    let ids: Vec<String> = ids.iter().map(|n| format!("b{n}")).collect();
    format!(
        r#"{{"name":"{name}","grid":[{},{},{}],"threads":{threads},"params":{info:?},"buffers":{ids:?}}}"#,
        grid.0, grid.1, grid.2
    )
}

/// `KONYOK_DISPATCH_TRACE=<file>`: one JSONL line per dispatch (name, grid, threads, params, buffers renamed `b0, b1..`
/// by first use), for `tools/gates/trace.sh`. Off (one atomic load per dispatch) when unset.
fn trace_dispatch(
    name: &str,
    bufs: &[&Buf],
    info: &[u64],
    grid: (usize, usize, usize),
    threads: usize,
) {
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};
    type Sink = Option<
        Mutex<(
            std::fs::File,
            std::collections::HashMap<(usize, usize), usize>,
        )>,
    >;
    static SINK: OnceLock<Sink> = OnceLock::new();
    let sink = SINK.get_or_init(|| {
        let path = std::env::var_os("KONYOK_DISPATCH_TRACE")?;
        Some(Mutex::new((
            std::fs::File::create(path).ok()?,
            std::collections::HashMap::new(),
        )))
    });
    let Some(m) = sink else { return };
    let Ok(mut g) = m.lock() else { return };
    let (f, names) = &mut *g;
    let ids: Vec<usize> = bufs
        .iter()
        .map(|b| {
            let n = names.len();
            *names
                .entry((Retained::as_ptr(&b.raw) as usize, b.off))
                .or_insert(n)
        })
        .collect();
    let _ = writeln!(f, "{}", trace_line(name, &ids, info, grid, threads));
}

/// Per-dispatch record for profiles.
#[derive(Debug, Clone)]
pub struct DispatchRec {
    pub name: String,
    pub cb: usize,
}

/// Records dispatches into command buffers. `Serial` dispatch: each dispatch sees the previous
/// ones' writes. Commits every `commit_every` dispatches (0 = only at `finish`).
#[allow(missing_debug_implementations)]
pub struct Enc {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    cb: Option<Cb>,
    enc: Option<Ce>,
    committed: Vec<Cb>,
    pub n_dispatch: usize,
    in_cb: usize,
    pub commit_every: usize,
    pub concurrent: bool,
    /// Concurrent without any barrier (probes only).
    pub no_hazard: bool,
    /// One command buffer per dispatch (`--profile`): GPU start/end per dispatch.
    pub per_dispatch: bool,
    pub recs: Vec<DispatchRec>,
    last_pso: usize,
    /// Ranges touched since the last barrier: (buffer, start, end, written).
    touched: Vec<(usize, usize, usize, bool)>,
    pub n_barrier: usize,
}

#[allow(clippy::expect_used)]
impl Enc {
    pub fn new(ctx: &Ctx, commit_every: usize) -> Enc {
        Enc {
            queue: ctx.queue.clone(),
            cb: None,
            enc: None,
            committed: Vec::new(),
            n_dispatch: 0,
            in_cb: 0,
            commit_every,
            concurrent: std::env::var("KONYOK_DS41_CONCURRENT").is_ok_and(|v| v != "0"),
            no_hazard: false,
            per_dispatch: false,
            recs: Vec::new(),
            last_pso: 0,
            touched: Vec::new(),
            n_barrier: 0,
        }
    }

    /// A command buffer of the queue, which hands out 64 at a time and then blocks. The pool drops
    /// Metal's own reference, so that one released uncommitted returns to the queue at once.
    fn command_buffer(&self) -> Cb {
        autoreleasepool(|_| self.queue.commandBuffer()).expect("Metal: no command buffer")
    }

    /// Ends the open encoder (the command buffer stays open) and makes the rest of this command
    /// buffer wait until `ev` reaches `v`.
    pub fn wait_event(&mut self, ev: &SharedEvent, v: u64) {
        if let Some(e) = self.enc.take() {
            e.endEncoding();
        }
        if self.cb.is_none() {
            self.cb = Some(self.command_buffer());
        }
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&**ev);
        self.cb
            .as_ref()
            .expect("cb")
            .encodeWaitForEvent_value(ev, v);
    }

    /// Signals `ev` = `v` once everything encoded so far has run.
    pub fn signal_event(&mut self, ev: &SharedEvent, v: u64) {
        if let Some(e) = self.enc.take() {
            e.endEncoding();
        }
        if self.cb.is_none() {
            self.cb = Some(self.command_buffer());
        }
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&**ev);
        self.cb.as_ref().expect("cb").encodeSignalEvent_value(ev, v);
    }

    /// Ends the open command buffer and hands it back enqueued but not committed (its place in the queue
    /// is fixed; the GPU runs it once someone commits it). It is also kept for [`Enc::finish`] to wait on.
    pub fn hold(&mut self) -> Option<Cb> {
        if let Some(e) = self.enc.take() {
            e.endEncoding();
        }
        let cb = self.cb.take()?;
        cb.enqueue();
        self.committed.push(cb.clone());
        Some(cb)
    }

    /// Whether everything encoded so far is one open command buffer, and stays so until
    /// [`Enc::commit`]: the stream can be kept and committed later, or dropped unrun.
    pub fn can_defer(&self) -> bool {
        !self.per_dispatch && self.commit_every == 0 && self.committed.is_empty()
    }

    /// Drops the open command buffer unrun.
    pub fn discard(&mut self) {
        if let Some(e) = self.enc.take() {
            e.endEncoding();
        }
        self.cb = None;
        self.n_dispatch = 0;
    }

    /// Commits and hands back the committed command buffers without waiting.
    pub fn commit_detached(&mut self) -> Vec<Cb> {
        self.commit();
        std::mem::take(&mut self.committed)
    }

    fn encoder(&mut self) -> &Ce {
        if self.enc.is_none() {
            let cb = match self.cb.take() {
                Some(cb) => cb,
                None => self.command_buffer(),
            };
            let ty = if self.concurrent {
                MTLDispatchType::Concurrent
            } else {
                MTLDispatchType::Serial
            };
            let e = autoreleasepool(|_| cb.computeCommandEncoderWithDispatchType(ty))
                .expect("Metal: no compute encoder");
            self.cb = Some(cb);
            self.enc = Some(e);
            self.in_cb = 0;
            self.last_pso = 0;
            self.touched.clear();
        }
        self.enc.as_ref().expect("encoder")
    }

    /// Ends the open encoder and commits its command buffer.
    pub fn commit(&mut self) {
        if let Some(e) = self.enc.take() {
            e.endEncoding();
        }
        if let Some(cb) = self.cb.take() {
            cb.commit();
            self.committed.push(cb);
        }
    }

    /// A memory barrier (concurrent encoders only).
    pub fn barrier(&mut self) {
        if self.concurrent
            && let Some(e) = &self.enc
        {
            e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }

    /// One dispatch: buffers at 0.., `info` (u64 words) via setBytes at the next index.
    #[allow(clippy::multiple_unsafe_ops_per_block)]
    pub fn dispatch(
        &mut self,
        name: &str,
        pso: &Pso,
        bufs: &[&Buf],
        info: &[u64],
        grid: (usize, usize, usize),
        threads: usize,
    ) {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return;
        }
        trace_dispatch(name, bufs, info, grid, threads);
        let per = self.per_dispatch;
        let conc = self.concurrent;
        let pso_id = Retained::as_ptr(pso) as usize;
        let e = self.encoder().clone();
        let same = self.last_pso == pso_id;
        if conc && !self.no_hazard {
            let mask = wmask::ds(name, bufs.len());
            let mut hazard = false;
            for (i, b) in bufs.iter().enumerate() {
                if b.ro {
                    continue;
                }
                let w = mask >> i & 1 == 1;
                let id = Retained::as_ptr(&b.raw) as usize;
                let (s0, s1) = (b.off, b.off + b.len);
                if self
                    .touched
                    .iter()
                    .any(|&(tid, a, z, tw)| tid == id && a < s1 && s0 < z && (w || tw))
                {
                    hazard = true;
                    break;
                }
            }
            if hazard {
                e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                self.n_barrier += 1;
                self.touched.clear();
            }
            for (i, b) in bufs.iter().enumerate() {
                if !b.ro {
                    self.touched.push((
                        Retained::as_ptr(&b.raw) as usize,
                        b.off,
                        b.off + b.len,
                        mask >> i & 1 == 1,
                    ));
                }
            }
        }
        if !same {
            e.setComputePipelineState(pso);
        }
        // SAFETY: buffers outlive the command buffer (owned by the engine); info is copied by the driver.
        unsafe {
            for (i, b) in bufs.iter().enumerate() {
                e.setBuffer_offset_atIndex(Some(&b.raw), b.off, i);
            }
            if !info.is_empty() {
                e.setBytes_length_atIndex(
                    NonNull::new_unchecked(info.as_ptr() as *mut c_void),
                    info.len() * 8,
                    bufs.len(),
                );
            }
        }
        e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: grid.0,
                height: grid.1,
                depth: grid.2,
            },
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
        self.last_pso = pso_id;
        self.n_dispatch += 1;
        self.in_cb += 1;
        if per {
            self.recs.push(DispatchRec {
                name: name.to_string(),
                cb: self.committed.len(),
            });
            self.commit();
        } else if self.commit_every > 0 && self.in_cb >= self.commit_every {
            self.commit();
        }
    }

    /// Commits what is open and waits for every committed command buffer. Returns the GPU
    /// `(start, end)` times (s) of each command buffer. The first failure is returned after the
    /// later committed buffers ended too: nothing writes the call's buffers any more. A buffer from
    /// [`Enc::hold`] has to be committed before this call, also when the caller gives up: the wait
    /// for it would not end.
    pub fn finish(&mut self) -> Result<Vec<(f64, f64)>> {
        self.commit();
        let mut t = Vec::with_capacity(self.committed.len());
        let mut failed = None;
        for cb in self.committed.drain(..) {
            cb.waitUntilCompleted();
            if let Some(err) = cb.error()
                && failed.is_none()
            {
                failed = Some(Error::Internal(format!(
                    "Metal command buffer failed: {err:?}"
                )));
            }
            t.push((cb.GPUStartTime(), cb.GPUEndTime()));
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(t),
        }
    }
}

impl Drop for Enc {
    /// Metal requires every encoder ended before its release.
    fn drop(&mut self) {
        if let Some(e) = self.enc.take() {
            e.endEncoding();
        }
    }
}
