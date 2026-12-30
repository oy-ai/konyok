// SPDX-License-Identifier: Apache-2.0

//! W1-01, W1-02, W1-04, W2-13: the device layer's signatures (fn-pointer coercion; no device is
//! created). Filters: `buf`, `ctx`, `enc`, `enc_dev`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::type_complexity)]

use konyok_core::Result;
use konyok_exec::metal::buf::{Buf, Cb, Pso, RawBuf, SharedEvent};
use konyok_exec::metal::ctx::Ctx;
use konyok_exec::metal::enc::{Enc, trace_line, trace_mark};
use konyok_exec::metal::enc_dev::DevEnc;
use konyok_ir::kernel::{BufRef, Encoder, StepCx};

#[test]
fn buf() {
    let _: fn(&Buf, usize, usize) -> Buf = Buf::at;
    let _: fn(&Buf) -> usize = Buf::raw_id;
    let _: fn(&Buf) -> *mut u8 = Buf::ptr;
    let _: fn(&Buf, usize) -> Vec<f32> = Buf::read_f32;
    let _: fn(&Buf, usize) -> Vec<i32> = Buf::read_i32;
    let _: fn(&Buf, &[f32]) = Buf::write::<f32>;
    fn fields(b: &Buf) -> (usize, usize, bool, &RawBuf) {
        (b.off, b.len, b.ro, &b.raw)
    }
    let _ = fields;
}

#[test]
fn ctx() {
    let _: fn() -> Result<Ctx> = Ctx::new;
    let _: fn(&Ctx) -> usize = Ctx::max_buffer;
    let _: fn(&mut Ctx, &str) -> Result<()> = Ctx::compile;
    let _: fn(&mut Ctx, &str) -> Result<Pso> = Ctx::pso;
    let _: fn(&mut Ctx, &str, &str) -> Result<Pso> = Ctx::pso_src;
    let _: fn(&Ctx, usize) -> Result<Buf> = Ctx::shared;
    let _: fn(&Ctx, usize) -> Result<Buf> = Ctx::private;
    let _: fn(&Ctx, *const u8, usize) -> Result<Buf> = Ctx::no_copy;
    let _: fn(&Ctx) -> Result<SharedEvent> = Ctx::event;
    let _: fn(&mut Ctx) -> Result<usize> = Ctx::prewarm;
    let _ = Ctx::residency;
    fn fields(c: &Ctx) -> bool {
        let _ = (&c.dev, &c.queue);
        c.tops
    }
    let _ = fields;
}

#[test]
fn enc() {
    let _: fn(&Ctx, usize) -> Enc = Enc::new;
    let _: fn(&mut Enc, &SharedEvent, u64) = Enc::wait_event;
    let _: fn(&mut Enc, &SharedEvent, u64) = Enc::signal_event;
    let _: fn(&mut Enc) -> Option<Cb> = Enc::hold;
    let _: fn(&mut Enc) -> Vec<Cb> = Enc::commit_detached;
    let _: fn(&mut Enc) = Enc::commit;
    let _: fn(&mut Enc) = Enc::barrier;
    let _: fn(&mut Enc, &str, &Pso, &[&Buf], &[u64], (usize, usize, usize), usize) = Enc::dispatch;
    let _: fn(&mut Enc) -> Result<Vec<(f64, f64)>> = Enc::finish;
    let _: fn(&str, usize, usize) = trace_mark;
    let _: fn(&str, &[usize], &[u64], (usize, usize, usize), usize) -> String = trace_line;
    let _ = |e: &Enc| {
        (
            e.n_dispatch,
            e.commit_every,
            e.concurrent,
            e.no_hazard,
            e.per_dispatch,
        ) == (e.recs.len(), e.n_barrier, false, false, false)
    };
}

#[test]
fn enc_dev() {
    fn encoder<E: Encoder>() {}
    encoder::<DevEnc<'static>>();
    let _ = |c: &'static mut Ctx,
             e: &'static mut Enc,
             s: StepCx,
             b: &'static dyn Fn(BufRef) -> Result<Buf>,
             ev: &'static [SharedEvent]| DevEnc::new(c, e, s, b, ev);
}
