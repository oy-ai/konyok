// SPDX-License-Identifier: Apache-2.0

//! `#[cube]` kernels in the Metal plan executor (`konyok_exec::metal::cube`): a ported kernel gives
//! the bits of the MSL it replaced (the frozen text, `fixtures/msl`), its launches share the open
//! command buffer, and a kernel that needs more than the launch binds is refused.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_backend::msl::compile;
use konyok_exec::metal::buf::{Buf, Pso};
use konyok_exec::metal::cube::{CubeEntryRegistry, Target, buffer};
use konyok_exec::metal::enc_dev::DevEnc;
use konyok_exec::metal::{Ctx, Enc};
use konyok_ir::kernel::{BufId, BufRef, Encoder, Launch};
use smallvec::smallvec;

const THREADS: u32 = 1024;

/// The frozen MSL `q_argmax` and the `#[cube]` one.
fn pipelines(ctx: &mut Ctx) -> (Pso, Pso) {
    let text = m3::ported("q", "q_argmax");
    let frozen = Ctx::new().unwrap().pso_src("q_argmax", &text).unwrap();
    (frozen, ctx.pso("q_argmax").unwrap())
}

fn launch(enc: &mut Enc, pipeline: &Pso, logits: &Buf, chosen: &Buf, rows: usize, columns: usize) {
    let grid = (rows, 1, 1);
    let info = [columns as u64];
    enc.dispatch(
        "argmax",
        pipeline,
        &[logits, chosen],
        &info,
        grid,
        THREADS as usize,
    );
}

/// Pseudo-random logits, `levels` distinct values (few: many ties).
fn noise(count: usize, levels: u64, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            ((state >> 33) % levels) as f32 / 64.0 - 16.0
        })
        .collect()
}

#[test]
fn argmax_gives_the_bits_of_the_frozen_kernel() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let (frozen, cube) = pipelines(&mut ctx);
    for columns in [1usize, 31, 1023, 1024, 1025, 5000, 151_936] {
        let mut data = noise(columns, 1 << 30, 7);
        data.extend(noise(columns, 3, 11));
        for value in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -0.0, f32::MIN] {
            data.extend(vec![value; columns]);
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut row = noise(columns, 1 << 30, 13);
            for place in (0..columns).step_by(3) {
                row[place] = value;
            }
            data.extend(row);
        }
        let mut last = vec![-1.0f32; columns];
        last[columns - 1] = 2.0;
        data.extend(last);
        let rows = data.len() / columns;
        let logits = ctx.shared(data.len() * 4).unwrap();
        logits.write(&data);
        let mut outs = Vec::new();
        for pipeline in [&frozen, &cube] {
            let chosen = ctx.shared(rows * 4).unwrap();
            chosen.write(&vec![-7i32; rows]);
            let mut enc = Enc::new(&ctx, 0);
            launch(&mut enc, pipeline, &logits, &chosen, rows, columns);
            enc.finish().unwrap();
            outs.push(chosen.read_i32(rows));
        }
        assert_eq!(outs[0], outs[1], "{columns} columns");
        assert!(outs[1].iter().all(|&at| (0..columns as i32).contains(&at)));
        assert_eq!(outs[1][rows - 1], columns as i32 - 1);
    }
}

#[test]
fn launches_share_the_open_command_buffer() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let pipeline = ctx.pso("q_argmax").unwrap();
    let columns = 2048;
    let logits = ctx.shared(columns * 4).unwrap();
    logits.write(&noise(columns, 1 << 30, 3));
    let chosen = ctx.shared(4).unwrap();
    let mut enc = Enc::new(&ctx, 0);
    for _ in 0..8 {
        launch(&mut enc, &pipeline, &logits, &chosen, 1, columns);
    }
    assert_eq!(enc.finish().unwrap().len(), 1);
}

/// A command queue hands out 64 command buffers at a time and blocks for the next one: a stream
/// dropped unrun must give its own back at once, not when its thread ends.
#[test]
fn dropped_streams_do_not_fill_the_queue() {
    let (done, waiting) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        m3::link();
        let mut ctx = Ctx::new().unwrap();
        let pipeline = ctx.pso("q_argmax").unwrap();
        let columns = 64;
        let logits = ctx.shared(columns * 4).unwrap();
        let chosen = ctx.shared(4).unwrap();
        for dropped in 1..=200 {
            let mut enc = Enc::new(&ctx, 0);
            launch(&mut enc, &pipeline, &logits, &chosen, 1, columns);
            enc.discard();
            done.send(dropped).unwrap();
        }
    });
    let mut dropped = 0;
    while dropped < 200 {
        dropped = waiting
            .recv_timeout(std::time::Duration::from_secs(120))
            .unwrap_or_else(|_| panic!("blocked after {dropped} dropped streams"));
    }
}

/// The path of the plan fragments: the pipeline by name and the launch from their encoder.
#[test]
fn the_plan_encoder_launches_it() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let columns = 3000;
    let mut data = noise(2 * columns, 1 << 30, 17);
    data[1234] = 1e9;
    data[columns + 2999] = 1e9;
    let logits = ctx.shared(data.len() * 4).unwrap();
    logits.write(&data);
    let chosen = ctx.shared(8).unwrap();
    let range = |place: u32, len: usize| BufRef {
        id: BufId::Val(place, 0),
        off: 0,
        len: len as u64,
    };
    let find = |at: BufRef| {
        let whole = match at.id {
            BufId::Val(0, 0) => &logits,
            _ => &chosen,
        };
        Ok(whole.at(at.off as usize, at.len as usize))
    };
    let mut enc = Enc::new(&ctx, 0);
    let step = m3::step(1, 0, 8, 32);
    let mut plan = DevEnc::new(&mut ctx, &mut enc, step, &find, &[]);
    let pipeline = plan.pso("q_argmax").unwrap();
    assert_eq!(plan.pso("q_argmax").unwrap(), pipeline);
    plan.launch(Launch {
        name: "argmax".into(),
        pso: pipeline,
        bufs: smallvec![range(0, data.len() * 4), range(1, 8)],
        writes: 0b10,
        params: smallvec![columns as u64],
        grid: [2, 1, 1],
        threads: THREADS,
    });
    plan.finish().unwrap();
    assert_eq!(chosen.read_i32(2), [1234, 2999]);
}

#[test]
fn the_preload_builds_every_registered_kernel() {
    m3::link();
    CubeEntryRegistry::validate().unwrap();
    let mut ctx = Ctx::new().unwrap();
    ctx.compile(&m3::ported("q", "q_argmax")).unwrap();
    let cubes = CubeEntryRegistry::ids().len();
    assert_eq!(ctx.prewarm().unwrap(), 1 + cubes);
}

#[cube(launch_unchecked)]
fn narrow_scalar(out: &mut [u32], value: u32) {
    out[UNIT_POS as usize] = value;
}

#[cube(launch_unchecked)]
fn reads_length(out: &mut [u32]) {
    out[UNIT_POS as usize] = out.len() as u32;
}

#[test]
fn a_kernel_that_needs_more_than_the_launch_binds_is_refused() {
    let target = Target::metal().unwrap();
    let narrow = narrow_scalar::NarrowScalar::new(
        Target::settings(32),
        target.device.clone(),
        target.runtime.clone(),
        buffer(),
        (),
    );
    let error = compile(&narrow).unwrap_err().to_string();
    assert!(error.contains("not u64"), "{error}");
    let length = reads_length::ReadsLength::new(
        Target::settings(32),
        target.device,
        target.runtime,
        buffer(),
    );
    let error = compile(&length).unwrap_err().to_string();
    assert!(error.contains("length"), "{error}");
}

/// Device time of the frozen kernel, the `#[cube]` one and the frozen one again (the A/A control),
/// interleaved. Prints; asserts nothing (a shared GPU is noisy).
#[test]
#[ignore = "a measurement: run alone on an idle GPU with --ignored --nocapture"]
fn argmax_device_time() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let (frozen, cube) = pipelines(&mut ctx);
    let (rows, columns, launches) = (1usize, 151_936usize, 200);
    let logits = ctx.shared(rows * columns * 4).unwrap();
    logits.write(&noise(rows * columns, 1 << 30, 5));
    let chosen = ctx.shared(rows * 4).unwrap();
    let mut times = [Vec::new(), Vec::new(), Vec::new()];
    for round in 0..63 {
        for turn in 0..3 {
            let side = (round + turn) % 3;
            let pipeline = [&frozen, &cube, &frozen][side];
            let mut enc = Enc::new(&ctx, 0);
            for _ in 0..launches {
                launch(&mut enc, pipeline, &logits, &chosen, rows, columns);
            }
            let spans = enc.finish().unwrap();
            let busy: f64 = spans.iter().map(|(start, end)| end - start).sum();
            if round >= 3 {
                times[side].push(busy / f64::from(launches) * 1e6);
            }
        }
    }
    let ratio = |side: usize| {
        let mut ratios: Vec<f64> = times[side]
            .iter()
            .zip(&times[0])
            .map(|(new, base)| new / base)
            .collect();
        ratios.sort_by(f64::total_cmp);
        [ratios[15], ratios[30], ratios[45]]
    };
    let median = |side: usize| {
        let mut sorted = times[side].clone();
        sorted.sort_by(f64::total_cmp);
        sorted[30]
    };
    println!(
        "us per launch: frozen {:.2} cube {:.2} frozen again {:.2}",
        median(0),
        median(1),
        median(2)
    );
    println!("cube / frozen (quartiles) {:.4?}", ratio(1));
    println!("frozen / frozen (quartiles) {:.4?}", ratio(2));
}
