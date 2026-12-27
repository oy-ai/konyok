// SPDX-License-Identifier: Apache-2.0

//! Benches of the kernels declared with `#[konyok_kernel]` (`konyok_kernel::kernels()`): no bench code
//! per kernel. For every registered kernel with a `bench` group and every `bench_shapes` case:
//!
//! * the problem is built once (seeded inputs; weights cycled over `KONYOK_BENCH_COLD_MB` MiB of
//!   copies where the problem does so);
//! * each baseline the problem offers (e.g. `konyok-msl`, the hand-written kernel); the first one
//!   is the error reference for the others;
//! * the kernel's production path (column `contender`, `konyok-cube` by default; autotune runs in
//!   the warm-up, outside the measurement);
//! * with `KONYOK_BENCH_SWEEP=1`, every knob configuration as `contender[label]`;
//! * the ggml reference (`ggml = "mul_mv <type>"` / `"mul_mm <type>"`; without a type, the case's
//!   format) on the same buffers. For `mul_mv_id` the output is `[tokens, k, rows]` out of the
//!   problem's expert bank and routing, and the error is taken on call 0's routing, which the
//!   error reference used.
//!
//! Timing, the summary table and the bench-gate JSON are those of [`crate::gpu::bench`].

use crate::formats::Fmt;
use crate::gpu::{bench, warm};
use crate::{Work, ggml, not_available, rel_err, selected, set_error};
use burn::tensor::Device;
use criterion::Criterion;
use konyok_backend::cubecl;
use konyok_kernel::{Case, DynProblem, Kernel, read_f32};

fn read_handle(client: &cubecl::client::Client, h: &cubecl::server::Handle) -> Vec<f32> {
    match client.read_one(h.clone()) {
        Ok(b) => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        Err(_) => Vec::new(),
    }
}

/// One ggml reference launch on (weights, activations).
type GgmlLaunch<'a> = dyn Fn(&cubecl::server::Handle, &cubecl::server::Handle) + 'a;

enum GgmlRef {
    Mv(ggml::Mv),
    MvId(ggml::Mv),
    Mm(Fmt),
}

fn ggml_ref(k: &Kernel, fmt: &str, msl: bool) -> Result<GgmlRef, String> {
    let Some(spec) = k.ggml else {
        return Err("no ggml reference declared".into());
    };
    if !msl {
        return Err("ggml's Metal kernels need the Metal (MSL) runtime".into());
    }
    let mut it = spec.split_whitespace();
    let (op, ty) = (it.next().unwrap_or(""), it.next().unwrap_or(fmt));
    let fmt = Fmt::EVERY
        .into_iter()
        .find(|f| f.ggml_name() == ty)
        .ok_or_else(|| format!("ggml type {ty} not in konyok-bench's formats"))?;
    match op.to_ascii_lowercase().as_str() {
        "mul_mv" => Ok(GgmlRef::Mv(ggml::Mv::new(fmt)?)),
        "mul_mv_id" => Ok(GgmlRef::MvId(ggml::Mv::new(fmt)?)),
        "mul_mm" => Ok(GgmlRef::Mm(fmt)),
        o => Err(format!("ggml op {o}: mul_mv, mul_mv_id or mul_mm")),
    }
}

/// Bench every registered kernel (see the module docs) on `dev`; `msl`: the device runs MSL
/// (the ggml reference column).
pub fn run(c: &mut Criterion, dev: &Device, client: &cubecl::client::Client, msl: bool) {
    let sweep = crate::knobs::bench::get().sweep;
    let cold_mb: usize = crate::knobs::bench::get().cold_mb;
    for k in konyok_kernel::kernels() {
        let Some(base_group) = k.bench else { continue };
        for &fmt in k.formats {
            let group = if k.formats.len() > 1 {
                format!("{base_group}/{fmt}")
            } else {
                base_group.to_string()
            };
            let shapes: Vec<_> = k
                .bench_shapes
                .iter()
                .filter(|s| {
                    let case = s.case();
                    let ids: Vec<String> = ["konyok-msl", k.contender, "ggml"]
                        .iter()
                        .map(|c| format!("{group}/{c}/{case}"))
                        .chain(sweep.then(|| format!("{group}/{}[", k.contender)))
                        .collect();
                    selected(&ids)
                })
                .collect();
            if shapes.is_empty() {
                continue;
            }
            let reference = ggml_ref(k, fmt, msl);
            let mut bg = c.benchmark_group(&group);
            for s in shapes {
                let case_name = s.case();
                let case = Case {
                    fmt,
                    rows: s.rows,
                    cols: s.cols,
                    tokens: s.tokens,
                    cold_mb,
                };
                let mut rng = konyok_kernel::Rng::from_label(&format!("{group}/{case_name}"));
                let p: Box<dyn DynProblem> = match (k.prepare)(dev, &case, &mut rng) {
                    Ok(p) => p,
                    Err(e) => {
                        not_available(&group, &case_name, k.contender, &e.to_string());
                        continue;
                    }
                };
                let w = p.work();
                let work = if w.flops > 0.0 {
                    Work::flops(w.flops)
                } else {
                    Work::bytes(w.bytes as usize)
                };
                let mut want: Option<Vec<f32>> = None;
                for b in p.baselines() {
                    let run = |i: u64| drop(p.launch_baseline(b, i));
                    warm(dev, 3, run);
                    match p.launch_baseline(b, 0).and_then(read_f32) {
                        Ok(o) => match &want {
                            Some(w) => set_error(&group, &case_name, b, rel_err(&o, w)),
                            None => want = Some(o),
                        },
                        Err(e) => {
                            not_available(&group, &case_name, b, &e.to_string());
                            continue;
                        }
                    }
                    bench(&mut bg, &group, &case_name, b, work, dev, run);
                }
                let run = |i: u64| drop(p.launch(None, i));
                warm(dev, 3, run);
                match p.launch(None, 0).and_then(read_f32) {
                    Ok(o) => {
                        if let Some(w) = &want {
                            set_error(&group, &case_name, k.contender, rel_err(&o, w));
                        }
                        bench(&mut bg, &group, &case_name, k.contender, work, dev, run);
                    }
                    Err(e) => not_available(&group, &case_name, k.contender, &e.to_string()),
                }
                if sweep {
                    for cfg in p.configs() {
                        let Ok(o) = p.launch(Some(&cfg), 0).and_then(read_f32) else {
                            continue;
                        };
                        let name = format!("{}[{}]", k.contender, cfg.label);
                        if let Some(w) = &want {
                            set_error(&group, &case_name, &name, rel_err(&o, w));
                        }
                        let run = |i: u64| drop(p.launch(Some(&cfg), i));
                        warm(dev, 2, run);
                        bench(&mut bg, &group, &case_name, &name, work, dev, run);
                    }
                }
                let (rows, cols, tokens) = (s.rows, s.cols, s.tokens);
                let set_ggml_error = |out: &cubecl::server::Handle| {
                    if let Some(want) = &want {
                        let error = rel_err(&read_handle(client, out), want);
                        set_error(&group, &case_name, "ggml", error);
                    }
                };
                if let Ok(GgmlRef::MvId(mv)) = &reference {
                    let Some(g0) = p.ggml_id_inputs(0) else {
                        not_available(&group, &case_name, "ggml", "the problem has no expert bank");
                        continue;
                    };
                    let out = client.empty(4 * tokens * g0.k * rows);
                    let run = |i: u64| {
                        if let Some(g) = p.ggml_id_inputs(i) {
                            mv.launch_id(
                                client, &g.bank, &g.x, &out, &g.ids, rows, cols, g.experts, g.k,
                                tokens, false,
                            );
                        }
                    };
                    warm(dev, 3, run);
                    run(0);
                    set_ggml_error(&out);
                    bench(&mut bg, &group, &case_name, "ggml", work, dev, run);
                    continue;
                }
                let out = client.empty(4 * tokens * rows);
                let mm;
                let launch: Box<GgmlLaunch<'_>> = match &reference {
                    Ok(GgmlRef::Mv(mv)) => {
                        Box::new(|w, x| mv.launch(client, w, x, &out, rows, cols, tokens))
                    }
                    Ok(GgmlRef::MvId(_)) => continue,
                    Ok(GgmlRef::Mm(f)) => match ggml::Mm::new(*f, rows, cols, tokens) {
                        Ok(m) => {
                            mm = m;
                            Box::new(|w, x| mm.launch(client, w, x, &out, rows, cols, tokens))
                        }
                        Err(e) => {
                            not_available(&group, &case_name, "ggml", &e);
                            continue;
                        }
                    },
                    Err(e) => {
                        not_available(&group, &case_name, "ggml", e);
                        continue;
                    }
                };
                if p.ggml_inputs(0).is_none() {
                    not_available(&group, &case_name, "ggml", "the problem has no ggml layout");
                    continue;
                }
                let run = |i: u64| {
                    if let Some((w, x)) = p.ggml_inputs(i) {
                        launch(&w, &x);
                    }
                };
                warm(dev, 3, run);
                set_ggml_error(&out);
                bench(&mut bg, &group, &case_name, "ggml", work, dev, run);
            }
            bg.finish();
        }
    }
}
