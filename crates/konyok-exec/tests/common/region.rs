// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C2: the generic harness of the Cube plan tests (`launchers`, `rules`, `emit_trace`,
//! `plan_diff`, `island`). One table row per launcher and per rule; no per-task test code.
//!
//! Fixtures (written by M4-J0 on the GPUs; the layout is this harness's contract):
//! - `fixtures/caps/<device>.json`: `DevCaps` (`<device>` = `metal-0`, `vulkan-0`, `cuda-0`).
//! - `fixtures/launch/<row>/meta.json`: `{"device": "<caps stem>", "header": "<fixtures/headers
//!   stem>", "mdf": "<built-in MDF id>"}`.
//! - `fixtures/launch/<row>/<preset>/<class>.jsonl`: one `ltrace::Rec` per line, in launch order;
//!   `<class>` = `decode` (T 1), `verify` (T 4), `prefill512`, `prefill91`, `two_seqs` (decode, two
//!   sequences).
//! - `fixtures/launch/refuse.jsonl`: `{"w", "a", "device"}` per launch a wrapper refuses there
//!   (written by the T-L task that finds such a branch; `describe` must be `None`).

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::{dev, link, new_cache, prompt, tiny};
use burn::tensor::{Int, Tensor, TensorData};
use konyok_backend::burn_cubecl::CubeBackend;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::devcaps::DevCaps;
use konyok_backend::ltrace::Rec;
use konyok_exec::cube::{self, CubeLoader, CubeRun, Form, Val};
use konyok_graph::{CausalLm, SequenceCache};
use konyok_ir::kernel::Numerics;
use konyok_ir::ty::{Graph, SeqRows};
use konyok_ir::{CallClass, Kernel, SeqBucket, TBucket};
use konyok_kernel::launch::{LaunchRegistry, Tuner};
use konyok_loader::source::WeightSource;
use konyok_mdf::Resolved;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// Every caps fixture: (stem, caps).
pub fn caps_fixtures() -> Vec<(String, DevCaps)> {
    let mut v: Vec<(String, DevCaps)> = files(&fixtures().join("caps"), "json")
        .into_iter()
        .map(|p| {
            let c = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
            (stem(&p), c)
        })
        .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

pub fn caps(device: &str) -> DevCaps {
    caps_fixtures()
        .into_iter()
        .find(|(s, _)| s == device)
        .unwrap_or_else(|| panic!("fixtures/caps/{device}.json missing (M4-J0)"))
        .1
}

/// A launch fixture file.
#[derive(Debug, Clone)]
pub struct Trace {
    pub row: String,
    pub preset: String,
    pub class: String,
    pub device: String,
    pub header: String,
    pub mdf: String,
    pub recs: Vec<Rec>,
}

/// Every launch fixture (`fixtures/launch/**`).
pub fn traces() -> Vec<Trace> {
    let root = fixtures().join("launch");
    let mut out = Vec::new();
    for row in dirs(&root) {
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(row.join("meta.json")).unwrap()).unwrap();
        let s = |k: &str| {
            meta[k]
                .as_str()
                .unwrap_or_else(|| panic!("{}: {k}", row.display()))
                .to_string()
        };
        for preset in dirs(&row) {
            for f in files(&preset, "jsonl") {
                let recs = std::fs::read_to_string(&f)
                    .unwrap()
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| serde_json::from_str(l).unwrap())
                    .collect();
                out.push(Trace {
                    row: stem(&row),
                    preset: stem(&preset),
                    class: stem(&f),
                    device: s("device"),
                    header: s("header"),
                    mdf: s("mdf"),
                    recs,
                });
            }
        }
    }
    out
}

/// The call class and sequence layout of a fixture class name.
pub fn class_of(name: &str) -> (CallClass, Vec<usize>) {
    let (t, rows) = match name {
        "decode" => (TBucket::One, vec![1]),
        "verify" => (TBucket::Few, vec![4]),
        "two_seqs" => (TBucket::Few, vec![1, 1]),
        _ => match name
            .strip_prefix("prefill")
            .and_then(|n| n.parse::<usize>().ok())
        {
            Some(n) if n > 8 => (TBucket::Many, vec![n]),
            Some(n) if n > 1 => (TBucket::Few, vec![n]),
            _ => panic!("unknown fixture class {name}"),
        },
    };
    let class = CallClass {
        t,
        seqs: if rows.len() > 1 {
            SeqBucket::Many
        } else {
            SeqBucket::One
        },
        tapped: false,
        adapters: false,
        chain: name == "verify",
        replay: false,
    };
    (class, rows)
}

/// T-L: every record of launcher `id` equals its `describe` on its device's caps; refusals are
/// `None`. Fails when the launcher is not registered or has no record.
pub fn check_launcher(id: &str) {
    link();
    let l = LaunchRegistry::get(id).unwrap_or_else(|| panic!("launcher {id} is not registered"));
    let mut n = 0;
    for t in traces() {
        let c = caps(&t.device);
        for r in t.recs.iter().filter(|r| r.w == id) {
            let got = l.describe(&r.a, &c);
            if r.d
                .iter()
                .all(|d| d.grid == [0, 0, 0] && d.sizes.is_empty())
            {
                let got = got.unwrap_or_else(|| {
                    panic!(
                        "{id} on {}/{}/{}: describe refused {:?}",
                        t.row, t.preset, t.class, r.a
                    )
                });
                let short = |n: &str| n.rsplit("::").next().unwrap_or(n).to_string();
                let want: Vec<String> = r.d.iter().map(|d| short(&d.name)).collect();
                let have: Vec<String> = got.iter().map(|d| short(&d.name)).collect();
                assert_eq!(
                    have, want,
                    "{id} on {}/{}/{} (name-only): args {:?}",
                    t.row, t.preset, t.class, r.a
                );
                n += 1;
                continue;
            }
            assert_eq!(
                got.as_ref(),
                Some(&r.d),
                "{id} on {}/{}/{}: args {:?}",
                t.row,
                t.preset,
                t.class,
                r.a
            );
            n += 1;
        }
    }
    assert!(n > 0, "{id}: no record in fixtures/launch (M4-J0)");
    let refuse = fixtures().join("launch/refuse.jsonl");
    for line in std::fs::read_to_string(refuse)
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.trim().is_empty())
    {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        if v["w"] == id {
            let a: Vec<u32> = serde_json::from_value(v["a"].clone()).unwrap();
            let c = caps(v["device"].as_str().unwrap());
            assert!(
                l.describe(&a, &c).is_none(),
                "{id}: describe({a:?}) on {} must refuse",
                v["device"]
            );
        }
    }
}

/// The header graph of a fixture row, hoisted (`konyok_ir::lower`), and its resolved MDF.
pub fn header_graph(header: &str, mdf: &str) -> (Arc<dyn WeightSource>, Resolved, Graph) {
    link();
    let p = fixtures().join("headers").join(format!("{header}.json"));
    let src: Arc<dyn WeightSource> =
        Arc::new(konyok_loader::header::from_json(&std::fs::read_to_string(&p).unwrap()).unwrap());
    let r = resolve(mdf, src.as_ref());
    let g = graph(&r, src.as_ref());
    (src, r, g)
}

pub fn resolve(id: &str, src: &dyn WeightSource) -> Resolved {
    let lim = konyok_mdf::Limits::DEFAULT;
    let doc =
        konyok_mdf::yaml::parse(konyok_mdf::MdfRegistry::require(id).unwrap().def().yaml, &lim).unwrap();
    let srcs = konyok_mdf::resolved::Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(src).unwrap(),
    );
    konyok_mdf::resolve::resolve(doc, &srcs, &[], &lim).unwrap()
}

/// `r` typed, bound, with states.
pub fn graph_raw(r: &Resolved) -> Graph {
    let mut g = konyok_ir::build::types(r).unwrap();
    konyok_ir::build::weights(&mut g, r).unwrap();
    konyok_ir::build::states(&mut g).unwrap();
    g
}

/// [`graph_raw`] with the transforms hoisted (`konyok_ir::lower`, M4-E07): what a Cube plan tiles.
pub fn graph(r: &Resolved, src: &dyn WeightSource) -> Graph {
    let t = konyok_loader::transform::plan_all(src).unwrap();
    konyok_ir::lower::hoist_transforms(&graph_raw(r), r, &t).unwrap()
}

/// The registered kernel of a rule stem (`c/<stem>.rs` registers id `c_<stem>`).
pub fn rule(stem: &str) -> &'static dyn Kernel {
    konyok_ir::KernelRegistry::get(&format!("c_{stem}"))
        .unwrap_or_else(|| panic!("rule c_{stem} is not registered"))
}

/// Fixture winners (`fixtures/tune/<device>.json`: shape key → candidate name), else the first.
pub struct FixtureTuner(pub serde_json::Value);

impl Tuner for FixtureTuner {
    fn pick(
        &mut self,
        kernel: &str,
        shape_key: &str,
        candidates: &[String],
    ) -> konyok_core::Result<usize> {
        let k = format!("{kernel}|{shape_key}");
        Ok(self.0[&k]
            .as_str()
            .and_then(|n| candidates.iter().position(|c| c == n))
            .unwrap_or(0))
    }
}

pub fn tuner(device: &str) -> Box<dyn Tuner + Send> {
    let p = fixtures().join("tune").join(format!("{device}.json"));
    let v = std::fs::read_to_string(p)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(serde_json::Value::Null);
    Box::new(FixtureTuner(v))
}

/// The plan of a fixture trace with `ks` (a dry loader: the header source, the cube-cpu device).
pub fn dry_plan(t: &Trace, ks: &[&'static dyn Kernel]) -> (konyok_plan::plan::Plan, DevCaps) {
    let (src, r, g) = header_graph(&t.header, &t.mdf);
    let c = caps(&t.device);
    let (device, _) = dev();
    let mut ld = CubeLoader::new(
        &device,
        c.clone(),
        src.clone(),
        Arc::new(r),
        Default::default(),
        tuner(&t.device),
        None,
    )
    .unwrap();
    let (class, rows) = class_of(&t.class);
    let max_t = rows.iter().sum();
    let cx = konyok_ir::SelectCx {
        g: &g,
        class,
        numerics: Numerics::Fast,
        backend: konyok_ir::kernel::Backend::Cube,
        caps: Some(&c),
    };
    let mut off: BTreeSet<&str> = ks
        .iter()
        .map(|k| k.id())
        .filter(|id| stubbed_rule(id))
        .collect();
    let keep: Vec<_> = loop {
        let steps = konyok_plan::fuse::tile(&g, ks, &cx, &off).unwrap();
        let mut keep = Vec::new();
        let mut stubbed = Vec::new();
        for s in steps {
            match s
                .kernel
                .prepare(&s.m, &mut konyok_ir::kernel::LoadCx { g: &g, x: &mut ld })
            {
                Ok(_) => keep.push(s),
                Err(e) if e.to_string().contains("not implemented yet") => {
                    stubbed.push(s.kernel.id())
                }
                Err(_) => {}
            }
        }
        let before = off.len();
        off.extend(stubbed);
        if off.len() == before {
            break keep;
        }
    };
    let mut p = konyok_plan::plan::build(
        &g,
        keep,
        &mut konyok_ir::kernel::LoadCx { g: &g, x: &mut ld },
        max_t,
        4096,
    )
    .unwrap();
    p.class = class;
    (p, c)
}

/// Whether rule `id` (`c_<stem>`) still has a `not_yet(` in `src/c/<stem>.rs` (read once per id).
fn stubbed_rule(id: &str) -> bool {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static C: OnceLock<Mutex<HashMap<String, bool>>> = OnceLock::new();
    let Some(stem) = id.strip_prefix("c_") else {
        return false;
    };
    let mut m = C.get_or_init(Default::default).lock().unwrap();
    *m.entry(id.to_string()).or_insert_with(|| {
        let f = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("src/c/{stem}.rs"));
        std::fs::read_to_string(f).is_ok_and(|t| t.contains("Error::not_yet("))
    })
}

/// `(w, a)` of records.
pub fn wa(recs: &[Rec]) -> Vec<(String, Vec<u32>)> {
    recs.iter().map(|r| (r.w.clone(), r.a.clone())).collect()
}

/// T-R part (1): on every fixture where rule `stem` matches, the `(w, a)` of its launches (a
/// plan of every Cube rule and the islands, dry) appear in the fixture's records, in order (an
/// in-order subsequence; `emit_trace` checks the whole sequence).
pub fn check_rule_trace(stem: &str) {
    let me = rule(stem);
    let mut matched = 0;
    for t in traces().into_iter().filter(|t| !t.mdf.is_empty()) {
        let (p, c) = dry_plan(&t, &cube::kernels(t.device.starts_with("cuda")));
        let nt: usize = class_of(&t.class).1.iter().sum();
        if !p.steps.iter().any(|s| s.kernel.id() == me.id()) {
            continue;
        }
        let konyok_plan::plan::Plan {
            class,
            steps,
            preps,
            arena,
            decl,
            bytes,
        } = p;
        let mut mine = Vec::new();
        for (s, pr) in steps.into_iter().zip(preps) {
            if s.kernel.id() != me.id() {
                continue;
            }
            let one = konyok_plan::plan::Plan {
                class,
                steps: vec![s],
                preps: vec![pr],
                arena: arena.clone(),
                decl: decl.clone(),
                bytes,
            };
            mine.extend(wa(&cube::dry_rows(&one, &c, nt).unwrap()));
        }
        assert!(
            !mine.is_empty(),
            "{stem}: takes a node of {}/{}/{} and launches nothing",
            t.row,
            t.preset,
            t.class
        );
        let all = wa(&t.recs);
        if !mine.iter().all(|x| all.iter().any(|y| y.0 == x.0)) {
            continue;
        }
        matched += 1;
        for x in &mine {
            assert!(
                all.contains(x),
                "{stem}: {x:?} not recorded in {}/{}/{}",
                t.row,
                t.preset,
                t.class
            );
        }
    }
    assert!(matched > 0, "{stem}: matches no fixture (M4-J0 rows)");
}

/// One forward of `toks` at the cache's position through the eager model.
pub fn eager_logits(
    lm: &dyn CausalLm,
    toks: &[u32],
    cache: &mut konyok_cache::contiguous::ContiguousSequenceCache,
) -> Vec<f32> {
    super::forward(lm, &[(toks, false)], &mut [cache]).remove(0)
}

/// Runs a test that needs a CubeCL device: on `KONYOK_EXEC_DEVICE` when it is one, else on the
/// first one this build can open (cube-cpu, else the GPU: a Metal build has no cube-cpu), which
/// [`dev`] then returns inside `body`.
pub fn on_cube(body: impl FnOnce()) {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            super::CHOSEN.set(None);
        }
    }
    let _restore = Restore;
    if !matches!(
        dev().0.as_dispatch(),
        burn::backend::DispatchDevice::Cube(_)
    ) {
        let (name, _) = konyok_kernel::devices()
            .into_iter()
            .next()
            .expect("a CubeCL device");
        super::CHOSEN.set(Some(name));
    }
    body();
}

/// The Cube plan side of a tiny checkpoint: graph, loader, plans per call.
pub struct CubeSide {
    pub g: Graph,
    pub ld: CubeLoader,
    pub caps: DevCaps,
    pub ks: Vec<&'static dyn Kernel>,
    /// Kernel ids switched off in every plan: as in [`dry_plan`], the rules of `ks` whose source
    /// still has `Error::not_yet(` ([`stubbed_rule`]), so an accept is not blocked by unrelated
    /// stubs. Callers may edit it (the T-R values check keeps the rule under test on).
    pub off: BTreeSet<&'static str>,
    /// Kernel ids of the steps of every plan [`cube_logits`] ran so far.
    pub used: BTreeSet<&'static str>,
}

pub fn cube_side(arch: &str, path: &Path, ks: Vec<&'static dyn Kernel>) -> CubeSide {
    let (src, r) = super::resolved(arch, path);
    let g = graph(&r, src.as_ref());
    let (device, bc) = dev();
    let client = match device.as_dispatch() {
        burn::backend::DispatchDevice::Cube(d) => d.client(),
        _ => panic!("the Cube plan tests need a CubeCL device (region::on_cube)"),
    };
    let caps = konyok_backend::devcaps::dev_caps(&client, &bc);
    let eager = super::loader(
        src.clone(),
        r.clone(),
        konyok_graph::LoadOptions::default().numerics,
    );
    let ld = CubeLoader::new(
        &device,
        caps.clone(),
        src.clone(),
        Arc::new(r),
        konyok_loader::transform::plan_all(src.as_ref()).unwrap(),
        tuner("none"),
        Some(eager),
    )
    .unwrap();
    let off = ks
        .iter()
        .map(|k| k.id())
        .filter(|id| stubbed_rule(id))
        .collect();
    CubeSide {
        g,
        ld,
        caps,
        ks,
        off,
        used: BTreeSet::new(),
    }
}

/// One call of `toks` (one sequence at the cache's position) through a Cube plan of `side`.
pub fn cube_logits(side: &mut CubeSide, toks: &[u32], cache: &mut dyn SequenceCache) -> Vec<f32> {
    let (device, _) = dev();
    let nt = toks.len();
    let class = CallClass {
        t: match nt {
            1 => TBucket::One,
            2..=8 => TBucket::Few,
            _ => TBucket::Many,
        },
        seqs: SeqBucket::One,
        tapped: false,
        adapters: false,
        chain: false,
        replay: false,
    };
    let p = cube::plan(
        &side.g,
        class,
        Numerics::Exact,
        &side.ks,
        &side.off,
        &side.caps,
        &mut side.ld,
        nt,
        256,
    )
    .unwrap();
    side.used.extend(p.steps.iter().map(|s| s.kernel.id()));
    let cx = konyok_kernel::launch::LaunchCx {
        client: &side.ld.client,
        device: &device,
        caps: &side.caps,
    };
    let arena = cube::Arena::new(&cx, &p.arena.bytes).unwrap();
    let ids = Tensor::<1, Int>::from_data(
        TensorData::new(toks.iter().map(|&t| t as i32).collect::<Vec<_>>(), [nt]),
        &device,
    );
    let ids: CubeTensor = ids.try_into_primitive::<CubeBackend>().unwrap();
    let mut vals: Vec<Option<Val>> = vec![None; side.g.vals.len()];
    vals[0] = Some(Val {
        t: ids,
        form: Form::F32,
    });
    let seqs = [SeqRows {
        slot: 0,
        rows: 0..nt,
        pos0: cache.n_past(),
        shift: 0,
    }];
    let mut caches: Vec<&mut dyn SequenceCache> = vec![cache];
    cube::run(
        &p,
        &mut CubeRun {
            g: &side.g,
            seqs: &seqs,
            caches: &mut caches,
            tap: None,
            vals: &mut vals,
            arena: &arena,
            ld: &side.ld,
        },
    )
    .unwrap();
    caches[0].advance(nt).unwrap();
    let lv = side.g.logits.expect("graph without logits");
    let t = &vals[lv as usize].as_ref().expect("logits not written").t;
    let bytes = t.client.read_one(t.handle.clone()).unwrap();
    let all: &[f32] = bytemuck::cast_slice(&bytes);
    let shape = t.meta.shape();
    let n = shape[shape.num_dims() - 1];
    let rows = shape.num_elements() / n;
    all[(rows - 1) * n..rows * n].to_vec()
}

/// Eager vs Cube plan on the tiny checkpoint of `arch`: a 5-token prefill then 3 decode steps,
/// last-row logits bit-equal at every step.
pub fn check_plan_diff(arch: &'static str, ks: Vec<&'static dyn Kernel>) {
    let path = tiny(arch, false);
    let m = super::load_graph(arch, &path, &single_bricks());
    let lm = m.as_causal_lm().expect("a causal lm");
    let mut side = cube_side(arch, &path, ks);
    let (mut ce, mut cc) = (new_cache(lm), new_cache(lm));
    let p = prompt(8, 200);
    let steps: [&[u32]; 4] = [&p[..5], &p[5..6], &p[6..7], &p[7..8]];
    for (i, toks) in steps.iter().enumerate() {
        let want = eager_logits(lm, toks, &mut ce);
        let got = cube_logits(&mut side, toks, &mut cc);
        assert_eq!(got.len(), want.len(), "{arch} step {i}: logits width");
        let bad = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            bad, 0,
            "{arch} step {i}: {bad} logits differ from the eager path"
        );
    }
}

/// Archs whose islands-only Cube plan equals the eager path on single-brick kernels
/// ([`single_bricks`]) bit for bit on the tiny checkpoint: the islands run those kernels. The
/// multi-node composites (`f_attn_*`, `f_ffn`, `f_norm_lead`, `f_head`) run fused kernels on a GPU,
/// with other sums; they are T2's business (tolerance), not a rule's.
const EAGER_EXACT: &[&str] = &["toyllama", "qwen3"];

/// Load options under which the eager path tiles with single-brick kernels only.
pub fn single_bricks() -> konyok_graph::LoadOptions {
    link();
    let lifts: Vec<&str> = konyok_ir::KernelRegistry::all()
        .into_iter()
        .filter(|kernel| kernel.decl().lifted)
        .map(|kernel| kernel.id())
        .collect();
    konyok_graph::LoadOptions {
        n_ctx: 256,
        kernel_force: [("fusion.disable".to_string(), lifts.join(","))].into(),
        ..Default::default()
    }
}

/// The number of bit-unequal entries (a length mismatch counts as all).
fn bits_differ(a: &[f32], b: &[f32]) -> usize {
    if a.len() != b.len() {
        return a.len().max(b.len());
    }
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// T-R part (2): on the tiny checkpoints of `archs` (portable rules), the Cube plan with rule
/// `stem` (and islands elsewhere) equals the same plan with the rule switched off (islands only)
/// bit for bit: a 5-token prefill then 3 decode steps, last-row logits. The rule must take at
/// least one node. On [`EAGER_EXACT`] archs the plan must also equal the eager path bit for bit.
pub fn check_rule_values(stem: &str, archs: &[&'static str]) {
    let me = rule(stem);
    for &a in archs {
        let path = tiny(a, false);
        let m = super::load_graph(a, &path, &single_bricks());
        let lm = m.as_causal_lm().expect("a causal lm");
        let mut ks = vec![me];
        ks.extend(konyok_exec::cube::island::islands());
        let mut with = cube_side(a, &path, ks.clone());
        with.off.remove(me.id());
        let mut without = cube_side(a, &path, ks);
        without.off.insert(me.id());
        let eager = EAGER_EXACT.contains(&a);
        let (mut cw, mut co, mut ce) = (new_cache(lm), new_cache(lm), new_cache(lm));
        let p = prompt(8, 200);
        let steps: [&[u32]; 4] = [&p[..5], &p[5..6], &p[6..7], &p[7..8]];
        for (i, toks) in steps.iter().enumerate() {
            let got = cube_logits(&mut with, toks, &mut cw);
            let want = cube_logits(&mut without, toks, &mut co);
            let bad = bits_differ(&got, &want);
            assert_eq!(
                bad, 0,
                "{stem} on {a} step {i}: {bad} logits differ from the plan without the rule"
            );
            if eager {
                let want = eager_logits(lm, toks, &mut ce);
                let bad = bits_differ(&got, &want);
                assert_eq!(
                    bad, 0,
                    "{stem} on {a} step {i}: {bad} logits differ from the eager path"
                );
            }
        }
        assert!(
            with.used.contains(me.id()),
            "{stem}: takes no node on {a} (the row lists an arch the rule does not match)"
        );
        assert!(
            !without.used.contains(me.id()),
            "{stem}: still in the plan with the rule switched off"
        );
    }
}

fn files(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.retain(|p| p.is_file() && p.extension().is_some_and(|x| x == ext));
    v.sort();
    v
}

fn dirs(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.retain(|p| p.is_dir());
    v.sort();
    v
}

fn stem(p: &Path) -> String {
    p.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string()
}
