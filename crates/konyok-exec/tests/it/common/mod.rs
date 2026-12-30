// SPDX-License-Identifier: Apache-2.0

//! Test helpers of konyok-exec: a device, a small graph run node by node through the single-brick
//! kernels against `Brick::eval` ([`Case`]), the tiny checkpoints of the four models, and a
//! forward driver for `CausalLm`s.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub mod lift;
konyok_backend::with_cube! {
    /// konyok M4: the Cube plan harness.
    pub mod region;
}

use burn::tensor::Device;
use konyok_backend::BackendCaps;
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_core::GgmlType;
use konyok_exec::Dyn;
use konyok_exec::eager::cx::{Eager, Loader};
use konyok_exec::eager::lightops::LightOps;
use konyok_graph::{
    CausalLm, ForwardBatch, ForwardCtx, LayerCacheKind, LinearFactory, LoadOptions, LoadRequest,
    Model, ModelArch, SeqChunk, SequenceCache,
};
use konyok_ir::kernel::{LoadCx, RunCx};
use konyok_ir::ty::{
    Attrs, Dim, Graph, HostState, HostVal, HostW, Node, SeqRows, VKind, VTy, Value,
};
use konyok_ir::{Brick, BrickRegistry, Kernel, KernelRegistry, MNode, Match, Pat};
use konyok_loader::gguf::{GgufFile, GgufValue, GgufWriter};
use konyok_loader::source::WeightSource;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::{AttrVal, BoundWeight, StateDecl, StateTy, TensorTy, Val};
use konyok_mdf::schema::Family;
use konyok_ops::{KernelCtx, NumericsProfile};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub fn link() {
    konyok_core::link_plugins!(konyok_exec, konyok_format_prism, konyok_format_kquant);
    #[cfg(feature = "cuda")]
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    konyok_exec::link_bricks();
}

/// Group `exec.test` (6Kx): the test suites' device. Env only (E3); defined here, its only reader.
#[derive(Debug, Clone, PartialEq, konyok_config::Knobs)]
#[knobs(section = "exec.test")]
pub struct ExecTest {
    /// Device of the konyok-exec tests (`flex` by default; `cpu` (with `--features konyok-backend/cube-cpu`),
    /// `metal:0`, `cuda:0`).
    #[knob(
        default = "flex",
        env_only,
        legacy = "KONYOK_EXEC_DEVICE",
        rule = "parse"
    )]
    pub device: String,
}

/// `KONYOK_EXEC_DEVICE` (`flex` by default; `cpu` (with `--features konyok-backend/cube-cpu`), `metal:0`,
/// `cuda:0` with `--features cuda` in gate jobs).
pub fn device_name() -> String {
    CHOSEN
        .with_borrow(Clone::clone)
        .unwrap_or_else(|| konyok_config::section::<ExecTest>().device.clone())
}

thread_local! {
    /// The device [`region::on_cube`] chose for the running test.
    static CHOSEN: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

pub fn dev() -> (Device, BackendCaps) {
    link();
    konyok_backend::open_with_caps(&device_name().parse().unwrap()).unwrap()
}

/// Says on the real stderr, past the test harness's capture, that the running test checked nothing:
/// a passing test's own output is hidden, and "ok" alone reads as "checked".
pub fn skipped(why: &str) {
    use std::io::Write;
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("test");
    let _ = writeln!(std::io::stderr(), "SKIPPED {test}: {why}, nothing checked");
}

/// The CubeCL device of the plan: `KONYOK_EXEC_DEVICE` when it is one, else cube-cpu when it is
/// compiled in (so a run that sets no device still checks the rule); without either, `None` and a
/// [`skipped`] line.
pub fn cube_device() -> Option<String> {
    let (_, caps) = dev();
    if caps.cubecl_kernels {
        return Some(device_name());
    }
    let cpu = konyok_backend::BackendRegistry::get("cpu").map(|_| "cpu".to_string());
    if cpu.is_none() {
        skipped("no CubeCL device");
    }
    cpu
}

/// [`cube_device`] of a launcher test, which any CubeCL device can run: `metal:0` where only Metal is
/// compiled in.
pub fn launcher_device() -> Option<String> {
    let compiled = |name| konyok_backend::BackendRegistry::get(name).is_some();
    if device_name() == "flex" && !compiled("cpu") && compiled("metal") {
        return Some("metal:0".to_string());
    }
    cube_device()
}

/// The device `name` and the held `lock` of a test file, in the one order that cannot deadlock. A
/// test thread that opens a GPU holds the gate of `konyok_backend::gate` until it ends; with the
/// lock taken first, the gate's holder waits for the lock at its next run while the lock's holder
/// waits for the gate.
pub fn open_locked<'lock>(
    name: &str,
    lock: &'lock Mutex<()>,
) -> ((Device, BackendCaps), MutexGuard<'lock, ()>) {
    link();
    let opened = konyok_backend::open_with_caps(&name.parse().unwrap()).unwrap();
    (opened, lock.lock().unwrap_or_else(PoisonError::into_inner))
}

pub fn seeded(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    konyok_testkit::tiny::Rng::new(seed).vec(n, scale)
}

pub fn act(shape: &[usize], seed: u64) -> HostVal {
    HostVal::F32 {
        shape: shape.to_vec(),
        data: seeded(shape.iter().product(), seed, 1.0),
    }
}

pub fn ids(v: &[u32]) -> HostVal {
    HostVal::U32 {
        shape: vec![v.len()],
        data: v.to_vec(),
    }
}

pub fn a(pairs: &[(&str, AttrVal)]) -> Vec<(String, AttrVal)> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

pub fn i(v: i64) -> AttrVal {
    AttrVal::Val(Val::Int(v))
}

pub fn f(v: f64) -> AttrVal {
    AttrVal::Val(Val::Float(v))
}

pub fn w(s: &str) -> AttrVal {
    AttrVal::Lit(s.to_string())
}

pub fn ints(v: &[i64]) -> AttrVal {
    AttrVal::Val(Val::List(v.iter().map(|x| Val::Int(*x)).collect()))
}

/// One node of a [`Case`]: inputs and outputs are value ids (`0` = tokens, `1..=ins.len()` the
/// case inputs, then each node's outputs in order).
pub struct N {
    pub op: &'static str,
    pub attrs: Vec<(String, AttrVal)>,
    pub ins: Vec<u32>,
    /// Weights: slot, row-major shape, F32 values.
    pub w: Vec<(&'static str, Vec<u64>, Vec<f32>)>,
    /// Index into [`Case::states`].
    pub state: Option<u32>,
    /// Per weight slot, its `via` (V12-03): the file tensor is the slot's shape in `w`, the
    /// brick sees the adapted one (e.g. the rows of a `split`).
    pub via: Vec<(&'static str, Vec<konyok_mdf::schema::Adapter>)>,
}

pub fn n(op: &'static str, attrs: Vec<(String, AttrVal)>, ins: &[u32]) -> N {
    N {
        op,
        attrs,
        ins: ins.to_vec(),
        w: vec![],
        state: None,
        via: vec![],
    }
}

pub struct Case {
    pub ins: Vec<HostVal>,
    pub nodes: Vec<N>,
    /// All of layer 0.
    pub states: Vec<StateTy>,
    pub seqs: Vec<SeqRows>,
    pub profile: NumericsProfile,
    /// Per case input: its type when the default (`a[T,..]` for F32, `ids[T]` for U32) is not
    /// it, e.g. `pix[T,T,3]` or `ids[T,4]` (V12-04).
    pub tys: Vec<Option<VTy>>,
    /// The type a kv state is stored in.
    pub kv_dtype: konyok_core::DType,
}

impl Case {
    pub fn new(ins: Vec<HostVal>, nodes: Vec<N>) -> Case {
        let t = match &ins[0] {
            HostVal::F32 { shape, .. } | HostVal::U32 { shape, .. } => shape[0],
            HostVal::Sel { k, ids, .. } => ids.len() / k,
        };
        let tys = vec![None; ins.len()];
        Case {
            ins,
            nodes,
            tys,
            states: vec![],
            seqs: vec![SeqRows {
                rows: 0..t,
                pos0: 0,
                slot: 0,
                shift: 0,
            }],
            profile: NumericsProfile::F32,
            kv_dtype: konyok_core::DType::F32,
        }
    }
}

fn vty(v: &HostVal) -> VTy {
    match v {
        HostVal::F32 { shape, .. } => {
            let mut d = vec![Dim::T];
            d.extend(shape[1..].iter().map(|&x| Dim::C(x as u32)));
            VTy::new(VKind::Act, &d)
        }
        HostVal::U32 { .. } => VTy::new(VKind::Ids, &[Dim::T]),
        HostVal::Sel { k, .. } => VTy::new(VKind::Sel, &[Dim::T, Dim::C(*k as u32)]),
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The executor's form of host value `host` of type `ty`: a selection (`idx`) goes to the device.
pub fn to_device(host: &HostVal, ty: &VTy, device: &Device) -> Dyn {
    match host {
        HostVal::U32 { shape, data } if ty.kind == VKind::Idx => {
            Dyn::idx_from_host(data, shape[1], device).unwrap()
        }
        _ => Dyn::from_host(host, device).unwrap(),
    }
}

/// The single-brick eager kernels of `op` with `inputs` inputs; the plan kernels (`src/mk`, backend
/// Metal) share their bricks and are left out.
fn singles(op: &str, inputs: usize) -> impl Iterator<Item = &'static dyn Kernel> {
    link();
    KernelRegistry::all().into_iter().filter(move |k| {
        let d = k.decl();
        !d.lifted
            && d.backend != konyok_ir::kernel::Backend::Metal
            && d.rank == 0
            && matches!(d.pat, Pat::Op { brick, args, .. } if *brick == op && args.len() == inputs)
    })
}

/// The first single-brick kernel of `op` with `inputs` inputs, whatever its guard says.
pub fn single(op: &str, inputs: usize) -> &'static dyn Kernel {
    singles(op, inputs)
        .next()
        .unwrap_or_else(|| panic!("no single-brick kernel for {op}/{inputs}"))
}

/// The single-brick kernel that runs node `index`: the first one whose guard takes it.
pub fn accepting(graph: &Graph, index: usize) -> &'static dyn Kernel {
    let node = &graph.nodes[index];
    let select = konyok_ir::SelectCx {
        g: graph,
        class: konyok_ir::CallClass {
            t: konyok_ir::TBucket::Few,
            seqs: konyok_ir::SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        },
        numerics: konyok_ir::kernel::Numerics::Exact,
        backend: konyok_ir::kernel::Backend::Burn,
        caps: None,
    };
    let found = single_match(graph, index);
    singles(node.op, node.ins.len())
        .find(|kernel| kernel.guard(&found, &select))
        .unwrap_or_else(|| panic!("no kernel takes {} ({})", node.name, node.op))
}

fn brick(op: &str) -> &'static dyn Brick {
    link();
    BrickRegistry::require(op).unwrap()
}

/// A [`Case`] built on [`dev`]: the graph, its weights file behind a [`Loader`], an [`Eager`]
/// with the case inputs, the caches (one per slot) and the host values and states.
pub struct Built {
    pub g: Graph,
    pub ld: Loader,
    pub e: Eager,
    /// What `caches` hold.
    pub layout: konyok_graph::CacheLayout,
    pub caches: Vec<ContiguousSequenceCache>,
    pub host: Vec<Option<HostVal>>,
    pub hstates: Vec<HostState>,
}

pub fn build(c: &Case) -> Built {
    build_on(c, dev())
}

/// [`build`] on a device of the caller's choice.
pub fn build_on(c: &Case, (device, caps): (Device, BackendCaps)) -> Built {
    let mut tys: Vec<VTy> = vec![VTy::new(VKind::Ids, &[Dim::T])];
    tys.extend(
        c.ins
            .iter()
            .enumerate()
            .map(|(j, v)| c.tys.get(j).cloned().flatten().unwrap_or_else(|| vty(v))),
    );
    let mut src: Vec<Option<u32>> = vec![None; tys.len()];
    let mut nodes = Vec::new();
    let mut bound = Vec::new();
    let mut gguf = GgufWriter::new();
    gguf.kv("general.architecture", GgufValue::Str("test".into()));
    for (j, nd) in c.nodes.iter().enumerate() {
        let attrs = Attrs(nd.attrs.clone());
        let ins: Vec<VTy> = nd.ins.iter().map(|&v| tys[v as usize].clone()).collect();
        let sig = brick(nd.op).infer(&attrs, &ins).unwrap();
        let outs: Vec<u32> = (0..sig.outs.len())
            .map(|o| (tys.len() + o) as u32)
            .collect();
        tys.extend(sig.outs.iter().cloned());
        src.extend(outs.iter().map(|_| Some(j as u32)));
        let mut wv = vec![None; sig.weights.len()];
        for (slot, shape, data) in &nd.w {
            let k = sig.weights.iter().position(|x| x.slot == *slot).unwrap();
            let name = format!("n{j}.{slot}");
            let us: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
            gguf.tensor(&name, &us, GgmlType::F32, f32_bytes(data));
            wv[k] = Some(bound.len() as u32);
            bound.push(BoundWeight {
                node: j,
                slot: slot.to_string(),
                site: name.clone(),
                layer: Some(0),
                src: "main".into(),
                declared: name.clone(),
                file: Some(name),
                ty: Some(TensorTy {
                    shape: shape.clone(),
                    ggml: GgmlType::F32,
                }),
                optional: false,
                fallback: None,
                via: nd
                    .via
                    .iter()
                    .find(|v| v.0 == *slot)
                    .map(|v| v.1.clone())
                    .unwrap_or_default(),
            });
        }
        nodes.push(Node {
            op: brick(nd.op).id(),
            name: format!("n{j}"),
            layer: Some(0),
            ins: nd.ins.clone(),
            outs,
            attrs,
            sig,
            w: wv,
            state_id: nd.state.map(|s| format!("0.s{s}")),
            state: nd.state,
        });
    }
    let states: Vec<StateDecl> = c
        .states
        .iter()
        .enumerate()
        .map(|(k, ty)| StateDecl {
            id: format!("0.s{k}"),
            layer: Some(0),
            ty: ty.clone(),
        })
        .collect();
    let g = Graph {
        state_slots: konyok_ir::build::state_slots(&nodes, &states),
        nodes,
        vals: tys
            .iter()
            .zip(&src)
            .map(|(ty, s)| Value {
                ty: ty.clone(),
                src: *s,
            })
            .collect(),
        states: states.clone(),
        logits: None,
        taps: None,
    };
    let bytes = gguf.to_bytes().unwrap();
    let file = GgufFile::from_bytes(
        Path::new("case.gguf"),
        konyok_core::SharedBytes::from_vec(bytes),
    )
    .unwrap();
    let r = Resolved {
        id: "case".into(),
        family: Family::CausalLm,
        rev: 0,
        hparams: Default::default(),
        kinds: vec![],
        nodes: vec![],
        weights: bound,
        states,
        applied: vec![],
        sha256: String::new(),
        spec: Default::default(),
        preprocess: None,
        taps: None,
    };
    let kctx = KernelCtx {
        caps,
        numerics: c.profile,
    };
    let ld = Loader {
        source: Arc::new(file),
        r: Arc::new(r),
        factory: LinearFactory::new(kctx, &device),
        transforms: BTreeMap::new(),
        kernel_force: BTreeMap::new(),
        device: device.clone(),
        kctx,
        ops: LightOps::new(c.profile),
        bytes: 0,
        linears: BTreeMap::new(),
        banks: BTreeMap::new(),
        dense: BTreeMap::new(),
    };
    let mut layout = konyok_ir::build::cache_layout(&g, c.kv_dtype).unwrap();
    for kind in &mut layout.layers {
        if let LayerCacheKind::Kv { dtype, .. } = kind {
            *dtype = c.kv_dtype;
        }
    }
    let n_slots = c.seqs.iter().map(|s| s.slot + 1).max().unwrap_or(1);
    let caches: Vec<ContiguousSequenceCache> = (0..n_slots)
        .map(|_| ContiguousSequenceCache::new(&layout, 256))
        .collect();
    let rows = c.seqs.iter().map(|s| s.rows.end).max().unwrap_or(0);
    let mut e = Eager::new(LightOps::new(c.profile), kctx, device.clone(), g.vals.len());
    e.vals[0] = Some(Dyn::Ids(vec![0; rows]));
    e.out_rows = c.seqs.iter().map(|s| s.rows.end - 1).collect();
    e.kv_cells = 256;
    for (j, v) in c.ins.iter().enumerate() {
        e.vals[j + 1] = Some(to_device(v, &g.vals[j + 1].ty, &device));
    }
    let mut host: Vec<Option<HostVal>> = vec![None; g.vals.len()];
    host[0] = Some(ids(&vec![0; rows]));
    for (j, v) in c.ins.iter().enumerate() {
        host[j + 1] = Some(v.clone());
    }
    let hstates: Vec<HostState> = c
        .states
        .iter()
        .map(|ty| HostState {
            per_seq: vec![
                match ty {
                    StateTy::Recurrent { window, cells } => vec![0.0; (window + cells) as usize],
                    _ => Vec::new(),
                };
                n_slots
            ],
        })
        .collect();
    Built {
        g,
        ld,
        e,
        layout,
        caches,
        host,
        hstates,
    }
}

/// `prepare` and `run` of kernel `k` on match `m` (must finish).
pub fn run_kernel(b: &mut Built, c: &Case, k: &dyn Kernel, m: &Match) {
    let mut caches = std::mem::take(&mut b.caches);
    run_kernel_on(b, c, k, m, &mut caches);
    b.caches = caches;
}

/// [`run_kernel`] over sequence caches of the caller's choice, one per slot.
pub fn run_kernel_on<C: SequenceCache>(
    b: &mut Built,
    c: &Case,
    k: &dyn Kernel,
    m: &Match,
    caches: &mut [C],
) {
    let prep = k
        .prepare(
            m,
            &mut LoadCx {
                g: &b.g,
                x: &mut b.ld,
            },
        )
        .unwrap_or_else(|er| panic!("{} prepare: {er}", k.id()));
    let mut refs: Vec<&mut dyn SequenceCache> = caches
        .iter_mut()
        .map(|c| c as &mut dyn SequenceCache)
        .collect();
    let ran = k
        .run(
            m,
            &prep,
            &mut RunCx {
                g: &b.g,
                seqs: &c.seqs,
                caches: &mut refs,
                tap: None,
                x: &mut b.e,
            },
        )
        .unwrap_or_else(|er| panic!("{} run: {er}", k.id()));
    assert_eq!(ran, konyok_ir::kernel::Ran::Done, "{}", k.id());
}

/// `Brick::eval` of node `j` on the host values (stored); its outputs.
pub fn host_eval(b: &mut Built, c: &Case, j: usize) -> Vec<HostVal> {
    let nd = &b.g.nodes[j];
    let raws: Vec<_> =
        nd.w.iter()
            .map(|x| x.map(|wi| b.ld.raw(&b.ld.r.weights[wi as usize]).unwrap()))
            .collect();
    let hw: Vec<Option<HostW<'_>>> = raws
        .iter()
        .zip(&nd.sig.weights)
        .map(|(r, s)| {
            r.as_ref().map(|r| HostW {
                shape: &s.shape,
                ggml: GgmlType::F32,
                bytes: r.bytes.as_ref(),
            })
        })
        .collect();
    let hin: Vec<HostVal> = nd
        .ins
        .iter()
        .map(|&v| b.host[v as usize].clone().unwrap())
        .collect();
    let st = nd.state.map(|s| &mut b.hstates[s as usize]);
    let outs = brick(nd.op)
        .eval(&nd.attrs, &hin, &hw, st, &c.seqs)
        .unwrap_or_else(|er| panic!("{} eval: {er}", nd.op));
    for (o, v) in nd.outs.iter().zip(&outs) {
        b.host[*o as usize] = Some(v.clone());
    }
    outs
}

/// The single-brick match of node `j`.
pub fn single_match(g: &Graph, j: usize) -> Match {
    let nd = &g.nodes[j];
    Match {
        root: j as u32,
        nodes: vec![MNode {
            bind: nd.op,
            id: j as u32,
            export: false,
        }],
        vals: nd
            .ins
            .iter()
            .enumerate()
            .map(|(x, &v)| (["in0", "in1", "in2", "in3"][x], v))
            .collect(),
    }
}

/// Run `c` through the kernels on [`dev`] and through `Brick::eval` on the host; every output of
/// every node must agree within `tol` (absolute, scaled by `max(1, |reference|)`).
pub fn check(c: &Case, tol: f32) {
    let mut b = build(c);
    for j in 0..b.g.nodes.len() {
        let k = accepting(&b.g, j);
        let m = single_match(&b.g, j);
        run_kernel(&mut b, c, k, &m);
        let outs = host_eval(&mut b, c, j);
        for (o, want) in b.g.nodes[j].outs.iter().zip(&outs) {
            let got = b.e.vals[*o as usize].as_ref().unwrap().to_host().unwrap();
            same(&format!("n{j} {}", b.g.nodes[j].op), &got, want, tol);
        }
    }
}

/// `got` equals `want` within `tol` (shapes may differ in how trailing dims are grouped).
pub fn same(what: &str, got: &HostVal, want: &HostVal, tol: f32) {
    match (got, want) {
        (HostVal::F32 { data: g, shape: gs }, HostVal::F32 { data: w, shape: ws }) => {
            assert_eq!(
                gs.iter().product::<usize>(),
                ws.iter().product::<usize>(),
                "{what}: shapes {gs:?} vs {ws:?}"
            );
            assert_eq!(gs.first(), ws.first(), "{what}: rows {gs:?} vs {ws:?}");
            for (k, (x, y)) in g.iter().zip(w).enumerate() {
                assert!(
                    (x - y).abs() <= tol * y.abs().max(1.0),
                    "{what}: [{k}] {x} vs {y} (tol {tol})"
                );
            }
        }
        (
            HostVal::Sel {
                k: gk,
                ids: gi,
                w: gw,
            },
            HostVal::Sel {
                k: wk,
                ids: wi,
                w: ww,
            },
        ) => {
            assert_eq!((gk, gi), (wk, wi), "{what}: picks");
            for (x, y) in gw.iter().zip(ww) {
                assert!((x - y).abs() <= tol, "{what}: weights {gw:?} vs {ww:?}");
            }
        }
        (HostVal::U32 { data: g, shape: gs }, HostVal::U32 { data: w, shape: ws }) => {
            assert_eq!(
                gs.iter().product::<usize>(),
                ws.iter().product::<usize>(),
                "{what}: shapes {gs:?} vs {ws:?}"
            );
            assert_eq!(g, w, "{what}");
        }
        (g, w) => assert_eq!(g, w, "{what}"),
    }
}

/// The metadata of konyok-testkit's tiny byte-level vocabulary (277 ids).
fn tiny_vocab() -> Vec<(String, konyok_loader::MetaValue)> {
    use konyok_loader::MetaValue as M;
    let (tokens, types) = konyok_testkit::tiny::qwen35::vocab();
    let strings = |list: Vec<String>| M::Array(list.into_iter().map(M::Str).collect());
    let merges = konyok_testkit::tiny::qwen35::MERGES
        .iter()
        .map(|(left, right)| format!("{left} {right}"));
    vec![
        ("tokenizer.ggml.model".to_string(), M::Str("gpt2".into())),
        ("tokenizer.ggml.pre".to_string(), M::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".to_string(), strings(tokens)),
        (
            "tokenizer.ggml.token_type".to_string(),
            M::Array(
                types
                    .into_iter()
                    .map(|kind| M::Int(i64::from(kind)))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            strings(merges.collect()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), M::UInt(0)),
    ]
}

/// A tiny checkpoint of the MDF text `yaml` on `dims` with the tiny vocabulary (so a `GraphModel`
/// can load it), in a file of its own: its source, resolved.
pub fn tiny_of_yaml(
    yaml: &str,
    mut dims: Vec<(String, konyok_loader::MetaValue)>,
    name: &str,
) -> (Arc<dyn WeightSource>, Resolved) {
    dims.extend(tiny_vocab());
    let dims: Vec<(&str, konyok_loader::MetaValue)> = dims
        .iter()
        .map(|(key, value)| (key.as_str(), value.clone()))
        .collect();
    let bytes = konyok_mdf::tiny::tiny_gguf(yaml, &dims, &|_| GgmlType::F32, 5).unwrap();
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = konyok_testkit::tiny::temp_root().join(format!(
        "konyok-tiny-yaml-{}-{}",
        std::process::id(),
        CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.gguf"));
    std::fs::write(&path, bytes).unwrap();
    let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
    let resolved = resolved_yaml(yaml, src.as_ref(), src.as_ref());
    (src, resolved)
}

/// The MDF text `yaml` resolved against the header of `src`; for a part, `host` is the file of the
/// model it belongs to.
pub fn resolved_yaml(yaml: &str, src: &dyn WeightSource, host: &dyn WeightSource) -> Resolved {
    let limits = konyok_mdf::Limits::DEFAULT;
    let doc = konyok_mdf::yaml::parse(yaml, &limits).unwrap();
    let mut sources = konyok_mdf::resolved::Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(src).unwrap(),
    );
    let host = konyok_mdf::resolved::SourceIx {
        meta: host.metadata().clone(),
        ti: konyok_mdf::tensors::index(host).unwrap(),
    };
    sources.0.insert("host".into(), host);
    konyok_mdf::resolve::resolve(doc, &sources, &[], &limits).unwrap()
}

/// The typed graph of `resolved`, its weights and states linked.
pub fn typed(resolved: &Resolved) -> Graph {
    let mut graph = konyok_ir::build::types(resolved).unwrap();
    konyok_ir::build::weights(&mut graph, resolved).unwrap();
    konyok_ir::build::states(&mut graph).unwrap();
    graph
}

/// The `GraphModel` of a resolved checkpoint on [`dev`]; without `lifts` on single-brick kernels.
pub fn graph_model(
    src: &Arc<dyn WeightSource>,
    resolved: &Resolved,
    lifts: bool,
    mut options: LoadOptions,
) -> konyok_core::Result<konyok_exec::model::GraphModel> {
    let (device, caps) = dev();
    if !lifts {
        let all: Vec<&str> = KernelRegistry::all()
            .into_iter()
            .filter(|kernel| kernel.decl().lifted)
            .map(|kernel| kernel.id())
            .collect();
        options.kernel_force = [("fusion.disable".to_string(), all.join(","))].into();
    }
    let request = LoadRequest {
        path: Path::new("graph-model.gguf"),
        source: src.clone(),
        resolved: konyok_mdf::compat::to_resolved_arch(resolved).unwrap(),
        transforms: konyok_loader::transform::plan_all(src.as_ref()).unwrap(),
        device,
        caps,
        options: &options,
    };
    konyok_exec::model::GraphModel::load(request, resolved.clone())
}

/// The tiny checkpoint of `arch` (`toyllama`, `qwen3`, `qwen35`, `qwen35moe`, `gemma4`, `dory`) generated from its
/// MDF (D4, `konyok_mdf::tiny`) with konyok-testkit's tiny byte-level vocabulary (277 ids); weights F32,
/// or with `q8` every matmul weight Q8_0. Written once per (arch, q8).
pub fn tiny(arch: &str, q8: bool) -> PathBuf {
    tiny_with(arch, q8, "", &[])
}

/// [`tiny`] with some `u32` dims replaced (`over`: dim key, value), in a file of its own (`tag`).
pub fn tiny_with(arch: &str, q8: bool, tag: &str, over: &[(&str, u64)]) -> PathBuf {
    use konyok_loader::MetaValue as M;
    link();
    let dir = konyok_testkit::tiny::scratch_dir(&format!("konyok-exec-{arch}"));
    let path = dir.join(format!("{arch}{tag}{}.gguf", if q8 { "-q8" } else { "" }));
    if !path.exists() {
        std::hint::black_box(konyok_models::__konyok_plugin_anchor());
        let yaml = konyok_mdf::MdfRegistry::require(arch).unwrap().def().yaml;
        let mut dims = konyok_mdf::tiny::tiny_dims(arch).unwrap();
        for (k, v) in over {
            let slot = dims.iter_mut().find(|(key, _)| key == k).unwrap();
            slot.1 = M::UInt(*v);
        }
        dims.extend(tiny_vocab());
        let dims: Vec<(&str, konyok_loader::MetaValue)> =
            dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let fmt = |b: &BoundWeight| {
            if q8 && matches!(b.slot.as_str(), "w" | "table" | "bank") {
                GgmlType::Q8_0
            } else {
                GgmlType::F32
            }
        };
        let bytes = konyok_mdf::tiny::tiny_gguf(yaml, &dims, &fmt, 7).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    path
}

/// The load options of the tiny-model tests (`n_ctx` 256).
pub fn tiny_opts(numerics: NumericsProfile) -> LoadOptions {
    LoadOptions {
        n_ctx: 256,
        numerics,
        ..LoadOptions::default()
    }
}

/// Runs `use_request` on the load request of the checkpoint at `path`.
fn with_request<Loaded>(
    arch: &str,
    path: &Path,
    options: &LoadOptions,
    use_request: impl FnOnce(LoadRequest<'_>) -> konyok_core::Result<Loaded>,
) -> Loaded {
    let (device, caps) = dev();
    let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(path).unwrap());
    let request = LoadRequest {
        path,
        source: source.clone(),
        resolved: konyok_graph::resolve_builtin_mdf(arch, source.as_ref()).unwrap(),
        transforms: konyok_loader::transform::plan_all(source.as_ref()).unwrap(),
        device,
        caps,
        options,
    };
    use_request(request).unwrap()
}

/// The graph model of a checkpoint (`GraphArch` of compiled-in MDF `arch`).
pub fn load_graph(arch: &'static str, path: &Path, opts: &LoadOptions) -> Box<dyn Model> {
    let graph_arch = konyok_exec::arch::GraphArch { id: arch };
    with_request(arch, path, opts, |request| graph_arch.load(request))
}

/// [`load_graph`] before it is boxed as a [`Model`]: the same load, with the graph in reach.
pub fn open_graph(
    arch: &'static str,
    path: &Path,
    options: &LoadOptions,
) -> konyok_exec::model::GraphModel {
    let graph_arch = konyok_exec::arch::GraphArch { id: arch };
    with_request(arch, path, options, |request| {
        graph_arch.load_graph(request)
    })
}

/// The resolved MDF of a checkpoint and its source.
pub fn resolved(arch: &str, path: &Path) -> (Arc<dyn WeightSource>, Resolved) {
    link();
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(path).unwrap());
    let yaml = konyok_mdf::MdfRegistry::require(arch).unwrap().def().yaml;
    let r = resolved_yaml(yaml, src.as_ref(), src.as_ref());
    (src, r)
}

/// A [`Loader`] over `r` on [`dev`].
pub fn loader(src: Arc<dyn WeightSource>, r: Resolved, numerics: NumericsProfile) -> Loader {
    loader_on(src, r, numerics, dev())
}

/// [`loader`] on a device of the caller's choice.
pub fn loader_on(
    src: Arc<dyn WeightSource>,
    r: Resolved,
    numerics: NumericsProfile,
    (device, caps): (Device, BackendCaps),
) -> Loader {
    let kctx = KernelCtx { caps, numerics };
    Loader {
        source: src.clone(),
        r: Arc::new(r),
        factory: LinearFactory::new(kctx, &device),
        transforms: konyok_loader::transform::plan_all(src.as_ref()).unwrap(),
        kernel_force: BTreeMap::new(),
        device,
        kctx,
        ops: LightOps::new(numerics),
        bytes: 0,
        linears: BTreeMap::new(),
        banks: BTreeMap::new(),
        dense: BTreeMap::new(),
    }
}

/// Records every tap: (name, layer, values).
#[derive(Debug, Default)]
pub struct Rec(pub Vec<(String, Option<usize>, Vec<f32>)>);

impl konyok_graph::ActivationTap for Rec {
    fn tap(
        &mut self,
        name: &str,
        layer: Option<usize>,
        t: &burn::tensor::Tensor<2>,
    ) -> konyok_core::Result<()> {
        self.0.push((
            name.to_string(),
            layer,
            konyok_ops::tensor::to_host(t.clone())?,
        ));
        Ok(())
    }
}

pub fn new_cache(lm: &dyn CausalLm) -> ContiguousSequenceCache {
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    ContiguousSequenceCache::new(&lm.cache_layout(s).unwrap(), 256)
}

/// One forward of `chunks` (tokens, all_logits) over `caches`: logits per sequence on the host.
pub fn forward<C: SequenceCache>(
    lm: &dyn CausalLm,
    chunks: &[(&[u32], bool)],
    caches: &mut [&mut C],
) -> Vec<Vec<f32>> {
    let batch = ForwardBatch {
        seqs: chunks
            .iter()
            .zip(caches.iter())
            .map(|((t, all), c)| SeqChunk {
                tokens: t.to_vec(),
                pos0: c.n_past(),
                all_logits: *all,
                adapter: None,
                media: Vec::new(),
            })
            .collect(),
    };
    let mut refs: Vec<&mut dyn SequenceCache> = caches
        .iter_mut()
        .map(|c| &mut **c as &mut dyn SequenceCache)
        .collect();
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    let out = lm
        .forward(
            &batch,
            &mut refs,
            &mut ForwardCtx {
                schedule: s,
                tap: None,
            },
        )
        .unwrap();
    out.logits
        .into_iter()
        .map(|t| konyok_ops::tensor::to_host(t).unwrap())
        .collect()
}

/// A prompt of `n` token ids below `vocab`.
pub fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|j| ((j * 37 + 11) % vocab) as u32).collect()
}

/// FNV-1a 64 over `words` (with the length), as 16 hex digits.
pub fn digest(words: &[u32]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for w in std::iter::once(words.len() as u32).chain(words.iter().copied()) {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}

/// The bits of a list of f32 rows, row lengths included.
pub fn rows_bits(rows: &[Vec<f32>]) -> Vec<u32> {
    let mut v = Vec::new();
    for r in rows {
        v.push(r.len() as u32);
        v.extend(r.iter().map(|x| x.to_bits()));
    }
    v
}

/// One piece of a golden, in the order the digest reads it. The kind says which limit of
/// `tests/data/golden_limits.toml` holds away from macOS.
pub enum Part {
    /// Text, shapes and counts.
    Exact(Vec<u32>),
    /// Rows of logits, `usize` values each.
    Logits(Vec<f32>, usize),
    /// Rows of inner values, `usize` values each.
    Inner(Vec<f32>, usize),
    /// Values of a training run.
    Train(Vec<f32>),
    /// Losses and gradient norms of a training run.
    Losses(Vec<f64>),
}

impl Part {
    fn words(&self) -> Vec<u32> {
        match self {
            Self::Exact(w) => w.clone(),
            Self::Logits(v, _) | Self::Inner(v, _) | Self::Train(v) => {
                v.iter().map(|x| x.to_bits()).collect()
            }
            Self::Losses(v) => v
                .iter()
                .flat_map(|x| [x.to_bits() as u32, (x.to_bits() >> 32) as u32])
                .collect(),
        }
    }

    /// Whether the values are within the limits of `want`, the words recorded on macOS.
    fn check(&self, want: &[u32], case: &str, limits: &toml::Value) -> Result<(), String> {
        let limit = |section: &str, key: &str| {
            limits
                .get(section)
                .and_then(|t| t.get(key))
                .and_then(toml::Value::as_float)
                .ok_or_else(|| format!("golden_limits.toml has no {section}.{key:?}"))
        };
        let old: Vec<f32> = want.iter().map(|w| f32::from_bits(*w)).collect();
        match self {
            Self::Exact(w) if w == want => Ok(()),
            Self::Exact(_) => Err("text, a shape or a count differs".into()),
            Self::Logits(v, row) => {
                let max = limit("logits", "max_abs")?;
                for (n, (new, old)) in v.chunks(*row).zip(old.chunks(*row)).enumerate() {
                    within(new, old, max).map_err(|e| format!("logits, row {n}: {e}"))?;
                    if top(new) != top(old) {
                        return Err(format!("logits, row {n}: another top token"));
                    }
                }
                Ok(())
            }
            Self::Inner(v, row) => {
                let share = limit("taps", "max_of_row_peak")?;
                for (n, (new, old)) in v.chunks(*row).zip(old.chunks(*row)).enumerate() {
                    let peak = old.iter().fold(0f64, |m, x| m.max(f64::from(x.abs())));
                    within(new, old, share * peak).map_err(|e| format!("tap, row {n}: {e}"))?;
                }
                Ok(())
            }
            Self::Train(v) => within(v, &old, limit("train", case)?),
            Self::Losses(v) => {
                let old: Vec<f64> = want
                    .chunks(2)
                    .map(|w| f64::from_bits(u64::from(w[0]) | (u64::from(w[1]) << 32)))
                    .collect();
                match limit("train_loss_relative", case) {
                    Ok(share) => v
                        .iter()
                        .zip(&old)
                        .try_for_each(|(new, old)| within(&[*new], &[*old], share * old.abs()))
                        .map_err(|e| format!("loss: {e}")),
                    Err(_) => within(v, &old, limit("train", case)?),
                }
            }
        }
    }
}

/// Every value within `max` of the recorded one; a NaN on either side is not.
fn within<T: Copy + Into<f64>>(new: &[T], old: &[T], max: f64) -> Result<(), String> {
    for (a, b) in new.iter().zip(old) {
        let (a, b): (f64, f64) = ((*a).into(), (*b).into());
        let off = (a - b).abs();
        if off.is_nan() || off > max {
            return Err(format!("{a} for {b}: off by {off:e}, limit {max:e}"));
        }
    }
    Ok(())
}

fn top(row: &[f32]) -> usize {
    (0..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

/// The parts of a list of rows of logits (`vocab` values per token), row lengths included.
pub fn rows_parts(rows: &[Vec<f32>], vocab: usize) -> Vec<Part> {
    rows.iter()
        .flat_map(|r| {
            [
                Part::Exact(vec![r.len() as u32]),
                Part::Logits(r.clone(), vocab),
            ]
        })
        .collect()
}

/// One line in one write, past `eprintln!`, which the harness hides when a test passes. The nightly
/// counts these lines.
fn report(line: &str) {
    std::io::Write::write_all(&mut std::io::stderr(), line.as_bytes()).unwrap();
}

/// Check `parts` against the recording of `case` on `device_name()`.
///
/// On macOS the digest must be that of `tests/data/tiny_golden.tsv`. The math library of another system
/// gives other last bits, so there the values recorded on macOS (`tests/data/golden_values`) must
/// agree within `tests/data/golden_limits.toml`. Each case is reported as
/// compared, whatever the result, or as not compared when the device has no recording.
///
/// `KONYOK_TINY_GOLDEN=record` prints the line to add instead (`GOLDEN\t<device>\t<case>\t<digest>`)
/// and, with `KONYOK_TINY_GOLDEN_DIR`, writes the values into that directory.
pub fn golden(case: &str, parts: &[Part]) {
    let words: Vec<u32> = parts.iter().flat_map(Part::words).collect();
    let (dev, got) = (device_name(), digest(&words));
    let name = format!("{}.bits", case.replace([' ', '='], "-"));
    if std::env::var("KONYOK_TINY_GOLDEN").is_ok_and(|v| v == "record") {
        eprintln!("GOLDEN\t{dev}\t{case}\t{got}");
        if let Ok(dir) = std::env::var("KONYOK_TINY_GOLDEN_DIR") {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
        }
        return;
    }
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let text = std::fs::read_to_string(data.join("tiny_golden.tsv")).unwrap();
    let want = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split('\t').collect::<Vec<_>>())
        .find(|f| f.len() == 3 && f[0] == dev && f[1] == case)
        .map(|f| f[2].to_string());
    let Some(want) = want else {
        report(&format!(
            "NOT COMPARED: {case}: no recording for device {dev}\n"
        ));
        return;
    };
    report(&format!("GOLDEN COMPARED: {case}\n"));
    if cfg!(target_os = "macos") || got == want {
        assert_eq!(
            got, want,
            "{case} on {dev}: digest (recorded from the plugin-equal graph)"
        );
        return;
    }
    let bytes = std::fs::read(data.join("golden_values").join(name)).unwrap();
    let old: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(
        digest(&old),
        want,
        "{case}: the recorded values are not those of the digest"
    );
    assert_eq!(old.len(), words.len(), "{case} on {dev}: number of values");
    let limits = std::fs::read_to_string(data.join("golden_limits.toml")).unwrap();
    let limits: toml::Value = toml::from_str(&limits).unwrap();
    let mut at = 0;
    for part in parts {
        let n = part.words().len();
        if let Err(e) = part.check(&old[at..at + n], case, &limits) {
            panic!("{case} on {dev}: {e}");
        }
        at += n;
    }
}
