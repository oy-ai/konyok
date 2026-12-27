// SPDX-License-Identifier: Apache-2.0

//! M3 harness ( §2 N03), the three CPU oracles: (a) [`msl`]: a part's text is
//! the old library's; (b) [`frag`], [`kernel`], [`full`]: emitted launches equal the recorded
//! `KONYOK_DISPATCH_TRACE` of the old engine (`fixtures/m3/<row>/`, N04); (c) [`tiny`]:
//! `reference::eval_graph` equals the old host forward. Kernels and parts are reached by
//! registry id. Use: `#[path = "common/m3.rs"] mod m3;`.

#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::type_complexity
)]

use konyok_exec::metal::fmt::Fmt;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_exec::plan::{CallKind, LibFmts, MslRegistry, PlanLoad, PlanModel, attach, pipeline};
use konyok_graph::DeviceSampling;
use konyok_ir::kernel::{Backend, Encoder, Launch, LoadCx, Numerics, RowChains, StepCx};
use konyok_ir::{CallClass, Graph, Kernel, KernelRegistry, SelectCx, SeqBucket, TBucket};
use konyok_loader::source::WeightSource;
use konyok_mdf::Resolved;
use konyok_mdf::schema::AttachKind;
use konyok_plan::tracecmp::{self, Rec};
use konyok_quant::cube::kq::KqFmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Force-links the bricks, the MDFs and the quant formats the fixture headers name: the ggml
/// block formats past `q8_0` (K-quants, IQ*, MXFP4) live in `konyok-format-kquant`, a dev-only
/// dependency the linker drops unless a test names it.
pub fn link() {
    konyok_exec::link_bricks();
    konyok_core::link_plugins!(
        konyok_exec,
        konyok_models,
        konyok_format_kquant,
        konyok_format_prism
    );
}

/// The N04 rows were recorded on Apple M-series (M5) with Metal 4 tensor ops (`Ctx::tops`): the harness
/// plans for them (FIX-plan-tops).
pub const TOPS: bool = true;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The formats every part is checked with.
pub fn fmts() -> LibFmts {
    let (q8, q4, q6) = (
        Fmt::Kq(KqFmt::Q8_0),
        Fmt::Kq(KqFmt::Q4K),
        Fmt::Kq(KqFmt::Q6K),
    );
    LibFmts {
        gemv: vec![q8, q4, q6, Fmt::Bf16],
        glu: vec![(q8, q8), (q4, q4)],
        glu2: vec![(q8, q8), (q4, q8)],
        down: vec![(q8, q8), (q6, q8)],
    }
}

/// One frozen text of the retired engines' MSL (`fixtures/msl/`).
fn frozen(name: &str) -> String {
    let p = root().join("fixtures/msl").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// The kernels of the frozen libraries that are `#[cube]` kernels now (`metal::cube`), by flavor:
/// their text left the parts, and nothing else of the library may.
const PORTED: [(&str, &str); 1] = [("q", "q_argmax")];

/// Where kernel `entry` stands in `text`: its lead comment, its body and the blank line after it.
fn place(text: &str, entry: &str) -> std::ops::Range<usize> {
    let kernel = text.find(&format!("kernel void {entry}(")).unwrap();
    let start = text[..kernel].rfind("\n\n").unwrap() + 2;
    let end = kernel + text[kernel..].find("\n}\n\n").unwrap() + 4;
    start..end
}

/// The frozen text of a [`PORTED`] kernel as a library of its own (the head of the frozen library
/// before it): the oracle of its `#[cube]` form.
pub fn ported(flavor: &str, entry: &str) -> String {
    assert!(PORTED.contains(&(flavor, entry)), "{flavor}: {entry}");
    let text = frozen(&format!("{flavor}.lib.txt"));
    let head = text.find("namespace metal;").unwrap();
    let head = head + text[head..].find('\n').unwrap() + 1;
    text[..head].to_string() + &text[place(&text, entry)]
}

/// The old engine's load-time library of `flavor` for `f` (`None`: `dsp`, `vis` have none), less
/// its [`PORTED`] kernels.
///
/// Frozen at the removal of `plugins/konyok-model-{deepseek41,qwen4exp,hy4}` (their `library(..)` for
/// [`fmts`], text byte for byte); `f` must be [`fmts`].
pub fn old_lib(flavor: &str, f: &LibFmts) -> Option<String> {
    assert_eq!(*f, fmts(), "the frozen oracle is for fmts()");
    match flavor {
        "ds" | "q" | "hy" => {
            let mut text = frozen(&format!("{flavor}.lib.txt"));
            for (_, entry) in PORTED.iter().filter(|(of, _)| *of == flavor) {
                text.replace_range(place(&text, entry), "");
            }
            Some(text)
        }
        _ => None,
    }
}

/// Everything of the old engine's MSL of `flavor`: its library, the sources compiled on their own
/// (`attn_mma_src`, `attn_fa_src`) and its source files (plain strings are found there). Frozen
/// like [`old_lib`] (`fixtures/msl/<flavor>.{lib,rest}.txt`).
pub fn old_text(flavor: &str, f: &LibFmts) -> String {
    if !["ds", "dsp", "q", "hy", "vis"].contains(&flavor) {
        panic!("flavor {flavor}");
    }
    old_lib(flavor, f).unwrap_or_default() + &frozen(&format!("{flavor}.rest.txt"))
}

/// The top-level MSL items of `s` (cut before each line that opens a kernel, a function, a
/// struct or a template).
fn items(s: &str) -> Vec<&str> {
    let mut cuts = vec![0];
    for (i, _) in s.match_indices('\n') {
        let rest = &s[i + 1..];
        if ["[[", "kernel ", "static ", "struct ", "template"]
            .iter()
            .any(|k| rest.starts_with(k))
        {
            cuts.push(i);
        }
    }
    cuts.push(s.len());
    cuts.windows(2).map(|w| &s[w[0]..w[1]]).collect()
}

/// Oracle (a) for the parts of `src/msl/<stem>.rs`: their ids are `<stem>:<ord>` for exactly
/// `ords` (the first cited lines, rising), each of `flavor`, each text non-empty and part of the
/// old engine's text: whole, or, for a generator part whose runs the old `library` interleaves
/// with other parts' (W2-11), item by item.
pub fn msl(stem: &str, flavor: &str, ords: &[u32]) {
    link();
    let f = fmts();
    let mut parts: Vec<_> = MslRegistry::all()
        .into_iter()
        .filter(|p| p.id().split(':').next() == Some(stem))
        .collect();
    parts.sort_by_key(|p| p.ord());
    let got: Vec<u32> = parts.iter().map(|p| p.ord()).collect();
    assert_eq!(got, ords, "{stem}: parts by ord");
    let text = old_text(flavor, &f);
    for p in parts {
        assert_eq!(p.id(), format!("{stem}:{}", p.ord()));
        assert_eq!(p.flavor(), flavor, "{}", p.id());
        let s = p.src(&f);
        assert!(!s.trim().is_empty(), "{}: empty", p.id());
        for it in if text.contains(&s) {
            vec![s.as_str()]
        } else {
            items(&s)
        } {
            assert!(
                text.contains(it),
                "{}: not in the old {flavor} library:\n{}",
                p.id(),
                it.get(..it.len().min(300)).unwrap_or(it)
            );
        }
    }
}

/// One line of `calls.jsonl`.
#[derive(Debug, Clone)]
pub struct Call {
    pub i: usize,
    pub kind: String,
    pub nt: usize,
    pub p0: usize,
    pub want: Vec<u32>,
    pub samp: bool,
    pub drafts: bool,
    /// 0-based line of the call's mark in `dispatch.jsonl`; `n` lines after it are the call's.
    pub first: usize,
    pub n: usize,
}

/// A fixture row: `<row>` (the main header) or `<row>/<stem>` (`dspark`, `mtp`, `mmproj`: an
/// attachment's header, with the calls that run it).
pub struct Row {
    pub name: String,
    pub src: Arc<dyn WeightSource>,
    pub r: Resolved,
    pub g: Graph,
    pub calls: Vec<Call>,
    lines: Vec<String>,
    pub max_t: usize,
    pub max_ctx: usize,
}

/// The MDF of a fixture header.
fn mdf_id(row: &str) -> &'static str {
    match row.split_once('/') {
        Some((_, "dspark")) => "dflash",
        Some((_, "mmproj")) => "deepseek41v",
        Some((_, "mtp")) => "qwen4exp",
        _ if row.starts_with("ds-") => "deepseek41",
        _ if row.starts_with('q') => "qwen4exp",
        _ if row.starts_with("hy-") => "hy_v4",
        _ => panic!("row {row}"),
    }
}

/// The driver defaults of `tools/m3/record.sh` (`max_t`, `max_ctx`).
fn limits(row: &str) -> (usize, usize) {
    match &row[..2] {
        "ds" => (640, 2048),
        "hy" => (1050, 4096),
        _ => (32, 1024),
    }
}

pub fn header(path: &Path) -> Arc<dyn WeightSource> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Arc::new(konyok_loader::header::from_json(&text).unwrap())
}

/// `r` as a typed graph.
pub fn graph(r: &Resolved) -> Graph {
    let mut g = konyok_ir::build::types(r).unwrap();
    konyok_ir::build::weights(&mut g, r).unwrap();
    konyok_ir::build::states(&mut g).unwrap();
    g
}

pub fn resolve(id: &str, src: &dyn WeightSource) -> Resolved {
    link();
    let lim = konyok_mdf::Limits::DEFAULT;
    let doc = konyok_mdf::yaml::parse(
        konyok_mdf::MdfRegistry::require(id).unwrap().def().yaml,
        &lim,
    )
    .unwrap();
    let srcs = konyok_mdf::resolved::Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(src).unwrap(),
    );
    konyok_mdf::resolve::resolve(doc, &srcs, &[], &lim).unwrap()
}

pub fn row(name: &str) -> Row {
    let (main, part) = name
        .split_once('/')
        .map_or((name, None), |(a, b)| (a, Some(b)));
    let dir = root().join("fixtures/m3").join(main);
    let src = header(&dir.join(format!("{}.json", part.unwrap_or("header"))));
    let r = resolve(mdf_id(name), src.as_ref());
    let g = graph(&r);
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
    let calls = read("calls.jsonl")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            let u = |k: &str| v[k].as_u64().unwrap_or_else(|| panic!("{k}: {l}")) as usize;
            Call {
                i: u("i"),
                kind: v["kind"].as_str().unwrap().to_string(),
                nt: u("nt"),
                p0: u("p0"),
                want: v["want"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|w| w.as_u64().unwrap() as u32)
                    .collect(),
                samp: v["samp"].as_bool().unwrap_or(false),
                drafts: v["drafts"].as_bool().unwrap_or(false),
                first: u("first"),
                n: u("n"),
            }
        })
        .collect();
    let (max_t, max_ctx) = limits(main);
    Row {
        name: name.to_string(),
        src,
        r,
        g,
        calls,
        lines: read("dispatch.jsonl").lines().map(str::to_string).collect(),
        max_t,
        max_ctx,
    }
}

impl Row {
    /// The recorded dispatches of `c` (the engines' marks dropped).
    pub fn rec(&self, c: &Call) -> Vec<Rec> {
        let end = (c.first + c.n).min(self.lines.len());
        let body: Vec<&str> = self.lines[c.first..end]
            .iter()
            .map(String::as_str)
            .filter(|l| !l.contains("\"call\""))
            .collect();
        tracecmp::parse(&body.join("\n")).unwrap()
    }

    /// The calls this row's graph runs: token calls for a main row, `draft` / `vision` calls for
    /// an attachment.
    pub fn own(&self) -> Vec<&Call> {
        let att = match self.name.split_once('/') {
            None => None,
            Some((_, "mmproj")) => Some("vision"),
            Some(_) => Some("draft"),
        };
        self.calls
            .iter()
            .filter(|c| match att {
                Some(k) => c.kind == k,
                None => matches!(c.kind.as_str(), "prefill" | "decode" | "verify" | "stretch"),
            })
            .collect()
    }

    /// The step contexts of `c` (a stretch: one per pipelined step).
    pub fn steps(&self, c: &Call) -> Vec<StepCx> {
        if c.kind == "stretch" {
            let one = Call {
                kind: "decode".into(),
                nt: 1,
                want: vec![0],
                ..c.clone()
            };
            pipeline::steps(&step_of(&one, self.max_t, self.max_ctx), c.nt)
        } else {
            vec![step_of(c, self.max_t, self.max_ctx)]
        }
    }

    /// The header-only plan model of the main row, its sidecar attachments opened.
    pub fn model(&self) -> PlanModel {
        let main = self.name.split('/').next().unwrap();
        let mut m =
            PlanModel::header(self.r.clone(), self.src.clone(), self.max_t, self.max_ctx).unwrap();
        m.set_tops(TOPS);
        let dir = root().join("fixtures/m3").join(main);
        for (f, k) in [
            ("dspark", AttachKind::Drafter),
            ("mtp", AttachKind::Mtp),
            ("mmproj", AttachKind::Vision),
        ] {
            let p = dir.join(format!("{f}.json"));
            if p.exists() {
                attach::open(&mut m, k, header(&p)).unwrap();
            }
        }
        m
    }
}

/// The step context of a (non-stretch) call.
pub fn step_of(c: &Call, max_t: usize, max_ctx: usize) -> StepCx {
    let t = match c.nt {
        1 => TBucket::One,
        2..=8 => TBucket::Few,
        _ => TBucket::Many,
    };
    StepCx {
        class: CallClass {
            t,
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: c.kind == "verify",
            replay: false,
        },
        nt: c.nt,
        p0: c.p0,
        max_t,
        max_ctx,
        want: c.want.iter().copied().collect(),
        sampling: RowChains::from(c.samp.then_some(DeviceSampling {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            ban: [konyok_graph::NO_BAN; konyok_graph::BAN_MAX],
        })),
        drafts: c.drafts,
        fast: false,
        pipe: None,
        prefix: "",
    }
}

/// The launches the plan emits for `c`.
pub fn emit(m: &mut PlanModel, row: &Row, c: &Call) -> Vec<Launch> {
    let k = match c.kind.as_str() {
        "embd" => CallKind::Embd,
        "draft" => CallKind::Draft,
        "vision" => CallKind::Vision,
        _ => CallKind::Tokens,
    };
    if k == CallKind::Draft {
        let passes = m.mtp_drafts(c.p0 - 1, c.nt).unwrap();
        if !passes.is_empty() {
            return head(m, row, c, passes);
        }
    }
    let mut out = Vec::new();
    for st in row.steps(c) {
        let class = st.class;
        let mut e = TraceEnc::new(st, None);
        m.emit(k, &mut e)
            .unwrap_or_else(|err| panic!("{} call {} ({}): {err}", row.name, c.i, c.kind));
        let mut launches = e.launches().to_vec();
        if matches!(k, CallKind::Tokens | CallKind::Embd) {
            m.name_in_place(class, &mut launches);
        }
        out.extend(launches);
    }
    if c.kind == "prefill" {
        let rows = c.nt - usize::from(c.want.contains(&(c.nt as u32 - 1)));
        let passes = m.mtp_fills(c.p0, rows).unwrap();
        out.extend(head(m, row, c, passes));
    }
    out
}

/// The register of an MTP pass (`mk/q_mtp.rs` `R_PASS`).
const MTP_PASS: &str = "q.mtp.pass";

/// The launches of the MTP head's `passes` in call `c`: the drafts, or after a prefill chunk the
/// passes that put it into the head's state. The recorder filled the rows whose next token it
/// knew: every row, except the prompt's last (the chunk that wants its logits).
fn head(m: &mut PlanModel, row: &Row, c: &Call, passes: Vec<(StepCx, [u64; 6])>) -> Vec<Launch> {
    let mut out = Vec::new();
    for (step, pass) in passes {
        let mut e = TraceEnc::new(step, None);
        *e.regs(MTP_PASS) = pass;
        m.emit(CallKind::Draft, &mut e)
            .unwrap_or_else(|err| panic!("{} call {} (MTP pass): {err}", row.name, c.i));
        out.extend_from_slice(e.launches());
    }
    m.name_head(&mut out);
    out
}

/// Oracle (b) per kernel: on each row, per call it runs, the matches of `kernel` in node order
/// where `guard` holds, prepared on the header and emitted into a [`TraceEnc`] (only `frag` when
/// given); each match's block occurs in the recorded call as a contiguous run, blocks in order
/// (`tracecmp::within`). Some match on some row is required.
fn blocks(kernel: &str, frag: Option<&str>, rows: &[&str]) {
    link();
    let k: &'static dyn Kernel = KernelRegistry::require(kernel).unwrap();
    let mut seen = 0;
    for name in rows {
        let rw = row(name);
        let mut ld = PlanLoad::header(
            Arc::new(rw.r.clone()),
            Arc::new(rw.g.clone()),
            rw.src.clone(),
            rw.max_t,
            rw.max_ctx,
        )
        .unwrap();
        ld.set_tops(TOPS);
        for c in rw.own() {
            let rec = rw.rec(c);
            let mut from = 0;
            for st in rw.steps(c) {
                let cx = SelectCx {
                    g: &rw.g,
                    class: st.class,
                    numerics: Numerics::Exact,
                    backend: Backend::Metal,
                    caps: None,
                };
                let mut used = vec![false; rw.g.nodes.len()];
                for root in 0..rw.g.nodes.len() as u32 {
                    let Some(m) = konyok_ir::pat::find(&rw.g, k.decl().pat, root, &used) else {
                        continue;
                    };
                    if !k.guard(&m, &cx) {
                        continue;
                    }
                    for n in &m.nodes {
                        used[n.id as usize] = true;
                    }
                    seen += 1;
                    let p = k
                        .prepare(
                            &m,
                            &mut LoadCx {
                                g: &rw.g,
                                x: &mut ld,
                            },
                        )
                        .unwrap();
                    let mut e = TraceEnc::new(st.clone(), frag);
                    k.emit(&m, &p, &mut e).unwrap();
                    let b = e.launches();
                    if b.is_empty() {
                        continue;
                    }
                    let at = tracecmp::within(b, &rec, from).unwrap_or_else(|| {
                        panic!(
                            "{name} call {} ({}): {kernel}{} at node {root}: block of {} not \
                             found from line {from}\n{}",
                            c.i,
                            c.kind,
                            frag.map(|f| format!("/{f}")).unwrap_or_default(),
                            b.len(),
                            e.jsonl()
                        )
                    });
                    from = at + b.len();
                }
            }
        }
    }
    assert!(seen > 0, "{kernel}: no match on {rows:?}");
}

/// Oracle (b) for one kernel (all its fragments).
pub fn kernel(kernel: &str, rows: &[&str]) {
    blocks(kernel, None, rows);
}

/// Oracle (b) for one fragment of a kernel.
pub fn frag(kernel: &str, frag: &str, rows: &[&str]) {
    blocks(kernel, Some(frag), rows);
}

/// Oracle (b) for a whole row: tile, plan, emit every call of `kinds` (all when empty),
/// `tracecmp::same` against the recorded call.
pub fn full_kinds(name: &str, kinds: &[&str]) {
    link();
    let rw = row(name);
    let mut m = rw.model();
    for c in rw
        .calls
        .iter()
        .filter(|c| kinds.is_empty() || kinds.contains(&c.kind.as_str()))
    {
        let got = emit(&mut m, &rw, c);
        tracecmp::same(&got, &rw.rec(c))
            .unwrap_or_else(|e| panic!("{name} call {} ({}): {e}", c.i, c.kind));
    }
}

pub fn full(name: &str) {
    full_kinds(name, &[]);
}

/// Oracle (c): the tiny checkpoint of MDF `id` (`konyok_testkit::tiny::mdf`), `eval_graph` on `toks`
/// against `oracle(path, toks)` = (logits `[rows, vocab]`, vocab): within 2e-5 relative (max
/// difference over max magnitude), the same greedy token per row.
pub fn tiny(id: &str, toks: &[u32], oracle: &dyn Fn(&Path, &[u32]) -> (Vec<f32>, usize)) {
    link();
    let dir = konyok_testkit::tiny::scratch_dir(&format!("konyok-exec-m3-{id}"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = konyok_testkit::tiny::mdf::write(id, &dir, 7).unwrap();
    let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
    let r = resolve(id, src.as_ref());
    let got = konyok_exec::reference::eval_graph(&graph(&r), &r, src.as_ref(), toks).unwrap();
    let (want, vocab) = oracle(&path, toks);
    assert_eq!(got.len(), want.len(), "{id}: logits");
    let top = want.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-30);
    let d = got
        .iter()
        .zip(&want)
        .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    assert!(d / top <= 2e-5, "{id}: max diff {d} over {top}");
    let am = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b });
    for (a, b) in got.chunks(vocab).zip(want.chunks(vocab)) {
        assert_eq!(am(a), am(b), "{id}: greedy");
    }
}

/// A prefill or decode step of `nt` rows at `p0`, the last row's logits wanted.
pub fn step(nt: usize, p0: usize, max_t: usize, max_ctx: usize) -> StepCx {
    let want = vec![nt as u32 - 1];
    let c = Call {
        i: 0,
        kind: "prefill".into(),
        nt,
        p0,
        want,
        samp: false,
        drafts: false,
        first: 0,
        n: 0,
    };
    step_of(&c, max_t, max_ctx)
}
