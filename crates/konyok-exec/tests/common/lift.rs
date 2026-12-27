// SPDX-License-Identifier: Apache-2.0

//! A lifted composite against the `Brick::eval` chain of its pattern (konyok-m2b decision 4).

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;
use konyok_graph::SequenceCache;
use konyok_ir::kernel::{Backend, Numerics, SelectCx};
use konyok_ir::{CallClass, SeqBucket, TBucket};

/// [`build`] `c` and match kernel `kernel` at its last node: the build, the kernel, the match and
/// whether `guard` holds (class from the case's rows and sequences, exact numerics, burn).
pub fn matched(c: &Case, kernel: &str) -> (Built, &'static dyn Kernel, Match, bool) {
    link();
    let k = KernelRegistry::all()
        .into_iter()
        .find(|k| k.id() == kernel)
        .unwrap_or_else(|| panic!("no kernel {kernel}"));
    let b = build(c);
    let n = b.g.nodes.len();
    let m = konyok_ir::pat::find(&b.g, k.decl().pat, (n - 1) as u32, &vec![false; n])
        .unwrap_or_else(|| panic!("{kernel}: no match at the last node"));
    let rows = c.seqs.iter().map(|s| s.rows.len()).sum::<usize>();
    let cx = SelectCx {
        g: &b.g,
        class: CallClass {
            t: if rows == 1 {
                TBucket::One
            } else {
                TBucket::Many
            },
            seqs: if c.seqs.len() == 1 {
                SeqBucket::One
            } else {
                SeqBucket::Many
            },
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        },
        numerics: Numerics::Exact,
        backend: Backend::Burn,
        caps: None,
    };
    let ok = k.guard(&m, &cx);
    (b, k, m, ok)
}

/// [`matched`]; the match covers every node but
/// the `kv_append`s that fill the cache first (single-brick `k_kv_append`), and `guard` holds;
/// `prepare` and `run` once; the outputs of the root and of exported nodes equal the host chain
/// within `tol`; a `kv_append` root's cache equals the host `Kv` state.
pub fn check_lift(c: &Case, kernel: &str, tol: f32) {
    let (mut b, k, m, ok) = matched(c, kernel);
    assert!(ok, "{kernel}: guard");
    let n = b.g.nodes.len();
    let inside = |j: usize| m.nodes.iter().any(|x| x.id as usize == j);
    for j in 0..n {
        host_eval(&mut b, c, j);
        if !inside(j) {
            let nd = &b.g.nodes[j];
            assert_eq!(
                nd.op, "kv_append",
                "{kernel}: node n{j} ({}) not covered",
                nd.op
            );
            let (sm, k1) = (single_match(&b.g, j), single("kv_append", nd.ins.len()));
            run_kernel(&mut b, c, k1, &sm);
        }
    }
    run_kernel(&mut b, c, k, &m);
    for x in m.nodes.iter().filter(|x| x.id == m.root || x.export) {
        let nd = &b.g.nodes[x.id as usize];
        for o in &nd.outs {
            let got = b.e.vals[*o as usize].as_ref().unwrap().to_host().unwrap();
            let want = b.host[*o as usize].as_ref().unwrap();
            same(&format!("{kernel} {} ({})", x.bind, nd.op), &got, want, tol);
        }
    }
    let root = &b.g.nodes[m.root as usize];
    if root.op == "kv_append" {
        let st = &b.hstates[root.state.unwrap() as usize];
        for (slot, cache) in b.caches.iter_mut().enumerate() {
            let (kt, vt) = cache.kv(0).unwrap().view().unwrap();
            let [h, len, d] = kt.dims();
            let (kh, vh) = (
                konyok_ops::tensor::to_host(kt.reshape([h * len, d])).unwrap(),
                konyok_ops::tensor::to_host(vt.reshape([h * len, d])).unwrap(),
            );
            let want = &st.per_seq[slot];
            assert_eq!(
                want.len(),
                len * 2 * h * d,
                "{kernel}: slot {slot} cache length"
            );
            for t in 0..len {
                for hh in 0..h {
                    for e in 0..d {
                        let (kw, vw) = (
                            want[t * 2 * h * d + hh * d + e],
                            want[t * 2 * h * d + h * d + hh * d + e],
                        );
                        let at = (hh * len + t) * d + e;
                        assert!(
                            (kh[at] - kw).abs() <= tol * kw.abs().max(1.0)
                                && (vh[at] - vw).abs() <= tol * vw.abs().max(1.0),
                            "{kernel}: slot {slot} cache row {t} head {hh} [{e}]"
                        );
                    }
                }
            }
        }
    }
}

/// [`check_lift`] over F32 and `GgmlCpu`, decode (1 row), prefill (5 rows) and two sequences
/// (3 + 2 rows, two cache slots); `mk(t)` builds the case of `t` rows.
pub fn check_lift_shapes(mk: impl Fn(usize) -> Case, kernel: &str) {
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for (t, split) in [(1, None), (5, None), (5, Some(3))] {
            let mut c = mk(t);
            c.profile = p;
            if let Some(s) = split {
                c.seqs = vec![
                    SeqRows {
                        rows: 0..s,
                        pos0: 0,
                        slot: 0,
                        shift: 0,
                    },
                    SeqRows {
                        rows: s..t,
                        pos0: 0,
                        slot: 1,
                        shift: 0,
                    },
                ];
            }
            check_lift(&c, kernel, 1e-4);
        }
    }
}

/// The node list of a [`Case`] with `n_ins` inputs: [`Chain::op`] returns the node's output id.
pub struct Chain {
    pub nodes: Vec<N>,
    next: u32,
}

impl Chain {
    pub fn new(n_ins: usize) -> Chain {
        Chain {
            nodes: vec![],
            next: n_ins as u32 + 1,
        }
    }

    /// Appends `op(ins)` with `attrs` and weights `(slot, shape)` (seeded); `kv_append` and
    /// `attend` use state 0.
    pub fn op(
        &mut self,
        op: &'static str,
        attrs: &[(&str, AttrVal)],
        ins: &[u32],
        w: &[(&'static str, &[u64])],
    ) -> u32 {
        let mut x = n(op, a(attrs), ins);
        let seed = self.nodes.len() as u64 + 11;
        x.w = w
            .iter()
            .map(|(s, sh)| {
                let k = sh.iter().product::<u64>() as usize;
                (*s, sh.to_vec(), seeded(k, seed, 0.5))
            })
            .collect();
        if matches!(op, "kv_append" | "attend") {
            x.state = Some(0);
        }
        self.nodes.push(x);
        let id = self.next;
        if op != "kv_append" {
            self.next += 1;
        }
        id
    }

    /// The case over `ins` (a `Kv` state of `heads` × `dim` when any node has state).
    pub fn case(self, ins: Vec<HostVal>, kv: Option<(u64, u64)>) -> Case {
        let mut c = Case::new(ins, self.nodes);
        if let Some((heads, dim)) = kv {
            c.states = vec![StateTy::Kv {
                heads,
                dim,
                round: None,
            }];
        }
        c
    }
}

pub fn b(v: bool) -> AttrVal {
    AttrVal::Val(konyok_mdf::resolved::Val::Bool(v))
}
