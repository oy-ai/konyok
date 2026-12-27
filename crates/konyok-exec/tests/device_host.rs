// SPDX-License-Identifier: Apache-2.0

//! W2-17: `PlanModel` as a `DeviceDecode` over a host twin of its device (`CallDev`): the host
//! inputs a call writes, the outputs it reads, positions and the token history.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_core::Result;
use konyok_exec::plan::device::CallDev;
use konyok_graph::DeviceDecode;
use konyok_ir::kernel::{BufId, BufRef, Encoder, Io, StepCx};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The twin's model: the token after a row holding `t` at position `p`.
fn next(t: u32, p: usize, vocab: usize) -> u32 {
    ((u64::from(t) * 7 + p as u64 * 3 + 1) % vocab as u64) as u32
}

/// One call as the twin saw it.
#[derive(Debug, Clone, PartialEq)]
struct Seen {
    nt: usize,
    p0: usize,
    want: Vec<u32>,
    drafts: Option<Vec<i32>>,
    chain: bool,
    hist: Vec<u32>,
    uni: Vec<f32>,
}

#[derive(Debug)]
struct Twin {
    mem: HashMap<BufId, Vec<u8>>,
    vocab: usize,
    logits: BufId,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Twin {
    fn i32s(&mut self, io: Io, n: usize) -> Vec<i32> {
        let b = self.bytes(BufRef {
            id: BufId::Io(io),
            off: 0,
            len: 4 * n as u64,
        });
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect()
    }
    fn put_i32(&mut self, io: Io, v: &[i32]) {
        let b = self.bytes(BufRef {
            id: BufId::Io(io),
            off: 0,
            len: 4 * v.len() as u64,
        });
        b.copy_from_slice(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    }
}

impl CallDev for Twin {
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        let v = self.mem.entry(b.id).or_default();
        let end = (b.off + b.len) as usize;
        if v.len() < end {
            v.resize(end, 0);
        }
        &mut v[b.off as usize..end]
    }
    fn run(
        &mut self,
        step: StepCx,
        hist: &[u32],
        _emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        let toks: Vec<u32> = self
            .i32s(Io::Tokens, step.nt)
            .iter()
            .map(|&t| t as u32)
            .collect();
        assert_eq!(&hist[step.p0..], &toks[..], "history ends with the rows");
        let drafts = step.drafts.then(|| self.i32s(Io::Drafts, step.nt));
        let uni = self.bytes(BufRef {
            id: BufId::Io(Io::Uniforms),
            off: 0,
            len: 8,
        });
        let uni = uni
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let chosen: Vec<i32> = step
            .want
            .iter()
            .map(|&r| next(toks[r as usize], step.p0 + r as usize, self.vocab) as i32)
            .collect();
        self.put_i32(Io::Chosen, &chosen);
        if let Some(d) = &drafts {
            let kept: Vec<i32> = (0..step.nt).map(|j| i32::from(d[j] == chosen[j])).collect();
            self.put_i32(Io::Kept, &kept);
        }
        if let Some(&c) = chosen.first() {
            let nv = self.vocab;
            let l = self.bytes(BufRef {
                id: self.logits,
                off: 0,
                len: 4 * nv as u64,
            });
            l.fill(0);
            l[4 * c as usize..4 * c as usize + 4].copy_from_slice(&1f32.to_le_bytes());
        }
        self.seen.lock().unwrap().push(Seen {
            nt: step.nt,
            p0: step.p0,
            want: step.want.to_vec(),
            drafts,
            chain: step.class.chain,
            hist: hist.to_vec(),
            uni,
        });
        Ok(())
    }
}

#[test]
fn calls_on_a_host_twin() {
    let rw = m3::row("ds-t4");
    let mut m = rw.model();
    let vocab = m.n_vocab();
    assert!(vocab > 0);
    let logits = BufId::Val(rw.g.logits.unwrap(), 0);
    let seen = Arc::new(Mutex::new(Vec::new()));
    m.set_device(Box::new(Twin {
        mem: HashMap::new(),
        vocab,
        logits,
        seen: seen.clone(),
    }));
    let d: &mut dyn DeviceDecode = &mut m;

    assert!(
        d.prefill(&[5, 6, 7], None, false, None, &[])
            .unwrap()
            .is_empty()
    );
    assert_eq!(d.pos(), 3);
    let l = d.prefill(&[8, 9], None, true, None, &[0.25, 0.5]).unwrap();
    assert_eq!(d.pos(), 5);
    assert_eq!(l.len(), vocab);
    let c = next(9, 4, vocab);
    assert_eq!(d.chosen(), c);
    assert_eq!(l.iter().position(|&x| x == 1.0), Some(c as usize));

    let s = d.stretch(c, 3, &[0.0; 6]).unwrap();
    let mut want = Vec::new();
    let (mut t, mut p) = (c, 5);
    for _ in 0..3 {
        t = next(t, p, vocab);
        p += 1;
        want.push(t);
    }
    assert_eq!(s, want);
    assert_eq!(d.pos(), 8);
    assert_eq!(d.chosen(), t);

    let good = next(t, 8, vocab);
    let toks = [t, good, (next(good, 9, vocab) + 1) % vocab as u32];
    assert_eq!(d.verify_cap(3), 3);
    let v = d.verify(&toks, true, &[]).unwrap();
    assert_eq!(v.chosen.len(), 3);
    assert_eq!(v.chosen[0], good);
    assert_eq!(v.kept, [true, false]);
    assert_eq!(d.pos(), 11);

    d.truncate(10);
    assert_eq!(d.pos(), 10);
    d.verify(&[v.chosen[1]], false, &[]).unwrap();
    assert_eq!(d.pos(), 11);

    assert!(d.verify(&[1; 9], false, &[]).is_err());
    assert!(d.draft(konyok_graph::DraftSrc::Mtp, 1, 2).is_err());
    assert!(d.import(&konyok_graph::Snap::default(), 3).is_err());
    assert_eq!(d.pos(), 11);
    assert!(d.prefill(&[], None, true, None, &[]).is_err());

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 7);
    assert_eq!(
        (seen[0].nt, seen[0].p0, seen[0].want.as_slice()),
        (3, 0, &[][..])
    );
    assert_eq!((seen[1].p0, seen[1].want.as_slice()), (3, &[1][..]));
    assert_eq!(seen[1].uni, [0.25, 0.5]);
    assert!(
        seen[2..5]
            .iter()
            .all(|s| s.nt == 1 && s.want == [0] && !s.chain)
    );
    let ver = &seen[5];
    assert!(ver.chain);
    assert_eq!(ver.want, [0, 1, 2]);
    assert_eq!(
        ver.drafts.as_deref(),
        Some(&[good as i32, toks[2] as i32, -1][..])
    );
    let mut h = vec![5, 6, 7, 8, 9, c, want[0], want[1], t, good];
    h.push(v.chosen[1]);
    assert_eq!(seen[6].hist, h);
    assert_eq!(seen[6].drafts, None);
}
