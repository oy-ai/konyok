// SPDX-License-Identifier: Apache-2.0

//! N01: `BufRef::at`, the `Encoder` trait as a command sink (object safe, host islands).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::Result;
use konyok_ir::kernel::{
    BufId, BufRef, Encoder, HostIo, HostJob, Io, Launch, PsoId, RowChains, StepCx,
};
use konyok_ir::{CallClass, SeqBucket, TBucket};
use smallvec::smallvec;

fn buf(len: u64) -> BufRef {
    BufRef {
        id: BufId::Val(3, 1),
        off: 8,
        len,
    }
}

#[test]
fn at_narrows() {
    let b = buf(64).at(16, 32);
    assert_eq!(
        b,
        BufRef {
            id: BufId::Val(3, 1),
            off: 24,
            len: 32
        }
    );
    assert_eq!(b.at(32, 0).off, 56);
}

#[test]
#[should_panic(expected = "BufRef::at")]
fn at_past_end() {
    let _ = buf(64).at(48, 17);
}

#[test]
#[should_panic(expected = "BufRef::at")]
fn at_overflow() {
    let _ = buf(64).at(u64::MAX, 2);
}

struct Rec {
    step: StepCx,
    psos: Vec<String>,
    launches: Vec<Launch>,
    log: Vec<String>,
    regs: [u64; 6],
    mem: Mem,
}

struct Mem(Vec<u8>);

impl HostIo for Mem {
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        &mut self.0[b.off as usize..(b.off + b.len) as usize]
    }
    fn history(&self) -> &[u32] {
        &[]
    }
}

impl Encoder for Rec {
    fn step(&self) -> &StepCx {
        &self.step
    }
    fn pso(&mut self, entry: &str) -> Result<PsoId> {
        self.psos.push(entry.into());
        Ok(self.psos.len() as PsoId - 1)
    }
    fn pso_src(&mut self, entry: &str, _src: &str) -> Result<PsoId> {
        self.pso(entry)
    }
    fn launch(&mut self, l: Launch) {
        if !l.grid.contains(&0) {
            self.launches.push(l);
        }
    }
    fn write(&mut self, to: BufRef, bytes: &[u8]) -> Result<()> {
        self.mem.bytes(to).copy_from_slice(bytes);
        Ok(())
    }
    fn commit(&mut self) {
        self.log.push("commit".into());
    }
    fn barrier(&mut self) {
        self.log.push("barrier".into());
    }
    fn wait(&mut self, ev: u8, v: u64) {
        self.log.push(format!("wait {ev} {v}"));
    }
    fn signal(&mut self, ev: u8, v: u64) {
        self.log.push(format!("signal {ev} {v}"));
    }
    fn host(&mut self, job: HostJob) -> Result<()> {
        self.commit();
        job(&mut self.mem)
    }
    fn regs(&mut self, _key: &'static str) -> &mut [u64; 6] {
        &mut self.regs
    }
    fn tap(&mut self, base: &str, layer: i32, _b: BufRef, ne0: usize, rows: usize) -> Result<()> {
        self.log.push(format!("tap {base}-{layer} {ne0}x{rows}"));
        Ok(())
    }
}

/// What a fragment does: through `dyn Encoder` only.
fn frag(e: &mut dyn Encoder) -> Result<()> {
    let nt = e.step().nt as u32;
    let pso = e.pso("kernel_rms_norm")?;
    let x = BufRef {
        id: BufId::Io(Io::Uniforms),
        off: 0,
        len: 16,
    };
    e.write(x.at(4, 4), &7u32.to_le_bytes())?;
    for grid in [[nt, 1, 1], [0, 1, 1]] {
        e.launch(Launch {
            name: format!("{}rms_norm", e.step().prefix),
            pso,
            bufs: smallvec![
                x,
                BufRef {
                    id: BufId::Scratch(0),
                    off: 0,
                    len: 64
                }
            ],
            writes: 0b10,
            params: smallvec![1e-6f32.to_bits() as u64],
            grid,
            threads: 256,
        });
    }
    e.barrier();
    e.regs("flip")[0] ^= 1;
    e.host(Box::new(move |h| {
        h.bytes(x.at(0, 4)).copy_from_slice(&9u32.to_le_bytes());
        Ok(())
    }))?;
    e.tap("attn_norm", 0, x, 4, nt as usize)
}

#[test]
fn encoder_sink() {
    let mut r = Rec {
        step: StepCx {
            class: CallClass {
                t: TBucket::One,
                seqs: SeqBucket::One,
                tapped: true,
                adapters: false,
                chain: false,
                replay: false,
            },
            nt: 1,
            p0: 5,
            max_t: 8,
            max_ctx: 4096,
            want: smallvec![0],
            sampling: RowChains::default(),
            drafts: false,
            fast: false,
            pipe: None,
            prefix: "ds_",
        },
        psos: vec![],
        launches: vec![],
        log: vec![],
        regs: [0; 6],
        mem: Mem(vec![0; 16]),
    };
    assert_eq!(r.only(), None);
    frag(&mut r).unwrap();
    assert_eq!(r.launches.len(), 1, "a 0 in grid is no launch");
    assert_eq!(r.launches[0].name, "ds_rms_norm");
    assert_eq!(r.launches[0].grid, [1, 1, 1]);
    assert_eq!(r.regs[0], 1);
    assert_eq!(&r.mem.0[..8], &[9, 0, 0, 0, 7, 0, 0, 0]);
    assert_eq!(r.log, ["barrier", "commit", "tap attn_norm-0 4x1"]);
}
