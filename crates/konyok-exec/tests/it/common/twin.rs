// SPDX-License-Identifier: Apache-2.0

//! A host twin of a hybrid model's device: one of every kind of sequence state the plan kernels
//! keep. Attention rows with slack after them, raw index rows and one pooled row per
//! [`RATIO`] positions, a conv history in two buffers that swap each call (register `seq.flip`), a
//! running state, a history over the token ids, and the states after each row of a short call (the
//! rollback of register `seq.rb`). A row's value depends on the call that ran it as the real
//! kernels' bits do: short calls run every row as a one-token step, longer ones depend on the
//! chunk. The chosen token and the logits hash everything a position can read, so a foreign row, a
//! state of another position or a chunk cut elsewhere changes them.
#![allow(dead_code, clippy::unwrap_used, clippy::panic)]

use konyok_core::{Error, Result};
use konyok_exec::plan::device::{CallDev, GEMV_T, Hint, RegEntry, SEQ_RB};
use konyok_exec::plan::run::PlanModel;
use konyok_exec::plan::state::Tail;
use konyok_graph::DeviceSampling;
use konyok_ir::kernel::{BufId, BufRef, Encoder, Io, StepCx};
use konyok_ir::ty::SeqRows;
use konyok_plan::plan::Decls;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// Positions per pooled row.
pub const RATIO: usize = 4;
const WORD: u64 = 8;
const SLACK: u64 = 64;
const FLIP: &str = "seq.flip";
const ROWS: (u32, u8) = (0, 0);
const RAW: (u32, u8) = (1, 0);
const POOLED: (u32, u8) = (1, 1);
const CONV: [(u32, u8); 2] = [(2, 0), (2, 1)];
const RUNNING: (u32, u8) = (2, 2);
const AFTER_ROWS: (u32, u8) = (2, 3);
const TOKENS: (u32, u8) = (3, 0);

pub fn decls(context: usize) -> Decls {
    let part = |(state, part): (u32, u8), per_position, fixed| (state, part, per_position, fixed);
    Decls {
        state: vec![
            part(ROWS, WORD, SLACK),
            part(RAW, WORD, 0),
            part(POOLED, 0, (context / RATIO + 1) as u64 * WORD),
            part(CONV[0], 0, WORD),
            part(CONV[1], 0, WORD),
            part(RUNNING, 0, WORD),
            part(AFTER_ROWS, 0, GEMV_T as u64 * 3 * WORD),
            part(TOKENS, 0, WORD),
        ],
        ..Decls::default()
    }
}

pub fn tails() -> Vec<(u32, u8, Tail)> {
    let pooled = Tail::Pooled {
        ratio: RATIO,
        row: WORD,
    };
    vec![
        (ROWS.0, ROWS.1, Tail::Unused),
        (POOLED.0, POOLED.1, pooled),
        (AFTER_ROWS.0, AFTER_ROWS.1, Tail::Verify),
    ]
}

/// What a test sees of the device and asks of it.
#[derive(Debug, Default)]
pub struct Control {
    /// First position and rows of every call's sequences, in order.
    pub calls: Vec<(usize, usize)>,
    /// Sequences of every call over several, in order.
    pub shared: Vec<usize>,
    /// The next call fails after half of its rows.
    pub fail_next: bool,
    /// Rows are found as the attention kernels find them: the call binds the whole part (its
    /// slot's region) and adds the position, which nothing checks against the region.
    pub binds_whole_parts: bool,
}

pub type Shared = Arc<Mutex<Control>>;

#[derive(Debug)]
pub struct Twin {
    memory: HashMap<BufId, Vec<u8>>,
    vocab: u64,
    context: usize,
    regs: Vec<RegEntry>,
    /// The hash of each wanted row of the last call.
    digests: Vec<u64>,
    control: Shared,
}

fn mix(hash: u64, value: u64) -> u64 {
    (hash ^ value)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(29)
}

type Map<'a> = &'a dyn Fn(BufRef) -> Result<BufRef>;
type Regs = BTreeMap<&'static str, [u64; 6]>;

impl Twin {
    pub fn new(vocab: usize, context: usize, control: Shared) -> Twin {
        Twin {
            memory: HashMap::new(),
            vocab: vocab as u64,
            context,
            regs: Vec::new(),
            digests: Vec::new(),
            control,
        }
    }

    /// `count` words of the rows of a part from position `at`.
    fn rows(
        &mut self,
        (state, part): (u32, u8),
        at: usize,
        count: usize,
        map: Map<'_>,
    ) -> &mut [u8] {
        let id = BufId::State(state, part);
        let (off, len) = (at as u64 * WORD, count as u64 * WORD);
        if self.control.lock().unwrap().binds_whole_parts {
            let whole = map(BufRef {
                id,
                off: 0,
                len: self.context as u64 * WORD,
            });
            let off = whole.unwrap().off + off;
            return self.bytes(BufRef { id, off, len });
        }
        self.bytes(map(BufRef { id, off, len }).unwrap())
    }

    /// `count` words of the fixed tail of a part (`rows`: it has per-position rows before it).
    fn tail(
        &mut self,
        (state, part): (u32, u8),
        rows: bool,
        at: usize,
        count: usize,
        map: Map<'_>,
    ) -> &mut [u8] {
        let before = if rows { self.context } else { 0 };
        let r = map(BufRef {
            id: BufId::State(state, part),
            off: (before + at) as u64 * WORD,
            len: count as u64 * WORD,
        });
        self.bytes(r.unwrap())
    }

    /// The rows `first..first + step.nt` of the call, all of one sequence.
    fn sequence(
        &mut self,
        step: &StepCx,
        first: usize,
        history: &[u32],
        regs: &mut Regs,
        map: Map<'_>,
    ) -> Result<()> {
        let (count, start) = (step.nt, step.p0);
        let fails = {
            let mut control = self.control.lock().unwrap();
            control.calls.push((start, count));
            std::mem::take(&mut control.fail_next)
        };
        let short = count <= GEMV_T;
        let tokens = token_ids(self.bytes(BufRef {
            id: BufId::Io(Io::Tokens),
            off: 4 * first as u64,
            len: 4 * count as u64,
        }));
        assert_eq!(&history[start..start + count], tokens, "the token history");
        let flip = regs.get(FLIP).map_or(0, |r| r[0]) as usize;
        let back = regs.insert(SEQ_RB, [0; 6]).map_or(0, |r| r[0]) as usize;
        if back > 0 {
            let kept = words(self.tail(AFTER_ROWS, false, 3 * (back - 1), 3, map));
            for (part, value) in [CONV[flip], RUNNING, TOKENS].into_iter().zip(kept) {
                put(self.tail(part, false, 0, 1, map), value);
            }
        }
        let [mut conv, mut running, mut seen] =
            [CONV[flip], RUNNING, TOKENS].map(|part| words(self.tail(part, false, 0, 1, map))[0]);
        let kernel = if short {
            1
        } else {
            mix(start as u64, count as u64)
        };
        let mut chosen = Vec::new();
        for (row, &token) in tokens.iter().enumerate() {
            let at = start + row;
            let value = mix(kernel, u64::from(token) + 1);
            put(self.rows(ROWS, at, 1, map), value);
            put(self.rows(RAW, at, 1, map), mix(value, 3));
            conv = mix(conv, u64::from(token) + 7);
            running = mix(running, value);
            for back in 0..3 {
                let past = at.checked_sub(back).map_or(0, |i| u64::from(history[i]));
                seen = mix(seen, past);
            }
            if (at + 1).is_multiple_of(RATIO) {
                let block = words(self.rows(RAW, at + 1 - RATIO, RATIO, map));
                let pooled = block.into_iter().fold(5, mix);
                put(self.tail(POOLED, false, at / RATIO, 1, map), pooled);
            }
            if short {
                let kept = self.tail(AFTER_ROWS, false, 3 * row, 3, map);
                for (to, value) in kept.chunks_mut(8).zip([conv, running, seen]) {
                    put(to, value);
                }
            }
            if fails && row >= count / 2 {
                for (part, value) in [(CONV[1 - flip], conv), (RUNNING, running), (TOKENS, seen)] {
                    put(self.tail(part, false, 0, 1, map), value);
                }
                return Err(Error::Internal("the twin failed as asked".into()));
            }
            if step.want.contains(&(row as u32)) {
                let mut hash = [conv, running, seen].into_iter().fold(11, mix);
                hash = words(self.rows(ROWS, 0, at + 1, map))
                    .into_iter()
                    .fold(hash, mix);
                let blocks = (at + 1) / RATIO;
                hash = words(self.tail(POOLED, false, 0, blocks, map))
                    .into_iter()
                    .fold(hash, mix);
                self.digests.resize(first + chosen.len(), 0);
                self.digests.push(hash);
                chosen.push(self.pick(step.sampling.of(row), first + row, hash));
            }
        }
        for (part, value) in [(CONV[1 - flip], conv), (RUNNING, running), (TOKENS, seen)] {
            put(self.tail(part, false, 0, 1, map), value);
        }
        put(self.tail(ROWS, true, start % 8, 1, map), running);
        regs.insert(FLIP, [1 - flip as u64, 0, 0, 0, 0, 0]);
        let out: Vec<u8> = chosen.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.bytes(BufRef {
            id: BufId::Io(Io::Chosen),
            off: 4 * first as u64,
            len: out.len() as u64,
        })
        .copy_from_slice(&out);
        Ok(())
    }

    /// The token of `row` of the call: it depends on every value of the row's chain and on its draw.
    fn pick(&mut self, chain: Option<DeviceSampling>, row: usize, hash: u64) -> u32 {
        let mut hash = hash;
        if let Some(chain) = chain {
            let draw = self.bytes(BufRef {
                id: BufId::Io(Io::Uniforms),
                off: 8 * row as u64,
                len: 8,
            });
            hash = mix(hash, words(draw)[0]);
            hash = mix(hash, u64::from(chain.temperature.to_bits()));
            hash = mix(hash, chain.top_k as u64);
            hash = mix(hash, u64::from(chain.top_p.to_bits()));
            hash = mix(hash, u64::from(chain.min_p.to_bits()));
            hash = chain.banned().map(u64::from).fold(hash, mix);
        }
        (hash % self.vocab) as u32
    }

    fn regs_of(&self, slot: Option<usize>) -> Regs {
        self.regs
            .iter()
            .filter(|r| r.0 == slot)
            .map(|&(_, key, value)| (key, value))
            .collect()
    }

    fn alone(&mut self, step: &StepCx, history: &[u32], map: Map<'_>) -> Result<()> {
        let mut regs = self.regs_of(None);
        let r = self.sequence(step, 0, history, &mut regs, map);
        self.regs = regs.into_iter().map(|(k, v)| (None, k, v)).collect();
        r
    }
}

fn words(bytes: &[u8]) -> Vec<u64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b))
        .collect()
}

fn token_ids(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn put(to: &mut [u8], value: u64) {
    to.copy_from_slice(&value.to_le_bytes());
}

impl CallDev for Twin {
    fn fixed_kernels(&self) -> Option<String> {
        Some("twin".into())
    }
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        let row = self.vocab * 4;
        let digest = self.digests.get((b.off / row) as usize).copied();
        let memory = self.memory.entry(b.id).or_default();
        let (from, to) = (b.off as usize, (b.off + b.len) as usize);
        if memory.len() < to {
            memory.resize(to, 0);
        }
        let out = &mut memory[from..to];
        if let BufId::Val(..) = b.id {
            for (i, cell) in out.chunks_mut(4).enumerate() {
                let value = mix(digest.unwrap_or(0), i as u64) % 1_000_003;
                cell.copy_from_slice(&(value as f32).to_le_bytes());
            }
        }
        out
    }
    fn run(
        &mut self,
        step: StepCx,
        history: &[u32],
        _emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.alone(&step, history, &|b| Ok(b))
    }
    fn run_slot(
        &mut self,
        step: StepCx,
        history: &[u32],
        state: &dyn Fn(BufRef) -> Result<BufRef>,
        _emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.alone(&step, history, state)
    }
    fn batches(&self) -> bool {
        true
    }
    fn run_seqs(
        &mut self,
        step: StepCx,
        seqs: &[SeqRows],
        histories: &[&[u32]],
        _hints: &[Hint],
        state: &dyn Fn(usize, BufRef) -> Result<BufRef>,
        _emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.control.lock().unwrap().shared.push(seqs.len());
        let mut after = Vec::new();
        for (s, history) in seqs.iter().zip(histories) {
            let count = s.rows.len();
            let one = StepCx {
                nt: count,
                p0: s.pos0,
                want: (0..count as u32).collect(),
                sampling: step.sampling.narrowed(s.rows.clone()),
                ..step.clone()
            };
            let mut regs = self.regs_of(Some(s.slot));
            let map = |b| state(s.slot, b);
            self.sequence(&one, s.rows.start, history, &mut regs, &map)?;
            after.extend(regs.into_iter().map(|(k, v)| (Some(s.slot), k, v)));
        }
        self.regs = after;
        Ok(())
    }
    fn put_regs(&mut self, r: Vec<RegEntry>) {
        self.regs = r;
    }
    fn take_regs(&mut self) -> Vec<RegEntry> {
        std::mem::take(&mut self.regs)
    }
}

/// `model` (no call yet) on a twin.
pub fn on_twin(mut model: PlanModel, control: &Shared) -> PlanModel {
    use konyok_graph::DeviceDecode;
    let (vocab, context) = (model.n_vocab(), model.n_ctx());
    let window = model.seq().window();
    model.set_tails(tails());
    model.set_state(&decls(context), 1, window).unwrap();
    model.set_device(Box::new(Twin::new(vocab, context, control.clone())));
    model
}
