// SPDX-License-Identifier: Apache-2.0

//! A host twin of the device for the MTP head's passes: it picks tokens by a hash of everything
//! before them; its head reads from the launches which trunk rows and tokens a pass takes, so a pass
//! over another row, position or slot drafts something else, and the host cannot read a chain that
//! has not run.

#[path = "m3.rs"]
mod m3;
#[path = "plugged.rs"]
mod plugged;

use konyok_core::{Error, Result};
use konyok_exec::plan::cx::PlanLoad;
use konyok_exec::plan::device::{CallDev, Hint};
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_exec::plan::opts::{Drafter, Opts};
use konyok_exec::plan::run::PlanModel;
use konyok_graph::DeviceDecode;
use konyok_ir::kernel::{BufId, BufRef, Encoder, HostJob, Io, Launch, PsoId, StepCx};
use konyok_ir::ty::SeqRows;
use konyok_plan::plan::Plan;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// What the twin saw and is asked.
#[derive(Debug, Default)]
pub struct Seen {
    /// Times the host waited for the device.
    pub waits: usize,
    /// Passes of the head that draft.
    pub alone: usize,
    /// The rows of each of them.
    pub widths: Vec<usize>,
    /// Per slot and position: the token the head's state holds the position's trunk row with. What a
    /// draft's own guess wrote there does not count.
    pub state: BTreeMap<(usize, usize), u32>,
    /// The rows of each pass that only fills the state.
    pub fills: Vec<usize>,
    /// The next pass of the head cannot be encoded.
    pub head_fails: bool,
    /// The next chain fails on the device.
    pub chain_fails: bool,
}

#[derive(Debug)]
struct Twin {
    memory: HashMap<BufId, Vec<u8>>,
    /// Per row of the last forward: the tokens up to it.
    trunk: Vec<Vec<u32>>,
    /// Per row the head's last pass left for the next one: the tokens up to it.
    kept: Vec<Vec<u32>>,
    /// The part whose plan the next call runs (0: the model).
    part: usize,
    chained: bool,
    /// A call of the open chain is encoded: its inputs and results are the device's.
    pending: bool,
    chains: bool,
    seen: Arc<Mutex<Seen>>,
}

/// The token after `text`.
pub fn next(text: &[u32]) -> u32 {
    let hash = text.iter().fold(7u64, |hash, &token| {
        (hash ^ u64::from(token))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(29)
    });
    (hash % 30_000) as u32
}

/// The head's guess of the token after `text`: right but for every third position.
pub fn guess(text: &[u32]) -> u32 {
    next(text) + u32::from(text.len().is_multiple_of(3))
}

impl Twin {
    fn at(&mut self, range: BufRef) -> &mut [u8] {
        let buffer = self.memory.entry(range.id).or_default();
        let end = (range.off + range.len) as usize;
        if buffer.len() < end {
            buffer.resize(end, 0);
        }
        &mut buffer[range.off as usize..end]
    }
    fn ran(&mut self) {
        self.pending = self.chained;
        if !self.chained {
            self.seen.lock().unwrap().waits += 1;
        }
    }
    /// A forward of `rows`, whose trunk rows go to row `first` and on; `Io::Chosen` holds the picks of
    /// the rows from `wanted` on.
    fn forward(&mut self, rows: impl Iterator<Item = Vec<u32>>, wanted: usize, first: usize) {
        self.trunk.resize(first, Vec::new());
        self.trunk.extend(rows);
        let chosen: Vec<u8> = self.trunk[first + wanted..]
            .iter()
            .flat_map(|text| next(text).to_le_bytes())
            .collect();
        let rows = BufRef {
            id: BufId::Io(Io::Chosen),
            off: 0,
            len: chosen.len() as u64,
        };
        self.at(rows).copy_from_slice(&chosen);
    }
    /// A pass of the head whose rows are of these slots and `positions`, as its launches say.
    fn head(&mut self, launches: &[Launch], rows: &[(usize, usize)]) -> Result<()> {
        let positions: Vec<usize> = rows.iter().map(|row| row.1).collect();
        let find = |name: &str| launches.iter().find(|launch| launch.name == name);
        let (stage, embed) = (find("mtp_stage").unwrap(), find("mtp_embed").unwrap());
        let tokens = embed.bufs[1];
        {
            let mut seen = self.seen.lock().unwrap();
            if std::mem::take(&mut seen.head_fails) {
                return Err(Error::Internal("the pass is refused as asked".into()));
            }
            if find("mtp_argmax").is_none() {
                seen.fills.push(positions.len());
            } else {
                seen.alone += 1;
                seen.widths.push(positions.len());
            }
        }
        let keep = find("mtp_keep_r");
        let row_bytes = stage.params[0] * stage.params[1] * 4;
        let first = (stage.bufs[1].off / row_bytes) as usize;
        let guessed = find("gather_rows").is_none()
            && keep.is_some_and(|keep| keep.bufs[1].id == stage.bufs[1].id);
        let from: Vec<Vec<u32>> = match (find("gather_rows"), keep) {
            (Some(gather), _) => gather.params[1..]
                .iter()
                .map(|&row| self.trunk[row as usize].clone())
                .collect(),
            (None, Some(keep)) if keep.bufs[1].id == stage.bufs[1].id => self.kept.clone(),
            _ => self.trunk[first..].to_vec(),
        };
        for (row, &(slot, position)) in rows.iter().enumerate() {
            assert_eq!(from[row].len(), position + 1, "the row of another position");
            let token = self.at(BufRef {
                off: tokens.off + 4 * row as u64,
                len: 4,
                ..tokens
            });
            let token = u32::from_le_bytes(token.try_into().unwrap());
            let state = &mut self.seen.lock().unwrap().state;
            if guessed {
                state.remove(&(slot, position));
            } else {
                state.insert((slot, position), token);
            }
        }
        let Some(picks) = find("mtp_argmax") else {
            return Ok(());
        };
        assert_eq!(picks.bufs[1].len, 4 * u64::from(picks.grid[0]));
        let skipped = positions.len() - picks.grid[0] as usize;
        let mut left = Vec::new();
        for (pick, row) in (skipped..positions.len()).enumerate() {
            let place = |range: BufRef, at: usize| BufRef {
                off: range.off + 4 * at as u64,
                len: 4,
                ..range
            };
            let token = self.at(place(tokens, row));
            let token = u32::from_le_bytes(token.try_into().unwrap());
            let mut text = from[row].clone();
            text.push(token);
            let draft = place(picks.bufs[1], pick);
            self.at(draft).copy_from_slice(&guess(&text).to_le_bytes());
            left.push(text);
        }
        if keep.is_some() {
            self.kept = left;
        }
        Ok(())
    }
}

/// The encoder of a call over several slots: the launches as [`TraceEnc`] keeps them.
struct Shared {
    trace: TraceEnc,
    whole: StepCx,
    current: StepCx,
    focused: Option<usize>,
    seqs: Vec<SeqRows>,
    texts: Vec<Vec<u32>>,
}

impl Shared {
    fn new(step: StepCx, seqs: &[SeqRows], histories: &[&[u32]]) -> Shared {
        Shared {
            trace: TraceEnc::new(step.clone(), None),
            current: step.clone(),
            whole: step,
            focused: None,
            seqs: seqs.to_vec(),
            texts: histories.iter().map(|text| text.to_vec()).collect(),
        }
    }
}

impl Encoder for Shared {
    fn step(&self) -> &StepCx {
        &self.current
    }
    fn pso(&mut self, entry: &str) -> Result<PsoId> {
        self.trace.pso(entry)
    }
    fn pso_src(&mut self, entry: &str, source: &str) -> Result<PsoId> {
        self.trace.pso_src(entry, source)
    }
    fn launch(&mut self, launch: Launch) {
        self.trace.launch(launch);
    }
    fn write(&mut self, to: BufRef, data: &[u8]) -> Result<()> {
        self.trace.write(to, data)
    }
    fn commit(&mut self) {}
    fn barrier(&mut self) {}
    fn wait(&mut self, _event: u8, _value: u64) {}
    fn signal(&mut self, _event: u8, _value: u64) {}
    fn host(&mut self, _job: HostJob) -> Result<()> {
        panic!("a host island in a pass of the head");
    }
    fn regs(&mut self, key: &'static str) -> &mut [u64; 6] {
        self.trace.regs(key)
    }
    fn tap(&mut self, _: &str, _: i32, _: BufRef, _: usize, _: usize) -> Result<()> {
        Ok(())
    }
    fn history(&self) -> &[u32] {
        &self.texts[self.focused.unwrap_or(0)]
    }
    fn seqs(&self) -> &[SeqRows] {
        &self.seqs
    }
    fn focus(&mut self, place: Option<usize>) -> Result<()> {
        self.focused = place;
        self.current = self.whole.clone();
        if let Some(place) = place {
            self.current.nt = self.seqs[place].rows.len();
            self.current.p0 = self.seqs[place].pos0;
        }
        Ok(())
    }
    fn state_delta(&mut self, _state: BufRef) -> Option<u64> {
        let slot = self.focused.map_or(0, |place| self.seqs[place].slot);
        Some(4096 * slot as u64)
    }
}

impl CallDev for Twin {
    fn bytes(&mut self, range: BufRef) -> &mut [u8] {
        assert!(!self.pending, "the host reads {range:?} of an open chain");
        self.at(range)
    }
    fn run(
        &mut self,
        step: StepCx,
        history: &[u32],
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.run_slot(step, history, &|range| Ok(range), emit)
    }
    fn run_slot(
        &mut self,
        step: StepCx,
        history: &[u32],
        state: &dyn Fn(BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        let mut trace = TraceEnc::new(step.clone(), None).with_history(history);
        emit(&mut trace)?;
        self.ran();
        if self.part > 0 {
            let slot = slot_of(history);
            let mut ranges = trace.launches().iter().flat_map(|launch| &launch.bufs);
            if let Some(range) = ranges.find(|range| matches!(range.id, BufId::State(..))) {
                state(*range)?;
            }
            let rows: Vec<_> = (step.p0..step.p0 + step.nt).map(|at| (slot, at)).collect();
            return self.head(trace.launches(), &rows);
        }
        let last = step.want.iter().next().copied().unwrap_or(0) as usize;
        let rows = (0..step.nt).map(|row| history[..step.p0 + row + 1].to_vec());
        let keep = trace
            .launches()
            .iter()
            .find(|launch| launch.name == "mtp_keep_h");
        let row = |keep: &Launch| keep.bufs[1].off / (keep.params[0] * 4 / step.nt as u64);
        self.forward(rows, last, keep.map_or(0, row) as usize);
        Ok(())
    }
    fn batches(&self) -> bool {
        true
    }
    fn wants_plans(&self) -> bool {
        true
    }
    fn prepare(&mut self, part: usize, _plan: &Plan, _load: &PlanLoad) -> Result<()> {
        self.part = part;
        Ok(())
    }
    fn select_part(&mut self, part: usize) {
        self.part = part;
    }
    fn run_seqs(
        &mut self,
        step: StepCx,
        seqs: &[SeqRows],
        histories: &[&[u32]],
        _hints: &[Hint],
        state: &dyn Fn(usize, BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        if self.part > 0 {
            let mut shared = Shared::new(step, seqs, histories);
            emit(&mut shared)?;
            self.ran();
            for launch in shared.trace.launches() {
                for range in &launch.bufs {
                    if matches!(range.id, BufId::State(..)) {
                        state(seqs[0].slot, *range)?;
                    }
                }
            }
            let rows: Vec<_> = seqs
                .iter()
                .flat_map(|seq| (0..seq.rows.len()).map(|row| (seq.slot, seq.pos0 + row)))
                .collect();
            return self.head(shared.trace.launches(), &rows);
        }
        self.ran();
        let rows = seqs.iter().zip(histories).flat_map(|(seq, history)| {
            (0..seq.rows.len()).map(|row| history[..seq.pos0 + row + 1].to_vec())
        });
        self.forward(rows, 0, 0);
        Ok(())
    }
    fn chain_begin(&mut self) -> Result<bool> {
        self.chained = self.chains;
        Ok(self.chains)
    }
    fn chain_end(&mut self) -> Result<()> {
        (self.chained, self.pending) = (false, false);
        let mut seen = self.seen.lock().unwrap();
        seen.waits += 1;
        match std::mem::take(&mut seen.chain_fails) {
            true => Err(Error::Internal("the chain failed as asked".into())),
            false => Ok(()),
        }
    }
}

/// The prompt of `slot`: other tokens than the others', and another length than its neighbours'.
pub fn prompt(slot: usize) -> Vec<u32> {
    (0..17 + 5 * (slot as u32 % 9))
        .map(|token| 100 + 40 * slot as u32 + token)
        .collect()
}

/// The slot of a text that starts with a [`prompt`].
fn slot_of(text: &[u32]) -> usize {
    (text[0] as usize - 100) / 40
}

/// Every slot after its [`prompt`]; with `drafts` their requests say before it that they will draft.
pub fn prompted(slots: usize, chains: bool, drafts: bool) -> (PlanModel, Arc<Mutex<Seen>>) {
    let source = plugged::header();
    let options = Opts {
        n_ctx: 512,
        ubatch: 64,
        slots,
        mtp: true,
        drafter: Drafter::Model,
        draft_max: Some(3),
        pool_ctx: slots * 512,
        ..Opts::default()
    };
    let resolved = m3::resolve("qwen4exp", source.as_ref());
    let mut model = PlanModel::load(resolved, source, options).unwrap();
    let seen = Arc::new(Mutex::new(Seen::default()));
    model.set_device(Box::new(Twin {
        memory: HashMap::new(),
        trunk: Vec::new(),
        kept: Vec::new(),
        part: 0,
        chained: false,
        pending: false,
        chains,
        seen: seen.clone(),
    }));
    for slot in 0..slots {
        model.select(slot).unwrap();
        model.will_draft(drafts);
        model.prefill(&prompt(slot), None, true, None, &[]).unwrap();
    }
    (model, seen)
}

pub fn greedy(text: &[u32], start: usize) -> bool {
    (start..text.len()).all(|end| text[end] == next(&text[..end]))
}

/// The next of a fixed run of pseudo-random numbers below `below`.
pub fn dice(state: &mut u64, below: usize) -> usize {
    *state = state
        .wrapping_mul(0x5851_f42d_4c95_7f2d)
        .wrapping_add(0x1405_7b7e_f767_814f);
    (*state >> 33) as usize % below
}
