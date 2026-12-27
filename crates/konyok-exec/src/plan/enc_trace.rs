// SPDX-License-Identifier: Apache-2.0

//! Task W2-10 (H): an [`Encoder`] that records launches (oracle b, CPU only).

use konyok_core::Result;
use konyok_ir::kernel::{BufId, BufRef, Encoder, HostJob, Launch, PsoId, StepCx};
use std::collections::HashMap;

/// Records the [`Launch`]es of one call (a 0 in a grid: none); `write` and `host` are no-ops,
/// pipelines are numbered by first use of their entry, registers start at zero.
#[derive(Debug)]
pub struct TraceEnc {
    step: StepCx,
    only: Option<String>,
    /// [`Encoder::mute`]: launches are dropped (pipelines and registers still update).
    muted: bool,
    psos: Vec<String>,
    launches: Vec<Launch>,
    regs: HashMap<&'static str, [u64; 6]>,
    history: Vec<u32>,
}

impl TraceEnc {
    /// `only`: [`Encoder::only`].
    pub fn new(step: StepCx, only: Option<&str>) -> TraceEnc {
        TraceEnc {
            step,
            only: only.map(str::to_owned),
            muted: false,
            psos: Vec::new(),
            launches: Vec::new(),
            regs: HashMap::new(),
            history: Vec::new(),
        }
    }
    /// [`Encoder::history`] of the call.
    pub fn with_history(mut self, tokens: &[u32]) -> TraceEnc {
        self.history = tokens.to_vec();
        self
    }
    pub fn launches(&self) -> &[Launch] {
        &self.launches
    }
    /// The launches in the `trace_dispatch` JSONL format, buffers `b<n>` by first use of
    /// (id, offset).
    pub fn jsonl(&self) -> String {
        let mut ids: HashMap<(BufId, u64), usize> = HashMap::new();
        let mut out = String::new();
        for l in &self.launches {
            let bufs: Vec<String> = l
                .bufs
                .iter()
                .map(|b| {
                    let next = ids.len();
                    format!("\"b{}\"", ids.entry((b.id, b.off)).or_insert(next))
                })
                .collect();
            let params: Vec<String> = l.params.iter().map(|p| p.to_string()).collect();
            let [x, y, z] = l.grid;
            out += &format!(
                "{{\"name\":\"{}\",\"grid\":[{x},{y},{z}],\"threads\":{},\"params\":[{}],\"buffers\":[{}]}}\n",
                l.name,
                l.threads,
                params.join(", "),
                bufs.join(", ")
            );
        }
        out
    }

    fn pso_id(&mut self, entry: &str) -> PsoId {
        let i = match self.psos.iter().position(|e| e == entry) {
            Some(i) => i,
            None => {
                self.psos.push(entry.to_owned());
                self.psos.len() - 1
            }
        };
        i as PsoId
    }
}

impl Encoder for TraceEnc {
    fn step(&self) -> &StepCx {
        &self.step
    }
    fn pso(&mut self, entry: &str) -> Result<PsoId> {
        Ok(self.pso_id(entry))
    }
    fn pso_src(&mut self, entry: &str, _src: &str) -> Result<PsoId> {
        Ok(self.pso_id(entry))
    }
    fn launch(&mut self, l: Launch) {
        if !self.muted && !l.grid.contains(&0) {
            self.launches.push(l);
        }
    }
    fn write(&mut self, _to: BufRef, _bytes: &[u8]) -> Result<()> {
        Ok(())
    }
    fn commit(&mut self) {}
    fn barrier(&mut self) {}
    fn wait(&mut self, _ev: u8, _v: u64) {}
    fn signal(&mut self, _ev: u8, _v: u64) {}
    fn host(&mut self, _job: HostJob) -> Result<()> {
        Ok(())
    }
    fn regs(&mut self, key: &'static str) -> &mut [u64; 6] {
        self.regs.entry(key).or_insert([0; 6])
    }
    fn history(&self) -> &[u32] {
        &self.history
    }
    fn only(&self) -> Option<&str> {
        self.only.as_deref()
    }
    fn mute(&mut self, on: bool) {
        self.muted = on;
    }
    fn tap(
        &mut self,
        _base: &str,
        _layer: i32,
        _b: BufRef,
        _ne0: usize,
        _rows: usize,
    ) -> Result<()> {
        Ok(())
    }
}
