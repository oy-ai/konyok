// SPDX-License-Identifier: Apache-2.0

//! Task M4-E04 (H): the dry trace of a plan. An `Encoder` that records instead of launching: per
//! `Launch`, `LaunchRegistry::get(name).describe(params, caps)` (`None` → `Error::Unsupported`
//! naming the launcher), sizes from the `BufRef`s; one `ltrace::Rec` per launch, in emit order
//! (`super::emit`). Accept `cargo test --features konyok-backend/cube-cpu -p konyok-exec --test emit_trace
//! -- dry_unit`.
//!

use konyok_backend::devcaps::DevCaps;
use konyok_backend::ltrace::Rec;
use konyok_core::{Error, Result};
use konyok_ir::kernel::{BufRef, Encoder, HostJob, Launch, PsoId, RowChains, StepCx};
use konyok_kernel::launch::LaunchRegistry;
use konyok_plan::plan::Plan;
use std::collections::HashMap;

/// The recording [`Encoder`] of [`dry`]: one [`Rec`] per launch, in emit order, and the first
/// error (a `launch` cannot fail its caller). Islands record no dispatches.
struct DryEnc<'a> {
    caps: &'a DevCaps,
    step: StepCx,
    /// The `pso` table: launcher ids by first use.
    psos: Vec<String>,
    recs: Vec<Rec>,
    regs: HashMap<&'static str, [u64; 6]>,
    err: Option<Error>,
}

impl DryEnc<'_> {
    /// The index of `entry` in the `pso` table; an id no launcher owns is `Unsupported`.
    fn pso_id(&mut self, entry: &str) -> Result<PsoId> {
        if let Some(i) = self.psos.iter().position(|e| e == entry) {
            return Ok(i as PsoId);
        }
        if entry != super::island::ISLAND && LaunchRegistry::get(entry).is_none() {
            return Err(Error::Unsupported(format!("no launcher {entry:?}")));
        }
        self.psos.push(entry.to_owned());
        Ok((self.psos.len() - 1) as PsoId)
    }

    fn keep(&mut self, e: Error) {
        self.err.get_or_insert(e);
    }
}

impl Encoder for DryEnc<'_> {
    fn step(&self) -> &StepCx {
        &self.step
    }
    fn pso(&mut self, entry: &str) -> Result<PsoId> {
        self.pso_id(entry)
    }
    fn pso_src(&mut self, entry: &str, _src: &str) -> Result<PsoId> {
        self.pso_id(entry)
    }
    fn launch(&mut self, l: Launch) {
        if l.grid.contains(&0) {
            return;
        }
        let mut a = Vec::with_capacity(l.params.len());
        for &p in &l.params {
            match u32::try_from(p) {
                Ok(v) => a.push(v),
                Err(_) => {
                    self.keep(Error::Format(format!(
                        "launcher {}: param {p} does not fit u32",
                        l.name
                    )));
                    return;
                }
            }
        }
        let d = if l.name == super::island::ISLAND {
            Vec::new()
        } else {
            let Some(launcher) = LaunchRegistry::get(&l.name) else {
                self.keep(Error::Unsupported(format!("no launcher {:?}", l.name)));
                return;
            };
            match launcher.describe(&a, self.caps) {
                Some(d) => d,
                None => {
                    self.keep(Error::Unsupported(format!(
                        "launcher {:?} refuses args {a:?}",
                        l.name
                    )));
                    return;
                }
            }
        };
        self.recs.push(Rec { w: l.name, a, d });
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

/// The launches `plan` issues on `caps`, as the launch recorder would record them (a call of one
/// row: [`dry_rows`] with `nt = 1`).
pub fn dry(plan: &Plan, caps: &DevCaps) -> Result<Vec<Rec>> {
    dry_rows(plan, caps, 1)
}

/// [`dry`] for a call of `nt` rows (`StepCx::nt` and `max_t`): a rule whose launch args carry
/// the step's rows (a prefill chunk's `rows`, `tokens`) records them as a recorded call of `nt`
/// rows would.
pub fn dry_rows(plan: &Plan, caps: &DevCaps, nt: usize) -> Result<Vec<Rec>> {
    let mut enc = DryEnc {
        caps,
        step: StepCx {
            class: plan.class,
            nt,
            p0: 0,
            max_t: nt,
            max_ctx: 0,
            want: Default::default(),
            sampling: RowChains::default(),
            drafts: false,
            fast: false,
            pipe: None,
            prefix: "",
        },
        psos: Vec::new(),
        recs: Vec::new(),
        regs: HashMap::new(),
        err: None,
    };
    super::emit(plan, &mut enc)?;
    if let Some(e) = enc.err {
        return Err(e);
    }
    Ok(enc.recs)
}
