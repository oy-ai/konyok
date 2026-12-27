// SPDX-License-Identifier: Apache-2.0

//! W2-08: `plan::build` (uses W2-01, 02, 09).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{Plugin, Result};
use konyok_ir::kernel::{Encoder, KernelDecl, LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Kernel, Match, SelectCx};
use konyok_plan::plan::build;

/// A kernel whose `prepare` succeeds and declares nothing.
#[derive(Debug)]
struct Ok0(&'static TK);

impl Plugin for Ok0 {
    fn id(&self) -> &'static str {
        self.0.id
    }
}

impl Kernel for Ok0 {
    fn decl(&self) -> &'static KernelDecl {
        self.0.decl
    }
    fn guard(&self, _m: &Match, _cx: &SelectCx<'_>) -> bool {
        true
    }
    fn prepare(&self, _m: &Match, _ld: &mut LoadCx<'_>) -> Result<Prep> {
        Ok(Prep(Box::new(())))
    }
    fn run(&self, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
        self.0.run(m, p, cx)
    }
    fn emit(&self, m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
        self.0.emit(m, p, e)
    }
}

static OK_EMBED: Ok0 = Ok0(&K_EMBED);
static OK_NORM: Ok0 = Ok0(&K_NORM);

fn ok_step(k: &'static Ok0, id: u32) -> konyok_plan::Step {
    let mut s = step(&K_EMBED, &[id]);
    s.kernel = k;
    s
}

#[test]
fn one_prep_per_step_and_no_hints_no_arena() {
    let g = ffn();
    let mut x = ();
    let mut ld = LoadCx { g: &g, x: &mut x };
    let p = build(
        &g,
        vec![ok_step(&OK_EMBED, 0), ok_step(&OK_NORM, 1)],
        &mut ld,
        8,
        64,
    )
    .unwrap();
    assert_eq!(p.steps.len(), 2);
    assert_eq!(p.preps.len(), 2);
    assert!(p.decl.hints.is_empty());
    assert!(p.arena.bytes.is_empty());
    assert_eq!(p.bytes.arena, 0);
}

#[test]
fn failing_prepare_fails_the_build() {
    let g = ffn();
    let mut x = ();
    let mut ld = LoadCx { g: &g, x: &mut x };
    let e = err_text(build(
        &g,
        vec![ok_step(&OK_EMBED, 0), step(&K_NORM, &[1])],
        &mut ld,
        8,
        64,
    ));
    assert!(e.contains("test kernel"), "{e}");
}
