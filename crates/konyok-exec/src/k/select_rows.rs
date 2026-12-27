// SPDX-License-Identifier: Apache-2.0

//! Task K15 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `select_rows` → `x.select(0, out_rows)` (`model.rs:699–708`); the input itself when every row is
//! kept.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_select_rows` passes; the declarations and `guard` stay. Work through
//! `crate::eager::cx::{parts, loader}`.

use crate::eager::prelude::*;
use burn::tensor::Int;

eager_kernels! {
    K_SELECT_ROWS = "k_select_rows", single("select_rows", 1), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = (k, m, ld);
    Ok(Prep(Box::new(())))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = (k, p);
    let mut pa = parts(cx)?;
    let n = node(pa.g, m.root)?;
    let x = pa.input(n, 0)?.clone();
    let rows = pa.out_rows;
    let t = x.rows();
    let out = if rows.len() == t {
        x
    } else {
        if let Some(&r) = rows.iter().find(|&&r| r >= t) {
            return Err(Error::Internal(format!("select_rows: row {r} of {t}")));
        }
        let idx: Vec<i32> = rows
            .iter()
            .map(|&r| i32::try_from(r))
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| Error::InvalidInput("select_rows: too many rows".into()))?;
        let pick = |dev: &burn::tensor::Device| {
            Tensor::<1, Int>::from_data(TensorData::new(idx.clone(), [idx.len()]), dev)
        };
        match &x {
            Dyn::A2(a) => Dyn::A2(a.clone().select(0, pick(&a.device()))),
            Dyn::A3(a) => Dyn::A3(a.clone().select(0, pick(&a.device()))),
            _ => {
                return Err(Error::Internal(
                    "select_rows: input is not an activation".into(),
                ));
            }
        }
    };
    pa.output(n, 0, out)?;
    Ok(Ran::Done)
}
