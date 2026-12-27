// SPDX-License-Identifier: Apache-2.0

//! Task W2-04 (H): a plan against its `plan.lock`.

use crate::plan::Plan;
use konyok_core::Result;
use konyok_ir::Graph;

/// W2-04. Ok when `text` equals `lock::text(p, g)`; else the error names the first differing
/// step (`step <i>`, 0-based).
pub fn check(text: &str, p: &Plan, g: &Graph) -> Result<()> {
    let own = crate::lock::text(p, g);
    if text == own {
        return Ok(());
    }
    let got: Vec<&str> = text.split_inclusive('\n').collect();
    let want: Vec<&str> = own.split_inclusive('\n').collect();
    let i = (0..got.len().max(want.len()))
        .find(|&i| got.get(i) != want.get(i))
        .unwrap_or(0);
    Err(konyok_core::Error::InvalidInput(format!(
        "plan.lock differs from the plan at step {i}"
    )))
}
