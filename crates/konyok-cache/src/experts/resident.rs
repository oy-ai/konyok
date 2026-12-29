// SPDX-License-Identifier: Apache-2.0

//! Routed expert ids turned into the slot ids that hold them.

use std::collections::BTreeSet;

use konyok_core::{Error, Result};

use super::bank::{ABSENT, BankBackend, ExpertBank};

/// The slot of every id of `experts` of one layer, in input order; the slots hold until the
/// next [`ExpertBank::demand`] or [`ExpertBank::prefetch`] of the same layer. Each distinct id
/// is demanded once, in ascending order; an empty input gives an empty output and touches
/// nothing, a negative id or more distinct ids than the layer has slots is
/// [`Error::InvalidInput`], and an id still [`ABSENT`] after the demand is [`Error::Internal`].
pub fn resident_slots<Backend: BankBackend>(
    bank: &ExpertBank<Backend>,
    layer: usize,
    experts: &[i32],
) -> Result<Vec<i32>> {
    if experts.is_empty() {
        return Ok(Vec::new());
    }
    for expert in experts {
        if *expert < 0 {
            return Err(Error::InvalidInput(format!(
                "expert id {expert} is negative"
            )));
        }
    }
    let distinct: Vec<u32> = experts
        .iter()
        .map(|expert| *expert as u32)
        .collect::<BTreeSet<u32>>()
        .into_iter()
        .collect();
    let slots = bank.slot_count(layer)?;
    if distinct.len() > slots {
        return Err(Error::InvalidInput(format!(
            "{} distinct experts do not fit the {} slots of layer {layer}",
            distinct.len(),
            slots
        )));
    }
    let demand = bank.demand(layer, &distinct)?;
    bank.join(&demand.loading)?;
    let remap = bank.remap(layer)?;
    experts
        .iter()
        .map(|expert| {
            remap
                .get(*expert as usize)
                .copied()
                .filter(|slot| *slot != ABSENT)
                .map(|slot| slot as i32)
                .ok_or_else(|| Error::Internal(format!("expert {expert} is still absent")))
        })
        .collect()
}
