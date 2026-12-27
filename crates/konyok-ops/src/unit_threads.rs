// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `for thread in logical_threads(unit, threads, units)`: the logical threads one unit of a cube
//! runs. A kernel's partial sums belong to its `threads` logical threads, so their number and
//! order, and with them the bits of the result, do not depend on how many units a device gives a
//! cube. With a unit per thread (every GPU) the body is expanded once, in place, for the unit's own
//! thread: the generated code is that of a kernel without the loop. With fewer units (one on the
//! CubeCL CPU runtime, where a unit is a thread that spins at every barrier) each unit runs the
//! threads `unit, unit + units, ..` in turn.
//!
//! A value a thread keeps in a register across a barrier has to go through shared memory in the
//! second form: a unit has one register for all of its threads.

use konyok_backend::cubecl;

use cubecl::ir::Scope;
use cubecl::prelude::*;

/// The threads of one unit, for a `for` loop in a kernel.
#[derive(Debug)]
pub struct LogicalThreads {
    unit: NativeExpand<usize>,
    threads: usize,
    units: usize,
}

impl Iterable for LogicalThreads {
    type Item = NativeExpand<usize>;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        if self.units == self.threads {
            return body(scope, self.unit);
        }
        let (end, step) = (self.threads.into(), self.units.into());
        range_stepped::expand::<usize>(scope, self.unit, end, step).expand(scope, body);
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand(scope, body);
    }
}

/// The logical threads of `unit` (see the module docs), on the host.
pub fn logical_threads(unit: usize, threads: usize, units: usize) -> impl Iterator<Item = usize> {
    (unit..threads).step_by(units)
}

/// What `#[cube]` calls for [`logical_threads()`].
pub mod logical_threads {
    use super::{LogicalThreads, NativeExpand, Scope};

    /// `threads` and `units` are comptime.
    pub fn expand(
        _scope: &Scope,
        unit: NativeExpand<usize>,
        threads: usize,
        units: usize,
    ) -> LogicalThreads {
        LogicalThreads {
            unit,
            threads,
            units,
        }
    }
}
