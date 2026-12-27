// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file). A call class: what one forward call looks like to
//! the planner; each class gets its own tiling (decode, verify, prefill, taps, batches, replay).

/// Rows of the call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TBucket {
    One,
    /// 2..=8 (verify).
    Few,
    Many,
}

/// Sequences in the call. A `Many` call holds decode and verify rows only (`TBucket::One` /
/// `Few`; total rows <= 8): a prefill chunk runs alone, because kernels choose their algorithm by
/// the call's total rows (GEMV vs GEMM, decode vs chunked GDN) and a row's bits must not depend on
/// the rows beside it ( §5, the bit-identity rule).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SeqBucket {
    One,
    Many,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CallClass {
    pub t: TBucket,
    pub seqs: SeqBucket,
    /// Activation taps requested.
    pub tapped: bool,
    /// LoRA adapters active.
    pub adapters: bool,
    /// Speculative chain (draft rows verified in one call).
    pub chain: bool,
    /// Recorded for replay (CUDA graphs, Metal plans).
    pub replay: bool,
}
