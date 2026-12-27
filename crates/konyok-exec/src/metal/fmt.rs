// SPDX-License-Identifier: Apache-2.0

//! Task W1-08 (H): GEMV weight formats (`ds:metal/msl.rs:12–53`).

use konyok_quant::cube::kq::KqFmt;

/// GEMV simdgroups per threadgroup for non-K-split bodies.
pub const NSG: usize = 2;
/// GEMV simdgroups per threadgroup for the K-split Q8_0 body.
pub const NSG_KS: usize = 4;

/// A GEMV weight format: a `KqFmt` of konyok-quant or BF16.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fmt {
    Kq(KqFmt),
    Bf16,
}

impl Fmt {
    pub fn of_ggml(ty: u32) -> Option<Fmt> {
        if ty == 30 {
            return Some(Fmt::Bf16);
        }
        KqFmt::from_ggml(ty).map(Fmt::Kq)
    }
    pub fn tag(self) -> &'static str {
        match self {
            Fmt::Kq(f) => f.tag(),
            Fmt::Bf16 => "bf16",
        }
    }
    pub fn nr(self) -> usize {
        match self {
            Fmt::Kq(f) => f.nr(),
            Fmt::Bf16 => 2,
        }
    }
    /// K split over the simdgroups (Q8_0's llama.cpp layout) in standalone GEMVs.
    pub fn ksplit(self) -> bool {
        matches!(self, Fmt::Kq(f) if f.ksplit())
    }
    /// Threadgroups for `rows` rows in a standalone GEMV.
    pub fn tiles(self, rows: usize) -> usize {
        if self.ksplit() {
            rows.div_ceil(self.nr())
        } else {
            rows.div_ceil(self.nr() * NSG)
        }
    }
    pub fn threads(self) -> usize {
        32 * if self.ksplit() { NSG_KS } else { NSG }
    }
}
