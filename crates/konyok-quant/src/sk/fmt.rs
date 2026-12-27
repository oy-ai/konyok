// SPDX-License-Identifier: Apache-2.0

//! The format axis of the kernels (`docs/rfc/kernel-axes.md` §2): one zero-sized type per weight
//! format implements [`Fmt`], an op is one `#[cube]` template generic over it, and
//! [`for_each_fmt!`](crate::for_each_fmt) picks the monomorphised launch on the host once.
//!
//! What CubeCL 0.11 can express, and so the form of the trait:
//! - associated consts work in a `#[cube]` body (`comptime![F::QK]`), so the geometry is consts and
//!   there is no `FmtInfo` struct;
//! - default methods do not: `#[cube]` on a trait declares each `__expand_<method>` without a body.
//!   The trait is therefore written with both signatures per method (`cube_method!`), the default
//!   of either being a free `#[cube]` fn; a format still implements it with a plain `#[cube] impl`.
//!
//! What a format must say is the geometry, [`Fmt::load`] and [`Fmt::decode`]. The other methods have
//! defaults over those two, equal to them in value; a format overrides one where its own body is
//! measured faster, and every op that uses the method gets it.

use super::{RAW, bb_of, dc16, ld16, name_of, qk_of, tab_of};
use crate::cube::kernels::F4;
use cubecl::ExpandType;
use cubecl::prelude::{ComptimeOption, *};
use half::f16;
use konyok_backend::cubecl;

/// Two little-endian words of a grid table: an entry of eight bytes.
pub type U2 = Vector<u32, Const<2>>;

/// One method of a `#[cube]` trait in both forms CubeCL calls: `name` (the host signature) and
/// `__expand_name` (the IR expansion), with the free `#[cube]` fn after `=` as the default of both.
/// An argument is `name: [reference] type`.
macro_rules! cube_method {
    ($(#[$doc:meta])* $name:ident, $expand:ident(
        $($arg:ident: [$($by:tt)*] $ty:ty),* $(,)?
    ) $(-> $ret:ty)?;) => {
        $(#[$doc])*
        fn $name($($arg: $($by)* $ty),*) $(-> $ret)?;
        /// The IR expansion of the method before it.
        fn $expand(scope: &Scope, $($arg: $($by)* ExpandType<$ty>),*) $(-> ExpandType<$ret>)?;
    };
    ($(#[$doc:meta])* $name:ident, $expand:ident(
        $($arg:ident: [$($by:tt)*] $ty:ty),* $(,)?
    ) $(-> $ret:ty)? = $default:ident $(::<$format:ty>)?;) => {
        $(#[$doc])*
        fn $name($($arg: $($by)* $ty),*) $(-> $ret)? {
            $default$(::<$format>)?($($arg),*)
        }
        /// The IR expansion of the method before it.
        fn $expand(scope: &Scope, $($arg: $($by)* ExpandType<$ty>),*) $(-> ExpandType<$ret>)? {
            $default::expand$(::<$format>)?(scope, $($arg),*)
        }
    };
}

/// The grid table of a format as [`Fmt::dot_unit`] reads it. What the op did not bind or stage is
/// `None` at compile time and costs nothing; a format with 8-value entries reads them as pairs.
#[derive(CubeType)]
pub struct Grid<'a> {
    /// The `tab` of [`Fmt::load`].
    pub words: &'a Tensor<i32>,
    /// The same table in two-word vectors.
    pub pairs: ComptimeOption<&'a Tensor<U2>>,
    /// The cube's copy of `words` in shared memory.
    pub staged_words: ComptimeOption<&'a Shared<[u32]>>,
    /// The cube's copy of `pairs` in shared memory.
    pub staged_pairs: ComptimeOption<&'a Shared<[U2]>>,
}

#[cube]
impl<'a> Grid<'a> {
    /// The table where the op has it. A kernel gives a staged copy a knob turns on as
    /// `if comptime![knob] { ComptimeOption::new_Some(&copy) } else { ComptimeOption::new_None() }`.
    pub fn new(
        words: &'a Tensor<i32>,
        pairs: ComptimeOption<&'a Tensor<U2>>,
        staged_words: ComptimeOption<&'a Shared<[u32]>>,
        staged_pairs: ComptimeOption<&'a Shared<[U2]>>,
    ) -> Grid<'a> {
        Grid::<'a> { words, pairs, staged_words, staged_pairs }
    }

    /// The table as the words of [`Fmt::load`], read from global memory.
    pub fn of_words(words: &'a Tensor<i32>) -> Grid<'a> {
        Grid::new(
            words,
            ComptimeOption::new_None(),
            ComptimeOption::new_None(),
            ComptimeOption::new_None(),
        )
    }
}

impl std::fmt::Debug for Grid<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grid").finish_non_exhaustive()
    }
}

impl std::fmt::Debug for GridExpand<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GridExpand").finish_non_exhaustive()
    }
}

/// How to read a weight format, in 16-value units: the unit `kb` (a multiple of 16) of the block at
/// byte `b` of the packed words `w` (two guard words after the last block).
pub trait Fmt: Sized + 'static + Send + Sync {
    /// The quant-format plugin id (`konyok_quant::QuantRegistry`).
    const NAME: &'static str;
    /// Values per block.
    const QK: usize;
    /// Bytes per block.
    const BB: usize;
    /// The byte alignment of every block of a weight, at most 16 (a four-word load): 2 for the
    /// 34-byte Q8_0 block, 16 for the 144-byte Q4_K one.
    const ALIGN: usize = 1 << if Self::BB.trailing_zeros() < 4 { Self::BB.trailing_zeros() } else { 4 };
    /// The grid table the format reads through `tab`, uploaded once; without one, any tensor binds.
    const TAB: Option<fn() -> Vec<i32>> = None;
    /// Words of one entry of the table: 2 reads it as the pairs of a [`Grid`].
    const ENTRY_WORDS: usize = 1;
    /// Values per [`Fmt::dot_unit`] step: a multiple of 16 that divides `QK`.
    const STEP: usize = 16;
    /// [`Fmt::unit_codes`] are integers in `-128..=127`, so the op may take [`Fmt::unit_packed`].
    const INT_DOT: bool = false;
    /// The `m` of [`Fmt::unit_scale`] may be other than zero, so an op also sums the activations.
    const SHIFTED: bool = true;

    cube_method! {
        /// The global reads of a unit into `raw[o .. o + RAW]`.
        load, __expand_load(w: [&] Tensor<i32>, tab: [&] Tensor<i32>, b: [] usize, kb: [] usize, raw: [&mut] Array<u32>, o: [] usize);
    }
    cube_method! {
        /// The 16 values of the unit [`Fmt::load`] read: the reference semantics of the format, bit-equal
        /// to `QuantFormat::decode_block`.
        decode, __expand_decode(raw: [&] Array<u32>, tab: [&] Tensor<i32>, o: [] usize, kb: [] usize, v: [&mut] Array<f32>);
    }
    cube_method! {
        /// `(d, m)` of the unit: its values are `d * code - m` over [`Fmt::unit_codes`], bit-equal to
        /// [`Fmt::decode`] except that a GPU may lose the sign of a zero, so an op can sum `code * x`
        /// first. Overridden together with the codes.
        unit_scale, __expand_unit_scale(raw: [&] Array<u32>, o: [] usize, kb: [] usize) -> (f32, f32) = scale_one;
    }
    cube_method! {
        /// The 16 codes of the unit.
        unit_codes, __expand_unit_codes(raw: [&] Array<u32>, tab: [&] Tensor<i32>, o: [] usize, kb: [] usize, c: [&mut] Array<f32>) = values_as_codes::<Self>;
    }
    cube_method! {
        /// The codes of an `INT_DOT` format as four words of four signed bytes, code `4q + e` in byte
        /// `e` of `q[q]`: the operand of a 4-way int8 dot or an int8 matrix tile.
        unit_packed, __expand_unit_packed(raw: [&] Array<u32>, tab: [&] Tensor<i32>, o: [] usize, kb: [] usize, q: [&mut] Array<u32>) = pack_codes::<Self>;
    }
    cube_method! {
        /// The activations of step `u` of a row, `y[0 .. STEP / 4]`, from the vectors of `x` that start
        /// at `first`: the values `STEP * u ..` in order, unless the format's step takes others (the
        /// bit planes of Q3_K). Apart from the dot, so that an op loads them once for several rows.
        step_input, __expand_step_input(x: [&] Tensor<F4>, first: [] usize, u: [] usize, y: [&mut] Array<F4>) = input_in_order::<Self>;
    }
    cube_method! {
        /// The dot of step `u` (`STEP` values) of the row at byte `row` with the activations
        /// [`Fmt::step_input`] gave. The row and the step, not the block and the unit, so that a format
        /// does its own block arithmetic.
        dot_unit, __expand_dot_unit(w: [&] Tensor<i32>, grid: [&] Grid<'_>, row: [] usize, u: [] usize, y: [&] Array<F4>) -> f32 = dot_in_order::<Self>;
    }
    cube_method! {
        /// The unit's values rounded to half into `s[so .. so + 16]`, the operand of a matrix tile.
        stage_half, __expand_stage_half(raw: [&] Array<u32>, tab: [&] Tensor<i32>, o: [] usize, kb: [] usize, s: [&mut] Shared<[f16]>, so: [] usize) = stage_values::<Self>;
    }
}

/// The entries of the grid table of `F`, 1 without one.
pub fn grid_entries<F: Fmt>() -> usize {
    F::TAB.map_or(1, |table| table().len() / F::ENTRY_WORDS)
}

#[cube]
#[allow(unused_variables)]
fn scale_one(raw: &Array<u32>, o: usize, kb: usize) -> (f32, f32) {
    (1.0f32, 0.0f32)
}

#[cube]
fn values_as_codes<F: Fmt>(
    raw: &Array<u32>,
    tab: &Tensor<i32>,
    o: usize,
    kb: usize,
    c: &mut Array<f32>,
) {
    F::decode(raw, tab, o, kb, c);
}

#[cube]
fn pack_codes<F: Fmt>(
    raw: &Array<u32>,
    tab: &Tensor<i32>,
    o: usize,
    kb: usize,
    q: &mut Array<u32>,
) {
    let mut c = Array::<f32>::new(16usize);
    F::unit_codes(raw, tab, o, kb, &mut c);
    #[unroll]
    for i in 0..4usize {
        let mut word = 0u32;
        #[unroll]
        for e in 0..4usize {
            word |= (u32::reinterpret(i32::cast_from(c[4 * i + e])) & 0xFF) << (8 * e) as u32;
        }
        q[i] = word;
    }
}

#[cube]
fn input_in_order<F: Fmt>(x: &Tensor<F4>, first: usize, u: usize, y: &mut Array<F4>) {
    #[unroll]
    for i in 0..comptime![F::STEP / 4] {
        y[i] = x[first + u * comptime![F::STEP / 4] + i];
    }
}

#[cube]
fn dot_in_order<F: Fmt>(
    w: &Tensor<i32>,
    grid: &Grid<'_>,
    row: usize,
    u: usize,
    y: &Array<F4>,
) -> f32 {
    let steps = comptime![F::QK / F::STEP];
    let b = row + u / steps * comptime![F::BB];
    let first = u % steps * comptime![F::STEP];
    let mut raw = Array::<u32>::new(RAW);
    let mut v = Array::<f32>::new(16usize);
    let mut sum = 0.0f32;
    #[unroll]
    for i in 0..comptime![F::STEP / 16] {
        let kb = first + 16 * i;
        F::load(w, grid.words, b, kb, &mut raw, 0);
        F::decode(&raw, grid.words, 0, kb, &mut v);
        #[unroll]
        for q in 0..4usize {
            let xv = y[4 * i + q];
            #[unroll]
            for e in 0..4usize {
                sum = fma(v[4 * q + e], xv.extract(e), sum);
            }
        }
    }
    sum
}

#[cube]
fn stage_values<F: Fmt>(
    raw: &Array<u32>,
    tab: &Tensor<i32>,
    o: usize,
    kb: usize,
    s: &mut Shared<[f16]>,
    so: usize,
) {
    let mut v = Array::<f32>::new(16usize);
    F::decode(raw, tab, o, kb, &mut v);
    #[unroll]
    for i in 0..16usize {
        s[so + i] = f16::cast_from(v[i]);
    }
}

/// Declares a [`Fmt`] type over two free `#[cube]` fns, the global reads and the decode (their
/// arguments after the unit's own go in the parentheses), then its own `dot_unit` over steps of `step`
/// values (and `step_input`) if it has one, with the consts it overrides last. The macro writes the calls,
/// as `self::` paths, because CubeCL names its scope with the hygiene of their first token.
macro_rules! format_type {
    ($(#[$doc:meta])* $name:ident $(<const $param:ident>)? {
        name: $id:expr,
        values: $values:expr,
        bytes: $bytes:expr,
        load: $load:ident($($load_with:tt)*),
        decode: $decode:ident($($decode_with:tt)*),
        $(
            step: $step:expr,
            $(input: $input:ident($($input_with:tt)*),)?
            dot: $dot:ident($($dot_with:tt)*),
        )?
        $(const $item:ident: $of:ty = $value:expr;)*
    }) => {
        $(#[$doc])*
        #[allow(non_camel_case_types)]
        #[derive(Debug, Clone, Copy)]
        pub struct $name $(<const $param: u32>)?;

        #[cube]
        impl $(<const $param: u32>)? $crate::sk::fmt::Fmt for $name $(<$param>)? {
            const NAME: &'static str = $id;
            const QK: usize = $values;
            const BB: usize = $bytes;

            fn load(w: &Tensor<i32>, tab: &Tensor<i32>, b: usize, kb: usize, raw: &mut Array<u32>, o: usize) {
                self::$load(w, tab, b, kb, raw, o, $($load_with)*);
            }

            fn decode(raw: &Array<u32>, tab: &Tensor<i32>, o: usize, kb: usize, v: &mut Array<f32>) {
                self::$decode(raw, tab, o, kb, v, $($decode_with)*);
            }

            $(
                const STEP: usize = $step;

                $(fn step_input(x: &Tensor<$crate::cube::kernels::F4>, first: usize, u: usize, y: &mut Array<$crate::cube::kernels::F4>) {
                    self::$input(x, first, u, y, $($input_with)*);
                })?

                fn dot_unit(
                    w: &Tensor<i32>,
                    grid: &$crate::sk::fmt::Grid<'_>,
                    row: usize,
                    u: usize,
                    y: &Array<$crate::cube::kernels::F4>,
                ) -> f32 {
                    self::$dot(w, grid, row, u, y, $($dot_with)*)
                }
            )?

            $(const $item: $of = $value;)*
        }
    };
}
pub(crate) use format_type;

/// [`format_type!`] of an i-quant from its file's `ld`, `dc`, `dot_step` and `tab`: 256-value blocks read
/// in steps of 32 values through a grid table of `entry_words`-word entries.
macro_rules! grid_format {
    ($(#[$doc:meta])* $name:ident { name: $id:expr, bytes: $bytes:expr, entry_words: $words:expr }) => {
        $crate::sk::fmt::format_type! {
            $(#[$doc])*
            $name {
                name: $id,
                values: 256,
                bytes: $bytes,
                load: ld(0u32),
                decode: dc(0u32),
                step: 32,
                dot: dot_step(),
                const TAB: Option<fn() -> Vec<i32>> = Some(tab);
                const ENTRY_WORDS: usize = $words;
            }
        }
    };
}
pub(crate) use grid_format;

format_type! {
    /// A format still read by its `u32` id (`super::{ld16, dc16}` and the tables): the generic kernels
    /// serve it without a second copy until its `dq/<fmt>.rs` implements [`Fmt`].
    ById<const FMT> {
        name: name_of(FMT),
        values: qk_of(FMT, 0),
        bytes: bb_of(FMT, 0),
        load: ld16(FMT, 0u32),
        decode: dc16(FMT, 0u32),
        const TAB: Option<fn() -> Vec<i32>> = Some(|| tab_of(FMT));
    }
}
