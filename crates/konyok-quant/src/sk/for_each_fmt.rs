// SPDX-License-Identifier: Apache-2.0

//! The host side of the format axis: the one list of [`Fmt`](crate::sk::Fmt) types. It is declared in
//! `lib.rs` and not in `sk`, whose declaration a macro expands: rustc refuses the path of a macro
//! exported from there.

/// Evaluates `$body` with `$F` naming the [`Fmt`] type of a format, `Some(body)`, or `None` when no
/// type implements it: `for_each_fmt!(fmt, group, F => launch::<F>(..))`. The key is the pair
/// [`fmt_of`](crate::sk::fmt_of) gives for a `BlockCodec`. The one list of format types.
#[macro_export]
macro_rules! for_each_fmt {
    ($fmt:expr, $group:expr, $F:ident => $body:expr) => {
        $crate::for_each_fmt!(@match $fmt, $group, $F => $body;
            affine: 64, 128;
            types: F_Q8_0 Q8_0, F_Q4_K Q4_K, F_Q3_K Q3_K<64>, F_IQ2_XXS IQ2_XXS, F_IQ2_XS IQ2_XS,
                F_IQ2_S IQ2_S, F_IQ3_XXS IQ3_XXS, F_IQ3_S IQ3_S, F_MXFP4 MXFP4;
            by_id: F_Q5_K, F_Q6_K, F_Q2_K, F_IQ4_NL, F_IQ4_XS, F_Q4_0, F_Q4_1, F_Q5_0, F_Q5_1, F_F32,
                F_F16, F_BF16;
        )
    };
    (@match $fmt:expr, $group:expr, $F:ident => $body:expr;
        affine: $($size:literal),+;
        types: $($typed:ident $ty:ident $(<$width:literal>)?),+;
        by_id: $($id:ident),+;
    ) => {
        match ($fmt, $group) {
            $(($crate::sk::F_AFFINE2, $size) => {
                type $F = $crate::sk::AffineTwoBit<$size>;
                Some($body)
            })+
            $(($crate::sk::$typed, _) => {
                type $F = $crate::sk::$ty $(<$width>)?;
                Some($body)
            })+
            $(($crate::sk::$id, _) => {
                type $F = $crate::sk::fmt::ById<{ $crate::sk::$id }>;
                Some($body)
            })+
            _ => None,
        }
    };
}
