// SPDX-License-Identifier: Apache-2.0

//! Shared helpers of the `b_<id>` tests (D2): attrs, types and signatures from short strings,
//! seeded inputs, owned weights, and the infer / eval drivers.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub use konyok_core::{Error, GgmlType};
pub use konyok_ir::ty::{
    Attrs, HostState, HostVal, HostW, RowsPlace, RowsUse, SeqRows, Sig, StateKind, WTy,
};
pub use konyok_ir::{Brick, BrickRegistry, Dim, VKind, VTy};
use konyok_mdf::resolved::{AttrVal, Val};

pub fn brick(id: &str) -> &'static dyn Brick {
    let _ = konyok_bricks::__konyok_plugin_anchor();
    BrickRegistry::require(id).unwrap()
}

fn val(s: &str) -> Val {
    match s {
        "true" => Val::Bool(true),
        "false" => Val::Bool(false),
        _ if s.contains(',') => {
            Val::List(s.split(',').filter(|x| !x.is_empty()).map(val).collect())
        }
        _ => s
            .parse::<i64>()
            .map(Val::Int)
            .or_else(|_| s.parse::<f64>().map(Val::Float))
            .unwrap_or_else(|_| Val::Str(s.into())),
    }
}

/// `"k=2 fn=softmax eps=1e-6 renorm=true sections=1,1,0,0"`: ints, floats, bools and lists are
/// values; anything else is a literal word.
pub fn at(s: &str) -> Attrs {
    Attrs(
        s.split_whitespace()
            .map(|kv| {
                let (k, v) = kv.split_once('=').unwrap();
                let v = match val(v) {
                    Val::Str(w) => AttrVal::Lit(w),
                    v => AttrVal::Val(v),
                };
                (k.to_string(), v)
            })
            .collect(),
    )
}

/// `"a T,4,8"`, `"ids T"`, `"sel T,2"`, `"idx T,16"`, `"pos T,4"`, `"pix 3,16,16"`.
pub fn ty(s: &str) -> VTy {
    let (k, dims) = s.trim().split_once(' ').unwrap();
    let kind = match k {
        "a" => VKind::Act,
        "ids" => VKind::Ids,
        "sel" => VKind::Sel,
        "idx" => VKind::Idx,
        "pos" => VKind::Pos,
        "pix" => VKind::Pix,
        _ => panic!("kind {k}"),
    };
    let dims: Vec<Dim> = dims
        .split(',')
        .map(|d| match d.trim() {
            "T" => Dim::T,
            c => Dim::C(c.parse().unwrap()),
        })
        .collect();
    VTy::new(kind, &dims)
}

/// `;`-separated types (`""` = none).
pub fn tys(s: &str) -> Vec<VTy> {
    s.split(';')
        .filter(|t| !t.trim().is_empty())
        .map(ty)
        .collect()
}

/// `"w 8,4; b? 8"`: slot, shape, `?` = optional.
pub fn ws(s: &str) -> Vec<WTy> {
    s.split(';')
        .filter(|t| !t.trim().is_empty())
        .map(|t| {
            let (slot, shape) = t.trim().split_once(' ').unwrap();
            let optional = slot.ends_with('?');
            let slot: &'static str = Box::leak(slot.trim_end_matches('?').to_string().into());
            WTy {
                slot,
                shape: shape.split(',').map(|d| d.parse().unwrap()).collect(),
                optional,
            }
        })
        .collect()
}

/// The use [`ok`] compares every `rows` state as: a case names the kind of state only.
const ANY_USE: RowsUse = RowsUse::per_position(RowsPlace::Device);

/// `"attrs | ins | outs | weights [| kv | rec | rows]"`: `infer(attrs, ins)` returns exactly that.
pub fn ok(id: &str, case: &str) {
    let f: Vec<&str> = case.split('|').map(str::trim).collect();
    let state = match f.get(4) {
        Some(&"kv") => Some(StateKind::Kv),
        Some(&"rec") => Some(StateKind::Recurrent),
        Some(&"rows") => Some(StateKind::Rows(ANY_USE)),
        _ => None,
    };
    let want = Sig {
        outs: tys(f[2]),
        weights: ws(f[3]),
        state,
    };
    let mut got = brick(id).infer(&at(f[0]), &tys(f[1]));
    if let Ok(Sig {
        state: Some(StateKind::Rows(used)),
        ..
    }) = &mut got
    {
        *used = ANY_USE;
    }
    assert_eq!(got.ok(), Some(want), "{id}: {case}");
}

/// `infer(attrs, ins)` refuses with `Error::Format`.
pub fn no(id: &str, attrs: &str, ins: &str) {
    match brick(id).infer(&at(attrs), &tys(ins)) {
        Err(Error::Format(_)) => {}
        r => panic!("{id} [{attrs}] ({ins}): want Error::Format, got {r:?}"),
    }
}

/// `n` values uniform in [-1, 1) from `seed` (xorshift64*).
pub fn rnd(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
            2.0 * u - 1.0
        })
        .collect()
}

pub fn fv(shape: &[usize], data: Vec<f32>) -> HostVal {
    assert_eq!(shape.iter().product::<usize>(), data.len());
    HostVal::F32 {
        shape: shape.to_vec(),
        data,
    }
}

pub fn uv(shape: &[usize], data: Vec<u32>) -> HostVal {
    assert_eq!(shape.iter().product::<usize>(), data.len());
    HostVal::U32 {
        shape: shape.to_vec(),
        data,
    }
}

pub fn f32_of(v: &HostVal) -> (&[usize], &[f32]) {
    match v {
        HostVal::F32 { shape, data } => (shape, data),
        _ => panic!("want f32, got {v:?}"),
    }
}

pub fn u32_of(v: &HostVal) -> (&[usize], &[u32]) {
    match v {
        HostVal::U32 { shape, data } => (shape, data),
        _ => panic!("want u32, got {v:?}"),
    }
}

/// An owned weight in the file's encoding.
#[derive(Debug, Clone)]
pub struct Wt {
    pub shape: Vec<u64>,
    pub ggml: GgmlType,
    pub bytes: Vec<u8>,
}

impl Wt {
    pub fn f32(shape: &[u64], data: &[f32]) -> Wt {
        assert_eq!(shape.iter().product::<u64>() as usize, data.len());
        Wt {
            shape: shape.to_vec(),
            ggml: GgmlType::F32,
            bytes: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }
    pub fn f16(shape: &[u64], data: &[f32]) -> Wt {
        assert_eq!(shape.iter().product::<u64>() as usize, data.len());
        Wt {
            shape: shape.to_vec(),
            ggml: GgmlType::F16,
            bytes: data
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect(),
        }
    }
    /// The values the file holds (f16 rounded).
    pub fn vals(&self) -> Vec<f32> {
        match self.ggml {
            GgmlType::F16 => self
                .bytes
                .chunks(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            _ => self
                .bytes
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        }
    }
    pub fn h(&self) -> HostW<'_> {
        HostW {
            shape: &self.shape,
            ggml: self.ggml,
            bytes: &self.bytes,
        }
    }
}

/// Sequences laid out back to back: `(rows, pos0)` each, slot = index.
pub fn seqs(spec: &[(usize, usize)]) -> Vec<SeqRows> {
    let mut at = 0;
    spec.iter()
        .enumerate()
        .map(|(slot, &(n, pos0))| {
            at += n;
            SeqRows {
                rows: at - n..at,
                pos0,
                slot,
                shift: 0,
            }
        })
        .collect()
}

/// `brick(id).eval(..)`.
pub fn eval(
    id: &str,
    attrs: &str,
    ins: &[HostVal],
    w: &[Option<&Wt>],
    st: Option<&mut HostState>,
    s: &[SeqRows],
) -> konyok_core::Result<Vec<HostVal>> {
    let w: Vec<Option<HostW<'_>>> = w.iter().map(|w| w.map(Wt::h)).collect();
    brick(id).eval(&at(attrs), ins, &w, st, s)
}

/// `eval` of a stateless brick over one sequence of all rows of `ins[0]`, unwrapped.
pub fn run(id: &str, attrs: &str, ins: &[HostVal], w: &[Option<&Wt>]) -> Vec<HostVal> {
    let n = match &ins[0] {
        HostVal::F32 { shape, .. } | HostVal::U32 { shape, .. } => shape[0],
        HostVal::Sel { .. } => 0,
    };
    eval(id, attrs, ins, w, None, &seqs(&[(n, 0)])).unwrap()
}

/// [`run`] fails.
pub fn fails(id: &str, attrs: &str, ins: &[HostVal], w: &[Option<&Wt>]) -> bool {
    let n = match &ins[0] {
        HostVal::F32 { shape, .. } | HostVal::U32 { shape, .. } => shape[0],
        HostVal::Sel { .. } => 0,
    };
    eval(id, attrs, ins, w, None, &seqs(&[(n, 0)])).is_err()
}

/// `|got − want| ≤ tol · max(1, |want|)` everywhere, same length.
pub fn close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "lengths");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "at {i}: got {g}, want {w}"
        );
    }
}
