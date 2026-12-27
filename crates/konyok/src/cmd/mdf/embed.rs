// SPDX-License-Identifier: Apache-2.0

//! M1-35 (S). `konyok mdf embed --model <gguf> --mdf <file> --out <gguf> [--rev N]`.

use super::MdfArgs;
use konyok_core::{Error, Result};
use konyok_loader::gguf::{GgufFile, GgufType, GgufValue, GgufWriter, KvType};
use konyok_loader::{MetaValue, WeightSource};
use konyok_mdf::Limits;

/// M1-35. Validate the MDF (`yaml::parse` + `schema::from_node`), then stream a copy of the
/// model to `--out` with the five `konyok.mdf*` keys set ([`konyok_mdf::embed::put`]) through
/// `konyok_loader::gguf::GgufWriter` (tensor data copied unchanged, alignment kept). `--out` equal to
/// `--model` (same canonical path) or an existing file → `InvalidInput`. `--rev` defaults to the
/// MDF's `rev`, else 0.
pub fn embed(args: &MdfArgs) -> Result<()> {
    let (Some(model), Some(mdf), Some(out)) = (
        args.model.as_deref(),
        args.mdf.as_deref(),
        args.out.as_deref(),
    ) else {
        return Err(Error::InvalidInput(
            "embed needs --model <gguf>, --mdf <file> and --out <gguf>".into(),
        ));
    };
    let text = std::fs::read_to_string(mdf).map_err(|e| Error::io(mdf.display().to_string(), e))?;
    let node = konyok_mdf::yaml::parse(&text, &Limits::DEFAULT)?;
    let doc = konyok_mdf::schema::from_node(&node)?;
    let rev = args.rev.or(doc.rev).unwrap_or(0);
    let same = match (model.canonicalize(), out.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    };
    if same || out.exists() {
        return Err(Error::InvalidInput(format!(
            "--out {} must be a new file, different from --model",
            out.display()
        )));
    }
    let src = GgufFile::open(model)?;
    let mut meta = src.metadata().clone();
    konyok_mdf::embed::put(&mut meta, &text, rev)?;
    let mut w = GgufWriter::new();
    for (k, v) in &meta.0 {
        let t = if k.starts_with("konyok.mdf.") && k != konyok_mdf::embed::KEY_SHA256 {
            Some(KvType {
                ty: GgufType::U32,
                elem: None,
            })
        } else {
            src.kv_type(k)
        };
        w.kv(k, to_gguf(v, t)?);
    }
    let mut infos: Vec<_> = src.tensor_infos().values().collect();
    infos.sort_by_key(|t| t.offset);
    for info in infos {
        let t = src.tensor(&info.name)?;
        w.tensor(
            &info.name,
            &t.shape,
            info.ggml_type,
            t.bytes.as_slice().to_vec(),
        );
    }
    w.write(out)
}

/// A metadata value back to its stored GGUF type (`ty` as read; `None` falls back to the widest).
fn to_gguf(v: &MetaValue, ty: Option<KvType>) -> Result<GgufValue> {
    let bad = || Error::Format(format!("metadata value {v:?} does not fit {ty:?}"));
    let int = |v: &MetaValue| match v {
        MetaValue::Int(i) => Some(i128::from(*i)),
        MetaValue::UInt(u) => Some(i128::from(*u)),
        _ => None,
    };
    let t = ty.map(|t| {
        if t.ty == GgufType::Array {
            t.elem
        } else {
            Some(t.ty)
        }
    });
    if let MetaValue::Array(items) = v {
        let et = ty.and_then(|t| t.elem).unwrap_or(GgufType::Str);
        let k = KvType { ty: et, elem: None };
        let items = items
            .iter()
            .map(|i| to_gguf(i, Some(k)))
            .collect::<Result<Vec<_>>>()?;
        return Ok(GgufValue::Array(et, items));
    }
    let n = |lo: i128, hi: i128| int(v).filter(|x| (lo..=hi).contains(x)).ok_or_else(bad);
    Ok(match (t.flatten(), v) {
        (Some(GgufType::U8), _) => GgufValue::U8(n(0, 255)? as u8),
        (Some(GgufType::I8), _) => GgufValue::I8(n(-128, 127)? as i8),
        (Some(GgufType::U16), _) => GgufValue::U16(n(0, 65535)? as u16),
        (Some(GgufType::I16), _) => GgufValue::I16(n(-32768, 32767)? as i16),
        (Some(GgufType::U32), _) => GgufValue::U32(n(0, u32::MAX.into())? as u32),
        (Some(GgufType::I32), _) => GgufValue::I32(n(i32::MIN.into(), i32::MAX.into())? as i32),
        (Some(GgufType::U64), _) => GgufValue::U64(n(0, u64::MAX.into())? as u64),
        (Some(GgufType::I64), _) => GgufValue::I64(n(i64::MIN.into(), i64::MAX.into())? as i64),
        (Some(GgufType::F32), _) => GgufValue::F32(v.as_f64().ok_or_else(bad)? as f32),
        (Some(GgufType::F64), _) => GgufValue::F64(v.as_f64().ok_or_else(bad)?),
        (_, MetaValue::Bool(b)) => GgufValue::Bool(*b),
        (_, MetaValue::Str(s)) => GgufValue::Str(s.clone()),
        (_, MetaValue::Int(i)) => GgufValue::I64(*i),
        (_, MetaValue::UInt(u)) => GgufValue::U64(*u),
        (_, MetaValue::Float(f)) => GgufValue::F64(*f),
        _ => return Err(bad()),
    })
}
