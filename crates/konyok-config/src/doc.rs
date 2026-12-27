// SPDX-License-Identifier: Apache-2.0

//! The config reference (task 6K05; `konyok config doc`, `docs/config.md`).

use crate::{Field, Ty};

/// A markdown table of `fields` sorted by path: path, type, default, env name, doc.
pub fn markdown(fields: &[&Field]) -> String {
    let mut fs = fields.to_vec();
    fs.sort_by_key(|f| f.path);
    let mut out = String::from("| path | type | default | env | doc |\n|---|---|---|---|---|\n");
    for f in fs {
        let mut env = vec![format!(
            "KONYOK__{}",
            f.path.replace('.', "__").to_uppercase()
        )];
        env.extend(f.env.map(str::to_owned));
        env.extend(f.legacy.as_ref().map(|(l, _)| l.to_string()));
        let row = [
            f.path.to_string(),
            ty_text(&f.ty),
            f.default.to_string(),
            env.join(", "),
            f.doc.to_string(),
        ];
        let cells: Vec<String> = row.iter().map(|c| c.replace('|', "\\|")).collect();
        out += &format!("| {} |\n", cells.join(" | "));
    }
    out
}

fn ty_text(ty: &Ty) -> String {
    match ty {
        Ty::Bool => "bool".into(),
        Ty::Int { lo, hi } => format!("int {lo}..={hi}"),
        Ty::Float => "float".into(),
        Ty::Word(words) => format!("one of {}", words.join(", ")),
        Ty::Text => "text".into(),
        Ty::Path => "path".into(),
        Ty::List => "list".into(),
    }
}
