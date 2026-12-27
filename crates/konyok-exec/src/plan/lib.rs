// SPDX-License-Identifier: Apache-2.0

//! Task W2-11 (S): the load-time MSL library of a flavor.
//!
//! The library is the concatenation of the flavor's [`MslPart`]s in the order of the old engine's
//! `library` (`ds:metal/msl.rs:2461–2503`, `q:metal/msl.rs:2026–2053`, as extended at `@m`): the
//! graph parts (one contiguous `GRAPH` of the old file) by `ord`; the bases and the per-format
//! generator parts at the places `library` puts them. Part contracts this relies on
//! ( §3.3):
//!
//! * a generator part's `src(f)` is its generators run over `f`'s lists, in `library`'s order,
//!   plus text that does not depend on the formats (its *fixed* text, `src` of empty lists) as a
//!   prefix or a suffix; `assemble` takes the per-format runs one format (pair) at a time by
//!   calling `src` with a one-entry list and removing the fixed text, and places the fixed text
//!   once;
//! * the two per-`t` parts of `ds` (`ds_gemv:2408` `gemvt`, `ds_glu:2358` `shared_t`) emit one
//!   generator run per `t` in `2..=8`; `library` interleaves them per `t`, so `assemble` cuts each
//!   at its kernels' names.
//!
//! A part that is not registered becomes the MSL comment `// missing MSL part <id>`: the library
//! then differs from the old one at that place (`--test lib_text` shows it).

use super::cx::{LibFmts, MslPart, MslRegistry};
use crate::metal::fmt::Fmt;
use konyok_quant::cube::kq::KqFmt;

/// The define `library` puts first under `KONYOK_DS41_PAR_SINKHORN` (`ds:metal/msl.rs:2463–2466`):
/// the 16-lane Sinkhorn of `hc_post_d` is no faster and not bit-identical, one thread by default.
fn par_sinkhorn() -> &'static str {
    if std::env::var("KONYOK_DS41_PAR_SINKHORN").is_ok_and(|v| v != "0") {
        "#define DS_PAR_SINKHORN 1\n"
    } else {
        ""
    }
}

/// The registered parts of `flavor`, by `ord`.
fn parts(flavor: &str) -> Vec<&'static dyn MslPart> {
    let mut v: Vec<_> = MslRegistry::all()
        .into_iter()
        .filter(|p| p.flavor() == flavor)
        .collect();
    v.sort_by_key(|p| p.ord());
    v
}

/// The part `<stem>:<ord>`, if registered.
fn part(stem: &str, ord: u32) -> Option<&'static dyn MslPart> {
    MslRegistry::get(&format!("{stem}:{ord}"))
}

fn missing(stem: &str, ord: u32) -> String {
    format!("\n// missing MSL part {stem}:{ord}\n")
}

/// The whole text of `<stem>:<ord>` for `f`.
fn all(stem: &str, ord: u32, f: &LibFmts) -> String {
    part(stem, ord).map_or_else(|| missing(stem, ord), |p| p.src(f))
}

/// The fixed text of `<stem>:<ord>`: its `src` for empty lists.
fn fixed(stem: &str, ord: u32) -> String {
    all(stem, ord, &LibFmts::default())
}

/// `whole` without the fixed text `fix` (a prefix or a suffix of it).
fn strip_fixed<'a>(whole: &'a str, fix: &str) -> &'a str {
    if fix.is_empty() {
        whole
    } else if let Some(r) = whole.strip_prefix(fix) {
        r
    } else {
        whole.strip_suffix(fix).unwrap_or(whole)
    }
}

/// The per-format run of `<stem>:<ord>` for the one-entry lists of `sl`.
fn only(stem: &str, ord: u32, sl: &LibFmts) -> String {
    match part(stem, ord) {
        None => missing(stem, ord),
        Some(p) => {
            let fix = p.src(&LibFmts::default());
            strip_fixed(&p.src(sl), &fix).to_string()
        }
    }
}

fn gemv1(g: Fmt) -> LibFmts {
    LibFmts {
        gemv: vec![g],
        ..LibFmts::default()
    }
}

fn glu1(p: (Fmt, Fmt)) -> LibFmts {
    LibFmts {
        glu: vec![p],
        ..LibFmts::default()
    }
}

fn glu21(p: (Fmt, Fmt)) -> LibFmts {
    LibFmts {
        glu2: vec![p],
        ..LibFmts::default()
    }
}

fn down1(p: (Fmt, Fmt)) -> LibFmts {
    LibFmts {
        down: vec![p],
        ..LibFmts::default()
    }
}

/// `text` cut before each kernel named `<name><t>(` for `t` in `ts` after the first: one run per
/// `t` (empty runs past the text). A run starts at the blank line before its first kernel's line
/// (the generators' `r#"` opens with a newline).
fn per_t(text: &str, name: &str, ts: std::ops::RangeInclusive<usize>) -> Vec<String> {
    let mut cuts = vec![0];
    for t in ts.clone().skip(1) {
        let Some(k) = text.find(&format!("kernel void {name}{t}(")) else {
            continue;
        };
        let line = text[..k].rfind('\n').map_or(0, |i| i + 1);
        cuts.push(if text[..line].ends_with("\n\n") {
            line - 1
        } else {
            line
        });
    }
    cuts.push(text.len());
    let mut v: Vec<String> = cuts
        .windows(2)
        .map(|w| text.get(w[0]..w[1]).unwrap_or("").to_string())
        .collect();
    v.resize(ts.count(), String::new());
    v
}

/// `ds:metal/msl.rs` `library(gemv, glu, glu2, down, extra)`.
fn ds(f: &LibFmts, extra: &str) -> String {
    let mut s = String::from(par_sinkhorn());
    s += konyok_quant::cube::kq::gen_src();
    s += &all("ds_base", 76, f);
    s += &all("ds_base", 55, f);
    for p in parts("ds") {
        if (121..2055).contains(&p.ord()) {
            s += &p.src(f);
        }
    }
    for g in &f.gemv {
        s += &only("ds_gemv", 2055, &gemv1(*g));
    }
    for g in &f.gemv {
        s += &only("ds_gemv", 2174, &gemv1(*g));
    }
    for p in &f.glu {
        s += &only("ds_glu", 2095, &glu1(*p));
    }
    for p in &f.glu2 {
        s += &only("ds_glu", 2219, &glu21(*p));
    }
    for p in &f.down {
        s += &only("ds_glu", 2095, &down1(*p));
    }
    if f.gemv.contains(&Fmt::Kq(KqFmt::Q8_0)) {
        s += &all("ds_gemv", 2269, f);
        let gt = per_t(&all("ds_gemv", 2408, f), "ds_gemvt_q8_", 2..=8);
        let sh = per_t(&all("ds_glu", 2358, f), "ds_glush_t_q8_", 2..=8);
        for (a, b) in gt.iter().zip(&sh) {
            s += a;
            s += b;
        }
    }
    s += extra;
    s
}

/// `hy:metal.rs` load: the ds library with `extra` = `HY` (`hy:msl.rs:35–563`) + the Q8 row GEMVs
/// (`gemv_q8_nr` for 2, 4, 8: `hy_gemv:12`).
fn hy(f: &LibFmts) -> String {
    let mut extra = String::new();
    for p in parts("hy") {
        if p.ord() >= 35 {
            extra += &p.src(f);
        }
    }
    extra += &all("hy_gemv", 12, f);
    ds(f, &extra)
}

/// The place of a `q` graph part among the `4c1df10` lines: `q_hc:1400` is numbered `@m` and
/// follows `q_hc:1264` (`@m 1389–1474` stand where `4c1df10` has `1359–1366`).
fn q_key(p: &dyn MslPart) -> u32 {
    if p.id() == "q_hc:1400" { 1366 } else { p.ord() }
}

/// `q:metal/msl.rs @m` `library(gemv, glu2, down)`.
fn q(f: &LibFmts) -> String {
    let mut s = String::from(konyok_quant::cube::kq::gen_src());
    s += &all("q_base", 53, f);
    let mut g: Vec<_> = parts("q")
        .into_iter()
        .filter(|p| (93..1797).contains(&q_key(*p)))
        .collect();
    g.sort_by_key(|p| q_key(*p));
    for p in g {
        s += &p.src(f);
    }
    s += &all("q_attn_fa", 2228, f);
    for x in &f.gemv {
        s += &only("q_gemv", 1797, &gemv1(*x));
    }
    s += &fixed("q_ep", 2155);
    for p in &f.glu2 {
        s += &only("q_gemv", 1797, &glu21(*p));
        s += &only("q_ep", 2155, &glu21(*p));
    }
    for p in &f.down {
        s += &only("q_gemv", 1797, &down1(*p));
        s += &only("q_ep", 2155, &down1(*p));
    }
    s
}

/// W2-11. The [`MslRegistry`] parts of `flavor` (`ds`, `q`, `hy`) in the order of the old
/// `library` (with the `DS_PAR_SINKHORN` define of `ds:metal/msl.rs:2461–2503`,
/// `q:metal/msl.rs:2026–2053`): byte-identical to it for the same formats. Other flavors (`dsp`,
/// `vis`: compiled on their own) have no library: empty.
pub fn assemble(flavor: &str, f: &LibFmts) -> String {
    match flavor {
        "ds" => ds(f, ""),
        "hy" => hy(f),
        "q" => q(f),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_fixed_prefix_suffix() {
        assert_eq!(strip_fixed("AB", "A"), "B");
        assert_eq!(strip_fixed("AB", "B"), "A");
        assert_eq!(strip_fixed("AB", ""), "AB");
    }

    #[test]
    fn per_t_cuts_runs() {
        let run = |t: usize| {
            format!("\n[[x]] kernel void k_{t}(a) {{\n}}\n\n[[x]] kernel void k2_{t}() {{}}\n")
        };
        let text: String = (2..=4).map(run).collect();
        assert_eq!(
            per_t(&text, "k_", 2..=4),
            (2..=4).map(run).collect::<Vec<_>>()
        );
    }
}
