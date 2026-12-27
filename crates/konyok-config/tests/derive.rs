// SPDX-License-Identifier: Apache-2.0

//! 6K06 accept: `#[derive(Knobs)]` and the section registry.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_config::{Field, Knobs, Rule, Section, SectionRegistry, Ty, all_fields};

#[derive(Debug, Clone, PartialEq, Knobs)]
pub struct Tile {
    /// Tile rows.
    #[knob(default = 8, range = 1..=64)]
    pub m: u32,
}

#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "demo.gemv")]
pub struct Gemv {
    /// Launch depth (0 = auto).
    #[knob(default = 0, range = 0..=4, legacy = "KONYOK_DEMO_DEPTH", rule = "parse")]
    pub depth: u32,
    /// Segment 32.
    #[knob(default = true, legacy = "KONYOK_DEMO_SEG32", rule = "not0")]
    pub seg32: bool,
    /// A mode.
    #[knob(default = "on", words = ["on", "off"], legacy = "KONYOK_DEMO_MODE", rule = "map", map = [("0", "off")])]
    pub mode: String,
    /// Forced kernel; the site keeps its parser.
    #[knob(legacy = "KONYOK_DEMO_FORCE", rule = "parse")]
    pub force: Option<String>,
    /// A list.
    #[knob]
    pub names: Vec<String>,
    /// Tests only.
    #[knob(env_only)]
    pub shapes: Option<String>,
    /// A kept env name.
    #[knob(env = "KONYOK_DEMO_DIR")]
    pub dir: Option<std::path::PathBuf>,
    /// A nested group.
    #[knob(group)]
    pub tile: Tile,
}

konyok_config::register_section!(Gemv);

fn table(t: &str) -> toml::Table {
    t.parse().unwrap()
}

#[test]
fn fields_carry_path_type_default_doc_and_legacy() {
    let fs = Gemv::fields();
    let f = |p: &str| {
        *fs.iter()
            .find(|f| f.path == p)
            .unwrap_or_else(|| panic!("no {p}"))
    };
    let depth = f("demo.gemv.depth");
    assert_eq!(depth.ty, Ty::Int { lo: 0, hi: 4 });
    assert_eq!(depth.default, "0");
    assert_eq!(depth.doc, "Launch depth (0 = auto).");
    assert_eq!(depth.legacy, Some(("KONYOK_DEMO_DEPTH", Rule::Parse)));
    assert_eq!(f("demo.gemv.seg32").ty, Ty::Bool);
    assert_eq!(f("demo.gemv.mode").ty, Ty::Word(&["on", "off"]));
    assert_eq!(
        f("demo.gemv.mode").legacy,
        Some(("KONYOK_DEMO_MODE", Rule::Map(&[("0", "off")])))
    );
    assert_eq!(f("demo.gemv.force").default, "", "Option: no default");
    assert_eq!(f("demo.gemv.names").ty, Ty::List);
    assert!(f("demo.gemv.shapes").env_only);
    assert_eq!(f("demo.gemv.dir").env, Some("KONYOK_DEMO_DIR"));
    assert_eq!(f("demo.gemv.dir").ty, Ty::Path);
    assert_eq!(
        f("demo.gemv.tile.m").ty,
        Ty::Int { lo: 1, hi: 64 },
        "nested group"
    );
}

/// The list of a section is built once: a second call allocates no fields that nothing frees.
#[test]
fn fields_are_the_same_on_every_call() {
    let same = |a: &[&'static Field], b: &[&'static Field]| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| std::ptr::eq(*a, *b))
    };
    assert!(same(&Gemv::fields(), &Gemv::fields()));
    let all = all_fields();
    assert!(all.iter().any(|f| f.path == "demo.gemv.tile.m"));
    assert!(same(&all, &all_fields()));
}

#[test]
fn default_equals_empty_table() {
    let d = Gemv::default();
    assert_eq!((d.depth, d.seg32, d.mode.as_str()), (0, true, "on"));
    assert_eq!((d.force, d.names.len(), d.tile.m), (None, 0, 8));
    assert_eq!(
        Gemv::from_table(&toml::Table::new()).unwrap(),
        Gemv::default()
    );
}

#[test]
fn from_table_reads_values_and_nested_groups() {
    let g = Gemv::from_table(&table(
        "depth = 3\nseg32 = false\nmode = \"off\"\nforce = \"k\"\nnames = [\"a\", \"b\"]\n[tile]\nm = 16",
    ))
    .unwrap();
    assert_eq!((g.depth, g.seg32, g.mode.as_str()), (3, false, "off"));
    assert_eq!(g.force.as_deref(), Some("k"));
    assert_eq!(g.names, ["a", "b"]);
    assert_eq!(g.tile.m, 16);
}

#[test]
fn from_table_refuses_bad_values() {
    assert!(
        Gemv::from_table(&table("depth = 9")).is_err(),
        "out of range"
    );
    assert!(
        Gemv::from_table(&table("mode = \"maybe\"")).is_err(),
        "not a word"
    );
    assert!(Gemv::from_table(&table("seg32 = 1")).is_err(), "wrong type");
}

#[test]
fn a_root_registers() {
    let s = SectionRegistry::get("demo.gemv").expect("registered");
    assert_eq!(s.fields().len(), Gemv::fields().len());
}
