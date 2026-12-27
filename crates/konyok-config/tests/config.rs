// SPDX-License-Identifier: Apache-2.0

//! 6K02-6K05 accept: `cargo test -p konyok-config --test config <module>::`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_config::{Field, Layers, Rule, Ty};

const fn field(path: &'static str, ty: Ty, default: &'static str) -> Field {
    Field {
        path,
        ty,
        default,
        doc: "A knob.",
        legacy: None,
        env: None,
        env_only: false,
    }
}

fn s(t: &str) -> toml::Value {
    toml::Value::String(t.into())
}

mod value {
    use super::*;
    use konyok_config::value::{check, parse};

    const INT: Ty = Ty::Int { lo: 0, hi: 4 };
    const WORD: Ty = Ty::Word(&["on", "off"]);

    #[test]
    fn parse_each_type() {
        assert_eq!(
            parse(&Ty::Bool, "true").unwrap(),
            toml::Value::Boolean(true)
        );
        assert_eq!(parse(&Ty::Bool, "0").unwrap(), toml::Value::Boolean(false));
        assert_eq!(parse(&INT, "3").unwrap(), toml::Value::Integer(3));
        assert_eq!(parse(&Ty::Float, "0.5").unwrap(), toml::Value::Float(0.5));
        assert_eq!(parse(&WORD, "off").unwrap(), s("off"));
        assert_eq!(parse(&Ty::Text, "a b").unwrap(), s("a b"));
        assert_eq!(parse(&Ty::Path, "/x/y").unwrap(), s("/x/y"));
        assert_eq!(
            parse(&Ty::List, "a,b").unwrap(),
            toml::Value::Array(vec![s("a"), s("b")])
        );
        assert_eq!(parse(&Ty::List, "").unwrap(), toml::Value::Array(vec![]));
    }

    #[test]
    fn parse_refuses_garbage() {
        assert!(parse(&Ty::Bool, "maybe").is_err());
        assert!(parse(&INT, "x").is_err());
        assert!(parse(&INT, "5").is_err(), "above hi");
        assert!(parse(&INT, "-1").is_err(), "below lo");
        assert!(parse(&Ty::Float, "x").is_err());
        assert!(parse(&WORD, "maybe").is_err());
    }

    #[test]
    fn check_names_the_path() {
        check(&INT, &toml::Value::Integer(4), "a.b").unwrap();
        check(&WORD, &s("on"), "a.b").unwrap();
        check(&Ty::List, &toml::Value::Array(vec![s("x")]), "a.b").unwrap();
        let e = check(&INT, &toml::Value::Integer(9), "a.b").unwrap_err();
        assert!(e.to_string().contains("a.b"), "{e}");
        assert!(
            check(&INT, &s("3"), "a.b").is_err(),
            "a string is not an int"
        );
        assert!(check(&Ty::Bool, &toml::Value::Integer(1), "a.b").is_err());
        assert!(check(&WORD, &s("maybe"), "a.b").is_err());
    }
}

mod legacy {
    use super::*;
    use konyok_config::legacy::apply;

    fn on(rule: Rule, raw: Option<&str>) -> Option<toml::Value> {
        apply(&rule, raw, &field("x.on", Ty::Bool, "true"))
    }
    const T: Option<bool> = Some(true);
    const F: Option<bool> = Some(false);
    fn b(v: Option<toml::Value>) -> Option<bool> {
        v.map(|v| v.as_bool().unwrap())
    }

    #[test]
    fn not0() {
        assert_eq!(b(on(Rule::Not0, None)), None);
        assert_eq!(b(on(Rule::Not0, Some("0"))), F);
        assert_eq!(b(on(Rule::Not0, Some("1"))), T);
        assert_eq!(b(on(Rule::Not0, Some("junk"))), T);
    }

    #[test]
    fn is1() {
        assert_eq!(b(on(Rule::Is1, None)), None);
        assert_eq!(b(on(Rule::Is1, Some("1"))), T);
        assert_eq!(b(on(Rule::Is1, Some("0"))), F);
        assert_eq!(b(on(Rule::Is1, Some("yes"))), F);
    }

    #[test]
    fn set_and_set_not0() {
        assert_eq!(b(on(Rule::Set, None)), None);
        assert_eq!(b(on(Rule::Set, Some(""))), T);
        assert_eq!(b(on(Rule::Set, Some("0"))), T);
        assert_eq!(b(on(Rule::SetNot0, None)), None);
        assert_eq!(b(on(Rule::SetNot0, Some("0"))), F);
        assert_eq!(b(on(Rule::SetNot0, Some("1"))), T);
    }

    #[test]
    fn parse_garbage_keeps_the_default() {
        let f = field("x.depth", Ty::Int { lo: 0, hi: 4 }, "0");
        assert_eq!(apply(&Rule::Parse, None, &f), None);
        assert_eq!(
            apply(&Rule::Parse, Some("3"), &f),
            Some(toml::Value::Integer(3))
        );
        assert_eq!(apply(&Rule::Parse, Some("junk"), &f), None);
        assert_eq!(apply(&Rule::Parse, Some("9"), &f), None, "out of range");
    }

    #[test]
    fn map_with_catch_all() {
        let f = field("x.step", Ty::Word(&["on", "off", "all"]), "on");
        let r = Rule::Map(&[("0", "off"), ("1", "all")]);
        assert_eq!(apply(&r, None, &f), None);
        assert_eq!(apply(&r, Some("0"), &f), Some(s("off")));
        assert_eq!(apply(&r, Some("1"), &f), Some(s("all")));
        assert_eq!(
            apply(&r, Some("on"), &f),
            None,
            "no entry and no `*`: default"
        );
        let g = field("x.trace", Ty::Int { lo: 0, hi: 2 }, "0");
        let r = Rule::Map(&[("2", "2"), ("*", "1")]);
        assert_eq!(apply(&r, Some("2"), &g), Some(toml::Value::Integer(2)));
        assert_eq!(
            apply(&r, Some("anything"), &g),
            Some(toml::Value::Integer(1))
        );
    }
}

mod layers {
    use super::*;
    use konyok_config::layers::{env_path, merge};

    static DEPTH: Field = Field {
        legacy: Some(("KONYOK_X_DEPTH", Rule::Parse)),
        ..field("quant.depth", Ty::Int { lo: 0, hi: 9 }, "0")
    };
    static ON: Field = Field {
        legacy: Some(("KONYOK_X_ON", Rule::Not0)),
        ..field("quant.on", Ty::Bool, "true")
    };
    static SHAPES: Field = Field {
        env_only: true,
        ..field("test.shapes", Ty::Text, "")
    };
    static DIR: Field = Field {
        env: Some("KONYOK_X_DIR"),
        ..field("mdf.dir", Ty::Path, "")
    };

    fn fields() -> Vec<&'static Field> {
        vec![&DEPTH, &ON, &SHAPES, &DIR]
    }
    fn env(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }
    fn depth(l: &Layers) -> i64 {
        merge(l, &fields()).unwrap()["quant"]["depth"]
            .as_integer()
            .unwrap()
    }
    fn file(t: &str) -> Option<toml::Table> {
        Some(t.parse().unwrap())
    }

    #[test]
    fn defaults_fill_every_field() {
        let t = merge(&Layers::default(), &fields()).unwrap();
        assert_eq!(t["quant"]["depth"].as_integer(), Some(0));
        assert_eq!(t["quant"]["on"].as_bool(), Some(true));
        assert!(
            t["test"].as_table().unwrap().get("shapes").is_none(),
            "no default, no key"
        );
    }

    #[test]
    fn precedence_file_legacy_env_cli() {
        let mut l = Layers {
            file: file("[quant]\ndepth = 1"),
            ..Layers::default()
        };
        assert_eq!(depth(&l), 1);
        l.env = env(&[("KONYOK_X_DEPTH", "2")]);
        assert_eq!(depth(&l), 2, "legacy over file");
        l.env = env(&[("KONYOK_X_DEPTH", "2"), ("KONYOK__QUANT__DEPTH", "3")]);
        assert_eq!(depth(&l), 3, "KONYOK__ over legacy");
        l.cli = vec!["quant.depth=4".into()];
        assert_eq!(depth(&l), 4, "CLI over env");
    }

    #[test]
    fn a_source_is_the_highest_layer_that_sets_the_value() {
        let source = |l: &Layers| {
            let (_, sources) = konyok_config::layers::resolve(l, &fields()).unwrap();
            sources.get("quant.depth").copied()
        };
        let mut l = Layers::default();
        assert_eq!(source(&l), None);
        l.command = file("[quant]\ndepth = 1");
        assert_eq!(source(&l), Some("command"));
        l.file = file("[quant]\ndepth = 1");
        assert_eq!(source(&l), Some("file"), "an equal value counts");
        l.env = env(&[("KONYOK_X_DEPTH", "junk")]);
        assert_eq!(source(&l), Some("file"), "garbage sets nothing");
        l.env = env(&[("KONYOK_X_DEPTH", "1")]);
        assert_eq!(source(&l), Some("KONYOK_X_DEPTH"));
        l.env = env(&[("KONYOK_X_DEPTH", "1"), ("KONYOK__QUANT__DEPTH", "1")]);
        assert_eq!(source(&l), Some("env"));
        l.cli = vec!["quant.depth=1".into()];
        assert_eq!(source(&l), Some("cli"));
    }

    #[test]
    fn legacy_rule_and_garbage() {
        let l = Layers {
            env: env(&[("KONYOK_X_ON", "0"), ("KONYOK_X_DEPTH", "junk")]),
            file: file("[quant]\ndepth = 5"),
            ..Layers::default()
        };
        let t = merge(&l, &fields()).unwrap();
        assert_eq!(t["quant"]["on"].as_bool(), Some(false));
        assert_eq!(
            t["quant"]["depth"].as_integer(),
            Some(5),
            "garbage legacy: the lower layer stays"
        );
    }

    #[test]
    fn kept_env_name() {
        let l = Layers {
            env: env(&[("KONYOK_X_DIR", "/m")]),
            ..Layers::default()
        };
        assert_eq!(
            merge(&l, &fields()).unwrap()["mdf"]["dir"].as_str(),
            Some("/m")
        );
    }

    #[test]
    fn unknown_path_names_the_closest() {
        for l in [
            Layers {
                file: file("[quant]\ndepht = 1"),
                ..Layers::default()
            },
            Layers {
                cli: vec!["quant.depht=1".into()],
                ..Layers::default()
            },
            Layers {
                env: env(&[("KONYOK__QUANT__DEPHT", "1")]),
                ..Layers::default()
            },
        ] {
            let e = merge(&l, &fields()).unwrap_err().to_string();
            assert!(
                e.contains("quant.depht") && e.contains("quant.depth"),
                "{e}"
            );
        }
    }

    #[test]
    fn bad_value_is_an_error() {
        let l = Layers {
            cli: vec!["quant.depth=99".into()],
            ..Layers::default()
        };
        assert!(merge(&l, &fields()).is_err());
        let l = Layers {
            cli: vec!["quant.depth".into()],
            ..Layers::default()
        };
        assert!(merge(&l, &fields()).is_err(), "no `=`");
    }

    #[test]
    fn env_only_is_refused_in_the_file() {
        let l = Layers {
            file: file("[test]\nshapes = \"a\""),
            ..Layers::default()
        };
        let e = merge(&l, &fields()).unwrap_err().to_string();
        assert!(e.contains("test.shapes"), "{e}");
        let l = Layers {
            env: env(&[("KONYOK__TEST__SHAPES", "a")]),
            ..Layers::default()
        };
        assert_eq!(
            merge(&l, &fields()).unwrap()["test"]["shapes"].as_str(),
            Some("a")
        );
    }

    #[test]
    fn env_path_names() {
        assert_eq!(
            env_path("KONYOK__QUANT__DEPTH").as_deref(),
            Some("quant.depth")
        );
        assert_eq!(
            env_path("KONYOK__SPEC__N_MAX").as_deref(),
            Some("spec.n_max")
        );
        assert_eq!(env_path("KONYOK_MDF_DIR"), None);
        assert_eq!(env_path("KONYOK_QGEMV"), None);
        assert_eq!(env_path("KONYOK__"), None);
    }
}

mod doc {
    use super::*;
    use konyok_config::doc::markdown;

    #[test]
    fn sorted_table_with_every_column() {
        let a = Field {
            legacy: Some(("KONYOK_A", Rule::Not0)),
            doc: "Alpha doc.",
            ..field("a.one", Ty::Bool, "true")
        };
        let b = Field {
            env: Some("KONYOK_B"),
            doc: "Beta doc.",
            ..field("b.two", Ty::Int { lo: 0, hi: 4 }, "2")
        };
        let md = markdown(&[&b, &a]);
        let (ia, ib) = (md.find("a.one").unwrap(), md.find("b.two").unwrap());
        assert!(ia < ib, "sorted by path:\n{md}");
        for w in [
            "Alpha doc.",
            "Beta doc.",
            "KONYOK_A",
            "KONYOK_B",
            "KONYOK__A__ONE",
            "true",
        ] {
            assert!(md.contains(w), "{w} missing:\n{md}");
        }
        assert_eq!(md, markdown(&[&a, &b]), "input order does not matter");
    }
}
