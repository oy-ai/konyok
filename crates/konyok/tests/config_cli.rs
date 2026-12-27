// SPDX-License-Identifier: Apache-2.0

//! `konyok config show|doc|check` (6K07) and the global `--engine`, `--spec`, `--mmproj`
//! flags (6K08, module `flags`). Accept: `cargo test -p konyok --test config_cli`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::process::{Command, Output};

fn engine(env: &[(&str, &str)], args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_konyok"));
    c.env_clear().args(args);
    c.envs(env.iter().copied());
    c.output().unwrap()
}
fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}
fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}
/// The `show` line of `path`.
fn line(o: &Output, path: &str) -> String {
    out(o)
        .lines()
        .find(|l| l.split_whitespace().next() == Some(path))
        .unwrap_or_else(|| panic!("no `{path}` line:\n{}", out(o)))
        .to_string()
}
fn serve_toml(body: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("konyok-config-cli-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = d.join(format!("serve-{n}.toml"));
    std::fs::write(&p, body).unwrap();
    p
}

#[test]
fn show_prints_defaults_and_layers() {
    let o = engine(&[], &["config", "show"]);
    assert!(o.status.success(), "{}", err(&o));
    let l = line(&o, "tune.reps");
    assert!(l.contains('0') && l.contains("default"), "{l}");
}

#[test]
fn show_names_the_layer_of_each_value() {
    let f = serve_toml("[engine.tune]\nreps = 4\n");
    let f = f.to_str().unwrap();
    let o = engine(&[], &["config", "show", "--config", f]);
    assert!(o.status.success(), "{}", err(&o));
    assert!(line(&o, "tune.reps").contains("file"));
    let o = engine(
        &[("KONYOK_TUNE_REPS", "6")],
        &["config", "show", "--config", f],
    );
    assert!(
        line(&o, "tune.reps").contains('6') && line(&o, "tune.reps").contains("KONYOK_TUNE_REPS")
    );
    let o = engine(
        &[("KONYOK__TUNE__REPS", "7")],
        &["config", "show", "--config", f],
    );
    assert!(line(&o, "tune.reps").contains('7') && line(&o, "tune.reps").contains("env"));
}

#[test]
fn doc_lists_every_field_sorted() {
    let o = engine(&[], &["config", "doc"]);
    assert!(o.status.success(), "{}", err(&o));
    let md = out(&o);
    let (a, b) = (
        md.find("fusion.disable").unwrap(),
        md.find("tune.reps").unwrap(),
    );
    assert!(a < b);
    assert!(md.contains("KONYOK_TUNE_REPS") && md.contains("KONYOK__TUNE__REPS"));
    assert_eq!(md, out(&engine(&[], &["config", "doc"])), "deterministic");
}

#[test]
fn check_accepts_a_good_file() {
    let f = serve_toml("[engine]\nnumerics = \"exact\"\n[engine.spec]\nmode = \"mtp\"\n");
    let o = engine(&[], &["config", "check", "--config", f.to_str().unwrap()]);
    assert!(o.status.success(), "{}", err(&o));
}

#[test]
fn check_names_the_closest_key() {
    let f = serve_toml("[engine.tune]\nrepz = 4\n");
    let o = engine(&[], &["config", "check", "--config", f.to_str().unwrap()]);
    assert!(!o.status.success());
    let e = err(&o);
    assert!(e.contains("tune.repz") && e.contains("tune.reps"), "{e}");
}

#[test]
fn check_refuses_a_bad_value_and_a_bad_env() {
    let f = serve_toml("[engine.spec]\nmode = \"warp\"\n");
    let f = f.to_str().unwrap();
    let o = engine(&[], &["config", "check", "--config", f]);
    assert!(
        !o.status.success() && err(&o).contains("spec.mode"),
        "{}",
        err(&o)
    );
    let o = engine(&[("KONYOK__TUNE__REPZ", "1")], &["config", "check"]);
    assert!(
        !o.status.success() && err(&o).contains("tune.reps"),
        "{}",
        err(&o)
    );
}

mod flags {
    use super::*;

    #[test]
    fn engine_flag_sets_a_value_over_env() {
        let o = engine(
            &[("KONYOK__TUNE__REPS", "7")],
            &["--engine", "tune.reps=9", "config", "show"],
        );
        assert!(o.status.success(), "{}", err(&o));
        let l = line(&o, "tune.reps");
        assert!(l.contains('9') && l.contains("cli"), "{l}");
    }

    #[test]
    fn engine_flag_repeats_and_works_after_the_command() {
        let o = engine(
            &[],
            &[
                "config",
                "show",
                "--engine",
                "tune.reps=2",
                "--engine",
                "tune.debug=true",
            ],
        );
        assert!(o.status.success(), "{}", err(&o));
        assert!(line(&o, "tune.reps").contains('2'));
        assert!(line(&o, "tune.debug").contains("true"));
    }

    #[test]
    fn engine_flag_unknown_path_names_the_closest() {
        let o = engine(&[], &["--engine", "tune.repz=1", "config", "show"]);
        assert!(!o.status.success());
        assert!(err(&o).contains("tune.reps"), "{}", err(&o));
        let o = engine(&[], &["--engine", "tune.reps=999999", "config", "show"]);
        assert!(!o.status.success(), "out of range");
    }

    #[test]
    fn spec_flag_sets_the_spec_section() {
        let o = engine(
            &[],
            &["--spec", "mode=mtp", "--spec", "n_max=5", "config", "show"],
        );
        assert!(o.status.success(), "{}", err(&o));
        assert!(line(&o, "spec.mode").contains("mtp"));
        assert!(line(&o, "spec.n_max").contains('5'));
    }

    #[test]
    fn mmproj_flag_is_accepted() {
        let o = engine(&[], &["--mmproj", "/x/mmproj.gguf", "config", "show"]);
        assert!(o.status.success(), "{}", err(&o));
    }
}

/// 6S05: `config check --migrate --config <old serve.toml>` prints the new keys for the retired
/// ones: `[metal] precision` → `[engine] numerics`; `[server.scheduler] speculative*` →
/// `[engine.spec]`; per `[[model]]`, `options.extra` `mmproj`, `image_max_tokens` (E8), `mtp`,
/// `dspark`, `drafter`, `draft_max` (E7: `spec`; the sources as `mdf` patches of `attach.draft`,
/// `attach.mtp`; `mtp = false` / `mmproj = false` remove the attachment).
mod migrate {
    use super::*;

    const OLD: &str = r#"
[[model]]
id = "ds41"
path = "/m/ds41.gguf"
[model.options.extra]
mmproj = "/m/ds41-mmproj.gguf"
image_max_tokens = 1024
dspark = "/m/dspark.gguf"
draft_max = 4

[[model]]
id = "q4"
path = "/m/q4.gguf"
[model.options.extra]
mtp = true

[[model]]
id = "q4-nomtp"
path = "/m/q4b.gguf"
[model.options.extra]
mtp = false
mmproj = false

[[model]]
id = "plain"
path = "/m/plain.gguf"

[server.scheduler]
n_slots = 2
speculative = false
speculative_window = 20

[metal]
precision = "half"
prefill_gemm = "half"
"#;

    fn migrate(body: &str) -> Output {
        let p = serve_toml(body);
        engine(
            &[],
            &[
                "config",
                "check",
                "--migrate",
                "--config",
                p.to_str().unwrap(),
            ],
        )
    }

    #[test]
    fn prints_the_new_keys() {
        let o = migrate(OLD);
        assert!(o.status.success(), "{}", err(&o));
        let t = out(&o);
        for want in [
            "[engine]",
            "numerics = \"fast\"",
            "[engine.spec]",
            "mode = \"off\"",
            "window = 20",
            "id = \"ds41\"",
            "mmproj = \"/m/ds41-mmproj.gguf\"",
            "image_max_tokens = 1024",
            "spec = { mode = \"drafter\", n_max = 4 }",
            "attach.vision.src = { path = \"/m/ds41-mmproj.gguf\" }",
            "attach.vision.opts.max_tokens",
            "mdf = { set = { \"attach.draft.src\" = { path = \"/m/dspark.gguf\" } } }",
            "id = \"q4\"",
            "spec = { mode = \"mtp\" }",
            "id = \"q4-nomtp\"",
            "mdf = { set = { \"attach.mtp\" = false } }",
            "mmproj = false",
            "attach.vision = false",
            "[engine.quant.gemm]",
            "tops = \"half\"",
        ] {
            assert!(t.contains(want), "missing `{want}` in:\n{t}");
        }
        let nomtp = t.split("id = \"q4-nomtp\"").nth(1).unwrap();
        assert!(!nomtp.contains("spec ="), "{t}");
        assert!(!t.contains("mode = \"ngram\""), "{t}");
        assert!(!t.contains("\"plain\""), "{t}");
        assert!(!t.contains("n_slots"), "{t}");
    }

    #[test]
    fn the_snippet_parses_as_toml() {
        let o = migrate(OLD);
        let t = out(&o);
        let body: String = t
            .lines()
            .filter(|l| !l.starts_with("# "))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            toml::from_str::<toml::Table>(&body).is_ok(),
            "not TOML:\n{body}"
        );
    }

    #[test]
    fn a_new_file_has_nothing_to_migrate() {
        let o = migrate("[engine]\nnumerics = \"exact\"\n[engine.spec]\nmode = \"ngram\"\n");
        assert!(o.status.success(), "{}", err(&o));
        assert!(out(&o).contains("nothing to migrate"), "{}", out(&o));
    }

    #[test]
    fn needs_a_config() {
        let o = engine(&[], &["config", "check", "--migrate"]);
        assert!(!o.status.success());
        assert!(err(&o).contains("--config"), "{}", err(&o));
    }
}

konyok_backend::with_cube! { const CUBE: bool = true; }
konyok_backend::without_cube! { const CUBE: bool = false; }

/// 6S06: `docs/config.md` is `konyok config doc`; regenerate it with
/// `konyok config doc > docs/config.md` when a knob changes. A build without a CubeCL runtime does not have the
/// `gpu.*` and `kernel.test.*` knobs.
#[test]
fn doc_is_current() {
    let o = engine(&[], &["config", "doc"]);
    assert!(o.status.success(), "{}", err(&o));
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/config.md");
    let have = std::fs::read_to_string(&file).unwrap_or_default();
    let have: String = have
        .split_inclusive('\n')
        .filter(|row| CUBE || !(row.starts_with("| gpu.") || row.starts_with("| kernel.test.")))
        .collect();
    assert!(
        have == out(&o),
        "docs/config.md is stale: run `konyok config doc > docs/config.md`"
    );
}

/// `fast = false` in a model's `[model.options.extra]`, and only there, makes that model exact.
#[cfg(all(target_vendor = "apple", feature = "metal"))]
#[test]
fn a_model_of_the_file_can_be_exact() {
    let served = konyok_server::config::ServeConfig::from_toml(
        "[[model]]\nid = \"exact\"\npath = \"/x\"\n[model.options.extra]\nfast = false\n\
         [[model]]\nid = \"fast\"\npath = \"/x\"\n",
    )
    .unwrap();
    for row in &served.registry.models {
        let options = konyok_exec::plan::opts::Opts::of(&row.options).unwrap();
        assert_eq!(options.exact, row.id == "exact", "{}", row.id);
    }
}

/// `config check` judges the listeners as `serve` does, so a config that `serve` would refuse is
/// found before a restart.
#[test]
fn check_refuses_a_listener_open_to_strangers() {
    let bind = "[[listener]]\nbind = \"0.0.0.0:8080\"\n";
    let run = |command: &[&str], extra: &str| {
        let file = serve_toml(&format!("{bind}{extra}"));
        engine(
            &[],
            &[command, &["--config", file.to_str().unwrap()]].concat(),
        )
    };
    for command in [&["config", "check"][..], &["serve"]] {
        let refused = run(command, "");
        assert!(!refused.status.success());
        let text = err(&refused);
        assert!(text.contains("insecure_open"), "{text}");
        assert!(text.contains("bearer_file"), "{text}");
    }
    for extra in [
        "insecure_open = \"api\"\n",
        "insecure_open = \"all\"\n",
        "bearer_file = \"/keys\"\n",
    ] {
        let checked = run(&["config", "check"], extra);
        assert!(checked.status.success(), "{extra}: {}", err(&checked));
    }
    assert!(
        !run(&["config", "check"], "insecure_open = \"yes\"\n")
            .status
            .success()
    );
}
