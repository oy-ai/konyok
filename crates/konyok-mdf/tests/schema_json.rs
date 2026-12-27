// SPDX-License-Identifier: Apache-2.0

//! The JSON Schema of the MDF document (`docs/mdf.schema.json`), derived from the serde types of
//! `konyok_mdf::schema` with schemars. The test fails when the checked-in file is stale; regenerate
//! with `KONYOK_BLESS=1 cargo test -p konyok-mdf --test schema_json`. Every `models/*.mdf.yaml` must
//! validate against it (YAML → [`konyok_mdf::Node`] → `serde_json::Value`), and `deny_unknown_fields`
//! must show as `additionalProperties: false`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_mdf::Limits;
use konyok_mdf::schema::Mdf;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn generate() -> String {
    let schema = schemars::schema_for!(Mdf);
    let mut text = serde_json::to_string_pretty(&schema).unwrap();
    text.push('\n');
    text
}

fn yaml_to_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap();
    let node = konyok_mdf::yaml::parse(&text, &Limits::default())
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::to_value(&node).unwrap()
}

fn model_files() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(root().join("models"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with(".mdf.yaml"))
        .collect();
    v.sort();
    v
}

fn errors(validator: &jsonschema::Validator, doc: &Value) -> Vec<String> {
    validator
        .iter_errors(doc)
        .map(|e| format!("{} at {}", e, e.instance_path))
        .collect()
}

fn collect_refs(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(m) => {
            if let Some(Value::String(r)) = m.get("$ref") {
                out.push(r.clone());
            }
            m.values().for_each(|x| collect_refs(x, out));
        }
        Value::Array(a) => a.iter().for_each(|x| collect_refs(x, out)),
        _ => {}
    }
}

#[test]
fn schema_json() {
    let text = generate();
    let schema: Value = serde_json::from_str(&text).unwrap();

    let file = root().join("docs/mdf.schema.json");
    if konyok_config::section::<Bless>().bless {
        std::fs::write(&file, &text).unwrap();
    } else {
        let have = std::fs::read_to_string(&file).unwrap_or_default();
        assert!(
            have == text,
            "{} is stale: run KONYOK_BLESS=1 cargo test -p konyok-mdf --test schema_json",
            file.display()
        );
    }

    jsonschema::meta::validate(&schema).unwrap();
    assert_eq!(
        schema["additionalProperties"],
        json!(false),
        "Mdf (top level)"
    );
    let defs = &schema["$defs"];
    for name in [
        "Block",
        "Source",
        "TensorFull",
        "Kinds",
        "Quirk",
        "Preprocess",
    ] {
        assert_eq!(defs[name]["additionalProperties"], json!(false), "{name}");
    }

    let mut refs = Vec::new();
    collect_refs(&schema, &mut refs);
    for r in &refs {
        let name = r
            .strip_prefix("#/$defs/")
            .unwrap_or_else(|| panic!("ref {r}"));
        assert!(defs.get(name).is_some(), "dangling {r}");
    }
    let mut generator = schemars::generate::SchemaSettings::draft2020_12().into_generator();
    generator.subschema_for::<konyok_mdf::schema::Repeat>();
    let repeat = serde_json::to_value(&generator.definitions()["Repeat"]).unwrap();
    let inlined = defs["Stmt"]["anyOf"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|v| v["properties"].get("repeat"))
        .expect("Stmt has a repeat form");
    assert_eq!(inlined, &repeat, "Stmt.repeat != Repeat");

    let validator = jsonschema::validator_for(&schema).unwrap();
    let models = model_files();
    assert!(!models.is_empty());
    for path in &models {
        let doc = yaml_to_json(path);
        let errs = errors(&validator, &doc);
        assert!(
            errs.is_empty(),
            "{}:\n  {}",
            path.display(),
            errs.join("\n  ")
        );
        let node =
            konyok_mdf::yaml::parse(&std::fs::read_to_string(path).unwrap(), &Limits::default())
                .unwrap();
        konyok_mdf::schema::from_node(&node).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    eprintln!(
        "schema_json: {} bytes, {} models valid",
        text.len(),
        models.len()
    );

    let base = yaml_to_json(&models[0]);
    let reject = |what: &str, edit: &dyn Fn(&mut Value)| {
        let mut doc = base.clone();
        edit(&mut doc);
        assert!(!validator.is_valid(&doc), "{what} must be rejected");
    };
    reject("unknown top-level key", &|d| {
        d["bogus"] = json!(1);
    });
    reject("unknown key in a block", &|d| {
        let b = d["blocks"]
            .as_object_mut()
            .unwrap()
            .values_mut()
            .next()
            .unwrap();
        b["bogus"] = json!(1);
    });
    reject("unknown key in an op", &|d| {
        let b = d["blocks"]
            .as_object_mut()
            .unwrap()
            .values_mut()
            .next()
            .unwrap();
        b["body"][0]["bogus"] = json!(1);
    });
    reject("unknown key in match", &|d| {
        d["match"] = json!({"gguf_architecture": ["x"], "bogus": 1});
    });
    reject("unknown family", &|d| {
        d["family"] = json!("bogus");
    });
    reject("statement without a first-class key", &|d| {
        d["graph"] = json!([{"bogus": 1}]);
    });
}

/// Group `mdf.test` (6Kx): rewrite the checked-in schema. Env only (E3); defined here, its only
/// reader.
#[derive(Debug, Clone, PartialEq, konyok_config::Knobs)]
#[knobs(section = "mdf.test")]
pub struct Bless {
    /// Rewrite `docs/mdf.schema.json` from the current types.
    #[knob(default = false, env_only, legacy = "KONYOK_BLESS", rule = "is1")]
    pub bless: bool,
}
