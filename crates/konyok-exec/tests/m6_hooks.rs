// SPDX-License-Identifier: Apache-2.0

//! M6 hooks (): the konyok-graph trait hooks konyok-exec
//! answers. One module per rows:
//! * `members::` = 6S02a: `ModelArch::member_files` of `GraphArch` / `EmbeddedArch`
//!   (`konyok_exec::arch::member_files`).
//! * `attach::` = 6S03a: `ModelArch::attachments` (`konyok_exec::arch::attachments`).
//! * `lock::` = 6S04a: `GraphModel::lock` / `Model::lock_status` (per-model `plan.lock`).
//!
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_graph::{EstimateRequest, LoadOptions, ModelArch};
use konyok_loader::source::WeightSource;
use m5::*;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A scratch dir holding copies of `files` (name, source).
fn dir_with(tag: &str, files: &[(&str, &Path)]) -> PathBuf {
    let d = konyok_testkit::tiny::scratch_dir(&format!("m6-hooks-{tag}"));
    for (name, src) in files {
        std::fs::copy(src, d.join(name)).unwrap();
    }
    d
}

/// The identity composition `c.mdf.yaml` of a tiny qwen3 `a.gguf` in a fresh dir.
fn compose(tag: &str) -> PathBuf {
    let t = tiny("qwen3", false);
    let d = dir_with(tag, &[("a.gguf", &t)]);
    compose_file(
        &d,
        "c.mdf.yaml",
        &[("a", "{path: a.gguf}")],
        "a",
        &identity_parts(1, 2),
    )
}

/// The tiny qwen35 as `a.gguf` in a fresh dir, the tiny qwen35v encoder as `enc.gguf` beside it
/// (not a sibling match: the built-in `attach.vision` looks for `*mmproj*.gguf`).
fn qwen35_dir(tag: &str) -> PathBuf {
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/vision/tiny/qwen35v.gguf");
    dir_with(
        tag,
        &[("a.gguf", &tiny("qwen35", false)), ("enc.gguf", &fixture)],
    )
}

/// The registry's `mmproj = <enc>` (6S01: the patch `attach.vision.src = {path}`).
fn vision_on(enc: &Path) -> serde_json::Value {
    serde_json::json!({"mdf": {"set": {"attach.vision.src": {"path": enc.display().to_string()}}}})
}

/// `f(arch, request)` for `src` (`arch` = `GraphArch { id }`) and, when `embedded`, the same
/// for `EmbeddedArch`.
fn with_req<T>(
    id: &'static str,
    src: Arc<dyn WeightSource>,
    extra: serde_json::Value,
    f: impl Fn(&dyn ModelArch, &EstimateRequest<'_>) -> T,
) -> (T, Option<T>) {
    let o = LoadOptions {
        extra,
        ..opts(konyok_ops::NumericsProfile::F32)
    };
    let g = konyok_exec::arch::GraphArch { id };
    let resolved = g.resolve(src.as_ref()).unwrap();
    let req = EstimateRequest {
        path: src.path(),
        source: src.as_ref(),
        resolved: &resolved,
        options: &o,
    };
    let e = (src.format() == "mdf").then(|| f(&konyok_exec::arch_embedded::EmbeddedArch, &req));
    (f(&g, &req), e)
}

fn gguf(p: &Path) -> Arc<dyn WeightSource> {
    Arc::from(konyok_loader::open_weights(p).unwrap())
}

fn names(v: &[PathBuf]) -> BTreeSet<String> {
    v.iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect()
}

mod members {
    use super::*;

    #[test]
    fn a_compose_file_lists_its_members_and_itself() {
        let f = compose("members-compose");
        let (g, e) = with_req("qwen3", open_mdf(&f), serde_json::Value::Null, |a, r| {
            a.member_files(r).unwrap()
        });
        assert_eq!(
            names(&g),
            BTreeSet::from(["a.gguf".into(), "c.mdf.yaml".into()])
        );
        assert_eq!(Some(&g), e.as_ref());
        let mut s = g.clone();
        s.sort();
        s.dedup();
        assert_eq!(s, g);
        assert!(g.iter().all(|p| p.is_file()), "{g:?}");
    }

    #[test]
    fn a_plain_checkpoint_is_its_file_and_its_attachments() {
        let d = qwen35_dir("members-plain");
        let a = d.join("a.gguf");
        let (g, _) = with_req("qwen35", gguf(&a), serde_json::Value::Null, |x, r| {
            x.member_files(r).unwrap()
        });
        assert_eq!(names(&g), BTreeSet::from(["a.gguf".into()]));
        let on = vision_on(&d.join("enc.gguf"));
        let (g, _) = with_req("qwen35", gguf(&a), on, |x, r| x.member_files(r).unwrap());
        assert_eq!(
            names(&g),
            BTreeSet::from(["a.gguf".into(), "enc.gguf".into()])
        );
    }
}

mod attach {
    use super::*;

    #[test]
    fn a_vision_attachment_names_its_file() {
        let d = qwen35_dir("attach-on");
        let on = vision_on(&d.join("enc.gguf"));
        let (g, _) = with_req("qwen35", gguf(&d.join("a.gguf")), on, |x, r| {
            x.attachments(r).unwrap()
        });
        assert_eq!(g.len(), 1, "{g:?}");
        assert_eq!((g[0].id.as_str(), g[0].kind.as_str()), ("vision", "vision"));
        assert_eq!(names(&g[0].files), BTreeSet::from(["enc.gguf".into()]));
    }

    #[test]
    fn none_without_an_attachment() {
        let d = qwen35_dir("attach-off");
        let (g, _) = with_req(
            "qwen35",
            gguf(&d.join("a.gguf")),
            serde_json::Value::Null,
            |x, r| x.attachments(r).unwrap(),
        );
        assert!(g.is_empty(), "{g:?}");
        let (g, e) = with_req(
            "qwen3",
            open_mdf(&compose("attach-compose")),
            serde_json::Value::Null,
            |x, r| x.attachments(r).unwrap(),
        );
        assert!(g.is_empty() && e.unwrap().is_empty(), "{g:?}");
    }
}

mod lock {
    use super::*;
    use konyok_graph::{LoadRequest, LockInfo, Model};
    use konyok_ir::{CallClass, SeqBucket, TBucket};

    /// The device class of the test device (`DeviceKind`, lower case).
    fn class() -> String {
        format!("{:?}", dev().1.kind).to_lowercase()
    }

    /// The tiny qwen3 loaded by `GraphArch` with `kernel_force` = `force`.
    fn load(force: &[(&str, &str)]) -> konyok_core::Result<konyok_exec::model::GraphModel> {
        let path = tiny("qwen3", false);
        let (device, caps) = dev();
        let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
        let mut o = opts(konyok_ops::NumericsProfile::F32);
        o.kernel_force = force
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let g = konyok_exec::arch::GraphArch { id: "qwen3" };
        g.load_graph(LoadRequest {
            path: &path,
            source: src.clone(),
            resolved: g.resolve(src.as_ref()).unwrap(),
            transforms: Default::default(),
            device,
            caps,
            options: &o,
        })
    }

    fn cc(t: TBucket) -> CallClass {
        CallClass {
            t,
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        }
    }

    /// A `plan.lock` of `m`'s own tilings of `{t: One}` and `{t: Many}` with header `device`.
    fn lock_text(m: &konyok_exec::model::GraphModel, device: &str) -> String {
        let mut s = format!(
            "engine test\nmdf {} {}\ndevice {device}\nconfig {}\n",
            m.r.id,
            m.r.sha256,
            konyok_config::get().sha256
        );
        for (label, t) in [("decode", TBucket::One), ("prefill", TBucket::Many)] {
            let cx = konyok_ir::SelectCx {
                g: &m.g,
                class: cc(t),
                numerics: konyok_ir::kernel::Numerics::Exact,
                backend: konyok_ir::kernel::Backend::Burn,
                caps: None,
            };
            let steps = m
                .plans
                .lock()
                .unwrap()
                .get_or_build(&m.g, &cx)
                .unwrap()
                .to_vec();
            let p = konyok_plan::plan::Plan {
                class: cc(t),
                steps,
                preps: vec![],
                arena: Default::default(),
                decl: Default::default(),
                bytes: Default::default(),
            };
            s.push_str(&format!(
                "class {label}\n{}",
                konyok_plan::lock::text(&p, &m.g)
            ));
        }
        s
    }

    #[test]
    fn off_by_default() {
        let m = load(&[]).unwrap();
        let want = LockInfo {
            mode: "off".into(),
            id: None,
            device: class(),
            note: None,
        };
        assert_eq!(m.lock_status(), Some(want));
    }

    #[test]
    fn auto_without_a_builtin_lock_is_unlocked_with_a_note() {
        let m = load(&[("kernels.lock", "auto")]).unwrap();
        let l = m.lock_status().unwrap();
        assert_eq!((l.mode.as_str(), l.id.as_deref()), ("auto", None));
        assert_eq!(l.device, class());
        assert!(l.note.is_some(), "{l:?}");
    }

    #[test]
    fn a_lock_file_pins_and_is_reported() {
        let m = load(&[]).unwrap();
        let d = konyok_testkit::tiny::scratch_dir("m6-hooks-lock-file");
        let f = d.join("qwen3.test.lock");
        std::fs::write(&f, lock_text(&m, &class())).unwrap();
        let p = f.to_str().unwrap();
        let locked = load(&[("kernels.lock", p)]).unwrap();
        let l = locked.lock_status().unwrap();
        assert_eq!(l.mode, p);
        assert_eq!(l.id.as_deref(), Some("qwen3.test"));
        assert_eq!(l.note, None);
        assert!(locked.plans.lock().unwrap().locked(cc(TBucket::One)));
    }

    #[test]
    fn a_lock_file_of_another_device_class_is_a_load_error() {
        let m = load(&[]).unwrap();
        let d = konyok_testkit::tiny::scratch_dir("m6-hooks-lock-dev");
        let f = d.join("qwen3.nodev.lock");
        std::fs::write(&f, lock_text(&m, "nodev")).unwrap();
        let e = load(&[("kernels.lock", f.to_str().unwrap())])
            .expect_err("device class mismatch")
            .to_string();
        assert!(e.contains("nodev") && e.contains(&class()), "{e}");
    }

    #[test]
    fn a_lock_file_of_another_mdf_is_a_load_error() {
        let m = load(&[]).unwrap();
        let d = konyok_testkit::tiny::scratch_dir("m6-hooks-lock-sha");
        let f = d.join("qwen3.sha.lock");
        std::fs::write(&f, lock_text(&m, &class()).replace(&m.r.sha256, "00")).unwrap();
        let e = load(&[("kernels.lock", f.to_str().unwrap())])
            .expect_err("mdf sha mismatch")
            .to_string();
        assert!(e.contains("plan.lock"), "{e}");
    }

    #[test]
    fn per_load_fusion_disable_still_works() {
        let all: Vec<&str> = konyok_ir::KernelRegistry::all()
            .into_iter()
            .filter(|k| k.decl().lifted)
            .map(|k| k.id())
            .collect();
        let m = load(&[("fusion.disable", &all.join(","))]).unwrap();
        let preps = m.preps.lock().unwrap();
        assert!(
            preps.keys().all(|(id, _)| !all.contains(id)),
            "{:?}",
            preps.keys()
        );
    }
}
