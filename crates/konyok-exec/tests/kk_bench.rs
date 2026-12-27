// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C7: the keep-or-kill bench driver of `tools/gates/kk.sh` (all `#[ignore]`d; the
//! script sets the env). Pairs are the `konyok_kernel::kk::KkRegistry` entries of konyok-quant, konyok-attn
//! and konyok-gdn (`src/kk/<pair>.rs`, T-KK).
//!
//! - `kk_time`: `KONYOK_KK_DEVICE` (`metal:0`, `vulkan:0`, `cuda:0`, `cpu`), `KONYOK_KK_OUT` (JSON file),
//!   `KONYOK_KK_PAIRS` (comma list; empty = every pair of the device's back ends, [`backends_of`]),
//!   `KONYOK_KK_FAKE=1` (deterministic fake medians, no device: the pipeline check). Writes
//!   `{"device", "times": {pair: [KkTime]}, "errors": {pair: msg}}`.
//! - `kk_verdict`: `KONYOK_KK_DIR` (the `*.json` of `kk_time`): per pair, the timings of every device
//!   whose back ends include the pair's, then `konyok_kernel::kk::verdict` → `verdict.toml` there
//!   (`missing` when a pair has no timing or an error on some device of its back end).
//! - `kk_check`: `KONYOK_KK_DEVICE`, `KONYOK_KK_PAIRS`: `KeepOrKill::check` on each shape of each pair.
//!
//! Accept (the pipeline, no GPU): `tools/gates/kk.sh --dry`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

konyok_backend::with_cube! {
    use konyok_kernel::kk::{KeepOrKill, KkRegistry, KkShape, KkTime, Verdict};
    use std::collections::BTreeMap;

    fn link() {
        konyok_core::link_plugins!(konyok_quant, konyok_attn, konyok_gdn, konyok_format_kquant, konyok_format_prism, konyok_backend_cuda);
    }

    /// The back ends a device times (a `cube` pair runs on every CubeCL device but Metal-native).
    pub fn backends_of(device: &str) -> &'static [&'static str] {
        match device.split(':').next().unwrap_or("") {
            "metal" => &["metal", "cube"],
            "cuda" => &["cuda", "cube"],
            _ => &["cube"],
        }
    }

    fn env(k: &str) -> String {
        std::env::var(k).unwrap_or_default()
    }

    fn pairs(device: &str) -> Vec<&'static dyn KeepOrKill> {
        let want: Vec<String> = env("KONYOK_KK_PAIRS").split(',').filter(|s| !s.is_empty()).map(String::from).collect();
        let mut v: Vec<&'static dyn KeepOrKill> = KkRegistry::all()
            .into_iter()
            .filter(|e| if want.is_empty() { backends_of(device).contains(&e.backend()) } else { want.iter().any(|w| w == e.id()) })
            .collect();
        v.sort_by_key(|e| e.id());
        v
    }

    /// FNV-1a over the words of a fake timing (deterministic across runs and hosts).
    fn fnv(s: &str) -> u64 {
        s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
    }

    fn fake(device: &str, pair: &str, s: &KkShape) -> KkTime {
        let h = fnv(&format!("{device}|{pair}|{}|{}|{}|{}", s.fmt, s.rows, s.cols, s.t));
        KkTime {
            device: device.to_string(),
            shape: s.clone(),
            incumbent_ns: 1000.0 + (h % 200) as f64,
            contender_ns: 1000.0 + ((h >> 16) % 200) as f64,
        }
    }

    /// The shapes a pair is timed on; a stub's empty list times one fake shape per format so the
    /// fake pipeline covers every registered pair.
    fn shapes_of(e: &dyn KeepOrKill, fake_mode: bool) -> Vec<KkShape> {
        let s = e.shapes();
        if s.is_empty() && fake_mode {
            let f = e.formats().first().copied().unwrap_or("f32");
            return vec![KkShape { fmt: f.to_string(), rows: 64, cols: 256, t: 1 }];
        }
        s
    }

    #[test]
    #[ignore = "tools/gates/kk.sh"]
    fn kk_time() {
        link();
        let (device, out, fake_mode) = (env("KONYOK_KK_DEVICE"), env("KONYOK_KK_OUT"), env("KONYOK_KK_FAKE") == "1");
        assert!(!device.is_empty() && !out.is_empty(), "KONYOK_KK_DEVICE and KONYOK_KK_OUT");
        let dev = if fake_mode { None } else { Some(konyok_backend::open(&device.parse().unwrap()).unwrap()) };
        let (mut times, mut errors) = (BTreeMap::new(), BTreeMap::new());
        for e in pairs(&device) {
            let mut v = Vec::new();
            for s in shapes_of(e, fake_mode) {
                let t = match &dev {
                    None => Ok(fake(&device, e.id(), &s)),
                    Some(d) => e.time(d, &s),
                };
                match t {
                    Ok(t) => v.push(t),
                    Err(err) => {
                        errors.insert(e.id().to_string(), format!("{s:?}: {err}"));
                        break;
                    }
                }
            }
            if v.is_empty() && !errors.contains_key(e.id()) {
                errors.insert(e.id().to_string(), "no shapes".into());
            }
            times.insert(e.id().to_string(), v);
        }
        let doc = serde_json::json!({"device": device, "times": times, "errors": errors});
        std::fs::write(&out, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
        println!("kk_time: {device}: {} pairs, {} errors -> {out}", times.len(), errors.len());
    }

    #[test]
    #[ignore = "tools/gates/kk.sh --check"]
    fn kk_check() {
        link();
        let device = env("KONYOK_KK_DEVICE");
        let dev = konyok_backend::open(&device.parse().unwrap()).unwrap();
        let mut bad = Vec::new();
        for e in pairs(&device) {
            for s in e.shapes() {
                if let Err(err) = e.check(&dev, &s) {
                    bad.push(format!("{} {s:?}: {err}", e.id()));
                }
            }
        }
        assert!(bad.is_empty(), "kk check:\n{}", bad.join("\n"));
    }

    #[test]
    #[ignore = "tools/gates/kk.sh --verdict"]
    fn kk_verdict() {
        link();
        let dir = std::path::PathBuf::from(env("KONYOK_KK_DIR"));
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
        files.sort();
        let docs: Vec<serde_json::Value> = files.iter().map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()).collect();
        let mut entries: Vec<&'static dyn KeepOrKill> = KkRegistry::all();
        entries.sort_by_key(|e| e.id());
        let mut text = String::from(
            "# baseline/kk/verdict.toml: generated by tools/gates/kk.sh --verdict from baseline/kk/<device>.json\n\
             # (konyok_kernel::kk::verdict: keep iff on some device of the back end and some shape the incumbent's\n\
             # median is >= 3 % below the contender's). O signs it; M4-X13 deletes every `kill`.\n\
             # verdict = keep | kill | missing (no timing, or an error on a device of the back end).\n\n",
        );
        let (mut keep, mut kill, mut missing) = (0, 0, 0);
        for e in entries {
            let mut times: Vec<KkTime> = Vec::new();
            let mut devices = Vec::new();
            let mut why = None;
            for d in &docs {
                let dev = d["device"].as_str().unwrap_or("");
                if !backends_of(dev).contains(&e.backend()) {
                    continue;
                }
                if let Some(err) = d["errors"].get(e.id()).and_then(|v| v.as_str()) {
                    why = Some(format!("{dev}: {err}"));
                }
                if let Some(t) = d["times"].get(e.id()) {
                    let t: Vec<KkTime> = serde_json::from_value(t.clone()).unwrap();
                    if !t.is_empty() {
                        devices.push(dev.to_string());
                    }
                    times.extend(t);
                }
            }
            let v = match (&why, konyok_kernel::kk::verdict(&times)) {
                (None, Ok(Verdict::Keep)) => { keep += 1; "keep" }
                (None, Ok(Verdict::Kill)) => { kill += 1; "kill" }
                (Some(_), _) | (_, Err(_)) => { missing += 1; "missing" }
            };
            let best = times.iter().map(|t| t.incumbent_ns / t.contender_ns).fold(f64::INFINITY, f64::min);
            text += &format!(
                "[{}]\nbackend = {:?}\nincumbent = {:?}\ncontender = {:?}\nverdict = {:?}\ndevices = {:?}\nbest_ratio = {}\n{}\n",
                e.id(), e.backend(), e.incumbent(), e.contender(), v, devices,
                if best.is_finite() { format!("{best:.4}") } else { "nan".into() },
                why.map(|w| format!("note = {w:?}\n")).unwrap_or_default()
            );
        }
        let p = dir.join("verdict.toml");
        std::fs::write(&p, text).unwrap();
        println!("kk_verdict: {keep} keep, {kill} kill, {missing} missing -> {}", p.display());
    }
}
