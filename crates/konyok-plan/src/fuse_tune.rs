// SPDX-License-Identifier: Apache-2.0

//! Fusion tuning: which fused kernel won on which device, measured. [`FuseCache`] records the
//! median time of every candidate kernel for a [`FuseKey`] and keeps the fastest; [`off_set_for`]
//! turns the recorded choices into the `off` set that [`crate::fuse::tile`] takes, so tiling can
//! prefer the measured winner over the static rank.

use konyok_core::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The JSON schema version of the cache file.
const CACHE_VERSION: u64 = 1;

/// Where a fusion choice was measured: a device, the root op of the fragment and its shape.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct FuseKey {
    /// The device id the timings came from.
    pub device: String,
    /// The brick op of the fragment root.
    pub root_op: String,
    /// The shape of the fragment root value.
    pub shape: Vec<u64>,
}

/// The tuned choice for one [`FuseKey`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FuseChoice {
    /// Kernel ids to disable: the `off` set [`crate::fuse::tile`] takes.
    pub off: BTreeSet<String>,
}

/// Measured fusion choices per [`FuseKey`].
#[derive(Debug, Clone, Default)]
pub struct FuseCache {
    choices: BTreeMap<FuseKey, FuseChoice>,
}

impl FuseCache {
    /// The recorded choice for `key`, if any.
    pub fn get(&self, key: &FuseKey) -> Option<&FuseChoice> {
        self.choices.get(key)
    }

    /// Records the measured candidates of `key` and keeps the fastest.
    ///
    /// `candidates` pairs every kernel id with its median time in microseconds, listed in the
    /// order the static selection prefers them: highest `decl().rank` first, ties to the smaller
    /// kernel id. The lowest median wins; a tie keeps the earlier candidate (higher rank). The
    /// choice disables every other candidate; a later `record` replaces the earlier choice.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when `candidates` is empty or a median is not finite and
    /// non-negative.
    pub fn record(&mut self, key: FuseKey, candidates: &[(&str, f64)]) -> Result<()> {
        if candidates.is_empty() {
            return Err(Error::InvalidInput(String::from("fusion: no candidates")));
        }
        for &(id, median) in candidates {
            if !median.is_finite() || median < 0.0 {
                return Err(Error::InvalidInput(format!(
                    "fusion candidate {id}: median {median}"
                )));
            }
        }
        let mut best = candidates[0];
        for &candidate in &candidates[1..] {
            if candidate.1 < best.1 {
                best = candidate;
            }
        }
        let off = candidates
            .iter()
            .map(|candidate| candidate.0)
            .filter(|id| *id != best.0)
            .map(str::to_string)
            .collect();
        self.choices.insert(key, FuseChoice { off });
        Ok(())
    }

    /// Writes the cache to `path` as versioned JSON.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the file cannot be written, [`Error::Internal`] when the cache cannot
    /// be encoded.
    pub fn save(&self, path: &Path) -> Result<()> {
        let items: Vec<serde_json::Value> = self
            .choices
            .iter()
            .map(|(key, choice)| {
                serde_json::json!({
                    "device": key.device, "root_op": key.root_op,
                    "shape": key.shape, "off": choice.off,
                })
            })
            .collect();
        let doc = serde_json::json!({ "version": CACHE_VERSION, "items": items });
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| Error::Internal(format!("fuse cache encode: {e}")))?;
        std::fs::write(path, text.as_bytes()).map_err(|e| Error::Io {
            context: format!("write {}", path.display()),
            source: e,
        })
    }

    /// Reads a cache written by [`FuseCache::save`] from `path`.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the file cannot be read, [`Error::Format`] when the file is not the
    /// expected JSON or carries a version other than [`CACHE_VERSION`].
    pub fn load(path: &Path) -> Result<FuseCache> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Io {
            context: format!("read {}", path.display()),
            source: e,
        })?;
        let doc: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| Error::Format(format!("fuse cache: {e}")))?;
        let version = doc
            .get("version")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| Error::Format(String::from("fuse cache: no version")))?;
        if version != CACHE_VERSION {
            return Err(Error::Format(format!(
                "fuse cache: version {version}, want {CACHE_VERSION}"
            )));
        }
        let items = doc
            .get("items")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| Error::Format(String::from("fuse cache: no items")))?;
        let mut choices = BTreeMap::new();
        for item in items {
            let device = parse_string(item, "device")?;
            let root_op = parse_string(item, "root_op")?;
            let shape = parse_dims(item, "shape")?;
            let off = parse_off(item)?;
            let key = FuseKey {
                device,
                root_op,
                shape,
            };
            choices.insert(key, FuseChoice { off });
        }
        Ok(FuseCache { choices })
    }
}

/// The union of the recorded off sets of `keys`; keys without a choice contribute nothing.
pub fn off_set_for(cache: &FuseCache, keys: &[FuseKey]) -> BTreeSet<String> {
    let mut off = BTreeSet::new();
    for key in keys {
        if let Some(choice) = cache.get(key) {
            off.extend(choice.off.iter().cloned());
        }
    }
    off
}

/// The string field `name` of `item`.
fn parse_string(item: &serde_json::Value, name: &str) -> Result<String> {
    item.get(name)
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| Error::Format(format!("fuse cache: no `{name}`")))
}

/// The array of non-negative integers in the field `name` of `item`.
fn parse_dims(item: &serde_json::Value, name: &str) -> Result<Vec<u64>> {
    let values = item
        .get(name)
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| Error::Format(format!("fuse cache: `{name}` is not an array")))?;
    values
        .iter()
        .map(serde_json::Value::as_u64)
        .collect::<Option<Vec<u64>>>()
        .ok_or_else(|| Error::Format(format!("fuse cache: `{name}` holds a non-integer")))
}

/// The off set of one entry.
fn parse_off(item: &serde_json::Value) -> Result<BTreeSet<String>> {
    let values = item
        .get("off")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| Error::Format(String::from("fuse cache: no `off`")))?;
    let ids = values
        .iter()
        .map(serde_json::Value::as_str)
        .collect::<Option<Vec<&str>>>()
        .ok_or_else(|| Error::Format(String::from("fuse cache: a non-string in `off`")))?;
    Ok(ids.into_iter().map(String::from).collect())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::{FuseCache, FuseKey, off_set_for};
    use konyok_core::{Error, Plugin, Result};
    use konyok_ir::kernel::{Backend, Encoder, LoadCx, Numerics, Prep, Ran, RunCx};
    use konyok_ir::ty::Attrs;
    use konyok_ir::{
        CallClass, Dim, Graph, Kernel, KernelDecl, Match, Node, Pat, SelectCx, SeqBucket, Sig,
        TBucket, VKind, VTy, Value,
    };
    use std::collections::BTreeSet;

    /// A test kernel: an id and a declaration; it never runs.
    #[derive(Debug)]
    struct TestKernel {
        id: &'static str,
        spec: &'static KernelDecl,
    }

    impl Plugin for TestKernel {
        fn id(&self) -> &'static str {
            self.id
        }
    }

    impl Kernel for TestKernel {
        fn decl(&self) -> &'static KernelDecl {
            self.spec
        }
        fn guard(&self, _m: &Match, _context: &SelectCx<'_>) -> bool {
            true
        }
        fn prepare(&self, _m: &Match, _load: &mut LoadCx<'_>) -> Result<Prep> {
            Err(Error::Unsupported(String::from("test kernel")))
        }
        fn run(&self, _m: &Match, _p: &Prep, _context: &mut RunCx<'_, '_>) -> Result<Ran> {
            Err(Error::Unsupported(String::from("test kernel")))
        }
        fn emit(&self, _m: &Match, _p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
            Err(Error::Unsupported(String::from("test kernel")))
        }
    }

    static ACT_PATTERN: Pat = Pat::Op {
        brick: "t_act",
        args: &[],
        bind: "root",
        export: true,
    };

    const fn kernel_spec(pat: &'static Pat, rank: i32) -> KernelDecl {
        KernelDecl {
            pat,
            backend: Backend::Burn,
            formats: &[],
            numerics: Numerics::Exact,
            rank,
            lifted: false,
        }
    }

    const fn test_kernel(id: &'static str, spec: &'static KernelDecl) -> TestKernel {
        TestKernel { id, spec }
    }

    static FUSED_SPEC: KernelDecl = kernel_spec(&ACT_PATTERN, 10);
    static UNFUSED_SPEC: KernelDecl = kernel_spec(&ACT_PATTERN, 0);
    static FUSED_KERNEL: TestKernel = test_kernel("k_fused", &FUSED_SPEC);
    static UNFUSED_KERNEL: TestKernel = test_kernel("k_unfused", &UNFUSED_SPEC);

    fn fuse_key(device: &str, root_op: &str, shape: &[u64]) -> FuseKey {
        FuseKey {
            device: String::from(device),
            root_op: String::from(root_op),
            shape: shape.to_vec(),
        }
    }

    /// One node of op `t_act` with one output value; both test kernels cover it.
    fn tiny_graph() -> Graph {
        let node = Node {
            op: "t_act",
            name: String::from("act0"),
            layer: None,
            ins: Vec::new(),
            outs: vec![0],
            attrs: Attrs::default(),
            sig: Sig {
                outs: Vec::new(),
                weights: Vec::new(),
                state: None,
            },
            w: Vec::new(),
            state_id: None,
            state: None,
        };
        Graph {
            nodes: vec![node],
            vals: vec![Value {
                ty: VTy::new(VKind::Act, &[Dim::T]),
                src: Some(0),
            }],
            states: Vec::new(),
            state_slots: Vec::new(),
            logits: None,
            taps: None,
        }
    }

    fn select_ctx(graph: &Graph) -> SelectCx<'_> {
        SelectCx {
            g: graph,
            class: CallClass {
                t: TBucket::One,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            numerics: Numerics::Exact,
            backend: Backend::Burn,
            caps: None,
        }
    }

    #[test]
    fn fuse_tune_picks_faster() {
        let mut cache = FuseCache::default();
        let key = fuse_key("radv", "t_glu", &[2, 16]);
        let candidates = [("k_fused", 21.0), ("k_unfused", 7.5)];
        cache.record(key.clone(), &candidates).unwrap();
        let want = BTreeSet::from([String::from("k_fused")]);
        assert_eq!(cache.get(&key).unwrap().off, want);
        let candidates = [("k_fused", 3.0), ("k_unfused", 9.0)];
        cache.record(key.clone(), &candidates).unwrap();
        let want = BTreeSet::from([String::from("k_unfused")]);
        assert_eq!(cache.get(&key).unwrap().off, want);
    }

    #[test]
    fn fuse_tune_tie_keeps_rank() {
        let mut cache = FuseCache::default();
        let key = fuse_key("metal", "t_act", &[4]);
        let candidates = [("k_fused", 12.0), ("k_unfused", 12.0)];
        cache.record(key.clone(), &candidates).unwrap();
        let off = off_set_for(&cache, &[key]);
        let want = BTreeSet::from([String::from("k_unfused")]);
        assert_eq!(off, want);
    }

    #[test]
    fn fuse_tune_round_trip() {
        let mut cache = FuseCache::default();
        let key = fuse_key("metal", "t_glu", &[2, 8, 16]);
        let candidates = [("k_fused", 6.5), ("k_unfused", 9.0)];
        cache.record(key.clone(), &candidates).unwrap();
        let path = std::env::temp_dir().join("konyok-fuse-tune.json");
        cache.save(&path).unwrap();
        let loaded = FuseCache::load(&path).unwrap();
        assert_eq!(loaded.get(&key), cache.get(&key));
        std::fs::write(&path, br#"{"version": 2}"#).unwrap();
        assert!(FuseCache::load(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn fuse_tune_unknown_key_keeps_static() {
        let mut cache = FuseCache::default();
        let recorded = fuse_key("metal", "t_act", &[4]);
        let candidates = [("k_fused", 20.0), ("k_unfused", 8.0)];
        cache.record(recorded, &candidates).unwrap();
        let unknown = fuse_key("radv", "t_act", &[4]);
        let off = off_set_for(&cache, &[unknown]);
        assert!(off.is_empty());
    }

    #[test]
    fn fuse_tune_off_set_feeds_tile() {
        let graph = tiny_graph();
        let ctx = select_ctx(&graph);
        let kernels: Vec<&'static dyn Kernel> = vec![&FUSED_KERNEL, &UNFUSED_KERNEL];
        let steps = crate::fuse::tile(&graph, &kernels, &ctx, &BTreeSet::new()).unwrap();
        assert_eq!(steps[0].kernel.id(), "k_fused");
        let key = fuse_key("radv", "t_act", &[4, 8]);
        let mut cache = FuseCache::default();
        let candidates = [("k_fused", 20.0), ("k_unfused", 8.0)];
        cache.record(key.clone(), &candidates).unwrap();
        let off = off_set_for(&cache, &[key]);
        let want = BTreeSet::from([String::from("k_fused")]);
        assert_eq!(off, want);
        let off_ref: BTreeSet<&str> = off.iter().map(String::as_str).collect();
        let steps = crate::fuse::tile(&graph, &kernels, &ctx, &off_ref).unwrap();
        assert_eq!(steps[0].kernel.id(), "k_unfused");
    }
}
