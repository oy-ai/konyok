// SPDX-License-Identifier: Apache-2.0

//! The pull client against the local mock Hub / registry / CDN / proxy (no real network): quant
//! and shard selection, safetensors sets over a paginated listing, redirects, parallel Range chunks,
//! interrupted transfers resumed within a run and across runs, servers without Range, wrong
//! digests, offline mode, the disk-space check, the CONNECT proxy, the token kept off the CDN, a
//! reused HF cache, `rm` with shared blobs, hub errors, concurrent pulls.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_pull::mock::{Cut, MockFile, MockProxy, MockServer, bytes, gguf_bytes, sha256_hex};
use konyok_pull::{Format, ModelRef, NoProgress, ProxyMode, PullConfig, PullError, Puller, Secret};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const MIB: usize = 1 << 20;
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

struct Tmp(PathBuf);
impl Tmp {
    fn new(tag: &str) -> Tmp {
        static N: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "konyok-pull-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Tmp(p)
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cfg(root: &Path, hub: &MockServer) -> PullConfig {
    let mut c = PullConfig::new(root.join("cache"));
    c.hf_endpoint = hub.base();
    c.ollama_registry = hub.base();
    c.chunk_size = MIB as u64;
    c.connections = 4;
    c.retry_backoff = Duration::ZERO;
    c.min_free = 0;
    c
}

fn r(s: &str) -> ModelRef {
    ModelRef::parse(s).unwrap()
}

/// hub (127.0.0.1) + CDN (`localhost`: another host for the token) + a GGUF repo.
fn gguf_repo() -> (MockServer, MockServer, Vec<MockFile>) {
    let hub = MockServer::start();
    let cdn = MockServer::start_as("localhost");
    let files = vec![
        MockFile::git("README.md", b"# model\n".to_vec()),
        MockFile::lfs("m-Q4_K_M.gguf", gguf_bytes(3 * MIB + 12345, 1)),
        MockFile::lfs("m-Q4_K_S.gguf", gguf_bytes(4096, 2)),
        MockFile::lfs("Q8_0/m-Q8_0-00001-of-00002.gguf", gguf_bytes(MIB + 7, 3)),
        MockFile::lfs("Q8_0/m-Q8_0-00002-of-00002.gguf", bytes(MIB / 2, 4)),
        MockFile::lfs("mmproj-m-F16.gguf", gguf_bytes(2048, 5)),
    ];
    hub.hf_repo(&cdn, "org/repo", COMMIT, &files, 100);
    (hub, cdn, files)
}

#[test]
fn hf_quant_parallel_chunks_token_only_to_the_hub() {
    let t = Tmp::new("quant");
    let (hub, cdn, files) = gguf_repo();
    let mut c = cfg(&t.0, &hub);
    c.hf_token = Some(Secret::new("hf_test_token"));
    let p = Puller::new(c).unwrap();
    let rep = p.pull(&r("hf:org/repo:q4_k_m"), &NoProgress).unwrap();
    assert!(!rep.up_to_date);
    assert_eq!(rep.downloaded, files[1].data.len() as u64);
    assert!(
        rep.path
            .ends_with(format!("snapshots/hf/org--repo/{COMMIT}/m-Q4_K_M.gguf"))
    );
    assert_eq!(std::fs::read(&rep.path).unwrap(), files[1].data);
    assert_eq!(rep.manifest.format, Format::Gguf);
    assert_eq!(rep.manifest.commit.as_deref(), Some(COMMIT));
    assert_eq!(rep.manifest.files[0].sha256, sha256_hex(&files[1].data));
    let api = hub.hits("/api/");
    assert!(!api.is_empty());
    assert!(
        api.iter()
            .all(|q| q.header("authorization") == Some("Bearer hf_test_token"))
    );
    let blobs = cdn.hits("/cdn/");
    assert!(
        blobs.iter().all(|q| q.header("authorization").is_none()),
        "{blobs:?}"
    );
    let ranges: Vec<&str> = blobs.iter().filter_map(|q| q.header("range")).collect();
    assert_eq!(ranges.len(), 4, "{ranges:?}");
    assert!(ranges.contains(&"bytes=3145728-3158072"), "{ranges:?}");
    hub.clear_log();
    cdn.clear_log();
    assert_eq!(p.which(&r("hf:org/repo:Q4_K_M")).unwrap(), rep.path);
    assert_eq!(p.which(&r("hf:org/repo:Q4_K_M@main")).unwrap(), rep.path);
    assert_eq!(p.list().unwrap().len(), 1);
    let again = p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress).unwrap();
    assert!(again.up_to_date);
    assert!(cdn.log().is_empty());
    let partial: Vec<_> = std::fs::read_dir(t.0.join("cache/partial"))
        .unwrap()
        .collect();
    assert!(partial.is_empty());
}

#[test]
fn hf_shards_and_explicit_files() {
    let t = Tmp::new("shards");
    let (hub, _cdn, files) = gguf_repo();
    let p = Puller::new(cfg(&t.0, &hub)).unwrap();
    let rep = p.pull(&r("hf:org/repo:Q8_0"), &NoProgress).unwrap();
    assert!(rep.path.ends_with("Q8_0/m-Q8_0-00001-of-00002.gguf"));
    assert_eq!(rep.manifest.files.len(), 2);
    let second = rep.path.with_file_name("m-Q8_0-00002-of-00002.gguf");
    assert_eq!(std::fs::read(second).unwrap(), files[4].data);
    let rep = p
        .pull(&r("hf:org/repo:mmproj-m-F16.gguf"), &NoProgress)
        .unwrap();
    assert_eq!(std::fs::read(&rep.path).unwrap(), files[5].data);
    match p.pull(&r("hf:org/repo"), &NoProgress) {
        Err(PullError::Ambiguous(m)) => assert!(m.contains("m-Q4_K_M.gguf"), "{m}"),
        other => panic!("{other:?}"),
    }
    match p.pull(&r("hf:org/repo:IQ1_S"), &NoProgress) {
        Err(PullError::NotFound(m)) => assert!(m.contains("IQ1_S"), "{m}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn hf_safetensors_set_paginated_listing_and_git_blobs() {
    let t = Tmp::new("st");
    let hub = MockServer::start();
    let cdn = MockServer::start_as("localhost");
    let files = vec![
        MockFile::git(".gitattributes", b"*.safetensors filter=lfs\n".to_vec()),
        MockFile::git("README.md", b"readme".to_vec()),
        MockFile::git("config.json", br#"{"architectures":["X"]}"#.to_vec()),
        MockFile::lfs("model-00001-of-00002.safetensors", bytes(MIB + 3, 10)),
        MockFile::lfs("model-00002-of-00002.safetensors", bytes(1000, 11)),
        MockFile::git("model.safetensors.index.json", b"{}".to_vec()),
        MockFile::lfs("tokenizer.json", bytes(5000, 12)),
        MockFile::git("tokenizer_config.json", b"{\"a\":1}".to_vec()),
        MockFile::git("chat_template.jinja", b"{{ x }}".to_vec()),
    ];
    hub.hf_repo(&cdn, "org/st", COMMIT, &files, 3);
    let p = Puller::new(cfg(&t.0, &hub)).unwrap();
    let rep = p.pull(&r("hf:org/st"), &NoProgress).unwrap();
    assert_eq!(rep.manifest.format, Format::Safetensors);
    assert!(rep.path.is_dir());
    assert!(rep.path.ends_with(COMMIT));
    let mut names: Vec<String> = std::fs::read_dir(&rep.path)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "chat_template.jinja",
            "config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json"
        ]
    );
    for f in &files[2..] {
        assert_eq!(
            std::fs::read(rep.path.join(&f.path)).unwrap(),
            f.data,
            "{}",
            f.path
        );
    }
    assert_eq!(
        hub.hits(&format!("/api/models/org/st/tree/{COMMIT}")).len(),
        4
    );
    let t2 = Tmp::new("st-bad");
    let wrong = br#"{"architectures":["Y"]}"#.to_vec();
    let sha = sha256_hex(&files[2].data);
    cdn.blob(&format!("/cdn/{sha}"), wrong, true);
    let p2 = Puller::new(cfg(&t2.0, &hub)).unwrap();
    match p2.pull(&r("hf:org/st:config.json"), &NoProgress) {
        Err(PullError::Integrity { algo, .. }) => assert_eq!(algo, "git-sha1"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn wrong_hash_is_refused_and_leaves_nothing() {
    let t = Tmp::new("hash");
    let (hub, cdn, files) = gguf_repo();
    let sha = sha256_hex(&files[1].data);
    cdn.blob(
        &format!("/cdn/{sha}"),
        gguf_bytes(files[1].data.len(), 99),
        true,
    );
    let p = Puller::new(cfg(&t.0, &hub)).unwrap();
    match p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress) {
        Err(PullError::Integrity { algo, expected, .. }) => {
            assert_eq!(algo, "sha256");
            assert_eq!(expected, sha);
        }
        other => panic!("{other:?}"),
    }
    let root = t.0.join("cache");
    assert_eq!(std::fs::read_dir(root.join("partial")).unwrap().count(), 0);
    assert_eq!(
        std::fs::read_dir(root.join("blobs/sha256"))
            .unwrap()
            .count(),
        0
    );
    assert!(p.list().unwrap().is_empty());
    assert!(p.which(&r("hf:org/repo:Q4_K_M")).is_err());
}

/// The mock cuts the next 3 responses, and with 4 connections any chunk can be cut, also more than
/// once. Every request has to start at the first byte that its chunk still misses.
#[test]
fn interrupted_chunks_resume_within_the_run() {
    const CUT: u64 = 3_000;
    let t = Tmp::new("cut");
    let (hub, cdn, files) = gguf_repo();
    let data = &files[1].data;
    cdn.cut(
        &format!("/cdn/{}", sha256_hex(data)),
        Cut {
            after: CUT,
            times: 3,
        },
    );
    let mut c = cfg(&t.0, &hub);
    c.retries = 3;
    let p = Puller::new(c).unwrap();
    let rep = p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress).unwrap();
    assert_eq!(&std::fs::read(&rep.path).unwrap(), data);
    let mut ranges: Vec<(u64, u64)> = cdn
        .hits("/cdn/")
        .iter()
        .map(|q| {
            let range = q.header("range").unwrap().strip_prefix("bytes=").unwrap();
            let (start, end) = range.split_once('-').unwrap();
            (start.parse().unwrap(), end.parse().unwrap())
        })
        .collect();
    ranges.sort_unstable();
    assert_eq!(ranges.len(), 4 + 3, "{ranges:?}");
    let expected: Vec<(u64, u64)> = (0..data.len() as u64)
        .step_by(MIB)
        .flat_map(|first| {
            let last = (first + MIB as u64).min(data.len() as u64) - 1;
            let requests = ranges.iter().filter(|r| r.1 == last).count() as u64;
            (0..requests.max(1)).map(move |cuts| (first + cuts * CUT, last))
        })
        .collect();
    assert_eq!(ranges, expected);
}

#[test]
fn an_interrupted_pull_resumes_in_the_next_run() {
    let t = Tmp::new("resume");
    let (hub, cdn, files) = gguf_repo();
    let sha = sha256_hex(&files[1].data);
    let mut c = cfg(&t.0, &hub);
    c.retries = 0;
    c.connections = 1;
    c.chunk_size = 8 * MIB as u64;
    cdn.cut(
        &format!("/cdn/{sha}"),
        Cut {
            after: 1_500_000,
            times: 1,
        },
    );
    let p = Puller::new(c.clone()).unwrap();
    match p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress) {
        Err(PullError::Network(_)) => {}
        other => panic!("{other:?}"),
    }
    assert!(p.list().unwrap().is_empty());
    cdn.clear_log();
    let p = Puller::new(c).unwrap();
    let rep = p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress).unwrap();
    assert_eq!(std::fs::read(&rep.path).unwrap(), files[1].data);
    assert_eq!(rep.downloaded, files[1].data.len() as u64 - 1_500_000);
    let ranges: Vec<String> = cdn
        .hits("/cdn/")
        .iter()
        .filter_map(|q| q.header("range").map(str::to_string))
        .collect();
    assert_eq!(
        ranges,
        [format!("bytes=1500000-{}", files[1].data.len() - 1)]
    );
}

#[test]
fn plain_urls_with_and_without_range_support() {
    let t = Tmp::new("url");
    let hub = MockServer::start();
    let data = gguf_bytes(2 * MIB + 5, 20);
    let sha = sha256_hex(&data);
    hub.blob("/files/a.gguf", data.clone(), true);
    hub.blob("/files/norange.gguf", data.clone(), false);
    hub.route(
        "/files/moved.gguf",
        konyok_pull::mock::Route::Redirect(hub.url("/files/norange.gguf")),
    );
    let p = Puller::new(cfg(&t.0, &hub)).unwrap();
    let rep = p
        .pull(
            &r(&format!("{}#sha256={sha}", hub.url("/files/a.gguf"))),
            &NoProgress,
        )
        .unwrap();
    assert_eq!(std::fs::read(&rep.path).unwrap(), data);
    assert!(rep.path.ends_with("a.gguf"));
    let rep = p
        .pull(&r(&hub.url("/files/moved.gguf")), &NoProgress)
        .unwrap();
    assert_eq!(std::fs::read(&rep.path).unwrap(), data);
    assert_eq!(rep.manifest.files[0].sha256, sha);
    assert_eq!(
        std::fs::read_dir(t.0.join("cache/blobs/sha256"))
            .unwrap()
            .count(),
        1
    );
    let bad = "0".repeat(64);
    match p.pull(
        &r(&format!("{}#sha256={bad}", hub.url("/files/norange.gguf"))),
        &NoProgress,
    ) {
        Err(PullError::Integrity { .. }) => {}
        other => panic!("{other:?}"),
    }
    match p.pull(&r(&hub.url("/files/missing.gguf")), &NoProgress) {
        Err(PullError::Http { status: 404, .. }) => {}
        other => panic!("{other:?}"),
    }
}

#[test]
fn ollama_manifest_and_model_layer() {
    let t = Tmp::new("ollama");
    let hub = MockServer::start();
    let cdn = MockServer::start_as("localhost");
    let gguf = gguf_bytes(MIB + 77, 30);
    hub.ollama_model(&cdn, "library", "llama3.2", "3b", &gguf);
    let p = Puller::new(cfg(&t.0, &hub)).unwrap();
    let rep = p.pull(&r("ollama:llama3.2:3b"), &NoProgress).unwrap();
    assert!(
        rep.path
            .ends_with("snapshots/ollama/library/llama3.2/3b/model.gguf")
    );
    assert_eq!(std::fs::read(&rep.path).unwrap(), gguf);
    let m = hub.hits("/v2/library/llama3.2/manifests/3b");
    assert_eq!(
        m[0].header("accept"),
        Some("application/vnd.docker.distribution.manifest.v2+json")
    );
    assert!(matches!(
        p.pull(&r("ollama:llama3.2:70b"), &NoProgress),
        Err(PullError::NotFound(_))
    ));
}

#[test]
fn offline_mode_never_connects() {
    let t = Tmp::new("offline");
    let (hub, cdn, _) = gguf_repo();
    let p = Puller::new(cfg(&t.0, &hub)).unwrap();
    p.pull(&r("hf:org/repo:Q4_K_S"), &NoProgress).unwrap();
    hub.clear_log();
    cdn.clear_log();
    let mut c = cfg(&t.0, &hub);
    c.offline = true;
    let off = Puller::new(c).unwrap();
    let rep = off.pull(&r("hf:org/repo:Q4_K_S"), &NoProgress).unwrap();
    assert!(rep.up_to_date);
    match off.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress) {
        Err(PullError::Offline(m)) => assert!(m.contains("hf:org/repo:Q4_K_M"), "{m}"),
        other => panic!("{other:?}"),
    }
    assert!(off.pull(&r(&hub.url("/x.gguf")), &NoProgress).is_err());
    assert!(hub.log().is_empty() && cdn.log().is_empty());
    let e: konyok_core::Error = off.pull(&r("ollama:x"), &NoProgress).unwrap_err().into();
    assert_eq!(e.kind(), konyok_core::ErrorKind::Unsupported);
}

#[test]
fn disk_space_is_checked_before_downloading() {
    let t = Tmp::new("space");
    let (hub, cdn, _) = gguf_repo();
    let mut c = cfg(&t.0, &hub);
    c.min_free = u64::MAX / 4;
    let p = Puller::new(c).unwrap();
    match p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress) {
        Err(PullError::NoSpace { need, free, .. }) => assert!(need > free),
        other => panic!("{other:?}"),
    }
    assert!(cdn.log().is_empty());
}

#[test]
fn requests_go_through_the_proxy() {
    let t = Tmp::new("proxy");
    let (hub, cdn, files) = gguf_repo();
    let proxy = MockProxy::start();
    let mut c = cfg(&t.0, &hub);
    c.proxy = ProxyMode::Url(proxy.url());
    let p = Puller::new(c).unwrap();
    let rep = p.pull(&r("hf:org/repo:Q4_K_S"), &NoProgress).unwrap();
    assert_eq!(std::fs::read(&rep.path).unwrap(), files[2].data);
    let tunnels = proxy.tunnels();
    assert!(
        tunnels.iter().any(|t| t.starts_with("127.0.0.1:")),
        "{tunnels:?}"
    );
    assert!(
        tunnels.iter().any(|t| t.starts_with("localhost:")),
        "{tunnels:?}"
    );
    assert!(!cdn.log().is_empty());
}

#[test]
fn an_existing_hf_cache_is_reused_read_only() {
    let t = Tmp::new("hfcache");
    let (hub, cdn, files) = gguf_repo();
    let hfc = t.0.join("hf-hub");
    let repo_dir = hfc.join("models--org--repo");
    let sha = sha256_hex(&files[1].data);
    std::fs::create_dir_all(repo_dir.join("blobs")).unwrap();
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::create_dir_all(repo_dir.join("snapshots").join(COMMIT)).unwrap();
    std::fs::write(repo_dir.join("blobs").join(&sha), &files[1].data).unwrap();
    std::fs::write(repo_dir.join("refs/main"), COMMIT).unwrap();
    std::os::unix::fs::symlink(
        format!("../../blobs/{sha}"),
        repo_dir
            .join("snapshots")
            .join(COMMIT)
            .join("m-Q4_K_M.gguf"),
    )
    .unwrap();
    let mut c = cfg(&t.0, &hub);
    c.hf_cache = Some(hfc.clone());
    let mut off = c.clone();
    off.offline = true;
    let off = Puller::new(off).unwrap();
    let w = off.which(&r("hf:org/repo:Q4_K_M")).unwrap();
    assert_eq!(std::fs::read(&w).unwrap(), files[1].data);
    assert!(w.starts_with(&hfc));
    let p = Puller::new(c).unwrap();
    let rep = p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress).unwrap();
    assert_eq!(rep.downloaded, 0);
    assert!(rep.manifest.files[0].external);
    assert!(cdn.log().is_empty());
    assert_eq!(std::fs::read(&rep.path).unwrap(), files[1].data);
    let (_, freed) = p.remove(&r("hf:org/repo:Q4_K_M")).unwrap().unwrap();
    assert_eq!(freed, 0);
    assert!(repo_dir.join("blobs").join(&sha).exists());
}

#[test]
fn rm_frees_only_unshared_blobs() {
    let t = Tmp::new("rm");
    let (hub, _cdn, files) = gguf_repo();
    let p = Puller::new(cfg(&t.0, &hub)).unwrap();
    let a = p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress).unwrap();
    let b = p.pull(&r("hf:org/repo:Q4_K_S"), &NoProgress).unwrap();
    let c = p
        .pull(&r("hf:org/repo:m-Q4_K_S.gguf"), &NoProgress)
        .unwrap();
    assert_eq!(b.path, c.path);
    assert_eq!(p.list().unwrap().len(), 3);
    let (_, freed) = p.remove(&r("hf:org/repo:Q4_K_M")).unwrap().unwrap();
    assert_eq!(freed, files[1].data.len() as u64);
    assert!(!a.path.exists());
    let (_, freed) = p.remove(&r("hf:org/repo:Q4_K_S")).unwrap().unwrap();
    assert_eq!(freed, 0);
    assert!(c.path.exists());
    assert_eq!(p.which(&r("hf:org/repo:m-Q4_K_S.gguf")).unwrap(), c.path);
    assert!(p.remove(&r("hf:org/repo:Q4_K_M")).unwrap().is_none());
    let (_, freed) = p.remove(&r("hf:org/repo:m-Q4_K_S.gguf")).unwrap().unwrap();
    assert_eq!(freed, files[2].data.len() as u64);
    assert_eq!(
        std::fs::read_dir(t.0.join("cache/snapshots"))
            .unwrap()
            .count(),
        0
    );
}

#[test]
fn hub_errors_are_reported() {
    let t = Tmp::new("errors");
    let (hub, _cdn, _) = gguf_repo();
    hub.route(
        "/api/models/org/gated/revision/main",
        konyok_pull::mock::Route::Status(401),
    );
    let p = Puller::new(cfg(&t.0, &hub)).unwrap();
    match p.pull(&r("hf:org/gated"), &NoProgress) {
        Err(PullError::Http {
            status: 401, hint, ..
        }) => assert!(hint.contains("HF_TOKEN")),
        other => panic!("{other:?}"),
    }
    match p.pull(&r("hf:org/nope"), &NoProgress) {
        Err(PullError::NotFound(_)) => {}
        other => panic!("{other:?}"),
    }
    match p.which(&r("hf:org/nope")) {
        Err(PullError::NotFound(m)) => assert!(m.contains("konyok pull"), "{m}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_second_pull_of_the_same_file_is_busy() {
    let t = Tmp::new("busy");
    let (hub, cdn, files) = gguf_repo();
    let p = Puller::new(cfg(&t.0, &hub)).unwrap();
    let part_dir = t.0.join("cache/partial");
    std::fs::create_dir_all(&part_dir).unwrap();
    let part = part_dir.join(format!("{}.part", sha256_hex(&files[1].data)));
    let f = std::fs::File::create(&part).unwrap();
    f.lock().unwrap();
    match p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress) {
        Err(PullError::Busy(_)) => {}
        other => panic!("{other:?}"),
    }
    assert!(cdn.log().is_empty());
    drop(f);
    p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress).unwrap();
}

/// The token is bound to the hub's origin, port included: a redirect to the same host on another
/// port (ureq's own `SameHost` rule would keep the header) gets no token.
#[test]
fn token_not_forwarded_to_another_port_of_the_same_host() {
    let t = Tmp::new("port");
    let hub = MockServer::start();
    let cdn = MockServer::start();
    let files = vec![MockFile::lfs("m-Q4_K_M.gguf", gguf_bytes(MIB + 3, 7))];
    hub.hf_repo(&cdn, "org/repo", COMMIT, &files, 100);
    let mut c = cfg(&t.0, &hub);
    c.hf_token = Some(Secret::new("hf_test_token"));
    let p = Puller::new(c).unwrap();
    let rep = p.pull(&r("hf:org/repo:Q4_K_M"), &NoProgress).unwrap();
    assert_eq!(std::fs::read(&rep.path).unwrap(), files[0].data);
    let resolve = hub.hits("/org/repo/resolve/");
    assert!(!resolve.is_empty());
    assert!(
        resolve
            .iter()
            .all(|q| q.header("authorization") == Some("Bearer hf_test_token"))
    );
    let blobs = cdn.hits("/cdn/");
    assert!(!blobs.is_empty());
    assert!(
        blobs.iter().all(|q| q.header("authorization").is_none()),
        "{blobs:?}"
    );
}

/// Digests from the hub name files in the cache: anything but hex is refused before a file is
/// created or an existing one reused.
#[test]
fn a_non_hex_digest_from_the_hub_is_refused() {
    let t = Tmp::new("oid");
    let hub = MockServer::start();
    let victim = t.0.join("victim.part");
    std::fs::write(&victim, b"precious").unwrap();
    let rev = serde_json::json!({"id": "org/evil", "sha": COMMIT});
    hub.json("/api/models/org/evil/revision/main", &rev);
    for (oid, lfs) in [
        ("../../victim", true),
        (&*format!("{}/../../../victim", "a".repeat(10)), true),
        ("../../victim", false),
        ("", false),
    ] {
        let mut e = serde_json::json!({"type": "file", "path": "m.gguf", "size": 8});
        if lfs {
            e["lfs"] = serde_json::json!({"oid": oid, "size": 8});
            e["oid"] = serde_json::json!("0".repeat(40));
        } else if !oid.is_empty() {
            e["oid"] = serde_json::json!(oid);
        }
        hub.json(
            &format!("/api/models/org/evil/tree/{COMMIT}?recursive=true"),
            &serde_json::json!([e]),
        );
        let p = Puller::new(cfg(&t.0, &hub)).unwrap();
        match p.pull(&r("hf:org/evil:m.gguf"), &NoProgress) {
            Err(PullError::Protocol(m)) => assert!(m.contains("oid"), "{m}"),
            other => panic!("{oid:?}: {other:?}"),
        }
        assert_eq!(std::fs::read(&victim).unwrap(), b"precious");
        assert!(p.list().unwrap().is_empty());
    }
    assert!(hub.hits("/org/evil/resolve/").is_empty());
}
