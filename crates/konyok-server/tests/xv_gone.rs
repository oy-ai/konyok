// SPDX-License-Identifier: Apache-2.0

//! XV-1..6 ( §5.2): the llama-server vision child goes. One test per row, each
//! red until its row lands (a source text check; `cargo test -p konyok-server` keeps the behaviour).
//! Serial: XV-1 → XV-2 → XV-3 (each leaves the build green), then XV-4, 5, 6 last, after GV-2.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

fn src(rel: &str) -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn gone(rel: &str, words: &[&str]) {
    let s = src(rel);
    let hits: Vec<String> = s
        .lines()
        .enumerate()
        .filter(|(_, l)| words.iter().any(|w| l.contains(w)))
        .map(|(i, l)| format!("{rel}:{}: {}", i + 1, l.trim()))
        .collect();
    assert!(hits.is_empty(), "still there:\n{}", hits.join("\n"));
}

/// XV-1: `generate` no longer falls back to `upstream::media_fallback`.
#[test]
fn xv_1_openai_no_fallback() {
    gone("src/openai.rs", &["media_fallback"]);
}

/// XV-2: `upstream::media_fallback` is deleted.
#[test]
fn xv_2_upstream_no_fallback() {
    gone("src/upstream.rs", &["media_fallback"]);
}

/// XV-3: the `[server.media_fallback]` config field, its validation and its test are deleted.
#[test]
fn xv_3_config_no_fallback() {
    gone("src/config.rs", &["media_fallback"]);
}

/// XV-6: the per-model `media_upstream` route (`upstream::media_route`) is deleted.
#[test]
fn xv_6_no_media_upstream() {
    for f in ["src/upstream.rs", "src/media.rs", "src/openai.rs"] {
        gone(f, &["media_upstream", "media_route"]);
    }
}
