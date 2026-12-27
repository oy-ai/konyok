// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! What a kernel may expect from the other threadgroups of its launch: nothing, unless it asks for
//! it through atomics.
//!
//! No kernel waits in a loop for what another threadgroup of its launch stores, in `#[cube]` code
//! or in Metal source. No GPU promises to run the storing group while the waiting one spins: on a
//! busy device an unbounded wait hangs, and a bounded one goes on with a value nobody stored.
//! Splitting the work into two launches is always right.
//!
//! The scan is textual: a loop is a wait when its condition, or the condition of a `break` or
//! `return` in it, depends on an atomic read made inside the loop.
//!
//! And no kernel in which the group that arrives last combines what the others stored may load
//! that with a plain load: device memory is coherent within one threadgroup only, and a fence does
//! not change it. The scan looks at what follows the arrival count (an atomic `fetch_add` in a
//! kernel with a device fence): a buffer the kernel stored to before may be loaded there through
//! atomics only.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const READS: [&str; 10] = [
    ".load()",
    "Atomic::load(",
    "Atomic::swap(",
    "Atomic::fetch_",
    "Atomic::compare_",
    "atomic_load_explicit(",
    "atomic_load(",
    "atomic_exchange",
    "atomic_fetch_",
    "atomic_compare_exchange",
];

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Where `word` stands in `text` as a whole word.
fn words<'t>(text: &'t str, word: &'t str) -> impl Iterator<Item = usize> + 't {
    let bytes = text.as_bytes();
    text.match_indices(word)
        .map(|(at, _)| at)
        .filter(move |&at| {
            let end = at + word.len();
            (at == 0 || !is_word(bytes[at - 1])) && (end == bytes.len() || !is_word(bytes[end]))
        })
}

/// `text` without `//` comments.
fn code(text: &str) -> String {
    let lines = text.lines().map(|line| line.split("//").next().unwrap());
    lines.collect::<Vec<_>>().join("\n")
}

/// The end of the block that opens at `open`.
fn block_end(text: &str, open: usize) -> usize {
    let mut depth = 0;
    for (at, byte) in text.bytes().enumerate().skip(open) {
        match byte {
            b'{' => depth += 1,
            b'}' if depth == 1 => return at + 1,
            b'}' => depth -= 1,
            _ => {}
        }
    }
    text.len()
}

/// The condition that starts at `from` and the block or statement it governs.
fn head_and_body(text: &str, from: usize) -> (&str, &str) {
    let mut depth = 0;
    for (at, byte) in text.bytes().enumerate().skip(from) {
        match byte {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            b'{' if depth <= 0 => return (&text[from..at], &text[at..block_end(text, at)]),
            b';' if depth <= 0 => return (&text[from..at], ""),
            _ => {}
        }
    }
    (&text[from..], "")
}

/// The block a `do { .. } while` at `at` closes.
fn body_before(text: &str, at: usize) -> &str {
    let before = text[..at].trim_end();
    if !before.ends_with('}') {
        return "";
    }
    let mut depth = 0;
    for (open, byte) in before.bytes().enumerate().rev() {
        match byte {
            b'}' => depth += 1,
            b'{' if depth == 1 => return &before[open..],
            b'{' => depth -= 1,
            _ => {}
        }
    }
    ""
}

fn reads(text: &str, names: &BTreeSet<&str>) -> bool {
    READS.iter().any(|read| text.contains(read))
        || names.iter().any(|name| words(text, name).next().is_some())
}

/// The variables of `body` whose value comes from an atomic read.
fn read_names(body: &str) -> BTreeSet<&str> {
    let mut names = BTreeSet::new();
    loop {
        let known = names.len();
        for statement in body.split([';', '{', '}']) {
            let Some((target, value)) = statement.split_once('=') else {
                continue;
            };
            let target = target.split('[').next().unwrap().split(':').next().unwrap();
            let target = target.trim_end_matches(['+', '-', '|', '&', '^', ' ']);
            let name = target
                .rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next();
            if let Some(name) = name.filter(|name| !name.is_empty())
                && reads(value, &names)
            {
                names.insert(name);
            }
        }
        if names.len() == known {
            return names;
        }
    }
}

/// The lines of `text` where a loop waits for another threadgroup.
fn waits(text: &str) -> Vec<usize> {
    let text = code(text);
    let mut found = Vec::new();
    for keyword in ["while", "loop", "for"] {
        for at in words(&text, keyword) {
            let (head, mut body) = head_and_body(&text, at + keyword.len());
            if body.is_empty() && keyword == "while" {
                body = body_before(&text, at);
            }
            let names = read_names(body);
            let leaves = words(body, "if").any(|at| {
                let (condition, then) = head_and_body(body, at + 2);
                let ends = |word| words(then, word).next().is_some();
                (ends("break") || ends("return")) && reads(condition, &names)
            });
            if reads(head, &names) || leaves {
                found.push(text[..at].matches('\n').count() + 1);
            }
        }
    }
    found
}

/// The functions of `text`: where each starts, its parameters and its body.
fn functions(text: &str) -> Vec<(usize, &str, &str)> {
    let mut found = Vec::new();
    for keyword in ["fn", "void"] {
        for at in words(text, keyword) {
            let Some(open) = text[at..].find('(').map(|open| at + open) else {
                continue;
            };
            let mut depth = 0;
            let close = text.bytes().enumerate().skip(open).find(|&(_, byte)| {
                depth += i32::from(byte == b'(') - i32::from(byte == b')');
                depth == 0
            });
            let Some((close, _)) = close else { continue };
            let (_, body) = head_and_body(text, close + 1);
            found.push((at, &text[open + 1..close], body));
        }
    }
    found
}

/// The writable buffers among `parameters`.
fn buffers(parameters: &str) -> BTreeSet<&str> {
    let mut names = BTreeSet::new();
    for parameter in parameters.split(',') {
        if let Some((name, kind)) = parameter.split_once(": &mut ") {
            if kind.starts_with("Tensor") || kind.starts_with('[') {
                names.insert(name.trim());
            }
        } else if parameter.trim_start().starts_with("device ") && !parameter.contains(" const ") {
            let name = parameter.split("[[").next().unwrap().trim_end();
            names.extend(name.rsplit(['*', ' ']).next());
        }
    }
    names
}

/// The pointer a statement declares and what it points into, if it declares one.
fn pointer(statement: &str) -> Option<(&str, &str)> {
    let (target, value) = statement.split_once('=')?;
    let target = target.trim();
    let is_pointer = target.starts_with("device ") && target.contains('*');
    is_pointer.then(|| (target.rsplit(['*', ' ']).next().unwrap(), value))
}

/// Whether `statement` stores to `name`, and whether it loads from it with a plain load.
fn access(statement: &str, name: &str) -> (bool, bool) {
    let (mut stores, mut loads) = (false, false);
    for at in words(statement, name) {
        let before = &statement[..at];
        let call = before.rfind("atomic_").or_else(|| before.rfind("Atomic::"));
        let in_call = call.is_some_and(|call| {
            let inside = &before[call..];
            inside.matches('(').count() > inside.matches(')').count()
        });
        if in_call {
            stores |= call.is_some_and(|call| before[call..].contains("store"));
            continue;
        }
        let assigned = statement.match_indices('=').find(|&(sign, _)| {
            let around =
                &statement.as_bytes()[sign.saturating_sub(1)..statement.len().min(sign + 2)];
            !around.starts_with(b"<")
                && !around.starts_with(b">")
                && !around.starts_with(b"!")
                && around.iter().filter(|&&byte| byte == b'=').count() == 1
        });
        if assigned.is_some_and(|(sign, _)| at < sign) {
            stores = true;
        } else {
            loads |= statement[at + name.len()..].starts_with('[');
        }
    }
    (stores, loads)
}

/// The lines of `text` where the last group loads what others stored with a plain load.
fn plain_loads(text: &str) -> Vec<usize> {
    let text = code(text);
    let mut found = Vec::new();
    for (at, parameters, body) in functions(&text) {
        let fenced = ["sync_storage()", "thread_scope_device"]
            .iter()
            .any(|f| body.contains(f));
        let count = ["Atomic::fetch_add(", "atomic_fetch_add_explicit("];
        let count = count.iter().filter_map(|count| body.find(count)).min();
        let (true, Some(count)) = (fenced, count) else {
            continue;
        };
        let start = body.as_ptr() as usize - text.as_ptr() as usize;
        assert!(start >= at);
        for buffer in buffers(parameters) {
            let mut names = BTreeSet::from([buffer]);
            let (mut stored, mut offset) = (false, 0);
            for statement in body.split_inclusive([';', '{', '}']) {
                let (from, end) = (offset, offset + statement.len());
                offset = end;
                if let Some((name, value)) = pointer(statement) {
                    if names.iter().any(|name| words(value, name).next().is_some()) {
                        names.insert(name);
                    }
                    continue;
                }
                for name in &names {
                    let (stores, loads) = access(statement, name);
                    stored |= stores && from < count;
                    if loads && stored && from > count {
                        let blank = statement.len() - statement.trim_start().len();
                        found.push(text[..start + from + blank].matches('\n').count() + 1);
                    }
                }
            }
        }
    }
    found.sort_unstable();
    found.dedup();
    found
}

fn sources(folder: &Path, into: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            if path.file_name().is_none_or(|name| name != "target") {
                sources(&path, into);
            }
        } else if path
            .extension()
            .is_some_and(|kind| ["rs", "metal", "msl"].iter().any(|k| kind == *k))
        {
            into.push(path);
        }
    }
}

/// Every line of our kernels that `scan` finds.
fn scan(scan: fn(&str) -> Vec<usize>) -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = Vec::new();
    sources(&root.join("crates"), &mut files);
    sources(&root.join("plugins"), &mut files);
    assert!(files.len() > 500, "only {} source files found", files.len());
    let mut found = Vec::new();
    for file in files
        .iter()
        .filter(|file| !file.ends_with("tests/no_waiting.rs"))
    {
        for line in scan(&std::fs::read_to_string(file).unwrap()) {
            found.push(format!("{}:{line}", file.display()));
        }
    }
    found
}

#[test]
fn no_kernel_waits_for_another_group() {
    let found = scan(waits);
    assert!(
        found.is_empty(),
        "these loops wait for another threadgroup; use two launches:\n{}",
        found.join("\n")
    );
}

#[test]
fn no_kernel_loads_what_other_groups_stored_without_atomics() {
    let found = scan(plain_loads);
    assert!(
        found.is_empty(),
        "these plain loads may miss what other groups stored; use atomics or two launches:\n{}",
        found.join("\n")
    );
}

#[test]
fn the_scan_finds_waits_in_both_languages() {
    let bounded = "let mut v = Atomic::load(&p[i]);\nlet mut n = 0u32;\n\
                   while v == EMPTY && n < 65_536u32 {\n v = Atomic::load(&p[i]);\n n += 1;\n}";
    assert_eq!(waits(bounded), [3]);
    let leaving = "loop {\n let v = Atomic::load(&p[i]);\n if v != 0 {\n break;\n }\n}";
    assert_eq!(waits(leaving), [1]);
    let metal =
        "uint v;\ndo { v = atomic_load_explicit(p, memory_order_relaxed); } while (v == 0);";
    assert_eq!(waits(metal), [2]);
    let bare = "while (atomic_load_explicit(p, memory_order_relaxed) == 0) {}";
    assert_eq!(waits(bare), [1]);
    let counted =
        "for (int q = 0; q < n; q++) { a += atomic_load_explicit(p + q, memory_order_relaxed); }";
    assert!(waits(counted).is_empty());
}

#[test]
fn the_scan_finds_plain_loads() {
    let cube = |store: &str, load: &str| {
        format!(
            "fn sum(out: &mut Tensor<f32>, parts: &mut [Atomic<u32>], count: &mut [Atomic<u32>]) {{\n\
             {store};\n sync_storage();\n seen[0] = Atomic::fetch_add(&count[0], 1u32);\n\
             sync_storage();\n if seen[0] == 7 {{\n {load};\n out[i] = v;\n }}\n}}"
        )
    };
    let atomic = "let v = f32::reinterpret(Atomic::load(&parts[i]))";
    assert_eq!(plain_loads(&cube("out[i] = x", "let v = out[i]")), [7]);
    assert!(plain_loads(&cube("Atomic::store(&parts[i], x)", atomic)).is_empty());
}
