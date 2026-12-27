// SPDX-License-Identifier: Apache-2.0

//! The vendored cubecl-cuda context names its LLVM-only enum variants behind
//! `#[cfg(not(windows))]`, so `--features cuda` also compiles for Windows. A worker here
//! cannot build for Windows, so the check reads `context.rs` as text and asks what a Windows
//! build would see: no comment lines, and no item under a `not(windows)` gate.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

const CONTEXT_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../vendor/cubecl-cuda/src/compute/context.rs"
);

const GATES: [&str; 2] = ["#[cfg(not(windows))]", "#[cfg(all(test, not(windows)))]"];

/// What a Windows build of `source` sees: the comment lines dropped, and every item directly
/// under a `#[cfg(not(windows))]` or `#[cfg(all(test, not(windows)))]` gate dropped together
/// with its gate line.
///
/// The brackets `(`, `[` and `{` are counted together (a closing bracket lowers the count) and
/// string literals are skipped. An item that starts with `fn`, `pub` or `mod` ends at the `}`
/// that brings the count back to zero, because its return type may contain a `,`. Every other
/// item ends at the first `;`, `,` or `}` met with the count at zero; a `,` directly after such
/// a `}` belongs to it.
fn without_gated(source: &str) -> String {
    let lines: Vec<&str> = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect();
    let mut out = String::new();
    let mut index = 0;
    while index < lines.len() {
        if GATES.contains(&lines[index].trim()) {
            index = drop_item(&lines, index + 1);
        } else {
            out.push_str(lines[index]);
            out.push('\n');
            index += 1;
        }
    }
    out
}

/// The line index just after the item that starts at or after `start`. A block item (the first
/// word `fn`, `pub` or `mod`) ends at the `}` that brings the bracket count back to zero; any
/// other item ends at the first `;`, `,` or `}` met with the count at zero.
fn drop_item(lines: &[&str], start: usize) -> usize {
    let mut index = start;
    while index < lines.len() && lines[index].trim().is_empty() {
        index += 1;
    }
    if index >= lines.len() {
        return index;
    }
    let first_word: String = lines[index]
        .trim_start()
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    let block_item = matches!(first_word.as_str(), "fn" | "pub" | "mod");
    let mut depth: i64 = 0;
    let mut in_string = false;
    let mut escaped = false;
    while index < lines.len() {
        for symbol in lines[index].chars() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if symbol == '\\' {
                    escaped = true;
                } else if symbol == '"' {
                    in_string = false;
                }
                continue;
            }
            match symbol {
                '"' => in_string = true,
                '(' | '[' | '{' => depth += 1,
                ')' | ']' => depth -= 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return index + 1;
                    }
                }
                ';' | ',' if !block_item && depth == 0 => return index + 1,
                _ => {}
            }
        }
        if !in_string {
            escaped = false;
        }
        index += 1;
    }
    lines.len()
}

/// A Windows build of the vendored context sees neither LLVM variant, and the C++ route a
/// Windows kernel still goes through stays.
#[test]
fn windows_sees_no_backend_variants() {
    let source = std::fs::read_to_string(CONTEXT_PATH).unwrap();
    let visible = without_gated(&source);
    assert!(!visible.contains("CudaBackend::Llvm"));
    assert!(!visible.contains("CudaRepresentation::Llvm"));
    assert!(visible.contains("fn load_transpiled"));
    assert!(visible.contains("CudaBackend::Cpp"));
}

/// The helper drops exactly the gated items and keeps everything around them, whatever shape
/// the items have.
#[test]
fn the_helper_drops_only_gated_items() {
    let source = r#"
#[cfg(not(windows))]
use gated::Thing;
use kept::Thing;

#[cfg(not(windows))]
A => Err(B { c: 1 }.into()),
Other => Ok(()),

#[cfg(all(test, not(windows)))]
fn gated() -> Result<(), E> {
    gated_body()
}
fn kept() {}
"#;
    let visible = without_gated(source);
    assert!(visible.contains("use kept::Thing;"));
    assert!(visible.contains("Other => Ok(()),"));
    assert!(visible.contains("fn kept() {}"));
    assert!(!visible.contains("gated::Thing"));
    assert!(!visible.contains("Err(B { c: 1 }.into())"));
    assert!(!visible.contains("fn gated()"));
    assert!(!visible.contains("gated_body"));
    assert!(!visible.contains("#[cfg(not(windows))]"));
    assert!(!visible.contains("#[cfg(all(test, not(windows)))]"));
}
