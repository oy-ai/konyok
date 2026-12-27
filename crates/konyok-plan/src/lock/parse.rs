// SPDX-License-Identifier: Apache-2.0

//! Task 6P01 (H): `plan.lock` v1 text ↔ [`Lock`] (format in the module root, `lock.rs`).

use super::{ClassLock, Header, Lock};
use konyok_core::{Error, Result};

const HEADER: [&str; 4] = ["engine", "mdf", "device", "config"];

/// 6P01. Parse a `plan.lock` v1; a missing or out-of-order header line, an unknown line, a step
/// or knob line before the first `class`, or a repeated class label is `InvalidInput` naming the
/// line number (1-based).
pub fn parse(text: &str) -> Result<Lock> {
    let bad = |n: usize, m: &str| Error::InvalidInput(format!("plan.lock line {n}: {m}"));
    let mut l = Lock::default();
    let mut h = 0;
    for (i, raw) in text.lines().enumerate() {
        let n = i + 1;
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let (head, rest) = line.split_once(' ').unwrap_or((line, ""));
        if h < HEADER.len() {
            if head != HEADER[h] {
                return Err(bad(n, &format!("want `{} ..`, got `{line}`", HEADER[h])));
            }
            match head {
                "engine" => l.header.engine = rest.to_string(),
                "mdf" => {
                    let (id, sha) = rest
                        .split_once(' ')
                        .ok_or_else(|| bad(n, "want `mdf <id> <sha256>`"))?;
                    l.header.mdf = (id.to_string(), sha.to_string());
                }
                "device" => l.header.device = rest.to_string(),
                _ => l.header.config = rest.to_string(),
            }
            h += 1;
            continue;
        }
        match head {
            "class" => {
                if rest.is_empty() || l.classes.iter().any(|c| c.class == rest) {
                    return Err(bad(n, &format!("class `{rest}` is empty or repeated")));
                }
                l.classes.push(ClassLock {
                    class: rest.to_string(),
                    ..ClassLock::default()
                });
            }
            _ => {
                let c = l
                    .classes
                    .last_mut()
                    .ok_or_else(|| bad(n, &format!("`{line}` before any `class`")))?;
                if head == "knob" {
                    let (path, value) = rest
                        .split_once(' ')
                        .ok_or_else(|| bad(n, "want `knob <path> <value>`"))?;
                    c.knobs.push((path.to_string(), value.to_string()));
                } else if head.is_empty() || rest.is_empty() || HEADER.contains(&head) {
                    return Err(bad(n, &format!("unknown line `{line}`")));
                } else {
                    c.steps.push_str(line);
                    c.steps.push('\n');
                }
            }
        }
    }
    if h < HEADER.len() && h > 0 {
        let n = text.lines().count() + 1;
        return Err(bad(n, &format!("missing `{} ..`", HEADER[h])));
    }
    Ok(l)
}

/// 6P01. The text of `l`: the four header lines, then per class `class <label>`, its step lines
/// and its `knob <path> <value>` lines. `parse(&render(l)) == l`.
pub fn render(l: &Lock) -> String {
    let Header {
        engine,
        mdf,
        device,
        config,
    } = &l.header;
    let mut s = format!(
        "engine {engine}\nmdf {} {}\ndevice {device}\nconfig {config}\n",
        mdf.0, mdf.1
    );
    for c in &l.classes {
        s.push_str(&format!("class {}\n", c.class));
        s.push_str(&c.steps);
        for (p, v) in &c.knobs {
            s.push_str(&format!("knob {p} {v}\n"));
        }
    }
    s
}
