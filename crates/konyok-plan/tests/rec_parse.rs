// SPDX-License-Identifier: Apache-2.0

//! W2-05: `tracecmp::parse` on `KONYOK_DISPATCH_TRACE` lines.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_plan::tracecmp::parse;

const TRACE: &str = r#"{"call":"chunk","nt":4,"pos":0}
{"name":"ds_rms_norm","grid":[4,1,1],"threads":256,"params":[4096, 1065353216],"buffers":["b0", "b1"]}

{"name":"ds_gemv","grid":[64,2,1],"threads":32,"params":[],"buffers":["b1", "b2", "b0"]}
"#;

#[test]
fn dispatch_lines_only() {
    assert_eq!(
        parse(TRACE).unwrap(),
        vec![
            recd("ds_rms_norm", &[0, 1], &[4096, 1065353216], [4, 1, 1]).with_threads(256),
            recd("ds_gemv", &[1, 2, 0], &[], [64, 2, 1]),
        ]
    );
}

#[test]
fn bad_line_is_named() {
    let e = err_text(parse(
        "{\"call\":\"decode\",\"nt\":1,\"pos\":9}\n{\"name\":\"x\",\"grid\":[1,1]}\n",
    ));
    assert!(e.contains("line 2"), "{e}");
}

#[test]
fn empty() {
    assert!(parse("").unwrap().is_empty());
}

trait Threads {
    fn with_threads(self, t: u32) -> Self;
}

impl Threads for konyok_plan::tracecmp::Rec {
    fn with_threads(mut self, t: u32) -> Self {
        self.threads = t;
        self
    }
}
