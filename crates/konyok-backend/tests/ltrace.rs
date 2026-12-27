// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C3a: accept test of `konyok_backend::ltrace` (the recorder bodies). One test function:
//! the recorder is process-global.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_backend::ltrace::{self, Disp, Rec};

fn d(name: &str, g: u32) -> Disp {
    Disp {
        name: name.into(),
        grid: [g, 1, 1],
        sizes: vec![4 * u64::from(g)],
        info: vec![],
    }
}

#[test]
fn records_scopes_and_dispatches() {
    assert!(!ltrace::recording());
    {
        let _s = ltrace::scope("x.a", &[1]);
        ltrace::dispatch(d("k", 1));
    }
    assert!(ltrace::end().is_empty());

    ltrace::begin();
    assert!(ltrace::recording());
    ltrace::dispatch(d("burn", 9));
    {
        let _s = ltrace::scope("x.a", &[1, 2]);
        ltrace::dispatch(d("k1", 2));
        {
            let _inner = ltrace::scope("x.inner", &[7]);
            ltrace::dispatch(d("k2", 3));
        }
    }
    {
        let _outer = ltrace::scope("x.outer", &[8]);
        let _inner = ltrace::scope("x.only", &[9]);
        ltrace::dispatch(d("k3", 4));
    }
    {
        let _s = ltrace::scope("x.b", &[]);
    }
    let recs = ltrace::end();
    assert!(!ltrace::recording());
    assert_eq!(
        recs,
        vec![
            Rec {
                w: "x.a".into(),
                a: vec![1, 2],
                d: vec![d("k1", 2)]
            },
            Rec {
                w: "x.inner".into(),
                a: vec![7],
                d: vec![d("k2", 3)]
            },
            Rec {
                w: "x.only".into(),
                a: vec![9],
                d: vec![d("k3", 4)]
            },
            Rec {
                w: "x.b".into(),
                a: vec![],
                d: vec![]
            },
        ]
    );
    ltrace::begin();
    let _ = ltrace::scope("x.c", &[5]);
    assert_eq!(ltrace::end().len(), 1);
    ltrace::begin();
    let late = ltrace::scope("x.late", &[1]);
    assert_eq!(ltrace::end().len(), 1);
    ltrace::begin();
    drop(late);
    {
        let _s = ltrace::scope("x.d", &[]);
        ltrace::dispatch(d("k4", 5));
    }
    assert_eq!(
        ltrace::end(),
        vec![Rec {
            w: "x.d".into(),
            a: vec![],
            d: vec![d("k4", 5)]
        }]
    );
}
