// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C5: accept test of the T-KK tasks of konyok-quant (konyok-m4 §4.3, one pair per row,
//! `src/kk/<pair>.rs`, pair = the row id: b01..b38): the entry is registered, its shapes
//! exist in `fixtures/kk/shapes.json` (M4-C7: the distinct weights of `fixtures/headers/*.json`),
//! and on cube-cpu (else on the GPU of the build) the contender passes its f64 reference on the first shape (scaled to ≤ 64
//! rows) while the incumbent launches or answers `Unsupported` (`KeepOrKill::check`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    use konyok_kernel::kk::{KkRegistry, KkShape};

    fn shapes() -> Vec<KkShape> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/kk/shapes.json");
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e} (M4-C7)", p.display()));
        serde_json::from_str(&text).unwrap()
    }

    fn check(pair: &str) {
        konyok_core::link_plugins!(konyok_quant, konyok_format_kquant, konyok_format_prism);
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let e = KkRegistry::get(pair).unwrap_or_else(|| panic!("keep-or-kill pair {pair} is not registered"));
        assert!(["metal", "cuda", "cube"].contains(&e.backend()), "{pair}: back end {}", e.backend());
        let known = shapes();
        let mine = e.shapes();
        assert!(!mine.is_empty(), "{pair}: no shapes");
        for s in &mine {
            assert!(known.contains(s), "{pair}: shape {s:?} is not in fixtures/kk/shapes.json");
            assert!(e.formats().is_empty() || e.formats().contains(&s.fmt.as_str()), "{pair}: shape format {}", s.fmt);
        }
        let (name, dev) = konyok_kernel::devices().into_iter().next().expect("a CubeCL device");
        e.check(&dev, &mine[0]).unwrap_or_else(|err| panic!("{pair} on {name}: {err}"));
    }

    macro_rules! pairs {
        ($($p:ident;)+) => {
            $(
                #[test]
                fn $p() {
                    check(stringify!($p));
                }
            )+
        };
    }

    pairs! {
        b01;
        b02;
        b03;
        b04;
        b05;
        b06;
        b07;
        b08;
        b09;
        b10;
        b11;
        b12;
        b13;
        b14;
        b15;
        b16;
        b17;
        b18;
        b19;
        b20;
        b21;
        b22;
        b23;
        b24;
        b25;
        b26;
        b27;
        b28;
        b29;
        b30;
        b31;
        b32;
        b33;
        b34;
        b35;
        b36;
        b37;
        b38;
    }
}
