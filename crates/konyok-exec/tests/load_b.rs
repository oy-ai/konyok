// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b EB2: two nodes binding one tensor (dory's loops) share one `Linear`: `linear`,
//! `linear_flat` and `bank` memoise by the first bound weight with the same `(src, file, via)`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ops::NumericsProfile;
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn shared_tensors_load_once() {
    let (src, r) = resolved("dory", &tiny("dory", false));
    let mut ld = loader(src, r.clone(), NumericsProfile::F32);
    let mut first: BTreeMap<(String, Option<String>, String), u32> = BTreeMap::new();
    let mut shared = 0;
    for (i, b) in r.weights.iter().enumerate() {
        if b.slot != "w" || b.file.is_none() {
            continue;
        }
        let key = (b.src.clone(), b.file.clone(), format!("{:?}", b.via));
        let a = ld.linear(i as u32).unwrap();
        match first.get(&key) {
            Some(&j) => {
                shared += 1;
                let before = ld.bytes;
                assert!(Arc::ptr_eq(&a, &ld.linear(j).unwrap()), "{}", b.site);
                let s = &b.ty.as_ref().unwrap().shape;
                let flat = ld
                    .linear_flat(i as u32, s[0] as usize, s[1] as usize)
                    .unwrap();
                assert!(Arc::ptr_eq(
                    &flat,
                    &ld.linear_flat(j, s[0] as usize, s[1] as usize).unwrap()
                ));
                assert_eq!(ld.bytes, before, "{}: loaded twice", b.site);
            }
            None => {
                first.insert(key, i as u32);
            }
        }
    }
    assert!(shared > 0, "the loops bind no tensor twice");
}
