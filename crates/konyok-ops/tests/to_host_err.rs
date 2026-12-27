// SPDX-License-Identifier: Apache-2.0

//! R03-mt1: a download of a buffer that a refused CUDA graph capture claimed returns `Err`
//! from `konyok_ops::tensor::to_host` instead of panicking inside burn's `into_data()`.
//!
//! The window is refused deterministically on one thread: an allocation inside an open capture
//! needs a new page (`PageUpdateForbidden`), so cubecl dooms the window and, on `stop`, claims
//! every buffer the window wrote ("The bytes were never written").
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use burn::tensor::{Tensor, TensorData};
use konyok_ops::graph as hg;
use konyok_ops::tensor::to_host;

#[test]
#[ignore = "R03-mt1: a CUDA device (--features cuda, scripts/cargo.sh --gpu)"]
fn download_of_a_refused_capture_is_err_not_panic() {
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    let dev =
        konyok_backend::open(&"cuda:0".parse().unwrap()).expect("needs a CUDA device (cuda:0)");
    assert!(hg::is_cuda(&dev), "needs a CUDA device");
    let n = 4096usize;
    let x = Tensor::<1>::from_data(TensorData::new(vec![1.5f32; n], [n]), &dev);
    assert_eq!(to_host(x.clone() * 2.0).unwrap(), vec![3.0f32; n]);

    hg::prepare(&dev).unwrap();
    hg::start(&dev).unwrap();
    let big = Tensor::<1>::ones([1usize << 26], &dev);
    let y = x.clone() + big.narrow(0, 0, n);
    let sealed = hg::stop(&dev);
    assert!(sealed.is_err(), "the capture was expected to be refused");

    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| to_host(y)));
    match got {
        Ok(Err(e)) => eprintln!("download refused as expected: {e}"),
        Ok(Ok(v)) => panic!("a claimed buffer downloaded {} values", v.len()),
        Err(_) => panic!("to_host panicked on a claimed buffer instead of returning Err"),
    }
    assert_eq!(to_host(x * 2.0).unwrap(), vec![3.0f32; n]);
}
