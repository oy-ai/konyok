// SPDX-License-Identifier: Apache-2.0

//! Task W1-10 (H): parallel host copies (`ds:metal/mod.rs:236–252` `par_copy`, `431–437`
//! `engram_pool` as [`host_pool`]).

use rayon::prelude::*;

/// `dst.copy_from_slice(src)` in 16 MiB pieces on [`host_pool`]'s threads.
pub fn par_copy(src: &[u8], dst: &mut [u8]) {
    const CH: usize = 16 << 20;
    assert_eq!(src.len(), dst.len(), "par_copy: length mismatch");
    if src.is_empty() {
        return;
    }
    host_pool().install(|| {
        src.par_chunks(CH)
            .zip(dst.par_chunks_mut(CH))
            .for_each(|(s, d)| d.copy_from_slice(s));
    });
}

/// The host-copy pool (`KONYOK_DS41_ENGRAM_THREADS`, default 64).
#[allow(clippy::expect_used)]
pub fn host_pool() -> &'static rayon::ThreadPool {
    static P: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let n = std::env::var("KONYOK_DS41_ENGRAM_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("konyok-host-{i}"))
            .build()
            .expect("host pool")
    })
}
