// SPDX-License-Identifier: Apache-2.0

//! `cargo bench -p konyok-attn --features konyok-backend/metal` — attention decode (one query over a
//! paged KV cache) on the GPU, timed from device timestamps (`konyok_bench`): bonsai-27B's and
//! Qwen3-8B's attention shapes at 512 to 16k visible keys. `hh` is the CubeCL flash-decode kernel
//! the engine selects (`attn_flash_cube`, reading the pages in place); GB/s counts the K and V
//! bytes it must read (the pools hold f32). The ggml column (`kernel_flash_attn_ext_vec`) is not
//! wired yet: it is shown as n/a.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    missing_debug_implementations
)]

konyok_backend::with_cube! {
    mod imp {
        use burn::tensor::{Tensor, TensorData};
        use konyok_attn::{AttentionKernel, AttnParams, MaskSpec, PagedKv};
        use konyok_bench::formats::ATTN_DECODE;
        use konyok_bench::gpu::{bench, warm};
        use konyok_bench::{Rng, Work, not_available, selected};
        use konyok_ops::{KernelCtx, NumericsProfile};

        /// The engine's KV page size (konyok-cache `PagedConfig` default).
        const PAGE_TOKENS: usize = 256;

        pub fn run() {
            let spec = konyok_attn::knobs::bench::get().device.clone().unwrap_or_else(|| "metal:0".into());
            let (dev, caps) = match spec.parse().and_then(|s| konyok_backend::open_with_caps(&s)) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("konyok-attn benches: cannot open {spec}: {e}");
                    return;
                }
            };
            let ctx = KernelCtx { caps, numerics: NumericsProfile::F32 };
            let mut c = konyok_bench::criterion();
            let group = "attn-decode/f32-kv";
            let mut bg = c.benchmark_group(group);
            for s in ATTN_DECODE {
                let case = format!("{} h{}/{}x{} ctx{}", s.name, s.n_head, s.n_head_kv, s.head_dim, s.ctx);
                let ids: Vec<String> = ["hh", "ggml"].iter().map(|n| format!("{group}/{n}/{case}")).collect();
                if !selected(&ids) {
                    continue;
                }
                let (nh, nkv, d) = (s.n_head, s.n_head_kv, s.head_dim);
                let pages = s.ctx.div_ceil(PAGE_TOKENS);
                let mut rng = Rng(0x5eed ^ s.ctx as u64 ^ (d as u64) << 20);
                let pool = |rng: &mut Rng| {
                    let v = rng.activations(pages * nkv * PAGE_TOKENS * d);
                    Tensor::<4>::from_data(TensorData::new(v, [pages, nkv, PAGE_TOKENS, d]), &dev)
                };
                let mut table: Vec<u32> = (0..pages as u32).collect();
                for i in (1..table.len()).rev() {
                    table.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
                }
                let kv = PagedKv { device_table: None, page_tokens: PAGE_TOKENS, len: s.ctx, block_table: table, k_pool: pool(&mut rng), v_pool: pool(&mut rng) };
                let q = Tensor::<4>::from_data(TensorData::new(rng.activations(nh * d), [1, nh, 1, d]), &dev);
                let params = AttnParams { n_head: nh, n_head_kv: nkv, head_dim: d, scale: 1.0 / (d as f32).sqrt() };
                let mask = MaskSpec::causal();
                let k = konyok_attn::cube::FlashCubeAttention;
                let work = Work::bytes(2 * nkv * s.ctx * d * 4);
                let run = |_| drop(k.forward_paged(&params, &mask, q.clone(), &kv, s.ctx - 1, &ctx).unwrap());
                warm(&dev, 3, run);
                bench(&mut bg, group, &case, "hh", work, &dev, run);
                not_available(group, &case, "ggml", "kernel_flash_attn_ext_vec is not wired yet");
            }
            bg.finish();
            c.final_summary();
            konyok_bench::finish("attn");
        }
    }
    fn run() {
        imp::run();
    }
}

konyok_backend::without_cube! {
    fn run() {
        eprintln!("konyok-attn benches: no CubeCL runtime in this build (add --features konyok-backend/metal)");
    }
}

fn main() {
    run();
}
