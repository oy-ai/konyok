// SPDX-License-Identifier: Apache-2.0

//! Group `attn`: the flash attention knobs of the section root.

use konyok_config::Knobs;

/// The flash attention knobs of the `attn` root.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "attn")]
pub struct Attn {
    /// Lazy rescale threshold of the flash kernels, log2 units: 0 (default) = exact softmax.
    #[knob(
        default = 0.0,
        legacy = "KONYOK_ATTN_RESCALE_THRESHOLD",
        rule = "parse"
    )]
    pub rescale_threshold: f64,
}

/// The process's `attn` (read once).
pub fn get() -> &'static Attn {
    static S: std::sync::OnceLock<&'static Attn> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Attn>)
}
