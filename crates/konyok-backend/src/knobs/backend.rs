// SPDX-License-Identifier: Apache-2.0

//! Group `backend` (Appendix A): the GPU test gate and the wgpu runtime setup (`gate.rs`,
//! `lib.rs`). The fairness knobs (`KONYOK_GPU_*`) live in konyok-wgpu-ext's section `gpu`.

use konyok_config::Knobs;

/// Device runtime setup.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "backend")]
pub struct Backend {
    /// Gate test threads on one GPU at a time (unset = in test binaries only).
    #[knob(legacy = "KONYOK_GPU_TEST_GATE", rule = "map", map = [("1", "true"), ("0", "false")])]
    pub test_gate: Option<bool>,
    /// wgpu memory pools: `adaptive` or `exclusive` (unset = adaptive on macOS and on cards
    /// with their own memory, exclusive pages elsewhere).
    #[knob(words = ["adaptive", "exclusive"], legacy = "KONYOK_WGPU_MEMORY", rule = "parse")]
    pub wgpu_memory: Option<String>,
    /// wgpu runtime: queued tasks before a flush.
    #[knob(default = 128, range = 1..=4294967295, legacy = "KONYOK_WGPU_TASKS_MAX", rule = "parse")]
    pub wgpu_tasks_max: usize,
    /// Log the wgpu runtime setup.
    #[knob(default = false, legacy = "KONYOK_WGPU_DEBUG", rule = "set")]
    pub wgpu_debug: bool,
    /// Vulkan compute wave pin: `auto` (the driver's own width), `32` or `64`. `32` runs compute
    /// at wave32 so the fixed-width kernels are eligible on drivers that report a varying plane
    /// range; the exact preset keeps the pin off.
    #[knob(words = ["auto", "32", "64"], legacy = "KONYOK_VK_WAVE", rule = "parse")]
    pub wave: Option<String>,
}

/// The process's `backend` (read once).
pub fn get() -> &'static Backend {
    static S: std::sync::OnceLock<&'static Backend> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Backend>)
}

#[cfg(test)]
mod tests {
    use super::Backend;
    use konyok_config::Section;

    #[test]
    fn the_wave_knob_is_registered_with_its_legacy_name() {
        let fields = Backend::fields();
        let paths: Vec<&str> = fields.iter().map(|field| field.path).collect();
        assert!(
            paths.contains(&"backend.wave"),
            "backend.wave is registered"
        );
        let wave = fields
            .iter()
            .find(|field| {
                field
                    .legacy
                    .as_ref()
                    .is_some_and(|legacy| legacy.0 == "KONYOK_VK_WAVE")
            })
            .map(|field| field.path);
        assert_eq!(wave, Some("backend.wave"));
    }
}
