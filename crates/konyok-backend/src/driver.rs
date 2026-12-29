// SPDX-License-Identifier: Apache-2.0

//! The GPU driver a tuning result was measured under, so that a result measured with another
//! driver is measured again. On macOS the driver ships with the system release; on the wgpu
//! backends (Metal, Vulkan) the driver text the adapter reports is recorded per device when the
//! runtime comes up. Where the driver version cannot be read there is nothing to compare, and the
//! recorded results stay valid.

/// The driver text [`record`] stored, by a device's debug text; the first record for a device
/// stays.
#[cfg(any(not(target_os = "macos"), feature = "metal", feature = "vulkan", test))]
static RECORDED: std::sync::Mutex<Option<std::collections::HashMap<String, String>>> =
    std::sync::Mutex::new(None);

/// The driver version of `device`. On macOS the driver is part of the system, so the release
/// (`uname -r`); elsewhere the text [`record`] stored for this device, `None` when the driver
/// version could not be read.
pub fn version(device: &impl std::fmt::Debug) -> Option<String> {
    let _ = device;
    #[cfg(target_os = "macos")]
    {
        Some(
            rustix::system::uname()
                .release()
                .to_string_lossy()
                .into_owned(),
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let key = format!("{device:?}");
        let recorded = RECORDED
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        recorded.as_ref().and_then(|known| known.get(&key).cloned())
    }
}

/// Store the text [`text`] makes from `name` and `info` for `device`; the first record for a
/// device stays. Only the wgpu backends can read a driver version, so this exists with Metal or
/// Vulkan, and under `test`, so no build carries an unused copy.
#[cfg(any(feature = "metal", feature = "vulkan", test))]
pub(crate) fn record(device: &impl std::fmt::Debug, name: &str, info: &str) {
    let Some(text) = text(name, info) else {
        return;
    };
    let key = format!("{device:?}");
    let mut recorded = RECORDED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let known = recorded.get_or_insert_with(std::collections::HashMap::new);
    known.entry(key).or_insert(text);
}

/// `name` and `info` trimmed with one space between them; `None` when both are empty.
#[cfg(any(feature = "metal", feature = "vulkan", test))]
fn text(name: &str, info: &str) -> Option<String> {
    let joined = [name.trim(), info.trim()]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

#[cfg(test)]
mod tests {
    use super::record;
    use super::text;
    use super::version;

    /// [`text`] of what the card says: both parts, only one, none, and spaces around them.
    #[test]
    fn driver_text_of_what_the_card_says() {
        assert_eq!(
            text("NVIDIA", "555.42.02").as_deref(),
            Some("NVIDIA 555.42.02")
        );
        assert_eq!(text("Apple M3", "").as_deref(), Some("Apple M3"));
        assert_eq!(text("", "  ").as_deref(), None);
        assert_eq!(
            text("  AMD ", "  radv 24.1 ").as_deref(),
            Some("AMD radv 24.1")
        );
    }

    /// The driver of a device nothing was recorded for: on macOS the system release (some, not
    /// empty), elsewhere `None`. Recording one device gives no version to another.
    #[test]
    fn driver_of_an_unknown_device_is_none_or_the_system() {
        record(&"recorded".to_string(), "NVIDIA", "555.42.02");
        let driver = version(&"unknown".to_string());
        #[cfg(target_os = "macos")]
        assert!(
            driver.is_some() && !driver.as_ref().unwrap().is_empty(),
            "{driver:?}"
        );
        #[cfg(not(target_os = "macos"))]
        assert!(driver.is_none(), "{driver:?}");
    }
}
