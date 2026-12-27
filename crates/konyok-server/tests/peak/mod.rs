// SPDX-License-Identifier: Apache-2.0

/// The most memory this process has held, in bytes.
#[allow(unsafe_code)]
pub fn bytes() -> usize {
    // SAFETY: `rusage` is plain data, for which all zeros is a value.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: the call only writes to the `rusage` it is given.
    let code = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
    assert_eq!(code, 0);
    let unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
    usize::try_from(usage.ru_maxrss).unwrap() * unit
}
