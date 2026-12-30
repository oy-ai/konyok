// SPDX-License-Identifier: Apache-2.0

//! What the operating system says about memory: the whole machine ([`SystemMemory`]) and one
//! process ([`ProcInfo`]). [`OsProbe`] reads the real OS; tests implement [`SystemProbe`] to
//! simulate a full machine or other processes.

use konyok_core::{Bytes, Result};
use serde::{Deserialize, Serialize};
use std::fmt;

/// A reading of the machine's memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemMemory {
    /// Physical RAM (`hw.memsize`, `MemTotal`).
    pub total: Bytes,
    /// What a new allocation can get without pushing anything out but caches: macOS free
    /// (speculative read-ahead included) + inactive + purgeable pages (the page cache of mmapped
    /// files is inactive and reclaimed on demand), Linux `MemAvailable`.
    pub available: Bytes,
    /// Truly free pages.
    pub free: Bytes,
    /// Wired pages (kernel, GPU buffers resident for the GPU, mlock).
    pub wired: Bytes,
    /// Pages the compressor occupies.
    pub compressed: Bytes,
    /// The system-wide wired ceiling (`iogpu.wired_limit_mb` when set, else
    /// `vm.global_user_wire_limit`): Metal buffers are wired, so a GPU load past it fails.
    pub wire_limit: Option<Bytes>,
}

/// A live process as the ledger sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcInfo {
    /// An identity that changes when the pid is reused (the process's start time); `None` when it
    /// cannot be read (another user's process).
    pub start: Option<u64>,
    /// Physical footprint (macOS `ri_phys_footprint`: anonymous + GPU memory, not clean mmapped
    /// file pages; Linux `RssAnon`); `None` when it cannot be read.
    pub footprint: Option<Bytes>,
}

/// The OS, or a simulation of it.
pub trait SystemProbe: Send + Sync + fmt::Debug {
    /// The machine's memory now.
    fn memory(&self) -> Result<SystemMemory>;
    /// A process, or `None` when it is gone.
    fn process(&self, pid: u32) -> Option<ProcInfo>;
    /// This process's id.
    fn own_pid(&self) -> u32 {
        std::process::id()
    }
}

/// The real OS.
#[derive(Debug, Default, Clone, Copy)]
pub struct OsProbe;

impl SystemProbe for OsProbe {
    fn memory(&self) -> Result<SystemMemory> {
        os::memory()
    }
    fn process(&self, pid: u32) -> Option<ProcInfo> {
        os::process(pid)
    }
}

/// Ends the process now with `code`, without exit handlers or destructors (unix `_exit`; elsewhere
/// [`std::process::exit`]).
pub fn exit_immediately(code: i32) -> ! {
    #[cfg(unix)]
    {
        // SAFETY: `_exit` only ends the process; no Rust state is observed afterwards.
        unsafe { libc::_exit(code) }
    }
    #[cfg(not(unix))]
    {
        std::process::exit(code)
    }
}

/// The OS memory-pressure level as a raw reading: `(level, free_percent)` where level is 1
/// normal, 2 warn, 4 critical (macOS `kern.memorystatus_vm_pressure_level`), and `free_percent`
/// is `kern.memorystatus_level` (macOS) or `MemAvailable / MemTotal` (Linux).
pub fn raw_pressure() -> Result<(u32, Option<u32>)> {
    os::pressure()
}

/// This process's physical footprint and lifetime-maximum footprint in bytes (macOS
/// `proc_pid_rusage` with `RUSAGE_INFO_V4`: dirty anonymous memory plus GPU allocations, what
/// Activity Monitor's "Memory" column shows); `None` on other OSes or when the query fails.
pub fn self_footprint() -> Option<(u64, u64)> {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `rusage_info_v4` is plain integers; an all-zero value is valid.
        let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
        let pid = i32::try_from(std::process::id()).ok()?;
        // SAFETY: `info` is a valid writable `rusage_info_v4` and the flavor matches the struct.
        let rc =
            unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, (&raw mut info).cast()) };
        (rc == 0).then_some((info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint))
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Host RAM as `(total, available)` bytes: macOS `hw.memsize` and the free, inactive and purgeable
/// pages plus the active file cache (capped at total); Linux `MemTotal` and `MemAvailable`; Windows total and available
/// physical memory. `Err` when the OS cannot be queried.
pub fn host_memory() -> Result<(u64, u64)> {
    let memory = os::memory()?;
    Ok((memory.total.0, memory.available.0))
}

#[cfg(target_os = "macos")]
mod os {
    use super::{ProcInfo, SystemMemory};
    use konyok_core::{Bytes, Error, Result};

    fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
        let mut buf = [0u8; 8];
        let mut len: libc::size_t = buf.len();
        // SAFETY: `name` is NUL-terminated, the kernel writes at most `len` bytes into `buf`, nothing is set.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr().cast(),
                &raw mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        match (rc, len) {
            (0, 8) => Some(u64::from_ne_bytes(buf)),
            (0, 4) => Some(u64::from(u32::from_ne_bytes([
                buf[0], buf[1], buf[2], buf[3],
            ]))),
            _ => None,
        }
    }

    /// Page counts of `vm_statistics64` that the available memory comes from.
    struct Pages {
        free: u64,
        speculative: u64,
        inactive: u64,
        purgeable: u64,
        file_backed: u64,
    }

    /// Pages a program can get without pushing out another program's data: the free, inactive and
    /// purgeable pages, or the free and purgeable pages with the whole file cache, active or not,
    /// whichever is more.
    fn available_pages(p: &Pages) -> u64 {
        let by_age = p
            .free
            .saturating_add(p.inactive)
            .saturating_add(p.purgeable);
        let by_kind = p
            .free
            .saturating_sub(p.speculative)
            .saturating_add(p.file_backed)
            .saturating_add(p.purgeable);
        by_age.max(by_kind)
    }

    /// `available` counts the pages of [`available_pages`]. `free_count` already includes the
    /// speculative pages (`vm_stat` prints "Pages free" as free − speculative, and speculative on its
    /// own line), and so does `external_page_count`, the file cache: adding both without taking them
    /// off once would count the read-ahead cache twice.
    pub(super) fn memory() -> Result<SystemMemory> {
        let total = sysctl_u64(c"hw.memsize")
            .filter(|v| *v > 0)
            .ok_or_else(|| Error::Backend("sysctl hw.memsize failed".into()))?;
        let page = rustix::param::page_size();
        let page = u64::try_from(page)
            .ok()
            .filter(|p| *p > 0)
            .ok_or_else(|| Error::Backend(format!("page size = {page}")))?;
        #[allow(
            deprecated,
            reason = "libc points at the mach2 crate; this call is all we need"
        )]
        // SAFETY: `mach_host_self` has no preconditions; it returns this task's host port.
        let host = unsafe { libc::mach_host_self() };
        // SAFETY: an all-zero `vm_statistics64` is a valid value (plain integers).
        let mut s: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: `s` holds `count` (HOST_VM_INFO64_COUNT) `integer_t`s; the kernel writes at most that many.
        let rc = unsafe {
            libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                (&raw mut s).cast(),
                &raw mut count,
            )
        };
        if rc != libc::KERN_SUCCESS {
            return Err(Error::Backend(format!(
                "host_statistics64 failed: kern_return {rc}"
            )));
        }
        let p = |n: u32| Bytes(u64::from(n).saturating_mul(page));
        let available = Bytes(
            available_pages(&Pages {
                free: s.free_count.into(),
                speculative: s.speculative_count.into(),
                inactive: s.inactive_count.into(),
                purgeable: s.purgeable_count.into(),
                file_backed: s.external_page_count.into(),
            })
            .saturating_mul(page)
            .min(total),
        );
        let wire_limit = match sysctl_u64(c"iogpu.wired_limit_mb") {
            Some(mb) if mb > 0 => Some(Bytes(mb << 20)),
            _ => sysctl_u64(c"vm.global_user_wire_limit").map(Bytes),
        };
        Ok(SystemMemory {
            total: Bytes(total),
            available,
            free: p(s.free_count.saturating_sub(s.speculative_count)),
            wired: p(s.wire_count),
            compressed: p(s.compressor_page_count),
            wire_limit,
        })
    }

    /// `None` for a process that does not exist; one that is alive but not ours to read has neither
    /// a start time nor a footprint.
    pub(super) fn process(pid: u32) -> Option<ProcInfo> {
        let ipid = i32::try_from(pid).ok().filter(|p| *p > 0)?;
        let target = rustix::process::Pid::from_raw(ipid)?;
        if let Err(e) = rustix::process::test_kill_process(target)
            && e != rustix::io::Errno::PERM
        {
            return None;
        }
        // SAFETY: an all-zero `rusage_info_v2` is a valid value (plain integers).
        let mut ri: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        // SAFETY: `ri` is a `rusage_info_v2`, the struct the RUSAGE_INFO_V2 flavor writes.
        let rc = unsafe { libc::proc_pid_rusage(ipid, libc::RUSAGE_INFO_V2, (&raw mut ri).cast()) };
        if rc != 0 {
            return Some(ProcInfo {
                start: None,
                footprint: None,
            });
        }
        Some(ProcInfo {
            start: Some(ri.ri_proc_start_abstime),
            footprint: Some(Bytes(ri.ri_phys_footprint)),
        })
    }

    pub(super) fn pressure() -> Result<(u32, Option<u32>)> {
        let level = sysctl_u64(c"kern.memorystatus_vm_pressure_level").ok_or_else(|| {
            Error::Backend("sysctl kern.memorystatus_vm_pressure_level failed".into())
        })?;
        let free = sysctl_u64(c"kern.memorystatus_level").and_then(|v| u32::try_from(v).ok());
        Ok((u32::try_from(level).unwrap_or(4), free))
    }

    #[cfg(test)]
    mod tests {
        use super::{Pages, available_pages, memory};

        fn pages(free: u64, speculative: u64, inactive: u64, purgeable: u64, cache: u64) -> Pages {
            Pages {
                free,
                speculative,
                inactive,
                purgeable,
                file_backed: cache,
            }
        }

        #[test]
        fn available_counts_active_file_cache() {
            assert_eq!(available_pages(&pages(100, 10, 50, 5, 400)), 495);
        }

        #[test]
        fn available_is_never_below_the_old_count() {
            assert_eq!(available_pages(&pages(100, 10, 300, 5, 20)), 405);
        }

        #[test]
        fn available_counts_read_ahead_once() {
            assert_eq!(available_pages(&pages(100, 40, 0, 0, 40)), 100);
        }

        #[test]
        fn available_does_not_overflow() {
            let most = u64::MAX;
            assert_eq!(available_pages(&pages(most, most, most, most, most)), most);
            assert_eq!(available_pages(&pages(0, 10, 0, 0, 0)), 0);
        }

        #[test]
        fn available_of_this_mac_is_plausible() {
            let memory = memory().unwrap();
            assert!(memory.available.0 > 0);
            assert!(memory.available <= memory.total);
        }
    }
}

#[cfg(target_os = "linux")]
mod os {
    use super::{ProcInfo, SystemMemory};
    use konyok_core::{Bytes, Error, Result};

    fn kib_field(text: &str, name: &str) -> Option<u64> {
        text.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map(|kib| kib * 1024)
    }

    pub(super) fn memory() -> Result<SystemMemory> {
        let text =
            std::fs::read_to_string("/proc/meminfo").map_err(|e| Error::io("/proc/meminfo", e))?;
        let total = kib_field(&text, "MemTotal:")
            .ok_or_else(|| Error::Format("/proc/meminfo lacks MemTotal".into()))?;
        let available = kib_field(&text, "MemAvailable:")
            .ok_or_else(|| Error::Format("/proc/meminfo lacks MemAvailable".into()))?;
        Ok(SystemMemory {
            total: Bytes(total),
            available: Bytes(available.min(total)),
            free: Bytes(kib_field(&text, "MemFree:").unwrap_or(0)),
            wired: Bytes(kib_field(&text, "Unevictable:").unwrap_or(0)),
            compressed: Bytes::ZERO,
            wire_limit: None,
        })
    }

    /// The start time is field 22 of `stat`, counted after the `(comm)` field, which may contain
    /// spaces.
    pub(super) fn process(pid: u32) -> Option<ProcInfo> {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let start = stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().nth(19))
            .and_then(|v| v.parse::<u64>().ok());
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok();
        let footprint = status
            .as_deref()
            .and_then(|s| kib_field(s, "RssAnon:"))
            .map(Bytes);
        Some(ProcInfo { start, footprint })
    }

    /// From PSI: `full avg10` is the share of time every task stalled on memory.
    pub(super) fn pressure() -> Result<(u32, Option<u32>)> {
        let psi = std::fs::read_to_string("/proc/pressure/memory").ok();
        let avg10 = |kind: &str| -> Option<f64> {
            psi.as_deref()?
                .lines()
                .find(|l| l.starts_with(kind))?
                .split_whitespace()
                .find_map(|kv| kv.strip_prefix("avg10="))?
                .parse()
                .ok()
        };
        let level = match (avg10("full"), avg10("some")) {
            (Some(f), _) if f >= 10.0 => 4,
            (_, Some(s)) if s >= 20.0 => 2,
            _ => 1,
        };
        let m = memory()?;
        let free = (m.total.0 > 0)
            .then(|| u32::try_from(m.available.0.saturating_mul(100) / m.total.0).unwrap_or(100));
        Ok((level, free))
    }
}

#[cfg(windows)]
mod os {
    use super::{ProcInfo, SystemMemory};
    use konyok_core::{Bytes, Error, Result};

    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut core::ffi::c_void;
        fn CloseHandle(h: *mut core::ffi::c_void) -> i32;
        fn GetProcessTimes(
            h: *mut core::ffi::c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetExitCodeProcess(h: *mut core::ffi::c_void, code: *mut u32) -> i32;
        fn K32GetProcessMemoryInfo(
            h: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
    }

    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;

    pub(super) fn memory() -> Result<SystemMemory> {
        let mut st = MemoryStatusEx {
            length: size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `st` is a valid MEMORYSTATUSEX with `length` set, as the call requires.
        if unsafe { GlobalMemoryStatusEx(&raw mut st) } == 0 {
            return Err(Error::io(
                "GlobalMemoryStatusEx",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(SystemMemory {
            total: Bytes(st.total_phys),
            available: Bytes(st.avail_phys.min(st.total_phys)),
            free: Bytes(st.avail_phys),
            wired: Bytes::ZERO,
            compressed: Bytes::ZERO,
            wire_limit: None,
        })
    }

    pub(super) fn process(pid: u32) -> Option<ProcInfo> {
        if pid == 0 {
            return None;
        }
        // SAFETY: plain query; a null handle means the process is gone or not ours to query.
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h.is_null() {
            return None;
        }
        let mut code = 0u32;
        // SAFETY: `h` is a live process handle and `code` a valid out-pointer.
        let alive = unsafe { GetExitCodeProcess(h, &raw mut code) } != 0 && code == STILL_ACTIVE;
        let mut t = [FileTime::default(); 4];
        // SAFETY: `h` is a live process handle; the four out-pointers are valid FILETIMEs.
        let start = (alive
            && unsafe {
                GetProcessTimes(
                    h,
                    &raw mut t[0],
                    &raw mut t[1],
                    &raw mut t[2],
                    &raw mut t[3],
                )
            } != 0)
            .then(|| (u64::from(t[0].high) << 32) | u64::from(t[0].low));
        let mut pm = ProcessMemoryCountersEx {
            cb: size_of::<ProcessMemoryCountersEx>() as u32,
            ..Default::default()
        };
        // SAFETY: `h` is a live process handle; `pm` is a valid PROCESS_MEMORY_COUNTERS_EX.
        let footprint = (alive && unsafe { K32GetProcessMemoryInfo(h, &raw mut pm, pm.cb) } != 0)
            .then(|| Bytes(pm.private_usage as u64));
        // SAFETY: `h` was opened above and is closed once.
        unsafe { CloseHandle(h) };
        alive.then_some(ProcInfo { start, footprint })
    }

    /// Windows exposes no pressure level: "normal" with the available share, as on Linux without PSI.
    pub(super) fn pressure() -> Result<(u32, Option<u32>)> {
        let m = memory()?;
        let free = (m.total.0 > 0)
            .then(|| u32::try_from(m.available.0.saturating_mul(100) / m.total.0).unwrap_or(100));
        Ok((1, free))
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
mod os {
    use super::{ProcInfo, SystemMemory};
    use konyok_core::{Error, Result};

    pub(super) fn memory() -> Result<SystemMemory> {
        Err(Error::Unsupported(format!(
            "system memory query on {}",
            std::env::consts::OS
        )))
    }
    pub(super) fn process(_pid: u32) -> Option<ProcInfo> {
        None
    }
    pub(super) fn pressure() -> Result<(u32, Option<u32>)> {
        Err(Error::Unsupported("memory pressure query".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pid 0 and an absurd pid are not processes we track.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn the_os_reports_memory_and_this_process() {
        let m = OsProbe.memory().unwrap();
        assert!(m.total.0 >= 1 << 30, "{m:?}");
        assert!(m.available.0 > 0 && m.available <= m.total, "{m:?}");
        let me = OsProbe.process(std::process::id()).unwrap();
        assert!(me.start.is_some(), "{me:?}");
        assert!(me.footprint.unwrap().0 > 0, "{me:?}");
        assert!(OsProbe.process(0).is_none());
        assert!(OsProbe.process(i32::MAX as u32).is_none());
        let (level, _) = raw_pressure().unwrap();
        assert!(matches!(level, 1 | 2 | 4), "{level}");
    }
}
