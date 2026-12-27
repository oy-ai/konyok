// SPDX-License-Identifier: Apache-2.0

//! CPU worker pool plan: physical cores, reserved host cores, cache domains.
//! A plan reserves whole physical cores for the thread that feeds the device and
//! assigns one worker per remaining physical core, interleaved across cache domains.

use std::collections::BTreeMap;
use std::path::Path;

use konyok_core::{Error, Result};

/// The default worker spin time before parking, in microseconds.
const DEFAULT_SPIN_US: u32 = 4000;

/// One logical CPU as the OS reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuInfo {
    /// The logical CPU number.
    pub cpu: usize,
    /// The physical core number within its package; repeats across packages.
    pub core: usize,
    /// The id of the cache domain shared by this CPU's siblings; 0 when the OS
    /// reports none.
    pub cache_domain: usize,
}

/// The worker assignment for one machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolPlan {
    /// One logical CPU per worker, ordered round-robin across cache domains.
    pub workers: Vec<usize>,
    /// Every logical CPU of the reserved physical cores.
    pub reserved: Vec<usize>,
    /// How long a worker spins before parking, in microseconds.
    pub spin_us: u32,
}

/// Build the pool plan for `cpus`: reserve the lowest `reserve_cores` physical
/// cores (taking every logical CPU of each), then one logical CPU per remaining
/// physical core, ordered round-robin across cache domains. A machine with a
/// single physical core keeps one worker and reserves nothing.
pub fn plan(cpus: &[CpuInfo], reserve_cores: usize) -> PoolPlan {
    let mut siblings: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for info in cpus {
        siblings
            .entry((info.cache_domain, info.core))
            .or_default()
            .push(info.cpu);
    }
    for members in siblings.values_mut() {
        members.sort_unstable();
    }
    let mut ordered: Vec<(usize, usize)> = siblings.keys().copied().collect();
    ordered.sort_unstable_by_key(|&(cache_domain, core)| (core, cache_domain));
    if ordered.len() <= 1 {
        let workers = match ordered.first() {
            Some(key) => vec![siblings[key][0]],
            None => Vec::new(),
        };
        return PoolPlan {
            workers,
            reserved: Vec::new(),
            spin_us: DEFAULT_SPIN_US,
        };
    }
    let reserve = reserve_cores.min(ordered.len());
    let mut reserved: Vec<usize> = ordered[..reserve]
        .iter()
        .flat_map(|key| siblings[key].iter().copied())
        .collect();
    reserved.sort_unstable();
    let mut by_domain: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(cache_domain, core) in &ordered[reserve..] {
        by_domain.entry(cache_domain).or_default().push(core);
    }
    let mut workers = Vec::new();
    let mut slot = 0usize;
    loop {
        let mut taken = false;
        for (cache_domain, cores) in &by_domain {
            if let Some(&core) = cores.get(slot) {
                workers.push(siblings[&(*cache_domain, core)][0]);
                taken = true;
            }
        }
        if !taken {
            break;
        }
        slot += 1;
    }
    PoolPlan {
        workers,
        reserved,
        spin_us: DEFAULT_SPIN_US,
    }
}

/// Read the CPU topology under `root` (`/sys/devices/system/cpu` in production):
/// `cpuN/topology/core_id` and `cpuN/cache/index3/id` per logical CPU. CPUs
/// whose `core_id` is missing are skipped; a missing `cache/index3/id` means
/// cache domain 0. A number that does not parse is [`Error::InvalidInput`], an
/// I/O error is [`Error::io`].
pub fn read_linux_topology(root: &Path) -> Result<Vec<CpuInfo>> {
    let mut numbers = Vec::new();
    let entries =
        std::fs::read_dir(root).map_err(|error| Error::io(root.display().to_string(), error))?;
    for entry in entries {
        let entry = entry.map_err(|error| Error::io(root.display().to_string(), error))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(number) = name.strip_prefix("cpu")
            && let Ok(value) = number.parse::<usize>()
        {
            numbers.push(value);
        }
    }
    numbers.sort_unstable();
    let mut infos = Vec::new();
    for cpu in numbers {
        let cpu_dir = root.join(format!("cpu{cpu}"));
        let core_path = cpu_dir.join("topology/core_id");
        let Some(core_text) = read_optional(&core_path)? else {
            continue;
        };
        let core = parse_number(&core_text, &core_path)?;
        let cache_path = cpu_dir.join("cache/index3/id");
        let cache_domain = match read_optional(&cache_path)? {
            Some(text) => parse_number(&text, &cache_path)?,
            None => 0,
        };
        infos.push(CpuInfo {
            cpu,
            core,
            cache_domain,
        });
    }
    Ok(infos)
}

/// The trimmed contents of `path`, or `None` when the file does not exist.
fn read_optional(path: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text.trim().to_string())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(Error::io(path.display().to_string(), error)),
    }
}

/// Parse a number written in a topology file at `path`.
fn parse_number(text: &str, path: &Path) -> Result<usize> {
    text.parse::<usize>()
        .map_err(|_| Error::InvalidInput(format!("{}: not a number: {}", path.display(), text)))
}

#[cfg(test)]
mod tests {
    use super::{CpuInfo, plan, read_linux_topology};
    use std::path::Path;

    fn write_cpu(root: &Path, cpu: usize, core: usize, cache_domain: Option<usize>) {
        let cpu_dir = root.join(format!("cpu{cpu}"));
        std::fs::create_dir_all(cpu_dir.join("topology")).expect("create topology dir");
        std::fs::write(cpu_dir.join("topology/core_id"), format!("{core}\n"))
            .expect("write core_id");
        if let Some(domain) = cache_domain {
            std::fs::create_dir_all(cpu_dir.join("cache/index3")).expect("create cache dir");
            std::fs::write(cpu_dir.join("cache/index3/id"), format!("{domain}\n"))
                .expect("write cache id");
        }
    }

    #[test]
    fn cpu_pool_one_worker_per_core() {
        let cpus: Vec<CpuInfo> = (0..8)
            .map(|cpu| CpuInfo {
                cpu,
                core: cpu,
                cache_domain: 0,
            })
            .collect();
        let full = plan(&cpus, 0);
        assert_eq!(full.spin_us, 4000);
        assert!(full.reserved.is_empty());
        assert_eq!(full.workers, (0..8).collect::<Vec<usize>>());
        let reserved = plan(&cpus, 2);
        assert_eq!(reserved.reserved, vec![0, 1]);
        assert_eq!(reserved.workers, vec![2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn cpu_pool_reserves_both_siblings() {
        let cpus: Vec<CpuInfo> = (0..4)
            .map(|cpu| CpuInfo {
                cpu,
                core: cpu % 2,
                cache_domain: 0,
            })
            .collect();
        let planned = plan(&cpus, 1);
        assert_eq!(planned.reserved, vec![0, 2]);
        assert_eq!(planned.workers, vec![1]);
    }

    #[test]
    fn cpu_pool_round_robin_across_cache_domains() {
        let cpus: Vec<CpuInfo> = (0..32)
            .map(|cpu| CpuInfo {
                cpu,
                core: cpu % 16,
                cache_domain: (cpu % 16) / 8,
            })
            .collect();
        let full = plan(&cpus, 0);
        assert_eq!(full.workers.len(), 16);
        assert_eq!(full.workers[..4], [0, 8, 1, 9]);
        assert_eq!(
            full.workers,
            vec![0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
        );
        let one = plan(&cpus, 1);
        assert_eq!(one.reserved, vec![0, 16]);
        assert_eq!(one.workers.len(), 15);
    }

    #[test]
    fn cpu_pool_single_core_keeps_worker() {
        let cpus: Vec<CpuInfo> = (0..2)
            .map(|cpu| CpuInfo {
                cpu,
                core: 0,
                cache_domain: 0,
            })
            .collect();
        let reserved = plan(&cpus, 1);
        assert_eq!(reserved.workers, vec![0]);
        assert!(reserved.reserved.is_empty());
        let plain = plan(&cpus, 0);
        assert_eq!(plain.workers, vec![0]);
        assert!(plain.reserved.is_empty());
    }

    #[test]
    fn cpu_pool_reads_topology_fixture() {
        let root = std::env::temp_dir().join(format!(
            "konyok-backend-cpu-pool-topology-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        write_cpu(&root, 0, 0, Some(0));
        write_cpu(&root, 1, 1, Some(0));
        write_cpu(&root, 2, 0, Some(1));
        write_cpu(&root, 3, 1, None);
        let infos = read_linux_topology(&root).expect("read the fixture topology");
        assert_eq!(
            infos,
            vec![
                CpuInfo {
                    cpu: 0,
                    core: 0,
                    cache_domain: 0,
                },
                CpuInfo {
                    cpu: 1,
                    core: 1,
                    cache_domain: 0,
                },
                CpuInfo {
                    cpu: 2,
                    core: 0,
                    cache_domain: 1,
                },
                CpuInfo {
                    cpu: 3,
                    core: 1,
                    cache_domain: 0,
                },
            ]
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
