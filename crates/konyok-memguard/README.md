# konyok-memguard

A guard that keeps an inference process from hanging the machine it runs
on.

An engine process that loads models of tens to hundreds of gigabytes can
take the whole machine down even when it only checks its own budgets, if
other processes hold the rest of the memory. This crate is the check that
sees the whole machine:

- `sys` — what the OS really has free (on macOS: free, inactive,
  speculative and purgeable pages plus the wired limit; on Linux:
  `/proc/meminfo`) and per-process footprints.
- `ledger` — a small `flock`-protected file where every process on the
  machine publishes what it plans to hold, so a benchmark running beside a
  server sees the server's load in flight.
- `admit` — the admission math: a big allocation is admitted only when
  `available - pending (all processes) - reserve >= need`.
- `experts` — the expert tier plan: the engine derives where the MoE
  expert bytes live (device slot pool, host RAM, SSD) from the model, the
  run and the device room, with a floor of two tokens in flight;
  `KONYOK_EXPERT_BUDGET` (or the model option `mem_budget`) overrides the
  budget, `0` forces every expert resident.
- `MemGuard` and `Ticket` — the process-wide guard every big allocation
  goes through (model loads, KV pools, prompt-cache restores). A ticket is
  held as long as the memory is.
- `pressure` — the OS memory-pressure level (macOS
  `kern.memorystatus_vm_pressure_level`, Linux PSI), a polling monitor and
  listeners (warn: drop caches; critical: unload idle models, refuse new
  requests).

The reserve defaults to `max(8 GiB, 10% of RAM)`; `--mem-reserve` and
`KONYOK_MEM_RESERVE` (`16G`, `8192M`, `12%`, `0`) override it, and
`KONYOK_MEM_GUARD=off` turns the guard off.

## Where it sits in the engine

Part of the `konyok` workspace, layer L0 (foundation). Every crate that
allocates big buffers (the model registry, KV pools, benchmarks) goes
through `MemGuard`.

## Usage

```text
let guard = konyok_memguard::MemGuard::install_global(konyok_memguard::GuardConfig::from_env()?);
let ticket = guard.admit("model-loader", "weights", bytes)?;  // held while the memory is
```

## Feature flags

None.