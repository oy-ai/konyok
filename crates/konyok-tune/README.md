# konyok-tune

Sleep-time tuning for konyok: work the engine does while no request is in
flight, turned into gated, reversible adapter improvements that never touch
the base weights. The design is `docs/rfc/sleep-tune.md`.

**Not connected to the server yet:** `konyok serve` does not know a `[sleep]`
section and refuses to start with one. `sleep::SleepSettings` parses this form:

```toml
[sleep]
modes = ["light", "tune"]
idle_after_s = 300
quiet_hours = "01:00-06:00"
thermal_limit_c = 85
max_step_ms = 40

[sleep.budget]
vram_mb = 2048
ram_mb = 4096
cpu_pct = 25
steps_per_night = 2000
```

Modules: `sleep` (modes, triggers, budgets, scheduler policy), `capture`,
`dataset`, `job`, `gate` and `teacher`. The crate has no feature flags.
