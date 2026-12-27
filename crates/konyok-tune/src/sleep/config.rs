// SPDX-License-Identifier: Apache-2.0

//! The `[sleep]` section of `serve.toml` (`docs/rfc/sleep-tune.md` §API and §Modes).
//!
//! ```toml
//! [sleep]
//! modes = ["light", "tune"]
//! idle_after_s = 300
//! quiet_hours = "01:00-06:00"
//! thermal_limit_c = 85
//! max_step_ms = 40
//!
//! [sleep.budget]
//! vram_mb = 2048
//! ram_mb = 4096
//! cpu_pct = 25
//! steps_per_night = 2000
//!
//! [sleep.limits.light]
//! ram_mb = 1024
//! max_duration_s = 300
//! ```
//!
//! A missing section, a missing `modes` key and `modes = ["off"]` all mean sleep is off: nothing
//! runs and the engine behaves as it does without this crate. `quiet_hours` takes one
//! `"HH:MM-HH:MM"` window or a list of them; a window whose end is before its start wraps past
//! midnight. `[sleep.limits.<mode>]` overrides the RFC's per-mode memory budget and max duration.
//! Every validation failure is [`Error::InvalidInput`]; nothing here panics.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use konyok_core::{Error, Result};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Preemption granularity cap when `max_step_ms` is not set (the RFC's example value).
pub const DEFAULT_MAX_STEP_MS: u32 = 40;

const MINUTES_PER_DAY: u16 = 24 * 60;

/// A sleep mode (`docs/rfc/sleep-tune.md` §Modes).
///
/// Variants are declared in priority order, so the derived [`Ord`] agrees with
/// [`Mode::priority`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Mode {
    /// Nothing runs; the default.
    Off,
    Swarm,
    /// Cheap chores within a small RAM, VRAM and CPU budget.
    Light,
    /// Cache and pool maintenance with checkpoint and retry in the next window.
    Maintenance,
    /// One bench script with the GPU to itself.
    Bench,
    /// Drafter and teacher work inside the tune envelope.
    Dream,
    /// A LoRA tune job holding one memguard ticket.
    Tune,
    /// The thermal or power envelope: suspends every other mode until the cap lifts.
    Power,
}

impl Mode {
    /// Every mode, lowest priority first.
    pub const ALL: [Mode; 8] = [
        Mode::Off,
        Mode::Swarm,
        Mode::Light,
        Mode::Maintenance,
        Mode::Bench,
        Mode::Dream,
        Mode::Tune,
        Mode::Power,
    ];

    /// The name used in config and on the wire.
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Swarm => "swarm",
            Mode::Light => "light",
            Mode::Maintenance => "maintenance",
            Mode::Bench => "bench",
            Mode::Dream => "dream",
            Mode::Tune => "tune",
            Mode::Power => "power",
        }
    }

    /// Scheduling priority: higher runs first, contention preempts the lowest first.
    pub fn priority(self) -> u8 {
        match self {
            Mode::Off => 0,
            Mode::Swarm => 10,
            Mode::Light => 20,
            Mode::Maintenance => 30,
            Mode::Bench => 40,
            Mode::Dream => 50,
            Mode::Tune => 60,
            Mode::Power => 70,
        }
    }

    /// The RFC's default memory budget and max duration for this mode.
    pub fn default_limits(self) -> ModeLimits {
        let limits = |ram_mb, device_mb, cpu_pct, gpu, max_duration| ModeLimits {
            ram_mb,
            device_mb,
            cpu_pct,
            gpu,
            max_duration,
        };
        match self {
            Mode::Off => limits(None, None, None, GpuAccess::None, MaxDuration::Seconds(0)),
            Mode::Swarm => limits(
                None,
                None,
                None,
                GpuAccess::Shared,
                MaxDuration::Seconds(1800),
            ),
            Mode::Light => limits(
                Some(2048),
                Some(1024),
                Some(25),
                GpuAccess::Shared,
                MaxDuration::Seconds(600),
            ),
            Mode::Maintenance => limits(
                Some(2048),
                None,
                None,
                GpuAccess::Shared,
                MaxDuration::Seconds(1800),
            ),
            Mode::Bench => limits(None, None, None, GpuAccess::Exclusive, MaxDuration::OneRun),
            Mode::Dream | Mode::Tune => limits(
                None,
                None,
                None,
                GpuAccess::Ticket,
                MaxDuration::QuietWindow,
            ),
            Mode::Power => limits(
                None,
                None,
                None,
                GpuAccess::Envelope,
                MaxDuration::UntilCapLifts,
            ),
        }
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Mode {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Mode::ALL
            .into_iter()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| Error::InvalidInput(unknown_mode(s)))
    }
}

impl Serialize for Mode {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Mode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Mode::ALL
            .into_iter()
            .find(|m| m.as_str() == name)
            .ok_or_else(|| serde::de::Error::custom(unknown_mode(&name)))
    }
}

fn unknown_mode(name: &str) -> String {
    let known: Vec<&str> = Mode::ALL.iter().map(|m| m.as_str()).collect();
    format!("unknown sleep mode `{name}` (known: {})", known.join(", "))
}

/// What a sleep trigger is: why a mode may become active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Trigger {
    /// No in-flight sequence and an empty queue for `idle_after_s` seconds.
    Idle,
    /// Local time is inside a `quiet_hours` window.
    QuietHours,
    /// Entered over HTTP or the CLI; overrides the other triggers until the mode's max duration.
    Manual,
    /// The temperature reached `thermal_limit_c`: everything but `power` is suspended.
    Thermal,
}

/// How a mode may use the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuAccess {
    /// No GPU work.
    None,
    /// At most one shared GPU slot, never exclusive; yielded when a request arrives.
    Shared,
    /// The GPU to itself for the run.
    Exclusive,
    /// One memguard ticket sized by the job's formula (§Memory).
    Ticket,
    /// The thermal or power cap from the probe.
    Envelope,
}

/// How long a mode may stay active once entered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxDuration {
    /// A fixed number of seconds (for `swarm`, the length of one slice).
    Seconds(u64),
    /// Until the current quiet-hours window closes.
    QuietWindow,
    /// One bench script.
    OneRun,
    /// Until the thermal or power cap lifts.
    UntilCapLifts,
}

/// Memory budget and max duration of one mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModeLimits {
    /// Host RAM cap in MiB; `None` means the mode has no RAM cap of its own.
    pub ram_mb: Option<u64>,
    /// Device memory cap in MiB (`vram_mb` in config); `None` means no cap of its own.
    pub device_mb: Option<u64>,
    /// CPU share cap in percent of the host.
    pub cpu_pct: Option<u8>,
    /// How the mode may use the GPU.
    pub gpu: GpuAccess,
    /// How long the mode may stay active once entered.
    pub max_duration: MaxDuration,
}

/// The modes configured to run, highest priority first.
///
/// An empty stack is `off`. `power` is an envelope rather than a peer: while it is in the stack
/// [`ModeStack::runnable`] yields only `power`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModeStack {
    modes: Vec<Mode>,
}

impl ModeStack {
    /// A stack from configured modes in any order. `off` alone (or nothing) is the empty stack;
    /// `off` next to another mode and a mode listed twice are [`Error::InvalidInput`].
    pub fn new(modes: &[Mode]) -> Result<Self> {
        Self::build(modes).map_err(Error::InvalidInput)
    }

    fn build(modes: &[Mode]) -> std::result::Result<Self, String> {
        if modes.contains(&Mode::Off) && modes.iter().any(|m| *m != Mode::Off) {
            return Err("sleep.modes: `off` cannot be stacked with other modes".into());
        }
        let mut sorted: Vec<Mode> = modes.iter().copied().filter(|m| *m != Mode::Off).collect();
        sorted.sort_by_key(|m| std::cmp::Reverse(m.priority()));
        if let Some(pair) = sorted.windows(2).find(|w| w[0] == w[1]) {
            return Err(format!("sleep.modes: `{}` is listed twice", pair[0]));
        }
        Ok(Self { modes: sorted })
    }

    /// True when nothing may run.
    pub fn is_off(&self) -> bool {
        self.modes.is_empty()
    }

    /// The modes, highest priority first.
    pub fn modes(&self) -> &[Mode] {
        &self.modes
    }

    /// True when `mode` is in the stack.
    pub fn contains(&self, mode: Mode) -> bool {
        self.modes.contains(&mode)
    }

    /// The order in which contention preempts members: lowest priority first.
    pub fn preempt_order(&self) -> impl Iterator<Item = Mode> + '_ {
        self.modes.iter().rev().copied()
    }

    /// The modes allowed to run now, highest priority first: only `power` while it is stacked.
    pub fn runnable(&self) -> &[Mode] {
        if self.contains(Mode::Power) {
            &self.modes[..1]
        } else {
            &self.modes
        }
    }
}

/// One local-time window `"HH:MM-HH:MM"`, start inclusive and end exclusive.
///
/// When the end is before the start the window wraps past midnight: `"22:00-02:00"` holds from
/// 22:00 to 01:59.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuietWindow {
    start: u16,
    end: u16,
}

impl QuietWindow {
    /// A window from minutes after local midnight; `start == end` and minutes past 23:59 are
    /// [`Error::InvalidInput`].
    pub fn new(start_minute: u16, end_minute: u16) -> Result<Self> {
        Self::checked(start_minute, end_minute).map_err(Error::InvalidInput)
    }

    fn checked(start: u16, end: u16) -> std::result::Result<Self, String> {
        if start >= MINUTES_PER_DAY || end >= MINUTES_PER_DAY {
            return Err(format!(
                "sleep.quiet_hours: minute {} is past 23:59",
                start.max(end)
            ));
        }
        if start == end {
            return Err(format!(
                "sleep.quiet_hours: window {} starts and ends at the same time",
                Self { start, end }
            ));
        }
        Ok(Self { start, end })
    }

    fn parse(s: &str) -> std::result::Result<Self, String> {
        let bad = || format!("sleep.quiet_hours: `{s}` is not a `HH:MM-HH:MM` window");
        let (from, to) = s.split_once('-').ok_or_else(bad)?;
        let minute = |hm: &str| -> Option<u16> {
            let (h, m) = hm.trim().split_once(':')?;
            if h.len() != 2 || m.len() != 2 {
                return None;
            }
            let (h, m) = (h.parse::<u16>().ok()?, m.parse::<u16>().ok()?);
            (h < 24 && m < 60).then_some(h * 60 + m)
        };
        Self::checked(minute(from).ok_or_else(bad)?, minute(to).ok_or_else(bad)?)
    }

    /// Start, in minutes after local midnight.
    pub fn start_minute(&self) -> u16 {
        self.start
    }

    /// End (exclusive), in minutes after local midnight.
    pub fn end_minute(&self) -> u16 {
        self.end
    }

    /// True when the window runs past midnight.
    pub fn wraps_midnight(&self) -> bool {
        self.end < self.start
    }

    /// True when `minute_of_day` (minutes after local midnight, taken modulo one day) is inside.
    pub fn contains(&self, minute_of_day: u16) -> bool {
        let m = minute_of_day % MINUTES_PER_DAY;
        if self.wraps_midnight() {
            m >= self.start || m < self.end
        } else {
            m >= self.start && m < self.end
        }
    }
}

impl FromStr for QuietWindow {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s).map_err(Error::InvalidInput)
    }
}

impl fmt::Display for QuietWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:02}:{:02}-{:02}:{:02}",
            self.start / 60,
            self.start % 60,
            self.end / 60,
            self.end % 60
        )
    }
}

/// The quiet-hours trigger: any number of windows, empty when not configured.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuietHours {
    windows: Vec<QuietWindow>,
}

impl QuietHours {
    /// The configured windows.
    pub fn windows(&self) -> &[QuietWindow] {
        &self.windows
    }

    /// True when no window is configured.
    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    /// True when `minute_of_day` is inside any window.
    pub fn contains(&self, minute_of_day: u16) -> bool {
        self.windows.iter().any(|w| w.contains(minute_of_day))
    }
}

/// `[sleep.budget]`: the cap on the whole stack. Unset fields leave the cap to each mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SleepBudget {
    /// Device memory, MiB (`vram_mb` in config).
    pub device_mb: Option<u64>,
    /// Host RAM, MiB.
    pub ram_mb: Option<u64>,
    /// CPU share, percent of the host (1 to 100).
    pub cpu_pct: Option<u8>,
    /// Tune micro-steps per night.
    pub steps_per_night: Option<u64>,
}

/// The validated `[sleep]` section.
///
/// [`Default`] is off. Deserializing validates, so a `SleepSettings` field in a larger config
/// struct (with `#[serde(default)]`) rejects bad input at parse time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SleepSettings {
    modes: ModeStack,
    idle_after_seconds: Option<u64>,
    quiet_hours: QuietHours,
    thermal_limit_celsius: Option<u16>,
    max_step_ms: u32,
    budget: SleepBudget,
    limits: BTreeMap<Mode, ModeLimits>,
}

impl Default for SleepSettings {
    fn default() -> Self {
        Self {
            modes: ModeStack::default(),
            idle_after_seconds: None,
            quiet_hours: QuietHours::default(),
            thermal_limit_celsius: None,
            max_step_ms: DEFAULT_MAX_STEP_MS,
            budget: SleepBudget::default(),
            limits: BTreeMap::new(),
        }
    }
}

impl SleepSettings {
    /// The `[sleep]` section of a whole `serve.toml` document; other sections are ignored and a
    /// missing section is off. Malformed TOML and invalid values are [`Error::InvalidInput`].
    pub fn from_serve_toml(doc: &str) -> Result<Self> {
        let invalid =
            |e: toml::de::Error| Error::InvalidInput(format!("serve.toml: {}", e.message()));
        let mut table: toml::Table = toml::from_str(doc).map_err(invalid)?;
        match table.remove("sleep") {
            None => Ok(Self::default()),
            Some(section) => section.try_into().map_err(invalid),
        }
    }

    /// True when nothing may run.
    pub fn is_off(&self) -> bool {
        self.modes.is_off()
    }

    /// The configured modes, highest priority first.
    pub fn modes(&self) -> &ModeStack {
        &self.modes
    }

    /// Seconds without an in-flight sequence before the idle trigger fires; `None` when the idle
    /// trigger is not configured.
    pub fn idle_after_seconds(&self) -> Option<u64> {
        self.idle_after_seconds
    }

    /// The quiet-hours windows.
    pub fn quiet_hours(&self) -> &QuietHours {
        &self.quiet_hours
    }

    /// Temperature in °C above which everything but `power` is suspended.
    pub fn thermal_limit_celsius(&self) -> Option<u16> {
        self.thermal_limit_celsius
    }

    /// The preemption granularity cap: no micro-step may run longer.
    pub fn max_step_ms(&self) -> u32 {
        self.max_step_ms
    }

    /// The cap on the whole stack.
    pub fn budget(&self) -> &SleepBudget {
        &self.budget
    }

    /// The triggers this config enables; `manual` is always available.
    pub fn triggers(&self) -> Vec<Trigger> {
        let mut triggers = Vec::with_capacity(4);
        if self.idle_after_seconds.is_some() {
            triggers.push(Trigger::Idle);
        }
        if !self.quiet_hours.is_empty() {
            triggers.push(Trigger::QuietHours);
        }
        triggers.push(Trigger::Manual);
        if self.thermal_limit_celsius.is_some() {
            triggers.push(Trigger::Thermal);
        }
        triggers
    }

    /// A mode's memory budget and max duration: the RFC default with `[sleep.limits.<mode>]`
    /// applied.
    pub fn limits(&self, mode: Mode) -> ModeLimits {
        self.limits
            .get(&mode)
            .copied()
            .unwrap_or_else(|| mode.default_limits())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSettings {
    #[serde(default)]
    modes: Vec<Mode>,
    #[serde(rename = "idle_after_s")]
    idle_after_seconds: Option<u64>,
    quiet_hours: Option<RawQuietHours>,
    #[serde(rename = "thermal_limit_c")]
    thermal_limit_celsius: Option<u16>,
    max_step_ms: Option<u32>,
    #[serde(default)]
    budget: RawBudget,
    #[serde(default)]
    limits: BTreeMap<Mode, RawLimits>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawQuietHours {
    One(String),
    Many(Vec<String>),
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBudget {
    #[serde(rename = "vram_mb")]
    device_mb: Option<u64>,
    ram_mb: Option<u64>,
    cpu_pct: Option<u8>,
    steps_per_night: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLimits {
    ram_mb: Option<u64>,
    #[serde(rename = "vram_mb")]
    device_mb: Option<u64>,
    cpu_pct: Option<u8>,
    #[serde(rename = "max_duration_s")]
    max_duration_seconds: Option<u64>,
}

fn positive(key: &str, v: Option<u64>) -> std::result::Result<Option<u64>, String> {
    match v {
        Some(0) => Err(format!("{key} must be greater than 0")),
        v => Ok(v),
    }
}

fn percent(key: &str, v: Option<u8>) -> std::result::Result<Option<u8>, String> {
    match v {
        Some(p) if p == 0 || p > 100 => Err(format!("{key} must be 1 to 100, got {p}")),
        v => Ok(v),
    }
}

impl RawLimits {
    fn apply(self, mode: Mode) -> std::result::Result<ModeLimits, String> {
        if mode == Mode::Off {
            return Err("sleep.limits.off: `off` runs nothing and takes no limits".into());
        }
        let key = |field: &str| format!("sleep.limits.{mode}.{field}");
        let mut limits = mode.default_limits();
        if let Some(mb) = positive(&key("ram_mb"), self.ram_mb)? {
            limits.ram_mb = Some(mb);
        }
        if let Some(mb) = positive(&key("vram_mb"), self.device_mb)? {
            limits.device_mb = Some(mb);
        }
        if let Some(pct) = percent(&key("cpu_pct"), self.cpu_pct)? {
            limits.cpu_pct = Some(pct);
        }
        if let Some(s) = positive(&key("max_duration_s"), self.max_duration_seconds)? {
            limits.max_duration = MaxDuration::Seconds(s);
        }
        Ok(limits)
    }
}

impl TryFrom<RawSettings> for SleepSettings {
    type Error = String;

    fn try_from(raw: RawSettings) -> std::result::Result<Self, String> {
        let windows = match raw.quiet_hours {
            None => Vec::new(),
            Some(RawQuietHours::One(s)) => vec![QuietWindow::parse(&s)?],
            Some(RawQuietHours::Many(v)) => v
                .iter()
                .map(|s| QuietWindow::parse(s))
                .collect::<std::result::Result<_, _>>()?,
        };
        let max_step_ms = raw.max_step_ms.unwrap_or(DEFAULT_MAX_STEP_MS);
        if max_step_ms == 0 {
            return Err("sleep.max_step_ms must be greater than 0".into());
        }
        if let Some(c) = raw.thermal_limit_celsius
            && !(1..=125).contains(&c)
        {
            return Err(format!(
                "sleep.thermal_limit_c must be 1 to 125 °C, got {c}"
            ));
        }
        let budget = SleepBudget {
            device_mb: positive("sleep.budget.vram_mb", raw.budget.device_mb)?,
            ram_mb: positive("sleep.budget.ram_mb", raw.budget.ram_mb)?,
            cpu_pct: percent("sleep.budget.cpu_pct", raw.budget.cpu_pct)?,
            steps_per_night: positive("sleep.budget.steps_per_night", raw.budget.steps_per_night)?,
        };
        let limits = raw
            .limits
            .into_iter()
            .map(|(mode, l)| Ok((mode, l.apply(mode)?)))
            .collect::<std::result::Result<_, String>>()?;
        Ok(Self {
            modes: ModeStack::build(&raw.modes)?,
            idle_after_seconds: positive("sleep.idle_after_s", raw.idle_after_seconds)?,
            quiet_hours: QuietHours { windows },
            thermal_limit_celsius: raw.thermal_limit_celsius,
            max_step_ms,
            budget,
            limits,
        })
    }
}

impl<'de> Deserialize<'de> for SleepSettings {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = RawSettings::deserialize(deserializer)?;
        SleepSettings::try_from(raw).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RFC_EXAMPLE: &str = r#"
[server]
port = 0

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
"#;

    fn sleep(section: &str) -> Result<SleepSettings> {
        SleepSettings::from_serve_toml(&format!("[sleep]\n{section}"))
    }

    fn assert_invalid(section: &str) {
        match sleep(section) {
            Err(Error::InvalidInput(msg)) => assert!(!msg.is_empty(), "{section}"),
            other => panic!("{section}: expected InvalidInput, got {other:?}"),
        }
    }

    fn hm(h: u16, m: u16) -> u16 {
        h * 60 + m
    }

    #[test]
    fn parses_the_rfc_example() {
        let cfg = SleepSettings::from_serve_toml(RFC_EXAMPLE).unwrap();
        assert!(!cfg.is_off());
        assert_eq!(cfg.modes().modes(), &[Mode::Tune, Mode::Light]);
        assert_eq!(cfg.idle_after_seconds(), Some(300));
        assert_eq!(cfg.quiet_hours().windows().len(), 1);
        assert_eq!(cfg.quiet_hours().windows()[0].to_string(), "01:00-06:00");
        assert_eq!(cfg.thermal_limit_celsius(), Some(85));
        assert_eq!(cfg.max_step_ms(), 40);
        assert_eq!(
            *cfg.budget(),
            SleepBudget {
                device_mb: Some(2048),
                ram_mb: Some(4096),
                cpu_pct: Some(25),
                steps_per_night: Some(2000),
            }
        );
        assert_eq!(
            cfg.triggers(),
            vec![
                Trigger::Idle,
                Trigger::QuietHours,
                Trigger::Manual,
                Trigger::Thermal
            ]
        );
    }

    #[test]
    fn missing_section_means_off() {
        for doc in ["", "[server]\nport = 0\n"] {
            let cfg = SleepSettings::from_serve_toml(doc).unwrap();
            assert_eq!(cfg, SleepSettings::default());
            assert!(cfg.is_off());
        }
        for section in ["", "modes = []", "modes = [\"off\"]"] {
            assert!(sleep(section).unwrap().is_off(), "{section}");
        }
        let cfg = SleepSettings::default();
        assert_eq!(cfg.max_step_ms(), DEFAULT_MAX_STEP_MS);
        assert_eq!(cfg.idle_after_seconds(), None);
        assert!(cfg.quiet_hours().is_empty());
        assert_eq!(cfg.triggers(), vec![Trigger::Manual]);
        assert_eq!(*cfg.budget(), SleepBudget::default());
        assert_eq!(cfg.limits(Mode::Light), Mode::Light.default_limits());
    }

    #[test]
    fn quiet_hours_window_wraps_midnight() {
        let cfg = sleep("quiet_hours = \"22:30-02:00\"").unwrap();
        let w = cfg.quiet_hours().windows()[0];
        assert!(w.wraps_midnight());
        for inside in [hm(22, 30), hm(23, 59), hm(0, 0), hm(1, 59)] {
            assert!(cfg.quiet_hours().contains(inside), "{inside}");
        }
        for outside in [hm(2, 0), hm(12, 0), hm(22, 29)] {
            assert!(!cfg.quiet_hours().contains(outside), "{outside}");
        }
        assert!(w.contains(hm(24, 10)));
        let day: QuietWindow = "01:00-06:00".parse().unwrap();
        assert!(!day.wraps_midnight());
        assert!(day.contains(hm(1, 0)) && day.contains(hm(5, 59)));
        assert!(!day.contains(hm(6, 0)) && !day.contains(hm(0, 59)));
    }

    #[test]
    fn quiet_hours_takes_a_list_of_windows() {
        let cfg = sleep("quiet_hours = [\"23:00-01:00\", \"13:00-14:00\"]").unwrap();
        let q = cfg.quiet_hours();
        assert_eq!(q.windows().len(), 2);
        assert!(q.contains(hm(0, 30)) && q.contains(hm(13, 30)));
        assert!(!q.contains(hm(12, 0)) && !q.contains(hm(1, 0)));
    }

    #[test]
    fn unknown_mode_is_invalid_input() {
        assert_invalid("modes = [\"nap\"]");
        assert_invalid("modes = [\"light\", \"Tune\"]");
        assert_invalid("[sleep.limits.nap]\nram_mb = 1");
        assert!(matches!("nap".parse::<Mode>(), Err(Error::InvalidInput(_))));
        for mode in Mode::ALL {
            assert_eq!(mode.as_str().parse::<Mode>().unwrap(), mode);
        }
    }

    #[test]
    fn stack_orders_by_priority() {
        let cfg = sleep(
            "modes = [\"swarm\", \"light\", \"bench\", \"tune\", \"maintenance\", \"dream\"]",
        )
        .unwrap();
        let order = [
            Mode::Tune,
            Mode::Dream,
            Mode::Bench,
            Mode::Maintenance,
            Mode::Light,
            Mode::Swarm,
        ];
        assert_eq!(cfg.modes().modes(), &order);
        assert_eq!(cfg.modes().runnable(), &order);
        let preempt: Vec<Mode> = cfg.modes().preempt_order().collect();
        assert_eq!(preempt, order.iter().rev().copied().collect::<Vec<_>>());
        let priorities: Vec<u8> = Mode::ALL.iter().map(|m| m.priority()).collect();
        assert_eq!(priorities, vec![0, 10, 20, 30, 40, 50, 60, 70]);
        assert!(Mode::ALL.windows(2).all(|w| w[0] < w[1]));
        let power = ModeStack::new(&[Mode::Light, Mode::Power, Mode::Tune]).unwrap();
        assert_eq!(power.modes(), &[Mode::Power, Mode::Tune, Mode::Light]);
        assert_eq!(power.runnable(), &[Mode::Power]);
    }

    #[test]
    fn invalid_values_are_invalid_input() {
        for section in [
            "modes = [\"off\", \"light\"]",
            "modes = [\"light\", \"light\"]",
            "quiet_hours = \"01:00-01:00\"",
            "quiet_hours = \"24:00-02:00\"",
            "quiet_hours = \"1:00-02:00\"",
            "quiet_hours = \"01:60-02:00\"",
            "quiet_hours = \"nightly\"",
            "quiet_hours = 5",
            "max_step_ms = 0",
            "max_step_ms = -1",
            "idle_after_s = 0",
            "thermal_limit_c = 0",
            "thermal_limit_c = 400",
            "nap_after_s = 300",
            "[sleep.budget]\ncpu_pct = 0",
            "[sleep.budget]\ncpu_pct = 101",
            "[sleep.budget]\nram_mb = 0",
            "[sleep.budget]\ngpus = 2",
            "[sleep.limits.off]\nram_mb = 1",
            "[sleep.limits.light]\nmax_duration_s = 0",
            "[sleep.limits.light]\ncpu_pct = 200",
        ] {
            assert_invalid(section);
        }
        assert!(matches!(
            SleepSettings::from_serve_toml("[sleep"),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            QuietWindow::new(0, 1440),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            ModeStack::new(&[Mode::Off, Mode::Tune]),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn mode_limits_follow_the_rfc_and_take_overrides() {
        let light = Mode::Light.default_limits();
        assert_eq!(
            (light.ram_mb, light.device_mb, light.cpu_pct),
            (Some(2048), Some(1024), Some(25))
        );
        assert_eq!(light.max_duration, MaxDuration::Seconds(600));
        assert_eq!(
            Mode::Swarm.default_limits().max_duration,
            MaxDuration::Seconds(1800)
        );
        assert_eq!(Mode::Bench.default_limits().gpu, GpuAccess::Exclusive);
        assert_eq!(Mode::Tune.default_limits().gpu, GpuAccess::Ticket);
        assert_eq!(
            Mode::Dream.default_limits().max_duration,
            MaxDuration::QuietWindow
        );
        assert_eq!(
            Mode::Power.default_limits().max_duration,
            MaxDuration::UntilCapLifts
        );

        let cfg =
            sleep("modes = [\"light\"]\n[sleep.limits.light]\nram_mb = 512\nmax_duration_s = 120")
                .unwrap();
        let l = cfg.limits(Mode::Light);
        assert_eq!(l.ram_mb, Some(512));
        assert_eq!(l.device_mb, Some(1024));
        assert_eq!(l.max_duration, MaxDuration::Seconds(120));
        assert_eq!(cfg.limits(Mode::Tune), Mode::Tune.default_limits());
    }

    #[test]
    fn embeds_in_the_serve_file_struct() {
        #[derive(Deserialize)]
        struct Serve {
            #[serde(default)]
            sleep: SleepSettings,
        }
        let off: Serve = toml::from_str("").unwrap();
        assert!(off.sleep.is_off());
        let on: Serve = toml::from_str("[sleep]\nmodes = [\"maintenance\"]").unwrap();
        assert_eq!(on.sleep.modes().modes(), &[Mode::Maintenance]);
        assert!(toml::from_str::<Serve>("[sleep]\nmodes = [\"nap\"]").is_err());
        assert_eq!(toml_string(Mode::Maintenance), "\"maintenance\"");
    }

    fn toml_string(mode: Mode) -> String {
        toml::Value::try_from(mode)
            .map(|v| v.to_string())
            .unwrap_or_default()
    }
}
