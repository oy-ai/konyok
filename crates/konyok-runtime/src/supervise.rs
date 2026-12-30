// SPDX-License-Identifier: Apache-2.0

//! Supervised upstreams: models the engine does not run itself but whose residency it owns
//! (addendum E3: the engine takes over llama-swap's job on Apple M-series).
//!
//! A registry entry with an `[model.upstream]` table is one of:
//! * `kind = "process"`: a child process (llama.cpp `llama-server`, audio.cpp, a wrapper script)
//!   started at load with `${PORT}` replaced by a free loopback port, ready when
//!   `GET <check_endpoint>` answers 200, stopped at unload: SIGTERM to its process group, then
//!   SIGKILL after `stop_grace_s`. Its stdout/stderr go to `log` (default: discarded, so no prompt
//!   text lands in a log by accident). A death watch (`Guard`, a `/bin/sh` on an inherited pipe)
//!   stops the group the same way when the engine dies without stopping it (SIGKILL, a crash,
//!   launchd's exit timeout): children never outlive the engine with PPID 1.
//! * `kind = "peer"`: a llama.cpp router-mode server someone else runs (Llama.app `llama serve`):
//!   load = `POST /models/load`, ready when `GET /v1/models` lists the model `loaded`, unload =
//!   `POST /models/unload`. The peer process itself is never started or stopped.
//!
//! Either way the registry treats it like any model: the memory estimate (`mem_estimate_mib`,
//! required) is reserved in the pool BEFORE the start, exclusivity and pins apply, the TTL reaper
//! unloads it, a lease keeps it up while a request is forwarded. The loaded model is an
//! [`UpstreamModel`] (`Model::as_upstream`); dropping its last handle stops the child.
//!
//! [`http`] is the minimal loopback HTTP/1.1 client both use (and the server's forwarder): no new
//! dependency, `Connection: close`, `Content-Length` / chunked / read-to-EOF bodies.
//! [`http_abortable`] is the same request with an [`HttpAbort`] handle: another thread (the async
//! side dropping its future: a mesh `cancel`, a deadline, a client gone) shuts the connection
//! down, so the upstream sees its client go away and stops generating.

use konyok_core::{Bytes, Clock, Error, MemoryUsage, Result};
use konyok_graph::{Model, ModelInfo, Upstream};
use konyok_loader::arch::ModelFamily;
use konyok_ops::NumericsProfile;
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// What serves an upstream entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UpstreamSpec {
    Process(ProcessSpec),
    Peer(PeerSpec),
}

/// A child process the engine starts and stops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcessSpec {
    /// Command line, split on whitespace (llama-swap `cmd`); `${PORT}` is replaced by the port.
    /// No shell and no quoting: an argument with spaces needs a wrapper script.
    pub cmd: String,
    /// Fixed port; absent = a free loopback port picked at every start.
    #[serde(default)]
    pub port: Option<u16>,
    /// Readiness probe path (200 = ready).
    #[serde(default = "default_check")]
    pub check_endpoint: String,
    /// How long a start may take before it fails (llama-swap `healthCheckTimeout`).
    #[serde(default = "default_ready_timeout_s")]
    pub ready_timeout_s: u64,
    /// SIGTERM → SIGKILL grace at unload.
    #[serde(default = "default_stop_grace_s")]
    pub stop_grace_s: u64,
    /// Extra environment (`${PORT}` is replaced here too).
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// File the child's stdout and stderr are appended to; absent = discarded.
    #[serde(default)]
    pub log: Option<PathBuf>,
    /// Model name forwarded requests carry (absent = the caller's).
    #[serde(default)]
    pub served_name: Option<String>,
}

/// A model inside a router-mode server the engine does not own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSpec {
    /// `http://127.0.0.1:<port>` (loopback only).
    pub url: String,
    /// The model id inside the peer.
    pub model: String,
    #[serde(default = "default_ready_timeout_s")]
    pub ready_timeout_s: u64,
    /// How long an unload waits for the peer to report the model gone before the registry frees
    /// its reservation anyway (with a warning).
    #[serde(default = "default_unload_timeout_s")]
    pub unload_timeout_s: u64,
    /// How long the peer's answer that the model is loaded holds before it is asked again.
    #[serde(default = "default_recheck_seconds")]
    pub recheck_seconds: f64,
}

fn default_unload_timeout_s() -> u64 {
    120
}
fn default_recheck_seconds() -> f64 {
    1.0
}

fn default_check() -> String {
    "/health".into()
}
fn default_ready_timeout_s() -> u64 {
    900
}
fn default_stop_grace_s() -> u64 {
    10
}

impl UpstreamSpec {
    /// Static checks (config validation).
    pub fn validate(&self, id: &str) -> Result<()> {
        let bad = |m: String| Err(Error::InvalidInput(format!("model {id:?}: upstream: {m}")));
        match self {
            UpstreamSpec::Process(p) => {
                if p.cmd.split_whitespace().next().is_none() {
                    return bad("empty cmd".into());
                }
                if !only_port_vars(&p.cmd) {
                    return bad(
                        "cmd has quotes or shell syntax (no shell runs it; use a wrapper script)"
                            .into(),
                    );
                }
                if !p.check_endpoint.starts_with('/') {
                    return bad("check_endpoint must start with '/'".into());
                }
                let names_port =
                    p.cmd.contains("${PORT}") || p.env.values().any(|v| v.contains("${PORT}"));
                if !names_port && p.port.is_none() {
                    return bad("neither cmd nor env has ${PORT}, and no fixed port".into());
                }
                Ok(())
            }
            UpstreamSpec::Peer(p) => {
                parse_base(&p.url)?;
                if p.model.is_empty() {
                    return bad("empty peer model".into());
                }
                Ok(())
            }
        }
    }

    /// `process` | `peer`.
    pub fn kind(&self) -> &'static str {
        match self {
            UpstreamSpec::Process(_) => "process",
            UpstreamSpec::Peer(_) => "peer",
        }
    }
}

/// `$` only as part of `${PORT}`, and no quotes.
fn only_port_vars(cmd: &str) -> bool {
    !cmd.contains(['"', '\'', '`']) && !cmd.replace("${PORT}", "").contains('$')
}

/// Start the upstream (blocking until ready or failed). `bytes` is what the registry reserved.
///
/// A peer is asked again and again on `clock`. A child process lives in real time, whatever clock
/// the engine runs on.
pub fn start(
    id: &str,
    spec: &UpstreamSpec,
    bytes: Bytes,
    clock: &Arc<dyn Clock>,
) -> Result<UpstreamModel> {
    match spec {
        UpstreamSpec::Process(p) => start_process(id, p, bytes),
        UpstreamSpec::Peer(p) => start_peer(id, p, bytes, clock),
    }
}

/// The ports servers are started on. They lie below the ranges from which macOS, Windows and Linux
/// serve `bind` to port 0 and outgoing connections, so no other program gets one by chance between
/// the choice and the server's own `bind`.
const PORTS: std::ops::Range<u16> = 20_000..32_000;

/// Ports tried for one start when other programs keep taking them.
const PORT_TRIES: usize = 3;

/// Whether a server answers on `port`. This asks by a connection and not by taking the port for a
/// moment: a child process that another thread starts just then would hold a copy of our socket
/// until its `exec`, and the port would be in use when the new server wants it.
fn is_served(port: u16) -> bool {
    TcpStream::connect(("127.0.0.1", port)).is_ok()
}

fn is_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// A free port of 127.0.0.1, from 20000 to 31999. This process gives none out twice until all had their turn, and two
/// engines begin at different ones.
pub fn free_port() -> Result<u16> {
    static GIVEN: AtomicUsize = AtomicUsize::new(0);
    let first = std::process::id() as usize * 97;
    PORTS
        .map(|_| first.wrapping_add(GIVEN.fetch_add(1, Ordering::Relaxed)) % PORTS.len())
        .map(|offset| PORTS.start + offset as u16)
        .find(|&port| !is_served(port))
        .ok_or_else(|| Error::Internal(format!("no free port in {PORTS:?}")))
}

/// `start` on a port of `pick`. When it fails and somebody else holds the port by then, that was
/// the cause: once more on the next one, [`PORT_TRIES`] times in all.
fn on_free_port<T>(
    mut pick: impl FnMut() -> Result<u16>,
    mut start: impl FnMut(u16) -> Result<T>,
) -> Result<T> {
    for _ in 1..PORT_TRIES {
        let port = pick()?;
        match start(port) {
            Err(e) if !is_free(port) => tracing::warn!(port, %e, "the port was taken, next one"),
            done => return done,
        }
    }
    start(pick()?)
}

fn start_process(id: &str, p: &ProcessSpec, bytes: Bytes) -> Result<UpstreamModel> {
    match p.port {
        Some(port) => start_on(id, p, bytes, port),
        None => on_free_port(free_port, |port| start_on(id, p, bytes, port)),
    }
}

/// Spawn the server and wait until it is ready; on a timeout the child is stopped again. It leads
/// its own process group, so a wrapper's children are stopped with it. The guard starts first: a
/// parent killed between the two starts leaves no child unwatched for longer than the spawn.
fn start_on(id: &str, p: &ProcessSpec, bytes: Bytes, port: u16) -> Result<UpstreamModel> {
    let argv: Vec<String> = p
        .cmd
        .split_whitespace()
        .map(|a| a.replace("${PORT}", &port.to_string()))
        .collect();
    let (prog, args) = argv
        .split_first()
        .ok_or_else(|| Error::InvalidInput(format!("model {id:?}: empty cmd")))?;
    let (out, err) = match &p.log {
        Some(path) => {
            let f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|e| Error::Internal(format!("model {id:?}: log {path:?}: {e}")))?;
            let f2 = f
                .try_clone()
                .map_err(|e| Error::Internal(format!("model {id:?}: log: {e}")))?;
            (Stdio::from(f), Stdio::from(f2))
        }
        None => (Stdio::null(), Stdio::null()),
    };
    let mut cmd = Command::new(prog);
    let env = p
        .env
        .iter()
        .map(|(k, v)| (k.clone(), v.replace("${PORT}", &port.to_string())));
    cmd.args(args)
        .envs(env)
        .stdin(Stdio::null())
        .stdout(out)
        .stderr(err);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let guard = Guard::start(id, p.stop_grace_s);
    let child = cmd
        .spawn()
        .map_err(|e| Error::Backend(format!("model {id:?}: start {prog:?}: {e}")))?;
    if let Some(g) = &guard {
        g.watch(child.id());
    }
    let base = format!("http://127.0.0.1:{port}");
    let up = UpstreamModel {
        info: info(id, "process"),
        bytes,
        base_url: base.clone(),
        served_name: p.served_name.clone(),
        owner: Owner::Child(ChildProc {
            child: Mutex::new(child),
            grace: Duration::from_secs(p.stop_grace_s),
            guard: Mutex::new(guard),
        }),
    };
    let deadline = Instant::now() + Duration::from_secs(p.ready_timeout_s);
    let mut pause = Duration::from_millis(20);
    loop {
        if let Owner::Child(c) = &up.owner
            && let Some(code) = c.exited()
        {
            return Err(Error::Backend(format!(
                "model {id:?}: the upstream exited during start ({code})"
            )));
        }
        if let Ok((200, _, _)) = http(
            &base,
            "GET",
            &p.check_endpoint,
            None,
            Duration::from_secs(2),
        ) {
            tracing::info!(model = %id, %base, "upstream ready");
            return Ok(up);
        }
        if Instant::now() >= deadline {
            return Err(Error::Timeout(format!(
                "model {id:?}: upstream not ready after {} s",
                p.ready_timeout_s
            )));
        }
        konyok_core::clock::pause(pause);
        pause = (pause * 2).min(Duration::from_millis(500));
    }
}

/// Have the peer load the model and wait until it is up. A model that is up already (an engine
/// restart, or someone else loaded it) is adopted without a load request; a router answers 400
/// "already loaded" for one. After a timeout the peer may still be loading: the model is taken back
/// out before the registry releases the reservation, or it would hold memory the engine no longer
/// counts.
fn start_peer(
    id: &str,
    p: &PeerSpec,
    bytes: Bytes,
    clock: &Arc<dyn Clock>,
) -> Result<UpstreamModel> {
    let base = parse_base(&p.url)?.0;
    let peer = PeerOwner {
        model: p.model.clone(),
        unload_timeout: Duration::from_secs(p.unload_timeout_s),
        recheck: Duration::from_secs_f64(p.recheck_seconds),
        clock: clock.clone(),
        seen: Mutex::new(None),
    };
    if peer_state(&base, &p.model).as_deref() != Some("loaded") {
        let body = serde_json::json!({ "model": p.model }).to_string();
        let (code, reply, _) = http(
            &base,
            "POST",
            "/models/load",
            Some((body.as_bytes(), "application/json")),
            Duration::from_secs(30),
        )?;
        if code != 200 && !String::from_utf8_lossy(&reply).contains("already") {
            peer.unload(&base, id);
            return Err(Error::Backend(format!(
                "model {id:?}: peer load answered {code}"
            )));
        }
        let deadline = clock.now() + Duration::from_secs(p.ready_timeout_s);
        loop {
            match peer_state(&base, &p.model) {
                Some(s) if s == "loaded" => break,
                Some(s) if s == "failed" => {
                    peer.unload(&base, id);
                    return Err(Error::Backend(format!("model {id:?}: peer load failed")));
                }
                _ => {}
            }
            if clock.now() >= deadline {
                peer.unload(&base, id);
                return Err(Error::Timeout(format!(
                    "model {id:?}: peer not loaded after {} s",
                    p.ready_timeout_s
                )));
            }
            clock.sleep(PEER_LOOK);
        }
    }
    tracing::info!(model = %id, %base, "peer model loaded");
    if let Ok(mut s) = peer.seen.lock() {
        *s = Some((clock.now(), true));
    }
    Ok(UpstreamModel {
        info: info(id, "peer"),
        bytes,
        base_url: base,
        served_name: Some(p.model.clone()),
        owner: Owner::Peer(peer),
    })
}

/// Is `spec`'s model loaded in its peer right now (`loaded` in the peer's `/v1/models`)? The
/// registry adopts such a model (reserves its memory) instead of believing it is not resident.
pub fn peer_reports_loaded(spec: &PeerSpec) -> bool {
    parse_base(&spec.url)
        .ok()
        .and_then(|(base, _)| peer_state(&base, &spec.model))
        .is_some_and(|s| s == "loaded")
}

/// Between two looks at a peer that loads or unloads a model; it sends no event.
const PEER_LOOK: Duration = Duration::from_millis(100);

/// The engine's hold on a model inside a router peer.
struct PeerOwner {
    model: String,
    unload_timeout: Duration,
    /// Last liveness answer and when it was read.
    seen: Mutex<Option<(Duration, bool)>>,
    /// How long that answer holds.
    recheck: Duration,
    clock: Arc<dyn Clock>,
}

impl PeerOwner {
    /// Still in the peer's memory? The peer unloads models by itself (`--sleep-idle-seconds`,
    /// `--models-max 1` when another of its models loads, a quit): then the engine must drop its
    /// reservation and stop calling it resident. `loading` counts as alive (the memory is being
    /// taken); an unreachable peer does not.
    fn alive(&self, base: &str) -> bool {
        if let Ok(s) = self.seen.lock()
            && let Some((at, v)) = *s
            && self.clock.now().saturating_sub(at) < self.recheck
        {
            return v;
        }
        let v = peer_state_with(base, &self.model, Duration::from_secs(1))
            .is_some_and(|s| s == "loaded" || s == "loading");
        if let Ok(mut s) = self.seen.lock() {
            *s = Some((self.clock.now(), v));
        }
        v
    }

    /// Ask the peer to unload the model and wait until it no longer reports it loaded, loading or
    /// unloading (bounded by `unload_timeout`; an unreachable peer ends the wait).
    fn unload(&self, base: &str, id: &str) {
        let body = serde_json::json!({ "model": self.model }).to_string();
        if let Err(e) = http(
            base,
            "POST",
            "/models/unload",
            Some((body.as_bytes(), "application/json")),
            Duration::from_secs(30),
        ) {
            tracing::warn!(model = %id, upstream = %base, %e, "peer unload");
        }
        let deadline = self.clock.now() + self.unload_timeout;
        loop {
            match peer_state(base, &self.model) {
                Some(s) if matches!(s.as_str(), "loaded" | "loading" | "unloading") => {}
                _ => return,
            }
            if self.clock.now() >= deadline {
                tracing::warn!(
                    model = %id,
                    upstream = %base,
                    "peer still reports the model after {} s; releasing its reservation anyway",
                    self.unload_timeout.as_secs()
                );
                return;
            }
            self.clock.sleep(PEER_LOOK);
        }
    }
}

/// `status.value` (or `status`) of `model` in the peer's `/v1/models`.
fn peer_state(base: &str, model: &str) -> Option<String> {
    peer_state_with(base, model, Duration::from_secs(5))
}

fn peer_state_with(base: &str, model: &str, timeout: Duration) -> Option<String> {
    let (code, body, _) = http(base, "GET", "/v1/models", None, timeout).ok()?;
    if code != 200 {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(&body).ok()?;
    let m = v
        .get("data")?
        .as_array()?
        .iter()
        .find(|m| m.get("id").and_then(|x| x.as_str()) == Some(model))?;
    let st = m.get("status")?;
    st.get("value")
        .and_then(|x| x.as_str())
        .or_else(|| st.as_str())
        .map(str::to_string)
}

fn info(id: &str, kind: &str) -> ModelInfo {
    ModelInfo {
        arch: format!("upstream:{kind}:{id}"),
        family: ModelFamily::CausalLm,
        n_layers: 0,
        vocab_size: None,
        n_ctx_train: None,
        weights_sha256: None,
        numerics: NumericsProfile::F32,
    }
}

/// A started child.
struct ChildProc {
    child: Mutex<Child>,
    grace: Duration,
    /// Stops the child's group if this process dies without stopping it (SIGKILL, a crash, a
    /// shutdown that outlives launchd's exit timeout).
    guard: Mutex<Option<Guard>>,
}

/// The death watch of one child: a `/bin/sh` in a process group of its own (launchd's job
/// teardown and terminal signals do not reach it; it ignores TERM / INT / HUP) whose stdin is a
/// pipe only this process holds the write end of (close-on-exec: no other child inherits it). It
/// reads the child's process group id, then blocks on the pipe. A normal stop writes `done` and
/// the guard exits; end of file instead means this process is gone, whatever killed it (macOS
/// has no `PR_SET_PDEATHSIG`), and the guard sends the group SIGTERM, waits up to the child's
/// `stop_grace_s`, then SIGKILL.
struct Guard {
    proc: Child,
    pipe: Option<std::io::PipeWriter>,
}

/// The guard's script: `$1` = grace in tenths of a second.
#[cfg_attr(not(unix), allow(dead_code))]
const GUARD_SH: &str = r#"trap '' TERM INT HUP PIPE
IFS= read -r g || exit 0
case $g in ''|*[!0-9]*) exit 0 ;; esac
IFS= read -r l
[ "$l" = done ] && exit 0
kill -s TERM -- "-$g" 2>/dev/null || exit 0
i=0
while [ "$i" -lt "$1" ] && kill -0 -- "-$g" 2>/dev/null; do sleep 0.1; i=$((i + 1)); done
kill -s KILL -- "-$g" 2>/dev/null
exit 0
"#;

impl Guard {
    #[cfg(unix)]
    fn start(id: &str, grace_s: u64) -> Option<Guard> {
        use std::os::unix::process::CommandExt;
        let r = (|| -> std::io::Result<Guard> {
            let (rd, wr) = std::io::pipe()?;
            let mut c = Command::new("/bin/sh");
            c.arg("-c")
                .arg(GUARD_SH)
                .arg("konyok-child-guard")
                .arg((grace_s.max(1) * 10).to_string())
                .stdin(Stdio::from(rd))
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .process_group(0);
            Ok(Guard {
                proc: c.spawn()?,
                pipe: Some(wr),
            })
        })();
        match r {
            Ok(g) => Some(g),
            Err(e) => {
                tracing::warn!(model = %id, %e, "no death watch for the upstream child");
                None
            }
        }
    }

    #[cfg(not(unix))]
    fn start(_: &str, _: u64) -> Option<Guard> {
        None
    }

    /// Hand the guard the child's process group (the child leads it).
    fn watch(&self, pgid: u32) {
        use std::io::Write;
        if let Some(mut w) = self.pipe.as_ref() {
            let _ = writeln!(w, "{pgid}");
        }
    }

    /// The child is stopped: release the guard without a signal and reap it.
    fn release(mut self) {
        use std::io::Write;
        if let Some(mut w) = self.pipe.take() {
            let _ = w.write_all(b"done\n");
        }
        let _ = self.proc.wait();
    }
}

impl ChildProc {
    /// `Some(exit status)` once the child has exited.
    fn exited(&self) -> Option<String> {
        let mut c = self.child.lock().ok()?;
        match c.try_wait() {
            Ok(Some(st)) => Some(st.to_string()),
            Ok(None) => None,
            Err(e) => Some(format!("wait failed: {e}")),
        }
    }

    fn pid(&self) -> Option<u32> {
        self.child.lock().ok().map(|c| c.id())
    }

    /// SIGTERM the group, wait `grace`, SIGKILL the group, reap.
    /// The last signal also reaches what is left of the group (a wrapper's own children).
    fn stop(&self) {
        let Some(pid) = self.pid() else { return };
        if self.exited().is_none() {
            signal_group(pid, Sig::Term);
            let until = Instant::now() + self.grace;
            while Instant::now() < until && self.exited().is_none() {
                konyok_core::clock::pause(Duration::from_millis(50));
            }
        }
        signal_group(pid, Sig::Kill);
        if let Ok(mut c) = self.child.lock() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(g) = self.guard.lock().ok().and_then(|mut g| g.take()) {
            g.release();
        }
    }
}

enum Sig {
    Term,
    Kill,
}

/// Signal the process group `pgid`, which the child leads (it was spawned with `process_group(0)`).
/// ESRCH (the group is gone) is ignored.
#[cfg(unix)]
fn signal_group(pgid: u32, sig: Sig) {
    let Ok(pgid) = libc::pid_t::try_from(pgid) else {
        return;
    };
    if pgid <= 1 {
        return;
    }
    let sig = match sig {
        Sig::Term => rustix::process::Signal::TERM,
        Sig::Kill => rustix::process::Signal::KILL,
    };
    if let Some(group) = rustix::process::Pid::from_raw(pgid) {
        let _ = rustix::process::kill_process_group(group, sig);
    }
}

#[cfg(not(unix))]
fn signal_group(_: u32, _: Sig) {}

enum Owner {
    Child(ChildProc),
    Peer(PeerOwner),
}

thread_local! {
    /// Set while [`leaving_peers`] runs on this thread: a peer model dropped here is released,
    /// not unloaded inside the peer.
    static LEAVING_PEERS: Cell<bool> = const { Cell::new(false) };
}

/// Run `f` (the registry's shutdown) so that peer models it drops on this thread stay loaded in
/// their peer: the engine only lets go of them. Child processes are stopped as usual.
pub fn leaving_peers<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            LEAVING_PEERS.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(LEAVING_PEERS.with(|c| c.replace(true)));
    f()
}

/// A loaded upstream as a registry model. Dropping it stops the child / unloads the peer model.
pub struct UpstreamModel {
    info: ModelInfo,
    bytes: Bytes,
    base_url: String,
    served_name: Option<String>,
    owner: Owner,
}

impl fmt::Debug for UpstreamModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match &self.owner {
            Owner::Child(c) => format!("process pid {:?}", c.pid()),
            Owner::Peer(p) => format!("peer {}", p.model),
        };
        write!(
            f,
            "UpstreamModel({} at {}, {kind})",
            self.info.arch, self.base_url
        )
    }
}

impl UpstreamModel {
    /// Process id of a child upstream.
    pub fn pid(&self) -> Option<u32> {
        match &self.owner {
            Owner::Child(c) => c.pid(),
            Owner::Peer(_) => None,
        }
    }
}

impl Model for UpstreamModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn memory(&self) -> MemoryUsage {
        MemoryUsage {
            weights: self.bytes,
            ..MemoryUsage::default()
        }
    }

    fn as_upstream(&self) -> Option<&dyn Upstream> {
        Some(self)
    }
}

impl Upstream for UpstreamModel {
    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn upstream_model(&self) -> Option<&str> {
        self.served_name.as_deref()
    }

    fn alive(&self) -> bool {
        match &self.owner {
            Owner::Child(c) => c.exited().is_none(),
            Owner::Peer(p) => p.alive(&self.base_url),
        }
    }
}

/// A child is stopped. A peer model is unloaded, which blocks until the peer reports it gone: the
/// registry releases the reservation only after this drop, so an exclusive successor never starts
/// while the model is still in memory. At engine shutdown the peer keeps its model: a front-door
/// restart or a rollback must not take it away from its users, and the next engine start adopts it.
impl Drop for UpstreamModel {
    fn drop(&mut self) {
        match &self.owner {
            Owner::Child(c) => {
                c.stop();
                tracing::info!(upstream = %self.base_url, "upstream stopped");
            }
            Owner::Peer(p) if LEAVING_PEERS.with(Cell::get) => tracing::info!(
                model = %p.model,
                upstream = %self.base_url,
                "engine shutdown: peer model left loaded"
            ),
            Owner::Peer(p) => p.unload(&self.base_url, &self.info.arch),
        }
    }
}

/// `(base url without a trailing slash, socket address)`; loopback `http://` only.
pub fn parse_base(url: &str) -> Result<(String, SocketAddr)> {
    let bad = || {
        Error::InvalidInput(format!(
            "upstream url {url:?}: want http://<loopback>:<port>"
        ))
    };
    let rest = url.strip_prefix("http://").ok_or_else(bad)?;
    let hostport = rest.trim_end_matches('/');
    if hostport.contains('/') {
        return Err(bad());
    }
    let addr = hostport
        .to_socket_addrs()
        .map_err(|_| bad())?
        .next()
        .ok_or_else(bad)?;
    if !addr.ip().is_loopback() {
        return Err(bad());
    }
    Ok((format!("http://{hostport}"), addr))
}

/// Largest reply body [`http`] reads.
pub const MAX_BODY: usize = 256 << 20;

/// Aborts an [`http_abortable`] request from another thread. [`HttpAbort::abort`] shuts the
/// connection down (both directions): the blocked read returns at once and the upstream sees its
/// client go away (llama.cpp stops the generation). An abort before the connect stops the request
/// before anything is sent. Clones share one state.
#[derive(Debug, Clone, Default)]
pub struct HttpAbort {
    inner: Arc<Mutex<AbortState>>,
}

#[derive(Debug, Default)]
struct AbortState {
    aborted: bool,
    stream: Option<TcpStream>,
}

impl HttpAbort {
    pub fn new() -> HttpAbort {
        HttpAbort::default()
    }

    fn state(&self) -> std::sync::MutexGuard<'_, AbortState> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Stop the request (idempotent).
    pub fn abort(&self) {
        let mut st = self.state();
        st.aborted = true;
        if let Some(s) = st.stream.take() {
            let _ = s.shutdown(Shutdown::Both);
        }
    }

    pub fn is_aborted(&self) -> bool {
        self.state().aborted
    }

    /// Register the connection; `false` when the request was aborted already.
    fn attach(&self, s: &TcpStream) -> bool {
        let mut st = self.state();
        if st.aborted {
            return false;
        }
        st.stream = s.try_clone().ok();
        true
    }

    fn detach(&self) {
        self.state().stream = None;
    }
}

/// Aborts the request when dropped (unless [`AbortOnDrop::disarm`]ed): hold it in the future that
/// awaits the blocking request, so dropping the future stops the upstream work too.
#[derive(Debug)]
pub struct AbortOnDrop(Option<HttpAbort>);

impl AbortOnDrop {
    pub fn new(a: HttpAbort) -> AbortOnDrop {
        AbortOnDrop(Some(a))
    }

    /// The request finished: dropping no longer aborts anything.
    pub fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(a) = self.0.take() {
            a.abort();
        }
    }
}

/// One HTTP/1.1 request to a loopback upstream: `(status, body, content-type)`. `timeout` bounds
/// the connect and every read/write.
pub fn http(
    base: &str,
    method: &str,
    path: &str,
    body: Option<(&[u8], &str)>,
    timeout: Duration,
) -> Result<(u16, Vec<u8>, String)> {
    http_abortable(base, method, path, body, timeout, None)
}

/// [`http`] that `abort` can stop from another thread (then `Err(Error::Timeout("... cancelled"))`
/// is returned and the connection is closed).
pub fn http_abortable(
    base: &str,
    method: &str,
    path: &str,
    body: Option<(&[u8], &str)>,
    timeout: Duration,
    abort: Option<&HttpAbort>,
) -> Result<(u16, Vec<u8>, String)> {
    let request = Request {
        base,
        method,
        path,
        body,
        timeout,
        abort,
    };
    let mut s = request.connect()?;
    let r = request.exchange(&mut s);
    if let Some(a) = abort {
        a.detach();
        if a.is_aborted() {
            return Err(request.cancelled());
        }
    }
    r
}

/// One request to an upstream and the handle that may stop it.
struct Request<'a> {
    base: &'a str,
    method: &'a str,
    path: &'a str,
    body: Option<(&'a [u8], &'a str)>,
    /// Bounds the connect and every single read and write.
    timeout: Duration,
    abort: Option<&'a HttpAbort>,
}

impl Request<'_> {
    fn cancelled(&self) -> Error {
        Error::Timeout(format!("upstream {}{}: cancelled", self.base, self.path))
    }

    /// The upstream failed or answered something unusable.
    fn failed(&self, what: impl fmt::Display) -> Error {
        Error::Backend(format!("upstream {}{}: {what}", self.base, self.path))
    }

    /// A socket error: the abort when there was one (it shuts the connection down).
    fn socket_error(&self, e: std::io::Error) -> Error {
        if self.abort.is_some_and(HttpAbort::is_aborted) {
            self.cancelled()
        } else {
            self.failed(e)
        }
    }

    /// Connect and register the connection with `abort`; an abort before that sends nothing.
    fn connect(&self) -> Result<TcpStream> {
        if self.abort.is_some_and(HttpAbort::is_aborted) {
            return Err(self.cancelled());
        }
        let (_, address) = parse_base(self.base)?;
        let s =
            TcpStream::connect_timeout(&address, self.timeout).map_err(|e| self.socket_error(e))?;
        if let Some(a) = self.abort
            && !a.attach(&s)
        {
            let _ = s.shutdown(Shutdown::Both);
            return Err(self.cancelled());
        }
        Ok(s)
    }

    /// Set the socket timeouts, then write the request head and body.
    fn send(&self, s: &mut TcpStream) -> std::io::Result<()> {
        s.set_read_timeout(Some(self.timeout))?;
        s.set_write_timeout(Some(self.timeout))?;
        let (method, path) = (self.method, self.path);
        let host = self.base.trim_start_matches("http://");
        let mut head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\nAccept: */*\r\n"
        );
        if let Some((b, ct)) = self.body {
            head.push_str(&format!(
                "Content-Type: {ct}\r\nContent-Length: {}\r\n",
                b.len()
            ));
        } else if method != "GET" {
            head.push_str("Content-Length: 0\r\n");
        }
        head.push_str("\r\n");
        s.write_all(head.as_bytes())?;
        if let Some((b, _)) = self.body {
            s.write_all(b)?;
        }
        Ok(())
    }

    /// Send the request and read the whole reply. Reading stops at Content-Length even when the
    /// server keeps the socket open.
    fn exchange(&self, s: &mut TcpStream) -> Result<(u16, Vec<u8>, String)> {
        self.send(s).map_err(|e| self.socket_error(e))?;
        let mut raw = Vec::new();
        let mut buf = [0u8; 64 << 10];
        let mut need: Option<usize> = None;
        loop {
            let n = s.read(&mut buf).map_err(|e| self.socket_error(e))?;
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
            if raw.len() > MAX_BODY + (64 << 10) {
                return Err(self.failed("reply too large"));
            }
            if need.is_none()
                && let Some(at) = find(&raw, b"\r\n\r\n")
            {
                let h = String::from_utf8_lossy(&raw[..at]).to_ascii_lowercase();
                if !h.contains("transfer-encoding: chunked") {
                    need = header(&h, "content-length")
                        .and_then(|v| v.parse::<usize>().ok())
                        .map(|l| at + 4 + l);
                }
            }
            if need.is_some_and(|n| raw.len() >= n) {
                break;
            }
        }
        let at = find(&raw, b"\r\n\r\n").ok_or_else(|| self.failed("no reply header"))?;
        let h = String::from_utf8_lossy(&raw[..at]).into_owned();
        let lower = h.to_ascii_lowercase();
        let code = status_code(&h).ok_or_else(|| self.failed("bad status line"))?;
        let content_type = header(&lower, "content-type").unwrap_or_default();
        let mut payload = raw[at + 4..].to_vec();
        if lower.contains("transfer-encoding: chunked") {
            payload = dechunk(&payload).ok_or_else(|| self.failed("bad chunked body"))?;
        } else if let Some(l) =
            header(&lower, "content-length").and_then(|v| v.parse::<usize>().ok())
        {
            payload.truncate(l);
        }
        Ok((code, payload, content_type))
    }

    /// Send the request, then stream the reply into the callbacks. Interim 1xx replies are
    /// skipped. `Ok(false)`: a callback stopped it.
    fn stream_exchange(
        &self,
        s: &mut TcpStream,
        on_head: &mut dyn FnMut(&StreamHead) -> bool,
        on_data: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<bool> {
        self.send(s).map_err(|e| self.socket_error(e))?;
        let mut raw = Vec::new();
        let mut buf = [0u8; 64 << 10];
        let (code, lower, rest) = loop {
            let n = s.read(&mut buf).map_err(|e| self.socket_error(e))?;
            if n == 0 {
                return Err(self.failed("closed before the reply header"));
            }
            raw.extend_from_slice(&buf[..n]);
            if let Some(at) = find(&raw, b"\r\n\r\n") {
                let h = String::from_utf8_lossy(&raw[..at]).into_owned();
                let code = status_code(&h).ok_or_else(|| self.failed("bad status line"))?;
                if (100..200).contains(&code) {
                    raw.drain(..at + 4);
                    continue;
                }
                break (code, h.to_ascii_lowercase(), raw[at + 4..].to_vec());
            }
            if raw.len() > 64 << 10 {
                return Err(self.failed("reply header too large"));
            }
        };
        let head = StreamHead {
            code,
            content_type: header(&lower, "content-type").unwrap_or_default(),
        };
        if !on_head(&head) {
            return Ok(false);
        }
        let mut framing = if lower.contains("transfer-encoding: chunked") {
            Framing::Chunked(ChunkState::default())
        } else if let Some(l) =
            header(&lower, "content-length").and_then(|v| v.parse::<usize>().ok())
        {
            Framing::Length(l)
        } else if code == 204 || code == 304 || self.method == "HEAD" {
            Framing::Length(0)
        } else {
            Framing::Eof
        };
        let mut piece = rest;
        loop {
            match &mut framing {
                Framing::Length(left) => {
                    let take = (*left).min(piece.len());
                    if take > 0 && !on_data(&piece[..take]) {
                        return Ok(false);
                    }
                    *left -= take;
                    if *left == 0 {
                        return Ok(true);
                    }
                }
                Framing::Chunked(st) => {
                    match st.feed(&piece, on_data) {
                        Ok(true) => {}
                        Ok(false) => return Ok(false),
                        Err(()) => return Err(self.failed("bad chunked body")),
                    }
                    if st.done {
                        return Ok(true);
                    }
                }
                Framing::Eof => {
                    if !piece.is_empty() && !on_data(&piece) {
                        return Ok(false);
                    }
                }
            }
            let n = s.read(&mut buf).map_err(|e| self.socket_error(e))?;
            if n == 0 {
                return match framing {
                    Framing::Eof => Ok(true),
                    _ => Err(self.failed("reply cut short")),
                };
            }
            piece = buf[..n].to_vec();
        }
    }
}

/// A streamed reply's head: status code and content type (empty when the upstream sent none).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamHead {
    pub code: u16,
    pub content_type: String,
}

/// [`http_abortable`] that hands the reply over as it arrives instead of whole: `on_head` once
/// the status line and headers are in, then `on_data` for every piece of the (de-chunked) body,
/// as soon as the upstream sends it (an SSE stream is relayed event by event). Either callback
/// returning `false` (the consumer went away) closes the connection, so the upstream sees its
/// client go away and stops generating; the call then returns `Err(Error::Timeout("...
/// cancelled"))`. `timeout` bounds the connect, every write and every single read (an idle gap,
/// not the whole reply). An error after `on_head` means the body was cut short.
#[allow(clippy::too_many_arguments)]
pub fn http_stream(
    base: &str,
    method: &str,
    path: &str,
    body: Option<(&[u8], &str)>,
    timeout: Duration,
    abort: Option<&HttpAbort>,
    on_head: &mut dyn FnMut(&StreamHead) -> bool,
    on_data: &mut dyn FnMut(&[u8]) -> bool,
) -> Result<()> {
    let request = Request {
        base,
        method,
        path,
        body,
        timeout,
        abort,
    };
    let mut s = request.connect()?;
    let r = request.stream_exchange(&mut s, on_head, on_data);
    if r.is_err() {
        let _ = s.shutdown(Shutdown::Both);
    }
    if let Some(a) = abort {
        a.detach();
        if r.is_err() && a.is_aborted() {
            return Err(request.cancelled());
        }
    }
    match r {
        Ok(true) => Ok(()),
        Ok(false) => {
            let _ = s.shutdown(Shutdown::Both);
            Err(request.cancelled())
        }
        Err(e) => Err(e),
    }
}

/// How the body of a streamed reply ends.
enum Framing {
    Length(usize),
    Chunked(ChunkState),
    Eof,
}

/// Incremental `Transfer-Encoding: chunked` decoder.
#[derive(Debug, Default)]
struct ChunkState {
    /// Bytes of the current chunk's data still to come (`None`: a size line is next).
    left: Option<usize>,
    /// Unparsed input (a partial size line or the CRLF after a chunk).
    pending: Vec<u8>,
    /// The CRLF after a finished chunk is still to be skipped.
    crlf: bool,
    done: bool,
}

impl ChunkState {
    /// Feed `input`; every data piece goes to `out` (`false` from `out` stops early). `Err` on a
    /// malformed body. `Ok(false)` = `out` asked to stop.
    fn feed(
        &mut self,
        input: &[u8],
        out: &mut dyn FnMut(&[u8]) -> bool,
    ) -> std::result::Result<bool, ()> {
        self.pending.extend_from_slice(input);
        let mut at = 0;
        let buf = std::mem::take(&mut self.pending);
        let ok = loop {
            if self.done {
                break true;
            }
            if self.crlf {
                if buf.len() - at < 2 {
                    break true;
                }
                if &buf[at..at + 2] != b"\r\n" {
                    return Err(());
                }
                at += 2;
                self.crlf = false;
            }
            match self.left {
                Some(n) => {
                    let take = n.min(buf.len() - at);
                    if take == 0 {
                        break true;
                    }
                    if !out(&buf[at..at + take]) {
                        return Ok(false);
                    }
                    at += take;
                    if take == n {
                        self.left = None;
                        self.crlf = true;
                    } else {
                        self.left = Some(n - take);
                    }
                }
                None => {
                    let Some(eol) = find(&buf[at..], b"\r\n") else {
                        if buf.len() - at > 1024 {
                            return Err(());
                        }
                        break true;
                    };
                    let txt = std::str::from_utf8(&buf[at..at + eol]).map_err(|_| ())?;
                    let size =
                        usize::from_str_radix(txt.split(';').next().unwrap_or("").trim(), 16)
                            .map_err(|_| ())?;
                    at += eol + 2;
                    if size == 0 {
                        self.done = true;
                    } else {
                        self.left = Some(size);
                    }
                }
            }
        };
        self.pending = buf[at..].to_vec();
        Ok(ok)
    }
}

fn find(h: &[u8], needle: &[u8]) -> Option<usize> {
    h.windows(needle.len()).position(|w| w == needle)
}

/// The status code of a reply head's first line.
fn status_code(head: &str) -> Option<u16> {
    head.split_whitespace().nth(1)?.parse().ok()
}

/// Value of `name` in a lower-cased header block.
fn header(lower: &str, name: &str) -> Option<String> {
    lower.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k.trim() == name).then(|| v.trim().to_string())
    })
}

fn dechunk(mut b: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let eol = find(b, b"\r\n")?;
        let size_txt = std::str::from_utf8(&b[..eol]).ok()?;
        let size = usize::from_str_radix(size_txt.split(';').next()?.trim(), 16).ok()?;
        b = &b[eol + 2..];
        if size == 0 {
            return Some(out);
        }
        if b.len() < size + 2 {
            return None;
        }
        out.extend_from_slice(&b[..size]);
        b = &b[size + 2..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_testkit::wait;

    #[test]
    fn ports_given_out_differ_and_lie_outside_the_ranges_of_the_system() {
        let given: std::collections::BTreeSet<u16> =
            (0..200).map(|_| free_port().unwrap()).collect();
        assert_eq!(given.len(), 200);
        assert!(given.iter().all(|port| PORTS.contains(port)));
    }

    /// The server side of the next test: serves only when started with the fake's port variable.
    #[test]
    fn fake_server() {
        konyok_testkit::fake_upstream::serve_from_env();
    }

    #[test]
    fn servers_started_at_once_do_not_take_each_others_ports() {
        let program = std::env::current_exe().unwrap();
        let spec: ProcessSpec = toml::from_str(&format!(
            "cmd = \"{} supervise::tests::fake_server --exact\"\nready_timeout_s = 120\n\
             [env]\n{} = \"${{PORT}}\"\n",
            program.display(),
            konyok_testkit::fake_upstream::ENV_PORT,
        ))
        .unwrap();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..12 {
                        let mut tries = 0;
                        let started = on_free_port(free_port, |port| {
                            tries += 1;
                            start_on("m", &spec, Bytes::ZERO, port)
                        });
                        drop(started.unwrap());
                        assert_eq!(tries, 1);
                    }
                });
            }
        });
    }

    #[test]
    fn a_start_on_a_port_someone_took_goes_on_with_the_next() {
        let (held, _) = listen();
        let taken = held.local_addr().unwrap().port();
        let free = free_port().unwrap();
        let mut ports = [taken, free].into_iter();
        let mut tried = Vec::new();
        let started = on_free_port(
            || Ok(ports.next().unwrap()),
            |port| {
                tried.push(port);
                TcpListener::bind(("127.0.0.1", port))
                    .map_err(|e| Error::Backend(format!("exited during start: {e}")))
            },
        );
        assert_eq!(started.unwrap().local_addr().unwrap().port(), free);
        assert_eq!(tried, [taken, free]);
    }

    #[test]
    fn a_start_that_fails_for_another_reason_is_not_repeated() {
        let mut starts = 0;
        let failed: Result<()> = on_free_port(free_port, |_| {
            starts += 1;
            Err(Error::Backend("no such model".into()))
        });
        assert!(failed.is_err());
        assert_eq!(starts, 1);
    }

    #[test]
    fn a_port_that_is_always_taken_ends_in_the_error() {
        let (held, _) = listen();
        let taken = held.local_addr().unwrap().port();
        let mut starts = 0;
        let failed: Result<()> = on_free_port(
            || Ok(taken),
            |_| {
                starts += 1;
                Err(Error::Backend("exited during start".into()))
            },
        );
        assert!(failed.is_err());
        assert_eq!(starts, PORT_TRIES);
    }

    #[test]
    fn specs_parse_and_validate() {
        let p: UpstreamSpec = toml::from_str(
            "kind = \"process\"\ncmd = \"/bin/llama-server --port ${PORT} --model /m.gguf\"\n",
        )
        .unwrap();
        assert_eq!(p.kind(), "process");
        p.validate("x").unwrap();
        let shell: UpstreamSpec =
            toml::from_str("kind = \"process\"\ncmd = \"sh -c 'echo $HOME' ${PORT}\"\n").unwrap();
        assert!(shell.validate("x").is_err());
        let noport: UpstreamSpec =
            toml::from_str("kind = \"process\"\ncmd = \"/bin/x\"\n").unwrap();
        assert!(noport.validate("x").is_err());
        let fixed: UpstreamSpec =
            toml::from_str("kind = \"process\"\ncmd = \"/bin/x\"\nport = 9\n").unwrap();
        fixed.validate("x").unwrap();
        let peer: UpstreamSpec =
            toml::from_str("kind = \"peer\"\nurl = \"http://127.0.0.1:9931\"\nmodel = \"m\"\n")
                .unwrap();
        peer.validate("x").unwrap();
        let far: UpstreamSpec =
            toml::from_str("kind = \"peer\"\nurl = \"http://192.0.2.1:9931\"\nmodel = \"m\"\n")
                .unwrap();
        assert!(far.validate("x").is_err());
        let unknown =
            toml::from_str::<UpstreamSpec>("kind = \"process\"\ncmd = \"x ${PORT}\"\nnope = 1\n");
        assert!(unknown.is_err());
    }

    #[test]
    fn dechunks() {
        assert_eq!(
            dechunk(b"3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n").unwrap(),
            b"abcde"
        );
        assert!(dechunk(b"5\r\nab").is_none());
    }

    #[test]
    fn chunked_decoder_streams_pieces_across_any_split() {
        let wire = b"5;ext=1\r\nhello\r\n1\r\n \r\na\r\n0123456789\r\n0\r\n\r\n";
        for step in [1, 2, 3, 7, wire.len()] {
            let mut st = ChunkState::default();
            let mut out = Vec::new();
            for piece in wire.chunks(step) {
                assert_eq!(
                    st.feed(piece, &mut |d| {
                        out.extend_from_slice(d);
                        true
                    }),
                    Ok(true)
                );
            }
            assert!(st.done, "step {step}");
            assert_eq!(out, b"hello 0123456789", "step {step}");
        }
        let mut st = ChunkState::default();
        assert_eq!(st.feed(b"zz\r\n", &mut |_| true), Err(()));
        let mut st = ChunkState::default();
        assert_eq!(st.feed(b"3\r\nabcXX", &mut |_| true), Err(()));
        let mut st = ChunkState::default();
        assert_eq!(st.feed(b"3\r\nabc\r\n", &mut |_| false), Ok(false));
    }

    /// A listener on a free loopback port and its base url.
    fn listen() -> (TcpListener, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        (listener, base)
    }

    /// The server sends the next event only once the client has the one before.
    #[test]
    fn a_stream_reply_arrives_piece_by_piece() {
        let (l, base) = listen();
        let (arrived, next) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = c.read(&mut buf).unwrap();
            c.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                .unwrap();
            for i in 0..3 {
                let ev = format!("data: {i}\n\n");
                c.write_all(format!("{:x}\r\n{ev}\r\n", ev.len()).as_bytes())
                    .unwrap();
                next.recv().unwrap();
            }
            c.write_all(b"0\r\n\r\n").unwrap();
        });
        let mut seen: Vec<String> = Vec::new();
        let mut head = None;
        http_stream(
            &base,
            "POST",
            "/v1/chat/completions",
            Some((b"{}", "application/json")),
            wait::LIMIT,
            None,
            &mut |h| {
                head = Some(h.clone());
                true
            },
            &mut |d| {
                seen.push(String::from_utf8_lossy(d).into_owned());
                arrived.send(()).unwrap();
                true
            },
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(head.unwrap().content_type, "text/event-stream");
        assert_eq!(seen, ["data: 0\n\n", "data: 1\n\n", "data: 2\n\n"]);
    }

    /// The server reads the request and never answers; it reports when its client goes away. An
    /// aborted handle also stops a request before it connects, and a disarmed guard aborts nothing.
    #[test]
    fn an_abort_closes_the_upstream_connection() {
        let (l, base) = listen();
        let (arrived, request) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            let mut buf = [0u8; 4096];
            let mut got = Vec::new();
            loop {
                let n = c.read(&mut buf).unwrap();
                if n == 0 {
                    return (got, false);
                }
                got.extend_from_slice(&buf[..n]);
                if got.ends_with(b"{}") {
                    break;
                }
            }
            arrived.send(()).unwrap();
            (got, matches!(c.read(&mut buf), Ok(0)))
        });
        let abort = HttpAbort::new();
        let req = {
            let (abort, base) = (abort.clone(), base.clone());
            std::thread::spawn(move || {
                http_abortable(
                    &base,
                    "POST",
                    "/v1/chat/completions",
                    Some((b"{}", "application/json")),
                    wait::LIMIT,
                    Some(&abort),
                )
            })
        };
        request.recv().unwrap();
        drop(AbortOnDrop::new(abort.clone()));
        let r = req.join().unwrap();
        assert!(
            matches!(r, Err(Error::Timeout(ref m)) if m.contains("cancelled")),
            "{r:?}"
        );
        let (got, gone) = server.join().unwrap();
        assert!(got.starts_with(b"POST /v1/chat/completions"));
        assert!(gone, "the upstream saw its client go away");
        let r = http_abortable(
            &base,
            "GET",
            "/",
            None,
            Duration::from_secs(1),
            Some(&abort),
        );
        assert!(matches!(r, Err(Error::Timeout(_))), "{r:?}");
        let fresh = HttpAbort::new();
        AbortOnDrop::new(fresh.clone()).disarm();
        assert!(!fresh.is_aborted());
    }
}
