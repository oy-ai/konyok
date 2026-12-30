// SPDX-License-Identifier: Apache-2.0

//! `/health`, `/status` and the admin routes.
//!
//! * `GET /health`: liveness plus the weights sha256 of every loaded model. Never waits on a
//!   device: a device whose pool reading has waited [`STALL_UNHEALTHY`] or longer (it stopped
//!   completing work, `konyok_backend::probe`) makes it `503 {"status": "device_stalled"}` with the
//!   wait in `device_stall_s`. A model that lost its device or its worker
//!   ([`crate::engine::Engine::degraded`]) makes it `503 {"status": "degraded"}` with the reasons
//!   in `degraded`, until the model is loaded again.
//! * `GET /status`: the registry snapshot (memory policy, pools with budget / cap / used / live
//!   device reading and bytes per owner, per-model state, leases, reserved / estimated / measured
//!   bytes and the model's own memory breakdown) plus each causal LM's scheduler (slots, queue, KV
//!   pages, prompt-cache hits and evictions).
//! * `POST /admin/models/{id}/load`, `POST /admin/models/{id}/unload`: load now (stays loaded per
//!   its TTL) / unload now (409 while it serves requests).
//! * `POST /admin/gpu/lease?secs=S&wait_s=W` (loopback clients only): take the GPU for an external
//!   user (a CI benchmark on this machine) for at most `secs` (<= 120): every model's new requests
//!   queue, the in-flight ones finish (up to `wait_s`, <= 600, else 409); the lease ends at
//!   `DELETE /admin/gpu/lease` or after `secs`. One lease at a time (409 while
//!   one is held).
//!
//! llama-swap's own spelling of the model routes (`/upstream/<id>/health`,
//! `/api/models/unload/<id>`, `/running`) is [`crate::llamaswap`].

use crate::{ApiError, AppState};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use konyok_core::{Error, ErrorKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// `/health` body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Health {
    pub status: String,
    pub engine: String,
    pub version: String,
    /// model id -> sha256 over its weight files (loaded models that report it).
    pub weights_sha256: BTreeMap<String, String>,
    /// Loaded model ids.
    pub loaded: Vec<String>,
    pub uptime_s: f64,
    /// Seconds the longest outstanding device reading has waited (absent: none outstanding).
    #[serde(
        default,
        rename = "device_stall_s",
        skip_serializing_if = "Option::is_none"
    )]
    pub device_stall_seconds: Option<f64>,
    /// model id -> why it cannot serve right now (absent: every model can).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub degraded: BTreeMap<String, String>,
}

/// A device reading outstanding this long means the device stopped completing work: `/health`
/// answers 503 `device_stalled`. Long enough for a legitimate long step (a reading waits for the
/// step's sync).
pub const STALL_UNHEALTHY: std::time::Duration = std::time::Duration::from_secs(10);

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/health", get(health))
        .route("/status", get(status))
        .route("/api/scheduler", get(scheduler))
        .route("/metrics", get(metrics))
        .route("/api/hint", post(hint))
}

/// The routes that load and unload models or take the GPU.
pub fn admin_routes() -> Router<AppState> {
    Router::new()
        .route("/admin/models/{id}/load", post(load))
        .route("/admin/models/{id}/unload", post(unload))
        .route(
            "/admin/gpu/lease",
            post(gpu_lease_take).delete(gpu_lease_release),
        )
}

#[derive(Debug, Default, Deserialize)]
pub struct SchedQuery {
    /// Re-read the page cache of every scheduled model (`mincore`, ~1 s for 500 GB).
    #[serde(default)]
    pub measure: Option<String>,
}

/// `GET /api/scheduler[?measure=1]`: queues, the active model, switches, waits per class, the
/// page-cache state and habits (`docs/scheduler.md`). 404 when the scheduler is off.
pub async fn scheduler(
    State(state): State<AppState>,
    axum::extract::Query(q): axum::extract::Query<SchedQuery>,
) -> Response {
    let measure = q.measure.is_some_and(|v| v != "0" && v != "false");
    let reg = state.registry.clone();
    match tokio::task::spawn_blocking(move || reg.sched_status(measure)).await {
        Ok(Some(v)) => Json(v).into_response(),
        Ok(None) => ApiError(Error::NotFound(
            "the scheduler is off ([scheduler] mode, or fewer than two scheduled models)".into(),
        ))
        .into_response(),
        Err(e) => ApiError(Error::Internal(format!("scheduler status task: {e}"))).into_response(),
    }
}

/// `GET /metrics`: Prometheus text — the memory pressure level and, per loaded model that reports its
/// memory ([`konyok_graph::Model::mem_status`]), the footprint and its peak, Metal allocations, the parts
/// (resident weights, expert cache, KV, scratch, prompt cache, PLE row cache), the context size and the
/// streamed-expert counters (hits, misses, prefetches, bytes read, GPU wait).
pub async fn metrics(State(state): State<AppState>) -> Response {
    let reg = state.registry.clone();
    let reports = tokio::task::spawn_blocking(move || reg.mem_reports())
        .await
        .unwrap_or_default();
    let mut body = render_metrics(konyok_memguard::pressure::level(), &reports);
    body.push_str(&render_prompt_cache(&state.engine.scheduler_status()));
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        body,
    )
        .into_response()
}

/// The `/metrics` body (see [`metrics`]).
pub fn render_metrics(
    level: konyok_memguard::PressureLevel,
    reports: &[(String, serde_json::Value)],
) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let lv = match level {
        konyok_memguard::PressureLevel::Normal => 0,
        konyok_memguard::PressureLevel::Warn => 1,
        konyok_memguard::PressureLevel::Critical => 2,
    };
    let _ = writeln!(
        out,
        "# HELP konyok_memory_pressure OS memory pressure: 0 normal, 1 warn, 2 critical\n# TYPE konyok_memory_pressure gauge\nkonyok_memory_pressure {lv}"
    );
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let mut gauge = |name: &str, help: &str, kind: &str, rows: Vec<(String, f64)>| {
        if rows.is_empty() {
            return;
        }
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
        for (labels, v) in rows {
            let _ = writeln!(out, "{name}{{{labels}}} {v}");
        }
    };
    let num = |v: &serde_json::Value| v.as_f64();
    let per = |path: &[&str]| -> Vec<(String, f64)> {
        reports
            .iter()
            .filter_map(|(id, v)| {
                let mut x = v;
                for p in path {
                    x = x.get(*p)?;
                }
                num(x).map(|n| (format!("model=\"{}\"", esc(id)), n))
            })
            .collect()
    };
    gauge(
        "konyok_footprint_bytes",
        "process physical footprint (task_info phys_footprint)",
        "gauge",
        per(&["footprint"]),
    );
    gauge(
        "konyok_footprint_peak_bytes",
        "lifetime peak of the physical footprint",
        "gauge",
        per(&["footprint_peak"]),
    );
    gauge(
        "konyok_metal_allocated_bytes",
        "Metal currentAllocatedSize",
        "gauge",
        per(&["metal_allocated"]),
    );
    gauge(
        "konyok_mem_budget_bytes",
        "the model's memory budget (0: none)",
        "gauge",
        per(&["parts", "budget"]),
    );
    let mut parts = Vec::new();
    for (id, v) in reports {
        for part in [
            "resident_weights",
            "expert_cache",
            "expert_total",
            "kv",
            "scratch",
            "ple_cache",
            "host_reserve",
        ] {
            if let Some(n) = v.get("parts").and_then(|p| p.get(part)).and_then(num) {
                parts.push((format!("model=\"{}\",part=\"{part}\"", esc(id)), n));
            }
        }
        if let Some(n) = v.get("prompt_cache").and_then(num) {
            parts.push((format!("model=\"{}\",part=\"prompt_cache\"", esc(id)), n));
        }
    }
    gauge(
        "konyok_mem_part_bytes",
        "memory by component",
        "gauge",
        parts,
    );
    gauge(
        "konyok_n_ctx",
        "context size of new sequences (elastic memory may cap it)",
        "gauge",
        per(&["n_ctx"]),
    );
    gauge(
        "konyok_expert_cache_hit_ratio",
        "streamed experts: demanded experts already resident",
        "gauge",
        per(&["experts", "hit_rate"]),
    );
    gauge(
        "konyok_expert_cache_resident",
        "streamed experts resident now",
        "gauge",
        per(&["experts", "resident"]),
    );
    gauge(
        "konyok_expert_ssd_gbps",
        "streamed experts: read rate while reads are in flight (GB/s)",
        "gauge",
        per(&["experts", "ssd_gbps"]),
    );
    for (k, help) in [
        ("hits", "demanded experts already resident"),
        ("misses", "demanded experts the GPU waited for"),
        ("prefetch_hits", "demanded experts a prefetch had read"),
        (
            "prefetch_late",
            "demanded experts a prefetch was still reading",
        ),
        ("prefetch_issued", "experts read ahead"),
        ("prefetch_wasted", "experts read ahead and evicted unused"),
        ("evictions", "experts evicted"),
        ("bytes_read", "bytes read from the SSD"),
        ("syncs", "sync points (routing -> resident experts)"),
    ] {
        gauge(
            &format!("konyok_expert_{k}_total"),
            &format!("streamed experts: {help}"),
            "counter",
            per(&["experts", "stats", k]),
        );
    }
    gauge(
        "konyok_expert_gpu_wait_seconds_total",
        "streamed experts: GPU wait at sync points",
        "counter",
        per(&["experts", "stats", "stall_s"]),
    );
    let mut refused = Vec::new();
    for (id, v) in reports {
        if let Some(m) = v.get("graph_capture_refused").and_then(|m| m.as_object()) {
            for (reason, n) in m {
                if let Some(n) = num(n) {
                    refused.push((
                        format!("model=\"{}\",reason=\"{}\"", esc(id), esc(reason)),
                        n,
                    ));
                }
            }
        }
    }
    gauge(
        "konyok_graph_capture_refused_total",
        "CUDA decode-graph captures refused (and runner errors), by reason (R03-why)",
        "counter",
        refused,
    );
    out
}

/// The prompt-cache part of the `/metrics` body: per model that has a scheduler, the lookups, hits
/// and reused tokens, the snapshots taken, evicted and held, and the refused ones by reason (a
/// model whose cache never works shows lookups or refusals and no hits).
pub fn render_prompt_cache(schedulers: &BTreeMap<String, konyok_cache::SchedulerStatus>) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    if schedulers.is_empty() {
        return out;
    }
    let label = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    type Read = fn(&konyok_cache::PromptCacheStats) -> u64;
    let rows: [(&str, &str, &str, Read); 13] = [
        ("lookups_total", "prompts looked up", "counter", |s| {
            s.lookups
        }),
        (
            "hits_total",
            "prompts that reused a prefix",
            "counter",
            |s| s.hits,
        ),
        (
            "tokens_reused_total",
            "prompt tokens not run again",
            "counter",
            |s| s.tokens_saved,
        ),
        (
            "snapshots_total",
            "states kept for later prompts",
            "counter",
            |s| s.checkpoints_taken,
        ),
        (
            "evictions_total",
            "kept states dropped for room",
            "counter",
            |s| s.evictions,
        ),
        ("entries", "prefixes held now", "gauge", |s| {
            s.entries as u64
        }),
        ("snapshot_bytes", "bytes of the kept states", "gauge", |s| {
            s.checkpoint_bytes.0
        }),
        (
            "disk_hits_total",
            "hits that were read from a file",
            "counter",
            |s| s.disk_hits,
        ),
        ("disk_entries", "snapshot files now", "gauge", |s| {
            s.disk_entries as u64
        }),
        ("disk_bytes", "bytes of the snapshot files", "gauge", |s| {
            s.disk_bytes.0
        }),
        (
            "disk_written_bytes_total",
            "bytes written to snapshot files",
            "counter",
            |s| s.disk_written.0,
        ),
        (
            "disk_written_today_bytes",
            "bytes written to snapshot files since midnight UTC",
            "gauge",
            |s| s.disk_written_today.0,
        ),
        (
            "disk_write_errors_total",
            "snapshot files that could not be written",
            "counter",
            |s| s.disk_write_errors,
        ),
    ];
    for (name, help, kind, read) in rows {
        let _ = writeln!(
            out,
            "# HELP konyok_prompt_cache_{name} {help}\n# TYPE konyok_prompt_cache_{name} {kind}"
        );
        for (id, s) in schedulers {
            let count = read(&s.prompt_cache);
            let _ = writeln!(
                out,
                "konyok_prompt_cache_{name}{{model=\"{}\"}} {count}",
                label(id)
            );
        }
    }
    let name = "konyok_prompt_cache_refused_total";
    let _ = writeln!(
        out,
        "# HELP {name} states not kept or not restored, by reason\n# TYPE {name} counter"
    );
    for (id, s) in schedulers {
        let id = label(id);
        if s.prompt_cache.refused.is_empty() {
            let count = s.prompt_cache.checkpoints_refused;
            let _ = writeln!(
                out,
                "{name}{{model=\"{id}\",reason=\"checkpoint\"}} {count}"
            );
        }
        for (why, count) in &s.prompt_cache.refused {
            let _ = writeln!(
                out,
                "{name}{{model=\"{id}\",reason=\"{}\"}} {count}",
                label(why)
            );
        }
    }
    out
}

#[derive(Debug, Deserialize)]
pub struct HintBody {
    pub model: String,
}

/// `POST /api/hint {"model": "..."}`: the model will be asked for soon — load it if the models it
/// may not co-reside with are idle, else warm its weights in the page cache. Answers
/// `{"model", "action": hot|loading|warming|queued|ignored|cold}`.
pub async fn hint(State(state): State<AppState>, Json(b): Json<HintBody>) -> Response {
    match state.registry.hint(&b.model) {
        Ok(action) => Json(serde_json::json!({"model": b.model, "action": action})).into_response(),
        Err(e) => ApiError(e).into_response(),
    }
}

/// Liveness + weight identity.
pub async fn health(State(state): State<AppState>) -> Response {
    let mut weights = BTreeMap::new();
    let mut loaded = Vec::new();
    let reg = state.registry.clone();
    let snapshot = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        tokio::task::spawn_blocking(move || reg.status()),
    )
    .await;
    if let Ok(Ok(Ok(s))) = snapshot {
        for m in s.models {
            if m.state == konyok_runtime::ModelState::Ready {
                loaded.push(m.id.clone());
                if let Some(sha) = m.info.and_then(|i| i.weights_sha256) {
                    weights.insert(m.id, sha);
                }
            }
        }
    }
    let stall = konyok_backend::device_stall();
    let stalled = stall.is_some_and(|d| d >= STALL_UNHEALTHY);
    let degraded = state.engine.degraded();
    let status = if state.engine.is_shutting_down() {
        "shutting_down"
    } else if stalled {
        "device_stalled"
    } else if !degraded.is_empty() {
        "degraded"
    } else {
        "ok"
    };
    let code = if stalled || !degraded.is_empty() {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    let body = Json(Health {
        status: status.into(),
        engine: konyok_core::ident::NAME.into(),
        version: konyok_core::ident::VERSION.into(),
        weights_sha256: weights,
        loaded,
        uptime_s: state.engine.uptime().as_secs_f64(),
        device_stall_seconds: stall.map(|d| d.as_secs_f64()),
        degraded,
    });
    (code, body).into_response()
}

/// Memory pools, models, schedulers, the engine config in effect.
pub async fn status(State(state): State<AppState>) -> Result<Json<serde_json::Value>, ApiError> {
    let reg = state.registry.clone();
    let mut snapshot = tokio::task::spawn_blocking(move || reg.status())
        .await
        .map_err(|e| ApiError(Error::Internal(format!("status task: {e}"))))??;
    for model in &mut snapshot.models {
        model.last_error = model
            .last_error
            .take()
            .map(|text| crate::past_error(model.last_error_kind, text));
    }
    let mut v =
        serde_json::to_value(&snapshot).map_err(|e| ApiError(Error::Internal(e.to_string())))?;
    let scheds = state.engine.scheduler_status();
    if let Some(models) = v.get_mut("models").and_then(|m| m.as_array_mut()) {
        for m in models {
            let id = m
                .get("id")
                .and_then(|i| i.as_str())
                .unwrap_or_default()
                .to_string();
            let entry = state.registry.resolve(&id).ok();
            m["device_drafts"] = entry.and_then(|(entry, _)| device_drafts(entry)).into();
            m["scheduler"] = scheds
                .get(&id)
                .and_then(|s| serde_json::to_value(s).ok())
                .unwrap_or(serde_json::Value::Null);
        }
    }
    v["in_flight"] = serde_json::json!(state.engine.in_flight());
    v["engine_config"] = engine_config(konyok_config::get());
    Ok(Json(v))
}

/// What `entry` drafts from when it keeps its sequences on its device
/// ([`konyok_graph::drafts::Drafter`], or why its setting is refused); `None` for an upstream.
pub fn device_drafts(entry: &konyok_runtime::ModelEntry) -> Option<String> {
    if entry.upstream.is_some() {
        return None;
    }
    let options = entry.load_options();
    let drafter = options.and_then(|options| konyok_graph::drafts::Drafter::of(&options));
    Some(drafter.map_or_else(|refused| refused.to_string(), |on| on.word().to_owned()))
}

/// The engine config the process runs with: its sha256, and `path -> {value, source}` of
/// `numerics` and of every path that a layer above the defaults sets.
fn engine_config(installed: &konyok_config::EngineConfig) -> serde_json::Value {
    let values: serde_json::Map<String, serde_json::Value> = installed
        .report()
        .into_iter()
        .filter(|field| field.source != "default" || field.path == "numerics")
        .map(|field| {
            let shown = serde_json::json!({"value": field.value, "source": field.source});
            (field.path.to_string(), shown)
        })
        .collect();
    serde_json::json!({"sha256": installed.sha256, "values": values})
}

/// The GPU lease held for an external user (`POST /admin/gpu/lease`).
#[derive(Debug)]
pub struct ActiveGpuLease {
    id: u64,
    _lease: konyok_runtime::GpuLease,
}

/// Longest GPU lease (s): live requests queue meanwhile.
pub const GPU_LEASE_MAX: u64 = 120;
const GPU_LEASE_MAX_WAIT: u64 = 600;

#[derive(Debug, Default, Deserialize)]
pub struct LeaseQuery {
    pub secs: Option<u64>,
    #[serde(rename = "wait_s")]
    pub wait: Option<u64>,
}

/// The peer of a request; an error when the listener does not record it.
type Peer = std::result::Result<
    axum::extract::ConnectInfo<std::net::SocketAddr>,
    axum::extract::rejection::ExtensionRejection,
>;

/// Whether the request comes from this machine; an unknown peer does not.
fn peer_is_local(peer: &Peer) -> bool {
    peer.as_ref()
        .is_ok_and(|c| c.0.ip().to_canonical().is_loopback())
}

fn conflict(msg: String) -> Response {
    let mut r = ApiError(Error::Busy(msg)).into_response();
    *r.status_mut() = StatusCode::CONFLICT;
    r
}

/// `POST /admin/gpu/lease?secs=S&wait_s=W`: loopback only (403 otherwise, also when the peer is
/// unknown).
pub async fn gpu_lease_take(
    State(state): State<AppState>,
    axum::extract::Query(q): axum::extract::Query<LeaseQuery>,
    peer: Peer,
) -> Response {
    if !peer_is_local(&peer) {
        let mut r = ApiError(Error::InvalidInput(
            "the GPU lease is for clients on this machine only".into(),
        ))
        .into_response();
        *r.status_mut() = StatusCode::FORBIDDEN;
        return r;
    }
    let secs = q.secs.unwrap_or(GPU_LEASE_MAX).clamp(1, GPU_LEASE_MAX);
    let wait = q.wait.unwrap_or(300).min(GPU_LEASE_MAX_WAIT);
    if state.gpu_lease.lock().await.is_some() {
        return conflict("a GPU lease is already held".into());
    }
    let lease = match state
        .registry
        .gpu_lease(std::time::Duration::from_secs(wait))
        .await
    {
        Ok(l) => l,
        Err(e) => return conflict(e.to_string()),
    };
    let waited_ms = lease.waited().as_millis() as u64;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    {
        let mut slot = state.gpu_lease.lock().await;
        if slot.is_some() {
            return conflict("a GPU lease is already held".into());
        }
        *slot = Some(ActiveGpuLease { id, _lease: lease });
    }
    tracing::info!(
        id,
        secs,
        waited_ms,
        "GPU lease taken: requests queue until it ends"
    );
    let slot = state.gpu_lease.clone();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(secs)).await;
        let mut g = slot.lock().await;
        if g.as_ref().is_some_and(|l| l.id == id) {
            *g = None;
            tracing::info!(id, "GPU lease expired");
        }
    });
    Json(serde_json::json!({"lease": id, "secs": secs, "waited_ms": waited_ms})).into_response()
}

/// `DELETE /admin/gpu/lease`: end the lease now (loopback only).
pub async fn gpu_lease_release(State(state): State<AppState>, peer: Peer) -> Response {
    if !peer_is_local(&peer) {
        let mut r = ApiError(Error::InvalidInput(
            "the GPU lease is for clients on this machine only".into(),
        ))
        .into_response();
        *r.status_mut() = StatusCode::FORBIDDEN;
        return r;
    }
    let ended = state.gpu_lease.lock().await.take().map(|l| l.id);
    if let Some(id) = ended {
        tracing::info!(id, "GPU lease released");
    }
    Json(serde_json::json!({"released": ended})).into_response()
}

/// `POST /admin/models/{id}/load`.
pub async fn load(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.registry.acquire(&id).await {
        Ok(lease) => {
            let body = serde_json::json!({"model": lease.id(), "state": "ready"});
            drop(lease);
            Json(body).into_response()
        }
        Err(e) => ApiError(e).into_response(),
    }
}

/// `POST /admin/models/{id}/unload`.
pub async fn unload(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let reg = state.registry.clone();
    let res = tokio::task::spawn_blocking(move || reg.unload(&id).map(|u| (id, u))).await;
    match res {
        Ok(Ok((id, unloaded))) => {
            Json(serde_json::json!({"model": id, "unloaded": unloaded})).into_response()
        }
        Ok(Err(e)) if e.kind() == ErrorKind::Busy => {
            let mut r = ApiError(e).into_response();
            *r.status_mut() = StatusCode::CONFLICT;
            r
        }
        Ok(Err(e)) => ApiError(e).into_response(),
        Err(e) => ApiError(Error::Internal(format!("unload task: {e}"))).into_response(),
    }
}

#[cfg(test)]
mod metrics_tests {
    use super::render_metrics;

    #[test]
    fn render_metrics_graph_capture_refused() {
        let r = serde_json::json!({ "graph_capture_refused": { "invalidated": 2, "alloc_in_window": 1 } });
        let out = super::render_metrics(
            konyok_memguard::PressureLevel::Normal,
            &[("m1".to_string(), r)],
        );
        assert!(out.contains("# TYPE konyok_graph_capture_refused_total counter"));
        assert!(
            out.contains(
                "konyok_graph_capture_refused_total{model=\"m1\",reason=\"invalidated\"} 2"
            )
        );
        assert!(out.contains(
            "konyok_graph_capture_refused_total{model=\"m1\",reason=\"alloc_in_window\"} 1"
        ));
    }

    #[test]
    fn a_refused_snapshot_is_a_counter() {
        let status = |stats| konyok_cache::SchedulerStatus {
            steps: 1,
            queued: 0,
            slots: Vec::new(),
            kv: konyok_cache::StoreUsage {
                page_tokens: 1,
                n_pages: 1,
                free_pages: 1,
                bytes: konyok_core::Bytes::ZERO,
                backed_bytes: konyok_core::Bytes::ZERO,
            },
            prompt_cache: stats,
        };
        let refusing = konyok_cache::PromptCacheStats {
            lookups: 50,
            checkpoints_refused: 9,
            refused: [("export".to_string(), 7), ("memory".to_string(), 2)].into(),
            disk_hits: 3,
            disk_write_errors: 1,
            disk_written_today: konyok_core::Bytes(5),
            ..Default::default()
        };
        let all = [
            ("m1".to_string(), status(refusing)),
            ("m2".to_string(), status(Default::default())),
        ];
        let out = super::render_prompt_cache(&all.into());
        for line in [
            "# TYPE konyok_prompt_cache_refused_total counter",
            "konyok_prompt_cache_refused_total{model=\"m1\",reason=\"export\"} 7",
            "konyok_prompt_cache_refused_total{model=\"m1\",reason=\"memory\"} 2",
            "konyok_prompt_cache_refused_total{model=\"m2\",reason=\"checkpoint\"} 0",
            "konyok_prompt_cache_lookups_total{model=\"m1\"} 50",
            "konyok_prompt_cache_hits_total{model=\"m1\"} 0",
            "konyok_prompt_cache_disk_hits_total{model=\"m1\"} 3",
            "konyok_prompt_cache_disk_write_errors_total{model=\"m1\"} 1",
            "konyok_prompt_cache_disk_written_today_bytes{model=\"m1\"} 5",
        ] {
            assert!(out.lines().any(|l| l == line), "{line}\n{out}");
        }
        assert!(super::render_prompt_cache(&Default::default()).is_empty());
    }

    #[test]
    fn render_metrics_parts_and_counters() {
        let r = serde_json::json!({
            "footprint": 17_000_000_000u64,
            "footprint_peak": 17_100_000_000u64,
            "metal_allocated": 16_500_000_000u64,
            "n_ctx": 8192,
            "prompt_cache": 0,
            "parts": {"budget": 17_179_869_184u64, "resident_weights": 3_400_000_000u64, "expert_cache": 10_000_000_000u64, "kv": 300_000_000u64},
            "experts": {"hit_rate": 0.985, "resident": 4800, "ssd_gbps": 12.5, "stats": {"hits": 100, "misses": 2, "bytes_read": 4_000_000, "stall_s": 0.25}}
        });
        let out = render_metrics(
            konyok_memguard::PressureLevel::Warn,
            &[("qwen4-small".into(), r)],
        );
        assert!(out.contains("konyok_memory_pressure 1"), "{out}");
        assert!(
            out.contains("konyok_footprint_bytes{model=\"qwen4-small\"} 17000000000"),
            "{out}"
        );
        assert!(
            out.contains(
                "konyok_mem_part_bytes{model=\"qwen4-small\",part=\"expert_cache\"} 10000000000"
            ),
            "{out}"
        );
        assert!(
            out.contains("konyok_mem_part_bytes{model=\"qwen4-small\",part=\"prompt_cache\"} 0"),
            "{out}"
        );
        assert!(
            out.contains("konyok_expert_cache_hit_ratio{model=\"qwen4-small\"} 0.985"),
            "{out}"
        );
        assert!(
            out.contains("konyok_expert_misses_total{model=\"qwen4-small\"} 2"),
            "{out}"
        );
        assert!(
            out.contains("# TYPE konyok_expert_bytes_read_total counter"),
            "{out}"
        );
        assert!(
            out.contains("konyok_n_ctx{model=\"qwen4-small\"} 8192"),
            "{out}"
        );
        let empty = render_metrics(konyok_memguard::PressureLevel::Normal, &[]);
        assert_eq!(
            empty.lines().filter(|l| !l.starts_with('#')).count(),
            1,
            "{empty}"
        );
    }
}
