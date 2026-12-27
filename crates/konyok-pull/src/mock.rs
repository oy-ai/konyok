// SPDX-License-Identifier: Apache-2.0

//! A local mock of the HF Hub, the Ollama registry, a CDN and an HTTP CONNECT proxy, for tests
//! (feature `mock`). Plain HTTP/1.1 on 127.0.0.1, one thread per connection, `Connection: close`.
//!
//! Behaviours a test can switch on per path: redirects, Range (or not), a body cut short after N
//! bytes for the next K requests (interrupted transfer), bytes that do not match the published
//! digest, error statuses, paginated tree listings. Every request is logged (method, path, headers).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::store::hex;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// A logged request.
#[derive(Debug, Clone)]
pub struct Logged {
    pub method: String,
    pub path: String,
    /// Lower-case names.
    pub headers: Vec<(String, String)>,
}

impl Logged {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// What a path answers.
#[derive(Debug, Clone)]
pub enum Route {
    Json {
        status: u16,
        body: String,
        headers: Vec<(String, String)>,
    },
    Redirect(String),
    Blob {
        data: Arc<Vec<u8>>,
        ranges: bool,
    },
    Status(u16),
}

/// Cut the body of the next `times` responses on a path after `after` bytes.
#[derive(Debug, Clone, Copy)]
pub struct Cut {
    pub after: u64,
    pub times: u32,
}

#[derive(Debug, Default)]
struct State {
    routes: HashMap<String, Route>,
    cuts: HashMap<String, Cut>,
    log: Vec<Logged>,
}

/// The mock server. Stops when dropped.
#[derive(Debug)]
pub struct MockServer {
    port: u16,
    host: &'static str,
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
}

/// One file of a mock HF repo.
#[derive(Debug, Clone)]
pub struct MockFile {
    pub path: String,
    pub data: Vec<u8>,
    /// Stored in LFS (sha256 oid published) or as a plain git blob (sha1 oid).
    pub lfs: bool,
}

impl MockFile {
    pub fn lfs(path: &str, data: Vec<u8>) -> Self {
        MockFile {
            path: path.into(),
            data,
            lfs: true,
        }
    }
    pub fn git(path: &str, data: Vec<u8>) -> Self {
        MockFile {
            path: path.into(),
            data,
            lfs: false,
        }
    }
}

pub fn sha256_hex(b: &[u8]) -> String {
    use sha2::Digest;
    hex(&sha2::Sha256::digest(b))
}

pub fn git_oid(b: &[u8]) -> String {
    use sha1::Digest;
    let mut h = sha1::Sha1::new();
    h.update(format!("blob {}\0", b.len()).as_bytes());
    h.update(b);
    hex(&h.finalize())
}

/// Deterministic pseudo-random bytes.
pub fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// A GGUF-looking blob (magic + filler), so loaders' sniffing accepts the path.
pub fn gguf_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut b = bytes(n.max(8), seed);
    b[..4].copy_from_slice(b"GGUF");
    b
}

/// Accept connections on a free loopback port until `stop` is set, running `handler` on a thread
/// of its own for each. Returns the port.
fn serve<Shared: Send + 'static>(
    stop: &Arc<AtomicBool>,
    shared: &Arc<Mutex<Shared>>,
    handler: fn(TcpStream, &Mutex<Shared>) -> std::io::Result<()>,
) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (stop, shared) = (stop.clone(), shared.clone());
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            let Ok(conn) = conn else { continue };
            let shared = shared.clone();
            std::thread::spawn(move || {
                let _ = handler(conn, &shared);
            });
        }
    });
    port
}

impl MockServer {
    /// Listen on 127.0.0.1 (URLs say `127.0.0.1`).
    pub fn start() -> MockServer {
        Self::start_as("127.0.0.1")
    }

    /// Listen on 127.0.0.1 but name the host `host` in URLs (`localhost`: another host as far
    /// as credentials are concerned).
    pub fn start_as(host: &'static str) -> MockServer {
        let state = Arc::new(Mutex::new(State::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let port = serve(&stop, &state, handle);
        MockServer {
            port,
            host,
            state,
            stop,
        }
    }

    pub fn base(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base())
    }

    pub fn route(&self, path: &str, r: Route) {
        self.state.lock().unwrap().routes.insert(path.into(), r);
    }

    pub fn json(&self, path: &str, v: &serde_json::Value) {
        self.route(
            path,
            Route::Json {
                status: 200,
                body: v.to_string(),
                headers: Vec::new(),
            },
        );
    }

    pub fn blob(&self, path: &str, data: Vec<u8>, ranges: bool) {
        self.route(
            path,
            Route::Blob {
                data: Arc::new(data),
                ranges,
            },
        );
    }

    pub fn cut(&self, path: &str, cut: Cut) {
        self.state.lock().unwrap().cuts.insert(path.into(), cut);
    }

    pub fn log(&self) -> Vec<Logged> {
        self.state.lock().unwrap().log.clone()
    }

    pub fn clear_log(&self) {
        self.state.lock().unwrap().log.clear();
    }

    /// Requests whose path starts with `prefix`.
    pub fn hits(&self, prefix: &str) -> Vec<Logged> {
        self.log()
            .into_iter()
            .filter(|r| r.path.starts_with(prefix))
            .collect()
    }

    /// Serve an HF repo at `commit` (also as `main`): revision + tree API (paginated by
    /// `page` entries), `resolve` URLs redirecting to `cdn` (`/cdn/<sha256-of-content>`).
    pub fn hf_repo(
        &self,
        cdn: &MockServer,
        repo: &str,
        commit: &str,
        files: &[MockFile],
        page: usize,
    ) {
        let rev = serde_json::json!({
            "id": repo,
            "sha": commit,
            "siblings": files.iter().map(|f| serde_json::json!({"rfilename": f.path})).collect::<Vec<_>>(),
        });
        self.json(&format!("/api/models/{repo}/revision/main"), &rev);
        self.json(&format!("/api/models/{repo}/revision/{commit}"), &rev);
        let entries: Vec<serde_json::Value> = files
            .iter()
            .map(|f| {
                let mut e = serde_json::json!({
                    "type": "file",
                    "path": f.path,
                    "size": f.data.len(),
                    "oid": git_oid(&f.data),
                });
                if f.lfs {
                    e["oid"] = serde_json::json!("0".repeat(40));
                    e["lfs"] = serde_json::json!({
                        "oid": sha256_hex(&f.data),
                        "size": f.data.len(),
                        "pointerSize": 134,
                    });
                }
                e
            })
            .chain(std::iter::once(
                serde_json::json!({"type": "directory", "path": "sub", "oid": "x", "size": 0}),
            ))
            .collect();
        let pages: Vec<&[serde_json::Value]> = entries.chunks(page.max(1)).collect();
        for (i, p) in pages.iter().enumerate() {
            let path = if i == 0 {
                format!("/api/models/{repo}/tree/{commit}?recursive=true")
            } else {
                format!("/api/models/{repo}/tree/{commit}?recursive=true&cursor={i}")
            };
            let mut headers = Vec::new();
            if i + 1 < pages.len() {
                headers.push((
                    "Link".into(),
                    format!(
                        "<{}>; rel=\"next\"",
                        self.url(&format!(
                            "/api/models/{repo}/tree/{commit}?recursive=true&cursor={}",
                            i + 1
                        ))
                    ),
                ));
            }
            self.route(
                &path,
                Route::Json {
                    status: 200,
                    body: serde_json::Value::Array(p.to_vec()).to_string(),
                    headers,
                },
            );
        }
        for f in files {
            let sha = sha256_hex(&f.data);
            let enc = crate::http::enc_path(&f.path);
            self.route(
                &format!("/{repo}/resolve/{commit}/{enc}"),
                Route::Redirect(cdn.url(&format!("/cdn/{sha}"))),
            );
            cdn.blob(&format!("/cdn/{sha}"), f.data.clone(), true);
        }
    }

    /// Serve an Ollama model: manifest + model layer blob (redirected to `cdn`).
    pub fn ollama_model(&self, cdn: &MockServer, ns: &str, name: &str, tag: &str, gguf: &[u8]) {
        let sha = sha256_hex(gguf);
        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "config": {"mediaType": "application/vnd.docker.container.image.v1+json", "digest": format!("sha256:{}", "c".repeat(64)), "size": 10},
            "layers": [
                {"mediaType": "application/vnd.ollama.image.model", "digest": format!("sha256:{sha}"), "size": gguf.len()},
                {"mediaType": "application/vnd.ollama.image.template", "digest": format!("sha256:{}", "d".repeat(64)), "size": 5},
            ],
        });
        self.json(&format!("/v2/{ns}/{name}/manifests/{tag}"), &manifest);
        self.route(
            &format!("/v2/{ns}/{name}/blobs/sha256:{sha}"),
            Route::Redirect(cdn.url(&format!("/ollama-cdn/{sha}"))),
        );
        cdn.blob(&format!("/ollama-cdn/{sha}"), gguf.to_vec(), true);
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
    }
}

/// Method, target, lower-cased headers.
type Head = (String, String, Vec<(String, String)>);

fn read_head(r: &mut BufReader<TcpStream>) -> Option<Head> {
    let mut line = String::new();
    r.read_line(&mut line).ok()?;
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next()?.to_string();
    let mut headers = Vec::new();
    loop {
        let mut h = String::new();
        r.read_line(&mut h).ok()?;
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    Some((method, target, headers))
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        206 => "Partial Content",
        302 => "Found",
        401 => "Unauthorized",
        404 => "Not Found",
        416 => "Range Not Satisfiable",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

fn head(
    w: &mut TcpStream,
    status: u16,
    headers: &[(String, String)],
    len: u64,
) -> std::io::Result<()> {
    let mut s = format!(
        "HTTP/1.1 {status} {}\r\nConnection: close\r\nContent-Length: {len}\r\n",
        reason(status)
    );
    for (k, v) in headers {
        s.push_str(&format!("{k}: {v}\r\n"));
    }
    s.push_str("\r\n");
    w.write_all(s.as_bytes())
}

fn parse_range(v: &str, total: u64) -> Option<(u64, u64)> {
    let r = v.strip_prefix("bytes=")?;
    let (a, b) = r.split_once('-')?;
    let a: u64 = a.parse().ok()?;
    let b: u64 = if b.is_empty() {
        total.checked_sub(1)?
    } else {
        b.parse().ok()?
    };
    (a <= b && a < total).then_some((a, b.min(total - 1)))
}

/// Serve one connection. A cut body ends with FIN, not RST: the client reads exactly the cut's
/// bytes, then EOF. At the end what the client still sends is drained, so the close is clean.
fn handle(c: TcpStream, st: &Mutex<State>) -> std::io::Result<()> {
    let mut r = BufReader::new(c.try_clone()?);
    let Some((method, target, headers)) = read_head(&mut r) else {
        return Ok(());
    };
    let mut w = c;
    let (route, cut) = {
        let mut s = st.lock().unwrap();
        s.log.push(Logged {
            method: method.clone(),
            path: target.clone(),
            headers: headers.clone(),
        });
        let route = s
            .routes
            .get(&target)
            .or_else(|| s.routes.get(target.split('?').next().unwrap_or(&target)))
            .cloned();
        let key = target.split('?').next().unwrap_or(&target).to_string();
        let cut = match s.cuts.get_mut(&key) {
            Some(c) if c.times > 0 => {
                c.times -= 1;
                Some(c.after)
            }
            _ => None,
        };
        (route, cut)
    };
    let get = |k: &str| headers.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    match route {
        None => {
            head(&mut w, 404, &[], 9)?;
            w.write_all(b"not found")?;
        }
        Some(Route::Status(s)) => {
            head(&mut w, s, &[], 0)?;
        }
        Some(Route::Redirect(loc)) => {
            head(&mut w, 302, &[("Location".into(), loc)], 0)?;
        }
        Some(Route::Json {
            status,
            body,
            headers,
        }) => {
            let mut h = headers.clone();
            h.push(("Content-Type".into(), "application/json".into()));
            head(&mut w, status, &h, body.len() as u64)?;
            w.write_all(body.as_bytes())?;
        }
        Some(Route::Blob { data, ranges }) => {
            let total = data.len() as u64;
            let range = get("range").filter(|_| ranges);
            let (status, a, b, mut h) = match range {
                Some(rv) => match parse_range(&rv, total) {
                    Some((a, b)) => (
                        206,
                        a,
                        b + 1,
                        vec![("Content-Range".into(), format!("bytes {a}-{b}/{total}"))],
                    ),
                    None => {
                        head(
                            &mut w,
                            416,
                            &[("Content-Range".into(), format!("bytes */{total}"))],
                            0,
                        )?;
                        return Ok(());
                    }
                },
                None => (200, 0, total, Vec::new()),
            };
            if ranges {
                h.push(("Accept-Ranges".into(), "bytes".into()));
            }
            head(&mut w, status, &h, b - a)?;
            if method == "HEAD" {
                return Ok(());
            }
            let body = &data[a as usize..b as usize];
            match cut {
                Some(n) => {
                    let n = (n as usize).min(body.len());
                    w.write_all(&body[..n])?;
                    w.flush()?;
                    let _ = w.shutdown(Shutdown::Write);
                    let _ = r
                        .get_mut()
                        .set_read_timeout(Some(std::time::Duration::from_millis(200)));
                    let mut sink = [0u8; 256];
                    let _ = r.read(&mut sink);
                    return Ok(());
                }
                None => w.write_all(body)?,
            }
        }
    }
    w.flush()?;
    let _ = w.shutdown(Shutdown::Write);
    let mut sink = [0u8; 256];
    let _ = r
        .get_mut()
        .set_read_timeout(Some(std::time::Duration::from_millis(50)));
    let _ = r.read(&mut sink);
    Ok(())
}

/// An HTTP CONNECT proxy: tunnels to the requested host:port and counts the tunnels.
#[derive(Debug)]
pub struct MockProxy {
    port: u16,
    tunnels: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
}

impl MockProxy {
    pub fn start() -> MockProxy {
        let tunnels = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let port = serve(&stop, &tunnels, tunnel);
        MockProxy {
            port,
            tunnels,
            stop,
        }
    }

    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// The CONNECT targets seen.
    pub fn tunnels(&self) -> Vec<String> {
        self.tunnels.lock().unwrap().clone()
    }
}

impl Drop for MockProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
    }
}

/// One CONNECT tunnel. A `localhost` target goes to `127.0.0.1`, where the mocks listen. What the
/// client sent after the CONNECT head is in the reader's buffer and is forwarded first.
fn tunnel(c: TcpStream, seen: &Mutex<Vec<String>>) -> std::io::Result<()> {
    let mut r = BufReader::new(c.try_clone()?);
    let Some((method, target, _)) = read_head(&mut r) else {
        return Ok(());
    };
    let mut w = c;
    if method != "CONNECT" {
        w.write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")?;
        return Ok(());
    }
    seen.lock().unwrap().push(target.clone());
    let target = target.replace("localhost", "127.0.0.1");
    let up = TcpStream::connect(&target)?;
    w.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n")?;
    let mut up_r = up.try_clone()?;
    let mut down_w = w.try_clone()?;
    let t = std::thread::spawn(move || {
        let _ = std::io::copy(&mut up_r, &mut down_w);
        let _ = down_w.shutdown(Shutdown::Write);
    });
    let mut up_w = up;
    let buffered = r.buffer().to_vec();
    up_w.write_all(&buffered)?;
    let mut rest = r.into_inner();
    let _ = std::io::copy(&mut rest, &mut up_w);
    let _ = up_w.shutdown(Shutdown::Write);
    let _ = t.join();
    Ok(())
}
